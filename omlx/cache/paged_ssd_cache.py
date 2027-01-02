# SPDX-License-Identifier: Apache-2.0
"""
Paged SSD Cache Manager for oMLX KV cache.

This module implements SSD-based storage for paged KV cache blocks,
enabling larger effective cache sizes than GPU memory allows.

Key features:
- Block-level safetensors serialization (compatible with mlx-lm)
- Hash-based subdirectory structure for scalability
- LRU-based paged SSD cache size management
- Startup scan to reuse existing cache files

Reference: mlx-lm/mlx_lm/models/cache.py (save_prompt_cache, load_prompt_cache)
"""

from __future__ import annotations

import contextlib
import copy
import errno
import hashlib
import heapq
import itertools
import json
import logging
import operator
import os
import queue
import shutil
import sqlite3
import stat
import struct
import threading
import time
import uuid
import weakref
from collections import Counter, OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from omlx.config import parse_size as parse_size
from omlx.utils.formatting import format_bytes

from ..utils.fatal import fatal_exit
from .pooling_delta import (
    POOLING_CACHE_DELTA_CLASS,
    POOLING_CACHE_DELTA_FORMAT_VERSION,
)
from .stats import PagedSSDCacheStats
from .type_registry import (
    AFFINE4_CACHE_TYPES as _AFFINE4_CACHE_TYPES,
)
from .type_registry import (
    AFFINE8_CACHE_TYPES as _AFFINE8_CACHE_TYPES,
)
from .type_registry import (
    AFFINE_CACHE_TYPES as _AFFINE_CACHE_TYPES,
)
from .type_registry import (
    PACKED_KV_CACHE_TYPES as _PACKED_CACHE_TYPES,
)
from .type_registry import CacheTypeRegistry

logger = logging.getLogger(__name__)

# Check for MLX
try:
    import mlx.core as mx

    from ..custom_kernels.quant_matmul import fast as _quant_fast
    from ..utils.metal_sync import _mx_buffer_access_lock

    HAS_MLX = True
    _HAS_NATIVE_TENSOR_BYTES = _quant_fast.has_symbol("extract_tensors_bytes")
except ImportError:
    HAS_MLX = False
    mx = None
    _HAS_NATIVE_TENSOR_BYTES = False


# --- Async I/O constants ---
# Fraction of host RAM the pending-write queue targets at saturation.
# The queue holds raw-byte copies of KV blocks that the background
# writer hasn't drained yet (see ``_extract_tensor_bytes`` in
# ``save_block``). The hard fraction below bounds the soft floor so
# large-block workloads cannot silently reserve an unsafe amount of RAM.
_PENDING_WRITES_TARGET_RAM_FRACTION = 0.10
_PENDING_WRITES_HARD_RAM_FRACTION = 0.30
_PENDING_WRITES_SOFT_FLOOR = 32
_PENDING_WRITES_CEILING = 256
_PENDING_WRITE_PUT_TIMEOUT_SECONDS = 1.0
# A stalled writer must not wedge a bounded store; past this it queues anyway.
_PENDING_WRITE_SLOT_TIMEOUT_SECONDS = 30.0
# Startup keeps unreadable tmp files newer than this; another manager may
# still be writing them.
_STALE_TMP_CLEANUP_SECONDS = 600.0

# Conservative defaults for the per-block cost estimator. The actual
# bytes-per-block depends on the model (KV-cache layers × num_kv_heads ×
# head_dim × dtype_size × block_size_tokens × 2). At construction time
# the PagedSSDCacheManager doesn't always know these — see __init__'s
# ``expected_kv_bytes_per_token`` parameter — so the module-level
# default targets a 35B-class bf16 model whose per-token KV is ≈200 KB.
# Smaller models will be over-conservative (fine), while larger models or
# larger blocks should pass an explicit value.
_DEFAULT_BLOCK_SIZE_TOKENS = 256
_DEFAULT_KV_BYTES_PER_TOKEN = 200_000


def _normalize_kv_bytes_per_token(value: int) -> int:
    """Return a safe positive estimate for writer-queue sizing.

    A model with only fixed-state or rotating caches can legitimately report
    zero *per-token* KV bytes.  Zero is not a useful queue-sizing input,
    though: it would make every block appear to cost one byte and pin the
    pending-write cap at its 256-entry ceiling.  Use the conservative manager
    default for that case so the queue remains bounded by a realistic budget.
    """
    return value if value > 0 else _DEFAULT_KV_BYTES_PER_TOKEN


def _compute_max_pending_writes(
    block_size_tokens: int = _DEFAULT_BLOCK_SIZE_TOKENS,
    kv_bytes_per_token: int = _DEFAULT_KV_BYTES_PER_TOKEN,
    target_fraction: float = _PENDING_WRITES_TARGET_RAM_FRACTION,
    hard_fraction: float = _PENDING_WRITES_HARD_RAM_FRACTION,
) -> int:
    """Compute max pending writes queue depth.

    Scales by *block bytes* so the target pending pool stays near
    ``target_fraction`` of host RAM regardless of how big each block is,
    while ``hard_fraction`` bounds the soft floor:

        worst_case_bytes = cap × block_size_tokens × kv_bytes_per_token
        cap = (total_ram × target_fraction) / (block_size × kv_bytes_per_token)

    Bounded by a soft floor, a byte hard cap, and a ceiling:
      - Soft floor at 32 so even small systems with large blocks retain
        burst headroom for a few in-flight writes — dropping to zero
        means every save serializes against the disk and the writer
        thread becomes a hard bottleneck on the inference loop.
      - Hard cap at 30% of host RAM so the soft floor cannot turn very
        large blocks into an unsafe memory reservation.
      - Ceiling at 256 so 512 GB+ systems don't pin gigabytes against
        a writer that's already keeping up at lower caps.

    Workload sizing: long-context coding workloads snapshot ~73 blocks
    per turn at 150 K tokens (block_size=2048), and at the default
    block size of 256 tokens that's ~586 blocks per snapshot. The
    queue is a *burst ceiling*, not steady state — a healthy writer
    drains it continuously and the cap only matters when the writer
    is fighting memory pressure or slow disk. Sustained saturation now
    falls back to inline writes, so the cap controls when save latency
    moves onto the request path.

    Defaults target a 35B-class bf16 model at the default
    ``paged_cache_block_size=256``; pass an explicit
    ``kv_bytes_per_token`` for larger models or quantized configs. A
    non-positive estimate uses the conservative default as well.
    """
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        kv_bytes_per_token = _normalize_kv_bytes_per_token(kv_bytes_per_token)
        block_bytes = max(1, block_size_tokens * kv_bytes_per_token)
        target = int(total_bytes * target_fraction / block_bytes)
        hard_cap = max(1, int(total_bytes * hard_fraction / block_bytes))
        soft_target = max(_PENDING_WRITES_SOFT_FLOOR, target)
        return max(1, min(_PENDING_WRITES_CEILING, soft_target, hard_cap))
    except (ValueError, OSError):
        return 64  # Safe default


# Module-level constant for static callers that don't have model
# config. The PagedSSDCacheManager recomputes per-instance from its
# ``__init__`` parameters so a non-default block size or model
# generation can plumb through.
_MAX_PENDING_WRITES = _compute_max_pending_writes()

# Cap on the number of LRU blocks ``_enforce_size_limit_for_new_block`` is
# allowed to unlink in one inline burst. Eviction normally returns ~1
# entry; the cap exists for the ENOSPC-recovery path where the disk-usage
# cache invalidates and the next ``_get_effective_max_size`` call can
# shrink sharply -- ``_evict_tracked_until_size`` would then return hundreds of
# entries at once and stall the inference thread on a syscall storm.
# Deferred-but-not-unlinked entries are reinserted into the index so
# subsequent saves drain the remainder; bounds per-call latency at the
# cost of taking multiple saves to fully reconverge.
_MAX_INLINE_UNLINKS_PER_SAVE = 32


# Cache format version. Bump when on-disk layout or RotatingKVCache meta_state
# semantics change in a way that older blocks become unsafe to load.
#
# Version "2": added with the mlx-lm 0.31.3 contract fix (issues #934 / #903).
# Version "1" / unset: pre-fix blocks. RotatingKVCache layers may have been
#   zero-padded to max_size, which after the fix would leak zero positions
#   into attention. Treat such blocks as a cache miss instead of migrating.
_CACHE_FORMAT_VERSION = "3"

# Versions whose blocks the current code can read. V3 polyfills V2 blocks
# whose layer data was stored as the legacy 2-tuple `(keys, values)` —
# they are upgraded to N-tuple markers on read so the rest of omlx core
# sees a uniform shape. New writes use V3 unless a PoolingCache block carries
# the V4 append-only delta representation.
_READABLE_CACHE_FORMAT_VERSIONS = frozenset(
    {"2", "3", "5", POOLING_CACHE_DELTA_FORMAT_VERSION}
)

_GDN_STATE_CODEC_BY_DTYPE = {
    "fp32": "fp32",
    "bf16": "bf16_v1",
    "int8": "int8_rowwise_last_axis_v1",
    "rht_int8": "rht_int8_rowwise_last_axis_v1",
    "rht_int16": "rht_int16_rowwise_last_axis_v1",
}


# Layer cache type names whose meta_state should be clamped on save so the
# rotating buffer's _idx never exceeds the actual buffer length. Restoring a
# cache where _idx > keys.shape[2] makes BatchRotatingKVCache.merge() either
# overshoot the RHS or (when omlx pads) leak zero positions into attention.
_ROTATING_CACHE_TYPES = (
    "RotatingKVCache",
    "BatchRotatingKVCache",
    "BufferedRotatingKVCache",
    "PrefillReadyRotatingKVCache",
)

_STORAGE_CLASS_NAME_ALIASES = {
    # mlx-vlm MTP uses this transient target-cache wrapper for rollback
    # slack. Persist the canonical rotating-cache type so blocks remain
    # compatible with the model.make_cache() signature.
    "BufferedRotatingKVCache": "RotatingKVCache",
}


def _storage_layer_cache_types(
    layer_cache_types: list[str] | tuple[str, ...] | None,
) -> list[str] | None:
    """Return type names to persist in new cache block metadata."""
    if layer_cache_types is None:
        return None
    return [
        _STORAGE_CLASS_NAME_ALIASES.get(cache_type, cache_type)
        for cache_type in layer_cache_types
    ]


_AFFINE_SCHEMES = {"affine4": 4.0, "affine8": 8.0}
_QSA_QUANTIZED_CACHE_TYPES = ("QSAQuantizedKVCache", "BatchQSAQuantizedKVCache")


def _validate_affine_meta(meta: Any, scheme: str | None = None) -> tuple[str, ...]:
    """Require an explicit affine scheme and original K/V dimensions."""
    if (
        not isinstance(meta, (list, tuple))
        or len(meta) != 6
        or not all(isinstance(value, str) for value in meta)
        or meta[3] not in _AFFINE_SCHEMES
        or (scheme is not None and meta[3] != scheme)
    ):
        raise ValueError("Invalid affine cache metadata")
    offset, bits, seed, stored_scheme, key_dim, value_dim = meta
    if (
        int(offset) < 0
        or float(bits) != _AFFINE_SCHEMES[stored_scheme]
        or int(key_dim) <= 0
        or int(value_dim) <= 0
    ):
        raise ValueError("Invalid affine cache dimensions or bit depth")
    int(seed)
    return tuple(meta)


def _canonicalize_layer_cache_types(
    layer_cache_types: list[str] | tuple[str, ...] | None,
) -> list[str] | None:
    """Normalize wrapper class names for metadata compatibility checks.

    Wrapper classes that keep the same tensor representation compare equal.
    Types that change tensor representation (e.g., ``TurboQuantKVCache`` vs
    ``KVCache``) are NOT collapsed -- that mismatch is real and the block must
    be invalidated.
    """
    if layer_cache_types is None:
        return None
    wrapper_to_canonical = {
        "SizedArraysCache": "ArraysCache",
        "PrefillReadyRotatingKVCache": "RotatingKVCache",
        POOLING_CACHE_DELTA_CLASS: "PoolingCache",
        # Batch and single-request TurboQuant caches persist the same packed
        # per-request state (the save path records whichever class name it
        # extracted; the restore path rebuilds a TurboQuantKVCache from
        # either). Collapsing them keeps the predicted layout from
        # refresh_ssd_layer_signature — which always says
        # "TurboQuantKVCache" — from sweeping valid batch-form blocks.
        "BatchTurboQuantKVCache": "TurboQuantKVCache",
        "BatchAffine4KVCache": "Affine4KVCache",
        "BatchAffine8KVCache": "Affine8KVCache",
        "BatchQSAQuantizedKVCache": "QSAQuantizedKVCache",
    }
    return [
        wrapper_to_canonical.get(cache_type, cache_type)
        for cache_type in layer_cache_types
    ]


def _cache_compat_signature(
    *,
    model_name: str = "",
    num_layers: int = 0,
    block_size: int = 0,
    layer_cache_types: list[str] | None = None,
    turboquant_kv_bits: float | None = None,
    cachelist_subtypes: dict[str, list[str]] | None = None,
    payload_layout: str | None = None,
    gdn_sidecar_state_dtype: str | None = None,
    numerics: str | None = None,
) -> str:
    """Return a stable compatibility signature for a persisted cache block."""
    payload = {
        "model_name": model_name or "",
        "num_layers": int(num_layers or 0),
        "block_size": int(block_size or 0),
        "layer_cache_types": list(layer_cache_types or []),
    }
    # TurboQuant packed state width depends on the bit depth
    # (packed_width = ceil(head_dim * bits / 32)), so blocks written at
    # different bit depths are shape-incompatible (#2045). Only stamped
    # when TurboQuant is active so non-TurboQuant signatures stay
    # byte-identical to the previous format.
    if turboquant_kv_bits is not None:
        payload["turboquant_kv_bits"] = float(turboquant_kv_bits)
    # Mixed CacheList layers (a non-sliceable sub next to a KVCache, e.g.
    # inkling's CacheList(KVCache, ArraysCache(4))) additionally stamp
    # their sub composition: the flat "CacheList" type name cannot tell a
    # 2-slot ArraysCache block from a 4-slot one, and restoring the wrong
    # arity IndexErrors in the model. Only stamped when such layers exist
    # so other signatures stay byte-identical to the previous format.
    if cachelist_subtypes:
        payload["cachelist_subtypes"] = cachelist_subtypes
    if payload_layout is not None:
        payload["payload_layout"] = payload_layout
    if gdn_sidecar_state_dtype is not None:
        payload["gdn_sidecar_state_dtype"] = gdn_sidecar_state_dtype
    # Only models whose forward numerics changed carry a revision, so other
    # signatures stay byte-identical to the previous format.
    if numerics is not None:
        payload["numerics"] = numerics
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# Model modules whose forward numerics changed under a dependency update.
# Blocks written before the change are unsafe for these models only.
_NUMERICS_REVISIONS = {
    # oMLX's MiniMax M3 now forms its RMSNorm weights, SwiGLU and expert sum
    # in float32, so blocks from the earlier forward differ.
    "mlx_vlm.models.minimax_m3_vl.language": "minimax-f32-1",
    # mlx-lm a63e24c scales the GDN q/k l2norm eps by inv_scale**2.
    "mlx_lm.models.qwen3_5": "gdn-qk-norm-2",
    "mlx_lm.models.qwen3_next": "gdn-qk-norm-2",
    # Ling's 2-9 row MLA forwards also moved to the absorbed path.
    "mlx_lm.models.bailing_hybrid": "gdn-qk-norm-2+mla-absorbed-1",
    # omlx.patches.qwen35_gdn_prework applies the same fix to mlx-vlm.
    "mlx_vlm.models.qwen3_5.language": "gdn-qk-norm-2",
    # mlx-lm 0d4d3d04 changes these forwards: the YaRN ``truncate`` flag of
    # gpt-oss, ERNIE-4.5 and PhiMoE routing, PLaMo3 YaRN and windows, and the
    # FP8 Ministral 3 linears.
    "mlx_lm.models.gpt_oss": "mlx-lm-0d4d3d04",
    "mlx_lm.models.ernie4_5_moe": "mlx-lm-0d4d3d04",
    "mlx_lm.models.phimoe": "mlx-lm-0d4d3d04",
    "mlx_lm.models.plamo3": "mlx-lm-0d4d3d04",
    "mlx_lm.models.ministral3": "mlx-lm-0d4d3d04",
    # mlx-lm's Muse Spark keeps the residual stream in FP32; oMLX's own model
    # served Muse Spark before and kept it in BF16.
    "mlx_lm.models.muse_spark": "upstream-1",
    # mlx-vlm 138d761 changes the DeepSeek-OCR SAM and CLIP encoders (also
    # used by DeepSeek-OCR 2 and Unlimited-OCR), the MiniCPM-V 4.6/4.7 vision
    # tower, and per-expert NVFP4 MoE matmuls (gather_qmm global_scale).
    "mlx_vlm.models.deepseekocr.sam": "mlx-vlm-138d761",
    "mlx_vlm.models.deepseekocr.vision": "mlx-vlm-138d761",
    "mlx_vlm.models.minicpmv4_6.vision": "mlx-vlm-138d761",
    "mlx_vlm.quantization.nvfp4": "mlx-vlm-138d761",
    # mlx-vlm 36494b4 resizes Phi-4-MM position embeddings with ATen's filter
    # and runs Mage-VL's norms and GELU in FP32.
    "mlx_vlm.models.phi4mm.vision": "mlx-vlm-36494b4",
    "mlx_vlm.models.mage_vl.vision": "mlx-vlm-36494b4",
    # oMLX's Muse Glimmer swaps the position grid axes of non-square images.
    "mlx_vlm.models.muse_glimmer.vision": "glimmer-position-ij-1",
    # Hy4 Flash blocks stored after a restore before #5534 hold wrong ranges.
    "omlx.patches.hy_v4.flash": "hy4-flash-ranges-1",
    "mlx_lm.models.llama4": "chunked-kv-blocks-1",
    "mlx_vlm.models.llama4.language": "chunked-kv-blocks-1",
}


_DEEPSEEK_V41_LANGUAGE_MODULE = "omlx.patches.deepseek_v41.language"

# mlx-lm Qwen3.5-family modules whose ``YarnRoPE`` comes from a context window
# past the native one (see ``omlx.patches.qwen35_yarn``).
_QWEN35_LM_MODULES = frozenset({"mlx_lm.models.qwen3_5", "mlx_lm.models.qwen3_next"})


def _yarn_revision(modules: list[Any]) -> str | None:
    """Tag the YaRN attention scaling of a Qwen3.5-family model, or None."""
    qwen35_lm = any(type(m).__module__ in _QWEN35_LM_MODULES for m in modules)
    for module in modules:
        name = type(module).__name__
        if name == "Qwen3_5RotaryEmbedding":
            scale = module.attention_scaling
        elif name == "YarnRoPE" and qwen35_lm:
            scale = module.mscale
        else:
            continue
        if scale != 1.0:
            return f"yarn-{float(scale)!r}"
    return None


def numerics_revision_for_model(model: Any) -> str | None:
    """Return the numerics revision of a loaded model, or None."""
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return None
    modules = list(modules())
    revisions = {
        _NUMERICS_REVISIONS[name]
        for module in modules
        if (name := type(module).__module__) in _NUMERICS_REVISIONS
    }
    if yarn := _yarn_revision(modules):
        revisions.add(yarn)
    # Set by cast_bf16_params_to_fp16: KV computed before the recast is bf16.
    revisions.update(
        "fp16-recast-lm" if getattr(module, "bf16_only_prefixes", ()) else "fp16-recast"
        for module in modules
        if getattr(module, "_omlx_fp16_recast", False)
    )
    # Set by apply_adapter: KV depends on the LoRA weights.
    revisions.update(
        f"lora-{signature}"
        for module in modules
        if (signature := getattr(module, "_omlx_lora_signature", None))
    )
    if any(
        type(module).__module__ == _DEEPSEEK_V41_LANGUAGE_MODULE
        and getattr(getattr(module, "_config", None), "ced_prefill", False)
        for module in modules
    ):
        revisions.add("ced-prefill-2")
    if any(
        type(module).__module__ == _DEEPSEEK_V41_LANGUAGE_MODULE
        and getattr(getattr(module, "_config", None), "bos_sink_guard", False)
        for module in modules
    ):
        revisions.add("bos-sink-guard-1")
    # A8 prefill computes KV from INT8 activations. apply_qwen35_oq_a8_patch
    # tags the modules of a model; DeepSeek V4.1 keeps the flag in its config.
    # MiniMax M3 tags its projections and expert banks (minimax_m3_compat.a8).
    if any(
        getattr(module, "_omlx_oq_a8_config", None) is not None
        or hasattr(module, "_omlx_a8_plan")
        or hasattr(module, "_omlx_minimax_a8_min_tokens")
        or hasattr(module, "_omlx_ml5_a8")
        or (
            type(module).__module__ == _DEEPSEEK_V41_LANGUAGE_MODULE
            and getattr(getattr(module, "_config", None), "a8_prefill", False)
        )
        for module in modules
    ):
        revisions.add("a8-prefill-1")
    if any(getattr(module, "kv_affine8", False) for module in modules):
        revisions.add("kv-affine8-1")
    return ",".join(sorted(revisions)) or None


def cache_signature_for(
    *,
    model_name: str,
    num_layers: int,
    block_size: int,
    layer_cache_types: list[str],
    turboquant_kv_bits: float | None = None,
    cachelist_subtypes: dict[str, list[str]] | None = None,
    gdn_sidecar_state_dtype: str | None = None,
) -> str:
    """Build the legacy/embedded cache compatibility signature.

    This is the public, stateless counterpart of
    :meth:`PagedSSDCacheManager.cache_signature_for`.  The manager method
    additionally stamps its configured payload layout and supplies its
    expected TurboQuant/CacheList values when those arguments are omitted.
    """
    return _cache_compat_signature(
        model_name=model_name,
        num_layers=num_layers,
        block_size=block_size,
        layer_cache_types=layer_cache_types,
        turboquant_kv_bits=turboquant_kv_bits,
        cachelist_subtypes=cachelist_subtypes,
        gdn_sidecar_state_dtype=gdn_sidecar_state_dtype,
    )


def _signature_turboquant_bits(cache_signature: str) -> float | None:
    """Extract ``turboquant_kv_bits`` from a stored signature, or None."""
    if not cache_signature:
        return None
    try:
        payload = json.loads(cache_signature)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        # Corrupted/foreign signature that parses as a JSON scalar or list.
        # Report "no recorded depth" instead of raising: an AttributeError
        # here would abort the whole stale-signature sweep.
        return None
    bits = payload.get("turboquant_kv_bits")
    if bits is None:
        return None
    try:
        return float(bits)
    except (TypeError, ValueError):
        return None


def _block_turboquant_bits(
    layer_cache_types: list[str] | None,
    layer_meta_states: list[tuple] | None,
) -> float | None:
    """Read the bit depth a block's own TurboQuant layers were packed at.

    TurboQuant meta_state is ``(offset, bits, seed, ...)`` — the same tuple
    the restore path reads back at reconstruction. Deriving the signature
    stamp from the block itself keeps it truthful even when the manager's
    expectation is stale or not yet learned.
    """
    if not layer_cache_types or not layer_meta_states:
        return None
    for i, cache_type in enumerate(layer_cache_types):
        if cache_type in _PACKED_CACHE_TYPES:
            bits_index = 1
        elif cache_type in _QSA_QUANTIZED_CACHE_TYPES:
            bits_index = 2
        else:
            continue
        if i >= len(layer_meta_states):
            continue
        meta_state = layer_meta_states[i]
        if isinstance(meta_state, (list, tuple)) and len(meta_state) >= 3:
            try:
                return float(meta_state[bits_index])
            except (TypeError, ValueError):
                return None
    return None


_CACHELIST_NON_SLICEABLE_SUB_CLASSES = frozenset(
    {
        "ArraysCache",
        "SizedArraysCache",
        "PoolingCache",
        "BatchPoolingCache",
        "RotatingKVCache",
        "BatchRotatingKVCache",
        "PrefillReadyRotatingKVCache",
        "BufferedRotatingKVCache",
    }
)

_ARRAYS_SUB_CLASSES = frozenset({"ArraysCache", "SizedArraysCache"})
_POOLING_SUB_CLASSES = frozenset({"PoolingCache", "BatchPoolingCache"})
# Keep boundary eligibility separate from signature subtype classification.
_PM_BOUNDARY_SUB_CLASSES = _ARRAYS_SUB_CLASSES | _POOLING_SUB_CLASSES
# Sliceable KV sub-cache classes inside a CacheList (4D sequence tensors).
# Shared with prefix_cache.cachelist_pm_member_plan (single source so the
# class-level expectation and the shape-level store plan cannot drift).
# QuantizedKVCache is deliberately absent: its state elements are tuples of
# packed/scale/bias arrays, so the 4D shape plan can never classify it as
# sliceable — listing it here would stamp an @pm expectation that stores can
# never satisfy, sweeping every block on each restart.
_PM_SLICEABLE_SUB_CLASSES = frozenset({"KVCache", "BatchKVCache"})

# Storage-layout token appended to a mixed CacheList layer's subtype
# descriptor when the layer uses per-member block storage. Part of the
# compatibility identity: legacy cumulative blocks lack the token, so the
# stale-signature sweep invalidates them instead of letting token-hash
# dedup keep splicing them into per-member chains (#2550 review).
_PM_LAYOUT_TOKEN = "@pm"


def cachelist_pm_class_eligible(sub_class_names: list[str]) -> bool:
    """Class-level eligibility for per-member CacheList block storage.

    True when every member is either a sliceable KV class or a boundary
    class (ArraysCache-style or PoolingCache), with at least one of each.
    Must stay in sync with ``prefix_cache.cachelist_pm_member_plan`` (which
    additionally checks live tensor shapes at store time).
    """
    if not sub_class_names:
        return False
    names = [str(n) for n in sub_class_names]
    has_slice = any(n in _PM_SLICEABLE_SUB_CLASSES for n in names)
    has_boundary = any(n in _PM_BOUNDARY_SUB_CLASSES for n in names)
    all_known = all(
        n in _PM_SLICEABLE_SUB_CLASSES or n in _PM_BOUNDARY_SUB_CLASSES for n in names
    )
    return has_slice and has_boundary and all_known


def _canonical_sub_name(name: Any) -> str:
    """Canonicalize one CacheList sub-cache class name for signatures."""
    canonical = _canonicalize_layer_cache_types([str(name or "")])
    return canonical[0] if canonical else ""


def _signature_cachelist_subtypes(cache_signature: str) -> dict | None:
    """Extract ``cachelist_subtypes`` from a stored signature, or None."""
    if not cache_signature:
        return None
    try:
        payload = json.loads(cache_signature)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    subtypes = payload.get("cachelist_subtypes")
    return subtypes if isinstance(subtypes, dict) else None


def _block_cachelist_subtypes(
    cache_data: list[Any] | None,
    layer_cache_types: list[str] | None,
    layer_meta_states: list[tuple] | None,
) -> dict[str, list[str]] | None:
    """Describe mixed CacheList layers' sub composition from block payload.

    Only layers whose composition contains a non-sliceable sub class are
    stamped, so signatures of KVCache-only CacheList models (GLM /
    deepseek_v32) stay byte-identical to the previous format. ArraysCache
    descriptors carry the slot count (``"ArraysCache:4"``), while pooling
    descriptors carry the logical state arity (``"PoolingCache:5"``).
    Both values are part of the persisted layout identity.
    """
    if not cache_data or not layer_cache_types:
        return None
    subtypes: dict[str, list[str]] = {}
    for i, cache_type in enumerate(layer_cache_types):
        if cache_type != "CacheList" or i >= len(cache_data):
            continue
        layer_data = cache_data[i]
        if not (
            isinstance(layer_data, tuple)
            and len(layer_data) == 2
            and layer_data[0] in ("__cache_list__", "__cache_list_pm__")
            and isinstance(layer_data[1], (list, tuple))
        ):
            continue
        meta_names: list[Any] = []
        if (
            layer_meta_states
            and i < len(layer_meta_states)
            and isinstance(layer_meta_states[i], (list, tuple))
            and len(layer_meta_states[i]) >= 1
            and isinstance(layer_meta_states[i][0], (list, tuple))
        ):
            meta_names = list(layer_meta_states[i][0])
        descriptors: list[str] = []
        has_non_sliceable = False
        for j, sub_tensor in enumerate(layer_data[1]):
            name = _canonical_sub_name(meta_names[j] if j < len(meta_names) else "")
            element_count = None
            is_pooling_delta = False
            if (
                isinstance(sub_tensor, tuple)
                and len(sub_tensor) >= 3
                and sub_tensor[0] == "__nstate__"
            ):
                if not name:
                    name = _canonical_sub_name(sub_tensor[1])
                if isinstance(sub_tensor[2], (list, tuple)):
                    element_count = len(sub_tensor[2])
                    is_pooling_delta = sub_tensor[1] == POOLING_CACHE_DELTA_CLASS
            elif isinstance(sub_tensor, (list, tuple)):
                element_count = len(sub_tensor)
            if name in _CACHELIST_NON_SLICEABLE_SUB_CLASSES:
                has_non_sliceable = True
            if name in _ARRAYS_SUB_CLASSES and element_count is not None:
                descriptors.append(f"ArraysCache:{element_count}")
            elif name in _POOLING_SUB_CLASSES and element_count is not None:
                logical_count = element_count - 1 if is_pooling_delta else element_count
                descriptors.append(f"{name}:{logical_count}")
            else:
                descriptors.append(name or "?")
        if descriptors and has_non_sliceable:
            if layer_data[0] == "__cache_list_pm__":
                descriptors.append(_PM_LAYOUT_TOKEN)
            subtypes[str(i)] = descriptors
    return subtypes or None


def cachelist_subtypes_from_cache_list(
    cache_list: list[Any] | tuple[Any, ...] | None,
) -> dict[str, list[str]] | None:
    """Describe mixed CacheList layers' sub composition from live caches.

    The live-model counterpart of ``_block_cachelist_subtypes`` — produces
    the expectation the manager compares stored blocks against. Stamps the
    same layers (composition contains a non-sliceable sub) with the same
    descriptor format.
    """
    if not cache_list:
        return None
    subtypes: dict[str, list[str]] = {}
    for i, cache_obj in enumerate(cache_list):
        sub_caches = getattr(cache_obj, "caches", None)
        if type(cache_obj).__name__ != "CacheList" or not sub_caches:
            continue
        descriptors: list[str] = []
        has_non_sliceable = False
        for sub in sub_caches:
            name = _canonical_sub_name(type(sub).__name__)
            if name in _CACHELIST_NON_SLICEABLE_SUB_CLASSES:
                has_non_sliceable = True
            if name in _ARRAYS_SUB_CLASSES:
                slots = getattr(sub, "cache", None)
                slot_count = len(slots) if isinstance(slots, list) else 0
                descriptors.append(f"ArraysCache:{slot_count}")
            elif name in _POOLING_SUB_CLASSES:
                state = getattr(sub, "state", ())
                state_count = len(state) if isinstance(state, (list, tuple)) else 0
                descriptors.append(f"{name}:{state_count}")
            else:
                descriptors.append(name or "?")
        if descriptors and has_non_sliceable:
            sub_names = [
                _canonical_sub_name(type(sub).__name__) for sub in sub_caches
            ]
            if cachelist_pm_class_eligible(sub_names):
                descriptors.append(_PM_LAYOUT_TOKEN)
            subtypes[str(i)] = descriptors
    return subtypes or None


def _clamp_rotating_meta_states(
    cache_data: list[Any],
    layer_cache_types: list[str] | None,
    layer_meta_states: list[tuple] | None,
) -> list[tuple] | None:
    """Clamp ``_idx`` to ``keys.shape[2]`` for RotatingKVCache layers.

    RotatingKVCache.meta_state is ``(keep, max_size, offset, _idx)``. When
    we save a snapshot, ``_idx`` must reflect the actual buffer length so
    the restored cache lands in case 1 of ``_temporal_order``. Older code
    paths could leave ``_idx == max_size`` after zero-padding the buffer;
    by clamping at write time we ensure newer blocks are always safe to
    restore.
    """
    if not layer_meta_states or not layer_cache_types:
        return layer_meta_states

    clamped: list[tuple] = []
    for i, meta in enumerate(layer_meta_states):
        if (
            i < len(layer_cache_types)
            and layer_cache_types[i] in _ROTATING_CACHE_TYPES
            and meta
            and len(meta) >= 4
            and i < len(cache_data)
        ):
            layer_data = cache_data[i]
            seq_len: int | None = None
            if (
                isinstance(layer_data, tuple)
                and len(layer_data) == 2
                and not (
                    isinstance(layer_data[0], str) and layer_data[0].startswith("__")
                )
            ):
                keys = layer_data[0]
                if hasattr(keys, "shape") and len(keys.shape) >= 3:
                    seq_len = int(keys.shape[2])
            if seq_len is not None:
                try:
                    keep, max_size, offset, idx = meta[:4]
                    idx_int = int(idx)
                    if idx_int > seq_len:
                        clamped.append((keep, max_size, offset, str(seq_len)))
                        continue
                except (TypeError, ValueError):
                    pass
        clamped.append(meta)
    return clamped


def _has_zero_dim(tensor: Any) -> bool:
    """Check if a tensor has any zero-dimension axis (unsupported by safetensors)."""
    return hasattr(tensor, "shape") and any(d == 0 for d in tensor.shape)


def _encode_shape(shape) -> str:
    """Encode tensor shape as comma-separated string for safetensors metadata."""
    return ",".join(str(d) for d in shape)


def _decode_shape(shape_str: str) -> tuple:
    """Decode shape string back to tuple of ints."""
    return tuple(int(d) for d in shape_str.split(","))


def _store_nstate_elements_flat(
    arrays: dict[str, Any],
    cache_list_meta: dict[str, str],
    prefix: str,
    elements,
) -> None:
    """Write N elements as ``{prefix}_state_{k}`` keys with a
    ``{prefix}_state_count`` count marker. Zero-dim shapes are
    preserved via ``{prefix}_state_{k}_zero_dim``. Composite
    elements (a bare tuple/list or a nested ``__nstate__``
    marker) recurse under a ``{elem_key}`` sub-prefix and record
    a ``{elem_key}_nested`` marker; the flat ``{elem_key}``
    tensor is deliberately omitted so an older reader hits its
    ``Missing {elem_key} in arrays`` path and skips the block.

    Module-level on purpose — same recursive-closure cycle bug as
    ``_load_nstate_flat`` (see that docstring).
    """
    cache_list_meta[f"{prefix}_state_count"] = str(len(elements))
    for k, elem in enumerate(elements):
        elem_key = f"{prefix}_state_{k}"
        if elem is None:
            # None placeholder — store an empty marker tensor
            # and a sentinel zero_dim entry so the loader can
            # restore None instead of materializing zeros.
            arrays[elem_key] = mx.zeros((1,))
            cache_list_meta[f"{elem_key}_none"] = "1"
        elif _has_zero_dim(elem):
            arrays[elem_key] = mx.zeros((1,), dtype=elem.dtype)
            cache_list_meta[f"{elem_key}_zero_dim"] = _encode_shape(elem.shape)
        elif (
            isinstance(elem, tuple)
            and len(elem) >= 2
            and isinstance(elem[0], str)
            and elem[0] == "__nstate__"
        ):
            # Nested ``('__nstate__', class_name, [sub...])``
            # marker — recurse, no flat tensor written.
            cache_list_meta[f"{elem_key}_nested"] = "nstate"
            sub_class = elem[1] if len(elem) >= 2 else None
            sub_elements = elem[2] if len(elem) >= 3 else []
            if sub_class:
                cache_list_meta[f"{elem_key}_state_class_name"] = sub_class
            _store_nstate_elements_flat(arrays, cache_list_meta, elem_key, sub_elements)
        elif isinstance(elem, (tuple, list)):
            # Bare tuple/list of sub-elements — recurse, no flat
            # tensor written.
            cache_list_meta[f"{elem_key}_nested"] = "tuple"
            _store_nstate_elements_flat(arrays, cache_list_meta, elem_key, list(elem))
        else:
            if not isinstance(elem, mx.array):
                raise TypeError(
                    f"unsupported non-array nstate element "
                    f"{elem_key}: {type(elem).__name__}"
                )
            arrays[elem_key] = elem


def _load_nstate_flat(
    arrays: dict[str, Any],
    file_metadata: dict[str, str],
    prefix: str,
    fallback_class: str | None,
) -> tuple | None:
    """Read either V3 ``state_count`` keys or V2 ``keys``/``values``
    polyfill at ``prefix``. Returns ``('__nstate__', class_name, elements)``
    on success or None on missing tensors.

    Module-level on purpose: the previous nested-closure version formed a
    self-referential cycle (recursive closure) that captured ``arrays`` —
    hundreds of MB of KV tensors — and only gen-2 gc could free it.
    """
    count_key = f"{prefix}_state_count"
    class_name = None
    if file_metadata:
        class_name = file_metadata.get(f"{prefix}_state_class_name")
    if class_name is None:
        class_name = fallback_class

    elements: list[Any] = []
    if file_metadata and count_key in file_metadata:
        # V3 path
        try:
            count = int(file_metadata[count_key])
        except (ValueError, TypeError):
            return None
        for k in range(count):
            elem_key = f"{prefix}_state_{k}"
            none_marker = f"{elem_key}_none"
            zd_marker = f"{elem_key}_zero_dim"
            nested_marker = f"{elem_key}_nested"
            if file_metadata and none_marker in file_metadata:
                elements.append(None)
                continue
            if file_metadata and nested_marker in file_metadata:
                # Composite element — recurse, then restore the same
                # shape it had on save (bare tuple vs __nstate__).
                sub = _load_nstate_flat(arrays, file_metadata, elem_key, None)
                if sub is None:
                    return None
                if file_metadata[nested_marker] == "tuple":
                    elements.append(tuple(sub[2]))
                elif file_metadata[nested_marker] == "nstate":
                    # Explicit marker on write — preserve the full
                    # ('__nstate__', class_name, elements) as-is;
                    # never unwrap (would drop the marker/class_name).
                    elements.append(sub)
                else:
                    # Corrupt/unknown nested marker — fail closed.
                    return None
                continue
            if elem_key not in arrays:
                logger.error(f"Missing {elem_key} in arrays")
                return None
            if file_metadata and zd_marker in file_metadata:
                elements.append(
                    mx.zeros(
                        _decode_shape(file_metadata[zd_marker]),
                        dtype=arrays[elem_key].dtype,
                    )
                )
            else:
                elements.append(arrays[elem_key])
    else:
        # V2 polyfill: legacy ``{prefix}_keys`` / ``{prefix}_values``.
        keys_key = f"{prefix}_keys"
        values_key = f"{prefix}_values"
        if keys_key not in arrays or values_key not in arrays:
            return None
        k_zd = f"{prefix}_keys_zero_dim"
        v_zd = f"{prefix}_values_zero_dim"
        if file_metadata and k_zd in file_metadata:
            elements.append(mx.zeros(_decode_shape(file_metadata[k_zd])))
        else:
            elements.append(arrays[keys_key])
        if file_metadata and v_zd in file_metadata:
            elements.append(mx.zeros(_decode_shape(file_metadata[v_zd])))
        else:
            elements.append(arrays[values_key])
    return ("__nstate__", class_name, elements)


# --- Safetensors dtype mapping for background-thread-safe serialization ---
# These mappings enable writing safetensors files without any mx/Metal API,
# bypassing the bfloat16 limitation that blocked PR #16 v2 (numpy doesn't
# support bfloat16, but safetensors format natively does via "BF16" dtype).

_MX_TO_ST_DTYPE: dict[Any, str] = {}
_ST_TO_MX_DTYPE: dict[str, Any] = {}
_ST_DTYPE_TO_NP: dict[str, Any] = {}

if HAS_MLX:
    _MX_TO_ST_DTYPE = {
        mx.float16: "F16",
        mx.float32: "F32",
        mx.bfloat16: "BF16",
        mx.int8: "I8",
        mx.int16: "I16",
        mx.int32: "I32",
        mx.int64: "I64",
        mx.uint8: "U8",
        mx.uint16: "U16",
        mx.uint32: "U32",
        mx.uint64: "U64",
        mx.bool_: "BOOL",
    }
    _ST_TO_MX_DTYPE = {v: k for k, v in _MX_TO_ST_DTYPE.items()}

_ST_DTYPE_TO_NP = {
    "F16": np.float16,
    "F32": np.float32,
    "BF16": np.uint16,  # bfloat16 handled via uint16 view
    "I8": np.int8,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "U16": np.uint16,
    "U32": np.uint32,
    "U64": np.uint64,
    "BOOL": np.bool_,
}


_TQ_STATE_TYPES: dict[str, Any] | None = None
_TQ_MSE_STATE_CLS: Any = None
_UNPARSED_META = object()


def _get_tq_state_types() -> tuple[dict[str, Any], Any]:
    global _TQ_STATE_TYPES, _TQ_MSE_STATE_CLS
    if _TQ_STATE_TYPES is None:
        from ..turboquant_kv import (
            TurboQuantMSEState,
            TurboQuantPolarProdState,
            TurboQuantPolarState,
            TurboQuantProdState,
            TurboQuantSplitState,
        )

        _TQ_MSE_STATE_CLS = TurboQuantMSEState
        _TQ_STATE_TYPES = {
            "TurboQuantMSEState": TurboQuantMSEState,
            "TurboQuantProdState": TurboQuantProdState,
            "TurboQuantPolarState": TurboQuantPolarState,
            "TurboQuantPolarProdState": TurboQuantPolarProdState,
            "TurboQuantSplitState": TurboQuantSplitState,
        }
    return _TQ_STATE_TYPES, _TQ_MSE_STATE_CLS


def _extract_tensor_bytes(
    arr: mx.array, *, destination: memoryview | None = None
) -> tuple[bytes | memoryview, str, list[int]]:
    """Extract raw bytes from an mx.array.

    Materialize the array at this last-mile boundary before touching the
    Python buffer protocol. ``store_cache`` may create lazy block slices,
    clones, or placeholder arrays after scheduler-side pre-eval collection,
    and ``memoryview(arr)`` would otherwise trigger an implicit eval from the
    background cache-store worker thread.

    For bfloat16 arrays, uses view(uint16) since the buffer protocol does
    not support bfloat16 directly. Materialize the view as well so the raw
    buffer read never becomes an implicit MLX eval.

    Args:
        arr: MLX array to serialize.
        destination: Optional writable byte buffer to copy into.

    Returns:
        Tuple of (raw_bytes, safetensors_dtype_string, shape_list).
    """
    dtype_str = _MX_TO_ST_DTYPE[arr.dtype]
    shape = list(arr.shape)
    buf_arr = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    mx.eval(buf_arr)
    source = memoryview(cast(Any, buf_arr))
    if destination is None:
        return bytes(source), dtype_str, shape
    if source.nbytes and source.c_contiguous:
        destination[:] = source.cast("B")
    else:
        destination[:] = source.tobytes()
    return destination.toreadonly(), dtype_str, shape


def _extract_tensors_bytes(
    arrays: dict[str, Any],
) -> dict[str, tuple[bytes, str, list[int]]]:
    """Batch-materialize all arrays and extract raw bytes under the Metal buffer lock."""
    if not arrays:
        return {}
    values = list(arrays.values())
    with _mx_buffer_access_lock:
        if _HAS_NATIVE_TENSOR_BYTES:
            raws = _quant_fast.extract_tensors_bytes(values)
        else:
            views = [
                arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
                for arr in values
            ]
            mx.eval(*views)
            raws = [bytes(memoryview(view)) for view in views]
    return {
        name: (raw, _MX_TO_ST_DTYPE[arr.dtype], list(arr.shape))
        for (name, arr), raw in zip(arrays.items(), raws)
    }


def _extract_tensors_bytes_batch(
    arrays: dict[str, Any],
) -> dict[str, tuple[bytes, str, list[int]]]:
    """Batch-materialize all arrays in one mx.eval call and extract raw bytes."""
    return _extract_tensors_bytes(arrays)


def _extract_tensors_bytes_multi_block(
    blocks_arrays: list[dict[str, Any]],
) -> list[dict[str, tuple[bytes, str, list[int]]]]:
    """Batch-materialize arrays across multiple blocks in one mx.eval call."""
    if not blocks_arrays:
        return []
    per_block_meta: list[list[tuple[str, str, list[int]]]] = []
    values: list[Any] = []
    for arrays in blocks_arrays:
        block_meta: list[tuple[str, str, list[int]]] = []
        for name, arr in arrays.items():
            block_meta.append((name, _MX_TO_ST_DTYPE[arr.dtype], list(arr.shape)))
            values.append(arr)
        per_block_meta.append(block_meta)
    if not values:
        return [{} for _ in blocks_arrays]
    with _mx_buffer_access_lock:
        if _HAS_NATIVE_TENSOR_BYTES:
            raws = _quant_fast.extract_tensors_bytes(values)
        else:
            views = [
                arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
                for arr in values
            ]
            mx.eval(*views)
            raws = [bytes(memoryview(view)) for view in views]
    out: list[dict[str, tuple[bytes, str, list[int]]]] = []
    cursor = 0
    for block_meta in per_block_meta:
        block_raw: dict[str, tuple[bytes, str, list[int]]] = {}
        for name, dtype_str, shape in block_meta:
            block_raw[name] = (raws[cursor], dtype_str, shape)
            cursor += 1
        out.append(block_raw)
    return out


def _restore_tensor_from_bytes(
    raw: bytes | memoryview, dtype_str: str, shape: list[int]
) -> mx.array:
    """Restore an mx.array from raw bytes extracted by _extract_tensor_bytes.

    No Metal API required — uses numpy as intermediary.

    Args:
        raw: Raw tensor bytes.
        dtype_str: Safetensors dtype string (e.g., "F16", "BF16").
        shape: Tensor shape as list of ints.

    Returns:
        Restored mx.array with correct dtype and shape.
    """
    np_dtype = _ST_DTYPE_TO_NP[dtype_str]
    np_arr = np.frombuffer(raw, dtype=np_dtype)
    arr = mx.array(np_arr)
    if dtype_str == "BF16":
        arr = arr.view(mx.bfloat16)
    return arr.reshape(shape)


def _fsync_parent_dir(path: str | Path) -> None:
    """Fsync the containing directory after a rename/replace into it.

    POSIX doesn't guarantee a rename survives a crash until the directory
    entry itself is flushed -- the renamed file can revert to its prior
    name (or the new name can point at nothing) even though the rename
    call returned success. Cheap relative to the write itself (one flush
    of already-cached directory metadata, no data to flush), so applied
    at every writer that promotes a temp file into place.
    """
    dir_path = os.path.dirname(str(path)) or "."
    try:
        dir_fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _unique_tmp_path(file_path: Path) -> Path:
    """Build a per-writer temp path for ``file_path``.

    A shared ``<stem>_tmp`` name lets two writers of one block interleave
    their bytes in a single file.
    """
    return file_path.with_name(
        f"{file_path.stem}_tmp_{uuid.uuid4().hex[:8]}.safetensors"
    )


def _write_safetensors_no_mx(
    path: str,
    tensors_raw: dict[str, tuple[bytes | memoryview, str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a safetensors file without any mx/Metal API calls.

    Safe to call from background threads. Produces files fully compatible
    with mx.load(path, return_metadata=True).

    The safetensors binary format:
      [8 bytes: header_size as little-endian uint64]
      [header_size bytes: JSON header]
      [remaining bytes: concatenated tensor data]

    Args:
        path: Output file path (must include .safetensors extension).
        tensors_raw: Dict of {name: (raw_bytes, dtype_str, shape)}.
        metadata: Optional string-to-string metadata dict.

    Returns:
        Total file size in bytes.
    """
    offset = 0
    header_tensors = {}
    all_data = []

    for name, (raw, dtype_str, shape) in tensors_raw.items():
        header_tensors[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        all_data.append(raw)
        offset += len(raw)

    header_dict = dict(header_tensors)
    if metadata:
        header_dict["__metadata__"] = metadata

    header_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    # Safetensors spec: header must be 8-byte aligned
    pad = (8 - len(header_json) % 8) % 8
    header_json += b" " * pad

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for d in all_data:
            f.write(d)
        # Durable before any caller renames this file into place (all four
        # call sites across paged_ssd_cache.py and boundary_snapshot_store.py
        # write to a *_tmp.safetensors path and rename/replace it into the
        # final name right after this returns). Without this, a crash or
        # power loss between close() and the rename can leave the temp file's
        # data only in the OS page cache -- the rename still lands, but the
        # file it points at can read back as truncated/zero-filled garbage.
        f.flush()
        os.fsync(f.fileno())

    return 8 + len(header_json) + offset


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_VALID_SAFETENSORS_DTYPES = frozenset(_ST_DTYPE_TO_NP) | frozenset(
    {"F64", "F8_E4M3", "F8_E5M2"}
)


def _read_safetensors_metadata_no_mx(
    file_path: Path | str,
) -> tuple[dict[str, str], os.stat_result] | None:
    """Read and validate safetensors __metadata__ without calling mx.load."""
    try:
        with open(file_path, "rb") as f:
            file_stat = os.fstat(f.fileno())
            size_bytes = f.read(8)
            if len(size_bytes) != 8:
                return None
            (header_size,) = struct.unpack("<Q", size_bytes)
            if (
                header_size == 0
                or header_size > _MAX_SAFETENSORS_HEADER_BYTES
                or 8 + header_size > file_stat.st_size
            ):
                return None
            header_bytes = f.read(header_size)
            if len(header_bytes) != header_size:
                return None
        header = json.loads(header_bytes)
    except (OSError, ValueError, struct.error):
        return None

    if type(header) is not dict:
        return None

    metadata = header.pop("__metadata__", None)
    if type(metadata) is not dict:
        return None
    for val in metadata.values():
        if type(val) is not str:
            return None

    if not header:
        return None

    payload_size = file_stat.st_size - (8 + header_size)
    for info in header.values():
        if type(info) is not dict:
            return None
        dtype = info.get("dtype")
        if type(dtype) is not str or dtype not in _VALID_SAFETENSORS_DTYPES:
            return None
        shape = info.get("shape")
        if type(shape) is not list or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            return None
        offsets = info.get("data_offsets")
        if type(offsets) is not list or len(offsets) != 2:
            return None
        start, end = offsets
        if (
            type(start) is not int
            or type(end) is not int
            or not (0 <= start <= end <= payload_size)
        ):
            return None

    return metadata, file_stat


@dataclass
class PagedSSDBlockMetadata:
    """
    Metadata for a block stored on SSD.

    Attributes:
        block_hash: Content hash (SHA256) for identification
        file_path: Full path to safetensors file
        file_size: Size in bytes
        token_count: Number of tokens in this block
        created_at: Timestamp when saved
        last_access: Last access time for LRU tracking
        num_layers: Number of model layers
        model_name: Model name for cache isolation between different models
        block_size: Paged cache block size that created this block
        cache_signature: Compatibility signature for the saved cache layout
        layer_cache_types: Per-layer cache type names (e.g., ["KVCache", "ArraysCache"])
        layer_meta_states: Per-layer meta_state tuples for reconstruction
    """

    block_hash: bytes
    file_path: Path
    file_size: int
    token_count: int
    created_at: float
    last_access: float
    num_layers: int
    model_name: str = ""
    block_size: int = 0
    cache_signature: str = ""
    layer_cache_types: list[str] | None = None
    layer_meta_states: list[tuple] | None = None
    # Chain parent and tail marker; a tail is found through its parent.
    parent_hash: bytes | None = None
    tail_terminal: bool = False
    mtime_ns: int = 0
    ctime_ns: int = 0
    format_version: str = ""

    def __copy__(self) -> PagedSSDBlockMetadata:
        return PagedSSDBlockMetadata(
            self.block_hash,
            self.file_path,
            self.file_size,
            self.token_count,
            self.created_at,
            self.last_access,
            self.num_layers,
            self.model_name,
            self.block_size,
            self.cache_signature,
            self.layer_cache_types,
            self.layer_meta_states,
            self.parent_hash,
            self.tail_terminal,
            self.mtime_ns,
            self.ctime_ns,
            self.format_version,
        )

    def touch(self) -> None:
        """Update last access time."""
        self.last_access = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "block_hash": self.block_hash.hex(),
            "file_path": str(self.file_path),
            "file_size": self.file_size,
            "token_count": self.token_count,
            "created_at": self.created_at,
            "last_access": self.last_access,
            "num_layers": self.num_layers,
            "model_name": self.model_name,
            "block_size": self.block_size,
            "cache_signature": self.cache_signature,
        }
        if self.layer_cache_types:
            result["layer_cache_types"] = self.layer_cache_types
        if self.layer_meta_states:
            # Convert tuples to lists for JSON serialization
            result["layer_meta_states"] = [list(m) for m in self.layer_meta_states]
        if self.parent_hash is not None:
            result["parent_hash"] = self.parent_hash.hex()
        if self.tail_terminal:
            result["tail_terminal"] = True
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PagedSSDBlockMetadata:
        """Create from dictionary."""
        # Parse layer_meta_states back to tuples
        layer_meta_states = None
        if "layer_meta_states" in data and data["layer_meta_states"]:
            layer_meta_states = [tuple(m) for m in data["layer_meta_states"]]

        return cls(
            block_hash=bytes.fromhex(data["block_hash"]),
            file_path=Path(data["file_path"]),
            file_size=data["file_size"],
            token_count=data["token_count"],
            created_at=data["created_at"],
            last_access=data["last_access"],
            num_layers=data["num_layers"],
            model_name=data.get("model_name", ""),
            block_size=data.get("block_size", 0),
            cache_signature=data.get("cache_signature", ""),
            layer_cache_types=data.get("layer_cache_types"),
            layer_meta_states=layer_meta_states,
            parent_hash=(
                bytes.fromhex(data["parent_hash"]) if data.get("parent_hash") else None
            ),
            tail_terminal=bool(data.get("tail_terminal", False)),
        )


class PagedSSDCacheIndex:
    """
    In-memory index of SSD cache files.

    Provides O(1) lookup by block_hash and LRU tracking for size management.
    Thread-safe for concurrent access.
    """

    def __init__(
        self, max_size_bytes: int, directory: PagedSSDCacheIndex | None = None
    ):
        """
        Initialize the SSD cache index.

        Args:
            max_size_bytes: Maximum total size of SSD cache files.
            directory: Index of every block file in the cache directory. It
                receives each change and drops removed blocks from all views.
        """
        self._index: dict[bytes, PagedSSDBlockMetadata] = {}
        self._lru: OrderedDict[bytes, float] = OrderedDict()
        self._children: Counter[bytes | None] = Counter()
        self._total_size: int = 0
        self._max_size: int = max_size_bytes
        self._directory = directory
        self._views: weakref.WeakSet[PagedSSDCacheIndex] = weakref.WeakSet()
        self._active_scan_evictions: list[set[bytes]] = []
        self._lock = threading.RLock() if directory is None else directory._lock
        if directory is not None:
            with self._lock:
                directory._views.add(self)

    def register_scan_evictions(self) -> set[bytes]:
        """Register a set that records hashes removed during an active scan."""
        evicted: set[bytes] = set()
        with self._lock:
            self._active_scan_evictions.append(evicted)
        return evicted

    def unregister_scan_evictions(self, evicted: set[bytes]) -> None:
        """Unregister a scan eviction set previously returned by register_scan_evictions."""
        with self._lock, contextlib.suppress(ValueError):
            self._active_scan_evictions.remove(evicted)

    def add(
        self, metadata: PagedSSDBlockMetadata, *, sync_directory: bool = True
    ) -> None:
        """
        Add a block to the index.

        Args:
            metadata: Block metadata to add.
            sync_directory: When False, assume the directory index already
                tracks this block and skip re-adding it if still present.
        """
        with self._lock:
            if (
                not sync_directory
                and self._directory is not None
                and metadata.block_hash not in self._directory._index
            ):
                return
            # Remove existing entry if present
            if metadata.block_hash in self._index:
                old_meta = self._index[metadata.block_hash]
                self._total_size -= old_meta.file_size
                del self._lru[metadata.block_hash]
                self._drop_child(old_meta.parent_hash)

            self._index[metadata.block_hash] = metadata
            self._lru[metadata.block_hash] = metadata.last_access
            self._children[metadata.parent_hash] += 1
            self._total_size += metadata.file_size
            if self._active_scan_evictions:
                for evicted_set in self._active_scan_evictions:
                    evicted_set.discard(metadata.block_hash)
            if sync_directory and self._directory is not None:
                # Each index adjusts its own total from its own entry's size.
                self._directory.add(copy.copy(metadata))

    def _drop_child(self, parent_hash: bytes | None) -> None:
        self._children[parent_hash] -= 1
        if not self._children[parent_hash]:
            del self._children[parent_hash]

    def add_batch(
        self,
        entries: list[tuple[PagedSSDBlockMetadata, bool]],
        evicted: set[bytes] | None = None,
    ) -> int:
        """Bulk-insert ``(metadata, sync_directory)`` entries under one lock pass.

        Preserves the exact lock ordering (``_directory._lock`` before
        ``self._lock``) and skips entries whose hash was concurrently evicted
        while scanning. Returns the number of entries added to ``self``.
        """
        if not entries:
            return 0
        directory = self._directory
        added = 0
        dir_ctx = directory._lock if directory is not None else contextlib.nullcontext()
        with dir_ctx, self._lock:
            self_index = self._index
            self_lru = self._lru
            self_evictions = self._active_scan_evictions
            dir_index = directory._index if directory is not None else None
            dir_lru = directory._lru if directory is not None else None
            dir_evictions = (
                directory._active_scan_evictions if directory is not None else None
            )
            for metadata, sync_directory in entries:
                bh = metadata.block_hash
                if sync_directory and evicted and bh in evicted:
                    continue
                if not sync_directory and dir_index is not None and bh not in dir_index:
                    continue
                old_meta = self_index.get(bh)
                if old_meta is not None:
                    self._total_size -= old_meta.file_size
                    del self_lru[bh]
                    self._drop_child(old_meta.parent_hash)
                self_index[bh] = metadata
                self_lru[bh] = metadata.last_access
                self._children[metadata.parent_hash] += 1
                self._total_size += metadata.file_size
                if self_evictions:
                    for evicted_set in self_evictions:
                        evicted_set.discard(bh)
                if sync_directory and directory is not None:
                    assert dir_index is not None and dir_lru is not None
                    old_dir = dir_index.get(bh)
                    if old_dir is not None:
                        directory._total_size -= old_dir.file_size
                        del dir_lru[bh]
                        directory._drop_child(old_dir.parent_hash)
                    dir_meta = metadata.__copy__()
                    dir_index[bh] = dir_meta
                    dir_lru[bh] = dir_meta.last_access
                    directory._children[dir_meta.parent_hash] += 1
                    directory._total_size += dir_meta.file_size
                    if dir_evictions:
                        for evicted_set in dir_evictions:
                            evicted_set.discard(bh)
                added += 1
        return added

    def sort_lru_by_last_access(self) -> None:
        """Restore LRU ordering from each entry's last access timestamp."""
        with self._lock:
            idx = self._index
            items = [(bh, idx[bh].last_access) for bh in self._lru if bh in idx]
            items.sort(key=operator.itemgetter(1))
            self._lru = OrderedDict(items)

    def get(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        """
        Get block metadata by hash.

        Args:
            block_hash: Block content hash.

        Returns:
            PagedSSDBlockMetadata if found, None otherwise.
        """
        with self._lock:
            return self._index.get(block_hash)

    def remove(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        """
        Remove a block from the index.

        Args:
            block_hash: Block content hash.

        Returns:
            Removed metadata if found, None otherwise.
        """
        with self._lock:
            if block_hash not in self._index:
                return None

            metadata = self._index.pop(block_hash)
            del self._lru[block_hash]
            self._drop_child(metadata.parent_hash)
            self._total_size -= metadata.file_size
            if self._active_scan_evictions:
                for evicted_set in self._active_scan_evictions:
                    evicted_set.add(block_hash)
            if self._directory is not None:
                self._directory.remove(block_hash)
            for view in self._views:
                view.remove(block_hash)
            return metadata

    def touch(self, block_hash: bytes) -> None:
        """
        Update last access time (move to end of LRU).

        Args:
            block_hash: Block content hash.
        """
        with self._lock:
            if block_hash in self._index:
                self._index[block_hash].touch()
                self._lru.move_to_end(block_hash)
                self._lru[block_hash] = self._index[block_hash].last_access
                if self._directory is not None:
                    self._directory.touch(block_hash)

    def get_lru_entries(self, count: int) -> list[PagedSSDBlockMetadata]:
        """
        Get least recently used entries.

        Args:
            count: Maximum number of entries to return.

        Returns:
            List of LRU metadata entries.
        """
        if count <= 0:
            return []
        with self._lock:
            result = []
            for block_hash in itertools.islice(self._lru, count):
                meta = self._index.get(block_hash)
                if meta is not None:
                    result.append(meta)
            return result

    def lru_leaf(self, keep: tuple[bytes, ...] = ()) -> PagedSSDBlockMetadata | None:
        """Least recently used block that no indexed block continues.

        A prefix match starts at the root and stops at the first miss, so a
        chain is evicted from its tail. A block in ``keep`` is never returned.
        """
        with self._lock:
            for block_hash in self._lru:
                if block_hash not in keep and block_hash not in self._children:
                    return self._index[block_hash]
            return None

    def contains(self, block_hash: bytes) -> bool:
        """Check if block exists in index."""
        with self._lock:
            return block_hash in self._index

    def view_of(self, block_hash: bytes) -> PagedSSDCacheIndex:
        """Return a view that holds the block, or this index."""
        with self._lock:
            return next((v for v in self._views if v.contains(block_hash)), self)

    @property
    def total_size(self) -> int:
        """Get total size of indexed files."""
        with self._lock:
            return self._total_size

    @property
    def max_size(self) -> int:
        """Get maximum allowed size."""
        return self._max_size

    @property
    def count(self) -> int:
        """Get number of indexed blocks."""
        with self._lock:
            return len(self._index)

    def update_file_size(self, block_hash: bytes, actual_size: int) -> None:
        """Update file size for a block after background write completes.

        Args:
            block_hash: Block content hash.
            actual_size: Actual file size in bytes.
        """
        with self._lock:
            entry = self._index.get(block_hash)
            if entry is not None:
                self._total_size += actual_size - entry.file_size
                entry.file_size = actual_size
                if self._directory is not None:
                    self._directory.update_file_size(block_hash, actual_size)

    def get_all_hashes(self) -> list[bytes]:
        """Get all indexed block hashes."""
        with self._lock:
            return list(self._index.keys())

    def get_all_metadata(self) -> list[PagedSSDBlockMetadata]:
        """Get a snapshot of all indexed block metadata."""
        with self._lock:
            return list(self._index.values())


@dataclass
class GDNCheckpointMetadata:
    """Metadata for a durable GDN checkpoint sidecar.

    Sidecars intentionally have no safetensors payload inspection path.  The
    source hash and signature digest are encoded in the directory/file name;
    size and LRU state come from ``stat`` and are kept in this in-memory index.
    The descriptive fields are retained for the lifetime of the manager for
    diagnostics, but are not required to restore the sidecar.
    """

    source_block_hash: bytes
    cache_signature_digest: str
    file_path: Path
    file_size: int
    token_count: int
    model_name: str
    block_size: int
    created_at: float
    last_access: float
    mtime_ns: int = 0
    ctime_ns: int = 0

    @property
    def key(self) -> tuple[str, bytes]:
        return (self.cache_signature_digest, self.source_block_hash)

    def touch(self) -> None:
        self.last_access = time.time()


@dataclass(frozen=True)
class GDNCheckpointLookup:
    """Resolved recurrent sidecar plus the namespace decision that found it."""

    file_path: Path
    requested_state_dtype: str
    effective_state_codec: str
    used_legacy_fp32_fallback: bool


class GDNCheckpointIndex:
    """Thread-safe size/LRU index for durable GDN sidecar files."""

    def __init__(self, max_size_bytes: int):
        self._index: dict[tuple[str, bytes], GDNCheckpointMetadata] = {}
        self._lru: OrderedDict[tuple[str, bytes], float] = OrderedDict()
        self._total_size = 0
        self._max_size = max_size_bytes
        self._lock = threading.RLock()

    def add(self, metadata: GDNCheckpointMetadata) -> None:
        with self._lock:
            key = metadata.key
            old = self._index.pop(key, None)
            if old is not None:
                self._total_size -= old.file_size
                self._lru.pop(key, None)
            self._index[key] = metadata
            self._lru[key] = metadata.last_access
            self._total_size += metadata.file_size

    def get(
        self, source_block_hash: bytes, cache_signature_digest: str
    ) -> GDNCheckpointMetadata | None:
        with self._lock:
            return self._index.get((cache_signature_digest, source_block_hash))

    def remove(
        self, source_block_hash: bytes, cache_signature_digest: str
    ) -> GDNCheckpointMetadata | None:
        with self._lock:
            key = (cache_signature_digest, source_block_hash)
            metadata = self._index.pop(key, None)
            if metadata is None:
                return None
            self._lru.pop(key, None)
            self._total_size -= metadata.file_size
            return metadata

    def remove_key(
        self, key: tuple[str, bytes]
    ) -> GDNCheckpointMetadata | None:
        with self._lock:
            metadata = self._index.pop(key, None)
            if metadata is None:
                return None
            self._lru.pop(key, None)
            self._total_size -= metadata.file_size
            return metadata

    def touch(self, source_block_hash: bytes, cache_signature_digest: str) -> None:
        with self._lock:
            key = (cache_signature_digest, source_block_hash)
            metadata = self._index.get(key)
            if metadata is None:
                return
            metadata.touch()
            self._lru.move_to_end(key)
            self._lru[key] = metadata.last_access

    def get_lru_entries(self, count: int) -> list[GDNCheckpointMetadata]:
        if count <= 0:
            return []
        with self._lock:
            result = []
            for key in itertools.islice(self._lru, count):
                metadata = self._index.get(key)
                if metadata is not None:
                    result.append(metadata)
            return result

    def lru_entry(self, keep: tuple[bytes, ...] = ()) -> GDNCheckpointMetadata | None:
        """Least recently used sidecar of a block outside ``keep``."""
        with self._lock:
            for key in self._lru:
                if key[1] not in keep:
                    return self._index[key]
            return None

    def sort_lru_by_last_access(self) -> None:
        with self._lock:
            self._lru = OrderedDict(
                sorted(
                    (
                        (key, self._index[key].last_access)
                        for key in self._lru
                        if key in self._index
                    ),
                    key=lambda item: (item[1], item[0][0], item[0][1]),
                )
            )

    def contains(self, source_block_hash: bytes, cache_signature_digest: str) -> bool:
        with self._lock:
            return (cache_signature_digest, source_block_hash) in self._index

    @property
    def total_size(self) -> int:
        with self._lock:
            return self._total_size

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._index)

    def get_all_keys(self) -> list[tuple[str, bytes]]:
        with self._lock:
            return list(self._index)

    def get_all_metadata(self) -> list[GDNCheckpointMetadata]:
        with self._lock:
            return list(self._index.values())


@dataclass
class _HotCacheBudgetEntry:
    owner: Any
    block_hash: bytes
    size_bytes: int
    parent_hash: bytes | None = None
    rooted: bool = True
    order: int = 0


class SharedHotCacheBudget:
    """Process-wide byte budget for hot cache entries across cache managers."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._entries: OrderedDict[tuple[int, bytes], _HotCacheBudgetEntry] = (
            OrderedDict()
        )
        # Entries per parent.
        self._children: Counter[tuple[int, bytes | None]] = Counter()
        self._leaf_heap: list[tuple[int, tuple[int, bytes]]] = []
        self._next_order = 0
        self._min_order = 0
        self._total_bytes = 0
        self._lock = threading.RLock()

    @staticmethod
    def _key(owner: Any, block_hash: bytes) -> tuple[int, bytes]:
        return (id(owner), block_hash)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self.max_bytes - self._total_bytes)

    def touch(self, owner: Any, block_hash: bytes) -> None:
        """Mark an entry as recently used in the global LRU order."""
        with self._lock:
            self._touch(self._key(owner, block_hash))

    def _push_leaf(self, order: int, key: tuple[int, bytes]) -> None:
        heapq.heappush(self._leaf_heap, (order, key))
        if len(self._leaf_heap) > max(64, 4 * len(self._entries)):
            self._rebuild_leaf_heap()

    def _rebuild_leaf_heap(self) -> None:
        self._leaf_heap = [
            (entry.order, key)
            for key, entry in self._entries.items()
            if key not in self._children
        ]
        heapq.heapify(self._leaf_heap)

    def _touch(self, key: tuple[int, bytes]) -> None:
        entry = self._entries.get(key)
        if entry is not None:
            parent = (
                self._entries.get((key[0], entry.parent_hash))
                if entry.parent_hash is not None
                else None
            )
            entry.rooted = entry.parent_hash is None or (
                parent is not None and parent.rooted
            )
            # Evict a block with a missing ancestor first.
            self._entries.move_to_end(key, last=entry.rooted)
            if entry.rooted:
                self._next_order += 1
                entry.order = self._next_order
            else:
                self._min_order -= 1
                entry.order = self._min_order
            if key not in self._children:
                self._push_leaf(entry.order, key)

    def _pop(self, key: tuple[int, bytes]) -> _HotCacheBudgetEntry | None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_bytes = max(0, self._total_bytes - entry.size_bytes)
            parent = (key[0], entry.parent_hash)
            self._children[parent] -= 1
            if not self._children[parent]:
                del self._children[parent]
                if entry.parent_hash is not None:
                    parent_key = (key[0], entry.parent_hash)
                    parent_entry = self._entries.get(parent_key)
                    if parent_entry is not None:
                        self._push_leaf(parent_entry.order, parent_key)
        return entry

    def _pop_oldest_leaf(
        self,
        protected_hashes: set[bytes],
        deferred_leaves: list[tuple[int, tuple[int, bytes]]] | None = None,
    ) -> tuple[int, bytes] | None:
        while self._leaf_heap:
            order, key = heapq.heappop(self._leaf_heap)
            entry = self._entries.get(key)
            if entry is None or entry.order != order or key in self._children:
                continue
            if key[1] in protected_hashes:
                if deferred_leaves is not None:
                    deferred_leaves.append((order, key))
                continue
            return key
        return None

    def _evict_until(
        self,
        target_bytes: int,
        protected_hashes: set[bytes],
    ) -> list[_HotCacheBudgetEntry]:
        evicted: list[_HotCacheBudgetEntry] = []
        if self._total_bytes <= target_bytes or not self._entries:
            return evicted

        deferred_leaves: list[tuple[int, tuple[int, bytes]]] = []
        fallback_iter: Iterator[tuple[int, bytes]] | None = None
        try:
            while self._total_bytes > target_bytes and self._entries:
                victim_key = self._pop_oldest_leaf(protected_hashes, deferred_leaves)
                if victim_key is None:
                    if fallback_iter is None:
                        fallback_iter = iter(list(self._entries))
                    for candidate in fallback_iter:
                        if (
                            candidate in self._entries
                            and candidate[1] not in protected_hashes
                        ):
                            victim_key = candidate
                            break
                if victim_key is None:
                    break

                victim = self._pop(victim_key)
                if victim is not None:
                    evicted.append(victim)
        finally:
            for order, key in deferred_leaves:
                entry = self._entries.get(key)
                if (
                    entry is not None
                    and entry.order == order
                    and key not in self._children
                ):
                    heapq.heappush(self._leaf_heap, (order, key))
            if len(self._leaf_heap) > max(64, 4 * len(self._entries)):
                self._rebuild_leaf_heap()
        return evicted

    def forget(self, owner: Any, block_hash: bytes) -> None:
        """Remove one entry from budget accounting if present."""
        with self._lock:
            self._pop(self._key(owner, block_hash))
            if len(self._leaf_heap) > max(64, 4 * len(self._entries)):
                self._rebuild_leaf_heap()

    def forget_owner(self, owner: Any) -> None:
        """Remove all entries owned by a cache manager."""
        owner_id = id(owner)
        with self._lock:
            keys = [key for key in self._entries if key[0] == owner_id]
            for key in keys:
                self._pop(key)
            if len(self._leaf_heap) > max(64, 4 * len(self._entries)):
                self._rebuild_leaf_heap()

    def clear_all_owners(self) -> int:
        """Clear the hot cache of every manager the budget still references.

        The budget keeps a strong reference to each owning manager, so a
        manager orphaned by an abnormal teardown stays reachable here even
        when it is no longer attached to a loaded scheduler. Snapshot the
        owners under the lock, then clear outside it (clear_hot_cache calls
        forget_owner, which re-takes the lock).
        """
        with self._lock:
            owners = []
            seen = set()
            for entry in self._entries.values():
                if id(entry.owner) not in seen:
                    seen.add(id(entry.owner))
                    owners.append(entry.owner)
        cleared = 0
        for owner in owners:
            fn = getattr(owner, "clear_hot_cache", None)
            if callable(fn):
                try:
                    cleared += fn()
                except Exception:
                    # Keep going for the other owners, but do not hide the
                    # failure: a silently-swallowed error makes admin recovery
                    # look successful while memory is still pinned.
                    logger.warning(
                        "clear_hot_cache failed for an orphaned owner",
                        exc_info=True,
                    )
        return cleared

    def releasable_bytes(self, protected_hashes: set[bytes]) -> int:
        """Bytes ``shrink_to`` can free while keeping ``protected_hashes``."""
        with self._lock:
            return sum(
                entry.size_bytes
                for entry in self._entries.values()
                if entry.block_hash not in protected_hashes
            )

    def shrink_to(
        self,
        target_bytes: int,
        protected_hashes: set[bytes] | None = None,
    ) -> int:
        """Shrink the shared hot cache to ``target_bytes`` by global LRU order.

        Returns the budgeted bytes removed from hot-cache ownership. Dirty
        evictions are handed back to each owner so the existing SSD write-through
        path can preserve them.
        """
        target_bytes = max(0, int(target_bytes))
        protected_hashes = protected_hashes or set()

        with self._lock:
            victims = [
                (victim.owner, victim.block_hash, victim.size_bytes)
                for victim in self._evict_until(target_bytes, protected_hashes)
            ]

        freed = 0
        for owner, block_hash, size_bytes in victims:
            evicted = owner._hot_cache_remove(block_hash, update_budget=False)
            if evicted is not None:
                freed += size_bytes
                owner._handle_hot_cache_eviction(block_hash, evicted)
        return freed

    def put(
        self,
        owner: Any,
        block_hash: bytes,
        size_bytes: int,
        parent_hash: bytes | None = None,
    ) -> list[tuple[Any, bytes]]:
        """Account an entry and return globally-evicted owners/block hashes."""
        size_bytes = max(0, int(size_bytes))
        with self._lock:
            key = self._key(owner, block_hash)
            self._pop(key)
            if size_bytes > self.max_bytes:
                return [(owner, block_hash)]
            self._entries[key] = _HotCacheBudgetEntry(
                owner=owner,
                block_hash=block_hash,
                size_bytes=size_bytes,
                parent_hash=parent_hash,
            )
            self._children[key[0], parent_hash] += 1
            self._total_bytes += size_bytes

            self._touch(key)

            if self._total_bytes <= self.max_bytes:
                return []

            return [
                (victim.owner, victim.block_hash)
                for victim in self._evict_until(self.max_bytes, set())
            ]


_CATALOG_FILENAME = "_cache_index.sqlite3"
_CATALOG_SCHEMA_VERSION = 1


class _SSDCatalog:
    """Per-directory SQLite WAL metadata catalog for SSD cache blocks and GDN sidecars.

    Persists block and sidecar metadata so warm restarts can reconcile against
    ``os.scandir()`` stat results without opening or JSON-parsing unchanged
    ``.safetensors`` headers.

    Locking: ``_pending_lock`` is a leaf lock protecting only the in-memory
    coalesced mutation queues; ``_db_lock`` serializes SQLite operations and is
    never acquired while holding ``_pending_lock`` or any manager/index lock.
    """

    def __init__(self, cache_dir: Path):
        self._cache_dir = Path(cache_dir)
        self._db_path = self._cache_dir / _CATALOG_FILENAME
        self._db_lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._closed = False

        self._pending_lock = threading.Lock()
        self._pending_block_upserts: dict[bytes, PagedSSDBlockMetadata] = {}
        self._pending_block_deletes: set[bytes] = set()
        self._pending_block_touches: dict[bytes, tuple[float, int | None]] = {}
        self._pending_sidecar_upserts: dict[
            tuple[str, bytes], GDNCheckpointMetadata
        ] = {}
        self._pending_sidecar_deletes: set[tuple[str, bytes]] = set()
        self._pending_sidecar_touches: dict[
            tuple[str, bytes], tuple[float, int | None]
        ] = {}

    @property
    def db_path(self) -> Path:
        return self._db_path

    def has_pending(self) -> bool:
        with self._pending_lock:
            return bool(
                self._pending_block_upserts
                or self._pending_block_deletes
                or self._pending_block_touches
                or self._pending_sidecar_upserts
                or self._pending_sidecar_deletes
                or self._pending_sidecar_touches
            )

    def enqueue_block_upsert(self, metadata: PagedSSDBlockMetadata) -> None:
        bh = metadata.block_hash
        meta_copy = copy.copy(metadata)
        with self._pending_lock:
            self._pending_block_deletes.discard(bh)
            self._pending_block_touches.pop(bh, None)
            self._pending_block_upserts[bh] = meta_copy

    def enqueue_block_delete(self, block_hash: bytes) -> None:
        with self._pending_lock:
            self._pending_block_upserts.pop(block_hash, None)
            self._pending_block_touches.pop(block_hash, None)
            self._pending_block_deletes.add(block_hash)

    def enqueue_block_touch(
        self,
        block_hash: bytes,
        last_access: float,
        mtime_ns: int | None = None,
    ) -> None:
        with self._pending_lock:
            if block_hash in self._pending_block_deletes:
                return
            pending = self._pending_block_upserts.get(block_hash)
            if pending is not None:
                pending.last_access = last_access
                if mtime_ns is not None:
                    pending.mtime_ns = mtime_ns
                return
            prev = self._pending_block_touches.get(block_hash)
            effective_mtime = (
                mtime_ns if mtime_ns is not None else (prev[1] if prev else None)
            )
            self._pending_block_touches[block_hash] = (last_access, effective_mtime)

    def enqueue_sidecar_upsert(self, metadata: GDNCheckpointMetadata) -> None:
        key = metadata.key
        meta_copy = copy.copy(metadata)
        with self._pending_lock:
            self._pending_sidecar_deletes.discard(key)
            self._pending_sidecar_touches.pop(key, None)
            self._pending_sidecar_upserts[key] = meta_copy

    def enqueue_sidecar_delete(
        self, cache_signature_digest: str, source_block_hash: bytes
    ) -> None:
        key = (cache_signature_digest, source_block_hash)
        with self._pending_lock:
            self._pending_sidecar_upserts.pop(key, None)
            self._pending_sidecar_touches.pop(key, None)
            self._pending_sidecar_deletes.add(key)

    def enqueue_sidecar_touch(
        self,
        cache_signature_digest: str,
        source_block_hash: bytes,
        last_access: float,
        mtime_ns: int | None = None,
    ) -> None:
        key = (cache_signature_digest, source_block_hash)
        with self._pending_lock:
            if key in self._pending_sidecar_deletes:
                return
            pending = self._pending_sidecar_upserts.get(key)
            if pending is not None:
                pending.last_access = last_access
                if mtime_ns is not None:
                    pending.mtime_ns = mtime_ns
                return
            prev = self._pending_sidecar_touches.get(key)
            effective_mtime = (
                mtime_ns if mtime_ns is not None else (prev[1] if prev else None)
            )
            self._pending_sidecar_touches[key] = (last_access, effective_mtime)

    def _quarantine_corrupt_locked(self) -> None:
        """Close and quarantine corrupt SQLite database files."""
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

        stamp = f"{time.time_ns()}"
        for suffix in ("", "-wal", "-shm"):
            src = Path(f"{self._db_path}{suffix}")
            if not src.exists():
                continue
            dst = Path(f"{self._db_path}.corrupt.{stamp}{suffix}")
            try:
                os.replace(src, dst)
            except OSError:
                with contextlib.suppress(OSError):
                    src.unlink()

    def _create_schema_locked(self, conn: sqlite3.Connection) -> None:
        conn.executescript(f"""
            CREATE TABLE IF NOT EXISTS blocks (
                block_hash BLOB PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                num_layers INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                block_size INTEGER NOT NULL,
                cache_signature TEXT NOT NULL,
                layer_cache_types TEXT,
                layer_meta_states TEXT,
                parent_hash BLOB,
                tail_terminal INTEGER NOT NULL DEFAULT 0,
                last_access REAL NOT NULL,
                format_version TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gdn_sidecars (
                cache_signature_digest TEXT NOT NULL,
                source_block_hash BLOB NOT NULL,
                file_path TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                model_name TEXT NOT NULL DEFAULT '',
                block_size INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_access REAL NOT NULL,
                PRIMARY KEY (cache_signature_digest, source_block_hash)
            );
            PRAGMA user_version = {_CATALOG_SCHEMA_VERSION};
            """)

    def _open_fresh_locked(self) -> sqlite3.Connection:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA temp_store=MEMORY")

            check_row = conn.execute("PRAGMA quick_check(1)").fetchone()
            if not check_row or check_row[0] != "ok":
                raise sqlite3.DatabaseError(f"SQLite quick_check failed: {check_row!r}")

            version_row = conn.execute("PRAGMA user_version").fetchone()
            user_version = int(version_row[0]) if version_row else 0
            if user_version != _CATALOG_SCHEMA_VERSION:
                conn.executescript(
                    "DROP TABLE IF EXISTS blocks; DROP TABLE IF EXISTS gdn_sidecars;"
                )
                self._create_schema_locked(conn)
            else:
                # Verify expected columns exist.
                conn.execute(
                    "SELECT block_hash, file_path, file_size, mtime_ns, ctime_ns, "
                    "token_count, num_layers, model_name, block_size, cache_signature, "
                    "layer_cache_types, layer_meta_states, parent_hash, tail_terminal, "
                    "last_access, format_version FROM blocks LIMIT 0"
                )
                conn.execute(
                    "SELECT cache_signature_digest, source_block_hash, file_path, "
                    "file_size, mtime_ns, ctime_ns, token_count, model_name, "
                    "block_size, created_at, last_access FROM gdn_sidecars LIMIT 0"
                )
            return conn
        except Exception:
            with contextlib.suppress(Exception):
                conn.close()
            raise

    def _ensure_open_locked(self) -> sqlite3.Connection | None:
        if self._closed:
            return None
        if self._conn is not None:
            return self._conn
        try:
            self._conn = self._open_fresh_locked()
            return self._conn
        except sqlite3.DatabaseError as e:
            logger.warning(
                "Corrupt SSD cache catalog %s (%s); quarantining and rebuilding",
                self._db_path,
                e,
            )
            self._quarantine_corrupt_locked()
            try:
                self._conn = self._open_fresh_locked()
                return self._conn
            except Exception as recreate_err:
                logger.warning(
                    "Failed to recreate SSD cache catalog %s: %s",
                    self._db_path,
                    recreate_err,
                )
                return None
        except Exception as e:
            logger.warning(
                "Failed to open SSD cache catalog %s: %s",
                self._db_path,
                e,
            )
            return None

    def load_all(
        self,
    ) -> tuple[
        dict[bytes, tuple[str, PagedSSDBlockMetadata]],
        dict[tuple[str, bytes], tuple[str, GDNCheckpointMetadata]],
    ]:
        """Load all block and GDN sidecar metadata rows in one read pass.

        Returns dicts mapping key -> ``(file_path_str, metadata)`` so startup
        reconciliation can compare ``file_path_str == entry.path`` directly
        without paying ``Path.__str__()`` overhead on every entry.
        """
        blocks: dict[bytes, tuple[str, PagedSSDBlockMetadata]] = {}
        sidecars: dict[tuple[str, bytes], tuple[str, GDNCheckpointMetadata]] = {}
        lct_cache: dict[str, list[str]] = {}
        lms_cache: dict[str, list[tuple]] = {}
        path_cls = Path
        meta_cls = PagedSSDBlockMetadata
        json_loads = json.loads
        with self._db_lock:
            conn = self._ensure_open_locked()
            if conn is None:
                return blocks, sidecars
            try:
                for row in conn.execute(
                    "SELECT block_hash, file_path, file_size, mtime_ns, ctime_ns, "
                    "token_count, num_layers, model_name, block_size, cache_signature, "
                    "layer_cache_types, layer_meta_states, parent_hash, tail_terminal, "
                    "last_access, format_version FROM blocks"
                ):
                    (
                        bh,
                        fp,
                        file_size,
                        mtime_ns,
                        ctime_ns,
                        token_count,
                        num_layers,
                        model_name,
                        block_size,
                        cache_signature,
                        lct_json,
                        lms_json,
                        parent_hash,
                        tail_terminal,
                        last_access,
                        format_version,
                    ) = row
                    try:
                        if lct_json:
                            layer_cache_types = lct_cache.get(lct_json)
                            if layer_cache_types is None:
                                layer_cache_types = json_loads(lct_json)
                                lct_cache[lct_json] = layer_cache_types
                        else:
                            layer_cache_types = None
                        if lms_json:
                            layer_meta_states = lms_cache.get(lms_json)
                            if layer_meta_states is None:
                                layer_meta_states = [
                                    tuple(m) if m else () for m in json_loads(lms_json)
                                ]
                                lms_cache[lms_json] = layer_meta_states
                        else:
                            layer_meta_states = None
                    except (ValueError, TypeError):
                        continue
                    bh_bytes = bh if type(bh) is bytes else bytes(bh)
                    meta = meta_cls(
                        bh_bytes,
                        path_cls(fp),
                        file_size,
                        token_count,
                        ctime_ns * 1e-9,
                        last_access,
                        num_layers,
                        model_name,
                        block_size,
                        cache_signature,
                        layer_cache_types,
                        layer_meta_states,
                        (
                            (
                                parent_hash
                                if type(parent_hash) is bytes
                                else bytes(parent_hash)
                            )
                            if parent_hash is not None
                            else None
                        ),
                        bool(tail_terminal),
                        mtime_ns,
                        ctime_ns,
                        format_version,
                    )
                    blocks[bh_bytes] = (fp, meta)

                for row in conn.execute(
                    "SELECT cache_signature_digest, source_block_hash, file_path, "
                    "file_size, mtime_ns, ctime_ns, token_count, model_name, "
                    "block_size, created_at, last_access FROM gdn_sidecars"
                ):
                    (
                        digest,
                        src_hash,
                        fp,
                        file_size,
                        mtime_ns,
                        ctime_ns,
                        token_count,
                        model_name,
                        block_size,
                        created_at,
                        last_access,
                    ) = row
                    src_bytes = src_hash if type(src_hash) is bytes else bytes(src_hash)
                    sidecar_meta = GDNCheckpointMetadata(
                        source_block_hash=src_bytes,
                        cache_signature_digest=digest,
                        file_path=Path(fp),
                        file_size=file_size,
                        token_count=token_count,
                        model_name=model_name,
                        block_size=block_size,
                        created_at=created_at,
                        last_access=last_access,
                        mtime_ns=mtime_ns,
                        ctime_ns=ctime_ns,
                    )
                    sidecars[sidecar_meta.key] = (fp, sidecar_meta)
            except sqlite3.DatabaseError as e:
                logger.warning(
                    "Corrupt SSD cache catalog during load (%s); quarantining and rebuilding",
                    e,
                )
                self._quarantine_corrupt_locked()
                with contextlib.suppress(Exception):
                    self._conn = self._open_fresh_locked()
                return {}, {}
        return blocks, sidecars

    @staticmethod
    def _block_row(meta: PagedSSDBlockMetadata) -> tuple[Any, ...]:
        lct_json = (
            json.dumps(meta.layer_cache_types)
            if meta.layer_cache_types is not None
            else None
        )
        lms_json = (
            json.dumps([list(m) if m else [] for m in meta.layer_meta_states])
            if meta.layer_meta_states is not None
            else None
        )
        ctime_ns = meta.ctime_ns or int(meta.created_at * 1_000_000_000)
        return (
            meta.block_hash,
            str(meta.file_path),
            int(meta.file_size),
            int(meta.mtime_ns),
            int(ctime_ns),
            int(meta.token_count),
            int(meta.num_layers),
            meta.model_name,
            int(meta.block_size),
            meta.cache_signature,
            lct_json,
            lms_json,
            meta.parent_hash,
            1 if meta.tail_terminal else 0,
            float(meta.last_access),
            meta.format_version or _CACHE_FORMAT_VERSION,
        )

    @staticmethod
    def _sidecar_row(meta: GDNCheckpointMetadata) -> tuple[Any, ...]:
        ctime_ns = meta.ctime_ns or int(meta.created_at * 1_000_000_000)
        return (
            meta.cache_signature_digest,
            meta.source_block_hash,
            str(meta.file_path),
            int(meta.file_size),
            int(meta.mtime_ns),
            int(ctime_ns),
            int(meta.token_count),
            meta.model_name,
            int(meta.block_size),
            float(meta.created_at),
            float(meta.last_access),
        )

    def _apply_batch_locked(
        self,
        conn: sqlite3.Connection,
        block_upserts: list[PagedSSDBlockMetadata],
        block_deletes: list[bytes],
        block_touches: list[tuple[bytes, float, int | None]],
        sidecar_upserts: list[GDNCheckpointMetadata],
        sidecar_deletes: list[tuple[str, bytes]],
        sidecar_touches: list[tuple[str, bytes, float, int | None]],
    ) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if block_deletes:
                conn.executemany(
                    "DELETE FROM blocks WHERE block_hash = ?",
                    [(bh,) for bh in block_deletes],
                )
            if block_upserts:
                conn.executemany(
                    "INSERT OR REPLACE INTO blocks ("
                    "block_hash, file_path, file_size, mtime_ns, ctime_ns, "
                    "token_count, num_layers, model_name, block_size, cache_signature, "
                    "layer_cache_types, layer_meta_states, parent_hash, tail_terminal, "
                    "last_access, format_version"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self._block_row(m) for m in block_upserts],
                )
            if block_touches:
                with_mtime = [
                    (la, mt, bh) for bh, la, mt in block_touches if mt is not None
                ]
                without_mtime = [(la, bh) for bh, la, mt in block_touches if mt is None]
                if with_mtime:
                    conn.executemany(
                        "UPDATE blocks SET last_access = ?, mtime_ns = ? WHERE block_hash = ?",
                        with_mtime,
                    )
                if without_mtime:
                    conn.executemany(
                        "UPDATE blocks SET last_access = ? WHERE block_hash = ?",
                        without_mtime,
                    )

            if sidecar_deletes:
                conn.executemany(
                    "DELETE FROM gdn_sidecars "
                    "WHERE cache_signature_digest = ? AND source_block_hash = ?",
                    sidecar_deletes,
                )
            if sidecar_upserts:
                conn.executemany(
                    "INSERT OR REPLACE INTO gdn_sidecars ("
                    "cache_signature_digest, source_block_hash, file_path, "
                    "file_size, mtime_ns, ctime_ns, token_count, model_name, "
                    "block_size, created_at, last_access"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self._sidecar_row(m) for m in sidecar_upserts],
                )
            if sidecar_touches:
                sc_with_mtime = [
                    (la, mt, d, h) for d, h, la, mt in sidecar_touches if mt is not None
                ]
                sc_without_mtime = [
                    (la, d, h) for d, h, la, mt in sidecar_touches if mt is None
                ]
                if sc_with_mtime:
                    conn.executemany(
                        "UPDATE gdn_sidecars SET last_access = ?, mtime_ns = ? "
                        "WHERE cache_signature_digest = ? AND source_block_hash = ?",
                        sc_with_mtime,
                    )
                if sc_without_mtime:
                    conn.executemany(
                        "UPDATE gdn_sidecars SET last_access = ? "
                        "WHERE cache_signature_digest = ? AND source_block_hash = ?",
                        sc_without_mtime,
                    )
            conn.execute("COMMIT")
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise

    def apply_reconciliation(
        self,
        *,
        block_upserts: list[PagedSSDBlockMetadata],
        block_deletes: list[bytes],
        sidecar_upserts: list[GDNCheckpointMetadata],
        sidecar_deletes: list[tuple[str, bytes]],
    ) -> None:
        """Persist startup reconciliation diffs in a single transaction."""
        if (
            not block_upserts
            and not block_deletes
            and not sidecar_upserts
            and not sidecar_deletes
        ):
            return
        with self._db_lock:
            conn = self._ensure_open_locked()
            if conn is None:
                return
            try:
                self._apply_batch_locked(
                    conn,
                    block_upserts=block_upserts,
                    block_deletes=block_deletes,
                    block_touches=[],
                    sidecar_upserts=sidecar_upserts,
                    sidecar_deletes=sidecar_deletes,
                    sidecar_touches=[],
                )
            except sqlite3.DatabaseError as e:
                logger.warning(
                    "SQLite error during startup catalog reconciliation (%s); recreating",
                    e,
                )
                self._quarantine_corrupt_locked()
                with contextlib.suppress(Exception):
                    self._conn = self._open_fresh_locked()

    def flush(self) -> None:
        """Flush all pending coalesced catalog mutations in one transaction."""
        with self._pending_lock:
            if not (
                self._pending_block_upserts
                or self._pending_block_deletes
                or self._pending_block_touches
                or self._pending_sidecar_upserts
                or self._pending_sidecar_deletes
                or self._pending_sidecar_touches
            ):
                return
            block_upserts = list(self._pending_block_upserts.values())
            block_deletes = list(self._pending_block_deletes)
            block_touches = [
                (bh, la, mt) for bh, (la, mt) in self._pending_block_touches.items()
            ]
            sidecar_upserts = list(self._pending_sidecar_upserts.values())
            sidecar_deletes = list(self._pending_sidecar_deletes)
            sidecar_touches = [
                (d, h, la, mt)
                for (d, h), (la, mt) in self._pending_sidecar_touches.items()
            ]
            self._pending_block_upserts.clear()
            self._pending_block_deletes.clear()
            self._pending_block_touches.clear()
            self._pending_sidecar_upserts.clear()
            self._pending_sidecar_deletes.clear()
            self._pending_sidecar_touches.clear()

        with self._db_lock:
            conn = self._ensure_open_locked()
            if conn is None:
                return
            try:
                self._apply_batch_locked(
                    conn,
                    block_upserts=block_upserts,
                    block_deletes=block_deletes,
                    block_touches=block_touches,
                    sidecar_upserts=sidecar_upserts,
                    sidecar_deletes=sidecar_deletes,
                    sidecar_touches=sidecar_touches,
                )
            except sqlite3.DatabaseError as e:
                logger.warning(
                    "SQLite error flushing SSD cache catalog (%s); recreating",
                    e,
                )
                self._quarantine_corrupt_locked()
                with contextlib.suppress(Exception):
                    self._conn = self._open_fresh_locked()

    def close(self) -> None:
        self.flush()
        with self._db_lock:
            self._closed = True
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None


class _SSDDirectory:
    """Files in one SSD cache directory, shared by every open manager on it."""

    def __init__(self, max_size_bytes: int, cache_dir: Path | None = None):
        self.blocks = PagedSSDCacheIndex(max_size_bytes)
        self.gdn_sidecars = GDNCheckpointIndex(max_size_bytes)
        self.catalog: _SSDCatalog | None = (
            _SSDCatalog(Path(cache_dir)) if cache_dir is not None else None
        )
        if self.catalog is not None:
            weakref.finalize(self, self.catalog.close)


_SSD_DIRECTORIES: weakref.WeakValueDictionary[Path, _SSDDirectory] = (
    weakref.WeakValueDictionary()
)
_SSD_DIRECTORIES_LOCK = threading.Lock()


class PagedSSDCacheManager:
    """
    Manages SSD storage for KV cache blocks.

    Features:
    - Block-level safetensors serialization
    - Hash-based subdirectory structure (single level: /a/, /b/, etc.)
    - LRU-based SSD cache size management

    Example:
        >>> manager = PagedSSDCacheManager(
        ...     cache_dir=Path("/tmp/ssd_cache"),
        ...     max_size_bytes=100 * 1024**3,  # 100GB
        ... )
        >>> manager.save_block(block_hash, cache_data, token_count=64)
        >>> loaded = manager.load_block(block_hash)
    """

    # Subdirectory prefixes (hash first char)
    SUBDIR_CHARS = "0123456789abcdef"
    _GDN_SIDECAR_DIRNAME = "_gdn_sidecars"
    _GDN_SIGNATURE_DIGEST_LENGTH = 64

    def __init__(
        self,
        cache_dir: Path | None,
        max_size_bytes: int,
        hot_cache_max_bytes: int = 0,
        hot_cache_only: bool = False,
        hot_cache_write_through: bool = False,
        hot_cache_budget: SharedHotCacheBudget | None = None,
        expected_model_name: str = "",
        expected_num_layers: int = 0,
        expected_block_size: int = 0,
        expected_block_size_tokens: int = _DEFAULT_BLOCK_SIZE_TOKENS,
        expected_kv_bytes_per_token: int = _DEFAULT_KV_BYTES_PER_TOKEN,
        expected_layer_cache_types: list[str] | None = None,
        gdn_ssd_split_enabled: bool = False,
        gdn_sidecar_state_dtype: str = "fp32",
        auto_size: bool = False,
    ):
        """
        Initialize the SSD cache manager.

        Args:
            cache_dir: Directory for SSD cache files.
            max_size_bytes: Maximum total size of SSD cache.
            auto_size: Use 50% of the sum of free space and existing SSD cache.
            hot_cache_max_bytes: Maximum in-memory hot cache size in bytes.
                0 means disabled (default).
            hot_cache_only: When True, skip directory init and writer thread.
                All data is stored exclusively in the hot cache (RAM only).
                No SSD I/O is performed.
            hot_cache_write_through: When True (and hot cache is enabled, not
                hot_cache_only), every saved block is retained in the hot cache
                AND enqueued for immediate SSD persistence. Combines RAM-speed
                resume for recent sessions with SSD durability for all
                sessions, at the cost of one background write per block.
            hot_cache_budget: Optional process-wide hot cache budget shared
                by all loaded model cache managers.
            expected_model_name: Current model name. Blocks saved for a
                different model name are skipped at startup. Empty string
                disables this check (backwards compatible).
            expected_num_layers: Current cache-layer count. Blocks saved with
                a different num_layers are skipped at startup. 0 disables this
                check (backwards compatible). Catches stale blocks left over
                after a model upgrade changes its effective layer count (e.g.,
                #1404 attaching MTPModule changed 30 -> 40 layers).
            expected_block_size: Current paged cache block size. Blocks saved
                with another block size are skipped at startup. 0 disables this
                check for backwards compatibility.
            expected_block_size_tokens: Paged-cache block size in tokens used to
                size the pending-writes queue. Separate from ``expected_block_size``
                so the writer-queue formula keeps a real value (default 256)
                even when the cache-compat check is disabled (0). Passing a
                larger value shrinks the cap so small Macs with large blocks
                don't pin gigabytes at saturation; passing a smaller value lets
                the cap grow to give workloads with many tiny blocks enough
                burst headroom.
            expected_kv_bytes_per_token: Per-token KV byte estimate (KV-cache
                layers, K + V, dtype). Together with
                ``expected_block_size_tokens`` this drives the bytes-aware
                queue cap. Defaults to a 35B-class bf16 estimate; non-positive
                values use that same conservative default. Pass an explicit
                value for quantized models or unusually wide/narrow
                architectures.
            expected_layer_cache_types: Optional current cache layout. When
                provided, blocks with a different per-layer type list are
                skipped at startup.
            gdn_ssd_split_enabled: Stamp new main blocks with the split GDN
                payload layout and enable the durable-sidecar profile. The
                file/index API itself remains available only in SSD-backed
                mode; split blocks use format version 5.
        """
        self._cache_dir = cache_dir
        self._auto_size = auto_size
        self._max_size = max_size_bytes
        # Released in close(), so a directory with no open manager is rescanned.
        self._ssd_directory: _SSDDirectory | None = None
        if cache_dir is not None and not hot_cache_only:
            dir_key = Path(cache_dir)
            with _SSD_DIRECTORIES_LOCK:
                existing_dir = _SSD_DIRECTORIES.get(dir_key)
                if existing_dir is None:
                    existing_dir = _SSDDirectory(max_size_bytes, cache_dir=dir_key)
                    _SSD_DIRECTORIES[dir_key] = existing_dir
                self._ssd_directory = existing_dir
        else:
            self._ssd_directory = _SSDDirectory(max_size_bytes)
        self._catalog: _SSDCatalog | None = self._ssd_directory.catalog
        self._directory_index = self._ssd_directory.blocks
        # Blocks this manager can read; a view of ``_directory_index``.
        self._index = PagedSSDCacheIndex(max_size_bytes, self._directory_index)
        # Durable GDN checkpoints are kept in a separate namespace and never
        # promoted into the raw-byte hot cache.  They still consume the same
        # shared SSD budget as the main block index.
        self._gdn_sidecar_index = self._ssd_directory.gdn_sidecars
        self._hot_cache_only = hot_cache_only
        self._expected_model_name = expected_model_name
        self._expected_num_layers = expected_num_layers
        self._expected_block_size = expected_block_size
        self._expected_layer_cache_types = expected_layer_cache_types
        self._gdn_ssd_split_enabled = bool(gdn_ssd_split_enabled)
        self._gdn_sidecar_state_dtype = str(gdn_sidecar_state_dtype).lower()
        if self._gdn_sidecar_state_dtype not in {
            "fp32",
            "bf16",
            "int8",
            "rht_int8",
            "rht_int16",
        }:
            raise ValueError(
                "gdn_sidecar_state_dtype must be one of: "
                "fp32, bf16, int8, rht_int8, rht_int16"
            )
        self._gdn_legacy_fp32_fallbacks = 0
        self._payload_layout = (
            "split_recurrent_v1" if self._gdn_ssd_split_enabled else "embedded"
        )
        # TurboQuant bit depth requests will quantize at; learned together
        # with the layer signature via ``set_expected_layer_signature``
        # (the depth is only known once the engine has applied the model's
        # TurboQuant settings, after this manager is constructed).
        self._expected_turboquant_kv_bits: float | None = None
        # Sub composition of mixed CacheList layers (see
        # ``cachelist_subtypes_from_cache_list``); learned together with
        # the layer signature. None disables the check (legacy managers /
        # models without mixed CacheList layers).
        self._expected_cachelist_subtypes: dict[str, list[str]] | None = None
        # Numerics revision of the live model (see ``_NUMERICS_REVISIONS``).
        # Every block passes until the live revision is known; after that,
        # None accepts only blocks without a revision.
        self._expected_numerics: str | None = None
        self._expected_numerics_known = False
        # Set once we have swept stale-signature blocks for the current
        # ``_expected_layer_cache_types`` / ``_expected_turboquant_kv_bits``.
        # Re-assigning the signature (e.g., via
        # ``adopt_layer_signature_if_unset``) resets this so the new
        # signature triggers its own one-shot sweep.
        self._signature_sweep_completed = False
        self._layer_cache_types_json_cache: dict[tuple[str, ...], str] = {}
        self._lock = threading.RLock()

        # Disk usage cache for dynamic effective max size (30s TTL)
        self._disk_usage_cache = None  # type: shutil._ntuple_diskusage | None
        self._disk_usage_cache_time: float = 0.0
        self._disk_cache_size_at_check: int = 0
        self._disk_usage_refresh_lock = threading.Lock()
        self._disk_usage_generation: int = 0
        self._last_disk_pressure_warn: float = 0.0
        self._last_chain_full_warn: float = 0.0
        self._last_broken_chain_warn: float = 0.0
        self._last_eviction_log: float = 0.0
        self._unreported_evictions = 0
        self._last_promotion_failure_warn: float = 0.0

        # Statistics
        self._stats = {
            "saves": 0,
            "saves_persisted": 0,
            "loads": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "evict_unlink_failures": 0,
            "errors": 0,
            "hot_cache_hits": 0,
            "hot_cache_evictions": 0,
            "hot_cache_promotions": 0,
            "hot_cache_promotion_failures": 0,
            "preload_calls": 0,
            "preload_blocks_loaded": 0,
            "preload_time_ms": 0.0,
            "ssd_write_drops": 0,
            "ssd_inline_write_fallbacks": 0,
        }

        # --- Hot cache (in-memory raw-bytes tier) ---
        self._hot_cache_budget = hot_cache_budget
        self._hot_cache_max_bytes = (
            hot_cache_budget.max_bytes
            if hot_cache_budget is not None
            else hot_cache_max_bytes
        )
        self._hot_cache_enabled = self._hot_cache_max_bytes > 0
        self._hot_cache_write_through = bool(hot_cache_write_through)
        self._hot_cache: OrderedDict[bytes, dict] = OrderedDict()
        self._hot_cache_total_bytes: int = 0
        self._hot_cache_lock = threading.Lock()

        # Track which block hashes are queued for background write
        self._pending_write_hashes: set = set()
        self._pending_write_hashes_lock = threading.Lock()
        # Set by bounded_pending_writes(): save_block waits for the writer
        # before serializing another block once this many are queued.
        self._pending_write_limit: int | None = None
        # Lock ordering invariant: _hot_cache_lock -> _pending_write_hashes_lock.
        # Never acquire in reverse. Load path: _hot_cache_get (holds _hot_cache_lock,
        # releases), then _pending_write_buffer_get (holds _pending_write_hashes_lock).
        # Eviction path: _hot_cache_put (holds _hot_cache_lock, releases), then
        # _enqueue_ssd_write (holds _pending_write_hashes_lock).
        self._pending_write_buffers: dict[bytes, dict] = {}
        # A write commits only while its entry is the pending one. Held from that
        # check to the end of the commit, and while a pending write is cancelled.
        self._write_commit_lock = threading.Lock()
        self._ram_hit_hashes: set[bytes] = set()
        # Striped per-hash locks serialize unlocked block file unlinks against
        # _write_block_file() commits. Never acquire inside self._lock, and
        # never acquire self._lock while holding a striped file lock.
        self._file_op_locks: tuple[threading.Lock, ...] = tuple(
            threading.Lock() for _ in range(64)
        )

        # Initialize directory structure and scan existing files
        # Skip in hot_cache_only mode: no SSD I/O, so no directories needed.
        if self._cache_dir and not self._hot_cache_only:
            self._init_directories()
            self._scan_existing_files()

        # --- Background writer for non-blocking saves ---
        # Recompute the pending-writes cap from THIS cache's block/model
        # parameters so a non-default block size shrinks (or grows) the
        # cap appropriately. Falls back to the module-level constant
        # when no override is supplied.
        #
        # Stash the effective inputs so callers (and the plumbing-regression
        # tests) can verify what reached the manager without depending on the
        # cap math landing in a particular floor/ceiling band on the test
        # host.
        self._expected_block_size_tokens = expected_block_size_tokens
        self._expected_kv_bytes_per_token = _normalize_kv_bytes_per_token(
            expected_kv_bytes_per_token
        )
        self._max_pending_writes = _compute_max_pending_writes(
            block_size_tokens=expected_block_size_tokens,
            kv_bytes_per_token=self._expected_kv_bytes_per_token,
        )
        self._write_queue: queue.Queue = queue.Queue(maxsize=self._max_pending_writes)
        self._persistence_progress_lock = threading.Lock()
        self._persistence_last_success = None
        self._persistence_failed = False
        self._persistence_io_threads: set[int] = set()
        self._writer_shutdown = threading.Event()
        # Writer thread is only needed when writing to SSD.
        self._writer_thread = None
        if not self._hot_cache_only:
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="ssd-cache-writer",
                daemon=True,
            )
            self._writer_thread.start()

        hot_info = ""
        if self._hot_cache_enabled:
            hot_info = f", hot_cache={format_bytes(hot_cache_max_bytes)}"
        # Log initialization with disk space info
        disk_info = ""
        if self._cache_dir:
            try:
                du = shutil.disk_usage(self._cache_dir)
                disk_info = (
                    f", disk_free={format_bytes(du.free)}, "
                    f"cache_used={format_bytes(self._tracked_ssd_size())}, "
                    f"incompatible_files="
                    f"{self._directory_index.count - self._index.count}"
                )
            except OSError:
                pass
        initial_limit = (
            self._get_effective_max_size() if self._auto_size else max_size_bytes
        )
        logger.info(
            f"PagedSSDCacheManager initialized: dir={self._cache_dir}, "
            f"max_size={format_bytes(initial_limit)}{hot_info}, "
            f"auto_size={self._auto_size}, "
            f"existing_files={self._index.count}{disk_info}"
        )

    # --- Hot cache helpers ---

    @staticmethod
    def _hot_cache_entry_size(entry: dict) -> int:
        """Calculate memory footprint of a hot cache entry.

        Entries from save_block() use 'tensors_raw' (raw bytes).
        Entries from _promote_to_hot_cache() may use 'arrays' (mx.array objects
        loaded from SSD, not from active inference — safe to retain).
        Staging buffers for queued SSD writes are not hot cache and count as 0.
        """
        if entry.get("staging"):
            return 0
        if "arrays" in entry:
            return sum(
                arr.nbytes for arr in entry["arrays"].values() if arr is not None
            )
        if "tensors_raw" in entry:
            return sum(len(raw) for raw, _, _ in entry["tensors_raw"].values())
        return 0

    def _effective_hot_cache_max_bytes(self) -> int:
        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.max_bytes
        return self._hot_cache_max_bytes

    def _hot_cache_available_bytes(self) -> int:
        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.remaining_bytes
        return max(0, self._hot_cache_max_bytes - self._hot_cache_total_bytes)

    def _handle_hot_cache_eviction(self, block_hash: bytes, entry: dict) -> None:
        self._stats["hot_cache_evictions"] += 1
        if entry.get("staging"):
            return  # Its SSD write is already queued.
        if not entry.get("dirty", True):
            logger.debug(
                "Evicted clean hot cache block %s; SSD copy already exists",
                block_hash.hex()[:16],
            )
            return
        self._enqueue_ssd_write(block_hash, entry)

    def _hot_cache_put(self, block_hash: bytes, entry: dict) -> None:
        """Add entry to hot cache, evicting LRU entries if capacity exceeded.

        Evicted entries are flushed to SSD via the background writer thread.
        """
        entry_size = self._hot_cache_entry_size(entry)
        evicted_entries: list = []

        if self._hot_cache_budget is not None:
            with self._hot_cache_lock:
                old = self._hot_cache.pop(block_hash, None)
                if old is not None:
                    self._hot_cache_total_bytes -= self._hot_cache_entry_size(old)
                self._hot_cache[block_hash] = entry
                self._hot_cache_total_bytes += entry_size

            metadata = entry.get("block_metadata")
            victims = self._hot_cache_budget.put(
                self, block_hash, entry_size, getattr(metadata, "parent_hash", None)
            )
            for owner, victim_hash in victims:
                evicted = owner._hot_cache_remove(victim_hash, update_budget=False)
                if evicted is not None:
                    owner._handle_hot_cache_eviction(victim_hash, evicted)
            return

        with self._hot_cache_lock:
            # Remove old entry if updating
            if block_hash in self._hot_cache:
                old = self._hot_cache.pop(block_hash)
                self._hot_cache_total_bytes -= self._hot_cache_entry_size(old)

            # Evict LRU entries until we have room
            while (
                self._hot_cache_total_bytes + entry_size > self._hot_cache_max_bytes
                and self._hot_cache
            ):
                evicted_hash, evicted = self._hot_cache.popitem(last=False)
                self._hot_cache_total_bytes -= self._hot_cache_entry_size(evicted)
                evicted_entries.append((evicted_hash, evicted))

            self._hot_cache[block_hash] = entry
            self._hot_cache_total_bytes += entry_size

        # Flush evicted entries to SSD outside the hot cache lock
        for evicted_hash, evicted in evicted_entries:
            self._handle_hot_cache_eviction(evicted_hash, evicted)

    def _enqueue_ssd_write(
        self,
        block_hash: bytes,
        entry: dict,
        *,
        blocking: bool = False,
    ) -> bool:
        """Enqueue a hot cache entry for SSD background write.

        Used when evicting from hot cache or flushing on shutdown.
        Adds block to SSD index before enqueueing write.

        All callers wait briefly for queue space. If saturation persists, the
        caller writes inline so dirty hot-cache blocks are never dropped just
        because the background writer is behind.
        """
        if self._hot_cache_only:
            return False
        if not entry.get("dirty", True):
            return True

        blk_meta = entry.get("block_metadata")
        if blk_meta is None:
            return False
        if not entry.get("tensors_raw"):
            return False

        if not (
            self._index.contains(block_hash)
            or self._make_room_for_block(
                block_hash, blk_meta.file_size, blk_meta.parent_hash
            )
        ):
            return False

        # 1. Buffer first — instant read-back for concurrent loads (CPD K1).
        #    Must precede _index.add so load_block never sees an index hit
        #    for a block that has no file and no buffer entry yet.
        with self._pending_write_hashes_lock:
            pending = self._pending_write_buffers.get(block_hash)
            # An eviction can arrive after a newer save of the same block.
            if (
                pending is not None
                and pending["block_metadata"].created_at >= blk_meta.created_at
            ):
                return True
            self._pending_write_buffers[block_hash] = entry
            self._pending_write_hashes.add(block_hash)

        # 2. Index second — makes the block discoverable in has_block/contains.
        if not self._index.contains(block_hash):
            self._index.add(blk_meta)

        # 3. Queue third — enqueue for background writer.
        try:
            item = (block_hash, entry)
            # Non-blocking callers (hot-cache LRU spill) also wait so a
            # transient writer backlog doesn't silently drop blocks. Blocking
            # callers (shutdown flush) use the same bounded wait.
            with self._persistence_io():
                self._write_queue.put(item, timeout=_PENDING_WRITE_PUT_TIMEOUT_SECONDS)
            logger.debug(
                f"Evicted hot cache block to SSD write queue: "
                f"{block_hash.hex()[:16]}..."
            )
            return True
        except queue.Full:
            self._stats["ssd_inline_write_fallbacks"] += 1
            logger.warning(
                f"SSD write queue saturated (cap={self._max_pending_writes}); "
                f"writing evicted block {block_hash.hex()[:16]} inline"
            )
            ok = self._write_block_file(block_hash, entry, source="inline-fallback")
            self._finish_write(block_hash, entry, ok)
            return ok

    def _hot_cache_get(
        self, block_hash: bytes, skip_rotating: bool = False
    ) -> dict | None:
        """Get entry from hot cache, updating LRU order. Returns None on miss."""
        with self._hot_cache_lock:
            entry = self._hot_cache.get(block_hash)
            if entry is None or (entry.get("rotating_on_ssd") and not skip_rotating):
                return None
            self._hot_cache.move_to_end(block_hash)
        if self._hot_cache_budget is not None:
            self._hot_cache_budget.touch(self, block_hash)
        return entry

    def _touch_ram_hit(self, block_hash: bytes, entry: dict) -> None:
        entry["block_metadata"].touch()
        self._index.touch(block_hash)
        if self._index.contains(block_hash):
            self._ram_hit_hashes.add(block_hash)

    def _stamp_ram_hit_files(self) -> None:
        for _ in range(len(self._ram_hit_hashes)):
            metadata = self._index.get(self._ram_hit_hashes.pop())
            if metadata is not None:
                times = (metadata.last_access, metadata.last_access)
                with contextlib.suppress(OSError):
                    os.utime(metadata.file_path, times)
            if not (self._writer_shutdown.is_set() or self._write_queue.empty()):
                break

    def _pending_write_buffer_get(self, block_hash: bytes) -> dict | None:
        """Get entry from pending-write buffer. Returns None on miss."""
        with self._pending_write_hashes_lock:
            return self._pending_write_buffers.get(block_hash)

    def _hot_cache_remove(
        self, block_hash: bytes, *, update_budget: bool = True
    ) -> dict | None:
        """Remove entry from hot cache if present."""
        with self._hot_cache_lock:
            old = self._hot_cache.pop(block_hash, None)
            if old:
                self._hot_cache_total_bytes -= self._hot_cache_entry_size(old)
        if old is not None and update_budget and self._hot_cache_budget is not None:
            self._hot_cache_budget.forget(self, block_hash)
        return old

    def _promote_to_hot_cache(
        self,
        block_hash: bytes,
        arrays: dict[str, Any],
        file_metadata: Any,
        metadata: PagedSSDBlockMetadata,
    ) -> bool:
        """Promote a block loaded from SSD into the hot cache.

        Keeps the freshly loaded arrays instead of serializing them back to
        bytes: mx.load already owns the tensor data, and a hot hit reads them
        directly. Returns True when the entry was retained, False on failure.
        """
        try:
            entry = {
                "arrays": arrays,
                "file_metadata": (
                    file_metadata if isinstance(file_metadata, dict) else {}
                ),
                "num_layers": metadata.num_layers,
                "layer_cache_types": metadata.layer_cache_types,
                "block_metadata": metadata,
                "dirty": False,
                "rotating_on_ssd": any(arr is None for arr in arrays.values()),
            }
            self._hot_cache_put(block_hash, entry)
            self._stats["hot_cache_promotions"] += 1
            return True
        except Exception as e:
            self._record_promotion_failure(block_hash, e)
            return False

    def _promote_pending_write_to_hot_cache(
        self,
        block_hash: bytes,
        entry: dict[str, Any],
    ) -> bool:
        """Retain a pending-write read in the hot tier when requested.

        A write-through block can be read while its background SSD write is
        still pending.  Treat that read the same as a disk read: otherwise
        whether it is promoted depends on a race with the writer thread.
        Keep the promoted copy dirty until its atomic SSD file is visible so
        an early eviction still preserves the block.

        Returns True when the entry was retained, False on failure or when
        the hot cache is disabled.
        """
        if not self._hot_cache_enabled:
            return False
        try:
            promoted_entry = dict(entry)
            block_metadata = promoted_entry.get("block_metadata")
            file_path = getattr(block_metadata, "file_path", None)
            promoted_entry["dirty"] = not (
                isinstance(file_path, Path) and file_path.exists()
            )
            self._hot_cache_put(block_hash, promoted_entry)
            self._stats["hot_cache_promotions"] += 1
            return True
        except Exception as e:
            self._record_promotion_failure(block_hash, e)
            return False

    def _record_promotion_failure(self, block_hash: bytes, exc: Exception) -> None:
        """Count a failed hot cache promotion and warn with throttling.

        Promotion failures are non-critical for the request being served
        (the reconstructed cache is already in hand), but a systematic
        failure would leave the hot tier permanently empty with no signal,
        so surface it in stats and a throttled warning (#2662).
        """
        self._stats["hot_cache_promotion_failures"] += 1
        now = time.monotonic()
        if now - self._last_promotion_failure_warn < 60.0:
            return
        self._last_promotion_failure_warn = now
        logger.warning(
            "Hot cache promotion failed for block %s: %s "
            "(%d promotion failures total)",
            block_hash.hex()[:16],
            exc,
            self._stats["hot_cache_promotion_failures"],
        )

    def _init_directories(self) -> None:
        """Create cache directory structure."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories for first hex character
        for char in self.SUBDIR_CHARS:
            subdir = self._cache_dir / char
            subdir.mkdir(exist_ok=True)

    def _get_file_path(self, block_hash: bytes) -> Path:
        """
        Get file path for a block hash.

        Uses first character of hex hash as subdirectory.

        Args:
            block_hash: Block content hash.

        Returns:
            Path to the safetensors file.
        """
        hash_hex = block_hash.hex()
        subdir = hash_hex[0]  # First character
        filename = f"{hash_hex}.safetensors"
        return self._cache_dir / subdir / filename

    @staticmethod
    def _gdn_signature_digest(cache_signature: str) -> str:
        """Return the stable directory component for a cache signature."""
        return hashlib.sha256(cache_signature.encode("utf-8")).hexdigest()

    def _get_gdn_sidecar_path(
        self, source_block_hash: bytes, cache_signature: str
    ) -> Path:
        """Return the durable sidecar path for a source block/signature pair."""
        signature_digest = self._gdn_signature_digest(cache_signature)
        return (
            self._cache_dir
            / self._GDN_SIDECAR_DIRNAME
            / signature_digest
            / f"{source_block_hash.hex()}.safetensors"
        )

    def _is_safe_gdn_sidecar_file(self, file_path: Path) -> bool:
        """Reject sidecars that escape the cache root through symlinks."""
        if self._cache_dir is None:
            return False
        sidecar_root = self._cache_dir / self._GDN_SIDECAR_DIRNAME
        if (
            sidecar_root.is_symlink()
            or file_path.parent.is_symlink()
            or file_path.is_symlink()
        ):
            return False
        try:
            file_path.resolve(strict=True).relative_to(
                self._cache_dir.resolve(strict=True)
            )
        except (OSError, ValueError):
            return False
        return file_path.is_file()

    def _unlink_gdn_sidecar_file(self, metadata: GDNCheckpointMetadata) -> bool:
        """Unlink one indexed sidecar without following swapped parent symlinks.

        The index stores a pathname that was safe when it was discovered or
        committed.  A later replacement of ``_gdn_sidecars`` (or its signature
        directory) with a symlink must not turn forget/LRU/clear into an unlink
        outside the cache.  Open both directories without following symlinks,
        validate the leaf with ``lstat`` semantics, then unlink relative to the
        already-open directory descriptor.

        Returns ``False`` for an unsafe path. A missing file is treated as
        successfully absent. Other OS errors are raised so callers can restore
        the index entry and retry later.
        """
        if self._cache_dir is None:
            return False

        digest = metadata.cache_signature_digest
        if len(digest) != self._GDN_SIGNATURE_DIGEST_LENGTH:
            return False
        try:
            bytes.fromhex(digest)
        except ValueError:
            return False

        sidecar_root = self._cache_dir / self._GDN_SIDECAR_DIRNAME
        file_name = f"{metadata.source_block_hash.hex()}.safetensors"
        expected_path = sidecar_root / digest / file_name
        if Path(metadata.file_path) != expected_path:
            logger.warning(
                "Refusing to unlink unexpected GDN sidecar path: %s",
                metadata.file_path,
            )
            return False

        directory_flags = os.O_RDONLY
        directory_flags |= getattr(os, "O_DIRECTORY", 0)
        directory_flags |= getattr(os, "O_NOFOLLOW", 0)
        root_fd = signature_fd = None
        try:
            root_fd = os.open(sidecar_root, directory_flags)
            signature_fd = os.open(digest, directory_flags, dir_fd=root_fd)
            try:
                file_stat = os.stat(
                    file_name,
                    dir_fd=signature_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return True
            if not stat.S_ISREG(file_stat.st_mode):
                logger.warning(
                    "Refusing to unlink non-regular GDN sidecar: %s",
                    expected_path,
                )
                return False
            try:
                os.unlink(file_name, dir_fd=signature_fd)
            except FileNotFoundError:
                return True
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                logger.warning(
                    "Refusing to unlink through unsafe GDN sidecar path: %s",
                    expected_path,
                )
                return False
            raise
        finally:
            if signature_fd is not None:
                os.close(signature_fd)
            if root_fd is not None:
                os.close(root_fd)

    def _tracked_ssd_size(self) -> int:
        """Return all main-KV and GDN-sidecar bytes in the cache directory.

        Sidecars deliberately share the configured SSD budget with main KV
        files, so a long GDN history cannot grow without participating in the
        same size enforcement path.
        """
        return self._directory_index.total_size + self._gdn_sidecar_index.total_size

    def _tracked_ssd_count(self) -> int:
        """Return the count of tracked main-KV and GDN-sidecar files."""
        return self._directory_index.count + self._gdn_sidecar_index.count

    def _scan_existing_files(self) -> None:
        """Scan cache directory for existing files and build the compatible index.

        Reconciles the persisted SQLite WAL metadata catalog against a single
        ``os.scandir()`` pass across ``SUBDIR_CHARS`` and ``_gdn_sidecars``.
        Unchanged files (matching ``file_size`` and ``mtime_ns``) reuse catalog
        metadata without opening or parsing ``.safetensors`` headers.

        Only blocks compatible with the currently loaded model/layout are
        indexed. Incompatible blocks are left on disk so a shared SSD cache
        directory can safely serve multiple loaded models without one model's
        startup scan deleting another model's cache.
        """
        cache_dir = self._cache_dir
        if cache_dir is None:
            return
        logger.info(f"Scanning SSD cache directory: {cache_dir}")

        scanned = 0
        indexed = 0
        catalog_hits = 0
        skipped_incompatible = 0
        skipped_incompatible_bytes = 0
        errors = 0
        orphaned_tmp_cleaned = 0
        unreadable_orphans = 0

        catalog_blocks: dict[bytes, tuple[str, PagedSSDBlockMetadata]] = {}
        catalog_sidecars: dict[tuple[str, bytes], tuple[str, GDNCheckpointMetadata]] = (
            {}
        )
        if self._catalog is not None:
            # Flush any pending writes from another manager sharing this directory
            # before loading the catalog snapshot.
            self._catalog.flush()
            catalog_blocks, catalog_sidecars = self._catalog.load_all()

        seen_block_hashes: set[bytes] = set()
        catalog_block_upserts: list[PagedSSDBlockMetadata] = []
        catalog_block_deletes: list[bytes] = []
        compat_cache: dict[tuple[str, int, int, tuple[str, ...] | None, str], bool] = {}
        lct_tuple_cache: dict[int, tuple[str, ...]] = {}
        compatible_batch: list[tuple[PagedSSDBlockMetadata, bool]] = []
        incompatible_batch: list[tuple[PagedSSDBlockMetadata, bool]] = []

        evicted_during_scan = self._directory_index.register_scan_evictions()
        dir_index_has_entries = self._directory_index.count > 0
        _fromhex = bytes.fromhex
        try:
            for subdir in self.SUBDIR_CHARS:
                subdir_path = cache_dir / subdir
                try:
                    dir_iter = os.scandir(subdir_path)
                except OSError:
                    continue

                with dir_iter:
                    for entry in dir_iter:
                        name = entry.name
                        if not name.endswith(".safetensors"):
                            continue
                        scanned += 1
                        try:
                            stem = name[:-12]
                            known: PagedSSDBlockMetadata | None = None
                            try:
                                stem_hash = _fromhex(stem)
                            except ValueError:
                                stem_hash = None
                            if dir_index_has_entries and stem_hash is not None:
                                candidate = self._directory_index.get(stem_hash)
                                if (
                                    candidate is not None
                                    and str(candidate.file_path) == entry.path
                                ):
                                    known = candidate

                            if known is not None:
                                metadata = known.__copy__()
                                seen_block_hashes.add(metadata.block_hash)
                                from_disk = False
                            else:
                                try:
                                    entry_stat = entry.stat()
                                except OSError:
                                    continue

                                catalog_entry = (
                                    catalog_blocks.get(stem_hash)
                                    if stem_hash is not None
                                    else None
                                )
                                if (
                                    catalog_entry is not None
                                    and catalog_entry[1].file_size == entry_stat.st_size
                                    and catalog_entry[1].mtime_ns
                                    == entry_stat.st_mtime_ns
                                    and catalog_entry[0] == entry.path
                                    and catalog_entry[1].format_version
                                    in _READABLE_CACHE_FORMAT_VERSIONS
                                ):
                                    metadata = catalog_entry[1]
                                    catalog_hits += 1
                                    seen_block_hashes.add(metadata.block_hash)
                                    if dir_index_has_entries:
                                        known = self._directory_index.get(
                                            metadata.block_hash
                                        )
                                        if known is not None:
                                            metadata.last_access = known.last_access
                                    from_disk = known is None
                                else:
                                    file_path = Path(entry.path)
                                    disk_metadata = self._read_file_metadata(file_path)
                                    if disk_metadata is None:
                                        # An unreadable tmp file is a torn write. Skip recent
                                        # ones, which another manager may still be writing.
                                        tmp_is_stale = (
                                            time.time() - entry_stat.st_mtime
                                            > _STALE_TMP_CLEANUP_SECONDS
                                        )
                                        if (
                                            "_tmp_" in stem or stem.endswith("_tmp")
                                        ) and tmp_is_stale:
                                            with contextlib.suppress(OSError):
                                                file_path.unlink()
                                            orphaned_tmp_cleaned += 1
                                        else:
                                            unreadable_orphans += 1
                                        if (
                                            catalog_entry is not None
                                            and stem_hash is not None
                                        ):
                                            catalog_block_deletes.append(stem_hash)
                                        continue
                                    metadata = disk_metadata
                                    seen_block_hashes.add(metadata.block_hash)
                                    known = self._directory_index.get(
                                        metadata.block_hash
                                    )
                                    if known is not None:
                                        # Another manager's reads are newer than the file mtime.
                                        metadata.last_access = known.last_access
                                    from_disk = known is None
                                    catalog_block_upserts.append(metadata)

                            lct = metadata.layer_cache_types
                            if lct is not None:
                                lct_id = id(lct)
                                lct_tuple = lct_tuple_cache.get(lct_id)
                                if lct_tuple is None:
                                    lct_tuple = tuple(lct)
                                    lct_tuple_cache[lct_id] = lct_tuple
                            else:
                                lct_tuple = None
                            compat_key = (
                                metadata.model_name,
                                metadata.num_layers,
                                metadata.block_size,
                                lct_tuple,
                                metadata.cache_signature,
                            )
                            is_compat = compat_cache.get(compat_key)
                            if is_compat is None:
                                is_compat = self._is_compatible_block(metadata)
                                compat_cache[compat_key] = is_compat

                            if not is_compat:
                                skipped_incompatible += 1
                                skipped_incompatible_bytes += metadata.file_size
                                if from_disk:
                                    incompatible_batch.append((metadata, True))
                                continue
                            compatible_batch.append((metadata, from_disk))
                        except Exception as e:
                            logger.warning(f"Failed to read {entry.path}: {e}")
                            errors += 1

            if incompatible_batch:
                self._directory_index.add_batch(
                    incompatible_batch, evicted=evicted_during_scan
                )
            if compatible_batch:
                indexed = self._index.add_batch(
                    compatible_batch, evicted=evicted_during_scan
                )
        finally:
            self._directory_index.unregister_scan_evictions(evicted_during_scan)

        # Prune catalog block rows whose files no longer exist on disk (unless
        # concurrently held in _directory_index by another manager's pending write).
        for bh in catalog_blocks:
            if bh not in seen_block_hashes and not self._directory_index.contains(bh):
                catalog_block_deletes.append(bh)

        (
            sidecars_indexed,
            sidecars_skipped,
            sidecars_bytes,
            catalog_sidecar_upserts,
            catalog_sidecar_deletes,
        ) = self._scan_existing_gdn_sidecars(catalog_sidecars)

        if self._catalog is not None:
            self._catalog.apply_reconciliation(
                block_upserts=catalog_block_upserts,
                block_deletes=catalog_block_deletes,
                sidecar_upserts=catalog_sidecar_upserts,
                sidecar_deletes=catalog_sidecar_deletes,
            )

        self._directory_index.sort_lru_by_last_access()
        self._gdn_sidecar_index.sort_lru_by_last_access()

        log_msg = (
            f"SSD cache scan complete: scanned={scanned}, indexed={indexed}, "
            f"catalog_hits={catalog_hits}, errors={errors}, "
            f"total_size={format_bytes(self._tracked_ssd_size())}, "
            f"gdn_sidecars={sidecars_indexed}"
        )
        if skipped_incompatible > 0:
            log_msg += (
                f", skipped_incompatible={skipped_incompatible} blocks "
                f"({format_bytes(skipped_incompatible_bytes)})"
            )
        if sidecars_skipped > 0:
            log_msg += f", skipped_gdn_sidecars={sidecars_skipped}"
        if sidecars_bytes > 0:
            log_msg += f", gdn_size={format_bytes(sidecars_bytes)}"
        if orphaned_tmp_cleaned > 0:
            log_msg += f", removed_torn_tmp={orphaned_tmp_cleaned}"
        if unreadable_orphans > 0:
            log_msg += (
                f", unreadable_orphans={unreadable_orphans} "
                f"(left on disk; not indexed or budgeted)"
            )
        logger.info(log_msg)

        # Startup can find a cache directory that already exceeds the shared
        # SSD budget. Converge immediately before serving requests.
        tracked_size = self._tracked_ssd_size()
        if tracked_size > 0 and tracked_size > self._get_effective_max_size():
            tracked_count = self._tracked_ssd_count()
            self._enforce_size_limit_for_new_block(0, unbounded=True)
            logger.warning(
                "SSD cache startup cleanup: evicted=%d, freed=%s, remaining=%s, "
                "limit=%s",
                tracked_count - self._tracked_ssd_count(),
                format_bytes(tracked_size - self._tracked_ssd_size()),
                format_bytes(self._tracked_ssd_size()),
                format_bytes(self._get_effective_max_size()),
            )

    def _scan_existing_gdn_sidecars(
        self,
        catalog_sidecars: (
            dict[tuple[str, bytes], tuple[str, GDNCheckpointMetadata]] | None
        ) = None,
    ) -> tuple[
        int,
        int,
        int,
        list[GDNCheckpointMetadata],
        list[tuple[str, bytes]],
    ]:
        """Index existing sidecars using only path, stat, and catalog metadata.

        The sidecar is an opaque safetensors file.  Startup must not load or
        rewrite it merely to rebuild the LRU index, so the signature digest and
        source hash are recovered from the namespace path and timestamps/sizes
        are recovered from ``stat`` (reusing persisted catalog metadata when
        ``file_size`` and ``mtime_ns`` match).
        """
        catalog_sidecars = catalog_sidecars or {}
        upserts: list[GDNCheckpointMetadata] = []
        deletes: list[tuple[str, bytes]] = []
        if self._cache_dir is None:
            return 0, 0, 0, upserts, deletes
        root = self._cache_dir / self._GDN_SIDECAR_DIRNAME
        if root.is_symlink() or not root.is_dir():
            for key in catalog_sidecars:
                if not self._gdn_sidecar_index.contains(key[1], key[0]):
                    deletes.append(key)
            return 0, 0, 0, upserts, deletes

        indexed = 0
        skipped = 0
        total_bytes = 0
        seen_keys: set[tuple[str, bytes]] = set()
        try:
            root_iter = os.scandir(root)
        except OSError:
            return 0, 0, 0, upserts, deletes

        with root_iter:
            for sig_entry in root_iter:
                try:
                    if sig_entry.is_symlink() or not sig_entry.is_dir(
                        follow_symlinks=False
                    ):
                        continue
                except OSError:
                    continue
                digest = sig_entry.name
                if len(digest) != self._GDN_SIGNATURE_DIGEST_LENGTH:
                    skipped += 1
                    continue
                try:
                    bytes.fromhex(digest)
                except ValueError:
                    skipped += 1
                    continue
                try:
                    sig_iter = os.scandir(sig_entry.path)
                except OSError:
                    continue
                with sig_iter:
                    for file_entry in sig_iter:
                        name = file_entry.name
                        if not name.endswith(".safetensors"):
                            continue
                        try:
                            source_hash = bytes.fromhex(name[:-12])
                            if (
                                not source_hash
                                or file_entry.is_symlink()
                                or not file_entry.is_file(follow_symlinks=False)
                            ):
                                raise ValueError("invalid sidecar source hash or file")
                            stat_result = file_entry.stat(follow_symlinks=False)
                            key = (digest, source_hash)
                            seen_keys.add(key)
                            catalog_entry = catalog_sidecars.get(key)
                            if (
                                catalog_entry is not None
                                and catalog_entry[1].file_size == stat_result.st_size
                                and catalog_entry[1].mtime_ns == stat_result.st_mtime_ns
                                and catalog_entry[0] == file_entry.path
                            ):
                                metadata = catalog_entry[1]
                            else:
                                metadata = GDNCheckpointMetadata(
                                    source_block_hash=source_hash,
                                    cache_signature_digest=digest,
                                    file_path=Path(file_entry.path),
                                    file_size=stat_result.st_size,
                                    token_count=0,
                                    model_name="",
                                    block_size=0,
                                    created_at=stat_result.st_ctime,
                                    last_access=stat_result.st_mtime,
                                    mtime_ns=stat_result.st_mtime_ns,
                                    ctime_ns=stat_result.st_ctime_ns,
                                )
                                upserts.append(metadata)
                            if not self._gdn_sidecar_index.contains(
                                source_hash, digest
                            ):
                                self._gdn_sidecar_index.add(metadata)
                            indexed += 1
                            total_bytes += stat_result.st_size
                        except (OSError, ValueError) as e:
                            skipped += 1
                            logger.debug(
                                "Skipping GDN sidecar %s: %s", file_entry.path, e
                            )

        for key in catalog_sidecars:
            if key not in seen_keys and not self._gdn_sidecar_index.contains(
                key[1], key[0]
            ):
                deletes.append(key)

        return indexed, skipped, total_bytes, upserts, deletes

    def commit_gdn_checkpoint_file(
        self,
        source_block_hash: bytes,
        staged_path: Path,
        *,
        token_count: int,
        model_name: str,
        cache_signature: str,
        block_size: int,
    ) -> Path | None:
        """Atomically promote a request-local recurrent snapshot to SSD."""
        if self._hot_cache_only or self._cache_dir is None:
            return None
        if not isinstance(source_block_hash, bytes) or not source_block_hash:
            return None
        staged_path = Path(staged_path)
        try:
            staged_stat = staged_path.stat()
            if staged_path.is_symlink() or not staged_path.is_file():
                return None
        except OSError:
            return None

        signature_digest = self._gdn_signature_digest(cache_signature)
        final_path = self._get_gdn_sidecar_path(source_block_hash, cache_signature)
        effective_max = self._get_effective_max_size()
        with self._lock:
            try:
                sidecar_root = self._cache_dir / self._GDN_SIDECAR_DIRNAME
                sidecar_root.mkdir(parents=True, exist_ok=True)
                if (
                    sidecar_root.is_symlink()
                    or sidecar_root.resolve(strict=True).parent
                    != self._cache_dir.resolve(strict=True)
                ):
                    logger.warning("Rejecting unsafe GDN sidecar root")
                    return None
                final_path.parent.mkdir(parents=True, exist_ok=True)
                if (
                    final_path.parent.is_symlink()
                    or final_path.parent.resolve(strict=True).parent
                    != sidecar_root.resolve(strict=True)
                ):
                    logger.warning("Rejecting unsafe GDN sidecar destination")
                    return None
                if staged_stat.st_dev != final_path.parent.stat().st_dev:
                    logger.warning("Rejecting cross-filesystem GDN sidecar promotion")
                    return None
                old = self._gdn_sidecar_index.remove(
                    source_block_hash, signature_digest
                )
                try:
                    # Temporarily remove the destination from LRU accounting so
                    # size enforcement cannot evict/unlink the checkpoint being
                    # replaced. Account for the full incoming file while the old
                    # entry is protected; on promotion failure the old metadata
                    # is restored below and its file remains intact.
                    block = self._directory_index.get(source_block_hash)
                    parent_hash = block.parent_hash if block is not None else None
                    if not self._enforce_size_limit_for_new_block(
                        staged_stat.st_size,
                        keep=(
                            (source_block_hash, parent_hash)
                            if parent_hash is not None
                            else (source_block_hash,)
                        ),
                        effective_max=effective_max,
                    ):
                        raise OSError(errno.ENOSPC, "no room beside its own chain")
                    os.replace(staged_path, final_path)
                    _fsync_parent_dir(final_path)
                    committed_at = time.time()
                    # os.replace preserves the staging file's timestamps. Stamp
                    # the actual commit/access time so a restart reconstructs LRU
                    # order from a meaningful mtime rather than stale staging age.
                    with contextlib.suppress(OSError):
                        os.utime(final_path, (committed_at, committed_at))
                    try:
                        final_stat = final_path.stat()
                        final_mtime_ns = final_stat.st_mtime_ns
                        final_ctime_ns = final_stat.st_ctime_ns
                    except OSError:
                        final_mtime_ns = int(committed_at * 1_000_000_000)
                        final_ctime_ns = final_mtime_ns
                    sidecar_meta = GDNCheckpointMetadata(
                        source_block_hash=source_block_hash,
                        cache_signature_digest=signature_digest,
                        file_path=final_path,
                        file_size=staged_stat.st_size,
                        token_count=int(token_count),
                        model_name=model_name,
                        block_size=int(block_size),
                        created_at=committed_at,
                        last_access=committed_at,
                        mtime_ns=final_mtime_ns,
                        ctime_ns=final_ctime_ns,
                    )
                    self._gdn_sidecar_index.add(sidecar_meta)
                    if self._catalog is not None:
                        self._catalog.enqueue_sidecar_upsert(sidecar_meta)
                    return final_path
                except OSError:
                    if old is not None and self._is_safe_gdn_sidecar_file(
                        old.file_path
                    ):
                        self._gdn_sidecar_index.add(old)
                    raise
            except OSError as exc:
                logger.warning("Failed to commit GDN sidecar: %s", exc)
                return None

    def get_gdn_checkpoint_file(
        self, source_block_hash: bytes, cache_signature: str
    ) -> Path | None:
        """Return a sidecar path and touch its in-memory/on-disk LRU state."""
        lookup = self.get_gdn_checkpoint_file_with_diagnostic(
            source_block_hash, cache_signature
        )
        return lookup.file_path if lookup is not None else None

    def get_gdn_checkpoint_file_with_diagnostic(
        self, source_block_hash: bytes, cache_signature: str
    ) -> GDNCheckpointLookup | None:
        """Resolve a sidecar without hiding reduced-to-FP32 fallback.

        ``get_gdn_checkpoint_file`` retains its historical ``Path`` return
        type.  Restore callers that need proof of the selected namespace use
        this richer companion API instead.
        """
        if self._hot_cache_only or self._cache_dir is None:
            return None
        if not isinstance(source_block_hash, bytes) or not source_block_hash:
            return None
        if not isinstance(cache_signature, str):
            return None

        with self._lock:
            metadata = None
            signature_digest = ""
            selected_candidate_index = -1
            candidates = self._gdn_signature_candidates(cache_signature)
            for candidate_index, candidate in enumerate(candidates):
                candidate_digest = self._gdn_signature_digest(candidate)
                candidate_metadata = self._gdn_sidecar_index.get(
                    source_block_hash, candidate_digest
                )
                if candidate_metadata is None:
                    continue
                if not self._is_safe_gdn_sidecar_file(
                    candidate_metadata.file_path
                ):
                    self._gdn_sidecar_index.remove(
                        source_block_hash, candidate_digest
                    )
                    if self._catalog is not None:
                        self._catalog.enqueue_sidecar_delete(
                            candidate_digest, source_block_hash
                        )
                    continue
                metadata = candidate_metadata
                signature_digest = candidate_digest
                selected_candidate_index = candidate_index
                break
            if metadata is None:
                return None

            requested_state_dtype = self._gdn_state_dtype_from_signature(
                cache_signature
            )
            used_legacy_fp32_fallback = selected_candidate_index > 0
            effective_state_dtype = (
                "fp32" if used_legacy_fp32_fallback else requested_state_dtype
            )
            if used_legacy_fp32_fallback:
                self._gdn_legacy_fp32_fallbacks += 1

            self._gdn_sidecar_index.touch(source_block_hash, signature_digest)
            touched_mtime_ns: int | None = None
            try:
                # Persist the LRU touch across manager restarts without
                # touching the opaque safetensors payload itself.
                os.utime(metadata.file_path, None)
                touched_mtime_ns = metadata.file_path.stat().st_mtime_ns
                metadata.mtime_ns = touched_mtime_ns
            except OSError as e:
                logger.debug("Failed to persist GDN sidecar LRU touch: %s", e)
            if self._catalog is not None:
                self._catalog.enqueue_sidecar_touch(
                    signature_digest,
                    source_block_hash,
                    metadata.last_access,
                    touched_mtime_ns,
                )
            return GDNCheckpointLookup(
                file_path=metadata.file_path,
                requested_state_dtype=requested_state_dtype,
                effective_state_codec=_GDN_STATE_CODEC_BY_DTYPE[
                    effective_state_dtype
                ],
                used_legacy_fp32_fallback=used_legacy_fp32_fallback,
            )

    def has_gdn_checkpoint(
        self, source_block_hash: bytes, cache_signature: str
    ) -> bool:
        """Return whether an indexed, existing sidecar is available."""
        if self._hot_cache_only or self._cache_dir is None:
            return False
        if not isinstance(source_block_hash, bytes) or not source_block_hash:
            return False
        if not isinstance(cache_signature, str):
            return False

        with self._lock:
            for candidate in self._gdn_signature_candidates(cache_signature):
                signature_digest = self._gdn_signature_digest(candidate)
                metadata = self._gdn_sidecar_index.get(
                    source_block_hash, signature_digest
                )
                if metadata is None:
                    continue
                if metadata.file_path.is_file():
                    return True
                self._gdn_sidecar_index.remove(
                    source_block_hash, signature_digest
                )
                if self._catalog is not None:
                    self._catalog.enqueue_sidecar_delete(
                        signature_digest, source_block_hash
                    )
            return False

    def forget_gdn_checkpoint(
        self, source_block_hash: bytes, cache_signature: str
    ) -> bool:
        """Remove a sidecar from the index and delete its durable file."""
        if self._hot_cache_only or self._cache_dir is None:
            return False
        if not isinstance(source_block_hash, bytes) or not source_block_hash:
            return False
        if not isinstance(cache_signature, str):
            return False

        with self._lock:
            metadata = None
            for candidate in self._gdn_signature_candidates(cache_signature):
                signature_digest = self._gdn_signature_digest(candidate)
                metadata = self._gdn_sidecar_index.remove(
                    source_block_hash, signature_digest
                )
                if metadata is not None:
                    break
            if metadata is None:
                return False
            try:
                deleted = self._unlink_gdn_sidecar_file(metadata)
                if not deleted:
                    self._gdn_sidecar_index.add(metadata)
                elif self._catalog is not None:
                    self._catalog.enqueue_sidecar_delete(
                        metadata.cache_signature_digest,
                        metadata.source_block_hash,
                    )
                return deleted
            except OSError as e:
                # Restore accounting if the file could not be removed. The
                # sidecar remains a valid cache entry and can be retried.
                self._gdn_sidecar_index.add(metadata)
                logger.warning(
                    "Failed to forget GDN sidecar %s: %s", metadata.file_path, e
                )
                return False

    def _is_compatible_block(self, metadata: PagedSSDBlockMetadata) -> bool:
        """Return True when a block can be indexed for this manager."""
        if self._expected_model_name and metadata.model_name:
            if metadata.model_name != self._expected_model_name:
                return False
        if self._expected_num_layers > 0 and metadata.num_layers > 0:
            if metadata.num_layers != self._expected_num_layers:
                return False
        if self._expected_block_size > 0:
            if metadata.block_size <= 0:
                return False
            if metadata.block_size != self._expected_block_size:
                return False
        if self._expected_layer_cache_types is not None:
            if _canonicalize_layer_cache_types(
                metadata.layer_cache_types
            ) != _canonicalize_layer_cache_types(self._expected_layer_cache_types):
                return False
        # Always gate the payload layout.  A manager without any other
        # expectation still must not index a split block as an embedded block
        # (or vice versa).  Signatures from before layout stamping default to
        # embedded inside ``_is_compatible_cache_signature``.
        if not self._is_compatible_cache_signature(metadata):
            return False
        return True

    def _is_compatible_cache_signature(self, metadata: PagedSSDBlockMetadata) -> bool:
        """Return True when a saved cache_signature matches enabled checks."""
        if not metadata.cache_signature:
            # Missing layout metadata is the historical embedded format. It
            # remains readable for the embedded profile, but cannot prove a
            # split block and therefore must not enter the split index.
            return (
                self._payload_layout == "embedded"
                and self._signature_bits_match({})
                and self._signature_numerics_match({})
            )

        try:
            payload = json.loads(metadata.cache_signature)
        except (TypeError, ValueError):
            expected_signature = (
                self._expected_cache_signature()
                if self._expected_layer_cache_types is not None
                else ""
            )
            return (
                not expected_signature or metadata.cache_signature == expected_signature
            )

        if not isinstance(payload, dict):
            return False
        # Old signatures did not carry this field and are embedded combined
        # blocks by definition. This keeps the existing 2/3/4 reader path
        # usable while making split and embedded signatures distinct.
        if payload.get("payload_layout", "embedded") != self._payload_layout:
            return False

        if self._expected_model_name:
            if payload.get("model_name", "") != self._expected_model_name:
                return False

        if self._expected_num_layers > 0:
            try:
                num_layers = int(payload.get("num_layers", 0) or 0)
            except (TypeError, ValueError):
                num_layers = 0
            if num_layers > 0 and num_layers != self._expected_num_layers:
                return False

        if self._expected_block_size > 0:
            try:
                block_size = int(payload.get("block_size", 0) or 0)
            except (TypeError, ValueError):
                block_size = 0
            if block_size > 0 and block_size != self._expected_block_size:
                return False

        if self._expected_layer_cache_types is not None:
            layer_cache_types = payload.get("layer_cache_types")
            if not isinstance(layer_cache_types, (list, tuple)):
                return False
            if _canonicalize_layer_cache_types(
                layer_cache_types
            ) != _canonicalize_layer_cache_types(self._expected_layer_cache_types):
                return False

        # The block must PROVE a matching CacheList sub composition — an
        # unstamped or mismatched block would rebuild a CacheList whose
        # sub arity/classes disagree with the live model.
        if (
            self._expected_cachelist_subtypes is not None
            and payload.get("cachelist_subtypes") != self._expected_cachelist_subtypes
        ):
            return False

        if not self._signature_bits_match(payload):
            return False

        return self._signature_numerics_match(payload)

    def _signature_numerics_match(self, signature_payload: dict) -> bool:
        """True when a block was computed with the live model's numerics."""
        if not self._expected_numerics_known:
            return True
        return signature_payload.get("numerics") == self._expected_numerics

    def _signature_bits_match(self, signature_payload: dict) -> bool:
        """True when a block's recorded TurboQuant depth satisfies expectations.

        With no expected depth every block passes. With one, the block must
        PROVE a matching depth: the packed state width is
        ``ceil(head_dim * bits / 32)``, so a block written at another depth —
        or one with no recorded depth (pre-depth-stamping saves) — has an
        incompatible or unverifiable width, and restoring it poisons batch
        concatenation (#2045).
        """
        if self._expected_turboquant_kv_bits is None:
            return True
        bits = signature_payload.get("turboquant_kv_bits")
        if bits is None:
            return False
        try:
            return float(bits) == self._expected_turboquant_kv_bits
        except (TypeError, ValueError):
            return False

    def is_signature_compatible(self, cache_signature: str) -> bool:
        """Per-block signature gate for restore paths that bypass the
        index scan (hot-cache / pending-write loads never pass through
        ``_is_compatible_block``). Checks the expectation-gated signature
        fields: TurboQuant depth and CacheList sub composition.
        """
        return self.signature_mismatch_reason(cache_signature) is None

    def signature_mismatch_reason(self, cache_signature: str) -> str | None:
        """Describe the first expectation-gated signature mismatch."""
        cache_signature = cache_signature or ""
        try:
            signature_payload = json.loads(cache_signature) if cache_signature else {}
        except (TypeError, ValueError):
            signature_payload = {}
        if not isinstance(signature_payload, dict):
            return "invalid cache signature payload"
        expected_types = _canonicalize_layer_cache_types(self._expected_layer_cache_types)
        actual_types = signature_payload.get("layer_cache_types")
        if not isinstance(actual_types, list) or not all(
            isinstance(name, str) for name in actual_types
        ):
            actual_types = None
        actual_types = _canonicalize_layer_cache_types(actual_types)
        if (
            expected_types is not None
            and expected_types != actual_types
            and (
                any(
                    name in (*_AFFINE_CACHE_TYPES, *_QSA_QUANTIZED_CACHE_TYPES)
                    for name in expected_types
                )
                or any(
                    name in (*_AFFINE_CACHE_TYPES, *_QSA_QUANTIZED_CACHE_TYPES)
                    for name in (actual_types or [])
                )
            )
        ):
            return f"layer cache types: expected {expected_types}, got {actual_types}"
        actual_layout = signature_payload.get("payload_layout", "embedded")
        if actual_layout != self._payload_layout:
            return (
                f"payload layout: expected {self._payload_layout}, "
                f"got {actual_layout}"
            )
        if not self._signature_bits_match(signature_payload):
            actual_bits = _signature_turboquant_bits(cache_signature)
            actual = "missing" if actual_bits is None else str(actual_bits)
            return (
                "TurboQuant depth: expected "
                f"{self._expected_turboquant_kv_bits}, got {actual}"
            )
        if not self._signature_numerics_match(signature_payload):
            return (
                f"numerics: expected {self._expected_numerics}, "
                f"got {signature_payload.get('numerics')}"
            )

        expected_subtypes = self._expected_cachelist_subtypes
        if expected_subtypes is None:
            return None

        actual_subtypes = _signature_cachelist_subtypes(cache_signature)
        if actual_subtypes == expected_subtypes:
            return None

        actual_layers = actual_subtypes or {}

        def _layer_sort_key(layer: str) -> tuple[int, int | str]:
            try:
                return (0, int(layer))
            except (TypeError, ValueError):
                return (1, str(layer))

        for layer in sorted(
            set(expected_subtypes) | set(actual_layers), key=_layer_sort_key
        ):
            expected = expected_subtypes.get(layer)
            actual = actual_layers.get(layer)
            if expected != actual:
                return (
                    f"CacheList sub composition at layer {layer}: "
                    f"expected {expected}, got {actual}"
                )

        return "CacheList sub composition mismatch"

    def cache_signature_for(
        self,
        *,
        model_name: str,
        num_layers: int,
        block_size: int,
        layer_cache_types: list[str],
        turboquant_kv_bits: float | None = None,
        cachelist_subtypes: dict[str, list[str]] | None = None,
    ) -> str:
        """Build a signature using this manager's expected layout settings.

        Omitted TurboQuant and CacheList arguments inherit the manager's
        expectation, which lets prefix-cache callers produce the exact same
        signature as ``save_block`` without reaching into private fields.

        GDN sidecar lookups hash this signature into a directory name, so
        unlike block metadata checks there is no compare-time normalization.
        Wrapper spellings must collapse here: a warm-restored request
        extracts ``SizedArraysCache`` while block metadata says
        ``ArraysCache``, and without canonicalization the commit and restore
        paths address different sidecar directories.
        """
        if turboquant_kv_bits is None:
            turboquant_kv_bits = self._expected_turboquant_kv_bits
        if cachelist_subtypes is None:
            cachelist_subtypes = self._expected_cachelist_subtypes
        return _cache_compat_signature(
            model_name=model_name,
            num_layers=num_layers,
            block_size=block_size,
            layer_cache_types=_canonicalize_layer_cache_types(layer_cache_types)
            or [],
            turboquant_kv_bits=turboquant_kv_bits,
            cachelist_subtypes=cachelist_subtypes,
            payload_layout=self._payload_layout,
            numerics=self._expected_numerics,
        )

    def gdn_cache_signature_for(
        self,
        *,
        model_name: str,
        num_layers: int,
        block_size: int,
        layer_cache_types: list[str],
        turboquant_kv_bits: float | None = None,
        cachelist_subtypes: dict[str, list[str]] | None = None,
    ) -> str:
        """Build a sidecar namespace signature without invalidating KV blocks."""
        base = self.cache_signature_for(
            model_name=model_name,
            num_layers=num_layers,
            block_size=block_size,
            layer_cache_types=layer_cache_types,
            turboquant_kv_bits=turboquant_kv_bits,
            cachelist_subtypes=cachelist_subtypes,
        )
        if self._gdn_sidecar_state_dtype == "fp32":
            return base
        payload = json.loads(base)
        payload["gdn_sidecar_state_dtype"] = self._gdn_sidecar_state_dtype
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _gdn_signature_candidates(cache_signature: str) -> list[str]:
        """Return current then legacy-fp32 namespace signatures.

        Reduced-precision modes write to an isolated namespace so experiments
        cannot silently reuse another arm's checkpoint. If no new checkpoint
        exists, an old fp32 sidecar remains a valid warm-cache fallback because
        the per-file codec metadata is backward compatible.
        """
        candidates = [cache_signature]
        try:
            payload = json.loads(cache_signature)
        except (TypeError, ValueError):
            return candidates
        if not isinstance(payload, dict) or "gdn_sidecar_state_dtype" not in payload:
            return candidates
        payload.pop("gdn_sidecar_state_dtype", None)
        legacy = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if legacy != cache_signature:
            candidates.append(legacy)
        return candidates

    @staticmethod
    def _gdn_state_dtype_from_signature(cache_signature: str) -> str:
        """Return the requested sidecar dtype encoded by a namespace."""
        try:
            payload = json.loads(cache_signature)
        except (TypeError, ValueError):
            return "fp32"
        if not isinstance(payload, dict):
            return "fp32"
        state_dtype = payload.get("gdn_sidecar_state_dtype", "fp32")
        if state_dtype not in _GDN_STATE_CODEC_BY_DTYPE:
            return "fp32"
        return state_dtype

    def _expected_cache_signature(self) -> str:
        if (
            not self._expected_model_name
            and self._expected_num_layers <= 0
            and self._expected_block_size <= 0
            and self._expected_layer_cache_types is None
            and not self._gdn_ssd_split_enabled
        ):
            return ""
        return self.cache_signature_for(
            model_name=self._expected_model_name,
            num_layers=self._expected_num_layers,
            block_size=self._expected_block_size,
            layer_cache_types=self._expected_layer_cache_types,
            turboquant_kv_bits=self._expected_turboquant_kv_bits,
            cachelist_subtypes=self._expected_cachelist_subtypes,
        )

    def _read_file_metadata(self, file_path: Path) -> PagedSSDBlockMetadata | None:
        """
        Read metadata from an existing cache file.

        Args:
            file_path: Path to safetensors file.

        Returns:
            PagedSSDBlockMetadata if valid, None otherwise.
        """
        try:
            parsed = _read_safetensors_metadata_no_mx(file_path)
            if parsed is None:
                return None
            metadata, file_stat = parsed

            block_hash_hex = metadata.get("block_hash", "")
            if not block_hash_hex:
                return None

            # Reject pre-fix blocks. RotatingKVCache layers in those files
            # may have been zero-padded to max_size, which the new merge
            # contract would treat as real attention keys. See #934 / #903
            # and the _CACHE_FORMAT_VERSION docstring for context.
            #
            # V3 polyfills V2 blocks at read time so already-stored caches
            # stay valid after the N-tuple state refactor. Versions outside
            # _READABLE_CACHE_FORMAT_VERSIONS are still rejected.
            cache_version = metadata.get("omlx_cache_format_version")
            if cache_version not in _READABLE_CACHE_FORMAT_VERSIONS:
                logger.debug(
                    "Skipping cache block with unsupported format version "
                    "%r (readable %r): %s",
                    cache_version,
                    sorted(_READABLE_CACHE_FORMAT_VERSIONS),
                    file_path,
                )
                return None

            # Parse cache type information if present
            layer_cache_types = None
            layer_meta_states = None

            # A present-but-unparseable field is corruption (torn write,
            # damaged file), not a legacy block: indexing the block with the
            # field silently dropped would make reconstruction guess layer
            # types or per-layer meta for its tensors. Treat the block as
            # unusable; the hash then misses and the next request re-stores
            # it. Absent fields (legacy blocks) still pass through.
            if "layer_cache_types" in metadata and metadata["layer_cache_types"]:
                try:
                    layer_cache_types = json.loads(metadata["layer_cache_types"])
                except (json.JSONDecodeError, TypeError):
                    logger.warning(
                        "Corrupt layer_cache_types metadata JSON in cache "
                        "file %s; treating the block as unusable.",
                        file_path,
                    )
                    return None

            if "layer_meta_states" in metadata and metadata["layer_meta_states"]:
                try:
                    raw_meta_states = json.loads(metadata["layer_meta_states"])
                    layer_meta_states = [tuple(m) if m else () for m in raw_meta_states]
                except (json.JSONDecodeError, TypeError):
                    logger.warning(
                        "Corrupt layer_meta_states metadata JSON in cache "
                        "file %s; treating the block as unusable.",
                        file_path,
                    )
                    return None

            parent_hash_hex = metadata.get("parent_hash", "")
            return PagedSSDBlockMetadata(
                block_hash=bytes.fromhex(block_hash_hex),
                file_path=file_path,
                file_size=file_stat.st_size,
                token_count=int(metadata.get("token_count", 0)),
                created_at=file_stat.st_ctime,
                last_access=file_stat.st_mtime,
                num_layers=int(metadata.get("num_layers", 0)),
                model_name=metadata.get("model_name", ""),
                block_size=int(metadata.get("block_size", 0)),
                cache_signature=metadata.get("cache_signature", ""),
                layer_cache_types=layer_cache_types,
                layer_meta_states=layer_meta_states,
                parent_hash=bytes.fromhex(parent_hash_hex) if parent_hash_hex else None,
                tail_terminal=metadata.get("tail_terminal") == "1",
                mtime_ns=file_stat.st_mtime_ns,
                ctime_ns=file_stat.st_ctime_ns,
                format_version=str(cache_version or ""),
            )
        except Exception as e:
            logger.debug(f"Failed to read metadata from {file_path}: {e}")
            return None

    @contextlib.contextmanager
    def _persistence_io(self):
        thread_id = threading.get_ident()
        with self._persistence_progress_lock:
            self._persistence_io_threads.add(thread_id)
        try:
            yield
        finally:
            with self._persistence_progress_lock:
                self._persistence_io_threads.discard(thread_id)

    def persistence_progress(self, thread_id: int | None = None) -> float | None:
        """Return the last successful write only for the requested I/O waiter."""
        with self._persistence_progress_lock:
            if self._persistence_failed:
                return None
            if thread_id is not None and thread_id not in self._persistence_io_threads:
                return None
            return self._persistence_last_success

    def _write_block_file(
        self,
        block_hash: bytes,
        entry: dict,
        *,
        source: str,
        deferred_parent_fsyncs: dict[Path, Path] | None = None,
    ) -> bool:
        """Write one serialized block to disk from raw tensor bytes.

        A write that a newer save or a removal superseded leaves no file.
        """
        file_path = entry["block_metadata"].file_path
        with self._persistence_io():
            temp_path = None
            try:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = _unique_tmp_path(file_path)
                actual_size = _write_safetensors_no_mx(
                    str(temp_path), entry["tensors_raw"], entry["file_metadata"]
                )

                renamed = False
                catalog_meta_to_upsert: PagedSSDBlockMetadata | None = None
                evicted_during_write = False
                with self._file_op_lock_for_hash(block_hash), self._write_commit_lock:
                    if self._pending_write_buffer_get(block_hash) is not entry:
                        temp_path.unlink(missing_ok=True)
                        return True
                    os.rename(str(temp_path), str(file_path))
                    accessed = entry["block_metadata"].last_access
                    with contextlib.suppress(OSError):
                        os.utime(file_path, (accessed, accessed))
                    renamed = True
                    self._index.update_file_size(block_hash, actual_size)
                    # Check if block was evicted while write was pending.
                    if not self._index.contains(block_hash):
                        logger.debug(
                            "Block %s evicted during %s write, cleaning up file",
                            block_hash.hex()[:16],
                            source,
                        )
                        with contextlib.suppress(Exception):
                            file_path.unlink()
                        self._directory_index.remove(block_hash)
                        evicted_during_write = True
                    else:
                        try:
                            file_stat = os.stat(file_path)
                            mtime_ns = file_stat.st_mtime_ns
                            ctime_ns = file_stat.st_ctime_ns
                        except OSError:
                            now_ns = time.time_ns()
                            mtime_ns = now_ns
                            ctime_ns = now_ns
                        fmt_ver = str(
                            entry["file_metadata"].get(
                                "omlx_cache_format_version", _CACHE_FORMAT_VERSION
                            )
                        )
                        idx_meta = self._index.get(block_hash)
                        if idx_meta is not None:
                            idx_meta.mtime_ns = mtime_ns
                            idx_meta.ctime_ns = ctime_ns
                            idx_meta.format_version = fmt_ver
                            dir_meta = self._directory_index.get(block_hash)
                            if dir_meta is not None:
                                dir_meta.mtime_ns = mtime_ns
                                dir_meta.ctime_ns = ctime_ns
                                dir_meta.format_version = fmt_ver
                            catalog_meta_to_upsert = copy.copy(idx_meta)
                if self._catalog is not None:
                    if evicted_during_write:
                        self._catalog.enqueue_block_delete(block_hash)
                    elif catalog_meta_to_upsert is not None:
                        self._catalog.enqueue_block_upsert(catalog_meta_to_upsert)
                if renamed:
                    if deferred_parent_fsyncs is None:
                        _fsync_parent_dir(file_path)
                    else:
                        deferred_parent_fsyncs.setdefault(file_path.parent, file_path)

                # Count the rename even if the block was evicted meanwhile.
                self._stats["saves_persisted"] += 1
                with self._persistence_progress_lock:
                    self._persistence_last_success = time.monotonic()
                    self._persistence_failed = False
                return True
            except Exception as e:
                if isinstance(e, OSError) and e.errno in (
                    errno.ENOSPC,
                    errno.EDQUOT,
                ):
                    # Background writes may fail after save_block already returned
                    # True, while inline fallbacks can still report False to the
                    # caller. In both cases, surface disk pressure at ERROR level
                    # and force the next save to recompute available space.
                    logger.error(
                        "SSD cache disk full, cannot write block %s via %s: %s "
                        "(subsequent saves will recompute disk pressure)",
                        block_hash.hex()[:16],
                        source,
                        e,
                    )
                    # Invalidate the 30s disk-usage snapshot so the next
                    # save sees the true (now-critical) free space and evicts
                    # aggressively rather than trusting a stale inflated limit.
                    # In-flight saves that already passed
                    # _enforce_size_limit_for_new_block are still queued and may
                    # ENOSPC again; invalidation only protects the next round of
                    # save_block calls.
                    with self._lock:
                        self._disk_usage_cache = None
                        self._disk_usage_generation += 1
                else:
                    logger.error(
                        "SSD cache %s write failed for %s: %s",
                        source,
                        block_hash.hex()[:16],
                        e,
                    )
                self._stats["errors"] += 1
                with self._persistence_progress_lock:
                    self._persistence_failed = True
                if temp_path is not None:
                    with contextlib.suppress(Exception):
                        temp_path.unlink(missing_ok=True)
                with self._file_op_lock_for_hash(block_hash), self._write_commit_lock:
                    if self._pending_write_buffer_get(block_hash) is entry:
                        self._index.remove(block_hash)
                        with contextlib.suppress(Exception):
                            file_path.unlink(missing_ok=True)
                        if self._catalog is not None:
                            self._catalog.enqueue_block_delete(block_hash)
                return False

    @contextlib.contextmanager
    def bounded_pending_writes(self, max_pending: int):
        """Keep at most ``max_pending`` serialized blocks queued while active.

        A store under memory pressure must not buffer a whole request's KV
        in host RAM ahead of the writer.
        """
        previous = self._pending_write_limit
        self._pending_write_limit = max(1, int(max_pending))
        try:
            yield
        finally:
            self._pending_write_limit = previous

    def _wait_for_pending_write_slot(self) -> None:
        limit = self._pending_write_limit
        if limit is None:
            return
        deadline = time.monotonic() + _PENDING_WRITE_SLOT_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            with self._pending_write_hashes_lock:
                if len(self._pending_write_hashes) < limit:
                    return
            time.sleep(0.002)

    def wait_for_pending_writes(self, timeout: float) -> bool:
        """Wait until queued SSD writes finish. Returns False on timeout."""
        deadline = time.monotonic() + timeout
        while True:
            with self._pending_write_hashes_lock:
                if not self._pending_write_hashes:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def _finish_write(self, block_hash: bytes, entry: dict, persisted: bool) -> None:
        """Clear this write's bookkeeping, but not that of a newer write."""
        with self._hot_cache_lock:
            hot = self._hot_cache.get(block_hash)
            if hot is not None and hot.get("block_metadata") is entry["block_metadata"]:
                if persisted:
                    hot["dirty"] = False
                if hot.get("staging"):
                    self._hot_cache.pop(block_hash)
        with self._pending_write_hashes_lock:
            if self._pending_write_buffers.get(block_hash) is entry:
                self._pending_write_buffers.pop(block_hash)
                self._pending_write_hashes.discard(block_hash)

    def _writer_loop(self) -> None:
        """Background writer that drains the write queue.

        Runs in a dedicated daemon thread. Writes full safetensors files
        using pure Python I/O (no mx/Metal API calls), then atomically
        renames temp files to their final paths.

        This is safe because save_block() extracts tensor data as raw bytes
        on the inference thread (Metal-safe), and this thread only performs
        standard file I/O operations.
        """
        stop_after_burst = False
        try:
            while not stop_after_burst:
                self._stamp_ram_hit_files()
                if self._writer_shutdown.is_set() and self._write_queue.empty():
                    break
                item = None
                try:
                    item = self._write_queue.get(timeout=1.0)
                except queue.Empty:
                    if self._catalog is not None and self._catalog.has_pending():
                        self._catalog.flush()
                    # Exit if shutdown was requested and queue is empty
                    if self._writer_shutdown.is_set():
                        break
                    continue

                if item is None:  # Sentinel for shutdown
                    break

                burst = [item]
                item = None
                while True:
                    try:
                        queued = self._write_queue.get_nowait()
                    except queue.Empty:
                        break
                    if queued is None:  # Sentinel for shutdown
                        stop_after_burst = True
                        break
                    burst.append(queued)

                deferred_parent_fsyncs: dict[Path, Path] = {}
                completed: list[tuple[bytes, dict, bool]] = []
                block_hash = entry = burst_item = None
                try:
                    for burst_item in burst:
                        block_hash, entry = burst_item
                        ok = self._write_block_file(
                            block_hash,
                            entry,
                            source="background",
                            deferred_parent_fsyncs=deferred_parent_fsyncs,
                        )
                        completed.append((block_hash, entry, ok))
                    burst.clear()
                    for sample_path in deferred_parent_fsyncs.values():
                        _fsync_parent_dir(sample_path)
                    if self._catalog is not None:
                        self._catalog.flush()
                    for block_hash, entry, ok in completed:
                        self._finish_write(block_hash, entry, ok)
                finally:
                    # Avoid pinning the last raw tensor-byte batch while the
                    # writer thread blocks waiting for more work.
                    block_hash = entry = burst_item = None
                    burst.clear()
                    completed.clear()
        finally:
            self._stamp_ram_hit_files()
            if self._catalog is not None:
                self._catalog.flush()

    def _serialize_layer_cache_types(self, layer_cache_types: list[str]) -> str:
        key = tuple(layer_cache_types)
        cached = self._layer_cache_types_json_cache.get(key)
        if cached is not None:
            return cached
        serialized = json.dumps(layer_cache_types)
        if len(self._layer_cache_types_json_cache) >= 64:
            self._layer_cache_types_json_cache.clear()
        self._layer_cache_types_json_cache[key] = serialized
        return serialized

    def _prepare_block_for_save(
        self,
        block_hash: bytes,
        cache_data: list[Any],
        token_count: int,
        model_name: str = "",
        layer_cache_types: list[str] | None = None,
        layer_meta_states: list[tuple] | None = None,
        hot_cache_write_back: bool = True,
        replace_existing: bool = False,
        parent_hash: bytes | None = None,
        tail_terminal: bool = False,
    ) -> tuple[str, dict[str, Any] | None]:
        if not HAS_MLX:
            logger.error("MLX not available, cannot save block")
            return "error", None

        layer_cache_types = _storage_layer_cache_types(layer_cache_types)

        for i, layer_data in enumerate(cache_data):
            affine_class = (
                layer_cache_types[i]
                if layer_cache_types
                and i < len(layer_cache_types)
                and layer_cache_types[i] in _AFFINE_CACHE_TYPES
                else None
            )
            affine_marker = (
                layer_data[0]
                if isinstance(layer_data, tuple)
                and len(layer_data) == 2
                and layer_data[0] in ("__affine4__", "__affine8__")
                else None
            )
            meta = (
                layer_meta_states[i]
                if layer_meta_states and i < len(layer_meta_states)
                else None
            )
            affine_scheme = (
                meta[3]
                if isinstance(meta, (list, tuple))
                and len(meta) > 3
                and meta[3] in _AFFINE_SCHEMES
                else None
            )
            expected_marker = (
                "__affine4__"
                if affine_class in _AFFINE4_CACHE_TYPES
                else "__affine8__"
                if affine_class in _AFFINE8_CACHE_TYPES
                else None
            )
            if bool(affine_class) != bool(affine_marker) or (
                affine_marker
                and (
                    affine_marker != expected_marker
                    or affine_scheme != affine_marker[2:-2]
                )
            ) or (affine_scheme and not affine_marker):
                logger.warning("Affine layer %d: class/payload mismatch", i)
                return "error", None
            if affine_marker:
                try:
                    _validate_affine_meta(meta, affine_marker[2:-2])
                except (TypeError, ValueError, IndexError):
                    logger.warning("Affine layer %d: invalid metadata", i)
                    return "error", None

        # First save call after a model load is the canonical source for
        # the live layer-cache signature (post-TurboQuant / post-MTP). If
        # the manager wasn't told the signature at construction, adopt it
        # now and sweep any index entries left over from a prior config.
        if self.adopt_layer_signature_if_unset(layer_cache_types):
            try:
                self.invalidate_stale_layer_signature()
            except Exception as e:
                logger.warning("Stale-signature sweep failed: %s", e)

        # A matching content hash does not guarantee a matching serialized
        # layout. Replace an indexed block written by an older cache schema
        # instead of treating it as an unconditional hit (#2487).
        indexed_metadata = self._index.get(block_hash)
        if (
            indexed_metadata is not None
            and not replace_existing
            and self._is_compatible_block(indexed_metadata)
        ):
            self._index.touch(block_hash)
            if self._catalog is not None:
                self._catalog.enqueue_block_touch(
                    block_hash, indexed_metadata.last_access, None
                )
            self._stats["hits"] += 1
            return "hit", None
        if indexed_metadata is not None:
            reason = (
                self.signature_mismatch_reason(indexed_metadata.cache_signature)
                or "cache layout mismatch"
            )
            logger.info(
                "Replacing incompatible indexed cache block %s: %s",
                block_hash.hex()[:16],
                reason,
            )
            self.forget_block(block_hash)

        # Also check hot cache / pending writes buffer
        hot_entry = None
        with self._hot_cache_lock:
            if block_hash in self._hot_cache:
                hot_entry = self._hot_cache[block_hash]
                if hot_entry.get("rotating_on_ssd"):
                    hot_entry = None

        if hot_entry is not None:
            hot_metadata = hot_entry.get("block_metadata")
            if isinstance(
                hot_metadata, PagedSSDBlockMetadata
            ) and not self._is_compatible_block(hot_metadata):
                reason = (
                    self.signature_mismatch_reason(hot_metadata.cache_signature)
                    or "cache layout mismatch"
                )
                logger.info(
                    "Replacing incompatible hot cache block %s: %s",
                    block_hash.hex()[:16],
                    reason,
                )
                self.forget_block(block_hash)
                hot_entry = None

        if hot_entry is not None and not replace_existing:
            if hot_cache_write_back or self._hot_cache_only:
                self._stats["hits"] += 1
                return "hit", None
            if not hot_entry.get("dirty", True):
                self._stats["hits"] += 1
                return "hit", None
            # Pressure write-through for an already-dirty hot-cache entry:
            # use the same pending-buffer / SSD-writer path as hot-cache
            # eviction, then drop the long-lived hot-cache reference.
            if self._enqueue_ssd_write(block_hash, hot_entry):
                self._hot_cache_remove(block_hash)
                self._stats["hits"] += 1
                return "hit", None
            return "error", None

        file_path = self._get_file_path(block_hash)

        try:
            # Prepare arrays for safetensors. Three layer_data shapes are
            # accepted:
            # - ``('__nstate__', class_name, [elem0, elem1, ...])`` — V3
            #   N-tuple state from a handler-driven serialize_state path.
            # - ``('__cache_list__', sub_tensors)`` — composite layer; each
            #   sub_tensor may itself be a 2-tuple ``(keys, values)`` (V2
            #   legacy from prefix_cache) or an ``__nstate__`` marker.
            # - ``('__turboquant__'/'__turboquant_v2__', ...)`` — bespoke
            #   TurboQuant payload, unchanged.
            # - ``(keys, values)`` 2-tuple — V2 legacy. Promoted to V3 by
            #   storing as a length-2 ``__nstate__`` so the on-disk shape
            #   is uniform regardless of whether the producer (prefix_cache,
            #   etc.) has been migrated to emit ``__nstate__`` markers yet.
            arrays = {}
            has_pooling_cache_delta = False
            cache_list_meta = (
                {}
            )  # Per-layer sidecar metadata (sub_count, state_count, etc.)

            # Shim; module-level to avoid a recursive-closure refcount
            # cycle pinning `arrays` — see _store_nstate_elements_flat.
            def _store_nstate_elements(prefix: str, elements):
                _store_nstate_elements_flat(arrays, cache_list_meta, prefix, elements)

            for i, layer_data in enumerate(cache_data):
                if (
                    isinstance(layer_data, tuple)
                    and len(layer_data) >= 2
                    and isinstance(layer_data[0], str)
                    and layer_data[0] == "__nstate__"
                ):
                    # ('__nstate__', class_name, [elements]) — V3 native
                    class_name = layer_data[1] if len(layer_data) >= 2 else None
                    elements = layer_data[2] if len(layer_data) >= 3 else []
                    if class_name:
                        cache_list_meta[f"layer_{i}_state_class_name"] = class_name
                    if class_name == POOLING_CACHE_DELTA_CLASS:
                        has_pooling_cache_delta = True
                    _store_nstate_elements(f"layer_{i}", elements)
                elif (
                    isinstance(layer_data, tuple)
                    and len(layer_data) == 2
                    and isinstance(layer_data[0], str)
                    and layer_data[0] in ("__cache_list__", "__cache_list_pm__")
                ):
                    # CacheList: sub-indexed tensors. Each sub_tensor may be
                    # a 2-tuple (legacy) or an ``__nstate__`` marker.
                    # ``__cache_list_pm__`` marks the per-member storage mode
                    # (sliceable subs hold per-block slices, non-sliceable
                    # subs hold boundary state); the mode rides the sidecar
                    # so load_block can re-tag the payload for reconstruct.
                    sub_tensors = layer_data[1]
                    cache_list_meta[f"layer_{i}_sub_count"] = str(len(sub_tensors))
                    if layer_data[0] == "__cache_list_pm__":
                        cache_list_meta[f"layer_{i}_storage_mode"] = "pm"
                    for j, sub_tensor in enumerate(sub_tensors):
                        sub_prefix = f"layer_{i}_sub_{j}"
                        if (
                            isinstance(sub_tensor, tuple)
                            and len(sub_tensor) >= 2
                            and isinstance(sub_tensor[0], str)
                            and sub_tensor[0] == "__nstate__"
                        ):
                            sub_class_name = (
                                sub_tensor[1] if len(sub_tensor) >= 2 else None
                            )
                            sub_elements = sub_tensor[2] if len(sub_tensor) >= 3 else []
                            if sub_class_name:
                                cache_list_meta[f"{sub_prefix}_state_class_name"] = (
                                    sub_class_name
                                )
                            if sub_class_name == POOLING_CACHE_DELTA_CLASS:
                                has_pooling_cache_delta = True
                            _store_nstate_elements(sub_prefix, sub_elements)
                        elif (
                            isinstance(sub_tensor, (list, tuple))
                            and len(sub_tensor) >= 2
                        ):
                            # V2 legacy: treat as N-tuple with no class name.
                            _store_nstate_elements(sub_prefix, list(sub_tensor))
                        else:
                            logger.error(
                                f"Unsupported sub_tensor format at layer {i} "
                                f"sub {j}: {type(sub_tensor).__name__}"
                            )
                            return "error", None
                elif (
                    isinstance(layer_data, tuple)
                    and len(layer_data) == 2
                    and isinstance(layer_data[0], str)
                    and layer_data[0] in (
                        "__turboquant__",
                        "__turboquant_v2__",
                        "__affine4__",
                        "__affine8__",
                    )
                ):
                    # TurboQuant v2: NamedTuple states (ks, vs)
                    ks, vs = layer_data[1]
                    # Flatten NamedTuple fields into individual tensors
                    tq_tensor_idx = 0
                    for prefix, state in [("k", ks), ("v", vs)]:
                        for field_name in state._fields:
                            val = getattr(state, field_name)
                            if isinstance(val, mx.array):
                                arrays[f"layer_{i}_tq_{prefix}_{field_name}"] = val
                                tq_tensor_idx += 1
                    format_tag = {
                        "__affine4__": "affine4",
                        "__affine8__": "affine8",
                    }.get(layer_data[0], "turboquant_v2")
                    cache_list_meta[f"layer_{i}_{format_tag}"] = "1"
                    cache_list_meta[f"layer_{i}_tq_key_type"] = type(ks).__name__
                    cache_list_meta[f"layer_{i}_tq_value_type"] = type(vs).__name__
                    cache_list_meta[f"layer_{i}_tq_key_fields"] = ",".join(ks._fields)
                    cache_list_meta[f"layer_{i}_tq_value_fields"] = ",".join(vs._fields)
                else:
                    # V2 legacy: 2-tuple (keys, values). Upgrade to V3
                    # __nstate__ on disk so all readers see a uniform shape.
                    if not (
                        isinstance(layer_data, (list, tuple)) and len(layer_data) >= 2
                    ):
                        logger.error(
                            f"Unsupported layer_data format at layer {i}: "
                            f"{type(layer_data).__name__}"
                        )
                        return "error", None
                    _store_nstate_elements(f"layer_{i}", list(layer_data))

            block_size = self._expected_block_size or token_count
            # Stamp the depth the block's own TurboQuant layers were packed
            # at (observation), falling back to the manager's expectation
            # only when the block carries no meta_state. A signature must
            # never vouch for a width the payload does not have.
            block_bits = _block_turboquant_bits(layer_cache_types, layer_meta_states)
            cache_signature = _cache_compat_signature(
                model_name=model_name,
                num_layers=len(cache_data),
                block_size=block_size,
                layer_cache_types=layer_cache_types,
                turboquant_kv_bits=(
                    block_bits
                    if block_bits is not None
                    else self._expected_turboquant_kv_bits
                ),
                # Stamped from the block's own payload (observation), like
                # the TurboQuant depth above.
                cachelist_subtypes=_block_cachelist_subtypes(
                    cache_data, layer_cache_types, layer_meta_states
                ),
                payload_layout=self._payload_layout,
                numerics=self._expected_numerics,
            )

            # Prepare metadata
            metadata = {
                "omlx_cache_format_version": (
                    "5"
                    if self._gdn_ssd_split_enabled
                    else POOLING_CACHE_DELTA_FORMAT_VERSION
                    if has_pooling_cache_delta
                    else _CACHE_FORMAT_VERSION
                ),
                "block_hash": block_hash.hex(),
                "token_count": str(token_count),
                "num_layers": str(len(cache_data)),
                "model_name": model_name,
                "block_size": str(block_size),
                "cache_signature": cache_signature,
                "payload_layout": self._payload_layout,
                "created_at": str(time.time()),
            }
            if parent_hash is not None:
                metadata["parent_hash"] = parent_hash.hex()
            if tail_terminal:
                metadata["tail_terminal"] = "1"

            # Add cache type information if provided
            if layer_cache_types:
                metadata["layer_cache_types"] = self._serialize_layer_cache_types(
                    layer_cache_types
                )
            if layer_meta_states:
                clamped_meta_states = _clamp_rotating_meta_states(
                    cache_data, layer_cache_types, layer_meta_states
                )
                metadata["layer_meta_states"] = json.dumps(
                    [list(m) if m else [] for m in clamped_meta_states]
                )

            # Merge CacheList sub_count metadata
            metadata.update(cache_list_meta)

            return "ready", {
                "block_hash": block_hash,
                "file_path": file_path,
                "arrays": arrays,
                "metadata": metadata,
                "num_layers": len(cache_data),
                "token_count": token_count,
                "model_name": model_name,
                "block_size": block_size,
                "cache_signature": cache_signature,
                "layer_cache_types": layer_cache_types,
                "layer_meta_states": layer_meta_states,
                "hot_cache_write_back": hot_cache_write_back,
                "parent_hash": parent_hash,
                "tail_terminal": tail_terminal,
            }
        except Exception as e:
            logger.error(f"Failed to prepare block for SSD cache: {e}")
            self._stats["errors"] += 1
            return "error", None

    def _enqueue_prepared_block(
        self,
        prepared: dict[str, Any],
        tensors_raw: dict[str, tuple[bytes, str, list[int]]],
    ) -> bool:
        self._wait_for_pending_write_slot()
        block_hash = prepared["block_hash"]
        file_path = prepared["file_path"]
        metadata = prepared["metadata"]
        num_layers = prepared["num_layers"]
        token_count = prepared["token_count"]
        model_name = prepared["model_name"]
        block_size = prepared["block_size"]
        cache_signature = prepared["cache_signature"]
        layer_cache_types = prepared["layer_cache_types"]
        layer_meta_states = prepared["layer_meta_states"]
        hot_cache_write_back = prepared["hot_cache_write_back"]
        parent_hash = prepared["parent_hash"]
        tail_terminal = prepared["tail_terminal"]

        # Estimate file size: raw tensor bytes + safetensors header.
        # The header is JSON-encoded per tensor (name + dtype + shape +
        # data_offsets, typically ~85 bytes) plus an 8-byte length prefix
        # and the user metadata block. Compute the metadata-JSON length
        # exactly (large `layer_meta_states` JSON on deep-layer models
        # can exceed a fixed 1 KiB constant) and keep 128 B/tensor as an
        # upper bound on the per-tensor header. The 256 B margin covers
        # the JSON separators / `__metadata__` key envelope safetensors
        # adds at write time.
        try:
            metadata_json_len = len(json.dumps(metadata).encode("utf-8"))
        except (TypeError, ValueError):
            metadata_json_len = 1024
        header_overhead = metadata_json_len + 256 + 128 * len(tensors_raw)
        estimated_size = (
            sum(len(raw) for raw, _, _ in tensors_raw.values()) + header_overhead
        )

        now = time.time()
        block_metadata = PagedSSDBlockMetadata(
            block_hash=block_hash,
            file_path=file_path,
            file_size=estimated_size,
            token_count=token_count,
            created_at=now,
            last_access=now,
            num_layers=num_layers,
            model_name=model_name,
            block_size=block_size,
            cache_signature=cache_signature,
            layer_cache_types=layer_cache_types,
            layer_meta_states=layer_meta_states,
            parent_hash=parent_hash,
            tail_terminal=tail_terminal,
        )

        # Store in hot cache (or temporary buffer) for immediate read-back.
        # Uses raw bytes (not mx.array objects) so Metal GPU memory can be
        # released as soon as the inference thread is done with the arrays.
        # NOTE: _promote_to_hot_cache() stores mx.array objects directly
        # because those are freshly loaded from SSD (not active inference),
        # so they don't tie up Metal allocations from the inference pipeline.
        # Storing live inference arrays here would accumulate GPU memory
        # under a large hot cache and cause kernel panics (IOGPUMemory underflow).
        cache_entry = {
            "tensors_raw": tensors_raw,
            "file_metadata": metadata,
            "num_layers": num_layers,
            "layer_cache_types": layer_cache_types,
            "block_metadata": block_metadata,
            "dirty": True,
        }

        if self._hot_cache_enabled and (
            hot_cache_write_back or self._hot_cache_only
        ):
            # Write-back mode: store only in hot cache, no SSD index entry.
            # SSD index entry is created later when block is evicted or
            # flushed to SSD (in _enqueue_ssd_write).
            self._hot_cache_put(block_hash, cache_entry)
            if self._hot_cache_write_through and not self._hot_cache_only:
                # Write-through mode: also persist to SSD immediately so a
                # crash or force-quit loses nothing. The block stays in the
                # hot cache for RAM-speed reads; the background writer
                # marks the retained entry clean once the file commits, so
                # a later LRU eviction can simply drop it.
                self._enqueue_ssd_write(block_hash, cache_entry)
            self._stats["saves"] += 1
            return True

        if self._hot_cache_only:
            # Hot cache disabled but hot_cache_only set: block is not retained.
            return False

        if self._hot_cache_enabled and not hot_cache_write_back:
            # Pressure write-through: keep the dirty-block durability path
            # but avoid retaining this block as a hot-cache entry.
            ok = self._enqueue_ssd_write(block_hash, cache_entry)
            if ok:
                self._stats["saves"] += 1
                logger.debug(
                    f"Enqueued block for SSD write-through: "
                    f"{block_hash.hex()[:16]}..., "
                    f"size={format_bytes(estimated_size)}"
                )
            return ok

        # Evict LRU blocks to make room for the new block. Done here
        # (post-tensor-build) so the actual block size is known and the
        # cache doesn't oscillate around the configured limit.
        if not self._make_room_for_block(block_hash, estimated_size, parent_hash):
            return False

        # SSD path: add to index for SSD file tracking
        self._index.add(block_metadata)

        # Hot cache disabled: use temporary buffer + immediate SSD write
        cache_entry["staging"] = True
        with self._hot_cache_lock:
            self._hot_cache[block_hash] = cache_entry

        # Track pending write
        with self._pending_write_hashes_lock:
            self._pending_write_hashes.add(block_hash)
            self._pending_write_buffers[block_hash] = cache_entry

        # Enqueue full file write for background thread. Wait on Full so
        # transient bursts (faster than the writer can drain) don't
        # immediately punch holes in the cache chain.
        try:
            with self._persistence_io():
                self._write_queue.put(
                    (block_hash, cache_entry),
                    timeout=_PENDING_WRITE_PUT_TIMEOUT_SECONDS,
                )
        except queue.Full:
            self._stats["ssd_inline_write_fallbacks"] += 1
            logger.warning(
                f"SSD cache write queue saturated (cap={self._max_pending_writes}); "
                f"writing {block_hash.hex()[:16]} inline"
            )
            ok = self._write_block_file(
                block_hash, cache_entry, source="inline-fallback"
            )
            self._finish_write(block_hash, cache_entry, ok)
            if not ok:
                return False
            self._stats["saves"] += 1
            return True

        self._stats["saves"] += 1
        logger.debug(
            f"Enqueued block for SSD cache write: {block_hash.hex()[:16]}..., "
            f"size={format_bytes(estimated_size)}"
        )
        return True

    def save_block(
        self,
        block_hash: bytes,
        cache_data: list[Any],
        token_count: int,
        model_name: str = "",
        layer_cache_types: list[str] | None = None,
        layer_meta_states: list[tuple] | None = None,
        hot_cache_write_back: bool = True,
        replace_existing: bool = False,
        parent_hash: bytes | None = None,
        tail_terminal: bool = False,
    ) -> bool:
        """
        Save a KV cache block to SSD storage (non-blocking).

        Data is enqueued for background writing. The block is immediately
        available for reads via the in-memory pending-writes buffer.

        Args:
            block_hash: Content hash for the block.
            cache_data: List of per-layer data. Each element is either:
                - (keys, values) tuple for standard caches (KVCache, etc.)
                - ('__cache_list__', sub_tensors) marker tuple for CacheList layers,
                  where sub_tensors is List[Tuple[keys, values]] per sub-cache.
            token_count: Number of tokens in the block.
            model_name: Model name for cache isolation between different models.
            layer_cache_types: Optional list of cache type names per layer
                (e.g., ["KVCache", "ArraysCache", "KVCache", "CacheList"]).
            layer_meta_states: Optional list of meta_state tuples per layer
                for reconstruction (e.g., [(offset,), (keep, max_size, offset, _idx)]).
            hot_cache_write_back: When False in SSD-backed hot-cache mode, enqueue
                through the SSD writer path instead of retaining a hot-cache copy.
            replace_existing: Rebuild and atomically replace an existing payload
                for the same content hash. This is reserved for promoting a
                non-sliceable prefix-cache placeholder into a valid boundary
                snapshot; normal deduplicated saves must leave it False.
            parent_hash: Chain hash of the preceding block, if any.
            tail_terminal: True for a short terminal block, re-indexed by parent.

        Returns:
            True if enqueued successfully, False otherwise.
        """
        status, prepared = self._prepare_block_for_save(
            block_hash=block_hash,
            cache_data=cache_data,
            token_count=token_count,
            model_name=model_name,
            layer_cache_types=layer_cache_types,
            layer_meta_states=layer_meta_states,
            hot_cache_write_back=hot_cache_write_back,
            replace_existing=replace_existing,
            parent_hash=parent_hash,
            tail_terminal=tail_terminal,
        )
        if status == "hit":
            return True
        if status != "ready" or prepared is None:
            return False

        try:
            # Last-mile materialization happens before memoryview() so the
            # buffer protocol never becomes an implicit MLX eval on the
            # store-cache worker thread. Race history: #978/#1040/#1106/#1437/#1558.
            tensors_raw = _extract_tensors_bytes_batch(prepared["arrays"])
            return self._enqueue_prepared_block(prepared, tensors_raw)
        except Exception as e:
            logger.error(f"Failed to prepare block for SSD cache: {e}")
            self._stats["errors"] += 1
            return False

    def save_blocks(
        self,
        blocks: list[dict[str, Any]],
        chunk_size: int = 16,
        stop_on_error: bool = False,
    ) -> list[bool]:
        """Save multiple KV cache blocks with one batched mx.eval per chunk.

        Args:
            blocks: Sequence of keyword-argument dicts matching save_block().
            chunk_size: Maximum number of blocks evaluated per mx.eval call.
            stop_on_error: When True, stop preparing and enqueuing at the first
                failed block so trailing blocks are not written.

        Returns:
            List of per-block boolean save results aligned with blocks.
        """
        if not blocks:
            return []
        if not HAS_MLX:
            logger.error("MLX not available, cannot save blocks")
            return [False] * len(blocks)

        chunk_size = max(1, int(chunk_size))
        results = [False] * len(blocks)

        for chunk_start in range(0, len(blocks), chunk_size):
            chunk = blocks[chunk_start : chunk_start + chunk_size]
            ready_items: list[tuple[int, dict[str, Any]]] = []
            prep_failed = False

            for offset, block_spec in enumerate(chunk):
                idx = chunk_start + offset
                status, prepared = self._prepare_block_for_save(**block_spec)
                if status == "hit":
                    results[idx] = True
                elif status == "ready" and prepared is not None:
                    ready_items.append((idx, prepared))
                else:
                    results[idx] = False
                    if stop_on_error:
                        prep_failed = True
                        break

            if ready_items:
                try:
                    tensors_raw_list = _extract_tensors_bytes_multi_block(
                        [prepared["arrays"] for _, prepared in ready_items]
                    )
                except Exception as e:
                    logger.error(f"Failed to materialize block batch for SSD cache: {e}")
                    self._stats["errors"] += 1
                    if stop_on_error:
                        return results
                    continue

                for (idx, prepared), tensors_raw in zip(ready_items, tensors_raw_list):
                    try:
                        ok = self._enqueue_prepared_block(prepared, tensors_raw)
                    except Exception as e:
                        logger.error(f"Failed to enqueue block for SSD cache: {e}")
                        self._stats["errors"] += 1
                        ok = False
                    results[idx] = ok
                    if not ok and stop_on_error:
                        return results

            if prep_failed and stop_on_error:
                return results

        return results

    def _reconstruct_cache_data(
        self,
        arrays: dict[str, Any],
        file_metadata: dict[str, str],
        num_layers: int,
        layer_cache_types: list[str] | None = None,
    ) -> list[Any] | None:
        """Reconstruct cache_data list from flattened arrays and metadata.

        Shared helper for load_block(), load_block_with_metadata(), and
        pending-writes read path to avoid code duplication.

        Returns layer_data as one of:
        - ``('__nstate__', class_name, [elem0, elem1, ...])`` — V3 N-tuple.
        - ``('__cache_list__', sub_tensors)`` where each sub_tensor is an
          ``__nstate__`` marker — composite layer.
        - ``('__turboquant_v2__', (ks, vs))`` — TurboQuant payload (unchanged).

        V2 blocks (`layer_{i}_keys` / `layer_{i}_values` keys, no
        ``state_count`` metadata) are read via a polyfill that converts
        them to ``__nstate__`` markers with two elements, so downstream
        code paths see a uniform shape.

        Args:
            arrays: Flattened tensor dict.
            file_metadata: Safetensors metadata dict (string values).
            num_layers: Number of model layers.
            layer_cache_types: Per-layer cache type names.

        Returns:
            Reconstructed cache_data list, or None on error.
        """
        cache_data: list[Any] = []

        # When the on-disk state has exactly two elements (which covers all
        # legacy 2-tuple caches: KVCache, RotatingKVCache, ConcatenateKVCache,
        # ChunkedKVCache, QuantizedKVCache when stored as keys/values), the
        # reconstructed layer is unwrapped to a plain ``(keys, values)``
        # 2-tuple so existing callers (prefix_cache, scheduler, tests) see
        # no change. Real N-tuple caches (PoolingCache, BatchKVCache, ...)
        # surface as ``('__nstate__', class_name, elements)`` markers that
        # downstream code must dispatch on.
        def _maybe_unwrap_legacy(marker: tuple) -> Any:
            _, _, elements = marker
            # Only the legacy plain ``(keys, values)`` shape unwraps. If
            # either element is itself composite (a recursed sub-state), the
            # ``__nstate__`` wrapper must survive so the shape matches save.
            if len(elements) == 2 and not any(
                isinstance(e, (tuple, list)) for e in elements
            ):
                return (elements[0], elements[1])
            return marker

        # Shim; module-level to avoid a recursive-closure refcount
        # cycle pinning `arrays` — see _load_nstate_flat.
        def _load_nstate(prefix: str, fallback_class: str | None) -> tuple | None:
            return _load_nstate_flat(arrays, file_metadata, prefix, fallback_class)

        parsed_layer_meta_states: Any = _UNPARSED_META
        parsed_layer_meta_err: Exception | None = None

        def _get_layer_meta_states(default_json: str) -> Any:
            nonlocal parsed_layer_meta_states, parsed_layer_meta_err
            if parsed_layer_meta_states is _UNPARSED_META and parsed_layer_meta_err is None:
                raw_meta = (
                    file_metadata.get("layer_meta_states", default_json)
                    if file_metadata
                    else default_json
                )
                try:
                    parsed_layer_meta_states = json.loads(raw_meta)
                except (TypeError, ValueError) as exc:
                    parsed_layer_meta_err = exc
            if parsed_layer_meta_err is not None:
                raise parsed_layer_meta_err
            return parsed_layer_meta_states

        tq_type_map: dict[str, Any] | None = None
        tq_mse_cls: Any = None

        for i in range(num_layers):
            cache_type = (
                layer_cache_types[i]
                if layer_cache_types and i < len(layer_cache_types)
                else None
            )

            affine_scheme = next(
                (
                    scheme
                    for scheme in _AFFINE_SCHEMES
                    if file_metadata and f"layer_{i}_{scheme}" in file_metadata
                ),
                None,
            )
            expected_affine_scheme = (
                "affine4"
                if cache_type in _AFFINE4_CACHE_TYPES
                else "affine8"
                if cache_type in _AFFINE8_CACHE_TYPES
                else None
            )
            if expected_affine_scheme != affine_scheme or (
                affine_scheme
                and f"layer_{i}_turboquant_v2" in file_metadata
            ):
                logger.warning("Affine layer %d: class/payload mismatch", i)
                return None
            if affine_scheme:
                try:
                    metas = _get_layer_meta_states("null")
                    _validate_affine_meta(metas[i], affine_scheme)
                except (TypeError, ValueError, IndexError, KeyError):
                    logger.warning("Affine layer %d: invalid metadata", i)
                    return None

            if cache_type == "CacheList":
                sub_count_key = f"layer_{i}_sub_count"
                sub_count = 0
                if file_metadata and sub_count_key in file_metadata:
                    try:
                        sub_count = int(file_metadata[sub_count_key])
                    except (ValueError, TypeError):
                        pass

                if sub_count > 0:
                    sub_tensors: list[Any] = []
                    for j in range(sub_count):
                        sub_marker = _load_nstate(
                            f"layer_{i}_sub_{j}", fallback_class=None
                        )
                        if sub_marker is None:
                            logger.error(
                                f"Missing sub-cache {j} for CacheList layer {i}"
                            )
                            return None
                        # Length-2 sub-states unwrap to (keys, values); longer
                        # N-tuples surface as ``__nstate__`` markers downstream.
                        sub_tensors.append(_maybe_unwrap_legacy(sub_marker))
                    # Preserve the legacy list shape — callers (prefix_cache,
                    # tests) expect ``cache_data[i]`` to be a list of
                    # sub-cache states for CacheList layers, not a wrapper
                    # marker. Per-member blocks re-tag so reconstruct_cache
                    # can pick the per-sub restore mode.
                    if (
                        file_metadata
                        and file_metadata.get(f"layer_{i}_storage_mode") == "pm"
                    ):
                        cache_data.append(("__cache_list_pm__", sub_tensors))
                    else:
                        cache_data.append(sub_tensors)
                else:
                    layer_marker = _load_nstate(f"layer_{i}", fallback_class=cache_type)
                    if layer_marker is None:
                        logger.error(f"Missing N-tuple state for layer {i}")
                        return None
                    cache_data.append(_maybe_unwrap_legacy(layer_marker))
            elif affine_scheme or (
                file_metadata and f"layer_{i}_turboquant_v2" in file_metadata
            ):
                if tq_type_map is None:
                    tq_type_map, tq_mse_cls = _get_tq_state_types()

                key_type = file_metadata.get(f"layer_{i}_tq_key_type", "")
                value_type = file_metadata.get(f"layer_{i}_tq_value_type", "")
                key_fields = file_metadata.get(f"layer_{i}_tq_key_fields", "").split(
                    ","
                )
                value_fields = file_metadata.get(
                    f"layer_{i}_tq_value_fields", ""
                ).split(",")
                try:
                    if not affine_scheme:
                        metas = _get_layer_meta_states("[]")
                        meta = (
                            metas[i] if isinstance(metas, list) and i < len(metas) else ()
                        )
                        if (
                            isinstance(meta, (list, tuple))
                            and len(meta) > 3
                            and meta[3] in _AFFINE_SCHEMES
                        ):
                            raise TypeError("Affine metadata on a TurboQuant payload")
                    k_cls = tq_type_map[key_type]
                    v_cls = tq_type_map[value_type]
                    if affine_scheme and (
                        k_cls is not tq_mse_cls
                        or v_cls is not tq_mse_cls
                        or key_fields != list(k_cls._fields)
                        or value_fields != list(v_cls._fields)
                    ):
                        raise TypeError("Invalid affine packed state fields")
                    k_tensors = [arrays[f"layer_{i}_tq_k_{f}"] for f in key_fields]
                    v_tensors = [arrays[f"layer_{i}_tq_v_{f}"] for f in value_fields]
                    ks = k_cls(*k_tensors)
                    vs = v_cls(*v_tensors)
                    marker = (
                        f"__{affine_scheme}__"
                        if affine_scheme
                        else "__turboquant_v2__"
                    )
                    cache_data.append((marker, (ks, vs)))
                except (KeyError, TypeError, ValueError) as e:
                    logger.error(f"TurboQuant v2 layer {i}: reconstruction failed: {e}")
                    return None
            else:
                # Standard cache layer (KVCache, RotatingKVCache,
                # PoolingCache, ...). V3 stores all state elements as
                # ``layer_{i}_state_{k}``; V2 polyfill reads the legacy
                # ``layer_{i}_keys`` / ``layer_{i}_values`` 2-tuple shape.
                # Length-2 markers unwrap to ``(keys, values)`` for legacy
                # caller compatibility; longer N-tuples (PoolingCache etc.)
                # propagate as ``__nstate__`` markers.
                layer_marker = _load_nstate(f"layer_{i}", fallback_class=cache_type)
                if layer_marker is None:
                    logger.error(f"Missing N-tuple state for layer {i}")
                    return None
                cache_data.append(_maybe_unwrap_legacy(layer_marker))

        return cache_data

    @staticmethod
    def _rotating_prefixes(layer_cache_types: list[str] | None) -> tuple[str, ...]:
        return tuple(
            f"layer_{i}_"
            for i, kind in enumerate(layer_cache_types or ())
            if kind in _ROTATING_CACHE_TYPES
        )

    @staticmethod
    def _arrays_from_tensors_raw(
        tensors_raw: dict[str, tuple[bytes, str, list[int]]],
        skip_rotating_types: list[str] | None = None,
    ) -> dict[str, mx.array | None]:
        """Convert raw bytes dict back to mx.array dict for _reconstruct_cache_data.

        Args:
            tensors_raw: Dict of {name: (raw_bytes, dtype_str, shape)}.

        Returns:
            Dict of {name: mx.array} with correct dtypes and shapes.
        """
        prefixes = PagedSSDCacheManager._rotating_prefixes(skip_rotating_types)
        arrays: dict[str, mx.array | None] = {}
        for name, (raw, dtype_str, shape) in tensors_raw.items():
            if name.startswith(prefixes) and shape != [1]:
                arrays[name] = None
                continue
            arrays[name] = _restore_tensor_from_bytes(raw, dtype_str, shape)
        return arrays

    def _build_loaded_metadata_dict(
        self,
        block_metadata: PagedSSDBlockMetadata,
        layer_cache_types: list[str] | None,
        file_metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        metadata_dict = {
            "num_layers": block_metadata.num_layers,
            "token_count": block_metadata.token_count,
            "model_name": block_metadata.model_name,
            "block_size": block_metadata.block_size,
            "cache_signature": block_metadata.cache_signature,
            "parent_hash": block_metadata.parent_hash,
            "layer_cache_types": layer_cache_types,
            "layer_meta_states": block_metadata.layer_meta_states,
        }
        if not metadata_dict["layer_meta_states"] and file_metadata:
            raw_meta = file_metadata.get("layer_meta_states")
            if raw_meta is not None:
                try:
                    raw = json.loads(raw_meta)
                    metadata_dict["layer_meta_states"] = [
                        tuple(m) if m else () for m in raw
                    ]
                except (json.JSONDecodeError, TypeError):
                    pass
        return metadata_dict

    def _load_block_impl(
        self,
        block_hash: bytes,
        *,
        promote_to_hot_cache: bool,
        with_metadata: bool,
        skip_rotating: bool = False,
    ) -> tuple[list[Any] | None, dict[str, Any] | None]:
        if not HAS_MLX:
            logger.error("MLX not available, cannot load block")
            return None, None

        for from_pending, entry in (
            (False, self._hot_cache_get(block_hash, skip_rotating)),
            (True, self._pending_write_buffer_get(block_hash)),
        ):
            if entry is None:
                continue
            arrays = entry.get("arrays") or self._arrays_from_tensors_raw(
                entry["tensors_raw"],
                entry["layer_cache_types"] if skip_rotating else None,
            )
            cache_data = self._reconstruct_cache_data(
                arrays,
                entry["file_metadata"],
                entry["num_layers"],
                entry["layer_cache_types"],
            )
            if cache_data is None:
                if with_metadata:
                    return None, None
                if from_pending:
                    return None, None
                return None, None
            self._touch_ram_hit(block_hash, entry)
            if self._catalog is not None:
                touched_meta = self._index.get(block_hash)
                if touched_meta is not None:
                    self._catalog.enqueue_block_touch(
                        block_hash, touched_meta.last_access, None
                    )
            self._stats["loads"] += 1
            self._stats["hits"] += 1
            self._stats["hot_cache_hits"] += 1
            if from_pending and promote_to_hot_cache:
                self._promote_pending_write_to_hot_cache(block_hash, entry)
            metadata_dict = (
                self._build_loaded_metadata_dict(
                    entry["block_metadata"], entry["layer_cache_types"]
                )
                if with_metadata
                else None
            )
            return cache_data, metadata_dict

        block_metadata = self._index.get(block_hash)
        if block_metadata is None:
            self._stats["misses"] += 1
            return None, None

        file_path = block_metadata.file_path
        if not file_path.exists():
            logger.warning(f"SSD cache file missing: {file_path}")
            self._index.remove(block_hash)
            if self._catalog is not None:
                self._catalog.enqueue_block_delete(block_hash)
            self._stats["misses"] += 1
            return None, None

        try:
            try:
                arrays, file_metadata = mx.load(str(file_path), return_metadata=True)
            except FileNotFoundError:
                self._index.remove(block_hash)
                if self._catalog is not None:
                    self._catalog.enqueue_block_delete(block_hash)
                self._stats["misses"] += 1
                return None, None

            if (
                file_metadata
                and file_metadata.get("omlx_cache_format_version")
                not in _READABLE_CACHE_FORMAT_VERSIONS
            ):
                self._index.remove(block_hash)
                if self._catalog is not None:
                    self._catalog.enqueue_block_delete(block_hash)
                self._stats["misses"] += 1
                return None, None

            layer_cache_types = block_metadata.layer_cache_types
            if (
                not layer_cache_types
                and file_metadata
                and "layer_cache_types" in file_metadata
            ):
                try:
                    layer_cache_types = json.loads(file_metadata["layer_cache_types"])
                except (json.JSONDecodeError, TypeError):
                    layer_cache_types = None

            if skip_rotating and isinstance(arrays, dict):
                prefixes = self._rotating_prefixes(block_metadata.layer_cache_types)
                arrays_map: dict[str, Any] = dict(arrays)
                for name, arr in list(arrays_map.items()):
                    if name.startswith(prefixes) and arr.shape != (1,):
                        arrays_map[name] = None
                arrays = arrays_map

            cache_data = self._reconstruct_cache_data(
                arrays,
                file_metadata,
                block_metadata.num_layers,
                layer_cache_types,
            )
            if cache_data is None:
                return None, None

            metadata_dict = (
                self._build_loaded_metadata_dict(
                    block_metadata, layer_cache_types, file_metadata
                )
                if with_metadata
                else None
            )

            self._index.touch(block_hash)
            touched_mtime_ns: int | None = None
            with contextlib.suppress(OSError):
                os.utime(file_path, None)
                touched_mtime_ns = os.stat(file_path).st_mtime_ns
                block_metadata.mtime_ns = touched_mtime_ns
            if self._catalog is not None:
                self._catalog.enqueue_block_touch(
                    block_hash, block_metadata.last_access, touched_mtime_ns
                )
            self._stats["loads"] += 1
            self._stats["hits"] += 1

            if self._hot_cache_enabled and promote_to_hot_cache:
                self._promote_to_hot_cache(
                    block_hash, arrays, file_metadata, block_metadata
                )

            logger.debug(
                f"Loaded block from SSD cache: {block_hash.hex()[:16]}..."
            )
            return cache_data, metadata_dict

        except Exception as e:
            logger.error(f"Failed to load block from SSD cache: {e}")
            self._stats["errors"] += 1
            self._index.remove(block_hash)
            if self._catalog is not None:
                self._catalog.enqueue_block_delete(block_hash)
            try:
                file_path.unlink()
            except Exception as unlink_err:
                logger.warning(
                    "Failed to remove corrupted SSD cache file %s: %s",
                    file_path,
                    unlink_err,
                )
            return None, None

    def load_block(self, block_hash: bytes) -> list[Any] | None:
        """Load a KV cache block from SSD storage."""
        cache_data, _ = self._load_block_impl(
            block_hash, promote_to_hot_cache=True, with_metadata=False
        )
        return cache_data

    def load_block_with_metadata(
        self,
        block_hash: bytes,
        promote_to_hot_cache: bool = True,
        skip_rotating: bool = False,
    ) -> tuple[list[Any] | None, dict[str, Any] | None]:
        """Load a KV cache block with its metadata from SSD storage."""
        return self._load_block_impl(
            block_hash,
            promote_to_hot_cache=promote_to_hot_cache,
            with_metadata=True,
            skip_rotating=skip_rotating,
        )

    @property
    def is_hot_cache_only(self) -> bool:
        """Whether this manager stores blocks only in the in-memory hot cache."""
        return self._hot_cache_only

    def prefetch_candidates(self, block_hashes: list[bytes]) -> list[tuple[Path, int]]:
        """Return (file, size) for the leading blocks that only the SSD holds.

        Blocks in the hot cache or the pending-write buffer are skipped. The
        walk stops at the first block the index does not know, as the restore
        does. LRU order is not changed.
        """
        if self._hot_cache_only:
            return []
        files: list[tuple[Path, int]] = []
        for block_hash in block_hashes:
            with self._hot_cache_lock:
                if block_hash in self._hot_cache:
                    continue
            with self._pending_write_hashes_lock:
                if block_hash in self._pending_write_buffers:
                    continue
            metadata = self._index.get(block_hash)
            if metadata is None:
                break
            files.append((metadata.file_path, metadata.file_size))
        return files

    @staticmethod
    def _superseded_snapshots(
        f, size: int, include_recurrent: bool
    ) -> list[tuple[int, int]]:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= min(size - 8, 8 * 1024**2):
            return []
        try:
            header = json.loads(f.read(length))
            types = json.loads(header["__metadata__"]["layer_cache_types"])
            prefixes = PagedSSDCacheManager._rotating_prefixes(types)
            if include_recurrent:
                prefixes += tuple(
                    f"layer_{i}_state_"
                    for i, kind in enumerate(types)
                    if CacheTypeRegistry.is_arrays_family(kind)
                )
            if not prefixes:
                return []
            base = 8 + length
            skips = []
            for name, tensor in header.items():
                if name.startswith(prefixes):
                    start, end = tensor["data_offsets"]
                    if type(start) is not int or type(end) is not int:
                        return []
                    if not 0 <= start <= end <= size - base:
                        return []
                    skips.append((base + start, base + end))
            return sorted(skips)
        except (KeyError, ValueError, TypeError, RecursionError):
            return []

    @staticmethod
    def warm_files(
        files: list[tuple[Path, int]],
        stop: threading.Event,
        skip_superseded_recurrent: bool = False,
        chunk_bytes: int = 8 * 1024**2,
    ) -> tuple[int, int]:
        """Warm the pages consumed by a prefix restore.

        Rotating snapshots are read from the last file only, as the restore does.
        Plain file I/O without MLX, so it can run beside inference. Returns
        the number of files and bytes read. Stops early once ``stop`` is set.
        """
        view = memoryview(bytearray(chunk_bytes))
        n_files = 0
        n_bytes = 0
        for i, (path, _size) in enumerate(files):
            try:
                with open(path, "rb", buffering=0) as f:
                    size = os.fstat(f.fileno()).st_size
                    skips = []
                    if i + 1 < len(files):
                        skips = PagedSSDCacheManager._superseded_snapshots(
                            f, size, skip_superseded_recurrent
                        )
                        n_bytes += f.tell()
                        if stop.is_set():
                            return n_files, n_bytes
                    for start, end in [*skips, (size, size)]:
                        left = start - f.tell()
                        while left > 0:
                            got = f.readinto(view[:left])
                            if not got:
                                break
                            n_bytes += got
                            left -= got
                            if stop.is_set():
                                return n_files, n_bytes
                        if end > f.tell():
                            f.seek(end)
            except OSError as exc:
                logger.debug("SSD prefetch skipped %s: %s", path, exc)
                continue
            n_files += 1
        return n_files, n_bytes

    def get_block_metadata(self, block_hash: bytes) -> PagedSSDBlockMetadata | None:
        """
        Get metadata for a block without loading the data.

        Args:
            block_hash: Content hash for the block.

        Returns:
            PagedSSDBlockMetadata if found, None otherwise.
        """
        with self._hot_cache_lock:
            entry = self._hot_cache.get(block_hash)
            if entry is not None:
                metadata = entry.get("block_metadata")
                if metadata is not None:
                    return metadata
        return self._index.get(block_hash)

    def has_block(self, block_hash: bytes) -> bool:
        """
        Check if a block exists in cache (hot cache, pending writes, or SSD storage).

        Args:
            block_hash: Content hash for the block.

        Returns:
            True if block exists in hot cache, pending write buffer, or SSD index.
        """
        if self._index.contains(block_hash):
            return True
        # Block may have been evicted from SSD index but still in hot cache
        with self._hot_cache_lock:
            if block_hash in self._hot_cache:
                return True
        # Block may be evicted from hot cache and awaiting SSD write
        with self._pending_write_hashes_lock:
            if block_hash in self._pending_write_buffers:
                return True
        return False

    def iter_tail_blocks(self) -> list[tuple[bytes | None, bytes, int]]:
        """Return (parent_hash, block_hash, token_count) for indexed tail blocks."""
        return [
            (meta.parent_hash, meta.block_hash, meta.token_count)
            for meta in self._index.get_all_metadata()
            if meta.tail_terminal and meta.token_count > 0
        ]

    def preload_matched_blocks(self, block_hashes: list[bytes]) -> int:
        """
        Parallel-load matched blocks from SSD into hot cache.

        For cold-start optimization: loads blocks that exist on SSD but not
        in hot cache, using parallel I/O. After preload, subsequent
        load_block() / load_block_with_metadata() calls hit hot cache (~0ms)
        instead of SSD (~2ms per block).

        Individual block failures are non-fatal (logged and skipped).

        Args:
            block_hashes: Block hashes confirmed as cache hits.

        Returns:
            Number of blocks successfully loaded into hot cache.
        """
        if not self._hot_cache_enabled:
            return 0

        if not HAS_MLX:
            return 0

        # Filter to blocks that need loading: in SSD index but not hot cache
        to_load = []
        for bh in block_hashes:
            metadata = self._index.get(bh)
            if metadata is None:
                continue
            if self._hot_cache_get(bh) is not None:
                continue
            to_load.append((bh, metadata))

        if len(to_load) < 4:
            return 0

        # Guard: don't preload more than available hot cache capacity.
        # If we preload N blocks but hot cache can only hold M < N,
        # blocks evict each other and reconstruct_cache falls back to SSD.
        # CPD-accepted (GLM L1).
        available = self._hot_cache_available_bytes()
        if available <= 0:
            return 0
        capped_to_load: list[tuple[bytes, PagedSSDBlockMetadata]] = []
        selected_bytes = 0
        for bh, metadata in to_load:
            try:
                block_bytes = max(0, int(getattr(metadata, "file_size", 0) or 0))
            except (TypeError, ValueError):
                block_bytes = 0
            if block_bytes <= 0:
                try:
                    block_bytes = metadata.file_path.stat().st_size
                except OSError:
                    block_bytes = 0
            if selected_bytes + block_bytes > available:
                break
            capped_to_load.append((bh, metadata))
            selected_bytes += block_bytes
        to_load = capped_to_load
        if len(to_load) < 4:
            return 0

        start = time.perf_counter()
        loaded_count = 0

        def _load_one(block_hash: bytes, metadata: PagedSSDBlockMetadata) -> bool:
            file_path = metadata.file_path
            if not file_path.exists():
                return False
            try:
                arrays, file_metadata = mx.load(str(file_path), return_metadata=True)
                if (
                    file_metadata
                    and file_metadata.get("omlx_cache_format_version")
                    not in _READABLE_CACHE_FORMAT_VERSIONS
                ):
                    return False
                return self._promote_to_hot_cache(
                    block_hash, arrays, file_metadata, metadata
                )
            except Exception as e:
                logger.warning(f"Preload failed for block {block_hash.hex()[:16]}: {e}")
                return False

        # Serialized, matching load_block's discipline (see the comment at
        # the top of this file's single-block load path, ~3773-3778): a
        # ThreadPoolExecutor running mx.load() in worker threads previously
        # caused deadlocks when it contested Metal GPU resources with the
        # calling thread's own inference work (MLX #978 #1040 #1106 #1437
        # #1558). preload_matched_blocks runs inline on that same calling
        # thread, so it is exposed to exactly that contention.
        for block_hash, metadata in to_load:
            if _load_one(block_hash, metadata):
                loaded_count += 1

        elapsed_ms = (time.perf_counter() - start) * 1000
        self._stats["preload_calls"] += 1
        self._stats["preload_blocks_loaded"] += loaded_count
        self._stats["preload_time_ms"] += elapsed_ms

        if loaded_count > 0:
            logger.info(
                f"Preloaded {loaded_count}/{len(to_load)} blocks into hot cache "
                f"(time={elapsed_ms:.1f}ms)"
            )
        return loaded_count

    def adopt_layer_signature_if_unset(
        self, layer_cache_types: list[str] | None
    ) -> bool:
        """Adopt ``layer_cache_types`` as the expected signature if none was set.

        The scheduler may not be able to derive the post-patch cache layout
        before constructing this manager (TurboQuant / MTP / dtype changes
        happen at model-load time). Save sites pass the live signature on
        every call, so the manager can adopt it the first time it sees one.

        Returns True when adoption actually happened (caller can use this
        to trigger the one-shot sweep). Returns False when the manager
        already had a signature or when ``layer_cache_types`` is empty.
        """
        if not layer_cache_types:
            return False
        if self._expected_layer_cache_types is not None:
            return False
        canonical = _canonicalize_layer_cache_types(layer_cache_types)
        with self._lock:
            if self._expected_layer_cache_types is not None:
                return False  # raced with another adopter
            self._expected_layer_cache_types = list(layer_cache_types)
            self._signature_sweep_completed = False
        logger.info(
            "PagedSSDCacheManager adopted layer cache signature "
            "(%d layers, %d unique types)",
            len(layer_cache_types),
            len(set(canonical or ())),
        )
        return True

    def set_expected_layer_signature(
        self,
        layer_cache_types: list[str] | None,
        *,
        turboquant_kv_bits: float | None = None,
        cachelist_subtypes: dict[str, list[str]] | None = None,
        numerics: str | None = None,
    ) -> bool:
        """Set the live layer-cache signature, replacing stale expectations.

        Unlike ``adopt_layer_signature_if_unset``, this is used by callers that
        learn the final cache layout after manager construction (for example
        TurboQuant settings applied by the engine after the scheduler starts).

        ``turboquant_kv_bits`` is the live TurboQuant bit depth (None when
        TurboQuant is inactive). A bit-depth change alone also triggers the
        sweep: blocks written at another depth have a different packed state
        width and would crash batch concatenation if mixed (#2045).

        ``numerics`` is the live model's numerics revision; blocks computed
        under another revision are swept.

        Returns True when the canonical signature changed and a stale-signature
        sweep should run. Returns False for empty input or a canonical no-op.
        """
        if not layer_cache_types:
            return False

        new_signature = list(layer_cache_types)
        new_canonical = _canonicalize_layer_cache_types(new_signature)
        new_bits = (
            float(turboquant_kv_bits) if turboquant_kv_bits is not None else None
        )

        with self._lock:
            old_signature = self._expected_layer_cache_types
            old_canonical = _canonicalize_layer_cache_types(old_signature)
            bits_changed = new_bits != self._expected_turboquant_kv_bits
            subtypes_changed = (
                cachelist_subtypes != self._expected_cachelist_subtypes
            )
            numerics_changed = (
                not self._expected_numerics_known
                or numerics != self._expected_numerics
            )
            if (
                old_canonical == new_canonical
                and not bits_changed
                and not subtypes_changed
                and not numerics_changed
            ):
                if old_signature != new_signature:
                    self._expected_layer_cache_types = new_signature
                return False

            self._expected_layer_cache_types = new_signature
            self._expected_turboquant_kv_bits = new_bits
            self._expected_cachelist_subtypes = cachelist_subtypes
            self._expected_numerics = numerics
            self._expected_numerics_known = True
            self._signature_sweep_completed = False

        logger.info(
            "PagedSSDCacheManager updated layer cache signature "
            "(%d layers, %d unique types, turboquant_kv_bits=%s, "
            "cachelist_subtypes=%s, numerics=%s)",
            len(new_signature),
            len(set(new_canonical or ())),
            new_bits,
            "yes" if cachelist_subtypes else "no",
            numerics,
        )
        return True

    def invalidate_stale_layer_signature(self) -> int:
        """Drop in-memory index entries whose layer_cache_types — or, when a
        TurboQuant depth is expected, whose recorded bit depth — disagree
        with the current expected signature.

        Scoped to the current ``_expected_model_name``: blocks belonging to
        other models share the SSD directory and remain valid for them, so
        we leave them alone. Legacy blocks without a recorded ``model_name``
        are also skipped — we cannot safely attribute them.

        The SSD files are unlinked from the index (and any in-memory hot
        copy is dropped), but the on-disk file is left for LRU to reclaim
        later. Returns the number of blocks dropped from the index.

        Idempotent: a second call after a clean sweep returns 0.
        """
        if self._expected_layer_cache_types is None:
            return 0
        if not self._expected_model_name:
            # Without an owning model_name we cannot scope safely; refuse
            # rather than risk evicting another model's blocks.
            return 0
        if self._signature_sweep_completed:
            return 0

        expected = _canonicalize_layer_cache_types(self._expected_layer_cache_types)
        expects_bits = self._expected_turboquant_kv_bits is not None

        with self._index._lock:
            stale: list[bytes] = []
            for h, meta in self._index._index.items():
                if not meta.model_name or meta.model_name != self._expected_model_name:
                    continue
                got = _canonicalize_layer_cache_types(meta.layer_cache_types)
                if got is None:
                    # Pre-signature blocks lack the metadata to judge the
                    # layout. Without a depth expectation, skip rather than
                    # guess — newer saves will replace them. With one, the
                    # block can no more prove its packed width than its
                    # layout, so it is unsafe to keep (see
                    # _signature_bits_match).
                    if expects_bits:
                        stale.append(h)
                    continue
                if got != expected:
                    stale.append(h)
                    continue
                try:
                    signature_payload = json.loads(meta.cache_signature or "{}")
                except (TypeError, ValueError):
                    signature_payload = {}
                if not isinstance(signature_payload, dict) or (
                    signature_payload.get("payload_layout", "embedded")
                    != self._payload_layout
                ):
                    stale.append(h)
                    continue
                if not self._signature_bits_match(signature_payload):
                    stale.append(h)
                    continue
                if not self._signature_numerics_match(signature_payload):
                    stale.append(h)
                    continue
                subtypes = signature_payload.get("cachelist_subtypes")
                if self._expected_cachelist_subtypes is not None and (
                    (subtypes if isinstance(subtypes, dict) else None)
                    != self._expected_cachelist_subtypes
                ):
                    stale.append(h)

        for h in stale:
            self.forget_block(h)

        self._signature_sweep_completed = True

        if stale:
            logger.info(
                "Invalidated %d SSD index entries with stale layer "
                "cache signature for model %r (kept %d)",
                len(stale),
                self._expected_model_name,
                len(self._index._index),
            )
        return len(stale)

    def _file_op_lock_for_hash(self, block_hash: bytes) -> threading.Lock:
        """Return the striped file-operation lock for ``block_hash``."""
        return self._file_op_locks[hash(block_hash) & 63]

    def _unlink_block_file_guarded(self, block_hash: bytes, file_path: Path) -> bool:
        """Unlink a block file outside ``self._lock`` unless concurrently re-saved."""
        try:
            with self._file_op_lock_for_hash(block_hash):
                with self._pending_write_hashes_lock:
                    if block_hash in self._pending_write_hashes:
                        return True
                if self._directory_index.contains(block_hash):
                    return True
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except FileNotFoundError:
                        return True
                    logger.debug(f"Deleted SSD cache file: {file_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete SSD cache file: {e}")
            return False

    def forget_block(self, block_hash: bytes) -> bool:
        """
        Remove a block from this manager's in-memory indexes without deleting
        its SSD file.

        Used when a prefix entry points at a block that is incompatible with
        the current model/layout. The file may still be valid for another
        model sharing the same cache directory.
        """
        stat_metadata: PagedSSDBlockMetadata | None = None
        with self._lock:
            removed = self._hot_cache_remove(block_hash) is not None

            with self._write_commit_lock, self._pending_write_hashes_lock:
                pending = self._pending_write_buffers.pop(block_hash, None)
                self._pending_write_hashes.discard(block_hash)

            metadata = self._index.remove(block_hash)
            if pending is not None or metadata is not None:
                removed = True
            if pending is not None and metadata is not None:
                # Defer stat() until self._lock is released.
                stat_metadata = metadata
            elif metadata is not None:
                self._directory_index.add(metadata)

        if stat_metadata is not None:
            # The cancelled write leaves only an older file, if any.
            try:
                stat_metadata.file_size = stat_metadata.file_path.stat().st_size
            except OSError:
                stat_metadata = None

            if stat_metadata is not None:
                with self._lock:
                    with self._pending_write_hashes_lock:
                        re_added = block_hash in self._pending_write_hashes
                    if (
                        not re_added
                        and not self._directory_index.contains(block_hash)
                        and not self._index.contains(block_hash)
                    ):
                        self._directory_index.add(stat_metadata)

        return removed

    def delete_block(self, block_hash: bytes) -> bool:
        """
        Delete a block from SSD storage.

        Args:
            block_hash: Content hash for the block.

        Returns:
            True if deleted successfully.
        """
        with self._lock:
            # Also remove from hot cache
            self._hot_cache_remove(block_hash)

            # Also remove from pending write buffer
            with self._write_commit_lock, self._pending_write_hashes_lock:
                self._pending_write_buffers.pop(block_hash, None)
                self._pending_write_hashes.discard(block_hash)

            metadata = self._directory_index.remove(block_hash)
            if metadata is None:
                return False
            file_path = metadata.file_path

        deleted = self._unlink_block_file_guarded(block_hash, file_path)
        if deleted and self._catalog is not None:
            self._catalog.enqueue_block_delete(block_hash)
        return deleted

    # Use at most 99% of available disk space to avoid filling disk completely
    _DISK_SAFE_RATIO = 0.99

    def _compute_effective_max_size(
        self, disk_free: int, cache_size_at_check: int
    ) -> int:
        """Compute effective max size from free disk bytes and cache size."""
        disk_available = cache_size_at_check + disk_free
        if self._auto_size:
            return disk_available // 2
        disk_limit = int(disk_available * self._DISK_SAFE_RATIO)
        return min(self._max_size, disk_limit)

    def _get_effective_max_size(self) -> int:
        """Get effective max size considering actual disk free space.

        Auto mode uses 50% of the sum of free space and existing cache.
        Explicit limits retain the 99% disk-space guard.
        Sampling both sizes together keeps writes from increasing the cached budget.

        Uses a 30-second TTL cache for shutil.disk_usage() results and performs
        filesystem probes outside self._lock and self._pending_write_hashes_lock.
        """
        # Hot-cache-only mode never touches the SSD directory (init skips
        # creating it), so disk headroom is irrelevant here; querying it
        # would fail with ENOENT on every poll and spam this warning.
        if self._cache_dir is None or self._hot_cache_only:
            return self._max_size

        now = time.monotonic()
        with self._lock:
            if (
                self._disk_usage_cache is not None
                and now - self._disk_usage_cache_time <= 30.0
            ):
                return self._compute_effective_max_size(
                    int(self._disk_usage_cache.free), self._disk_cache_size_at_check
                )

        # Serialize refreshes across threads without holding self._lock across
        # disk_usage() / stat() syscalls.
        with self._disk_usage_refresh_lock:
            now = time.monotonic()
            with self._lock:
                if (
                    self._disk_usage_cache is not None
                    and now - self._disk_usage_cache_time <= 30.0
                ):
                    return self._compute_effective_max_size(
                        int(self._disk_usage_cache.free), self._disk_cache_size_at_check
                    )
                generation = self._disk_usage_generation
                tracked_size = self._tracked_ssd_size()
                pending_entries: list[tuple[Path, int]] = []
                with self._pending_write_hashes_lock:
                    for block_hash in self._pending_write_hashes:
                        metadata = self._index.get(block_hash)
                        if metadata is not None:
                            pending_entries.append(
                                (metadata.file_path, metadata.file_size)
                            )

            try:
                disk_usage = shutil.disk_usage(self._cache_dir)
            except OSError as e:
                logger.warning(
                    f"Failed to check disk usage for SSD cache dir "
                    f"{self._cache_dir}: {e}"
                )
                return self._max_size

            cache_size_at_check = tracked_size
            # Pending index entries reserve bytes that may not be on disk yet.
            for file_path, file_size in pending_entries:
                try:
                    persisted_size = file_path.stat().st_size
                except FileNotFoundError:
                    persisted_size = 0
                cache_size_at_check += persisted_size - file_size

            with self._lock:
                if self._disk_usage_generation == generation:
                    self._disk_usage_cache = disk_usage
                    self._disk_cache_size_at_check = cache_size_at_check
                    self._disk_usage_cache_time = now

            return self._compute_effective_max_size(
                int(disk_usage.free), cache_size_at_check
            )

    def _evict_tracked_until_size(
        self,
        target_size: int,
        max_count: int | None = None,
        keep: tuple[bytes, ...] = (),
    ) -> list[tuple[Any, Any]]:
        """Remove globally oldest tracked main or sidecar files.

        Main blocks of every model and GDN sidecars share a single
        deterministic LRU walk.  Equal timestamps are resolved in the fixed
        order block, sidecar, then by the index's stable key ordering.  This
        keeps the configured SSD limit safe while avoiding a second, competing
        budget for GDN history.
        """
        evicted: list[tuple[Any, Any]] = []

        while self._tracked_ssd_size() > target_size:
            if max_count is not None and len(evicted) >= max_count:
                break

            block = self._directory_index.lru_leaf(keep)
            sidecar = self._gdn_sidecar_index.lru_entry(keep)
            if block is None and sidecar is None:
                break

            if sidecar is not None and (
                block is None or sidecar.last_access < block.last_access
            ):
                source_index: Any = self._gdn_sidecar_index
                metadata: Any = self._gdn_sidecar_index.remove_key(sidecar.key)
            else:
                assert block is not None
                # Only the owner's view can serve the block again if its
                # unlink fails, so restore through that view.
                view = self._directory_index.view_of(block.block_hash)
                source_index = view
                metadata = view.remove(block.block_hash)
            if metadata is not None:
                evicted.append((source_index, metadata))

        return evicted

    def _enforce_size_limit_for_new_block(
        self,
        estimated_new_size: int = 1 * 1024 * 1024,
        *,
        keep: tuple[bytes, ...] = (),
        max_unlinks: int | None = None,
        unbounded: bool = False,
        effective_max: int | None = None,
    ) -> bool:
        """Enforce size limit before adding a new block.

        ``estimated_new_size`` should be the actual byte size of the block
        about to be inserted. The 1 MiB default is for callers that don't
        yet know the size at the time eviction is needed; passing the
        actual size avoids cache oscillation around the configured limit.
        """
        if effective_max is None:
            effective_max = self._get_effective_max_size()

        # Warn when disk pressure shrinks effective limit well below configured
        # (throttled to once per 60s to avoid log spam)
        if not self._auto_size and effective_max < self._max_size * 0.1:
            now = time.monotonic()
            if now - self._last_disk_pressure_warn > 60.0:
                self._last_disk_pressure_warn = now
                logger.warning(
                    f"SSD cache disk pressure: effective limit "
                    f"{format_bytes(effective_max)} "
                    f"(configured {format_bytes(self._max_size)}), "
                    f"disk nearly full"
                )
        target_size = effective_max - estimated_new_size
        if target_size < 0:
            target_size = int(effective_max * 0.9)

        max_count = None if unbounded else max_unlinks
        if max_count is None and not unbounded:
            max_count = _MAX_INLINE_UNLINKS_PER_SAVE

        if self._tracked_ssd_size() > target_size:
            evicted = self._evict_tracked_until_size(
                target_size,
                max_count=max_count,
                keep=keep,
            )
            # Inline unlinks on the calling thread. Eviction typically returns
            # a single entry per save because the tracked LRU walk stops as
            # soon as the shared SSD budget is back under target. Inline
            # removes bounded-queue contention entirely. Hot cache is NOT
            # touched here — ``delete_block()`` is the only path that clears
            # both tiers.
            #
            # Bounded inline burst. The ENOSPC-recovery path invalidates the
            # 30 s disk-usage cache, which can shrink the next
            # ``_get_effective_max_size`` call sharply. Cap the burst at
            # ``_MAX_INLINE_UNLINKS_PER_SAVE`` and leave remaining LRU
            # entries in their indexes so subsequent saves drain the rest.
            # Bounds per-call latency at the cost of taking multiple saves
            # to fully reconverge.
            out_of_room = self._tracked_ssd_size() > target_size
            for source_index, metadata in evicted:
                self._unlink_evicted(metadata, source_index)
            self._unreported_evictions += len(evicted)
            now = time.monotonic()
            if self._unreported_evictions and now - self._last_eviction_log > 60.0:
                self._last_eviction_log = now
                logger.info(
                    "SSD cache evicted %d files to stay within %s",
                    self._unreported_evictions,
                    format_bytes(effective_max),
                )
                self._unreported_evictions = 0
            if max_count is not None and len(evicted) >= max_count:
                logger.debug(
                    f"Inline eviction capped at {max_count} entries; "
                    f"{self._tracked_ssd_size() - target_size} bytes remain "
                    f"above target for subsequent saves to drain"
                )
            elif out_of_room:
                if now - self._last_chain_full_warn > 60.0:
                    self._last_chain_full_warn = now
                    logger.warning(
                        "SSD cache is full of the chain being stored (%s used, "
                        "limit %s of %s configured): not storing the rest of it",
                        format_bytes(self._tracked_ssd_size()),
                        format_bytes(effective_max),
                        format_bytes(self._max_size),
                    )
                return False
        return True

    def _make_room_for_block(
        self, block_hash: bytes, size: int, parent_hash: bytes | None
    ) -> bool:
        replaced = self._directory_index.get(block_hash)
        growth = size - (replaced.file_size if replaced is not None else 0)
        if growth <= 0:
            return True
        if parent_hash is None:
            return self._enforce_size_limit_for_new_block(growth)
        if self._tracked_ssd_size() + growth > self._get_effective_max_size():
            missing = self._missing_chain_block(parent_hash)
            if missing is not None:
                now = time.monotonic()
                if now - self._last_broken_chain_warn > 60.0:
                    self._last_broken_chain_warn = now
                    logger.warning(
                        "SSD cache did not store a block: block %s of its chain "
                        "is not cached",
                        missing.hex()[:16],
                    )
                return False
        return self._enforce_size_limit_for_new_block(growth, keep=(parent_hash,))

    def _missing_chain_block(self, block_hash: bytes | None) -> bytes | None:
        while block_hash is not None:
            metadata = self._index.get(block_hash)
            if metadata is None:
                with self._hot_cache_lock:
                    entry = self._hot_cache.get(block_hash)
                if entry is None:
                    return block_hash
                metadata = entry.get("block_metadata")
                if metadata is None:
                    return None
            block_hash = metadata.parent_hash
        return None

    def _unlink_evicted(
        self,
        metadata: Any,
        source_index: Any | None = None,
    ) -> None:
        """Delete an evicted block file from disk.

        On unlink failure other than FileNotFoundError, re-add the
        metadata to the index so ``total_size`` keeps reflecting actual
        on-disk bytes; without this, accumulated failures would let the
        cache silently exceed ``max_size`` (the index would report free
        space that does not exist on disk).
        """
        try:
            if isinstance(metadata, GDNCheckpointMetadata):
                if not self._unlink_gdn_sidecar_file(metadata):
                    restore_index = source_index or self._gdn_sidecar_index
                    restore_index.add(metadata)
                    self._stats["evict_unlink_failures"] += 1
                    return
                if self._catalog is not None:
                    self._catalog.enqueue_sidecar_delete(
                        metadata.cache_signature_digest,
                        metadata.source_block_hash,
                    )
            else:
                metadata.file_path.unlink(missing_ok=True)
                if self._catalog is not None:
                    self._catalog.enqueue_block_delete(metadata.block_hash)
            self._stats["evictions"] += 1
        except OSError as e:
            restore_index = source_index or self._directory_index
            # Restore the index entry so total_size matches disk reality.
            # The re-added entry lands at the LRU tail (most-recently
            # touched), which deprioritises immediate re-eviction.
            restore_index.add(metadata)
            self._stats["evict_unlink_failures"] += 1
            logger.exception(
                "Failed to delete evicted SSD cache file %s: %s",
                metadata.file_path,
                e,
            )

    def clear_hot_cache(self) -> int:
        """Clear all in-memory (hot) cache entries.

        Dirty entries (never persisted to SSD) are flushed through the
        background writer before being dropped, so clearing the hot cache
        frees memory without losing blocks that exist nowhere else.

        Returns:
            Number of entries cleared.
        """
        with self._hot_cache_lock:
            entries = list(self._hot_cache.items())
            self._hot_cache.clear()
            self._hot_cache_total_bytes = 0
        if self._hot_cache_budget is not None:
            self._hot_cache_budget.forget_owner(self)
        flushed = 0
        for i, (block_hash, entry) in enumerate(entries):
            if self._writer_thread and not self._writer_thread.is_alive():
                # A dead writer never drains the queue, so enqueued entries
                # would stay pinned in the pending-write buffers forever.
                # Drop the rest instead, which is the pre-flush behavior.
                logger.warning(
                    "Writer thread dead during hot cache clear, dropping "
                    f"{len(entries) - i} remaining entries unflushed"
                )
                break
            if entry.get("dirty", True) and self._enqueue_ssd_write(
                block_hash, entry
            ):
                flushed += 1
        if entries:
            logger.info(
                "Cleared %d hot cache entries (%d flushed to SSD first)",
                len(entries),
                flushed,
            )
        return len(entries)

    def shrink_hot_cache_to(
        self,
        target_bytes: int,
        protected_hashes: set[bytes] | None = None,
    ) -> int:
        """Shrink this manager's hot cache to ``target_bytes`` by local LRU."""
        target_bytes = max(0, int(target_bytes))
        protected_hashes = protected_hashes or set()

        if self._hot_cache_budget is not None:
            return self._hot_cache_budget.shrink_to(
                target_bytes, protected_hashes=protected_hashes
            )

        evicted_entries: list[tuple[bytes, dict, int]] = []
        with self._hot_cache_lock:
            remaining_bytes = self._hot_cache_total_bytes
            if remaining_bytes > target_bytes and self._hot_cache:
                victims_to_pop: list[tuple[bytes, int]] = []
                for block_hash, entry in self._hot_cache.items():
                    if remaining_bytes <= target_bytes:
                        break
                    if block_hash in protected_hashes or entry.get("staging"):
                        continue
                    size = self._hot_cache_entry_size(entry)
                    victims_to_pop.append((block_hash, size))
                    remaining_bytes = max(0, remaining_bytes - size)

                for victim_hash, size in victims_to_pop:
                    evicted = self._hot_cache.pop(victim_hash)
                    self._hot_cache_total_bytes = max(
                        0, self._hot_cache_total_bytes - size
                    )
                    evicted_entries.append((victim_hash, evicted, size))

        freed = 0
        for block_hash, evicted, size in evicted_entries:
            freed += size
            self._handle_hot_cache_eviction(block_hash, evicted)

        if freed and self._hot_cache_only:
            logger.warning(
                "Shrank hot-cache-only tier by %s; evicted chains are not "
                "persisted to SSD",
                format_bytes(freed),
            )
        elif freed:
            logger.info("Shrank hot cache by %s", format_bytes(freed))
        return freed

    def clear(self) -> int:
        """
        Clear all SSD cache files.

        Returns:
            Number of files deleted.
        """
        blocks_to_unlink: list[tuple[bytes, Path]] = []
        sidecars_to_unlink: list[GDNCheckpointMetadata] = []
        with self._lock:
            block_hashes = self._directory_index.get_all_hashes()
            for block_hash in block_hashes:
                self._hot_cache_remove(block_hash)
            with self._write_commit_lock, self._pending_write_hashes_lock:
                for block_hash in block_hashes:
                    self._pending_write_buffers.pop(block_hash, None)
                    self._pending_write_hashes.discard(block_hash)
            for block_hash in block_hashes:
                metadata = self._directory_index.remove(block_hash)
                if metadata is not None:
                    blocks_to_unlink.append((block_hash, metadata.file_path))

            # Another manager's clear may already have deleted these files.
            with self._hot_cache_lock:
                clean = [
                    block_hash
                    for block_hash, entry in self._hot_cache.items()
                    if not entry.get("dirty", True)
                ]
            for block_hash in clean:
                self._hot_cache_remove(block_hash)

            for signature_digest, source_block_hash in list(
                self._gdn_sidecar_index.get_all_keys()
            ):
                # The public API accepts the original signature, while the
                # startup index intentionally retains only its digest.  For
                # a full clear, remove the indexed metadata directly so no
                # opaque payload inspection or signature reverse lookup is
                # needed.
                sidecar_meta = self._gdn_sidecar_index.remove_key(
                    (signature_digest, source_block_hash)
                )
                if sidecar_meta is not None:
                    sidecars_to_unlink.append(sidecar_meta)

        count = 0
        for block_hash, file_path in blocks_to_unlink:
            if self._unlink_block_file_guarded(block_hash, file_path):
                count += 1
                if self._catalog is not None:
                    self._catalog.enqueue_block_delete(block_hash)

        for sidecar_meta in sidecars_to_unlink:
            restore_sidecar = False
            try:
                if self._unlink_gdn_sidecar_file(sidecar_meta):
                    count += 1
                    if self._catalog is not None:
                        self._catalog.enqueue_sidecar_delete(
                            sidecar_meta.cache_signature_digest,
                            sidecar_meta.source_block_hash,
                        )
                else:
                    restore_sidecar = True
            except OSError as e:
                restore_sidecar = True
                logger.warning(
                    "Failed to clear GDN sidecar %s: %s",
                    sidecar_meta.file_path,
                    e,
                )
            if restore_sidecar:
                with self._lock:
                    if not self._gdn_sidecar_index.contains(
                        sidecar_meta.source_block_hash,
                        sidecar_meta.cache_signature_digest,
                    ):
                        self._gdn_sidecar_index.add(sidecar_meta)

        if self._catalog is not None:
            self._catalog.flush()

        logger.info(f"Cleared SSD cache: deleted {count} files")
        return count

    def get_stats(self) -> PagedSSDCacheStats:
        """
        Get SSD cache statistics.

        Returns:
            PagedSSDCacheStats with cache metrics.
        """
        effective_max = self._get_effective_max_size()
        with self._lock:
            with self._hot_cache_lock:
                hot_entries = len(self._hot_cache)
                hot_size = self._hot_cache_total_bytes
            return PagedSSDCacheStats(
                hits=self._stats["hits"],
                misses=self._stats["misses"],
                evictions=self._stats["evictions"],
                saves=self._stats["saves"],
                saves_persisted=self._stats["saves_persisted"],
                loads=self._stats["loads"],
                errors=self._stats["errors"],
                evict_unlink_failures=self._stats["evict_unlink_failures"],
                total_size_bytes=self._tracked_ssd_size(),
                max_size_bytes=effective_max,
                configured_max_size_bytes=self._max_size,
                num_files=self._tracked_ssd_count(),
                hot_cache_entries=hot_entries,
                hot_cache_size_bytes=hot_size,
                hot_cache_max_bytes=self._effective_hot_cache_max_bytes(),
                hot_cache_hits=self._stats["hot_cache_hits"],
                hot_cache_evictions=self._stats["hot_cache_evictions"],
                hot_cache_promotions=self._stats["hot_cache_promotions"],
                hot_cache_promotion_failures=self._stats[
                    "hot_cache_promotion_failures"
                ],
                ssd_write_drops=self._stats["ssd_write_drops"],
                ssd_inline_write_fallbacks=self._stats["ssd_inline_write_fallbacks"],
            )

    @property
    def gdn_sidecar_count(self) -> int:
        """Number of durable recurrent checkpoint files in the SSD tier."""
        return self._gdn_sidecar_index.count

    @property
    def gdn_sidecar_size_bytes(self) -> int:
        """Tracked durable recurrent checkpoint bytes (never hot-cached)."""
        return self._gdn_sidecar_index.total_size

    @property
    def gdn_legacy_fp32_fallbacks(self) -> int:
        """Number of reduced-namespace lookups resolved by legacy FP32."""
        with self._lock:
            return self._gdn_legacy_fp32_fallbacks

    def get_tracked_files(self) -> dict[Path, int]:
        """Return the size of each tracked SSD file, keyed by path.

        Includes other models' blocks and sidecars, the same files that
        ``_tracked_ssd_size()`` charges to the shared SSD budget.
        """
        with self._lock:
            return {
                metadata.file_path: metadata.file_size
                for metadata in (
                    *self._directory_index.get_all_metadata(),
                    *self._gdn_sidecar_index.get_all_metadata(),
                )
            }

    def get_stats_for_model(self, model_name: str) -> PagedSSDCacheStats:
        """Get model-scoped SSD cache statistics.

        The SSD cache directory can be shared across multiple loaded models, so
        dashboard per-model rows must be filtered by block metadata rather than
        reusing the global cache totals.
        """
        normalized_name = model_name.rstrip("/")
        basename = os.path.basename(normalized_name) if normalized_name else ""

        def _matches(candidate: str) -> bool:
            candidate = candidate.rstrip("/")
            if not candidate:
                return False
            if candidate == normalized_name:
                return True
            if basename and os.path.basename(candidate) == basename:
                return True
            return False

        effective_max = self._get_effective_max_size()
        with self._lock:
            # Same files as _tracked_ssd_size(): blocks in an older layout and
            # sidecars are never read back but still fill the SSD budget.
            tracked_entries = [
                metadata
                for metadata in (
                    *self._directory_index.get_all_metadata(),
                    *self._gdn_sidecar_index.get_all_metadata(),
                )
                if _matches(metadata.model_name)
            ]
            tracked_size = sum(metadata.file_size for metadata in tracked_entries)

            with self._hot_cache_lock:
                hot_entries = []
                hot_size = 0
                for entry in self._hot_cache.values():
                    blk_meta = entry.get("block_metadata")
                    if blk_meta is None or not _matches(blk_meta.model_name):
                        continue
                    hot_entries.append(entry)
                    hot_size += self._hot_cache_entry_size(entry)

            return PagedSSDCacheStats(
                hits=self._stats["hits"],
                misses=self._stats["misses"],
                evictions=self._stats["evictions"],
                saves=self._stats["saves"],
                saves_persisted=self._stats["saves_persisted"],
                loads=self._stats["loads"],
                errors=self._stats["errors"],
                evict_unlink_failures=self._stats["evict_unlink_failures"],
                total_size_bytes=tracked_size,
                max_size_bytes=effective_max,
                configured_max_size_bytes=self._max_size,
                num_files=len(tracked_entries),
                hot_cache_entries=len(hot_entries),
                hot_cache_size_bytes=hot_size,
                hot_cache_max_bytes=self._effective_hot_cache_max_bytes(),
                hot_cache_hits=self._stats["hot_cache_hits"],
                hot_cache_evictions=self._stats["hot_cache_evictions"],
                hot_cache_promotions=self._stats["hot_cache_promotions"],
                hot_cache_promotion_failures=self._stats[
                    "hot_cache_promotion_failures"
                ],
                ssd_write_drops=self._stats["ssd_write_drops"],
                ssd_inline_write_fallbacks=self._stats["ssd_inline_write_fallbacks"],
            )

    def get_stats_dict(self) -> dict[str, Any]:
        """
        Get SSD cache statistics as a dictionary.

        This method provides the legacy dictionary format for compatibility.

        Returns:
            Dictionary with cache statistics.
        """
        effective_max = self._get_effective_max_size()
        with self._lock:
            with self._hot_cache_lock:
                hot_entries = len(self._hot_cache)
                hot_size = self._hot_cache_total_bytes
            return {
                "cache_dir": str(self._cache_dir) if self._cache_dir else "None",
                "max_size": effective_max,
                "max_size_formatted": format_bytes(effective_max),
                "configured_max_size": self._max_size,
                "configured_max_size_formatted": format_bytes(self._max_size),
                "total_size": self._tracked_ssd_size(),
                "total_size_formatted": format_bytes(self._tracked_ssd_size()),
                "utilization": (
                    self._tracked_ssd_size() / effective_max
                    if effective_max > 0
                    else 0.0
                ),
                "num_files": self._tracked_ssd_count(),
                "hot_cache_entries": hot_entries,
                "hot_cache_size_bytes": hot_size,
                "hot_cache_max_bytes": self._effective_hot_cache_max_bytes(),
                "hot_cache_size_formatted": format_bytes(hot_size),
                "hot_cache_max_formatted": format_bytes(
                    self._effective_hot_cache_max_bytes()
                ),
                "gdn_sidecar_count": self._gdn_sidecar_index.count,
                "gdn_sidecar_size_bytes": self._gdn_sidecar_index.total_size,
                **self._stats,
            }

    def close(self, *, teardown=None) -> None:
        """Close the SSD cache manager, flushing hot cache and pending writes."""
        logger.info("Shutting down PagedSSDCacheManager...")

        # Flush hot cache entries to SSD before shutdown.
        # Dirty blocks wait for queue space first; sustained saturation falls
        # back to an inline write on this thread.
        if self._hot_cache_enabled and not self._hot_cache_only:
            with self._hot_cache_lock:
                entries_to_flush = list(self._hot_cache.items())
            flushed = 0
            failed = 0
            for block_hash, entry in entries_to_flush:
                if self._writer_thread and not self._writer_thread.is_alive():
                    logger.warning(
                        "Writer thread died during shutdown flush, "
                        f"aborting ({flushed} flushed, "
                        f"{len(entries_to_flush) - flushed - failed} remaining)"
                    )
                    break
                if not entry.get("dirty", True):
                    continue
                # A file at the same hash may contain an older, incompatible
                # payload. Only the dirty flag proves this entry is persisted.
                if self._enqueue_ssd_write(block_hash, entry, blocking=True):
                    flushed += 1
                else:
                    failed += 1
            if flushed:
                logger.info(f"Flushed {flushed} hot cache blocks to SSD")
            if failed:
                logger.warning(f"Failed to flush {failed} hot cache blocks")

        # Signal writer thread to stop (after processing remaining queue)
        if self._writer_thread:
            self._writer_shutdown.set()

            # Send sentinel to unblock the writer if it's waiting on the queue
            try:
                self._write_queue.put_nowait(None)
            except queue.Full:
                pass  # Writer will check shutdown flag on next iteration

            # Wait for writer to finish — longer timeout to allow flush
            timeout = 120 if self._hot_cache_enabled else 60
            if teardown is not None:
                timeout = teardown.remaining()
            self._writer_thread.join(timeout=timeout)
            if self._writer_thread.is_alive():
                if teardown is not None:
                    fatal_exit("SSD cache writer survived engine teardown")
                logger.warning(
                    f"SSD cache writer thread did not stop within {timeout}s"
                )

        if self._catalog is not None:
            self._catalog.flush()

        # Clear hot cache and pending write buffer
        with self._hot_cache_lock:
            self._hot_cache.clear()
            self._hot_cache_total_bytes = 0
        if self._hot_cache_budget is not None:
            self._hot_cache_budget.forget_owner(self)
        self._catalog = None
        self._ssd_directory = None
        # A writer that outlived the join still has to commit its queue.
        if not (self._writer_thread and self._writer_thread.is_alive()):
            with self._pending_write_hashes_lock:
                self._pending_write_buffers.clear()
                self._pending_write_hashes.clear()

        logger.debug("PagedSSDCacheManager closed")

    def __repr__(self) -> str:
        return (
            f"PagedSSDCacheManager(dir={self._cache_dir}, "
            f"size={format_bytes(self._tracked_ssd_size())}/"
            f"{format_bytes(self._max_size)}, "
            f"files={self._tracked_ssd_count()})"
        )

    @property
    def max_size(self) -> int:
        """
        Get the effective maximum cache size in bytes.

        This accounts for actual disk free space, returning the minimum of
        the configured max size and 99% of available disk space for cache.

        Returns:
            Effective maximum cache size in bytes.
        """
        return self._get_effective_max_size()

    @property
    def configured_max_size(self) -> int:
        """
        Get the originally configured maximum cache size in bytes.

        Returns:
            Configured maximum cache size in bytes.
        """
        return self._max_size
