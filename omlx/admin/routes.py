# SPDX-License-Identifier: Apache-2.0
"""Admin panel routes for oMLX server configuration.

This module provides HTTP routes for the admin panel including:
- Login/logout with API key authentication
- Dashboard for server monitoring
- Model settings management (per-model sampling parameters, pinning, default)
- Global settings management
"""

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import requests
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from packaging.version import InvalidVersion, Version
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .. import gguf
from .._lazy import make_lazy_exports
from .._version import __version__ as _omlx_version
from ..api.markitdown import (
    MARKITDOWN_MODEL_ID,
    markitdown_attachment_capabilities,
    markitdown_model_visible,
)
from ..api.openai_models import _coerce_tool_call_arguments
from ..api.utils import _try_parse_json
from ..engine.splash import (
    EXTERNAL_ENGINES,
    SPLASH_INSTALL_HINT,
    SplashEngine,
    find_splash_binary,
    inspect_splash_binary,
)
from ..engine.splash import (
    scan_ssd_cache as scan_splash_ssd_cache,
)
from ..engine.transformers_engine import (
    TRANSFORMERS_ENGINE,
    TRANSFORMERS_ENGINE_TYPES,
    pytorch_version,
    transformers_engine_note,
    transformers_engine_problem,
)
from ..exceptions import (
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
)
from ..logging_config import console_log_level, is_console_handler
from ..lora_adapters import adapter_info, compatibility_problem, is_adapter_dir
from ..model_discovery import (
    JINA_OMNI_MODEL_TYPES,
    REASONING_EFFORT_LEVELS,
    SKIP_VISION_ENCODER_MODEL_TYPES,
    _is_hf_cache_mlx_compatible,
    _resolve_hf_cache_entry,
    is_lmstudio_models_dir,
    is_ollama_models_dir,
    model_directory_access_error,
    model_directory_write_error,
)
from ..model_discovery import model_display_name as _model_display_name
from ..model_profiles import (
    EXCLUDED_FROM_PROFILES,
    filter_profile_fields,
    filter_universal_fields,
)
from ..model_settings import (
    MAX_LIGHTNING_MTP_DRAFT_TOKENS,
    MOE_OFFLOAD_MTP_MODEL_TYPES,
    InitialSettingsResult,
    ModelSettings,
    ModelSettingsManager,
    ane_prefill_backend,
    ane_prefill_fraction,
    is_qwen4_exp_model_type,
    lora_adapter_conflict,
    merge_chat_template_kwargs,
    oq_a8_model_supported,
    resolve_lora_conflicts,
    resolve_qwen35_prefill_conflicts,
    resolve_vlm_mtp_conflicts,
    specprefill_draft,
    validate_ane_prefill,
    validate_chat_template_kwargs,
    validate_kv_compression_settings,
    validate_moe_expert_offload,
)
from ..oqh.format import is_oqh_checkpoint, is_oqh_config
from ..patches.deepseek_v41.encoding import REASONING_EFFORT_MAPPINGS
from ..patches.inkling2 import INKLING2_MODEL_TYPES
from ..patches.k2_horizon import REASONING_EFFORTS
from ..patches.moe_offload_compat import moe_offload_compatibility
from ..prefill_helper.adapters import adapter_for_model as stage_adapter_for
from ..prefill_helper.manager import release_helper as release_prefill_helper
from ..prefill_helper.routes import helper_status as prefill_helper_status
from ..prefill_helper.routes import prepare_unloaded as prepare_prefill_helper
from ..quant_preflight import get_host_disk_free_bytes
from ..request import live_decode_rate
from ..settings import (
    BURST_DECODE_MODES,
    SPLASH_ACTIVATIONS,
    SPLASH_KV_FORMATS,
    SPLASH_MAX_CONCURRENT_REQUESTS,
    SUPPORTED_UI_LANGUAGES,
    ConcurrentPriority,
    SubKeyEntry,
    burst_decode_env,
    resolve_model_dir,
)
from ..torch_runtime import latest_transformers, torch_runtime
from ..utils import gpu_power
from ..utils.fatal import is_command_buffer_error
from ..utils.formatting import format_bytes
from ..utils.hardware import (
    compute_owner_hash,
    get_apple_gpu_generation,
    get_chip_name,
    get_gpu_core_count,
    get_io_platform_uuid,
    get_total_memory_gb,
    parse_chip_info,
)
from ..utils.network import is_loopback_bind, is_loopback_bind_host
from ..utils.release_check import (
    effective_update_channel,
    normalize_update_channel,
    select_latest_release,
)
from ..utils.tls import normalize_tls_path
from ..websearch import (
    DDGS_TEXT_BACKENDS,
    DEFAULT_MAX_RESULTS,
    run_web_search_test,
)
from ..websearch import SUPPORTED_PROVIDERS as SUPPORTED_WEB_SEARCH_PROVIDERS
from . import model_recommender
from ._path_confinement import (
    resolve_confined_imatrix_cache_path,
    resolve_confined_model_path,
)
from .auth import (
    AUTO_LOGIN_CODE_TTL_SECONDS,
    REMEMBER_ME_MAX_AGE,
    SESSION_MAX_AGE,
    AdminDep,
    _bearer_token,
    check_api_key,
    clear_session_cookie,
    compare_keys,
    consume_auto_login_code,
    create_auto_login_code,
    create_session_token,
    get_session_remember,
    init_auth,
    is_local_origin,
    set_session_cookie,
    validate_api_key,
    verify_api_key,
    verify_same_origin_request,
    verify_session,
    web_ui_enabled,
)
from .auth import (
    require_admin as require_admin,
)
from .benchmark import (
    OMLX_AI_API_URL,
    OMLX_AI_BEST_URL,
    UPLOADED_SETTING_FIELDS,
    _sanitize_upload_error,
    _upload_model_name,
)
from .benchmark import get_queue as get_throughput_queue
from .hf_downloader import MODEL_FORMATS, _is_repo_id
from .oq_manager import QUANT_DEFAULTS, QuantOptions, default_hadamard_for_format
from .recipe import (
    ALL_FIELDS,
    DEFAULTS,
    FEATURE_GROUPS,
    FeatureGroup,
    RecipeError,
    build_candidate,
    clean_snapshot,
    decode_recipe,
    drop_group,
    group_enabled,
    recipe_scope,
    resolve_draft_reference,
    search_url,
    settings_diff,
)

logger = logging.getLogger(__name__)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "REASONING_EFFORT_PROMPTS": (
        "..patches.deepseek_v4.chat_template_v4",
        "REASONING_EFFORT_PROMPTS",
    ),
    "checkpoint_has_bf16_leaves": (
        "..utils.model_loading",
        "checkpoint_has_bf16_leaves",
    ),
    "dflash_compatibility": (
        "..utils.model_loading",
        "dflash_compatibility",
    ),
}


_ORIG_LAZY_EXPORTS: dict[str, Any] = {}


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(),
    _LAZY_EXPORTS,
    package=__package__,
    on_load=lambda name, val: _ORIG_LAZY_EXPORTS.setdefault(name, val),
)


def _is_lazy_unpatched(name: str) -> bool:
    if name not in globals():
        return True
    return name in _ORIG_LAZY_EXPORTS and globals()[name] is _ORIG_LAZY_EXPORTS[name]


PRESET_REMOTE_URL = "https://omlx.ai/assets/omlx_preset.json"


def _clear_cold_remote_cluster_cache_roots(
    roots: tuple[Path, ...],
    *,
    runner: Any = subprocess.run,
) -> tuple[int, int]:
    """Remove unloaded cluster snapshots from every configured peer Mac.

    Loaded ranks clear through their live cache managers. With no resident
    engine, the normal SSD-clear action still has to reach peer-local snapshot
    trees; deleting only the coordinator root makes the next load silently
    restore data the user explicitly cleared.
    """

    from ..cluster.launch import _run_cluster_ssh
    from ..cluster.registry import get_cluster_registry

    try:
        deployments = get_cluster_registry().list()
    except RuntimeError:
        return 0, 0
    if not deployments:
        return 0, 0

    allowed = {"cluster-prompt-snapshots", "prompt-cache-ssd"}
    if any(path.expanduser().name not in allowed for path in roots):
        raise RuntimeError("refusing to clear an unexpected cluster cache root")

    node_ids: set[str] = set()
    remote_targets: set[str] = set()
    for deployment in deployments:
        for rank, host in enumerate(deployment.hosts):
            node_ids.add(host.node_id)
            if rank > 0:
                remote_targets.add(host.ssh)

    # Resolve settings on the peer. Sending the coordinator's expanded
    # /Users/<name>/... roots breaks as soon as the Macs use different login
    # names, data roots, or SSD-cache locations.
    script = r"""
import shutil
from pathlib import Path
from omlx.settings import GlobalSettings
settings = GlobalSettings.load()
roots = [
    settings.cache.get_ssd_cache_dir(settings.base_path) / 'cluster-prompt-snapshots',
    Path(settings.base_path) / 'cluster/runtime/prompt-cache-ssd',
]
allowed = {'cluster-prompt-snapshots', 'prompt-cache-ssd'}
if any(root.name not in allowed for root in roots):
    raise SystemExit(3)
deleted = 0
for root in roots:
    if not root.exists():
        continue
    deleted += sum(1 for item in root.rglob('*') if item.is_file())
    shutil.rmtree(root)
print(deleted)
""".strip()
    command = shlex.join(["python3", "-c", script])
    deleted = 0
    for target in sorted(remote_targets):
        completed = _run_cluster_ssh(
            target,
            command,
            timeout=45.0,
            runner=runner,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"cold cluster SSD clear failed on {target}: {detail[:300]}"
            )
        try:
            deleted += max(0, int(completed.stdout.strip() or "0"))
        except ValueError as exc:
            raise RuntimeError(
                f"cold cluster SSD clear returned invalid output on {target}"
            ) from exc
    return deleted, len(node_ids)


_oq_a8_model_supported = oq_a8_model_supported


def _oq_a8_kernels_available() -> bool:
    """True when the A8 prefill kernels can actually run on this host.

    Enabling the setting on a machine without tensor units would leave every
    projection falling back, so the save is refused rather than accepted into
    a no-op.
    """
    try:
        from omlx.custom_kernels.quant_matmul import fast

        return bool(fast.oq_a8_available())
    except Exception:
        return False


def _ane_prefill_budget_error(settings: dict, model_type: str | None) -> str | None:
    """Reject Qwen ANE MLP/CPU splits the loader would refuse at enable time.

    Without this check the save succeeds and the next load silently disables
    ANE prefill. Shared by the settings PUT handler and snapshot application.
    """
    if ane_prefill_backend(model_type) != "qwen":
        return None
    fraction = ane_prefill_fraction(
        settings.get("qwen35_ane_prefill_fraction"), model_type
    )
    causal_pipeline = bool(settings.get("qwen35_ane_prefill_causal_pipeline"))
    dual_ane = settings.get("qwen35_ane_prefill_dual_ane", True)
    fused_down = dual_ane and bool(settings.get("qwen35_ane_prefill_fused_down"))
    cpu_enabled = bool(settings.get("qwen35_ane_prefill_cpu_enabled"))
    cpu_fraction = settings.get("qwen35_ane_prefill_cpu_fraction", 0.135) or 0.0
    gdn = settings.get("qwen35_ane_prefill_gdn", True)
    if causal_pipeline:
        if fused_down:
            return "Causal 2-chunk ANE pipeline cannot be combined with fused MLP/down offload."
        if cpu_enabled:
            return "Causal 2-chunk ANE pipeline cannot be combined with CPU prefill sharing."
        if not dual_ane:
            return "Causal 2-chunk ANE pipeline requires dual ANE."
        if not gdn:
            return "Causal 2-chunk ANE pipeline requires ANE GDN offload."
    if fused_down and fraction > 0.50:
        # The fused loader reuses the MLP fraction for the down projection and
        # rejects anything above 0.50.
        return "Fused MLP/down offload needs an MLP ANE fraction of 0.50 or less."
    if cpu_enabled and fraction * (2 if fused_down else 1) + cpu_fraction >= 1.0:
        return (
            "Two per-ANE MLP shares and the CPU share must total less than 1.0."
            if fused_down
            else "MLP ANE and CPU fractions must total less than 1.0."
        )
    gdn_fraction = settings.get("qwen35_ane_prefill_gdn_fraction", 0.5) or 0.0
    cpu_gdn_fraction = settings.get("qwen35_ane_prefill_cpu_gdn_fraction", 0.0) or 0.0
    if cpu_enabled and gdn and gdn_fraction + cpu_gdn_fraction >= 1.0:
        return "GDN ANE and CPU fractions must total less than 1.0."
    return None


# =============================================================================
# Pydantic Models
# =============================================================================


class LoginRequest(BaseModel):
    """Request model for admin login."""

    api_key: str
    remember: bool = False


class SetupApiKeyRequest(BaseModel):
    """Request model for initial API key setup."""

    api_key: str
    api_key_confirm: str


class CreateSubKeyRequest(BaseModel):
    """Request model for creating a sub API key."""

    key: str
    name: str = ""


class DeleteSubKeyRequest(BaseModel):
    """Request model for deleting a sub API key."""

    key: str


class CacheProbeRequest(BaseModel):
    """Request model for probing per-prompt cache state.

    Tokenizes a chat message list with the target model's tokenizer, then
    classifies each block's location in the cache hierarchy:
    - Hot SSD (in-RAM copy of SSD cache, ready to mount without disk read)
    - Disk SSD (persisted only, needs disk read to reuse)
    - Cold (fully uncached — would require full prefill)
    """

    model_id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    thinking_budget: int | None = None


def _draft_path_is_unusable(value: str) -> bool:
    path = Path(value).expanduser()
    # Match local references without resolving or downloading HF repo IDs.
    return (
        path.is_absolute() or value.startswith(("./", "../")) or path.exists()
    ) and not (path / "config.json").is_file()


# Features whose draft model is stored next to an on/off toggle.
_DRAFT_FEATURES = ("dflash", "specprefill", "vlm_mtp")


def _model_config(entry) -> dict:
    try:
        config = json.loads((Path(entry.model_path) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return config if isinstance(config, dict) else {}


def _draft_usability_problem(
    settings: dict[str, Any], touched: set[str], entry=None
) -> str | None:
    """Return why a draft in ``settings`` cannot be used, or None to proceed.

    A draft may stay parked while its feature is off (#4217): every settings
    save re-sends the whole payload, so a draft directory deleted from disk
    must not reject changes that never enable the feature. The check fires
    only when the resulting state has the feature on *and* the change touches
    that feature or its draft. ``touched`` is the set of fields the caller's
    request (or the profile being saved) names.
    """
    for feature in _DRAFT_FEATURES:
        enabled_key = f"{feature}_enabled"
        draft_key = f"{feature}_draft_model"
        if enabled_key not in touched and draft_key not in touched:
            continue
        draft = settings.get(draft_key)
        if settings.get(enabled_key) and draft and _draft_path_is_unusable(draft):
            return f"Draft model has no config.json: {draft}"
    # The adapter path is its own toggle, so the same rule checks it when named.
    adapter = settings.get("lora_adapter")
    if adapter and "lora_adapter" in touched:
        info = adapter_info(adapter)
        if info is None:
            return f"No LoRA adapter (adapter_config.json) at {adapter}"
        problem = info.problem
        if problem is None and entry is not None:
            problem = compatibility_problem(info, _model_config(entry))
        if problem:
            return f"LoRA adapter {adapter}: {problem}"
    return None


def _profile_draft_problem(mgr, model_id: str, settings: dict, exposed) -> str | None:
    """Check a profile's drafts in the state it will run with.

    An exposed profile is merged over the base model's settings at request
    time, so a draft it parks still loads when the base has the feature on.
    """
    merged = dict(settings)
    if exposed:
        base = mgr.get_settings(model_id).to_dict()
        merged = {**base, **filter_profile_fields(settings)}
    pool = _get_engine_pool()
    entry = pool.get_entry(model_id) if pool is not None else None
    return _draft_usability_problem(merged, set(settings), entry)


class ModelSettingsRequest(BaseModel):
    """Request model for updating per-model settings."""

    model_config = ConfigDict(extra="forbid")

    model_alias: str | None = None
    additional_aliases: list[str] | None = None
    model_type_override: str | None = None
    max_context_window: int | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = None
    force_sampling: bool | None = None
    max_tool_result_tokens: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    forced_ct_kwargs: list[str] | None = None
    ttl_seconds: int | None = None
    index_cache_freq: int | None = None
    enable_thinking: bool | None = None
    # Keep  thinking blocks in historical turns (None = auto, True when the
    # template supports it). Mirrors ModelSettings.preserve_thinking.
    preserve_thinking: bool | None = None
    cache_reasoning_output: bool | None = None
    qwen4_ple_ssd_offload: bool | None = None
    deepseek_v41_engram_ssd_offload: bool | None = None
    hy4_engram_ssd_offload: bool | None = None
    deepseek_v41_ced_prefill_enabled: bool | None = None
    prefill_helper_node_id: str | None = None
    prefill_helper_layers: int | None = None
    thinking_budget_enabled: bool | None = None
    thinking_budget_tokens: int | None = None
    gpu_power_limit_w: int | None = None
    mtp_adaptive_max_depth: int | None = None
    # Fixed Lightning MTP draft depth (None = adaptive).
    mtp_fixed_depth: int | None = None
    # Recast the checkpoint's bfloat16 leaves to float16 after load
    activation_fp16_enabled: bool | None = None
    # KV cache compression
    turboquant_kv_enabled: bool | None = None
    turboquant_kv_scheme: str | None = None
    turboquant_kv_bits: float | None = None
    turboquant_skip_last: bool | None = None
    # Private Qwen3.5/3.6/3.8 ANE/GPU fixed-shape prefill
    qwen35_ane_prefill_enabled: bool | None = None
    qwen35_ane_prefill_sequence_length: int | None = None
    qwen35_ane_prefill_tail_padding_min_tokens: int | None = None
    qwen35_ane_prefill_fraction: float | None = None
    qwen35_ane_prefill_shared_fraction: float | None = None
    qwen35_ane_prefill_fused_down: bool | None = None
    qwen35_ane_prefill_max_layers: int | None = None
    qwen35_ane_prefill_dual_ane: bool | None = None
    qwen35_ane_prefill_gdn: bool | None = None
    qwen35_ane_prefill_gdn_fraction: float | None = None
    qwen35_ane_prefill_gdn_max_layers: int | None = None
    qwen35_ane_prefill_cpu_enabled: bool | None = None
    qwen35_ane_prefill_cpu_fraction: float | None = None
    qwen35_ane_prefill_cpu_down_fraction: float | None = None
    qwen35_ane_prefill_cpu_gdn_fraction: float | None = None
    qwen35_ane_prefill_cpu_threads: int | None = None
    qwen35_ane_prefill_cpu_shared_resource: bool | None = None
    qwen35_ane_prefill_causal_pipeline: bool | None = None
    qwen35_ane_prefill_attn_mlp_fraction: float | None = None
    qwen35_ane_prefill_attn_q_gate: bool | None = None
    # A8 prefill (Qwen3.5/3.6/3.8, Qwen3.8 Flash-Next, DeepSeek V4.1, MiniMax M3)
    a8_prefill_enabled: bool | None = None
    a8_prefill_min_tokens: int | None = None
    # MoE expert offload (stream non-resident experts from the checkpoint)
    moe_expert_offload_enabled: bool | None = None
    moe_expert_offload_resident_fraction: float | None = None
    # SpecPrefill (experimental)
    specprefill_enabled: bool | None = None
    specprefill_draft_model: str | None = None
    specprefill_keep_pct: float | None = None
    specprefill_threshold: int | None = None
    # External engine (omlx/engine/splash.py); null runs the model in-process
    external_engine: str | None = None
    # DFlash (block diffusion speculative decoding)
    dflash_enabled: bool | None = None
    dflash_draft_model: str | None = None
    dflash_draft_quant_enabled: bool | None = None
    dflash_draft_quant_weight_bits: int | None = None
    dflash_draft_quant_group_size: int | None = None
    dflash_draft_window_size: int | None = None
    dflash_block_size: int | None = None
    dflash_verify_mode: str | None = None
    # Native MTP (mlx-lm PR 990 / PR 15 monkey-patch)
    mtp_enabled: bool | None = None
    # VLM MTP speculative decoding via external assistant drafter (mlx-vlm 191d7c8+)
    vlm_mtp_enabled: bool | None = None
    vlm_mtp_draft_model: str | None = None
    vlm_mtp_draft_block_size: int | None = None
    lora_adapter: str | None = None
    loopcd_enabled: bool | None = None
    loopcd_skip_thinking: bool | None = None
    reasoning_parser: str | None = None
    guided_grammar_enabled: bool | None = None
    guided_grammar: str | None = None
    is_pinned: bool | None = None
    is_default: bool | None = None
    is_hidden: bool | None = None
    is_favorite: bool | None = None
    # Security: per-model opt-in for trust_remote_code (issue #926)
    trust_remote_code: bool | None = None
    skip_vision_encoder: bool | None = None
    embedding_audio_enabled: bool | None = None
    embedding_audio_max_seconds: float | None = Field(default=None, gt=0)

    @field_validator("chat_template_kwargs")
    @classmethod
    def validate_ct_kwargs(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return validate_chat_template_kwargs(value)

    @field_validator("turboquant_kv_bits")
    @classmethod
    def validate_turboquant_bits(cls, value: float | None) -> float | None:
        if value is None or value == 0:
            return 4 if value == 0 else None
        if value not in (2, 2.5, 3, 3.5, 4, 6, 8):
            raise ValueError("turboquant_kv_bits must be 2, 2.5, 3, 3.5, 4, 6, or 8")
        return value

    @field_validator("gpu_power_limit_w")
    @classmethod
    def validate_gpu_power_limit(cls, value: int | None) -> int | None:
        # Profiles and templates reuse this model, so the range applies to them too.
        if value is None or value <= 0:
            return None
        if not gpu_power.MIN_WATTS <= value <= gpu_power.MAX_WATTS:
            raise ValueError(
                f"gpu_power_limit_w must be between {gpu_power.MIN_WATTS} and "
                f"{gpu_power.MAX_WATTS} W, or 0 to turn it off"
            )
        return value

    @field_validator("dflash_verify_mode")
    @classmethod
    def validate_dflash_verify_mode(cls, value: str | None) -> str | None:
        # Older clients may still send the removed "ddtree" mode.
        if value == "ddtree":
            return "adaptive"
        if value not in (None, "", "dflash", "adaptive", "off"):
            raise ValueError("dflash_verify_mode must be adaptive, dflash, or off")
        return value or None

    @field_validator("reasoning_parser")
    @classmethod
    def validate_reasoning_parser(cls, value: str | None) -> str | None:
        if not value:
            return None
        parsers = _grammar_parser_options()
        if parsers is None:
            logger.warning(
                "Cannot validate reasoning_parser %r: xgrammar unavailable", value
            )
        elif value not in {parser["value"] for parser in parsers}:
            raise ValueError(f"Unknown reasoning_parser: {value}")
        return value

    @field_validator(
        "specprefill_draft_model",
        "dflash_draft_model",
        "vlm_mtp_draft_model",
        "lora_adapter",
    )
    @classmethod
    def validate_draft_path(cls, value: str | None) -> str | None:
        # "" means "no draft"; usability depends on the feature toggle and on
        # the state a save leaves behind, so the routes check it through
        # _draft_usability_problem. Raising here would reject every
        # whole-payload save, including saves that never touch the draft
        # (#4217).
        return value or None


def _normalize_profile_settings(
    value: dict[str, Any] | None, *, universal: bool = False
) -> dict[str, Any] | None:
    if value is None:
        return None
    filtered = (filter_universal_fields if universal else filter_profile_fields)(value)
    # Reuse the settings API's types and validators, preserving absent fields.
    return ModelSettingsRequest.model_validate(filtered).model_dump(
        exclude_unset=True, exclude_none=True
    )


class ApplyRecipeRequest(BaseModel):
    """Request model for applying a pasted settings recipe."""

    model_config = ConfigDict(extra="forbid")

    recipe: str = Field(..., max_length=9000)


class ApplyOptimalRequest(BaseModel):
    """Request model for applying one omlx.ai benchmark candidate."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str = Field(..., pattern=r"^[a-z0-9]{1,16}$")


class CreateProfileRequest(BaseModel):
    """Request body for creating a per-model profile."""

    name: str
    display_name: str
    api_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    also_save_as_template: bool = False
    source_template: str | None = None
    expose_as_model: bool = False

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value)


class UpdateProfileRequest(BaseModel):
    """Request body for updating/renaming a per-model profile."""

    new_name: str | None = None
    display_name: str | None = None
    api_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] | None = None
    source_template: str | None = None
    expose_as_model: bool | None = None
    also_save_as_template: bool = False

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value)


class CreateTemplateRequest(BaseModel):
    """Request body for creating a global template."""

    name: str
    display_name: str
    description: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value, universal=True)


class UpdateTemplateRequest(BaseModel):
    """Request body for updating/renaming a global template."""

    new_name: str | None = None
    display_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] | None = None

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value, universal=True)


_THEME_TOKEN = re.compile(r"[a-z][a-z0-9-]{0,47}")
_THEME_HEX = re.compile(r"#[0-9a-f]{6}")


class CustomThemeRequest(BaseModel):
    """Saved color token overrides for the light and dark web UI themes."""

    # omlx_web owns the token list and the contrast floor; check only the shape.
    light: dict[str, str] = Field(default_factory=dict, max_length=64)
    dark: dict[str, str] = Field(default_factory=dict, max_length=64)

    @field_validator("light", "dark")
    @classmethod
    def _opaque_hex(cls, colors: dict[str, str]) -> dict[str, str]:
        clean = {}
        for token, value in colors.items():
            color = value.strip().lower()
            if not _THEME_TOKEN.fullmatch(token) or not _THEME_HEX.fullmatch(color):
                raise ValueError(f"{token!r}: expected a token name and #rrggbb")
            clean[token] = color
        return clean


# Dashboard layout grid contract. Keep in sync with static/js/dashboard_layout.js.
DASHBOARD_COLUMNS = 24
DASHBOARD_BLOCK_MIN_W = 6
DASHBOARD_BLOCK_IDS = (
    "serving_stats",
    "usage_history",
    "active_models",
    "cache_observability",
    "api_endpoints",
    "applications",
    "engine_versions",
)
DASHBOARD_SERVING_TILE_IDS = (
    "requests",
    "prefill_tokens",
    "cached_tokens",
    "cache_efficiency",
    "generated_tokens",
)
DASHBOARD_SERVING_TILE_MAX = 4


def _default_serving_tiles() -> list[str]:
    return list(DASHBOARD_SERVING_TILE_IDS[:DASHBOARD_SERVING_TILE_MAX])


class DashboardLayoutBlock(BaseModel):
    """One placed dashboard block in grid units."""

    id: str
    x: int = Field(ge=0, lt=DASHBOARD_COLUMNS)
    y: int = Field(ge=0)
    w: int = Field(ge=DASHBOARD_BLOCK_MIN_W, le=DASHBOARD_COLUMNS)

    @model_validator(mode="after")
    def _fits_grid(self):
        if self.x + self.w > DASHBOARD_COLUMNS:
            raise ValueError(f"block {self.id!r} exceeds {DASHBOARD_COLUMNS} columns")
        return self


class DashboardLayoutRequest(BaseModel):
    """Saved dashboard block layout."""

    version: Literal[1] = 1
    width: Literal["default", "wide", "wider", "full"] = "default"
    blocks: list[DashboardLayoutBlock] = Field(default_factory=list)
    # Serving Stats tiles in left-to-right order.
    serving_stats_tiles: list[str] = Field(default_factory=_default_serving_tiles)

    @field_validator("blocks")
    @classmethod
    def _known_unique_blocks(cls, blocks):
        # Unknown ids are dropped for forward compatibility; duplicates keep
        # the first occurrence.
        seen: set[str] = set()
        kept = []
        for block in blocks:
            if block.id not in DASHBOARD_BLOCK_IDS or block.id in seen:
                continue
            seen.add(block.id)
            kept.append(block)
        return kept

    @field_validator("serving_stats_tiles")
    @classmethod
    def _known_unique_tiles(cls, tiles):
        kept = list(dict.fromkeys(t for t in tiles if t in DASHBOARD_SERVING_TILE_IDS))
        if len(kept) > DASHBOARD_SERVING_TILE_MAX:
            raise ValueError(
                f"at most {DASHBOARD_SERVING_TILE_MAX} serving stats tiles allowed"
            )
        return kept or _default_serving_tiles()


class GlobalSettingsRequest(BaseModel):
    """Request model for updating global server settings."""

    # Server settings
    host: str | None = None
    port: int | None = None
    log_level: str | None = None
    server_aliases: list[str] | None = None
    sse_keepalive_mode: str | None = None
    json_keepalive_mode: str | None = None
    auto_start_on_launch: bool | None = None
    burst_decode_mode: str | None = None  # "off" / "light" / "balanced" / "aggressive"
    preserve_mid_system_cache: bool | None = None
    gpu_keep_warm_interval: float | None = None
    gpu_keep_warm_idle_window: float | None = None
    distributed_inference_enabled: bool | None = None
    max_audio_upload_size: str | None = None

    tls_enabled: bool | None = None
    tls_port: int | None = None
    tls_cert_file: str | None = None
    tls_key_file: str | None = None

    # Model settings
    model_dirs: list[str] | None = None
    model_dir: str | None = None  # Deprecated: kept for backward compatibility
    model_fallback: bool | None = None
    hide_helper_models: bool | None = None
    single_model_mode: bool | None = None

    # Memory enforcement
    memory_prefill_memory_guard: bool | None = None
    memory_guard_tier: str | None = (
        None  # "safe" / "balanced" / "aggressive" / "custom"
    )
    memory_guard_custom_ceiling_gb: float | None = (
        None  # only used when tier == "custom"
    )

    # Scheduler settings
    max_concurrent_requests: int | None = None
    embedding_batch_size: int | None = None
    chunked_prefill: bool | None = None
    prefill_priority: str | None = None  # "context" | "speed"
    concurrent_priority: ConcurrentPriority | None = None
    # Older on/off form of concurrent_priority.
    decode_fairness: bool | None = None

    # Cache settings
    cache_enabled: bool | None = None
    ssd_cache_dir: str | None = None
    ssd_cache_max_size: str | None = None
    hot_cache_only: bool | None = None
    hot_cache_write_through: bool | None = None
    ane_compile_cache: bool | None = None
    gdn_snapshot_storage: str | None = None
    gdn_ssd_split_enabled: bool | None = None
    gdn_ssd_pending_max_size: str | None = None
    gdn_sidecar_precision: str | None = None
    hot_cache_max_size: str | None = None  # "0" = disabled, "8GB", etc.
    initial_cache_blocks: int | None = None  # Starting blocks (requires restart)

    # MCP settings
    mcp_config: str | None = None
    mcp_expose_tools: bool | None = None

    # Usage history settings
    usage_history: bool | None = None

    save_logs_to_disk: bool | None = None

    # HuggingFace and external model store settings
    hf_endpoint: str | None = None
    hf_token: str | None = None
    hf_cache_enabled: bool | None = None
    ollama_models_enabled: bool | None = None
    lmstudio_models_enabled: bool | None = None

    # ModelScope settings
    ms_endpoint: str | None = None

    # Network settings
    network_http_proxy: str | None = None
    network_https_proxy: str | None = None
    network_no_proxy: str | None = None
    network_ca_bundle: str | None = None

    # Sampling defaults
    sampling_max_context_window: int | None = None
    sampling_max_context_window_policy: int | None = Field(default=None, ge=1)
    sampling_max_tokens: int | None = Field(default=None, ge=1)
    sampling_temperature: float | None = None
    sampling_top_p: float | None = None
    sampling_top_k: int | None = None
    sampling_repetition_penalty: float | None = Field(default=None, ge=0.0)

    # Claude Code settings
    claude_code_mode: str | None = None
    claude_code_opus_model: str | None = None
    claude_code_sonnet_model: str | None = None
    claude_code_haiku_model: str | None = None
    claude_code_desktop_enabled: bool | None = None
    # Side-effect flag for the Claude Desktop toggle: writing the user's
    # Claude Desktop JSON configs is a visible side effect, so the restart
    # of the Claude app is opt-in and never automatic.
    restart_desktop: bool = False

    # Other integrations settings
    integrations_copilot_model: str | None = None
    integrations_codex_model: str | None = None
    integrations_opencode_model: str | None = None
    integrations_openclaw_model: str | None = None
    integrations_hermes_model: str | None = None
    integrations_pi_model: str | None = None
    integrations_vibe_model: str | None = None
    integrations_dsh_model: str | None = None
    integrations_openclaw_tools_profile: (
        Literal["minimal", "coding", "messaging", "full"] | None
    ) = None
    markitdown_enabled: bool | None = None
    markitdown_expose_model: bool | None = None
    markitdown_max_file_size_mb: int | None = None
    markitdown_max_files_per_request: int | None = None
    markitdown_pdf_processing_engine: str | None = None
    macos_say_enabled: bool | None = None
    web_search_provider: str | None = None
    web_search_brave_api_key: str | None = None
    web_search_searxng_url: str | None = None
    web_search_ddgs_backends: str | None = None
    web_search_max_results: int | None = None
    web_search_content_mode: str | None = None
    web_search_content_truncate: bool | None = None
    web_search_content_max_chars: int | None = None
    # External engines: Splash. An empty path means automatic detection.
    splash_path: str | None = None
    splash_kv_format: str | None = None
    splash_activations: str | None = None
    splash_max_memory_gb: float | None = None
    splash_ssd_cache_gb: float | None = None
    splash_sparse_kv_memory_gb: float | None = None
    splash_ane_prefill: bool | None = None
    splash_max_concurrent_requests: int | None = None
    splash_exact_cached_states: bool | None = None
    transformers_engine_enabled: bool | None = None
    latest_transformers_enabled: bool | None = None

    # UI settings
    ui_language: str | None = None
    # Explicit null restores the default dashboard layout.
    ui_dashboard_layout: DashboardLayoutRequest | None = None
    # Explicit null restores the stock colors.
    ui_custom_theme: CustomThemeRequest | None = None

    # Idle timeout settings. null/0/"" disables the global fallback.
    idle_timeout_seconds: int | None = Field(default=None, ge=60)

    # Auth settings
    api_key: str | None = None
    skip_api_key_verification: bool | None = None
    allow_unauthenticated_inference: bool | None = None

    @field_validator("idle_timeout_seconds", mode="before")
    @classmethod
    def _normalize_idle_timeout(cls, v):
        if v == "":
            return None
        if isinstance(v, int) and not isinstance(v, bool) and v == 0:
            return None
        return v


class HFDownloadRequest(BaseModel):
    """Request model for starting a HuggingFace model download."""

    repo_id: str
    hf_token: str = ""
    files: list[str] | None = None


class HFUpdateCheckRequest(BaseModel):
    """Request model for checking downloaded models for Hub updates."""

    repo_ids: list[str]
    hf_token: str = ""


class HFRetryRequest(BaseModel):
    """Request model for retrying a HuggingFace model download."""

    hf_token: str = ""


class MSDownloadRequest(BaseModel):
    """Request model for starting a ModelScope model download."""

    model_id: str
    ms_token: str = ""


class MSRetryRequest(BaseModel):
    """Request model for retrying a ModelScope model download."""

    ms_token: str = ""


class OQStartRequest(QuantOptions):
    """Request model for starting an oQ or GoMLX SymBlock quantization task."""

    model_path: str
    hadamard: bool | None = None
    allow_low_memory: bool = False


class HFUploadRequest(BaseModel):
    """Request model for starting a HuggingFace upload task."""

    model_path: str
    repo_id: str
    hf_token: str = ""
    readme_source_path: str = ""
    auto_readme: bool = True
    redownload_notice: bool = False
    private: bool = False


class HFValidateTokenRequest(BaseModel):
    """Request model for validating a HuggingFace token."""

    hf_token: str = ""


# =============================================================================
# Runtime Settings Application Functions
# =============================================================================


def _parse_hot_cache_max_size(value: str) -> int:
    """Parse hot cache max size. Hot cache does not support an auto sentinel."""
    from ..config import parse_size

    normalized = value.strip()
    if normalized.lower() == "auto":
        raise ValueError(
            "Invalid hot_cache_max_size: 'auto' is not supported; "
            "use '0' to disable or a size like '8GB'"
        )

    try:
        size = parse_size(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid hot_cache_max_size: {exc}") from exc

    if size < 0:
        raise ValueError(
            "Invalid hot_cache_max_size: must be '0' to disable "
            "or a non-negative size"
        )
    return size


_PAROQUANT_REASON = "Not supported on paroquant models yet (compatibility not verified)"


_OQH_PREFILL_REASON = "A8 and ANE prefill do not read oQh weights."

_CONFIG_UNSET = object()
_MODEL_COMPAT_CACHE_MAXSIZE = 256
_MODEL_COMPAT_CACHE_LOCK = threading.Lock()
_MODEL_COMPAT_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()


def _clear_model_compat_cache() -> None:
    """Clear cached per-model compatibility checks (for unit tests)."""
    with _MODEL_COMPAT_CACHE_LOCK:
        _MODEL_COMPAT_CACHE.clear()


def _load_model_config_once(model_path: str) -> tuple[dict | None, str | None]:
    """Read and parse ``config.json`` once, returning ``(config_dict, error)``."""
    if not model_path:
        return None, "model_path missing"
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return None, "config.json not found"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as e:
        return None, f"failed to read config: {e}"
    if not isinstance(cfg, dict):
        return None, "failed to read config: config.json is not a JSON object"
    return cfg, None


def _model_compat_signature(model_path: str) -> tuple:
    """Fast stat signature for cache invalidation when config or shards change."""
    if not model_path:
        return ()
    entries: list[tuple[str, int, int]] = []
    subdirs: list[tuple[str, str]] = []
    try:
        with os.scandir(model_path) as it:
            for entry in it:
                name = entry.name
                if (
                    name
                    in (
                        "config.json",
                        "model.safetensors.index.json",
                        "dspark",
                        "mtp",
                    )
                    or name.endswith(".safetensors")
                    or name.endswith(".mtplx")
                ):
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    entries.append((name, st.st_mtime_ns, st.st_size))
                    if name in ("mtp", "dspark"):
                        subdirs.append((name, entry.path))
    except OSError:
        return ()
    for subdir_name, subdir_path in subdirs:
        try:
            with os.scandir(subdir_path) as it:
                for sub_entry in it:
                    try:
                        if not sub_entry.is_file():
                            continue
                        st = sub_entry.stat()
                    except OSError:
                        continue
                    entries.append(
                        (f"{subdir_name}/{sub_entry.name}", st.st_mtime_ns, st.st_size)
                    )
        except OSError:
            continue
    entries.sort()
    return tuple(entries)


def _paroquant_compat_for_model(
    model_info: dict, *, parsed_config: Any = _CONFIG_UNSET
) -> tuple[bool, str]:
    """Detect whether a model is paroquant-quantized.

    Returns ``(is_paroquant, reason)``. ``is_paroquant`` is True iff
    ``config.json`` declares ``quantization_config.quant_method == "paroquant"``.
    Reason is the user-facing string surfaced as a tooltip/banner on the
    admin model settings modal when paroquant gates an experimental toggle.
    """
    if parsed_config is _CONFIG_UNSET:
        model_path = model_info.get("model_path") or ""
        if not model_path:
            return False, ""
        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.exists():
            return False, ""
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            return False, ""
    else:
        if not isinstance(parsed_config, dict):
            return False, ""
        cfg = parsed_config
    qcfg = cfg.get("quantization_config") or {}
    method = (qcfg.get("quant_method") or "").lower()
    if method == "paroquant":
        return True, _PAROQUANT_REASON
    return False, ""


# ParoQuant targets whose rotated layers are checked on the DFlash verify path.
_PAROQUANT_DFLASH_MODEL_TYPES = {"qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"}


def _dflash_compat_for_model(
    model_info: dict,
    *,
    parsed_config: Any = _CONFIG_UNSET,
    paroquant_compat: tuple[bool, str] | None = None,
) -> tuple[bool, str]:
    """Resolve dflash compatibility for an engine_pool model dict."""
    model_type = model_info.get("config_model_type")
    if paroquant_compat is None:
        if (
            parsed_config is not _CONFIG_UNSET
            and _paroquant_compat_for_model is _ORIG_PAROQUANT_COMPAT
        ):
            is_paro, paro_reason = _paroquant_compat_for_model(
                model_info, parsed_config=parsed_config
            )
        else:
            is_paro, paro_reason = _paroquant_compat_for_model(model_info)
    else:
        is_paro, paro_reason = paroquant_compat
    if is_paro and model_type not in _PAROQUANT_DFLASH_MODEL_TYPES:
        return False, paro_reason
    return _lazy_import("dflash_compatibility")(
        model_type, model_info.get("engine_type")
    )


def _external_engines_for_model(
    engine_pool,
    model_info: dict,
    settings,
    *,
    parsed_config: dict | None = None,
) -> list[dict]:
    """Each external engine and whether it can serve this model."""
    engine_type = model_info.get("engine_type")
    if engine_type not in TRANSFORMERS_ENGINE_TYPES or model_info.get("is_helper"):
        return []
    global_settings = _get_global_settings()
    enabled = bool(
        global_settings and global_settings.integrations.transformers_engine_enabled
    )
    if (
        parsed_config is not None
        and transformers_engine_problem is _ORIG_TRANSFORMERS_ENGINE_PROBLEM
    ):
        reason = transformers_engine_problem(
            engine_type, enabled, model_info["model_path"], parsed_config=parsed_config
        )
    else:
        reason = transformers_engine_problem(
            engine_type, enabled, model_info["model_path"]
        )
    if reason:
        note = ""
    elif (
        parsed_config is not None
        and transformers_engine_note is _ORIG_TRANSFORMERS_ENGINE_NOTE
    ):
        note = transformers_engine_note(
            model_info["model_path"], parsed_config=parsed_config
        )
    else:
        note = transformers_engine_note(model_info["model_path"])
    engines = [
        {
            "id": TRANSFORMERS_ENGINE,
            "label": "Transformers",
            "compatible": not reason,
            "reason": reason,
            "note": note,
            "draft_repo": None,
        }
    ]
    if engine_type not in ("batched", "vlm"):
        return engines
    target, reason = engine_pool.splash_target(model_info["id"], settings)
    draft_repo = (
        engine_pool.splash_draft_to_download(model_info["id"], settings)
        if target is None
        else None
    )
    return [
        {
            "id": engine_id,
            "label": label,
            "compatible": target is not None,
            "reason": reason,
            # The draft the engine needs that a download provides.
            "draft_repo": draft_repo,
        }
        for engine_id, label in EXTERNAL_ENGINES.items()
    ] + engines


def _entry_is_diffusion_model(entry) -> bool:
    model_type = (getattr(entry, "config_model_type", None) or "").lower()
    return model_type.replace("-", "_") == "diffusion_gemma"


_DIFFUSION_NONE_FIELDS = (
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "enable_thinking",
    "preserve_thinking",
    "thinking_budget_tokens",
    "reasoning_parser",
    "guided_grammar",
    "index_cache_freq",
    "specprefill_draft_model",
    "specprefill_keep_pct",
    "specprefill_threshold",
    "dflash_draft_model",
    "dflash_draft_quant_enabled",
    "dflash_draft_quant_weight_bits",
    "dflash_draft_quant_group_size",
    "dflash_draft_window_size",
    "dflash_block_size",
    "dflash_verify_mode",
    "vlm_mtp_draft_model",
    "vlm_mtp_draft_block_size",
)
_DIFFUSION_DEFAULTS = {
    "force_sampling": False,
    "thinking_budget_enabled": False,
    "guided_grammar_enabled": False,
    "turboquant_kv_enabled": False,
    "turboquant_kv_scheme": "turboquant",
    "turboquant_kv_bits": 4,
    "turboquant_skip_last": True,
    "moe_expert_offload_enabled": False,
    "moe_expert_offload_resident_fraction": 0.25,
    "specprefill_enabled": False,
    "dflash_enabled": False,
    "mtp_enabled": False,
    "vlm_mtp_enabled": False,
}
_DIFFUSION_UNSUPPORTED_CT_KWARGS = {
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
}


def _sanitize_diffusion_target(target, *, is_dict: bool) -> None:
    get_val = target.get if is_dict else lambda k: getattr(target, k, None)
    set_val = target.__setitem__ if is_dict else lambda k, v: setattr(target, k, v)
    for key in _DIFFUSION_NONE_FIELDS:
        set_val(key, None)
    for key, val in _DIFFUSION_DEFAULTS.items():
        set_val(key, val)
    if is_dict:
        set_val("lora_adapter", None)
        set_val("external_engine", None)
    kwargs = get_val("chat_template_kwargs")
    if kwargs:
        filtered_kwargs = {
            k: v for k, v in kwargs.items() if k not in _DIFFUSION_UNSUPPORTED_CT_KWARGS
        }
        set_val("chat_template_kwargs", filtered_kwargs or None)
    forced = get_val("forced_ct_kwargs")
    if forced:
        allowed = set(get_val("chat_template_kwargs") or {})
        filtered_forced = [
            k
            for k in forced
            if k not in _DIFFUSION_UNSUPPORTED_CT_KWARGS and k in allowed
        ]
        set_val("forced_ct_kwargs", filtered_forced or None)


def _sanitize_diffusion_settings_dict(settings: dict) -> None:
    """Clear unsupported diffusion-lane settings before ModelSettings parsing."""
    _sanitize_diffusion_target(settings, is_dict=True)


def _sanitize_diffusion_model_settings(settings) -> None:
    """Clear settings that the serial diffusion lane does not implement."""
    _sanitize_diffusion_target(settings, is_dict=False)


_MTP_EXTERNAL_ENGINE_REASON = (
    "MTP is not used when an external engine serves this model"
)


def _mtp_compat_for_model(
    model_info: dict,
    external_engine: str | None = None,
    *,
    parsed_config: Any = _CONFIG_UNSET,
    config_error: str | None = None,
    paroquant_compat: tuple[bool, str] | None = None,
) -> tuple[bool, str]:
    """Mirror of ``_dflash_compat_for_model`` for the native MTP toggle.

    Returns ``(compatible, reason)``. Reason is empty on success and
    suitable for surfacing to users (admin UI shows it under the toggle).

    ``external_engine`` is the engine that serves the model, if its settings
    pick one. Lightning MTP runs in this process, so the external engine's own
    speculation is used instead and the head is never read (issue #5146).

    The check is conservative: even when the config declares MTP layers
    we also peek at the safetensors weight index to verify that the
    converter actually preserved the MTP tensors, using the loader's
    ``_checkpoint_has_mtp_weights`` so native nextn layouts
    (``model.layers.<num_hidden_layers + i>.*``, e.g. GLM-5.2) count as
    present (issue #2326). Qwen4-Exp uses its narrower runtime detector,
    which accepts only embedded ``mtp.*`` tensors. Default mlx-lm converters
    strip ``mtp.*``; PR 990 ships a separate path that keeps them.
    """
    from ..utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        _is_mtp_compatible,
    )

    if external_engine:
        return False, _MTP_EXTERNAL_ENGINE_REASON

    if paroquant_compat is None:
        if (
            parsed_config is not _CONFIG_UNSET
            and _paroquant_compat_for_model is _ORIG_PAROQUANT_COMPAT
        ):
            is_paro, paro_reason = _paroquant_compat_for_model(
                model_info, parsed_config=parsed_config
            )
        else:
            is_paro, paro_reason = _paroquant_compat_for_model(model_info)
    else:
        is_paro, paro_reason = paroquant_compat
    if is_paro:
        return False, paro_reason

    model_path = model_info.get("model_path") or ""
    if parsed_config is _CONFIG_UNSET:
        if not model_path:
            return False, "model_path missing"
        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.exists():
            return False, "config.json not found"
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception as e:
            return False, f"failed to read config: {e}"
    else:
        if config_error:
            return False, config_error
        if not isinstance(parsed_config, dict):
            return False, "config.json not found"
        cfg = parsed_config
    model_type = cfg.get("model_type")
    if model_type in ("minimax_m3", "minimax_m3_vl"):
        # MiniMax M3.1 ships its DSpark draft in a dspark/ folder instead of
        # declaring MTP heads in the target config.
        from ..patches.minimax_m3_dspark import bundled_dspark_path

        if bundled_dspark_path(model_path) is not None:
            return True, ""
        return False, "MiniMax checkpoint has no bundled dspark/ draft"
    if model_type in INKLING2_MODEL_TYPES:
        from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

        if bundled_inkling2_dspark_path(model_path) is not None:
            return True, ""
        return False, "Inkling 2 checkpoint has no bundled mtp.safetensors draft"
    if not _has_mtp_heads(cfg):
        return False, "model has no MTP heads in config"
    # qwen4_exp (Qwen3.8 Flash Next) attaches its Lightning MTP head through
    # the dedicated VLM path in omlx.utils.model_loading (vendored mlx-vlm
    # qwen4_exp model + mlx_lm_mtp dispatch patch) and never goes through the
    # mlx-lm ``_is_mtp_compatible`` whitelist, which gates the generic
    # text-model patch. Mirroring the runtime, the admin gate accepts
    # qwen4_exp and relies on the embedded ``mtp.*`` weight check below —
    # the same condition the runtime path uses.
    if not is_qwen4_exp_model_type(model_type) and not _is_mtp_compatible(
        cfg, model_type
    ):
        return False, (
            f"model_type={model_type!r} is not on the MTP whitelist "
            "(supported: qwen3_5*, qwen3_6*, deepseek_v4*, glm_moe_dsa, "
            "gemma4, gemma4_unified)"
        )
    if not _checkpoint_has_mtp_weights(model_path):
        from ..oq import _resolve_mtplx_sidecar

        if _resolve_mtplx_sidecar(Path(model_path), cfg) is not None:
            # The dashboard keys the one-click import button off this
            # "MTPLX side-car" marker (models.js).
            return False, (
                "MTPLX side-car detected but not imported. Import it to "
                "merge the MTP head into the checkpoint index."
            )
        if is_qwen4_exp_model_type(model_type):
            return False, (
                "Qwen4-Exp Lightning MTP requires embedded mtp.* tensors; "
                "native nextn layers are not supported by its dedicated runtime."
            )
        return False, (
            "Config declares MTP layers but the weight files contain neither "
            "mtp.* tensors nor native nextn layers. Re-convert from HF with a "
            "converter that preserves MTP weights."
        )
    return True, ""


_ORIG_PAROQUANT_COMPAT = _paroquant_compat_for_model
_ORIG_DFLASH_COMPAT = _dflash_compat_for_model
_ORIG_MTP_COMPAT = _mtp_compat_for_model
_ORIG_MOE_OFFLOAD_COMPAT = moe_offload_compatibility
_ORIG_TRANSFORMERS_ENGINE_PROBLEM = transformers_engine_problem
_ORIG_TRANSFORMERS_ENGINE_NOTE = transformers_engine_note


def _inspect_model_compat(
    model_info: dict,
    external_engine: str | None,
    fp16_recast_gpu: bool,
) -> dict[str, Any]:
    """Compute per-model compatibility flags with config sharing and mtime caching."""
    from ..patches import moe_offload_compat as moe_offload_mod

    model_path = model_info.get("model_path") or ""
    moe_fn = moe_offload_mod.moe_offload_compatibility
    unpatched = (
        _paroquant_compat_for_model is _ORIG_PAROQUANT_COMPAT
        and _dflash_compat_for_model is _ORIG_DFLASH_COMPAT
        and _mtp_compat_for_model is _ORIG_MTP_COMPAT
        and moe_fn is _ORIG_MOE_OFFLOAD_COMPAT
        and _is_lazy_unpatched("checkpoint_has_bf16_leaves")
    )

    if unpatched:
        sig = _model_compat_signature(model_path)
        cache_key = (
            model_path,
            model_info.get("config_model_type"),
            model_info.get("engine_type"),
            external_engine,
            fp16_recast_gpu,
            sig,
        )
        with _MODEL_COMPAT_CACHE_LOCK:
            cached = _MODEL_COMPAT_CACHE.get(cache_key)
            if cached is not None:
                _MODEL_COMPAT_CACHE.move_to_end(cache_key)
                return cached

        parsed_config, config_error = _load_model_config_once(model_path)
        is_paroquant, paroquant_reason = _paroquant_compat_for_model(
            model_info, parsed_config=parsed_config
        )
        compat_ok, compat_reason = _dflash_compat_for_model(
            model_info,
            parsed_config=parsed_config,
            paroquant_compat=(is_paroquant, paroquant_reason),
        )
        mtp_compat_ok, mtp_compat_reason = _mtp_compat_for_model(
            model_info,
            external_engine=external_engine,
            parsed_config=parsed_config,
            config_error=config_error,
            paroquant_compat=(is_paroquant, paroquant_reason),
        )
        if parsed_config is not None:
            moe_offload_supported, _ = moe_fn(model_path, parsed_config=parsed_config)
        else:
            moe_offload_supported = False
        activation_fp16_supported = fp16_recast_gpu and _lazy_import(
            "checkpoint_has_bf16_leaves"
        )(model_path)
        is_oqh = isinstance(parsed_config, dict) and is_oqh_config(parsed_config)
        result = {
            "is_paroquant": is_paroquant,
            "paroquant_reason": paroquant_reason,
            "compat_ok": compat_ok,
            "compat_reason": compat_reason,
            "mtp_compat_ok": mtp_compat_ok,
            "mtp_compat_reason": mtp_compat_reason,
            "moe_offload_supported": moe_offload_supported,
            "activation_fp16_supported": activation_fp16_supported,
            "is_oqh": is_oqh,
            "parsed_config": parsed_config,
        }
        with _MODEL_COMPAT_CACHE_LOCK:
            _MODEL_COMPAT_CACHE[cache_key] = result
            _MODEL_COMPAT_CACHE.move_to_end(cache_key)
            while len(_MODEL_COMPAT_CACHE) > _MODEL_COMPAT_CACHE_MAXSIZE:
                _MODEL_COMPAT_CACHE.popitem(last=False)
        return result

    is_paroquant, paroquant_reason = _paroquant_compat_for_model(model_info)
    compat_ok, compat_reason = _dflash_compat_for_model(model_info)
    mtp_compat_ok, mtp_compat_reason = _mtp_compat_for_model(
        model_info, external_engine=external_engine
    )
    moe_offload_supported, _ = moe_fn(model_path)
    activation_fp16_supported = fp16_recast_gpu and _lazy_import(
        "checkpoint_has_bf16_leaves"
    )(model_path)
    is_oqh = is_oqh_checkpoint(model_path)
    return {
        "is_paroquant": is_paroquant,
        "paroquant_reason": paroquant_reason,
        "compat_ok": compat_ok,
        "compat_reason": compat_reason,
        "mtp_compat_ok": mtp_compat_ok,
        "mtp_compat_reason": mtp_compat_reason,
        "moe_offload_supported": moe_offload_supported,
        "activation_fp16_supported": activation_fp16_supported,
        "is_oqh": is_oqh,
    }


def _inspect_models_disk_batch(
    models_status: list[dict],
    all_settings: dict,
    engine_pool,
    residency_ceiling: int,
    fp16_recast_gpu: bool,
) -> list[dict[str, Any]]:
    """Run all per-model disk and compatibility checks off the event loop."""
    results: list[dict[str, Any]] = []
    for model_info in models_status:
        model_id = model_info["id"]
        settings = all_settings.get(model_id)
        compat = _inspect_model_compat(
            model_info,
            getattr(settings, "external_engine", None),
            fp16_recast_gpu,
        )
        external_engines = _external_engines_for_model(
            engine_pool,
            model_info,
            settings,
            parsed_config=compat.get("parsed_config"),
        )

        qwen4_ple_ssd_offload_supported = False
        qwen4_ple_ssd_offload_forced = False
        qwen4_resident_bytes = 0
        qwen4_mmap_bytes = 0
        if is_qwen4_exp_model_type(model_info.get("config_model_type")):
            from ..patches.mlx_vlm_qwen4_exp_compat.residency import (
                qwen4_exp_residency_estimate,
            )

            (
                qwen4_ple_ssd_offload_supported,
                qwen4_ple_ssd_offload_forced,
                qwen4_resident_bytes,
                qwen4_mmap_bytes,
            ) = _inspect_offload_residency(
                model_id,
                model_info.get("model_path", ""),
                engine_pool,
                settings,
                residency_ceiling,
                qwen4_exp_residency_estimate,
                "_qwen4_ple_offload_status",
                "Qwen4-Exp PLE",
            )

        hy4_engram_ssd_offload_supported = False
        if model_info.get("config_model_type") == "hy_v4_flash":
            from ..patches.hy_v4.engram_ssd import plan_engram_ssd

            try:
                plan_engram_ssd(model_info["model_path"])
                hy4_engram_ssd_offload_supported = True
            except (KeyError, OSError, TypeError, ValueError):
                logger.debug("Could not inspect Hy4 Engram tables for %s", model_id)

        deepseek_v41_engram_ssd_offload_supported = False
        deepseek_v41_engram_ssd_offload_forced = False
        v41_resident_bytes = 0
        v41_mmap_bytes = 0
        if (model_info.get("config_model_type") or "").replace(
            "-", "_"
        ).lower() == "deepseek_v41":
            from ..patches.deepseek_v41.residency import (
                deepseek_v41_residency_estimate,
            )

            (
                deepseek_v41_engram_ssd_offload_supported,
                deepseek_v41_engram_ssd_offload_forced,
                v41_resident_bytes,
                v41_mmap_bytes,
            ) = _inspect_offload_residency(
                model_id,
                model_info.get("model_path", ""),
                engine_pool,
                settings,
                residency_ceiling,
                deepseek_v41_residency_estimate,
                "_deepseek_v41_engram_offload_status",
                "DeepSeek V4.1 Engram",
            )

        prefill_helper_supported = (
            stage_adapter_for(
                model_info.get("config_model_type"),
                model_info.get("engine_type"),
                model_info.get("model_path"),
            )
            is not None
        )
        results.append(
            {
                **compat,
                "external_engines": external_engines,
                "qwen4_ple_ssd_offload_supported": qwen4_ple_ssd_offload_supported,
                "qwen4_ple_ssd_offload_forced": qwen4_ple_ssd_offload_forced,
                "qwen4_resident_bytes": qwen4_resident_bytes,
                "qwen4_mmap_bytes": qwen4_mmap_bytes,
                "hy4_engram_ssd_offload_supported": hy4_engram_ssd_offload_supported,
                "deepseek_v41_engram_ssd_offload_supported": (
                    deepseek_v41_engram_ssd_offload_supported
                ),
                "deepseek_v41_engram_ssd_offload_forced": (
                    deepseek_v41_engram_ssd_offload_forced
                ),
                "v41_resident_bytes": v41_resident_bytes,
                "v41_mmap_bytes": v41_mmap_bytes,
                "prefill_helper_supported": prefill_helper_supported,
            }
        )
    return results


def _apply_log_level_runtime(level: str) -> None:
    """Apply log level change at runtime to all oMLX loggers and handlers."""
    level_name = level.upper()
    log_level = (
        5 if level_name == "TRACE" else getattr(logging, level_name, logging.INFO)
    )

    # Update root logger level and all its handlers
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    for handler in root_logger.handlers:
        if is_console_handler(handler):
            handler.setLevel(console_log_level(log_level))
        else:
            handler.setLevel(log_level)

    # Update omlx-related loggers
    omlx_loggers = [
        "omlx",
        "omlx.scheduler",
        "omlx.paged_ssd_cache",
        "omlx.memory_monitor",
        "omlx.paged_cache",
        "omlx.prefix_cache",
        "omlx.engine_pool",
        "omlx.model_discovery",
        "omlx.engine_core",
        "omlx.engine",
        "omlx.server",
        "omlx.admin",
    ]

    for logger_name in omlx_loggers:
        logging.getLogger(logger_name).setLevel(log_level)

    # Also update uvicorn logger
    logging.getLogger("uvicorn").setLevel(log_level)
    logging.getLogger("uvicorn.access").setLevel(log_level)


async def _apply_model_dirs_runtime(
    model_dirs: list[str], *, writable: bool = True
) -> tuple[bool, str, InitialSettingsResult]:
    """
    Apply model directories change at runtime by re-scanning models.

    This will:
    1. Validate all directories
    2. Unload all currently loaded models
    3. Clear the entries dictionary
    4. Re-discover models from the new directories
    """
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized", InitialSettingsResult([], [])

    if not model_dirs:
        return (
            False,
            "At least one model directory is required",
            InitialSettingsResult([], []),
        )

    primary_path = resolve_model_dir(model_dirs[0])
    dir_error = (
        model_directory_write_error(primary_path, create=True)
        if writable or not os.path.exists(primary_path)
        else model_directory_access_error(primary_path)
    )
    if dir_error is not None:
        return False, dir_error, InitialSettingsResult([], [])

    active_model_dirs = [str(primary_path)]
    for model_dir in model_dirs[1:]:
        model_path = resolve_model_dir(model_dir)
        access_error = model_directory_access_error(model_path)
        if access_error is not None:
            logger.warning(
                "Skipping inaccessible model directory during runtime reload: %s",
                access_error,
            )
            continue
        active_model_dirs.append(str(model_path))

    pool = getattr(_server_state, "engine_pool", None)

    # Get pinned models from settings_manager
    pinned_models = []
    if _server_state.settings_manager is not None:
        pinned_models = _server_state.settings_manager.get_pinned_model_ids()

    # Unload all loaded models
    loaded_models = pool.get_loaded_model_ids()
    for model_id in loaded_models:
        try:
            await pool._unload_engine(model_id)
        except Exception as e:
            logger.warning(f"Error unloading {model_id}: {e}")

    # Clear entries
    pool._entries.clear()
    pool._current_model_memory = 0

    # Update downloader model directories
    global _hf_downloader, _ms_downloader, _oq_manager, _hf_uploader
    primary_dir = str(primary_path)
    if _hf_downloader is not None:
        _hf_downloader.update_model_dir(primary_dir)
    if _ms_downloader is not None:
        _ms_downloader.update_model_dir(primary_dir)

    # Update components that scan all model directories
    if _oq_manager is not None:
        _oq_manager.update_model_dirs(active_model_dirs)
    if _hf_uploader is not None:
        _hf_uploader.update_model_dirs(active_model_dirs)

    # Re-discover models from new directories
    settings_result = InitialSettingsResult([], [])
    if pool is None:
        return False, "Engine pool not initialized", settings_result
    try:
        pool.discover_models(active_model_dirs, pinned_models)
        if _server_state.settings_manager is not None:
            settings_result = pool.apply_settings_overrides(
                _server_state.settings_manager
            )
    except Exception as e:
        return False, f"Failed to discover models: {e}", settings_result

    dir_count = len(active_model_dirs)
    return (
        True,
        f"Re-discovered {pool.model_count} models "
        f"from {dir_count} director{'ies' if dir_count > 1 else 'y'}",
        settings_result,
    )


async def _reload_models() -> tuple[bool, str, InitialSettingsResult]:
    """
    Reload models: re-read model_settings.json, re-scan dirs, re-apply overrides,
    and preload pinned models.

    This does NOT re-read settings.json (global settings). It only refreshes
    the model inventory and per-model settings.
    """
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized", InitialSettingsResult([], [])

    global_settings = _get_global_settings()
    if global_settings is None:
        return False, "Global settings not initialized", InitialSettingsResult([], [])

    # Re-read model_settings.json from disk
    settings_manager = _get_settings_manager()
    if settings_manager is not None:
        settings_manager._load()

    # Get current effective model dirs from global settings
    model_dirs = [str(d) for d in global_settings.get_effective_model_dirs()]

    # Unload all, re-discover, re-apply overrides
    success, msg, settings_result = await _apply_model_dirs_runtime(
        model_dirs, writable=False
    )
    if not success:
        return False, msg, settings_result

    # Preload pinned models
    pool = getattr(_server_state, "engine_pool", None)
    if pool is not None:
        await pool.preload_pinned_models()

    return True, msg, settings_result


async def _apply_memory_guard_tier_runtime(
    tier: str | None = None,
    custom_ceiling_gb: float | None = None,
) -> tuple[bool, str]:
    """
    Apply memory_guard_tier (and optionally custom ceiling) at runtime.

    Pushes both values into the running ProcessMemoryEnforcer, which
    recomputes static + dynamic ceilings on its next propagation tick.
    `tier` and `custom_ceiling_gb` can be passed together (Custom tier
    save) or independently.

    Returns:
        Tuple of (success, message)
    """
    from ..server import _server_state
    from ..settings import VALID_MEMORY_GUARD_TIERS

    enforcer = _server_state.process_memory_enforcer
    if enforcer is None:
        return False, "Process memory enforcer not initialized"

    changes = []
    if tier is not None:
        value = tier.strip().lower()
        if value not in VALID_MEMORY_GUARD_TIERS:
            return False, (
                f"Invalid memory_guard_tier: '{tier}' "
                f"(must be one of {sorted(VALID_MEMORY_GUARD_TIERS)})"
            )
        old_tier = enforcer.memory_guard_tier
        enforcer.memory_guard_tier = value
        changes.append(f"tier: {old_tier} -> {value}")
    if custom_ceiling_gb is not None:
        new_bytes = max(0, int(float(custom_ceiling_gb) * 1024**3))
        enforcer.memory_guard_custom_ceiling_bytes = new_bytes
        changes.append(f"custom_ceiling: {custom_ceiling_gb} GB")
    if not changes:
        return True, "(no change)"
    return True, "Memory guard updated — " + ", ".join(changes)


async def _apply_cache_settings_runtime(
    enabled: bool | None,
    global_settings,
    hot_cache_max_size: str | None = None,
) -> tuple[bool, str]:
    """
    Apply cache settings at runtime.

    Updates the scheduler_config and unloads all models so they
    will use the new cache settings when reloaded.

    Returns:
        Tuple of (success, message)
    """
    from ..config import parse_size
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized"

    pool = getattr(_server_state, "engine_pool", None)

    # These settings all affect objects constructed with each scheduler. Keep
    # the pool template synchronized before unloading existing engines.
    pool._scheduler_config.hot_cache_only = global_settings.cache.hot_cache_only
    pool._scheduler_config.hot_cache_write_through = (
        global_settings.cache.hot_cache_write_through
    )
    pool._scheduler_config.gdn_ssd_split_enabled = (
        global_settings.cache.get_gdn_ssd_split_enabled()
    )
    pool._scheduler_config.gdn_ssd_pending_max_bytes = parse_size(
        global_settings.cache.gdn_ssd_pending_max_size
    )
    pool._scheduler_config.gdn_sidecar_state_dtype = (
        global_settings.cache.gdn_sidecar_state_dtype
    )
    pool._scheduler_config.initial_cache_blocks = (
        global_settings.cache.initial_cache_blocks
    )

    # Update scheduler config based on cache settings
    if (
        enabled is False
        or (enabled is None and not global_settings.cache.enabled)
        or global_settings.cache.is_ssd_cache_dir_unavailable()
    ):
        pool._scheduler_config.paged_ssd_cache_dir = None
        pool._scheduler_config.paged_ssd_cache_max_size = 0
    else:
        # global_settings already holds the requested dir and size.
        cache_cfg = global_settings.cache
        pool._scheduler_config.paged_ssd_cache_dir = str(
            cache_cfg.get_ssd_cache_dir(global_settings.base_path)
        )
        pool._scheduler_config.paged_ssd_cache_max_size = (
            cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        )
        pool._scheduler_config.paged_ssd_cache_auto_size = (
            cache_cfg.ssd_cache_max_size.lower() == "auto"
        )

    # Apply hot cache max size
    if hot_cache_max_size is not None:
        hot_bytes = _parse_hot_cache_max_size(hot_cache_max_size)
        old_hot = pool._scheduler_config.hot_cache_max_size
        pool._scheduler_config.hot_cache_max_size = hot_bytes
        if hot_bytes != old_hot:
            old_str = "Off" if old_hot == 0 else format_bytes(old_hot)
            new_str = "Off" if hot_bytes == 0 else format_bytes(hot_bytes)
            logger.info(f"Hot cache max size changed: {old_str} -> {new_str}")
    elif global_settings.cache.hot_cache_max_size:
        pool._scheduler_config.hot_cache_max_size = (
            global_settings.cache.get_hot_cache_max_size_bytes()
        )
    if hasattr(pool, "configure_hot_cache_budget"):
        pool.configure_hot_cache_budget()

    # Unload all loaded models so they use new config when reloaded
    loaded_models = pool.get_loaded_model_ids()
    for model_id in loaded_models:
        try:
            await pool._unload_engine(model_id)
        except Exception as e:
            logger.warning(f"Error unloading {model_id}: {e}")

    return True, f"Cache settings updated. Unloaded {len(loaded_models)} models."


def _apply_sampling_settings_runtime(
    max_context_window: int | None,
    max_context_window_policy: int | None,
    max_context_window_policy_set: bool,
    max_tokens: int | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    repetition_penalty: float | None = None,
) -> tuple[bool, str]:
    """
    Apply sampling default settings at runtime.

    Updates _server_state.sampling which is used for all new API requests.

    Returns:
        Tuple of (success, message)
    """
    from ..server import _server_state

    changes = []
    updates = (
        ("max_context_window", max_context_window, max_context_window is not None),
        (
            "max_context_window_policy",
            max_context_window_policy,
            max_context_window_policy_set,
        ),
        ("max_tokens", max_tokens, max_tokens is not None),
        ("temperature", temperature, temperature is not None),
        ("top_p", top_p, top_p is not None),
        ("top_k", top_k, top_k is not None),
        ("repetition_penalty", repetition_penalty, repetition_penalty is not None),
    )
    for attr, val, should_apply in updates:
        if should_apply:
            setattr(_server_state.sampling, attr, val)
            changes.append(f"{attr}={val}")

    if changes:
        return True, f"Sampling defaults updated: {', '.join(changes)}"
    return True, "No sampling changes"


# =============================================================================
# Router
# =============================================================================

router = APIRouter(prefix="/admin", tags=["admin"])


# =============================================================================
# State Getters (set by server.py)
# =============================================================================

_get_server_state = None
_get_engine_pool = None
_get_settings_manager = None
_get_global_settings = None
_hf_downloader = None
_ms_downloader = None
_oq_manager = None
_hf_uploader = None
_chat_store = None
_chat_store_lock = threading.Lock()

# One save at a time: _save_data writes through a pid-named temp file.
_settings_save_lock = asyncio.Lock()


async def _save_global_settings_async(global_settings) -> None:
    """Persist global settings off the event loop, serialized."""
    async with _settings_save_lock:
        await asyncio.to_thread(global_settings.save)


def set_admin_getters(
    state_getter,
    pool_getter,
    settings_manager_getter,
    global_settings_getter,
):
    """
    Set the getter functions for accessing server state.

    This function must be called during server initialization to provide
    access to the server state objects.

    Args:
        state_getter: Function that returns the ServerState instance.
        pool_getter: Function that returns the EnginePool instance.
        settings_manager_getter: Function that returns the ModelSettingsManager.
        global_settings_getter: Function that returns the GlobalSettings.
    """
    global _get_server_state, _get_engine_pool, _get_settings_manager, _get_global_settings
    _get_server_state = state_getter
    _get_engine_pool = pool_getter
    _get_settings_manager = settings_manager_getter
    _get_global_settings = global_settings_getter


def _sync_downloader_peers() -> None:
    peers = [dl for dl in (_hf_downloader, _ms_downloader) if dl is not None]
    for dl in peers:
        setter = getattr(dl, "set_peer_downloaders", None)
        if callable(setter):
            setter(peers)


def set_hf_downloader(downloader):
    """Set the HFDownloader instance for admin routes.

    Args:
        downloader: HFDownloader instance created during server initialization.
    """
    global _hf_downloader
    _hf_downloader = downloader
    _sync_downloader_peers()


def set_ms_downloader(downloader):
    """Set the MSDownloader instance for admin routes.

    Args:
        downloader: MSDownloader instance created during server initialization.
    """
    global _ms_downloader
    _ms_downloader = downloader
    _sync_downloader_peers()


def set_oq_manager(manager):
    """Set the OQManager instance for admin routes.

    Args:
        manager: OQManager instance created during server initialization.
    """
    global _oq_manager
    _oq_manager = manager


def set_hf_uploader(uploader):
    """Set the HFUploader instance for admin routes.

    Args:
        uploader: HFUploader instance created during server initialization.
    """
    global _hf_uploader
    _hf_uploader = uploader


def set_chat_store(store):
    """Set or reset the ChatStore instance used by admin chat routes."""
    global _chat_store
    with _chat_store_lock:
        _chat_store = store


def _get_chat_store():
    """Return the lazily initialized ChatStore backed by the server base path."""
    global _chat_store
    with _chat_store_lock:
        if _chat_store is None:
            from ..chat_store import ChatStore
            from ..settings import resolve_default_base_path

            global_settings = _get_global_settings() if _get_global_settings else None
            base_path = (
                global_settings.base_path
                if global_settings is not None
                and getattr(global_settings, "base_path", None)
                else resolve_default_base_path()
            )
            _chat_store = ChatStore(base_path)
        return _chat_store


def _chat_attachment_limits() -> tuple[int, int, int]:
    """Return ``(max_image_bytes, max_document_bytes, max_documents_per_message)``."""
    global_settings = _get_global_settings() if _get_global_settings else None
    if global_settings is not None:
        max_image_bytes = global_settings.server.max_image_upload_bytes()
        max_doc_bytes = (
            int(global_settings.integrations.markitdown_max_file_size_mb) * 1024 * 1024
        )
        max_docs_per_msg = int(
            global_settings.integrations.markitdown_max_files_per_request
        )
        return max_image_bytes, max_doc_bytes, max_docs_per_msg
    return 50 * 1024 * 1024, 25 * 1024 * 1024, 5


# =============================================================================
# Helper Functions
# =============================================================================


def _active_bind_host(global_settings) -> str:
    """Return the bind address in use until the next server restart."""

    server_state = _get_server_state() if _get_server_state is not None else None
    active_host = (
        getattr(server_state, "bind_host", None)
        if getattr(server_state, "global_settings", None) is global_settings
        else None
    )
    return active_host or global_settings.server.host


def is_admin_request(request: Request) -> bool:
    """Return whether a browser request can open admin pages without login."""
    if verify_session(request):
        return True
    global_settings = _get_global_settings()
    return bool(
        global_settings is not None
        and global_settings.auth.skip_api_key_verification
        and is_loopback_bind(_active_bind_host(global_settings))
        and is_local_origin(request)
    )


def can_setup_keyless_local(request: Request) -> bool:
    """Return whether initial loopback-only keyless setup is allowed for this request."""
    global_settings = _get_global_settings() if _get_global_settings else None
    if global_settings is None or global_settings.auth.api_key:
        return False
    peer_host = getattr(getattr(request, "client", None), "host", None)
    return bool(
        is_loopback_bind(_active_bind_host(global_settings))
        and isinstance(peer_host, str)
        and is_loopback_bind_host(peer_host)
        and is_local_origin(request)
    )


def configured_api_key() -> str | None:
    """Return the main API key, or None when none is configured."""
    global_settings = _get_global_settings()
    return global_settings.auth.api_key if global_settings else None


def configured_ui_language() -> str:
    """Return the dashboard language, or English when settings are unavailable."""
    try:
        settings = _get_global_settings() if _get_global_settings else None
        if settings and settings.ui.language in SUPPORTED_UI_LANGUAGES:
            return settings.ui.language
    except Exception:
        pass
    return "en"


def configured_custom_theme() -> dict[str, dict[str, str]] | None:
    """Return the saved web UI color overrides, or None for the stock colors."""
    try:
        settings = _get_global_settings() if _get_global_settings else None
        if settings:
            return settings.ui.custom_theme
    except Exception:
        pass
    return None


def format_size(size_bytes: int) -> str:
    """
    Format a byte size as a human-readable string.

    Args:
        size_bytes: Size in bytes.

    Returns:
        Human-readable string (e.g., "1.5 GB").
    """
    return format_bytes(size_bytes, max_unit="TB", unit_decimals={"KB": 1, "MB": 1})


def get_ssd_disk_info(cache_dir: str) -> dict:
    """
    Get disk information for the SSD cache directory.

    Returns:
        Dictionary with total_bytes, total_formatted.
    """
    try:
        check_path = Path(cache_dir).expanduser().resolve()
        while not check_path.exists() and check_path.parent != check_path:
            check_path = check_path.parent
        stat = shutil.disk_usage(check_path)
        return {
            "total_bytes": stat.total,
            "total_formatted": format_size(stat.total),
        }
    except Exception as e:
        logger.warning(f"Failed to get disk info for {cache_dir}: {e}")
        return {
            "total_bytes": 0,
            "total_formatted": "Unknown",
        }


def get_system_memory_info() -> dict:
    """
    Get system memory information.

    Returns:
        Dictionary with total_bytes, total_formatted, auto_limit_bytes,
        and auto_limit_formatted (80% of total).
    """
    try:
        from ..utils import psutil_compat

        total_bytes = int(psutil_compat.get_total_memory())
    except Exception:
        total_bytes = 0

    auto_limit_bytes = int(total_bytes * 0.8)

    # Live values so the admin UI can preview the actual hard ceiling for any
    # tier (static_ceiling + dynamic_ceiling depend on these). Read on each
    # call — never cached.
    try:
        from ..utils import psutil_compat

        available_bytes = int(psutil_compat.virtual_memory().available)
    except Exception:
        available_bytes = 0
    try:
        from ..utils.proc_memory import get_phys_footprint

        omlx_phys_footprint_bytes = int(get_phys_footprint())
    except Exception:
        omlx_phys_footprint_bytes = 0

    # Effective Metal cap = sysctl iogpu.wired_limit_mb when set, else
    # Apple's max_recommended_working_set_size (~75% of RAM). The admin UI
    # compares this against the value oMLX wanted at start (static
    # ceiling) and warns when the cap is below the request.
    try:
        from ..process_memory_enforcer import get_effective_metal_cap_bytes

        iogpu_wired_limit_bytes = int(get_effective_metal_cap_bytes())
    except Exception:
        iogpu_wired_limit_bytes = 0
    omlx_wired_limit_request_bytes = 0
    try:
        from ..server import _server_state

        enforcer = getattr(_server_state, "process_memory_enforcer", None)
        if enforcer is not None:
            omlx_wired_limit_request_bytes = int(
                getattr(enforcer, "_metal_wired_limit_request", 0) or 0
            )
    except Exception:
        pass

    # Live macOS vm_stat layers so the admin dashboard can preview the
    # tier-aware ceiling (free + inactive + active * ratio). Zero on
    # non-macOS / call failure — JS falls back to available_bytes.
    free_memory_bytes = 0
    inactive_memory_bytes = 0
    active_memory_bytes = 0
    try:
        from ..utils import psutil_compat

        vm = psutil_compat.get_macos_vm_stats()
        if vm is not None:
            free_memory_bytes = int(vm.get("free", 0))
            inactive_memory_bytes = int(vm.get("inactive", 0))
            active_memory_bytes = int(vm.get("active", 0))
    except Exception:
        pass

    try:
        from ..process_memory_enforcer import preview_tier_ceilings

        memory_guard_preview = preview_tier_ceilings()
    except Exception:
        memory_guard_preview = {}

    return {
        "total_bytes": total_bytes,
        "total_formatted": format_size(total_bytes),
        "auto_limit_bytes": auto_limit_bytes,
        "auto_limit_formatted": format_size(auto_limit_bytes),
        "available_bytes": available_bytes,
        "omlx_phys_footprint_bytes": omlx_phys_footprint_bytes,
        "iogpu_wired_limit_bytes": iogpu_wired_limit_bytes,
        "omlx_wired_limit_request_bytes": omlx_wired_limit_request_bytes,
        "free_memory_bytes": free_memory_bytes,
        "inactive_memory_bytes": inactive_memory_bytes,
        "active_memory_bytes": active_memory_bytes,
        "memory_guard_preview": memory_guard_preview,
    }


# =============================================================================
# Authentication API Routes
# =============================================================================


@router.post("/api/login")
async def login(request: LoginRequest, response: Response, http_request: Request):
    """
    Authenticate with API key and create session.

    Requires an API key to be configured on the server. If no API key
    is configured, returns 400 directing the user to set one up first.

    Args:
        request: LoginRequest containing the API key.
        response: FastAPI response object for setting cookies.
        http_request: Incoming request, used for the client's key budget.

    Returns:
        JSON response with success status.

    Raises:
        HTTPException: 400 if no API key configured, 401 if invalid,
            403 if cross-origin, 429 while the client is locked out.
    """
    verify_same_origin_request(http_request)

    global_settings = _get_global_settings()
    server_api_key = global_settings.auth.api_key if global_settings else None

    # Reject login if no API key is configured (must use setup first)
    if not server_api_key:
        raise HTTPException(
            status_code=400,
            detail="No API key configured. Please set up an API key first.",
        )

    # Main key only — sub keys must not grant admin login
    if not check_api_key(
        http_request, lambda: verify_api_key(request.api_key, server_api_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
        )

    # Create session token and set cookie
    token = create_session_token(remember=request.remember, api_key=server_api_key)
    cookie_max_age = REMEMBER_ME_MAX_AGE if request.remember else SESSION_MAX_AGE
    set_session_cookie(response, token, http_request, max_age=cookie_max_age)

    return {"success": True}


@router.post("/api/setup-api-key")
async def setup_api_key(
    request: SetupApiKeyRequest,
    response: Response,
    http_request: Request,
):
    """
    Set up the initial API key when none is configured.

    This endpoint is only available when no API key is currently set.
    After successful setup, a session is created so the user is
    immediately logged in.

    Args:
        request: SetupApiKeyRequest with api_key and api_key_confirm.
        response: FastAPI response object for setting cookies.
        http_request: Incoming request used to verify the peer address.

    Returns:
        JSON response with success status.

    Raises:
        HTTPException: 400 if key already configured, validation fails,
                      or keys don't match.
    """
    from ..server import _server_state

    verify_same_origin_request(http_request)

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    peer_host = getattr(getattr(http_request, "client", None), "host", None)
    if (
        not is_loopback_bind(_active_bind_host(global_settings))
        or not is_loopback_bind_host(peer_host)
        or not is_local_origin(http_request)
    ):
        raise HTTPException(
            status_code=403,
            detail="Initial API key setup is only available over loopback.",
        )

    if global_settings and global_settings.auth.api_key:
        raise HTTPException(
            status_code=400,
            detail="API key is already configured. Use settings to change it.",
        )

    if request.api_key != request.api_key_confirm:
        raise HTTPException(status_code=400, detail="API keys do not match")

    is_valid, error_msg = validate_api_key(request.api_key)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    global_settings.auth.api_key = request.api_key
    _server_state.api_key = request.api_key

    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save settings: {e}")

    logger.info("API key configured via initial setup")

    token = create_session_token(api_key=request.api_key)
    set_session_cookie(response, token, http_request)

    return {"success": True, "message": "API key configured successfully"}


@router.post("/api/setup-keyless-local")
async def setup_keyless_local(http_request: Request):
    """Enable loopback-only keyless access during initial setup."""
    verify_same_origin_request(http_request)
    global_settings = _get_global_settings() if _get_global_settings else None
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    if global_settings.auth.api_key:
        raise HTTPException(
            status_code=400,
            detail="API key is already configured. Use settings to change it.",
        )

    if not can_setup_keyless_local(http_request):
        raise HTTPException(
            status_code=403,
            detail="Keyless local setup is only available over loopback.",
        )

    previous_skip = global_settings.auth.skip_api_key_verification
    global_settings.auth.skip_api_key_verification = True

    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        global_settings.auth.skip_api_key_verification = previous_skip
        raise HTTPException(
            status_code=500, detail=f"Failed to save settings: {e}"
        ) from e

    logger.info("Loopback keyless access enabled via initial setup")
    return {"success": True, "message": "Keyless local access enabled"}


@router.post("/api/auth/api-key")
async def reveal_api_key(is_admin: AdminDep):
    """Return the main API key for an explicit copy or reveal action."""
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return {"api_key": global_settings.auth.api_key or ""}


@router.post("/api/logout")
async def logout(response: Response, http_request: Request):
    """
    Clear session cookie and logout.

    Args:
        response: FastAPI response object for clearing cookies.
        http_request: Incoming request used to match cookie security flags.

    Returns:
        JSON response with success status.
    """
    verify_same_origin_request(http_request)
    clear_session_cookie(response, http_request)
    return {"success": True}


@router.post("/api/auto-login-code")
async def create_auto_login_handoff_code(http_request: Request):
    """Issue a short-lived, single-use auto-login code for local desktop apps.

    Authenticated with the main admin API key via Authorization: Bearer or
    X-API-Key.
    """
    global_settings = _get_global_settings() if callable(_get_global_settings) else None
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    if not is_local_origin(http_request):
        raise HTTPException(
            status_code=403,
            detail="Auto-login code generation is only available from this server.",
        )

    server_api_key = global_settings.auth.api_key
    if not server_api_key:
        raise HTTPException(
            status_code=400,
            detail="No API key configured. Please set up an API key first.",
        )

    provided_key = _bearer_token(http_request)
    if provided_key is None:
        raw_header_key = http_request.headers.get("x-api-key")
        provided_key = (
            raw_header_key.strip() if isinstance(raw_header_key, str) else None
        )

    if not provided_key or not check_api_key(
        http_request, lambda: verify_api_key(provided_key, server_api_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    code = create_auto_login_code()
    return JSONResponse(
        {"code": code, "expires_in": AUTO_LOGIN_CODE_TTL_SECONDS},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/auto-login")
async def auto_login(
    http_request: Request, code: str = "", redirect: str = "/admin/dashboard"
):
    """
    Auto-login using a single-use handoff code and redirect to the target admin page.

    Used by the macOS menubar app to open admin pages with automatic
    authentication without placing the main API key in URL query strings.

    Args:
        http_request: Incoming request used for query inspection and cookie flags.
        code: Short-lived, single-use code minted via POST /admin/api/auto-login-code.
        redirect: The path to redirect to after login. Must start with /admin.

    Returns:
        HTTP 302 redirect with session cookie set on valid code redemption.
    """
    if not web_ui_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if not redirect.startswith("/admin"):
        raise HTTPException(status_code=400, detail="Invalid redirect path")

    query_params = getattr(http_request, "query_params", {})
    if "key" in query_params:
        return RedirectResponse(url="/admin", status_code=302)

    global_settings = _get_global_settings()
    server_api_key = global_settings.auth.api_key if global_settings else None
    if not server_api_key or not code or not consume_auto_login_code(code):
        return RedirectResponse(url="/admin", status_code=302)

    token = create_session_token(api_key=server_api_key)
    response = RedirectResponse(url=redirect, status_code=302)
    set_session_cookie(response, token, http_request)
    return response


# =============================================================================
# Sub Key Management Routes
# =============================================================================


@router.post("/api/sub-keys")
async def create_sub_key(request: CreateSubKeyRequest, is_admin: AdminDep):
    """Create a new sub API key.

    Sub keys can only be used for API authentication, not admin login.

    Args:
        request: CreateSubKeyRequest with key and optional name.

    Returns:
        JSON with the created sub key entry.

    Raises:
        HTTPException: 400 if validation fails or key already exists.
    """
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Validate key format
    is_valid, error_msg = validate_api_key(request.key)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    # Check for duplicate (against main key and existing sub keys)
    if global_settings.auth.api_key and compare_keys(
        request.key, global_settings.auth.api_key
    ):
        raise HTTPException(
            status_code=400, detail="Sub key cannot be the same as the main key"
        )

    for sk in global_settings.auth.sub_keys:
        if sk.key and compare_keys(request.key, sk.key):
            raise HTTPException(status_code=400, detail="This key already exists")

    entry = SubKeyEntry(
        key=request.key,
        name=request.name or "",
        created_at=datetime.now(UTC).isoformat(),
    )
    global_settings.auth.sub_keys.append(entry)

    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        # Rollback
        global_settings.auth.sub_keys.pop()
        raise HTTPException(status_code=500, detail=f"Failed to save settings: {e}")

    logger.info(f"Sub key created: {request.name or '(unnamed)'}")
    return {"success": True, "sub_key": entry.to_dict()}


@router.delete("/api/sub-keys")
async def delete_sub_key(request: DeleteSubKeyRequest, is_admin: AdminDep):
    """Delete a sub API key.

    Args:
        request: DeleteSubKeyRequest with the key to delete.

    Returns:
        JSON with success status.

    Raises:
        HTTPException: 404 if key not found.
    """
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Find and remove the key
    for i, sk in enumerate(global_settings.auth.sub_keys):
        if sk.key and compare_keys(request.key, sk.key):
            removed = global_settings.auth.sub_keys.pop(i)
            try:
                await _save_global_settings_async(global_settings)
            except Exception as e:
                global_settings.auth.sub_keys.insert(i, removed)
                raise HTTPException(
                    status_code=500, detail=f"Failed to save settings: {e}"
                )
            logger.info(f"Sub key deleted: {sk.name or '(unnamed)'}")
            return {"success": True}

    raise HTTPException(status_code=404, detail="Sub key not found")


# =============================================================================
# Grammar API Routes
# =============================================================================


_SUPPORTED_MODELS_DOC_RE = re.compile(
    r"Supported models:\s*\n((?:\s*-\s*\S.*\n?)+)",
)


def _models_from_docstring(fn) -> list[str]:
    """Extract the ``Supported models:`` bullet list from an xgrammar 0.1.34+
    structural-tag function's docstring. Returns ``[]`` if the section is
    absent or unparseable."""
    doc = inspect.getdoc(fn) or ""
    match = _SUPPORTED_MODELS_DOC_RE.search(doc)
    if not match:
        return []
    return [
        line.strip().lstrip("-").strip()
        for line in match.group(1).splitlines()
        if line.strip().startswith("-")
    ]


def _grammar_parser_options() -> list[dict] | None:
    """Return available reasoning parser names from xgrammar.

    Supports both API generations:

    - **xgrammar 0.1.34+** exposes a per-model registry at
      ``xgrammar.builtin_structural_tag._structural_tag_registry``; supported
      model names are pulled from each function's docstring.
    - **xgrammar 0.1.32–0.1.33** exposes the now-removed helper
      ``get_builtin_structural_tag_supported_models()``.

    Returns ``None`` if xgrammar is missing, fails to load (e.g. broken native
    binding on macOS arm64), or has neither API available.
    """
    # Install the torch stub BEFORE any xgrammar import. If this lives
    # inside the first try-block, a failure on the 0.1.34+ path can leave
    # the fallback try-block importing xgrammar without the stub, which
    # is guaranteed ImportError on stub-only (DMG) deployments.
    try:
        from omlx._torch_stub import install as _install_torch_stub

        _install_torch_stub()
    except Exception as e:  # pragma: no cover — defensive
        logger.debug("torch stub install failed: %s", e)

    # Prefer the 0.1.34+ registry so newer parsers (qwen3_6, gemma4,
    # deepseek_v4, ...) are exposed.
    try:
        from xgrammar.builtin_structural_tag import _structural_tag_registry

        return [
            {"value": style, "label": style, "models": _models_from_docstring(fn)}
            for style, fn in _structural_tag_registry.items()
        ]
    except Exception as e:
        logger.debug("xgrammar 0.1.34+ registry unavailable: %s", e)

    # Fall back to the pre-0.1.34 helper.
    try:
        from xgrammar import get_builtin_structural_tag_supported_models

        supported = get_builtin_structural_tag_supported_models()
        return [
            {"value": style, "label": style, "models": models}
            for style, models in supported.items()
        ]
    except Exception as e:
        logger.warning("xgrammar parser discovery unavailable: %s", e)
        return None


@router.get("/api/grammar/parsers")
async def list_grammar_parsers(is_admin: AdminDep):
    return _grammar_parser_options() or []


# =============================================================================
# Models API Routes
# =============================================================================


# Families whose thinking switch is rendered by oMLX code instead of the
# checkpoint chat template (prefix match on model_type).
_OMLX_THINKING_TOGGLE_TYPES = ("deepseek_v4", "minimax_m3")


def reasoning_levels(model_info: dict) -> list[str]:
    """Return the chat reasoning slider stops, or [] when the model has none."""
    model_type = (model_info.get("config_model_type") or "").lower().replace("-", "_")
    if model_type == "qwen4_moe":
        return ["off", "low", "high", "xhigh"]
    if model_type in ("mistral_large5", "nemochonk"):
        return ["low", "high", "max"]
    # K2 Horizon always thinks, so it has no "off" stop.
    forced = model_type == "k2_horizon"
    toggle = model_info.get("thinking_default") is not None or model_type.startswith(
        _OMLX_THINKING_TOGGLE_TYPES
    )
    if model_type == "k2_horizon":
        efforts = list(REASONING_EFFORTS)
    elif model_type.startswith("deepseek_v41"):
        efforts = list(REASONING_EFFORT_MAPPINGS)
    elif model_type.startswith("deepseek_v4"):
        efforts = list(_lazy_import("REASONING_EFFORT_PROMPTS"))
    elif model_type == "gpt_oss":
        # Harmony folds every level above "high" into "high".
        efforts = ["low", "medium", "high"]
    else:
        efforts = model_info.get("reasoning_efforts")
        if efforts is not None and not efforts:
            efforts = list(REASONING_EFFORT_LEVELS)
    levels = ["off"] if toggle and not forced else []
    if efforts:
        levels += efforts
    elif toggle:
        levels.append("on")
    return levels


def _prefill_helper_status(model_id: str) -> dict | None:
    engine_pool = _get_engine_pool()
    entry = engine_pool.get_entry(model_id) if engine_pool is not None else None
    return prefill_helper_status(entry) if entry is not None else None


def _model_options(model_info: dict, settings, *, is_oqh: bool | None = None) -> dict:
    """Describe model controls once for the web and native settings clients."""
    model_type = (model_info.get("config_model_type") or "").lower().replace("-", "_")
    is_k2 = model_type == "k2_horizon"
    thinking_modes = (
        ["auto", "on_limit"] if is_k2 else ["auto", "on_unlimit", "on_limit", "off"]
    )
    oqh = (
        is_oqh
        if is_oqh is not None
        else is_oqh_checkpoint(model_info.get("model_path") or "")
    )
    ane_backend = (
        None if model_info.get("is_helper") or oqh else ane_prefill_backend(model_type)
    )
    return {
        "thinking_forced": is_k2,
        "thinking_modes": thinking_modes,
        "reasoning_effort_options": list(
            REASONING_EFFORTS if is_k2 else REASONING_EFFORT_LEVELS
        ),
        "reasoning_effort_default": "high" if is_k2 else "low",
        "reasoning_effort_custom": not is_k2,
        "reasoning_levels": reasoning_levels(model_info),
        "ane_prefill_backend": ane_backend,
        "ane_prefill_default_fraction": ane_prefill_fraction(None, model_type),
        "ane_prefill_mlp_fractions": [1 / 3, 0.5] if ane_backend == "k2" else [],
        "ane_prefill_shared_fractions": [0, 1 / 3, 1] if ane_backend == "k2" else [],
        "embedding_audio_supported": model_type == "embedding_gemma2"
        or model_type in JINA_OMNI_MODEL_TYPES,
        # Lets the settings UIs hide the toggle the save would reject.
        "a8_prefill_supported": (
            not oqh
            and _oq_a8_model_supported(model_type)
            and _oq_a8_kernels_available()
        ),
        "gpu_power_limit_supported": gpu_power.gpu_power_cap_supported(),
    }


def _model_dirs_for_display(global_settings: Any | None) -> list[Path]:
    if global_settings is None:
        return []
    try:
        return global_settings.model.get_model_dirs(global_settings.base_path)
    except Exception as e:  # pragma: no cover - defensive for partial test doubles
        logger.debug("Could not resolve model dirs for display names: %s", e)
        return []


def _inspect_offload_residency(
    model_id: str,
    model_path: str,
    engine_pool,
    settings,
    residency_ceiling: int,
    estimator,
    pool_method: str,
    label: str,
) -> tuple[bool, bool, int, int]:
    try:
        estimate = estimator(model_path)
        if getattr(settings, "moe_expert_offload_enabled", False):
            entry = engine_pool.get_entry(model_id)
            if entry is not None:
                _, _, adjusted = getattr(engine_pool, pool_method)(
                    entry, settings, ceiling=residency_ceiling
                )
                if adjusted is not None:
                    estimate = adjusted
        return (
            estimate.supported,
            estimate.force_ssd_offload(residency_ceiling),
            estimate.resident_bytes,
            estimate.mmap_bytes,
        )
    except (KeyError, OSError, TypeError, ValueError):
        logger.debug(
            "Could not inspect %s residency for %s", label, model_id, exc_info=True
        )
        return False, False, 0, 0


def _model_size_fields(model_info: dict) -> dict:
    estimated = model_info.get("estimated_size", 0)
    actual = model_info.get("actual_size")
    return {
        "estimated_size": estimated,
        "estimated_size_formatted": format_size(estimated),
        "actual_size": actual or 0,
        "actual_size_formatted": format_size(actual) if actual else None,
    }


def _save_profile_template(
    mgr, name: str, display_name: str, description: str | None, settings: dict
) -> None:
    from ..model_profiles import InvalidProfileNameError

    try:
        mgr.upsert_template(
            name=name,
            display_name=display_name,
            description=description,
            settings=filter_universal_fields(settings),
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/models")
async def list_models(is_admin: AdminDep):
    """
    List all models with their settings.

    Returns model information from the engine pool combined with
    per-model settings from the settings manager.

    Returns:
        JSON list of models with their status and settings.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    engine_pool = _get_engine_pool()
    settings_manager = _get_settings_manager()
    server_state = _get_server_state()
    global_settings = _get_global_settings() if _get_global_settings else None
    model_dirs = _model_dirs_for_display(global_settings)

    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    if global_settings is not None:
        # The first look at a launcher runs it once; keep that off the loop.
        await asyncio.to_thread(
            find_splash_binary, global_settings.integrations.splash_path
        )

    # Get engine pool status
    status = engine_pool.get_status()
    models_status = status.get("models", [])
    residency_ceiling = int(status.get("final_ceiling", 0) or 0)
    fallback_ceiling = getattr(engine_pool, "_fallback_admission_ceiling", None)
    if callable(fallback_ceiling):
        try:
            candidate = fallback_ceiling()
            if isinstance(candidate, (int, float)) and candidate > 0:
                residency_ceiling = int(candidate)
        except Exception:  # noqa: BLE001
            pass

    # Get all model settings
    all_settings = settings_manager.get_all_settings() if settings_manager else {}

    # Draft-model references pointed at by other models' speculative settings —
    # used to badge "helper" drafters that only differ by being referenced.
    referenced_drafts: set[str] = set()
    for _ms in all_settings.values():
        for ref in (
            _ms.specprefill_draft_model,
            _ms.dflash_draft_model,
            _ms.vlm_mtp_draft_model,
        ):
            if ref:
                referenced_drafts.add(ref)

    # Combine model info with settings
    models = []
    # M1/M2 GPUs (families 13/14) have no native bf16 ALU path.
    fp16_recast_gpu = get_apple_gpu_generation() in (13, 14)
    inspected = await asyncio.to_thread(
        _inspect_models_disk_batch,
        models_status,
        all_settings,
        engine_pool,
        residency_ceiling,
        fp16_recast_gpu,
    )
    for model_info, probe in zip(models_status, inspected):
        model_id = model_info["id"]
        settings = all_settings.get(model_id)

        model_data = {
            "id": model_id,
            "model_path": model_info.get("model_path", ""),
            "display_name": _model_display_name(
                model_id,
                model_info.get("model_path", ""),
                model_dirs,
                source_repo_id=model_info.get("source_repo_id"),
                source_path=model_info.get("source_path"),
            ),
            "loaded": model_info.get("loaded", False),
            "is_loading": model_info.get("is_loading", False),
            **_model_size_fields(model_info),
            "pinned": model_info.get("pinned", False),
            "is_default": (
                server_state.default_model == model_id if server_state else False
            ),
            "is_hidden": bool(settings and settings.is_hidden),
            "is_favorite": bool(settings and settings.is_favorite),
            "is_helper": (
                bool(model_info.get("is_helper"))
                or model_id in referenced_drafts
                or model_info.get("model_path") in referenced_drafts
                or model_info.get("source_repo_id") in referenced_drafts
            ),
            "engine_type": model_info.get("engine_type", "batched"),
            "model_type": model_info.get("model_type", "llm"),
            "config_model_type": model_info.get("config_model_type", ""),
            "realtime_voice": bool(model_info.get("realtime_voice")),
            # Native context window from the model's config.json — used by
            # the context bench UI to hide targets the model cannot reach.
            "model_context_length": model_info.get("model_context_length"),
            "thinking_default": model_info.get("thinking_default"),
            "preserve_thinking_default": model_info.get("preserve_thinking_default"),
            "reasoning_efforts": model_info.get("reasoning_efforts"),
            "source_type": model_info.get("source_type", "local"),
            "source_repo_id": model_info.get("source_repo_id"),
            "model_format": model_info.get("model_format"),
            "source_path": model_info.get("source_path"),
            "sym_block": model_info.get("sym_block"),
            "drafter_error": model_info.get("drafter_error"),
            "profile_load_failures": model_info.get("profile_load_failures") or {},
            "distributed": model_info.get("distributed", False),
            "cluster": model_info.get("cluster"),
            "last_access": model_info.get("last_access"),
            "external_engines": probe["external_engines"],
            "dflash_compatible": probe["compat_ok"],
            "dflash_compatibility_reason": probe["compat_reason"],
            "mtp_compatible": probe["mtp_compat_ok"],
            "mtp_compatibility_reason": probe["mtp_compat_reason"],
            "moe_expert_offload_supported": probe["moe_offload_supported"],
            "moe_offload_allows_mtp": (
                (model_info.get("config_model_type") or "").replace("-", "_").lower()
                in MOE_OFFLOAD_MTP_MODEL_TYPES
            ),
            "qwen4_ple_ssd_offload_supported": probe["qwen4_ple_ssd_offload_supported"],
            "qwen4_ple_ssd_offload_forced": probe["qwen4_ple_ssd_offload_forced"],
            "qwen4_ple_resident_bytes": probe["qwen4_resident_bytes"],
            "qwen4_ple_mmap_bytes": probe["qwen4_mmap_bytes"],
            "deepseek_v41_engram_ssd_offload_supported": probe[
                "deepseek_v41_engram_ssd_offload_supported"
            ],
            "deepseek_v41_engram_ssd_offload_forced": probe[
                "deepseek_v41_engram_ssd_offload_forced"
            ],
            "deepseek_v41_engram_resident_bytes": probe["v41_resident_bytes"],
            "deepseek_v41_engram_mmap_bytes": probe["v41_mmap_bytes"],
            "hy4_engram_ssd_offload_supported": probe[
                "hy4_engram_ssd_offload_supported"
            ],
            "skip_vision_encoder_supported": (
                model_info.get("config_model_type") in SKIP_VISION_ENCODER_MODEL_TYPES
                and (model_info.get("text_only_size") or 0) > 0
                and (
                    model_info["estimated_size"]
                    - (model_info.get("text_only_size") or 0)
                )
                > 0
            ),
            "vision_encoder_bytes": (
                model_info["estimated_size"] - (model_info.get("text_only_size") or 0)
                if model_info.get("config_model_type")
                in SKIP_VISION_ENCODER_MODEL_TYPES
                and (model_info.get("text_only_size") or 0) > 0
                else 0
            ),
            "is_paroquant": probe["is_paroquant"],
            "paroquant_reason": probe["paroquant_reason"],
            "activation_fp16_supported": probe["activation_fp16_supported"],
            "prefill_helper_supported": probe["prefill_helper_supported"],
            "prefill_helper": _prefill_helper_status(model_id),
        }

        model_data.update(_model_options(model_data, settings, is_oqh=probe["is_oqh"]))

        # Add settings if available
        if settings:
            model_data["settings"] = asdict(settings)
        if settings_manager:
            model_data["exposed_profiles"] = [
                profile
                for profile in settings_manager.list_profiles(model_id)
                if profile.get("expose_as_model")
            ]

        models.append(model_data)

    if markitdown_model_visible(global_settings) and not any(
        m.get("id") == MARKITDOWN_MODEL_ID for m in models
    ):
        models.append(
            {
                "id": MARKITDOWN_MODEL_ID,
                "model_path": "builtin://markitdown",
                "display_name": MARKITDOWN_MODEL_ID,
                "loaded": True,
                "is_loading": False,
                "estimated_size": 0,
                "estimated_size_formatted": format_size(0),
                "actual_size": 0,
                "actual_size_formatted": None,
                "pinned": False,
                "is_default": False,
                "engine_type": "markitdown",
                "model_type": "markitdown",
                "config_model_type": "markitdown",
                "thinking_default": None,
                "preserve_thinking_default": None,
                "source_type": "builtin",
                "source_repo_id": None,
                "last_access": None,
                "external_engines": [],
                "dflash_compatible": False,
                "dflash_compatibility_reason": "",
                "mtp_compatible": False,
                "mtp_compatibility_reason": "",
                "is_paroquant": False,
                "paroquant_reason": "",
                "virtual": True,
            }
        )

    return {"models": models}


@router.get("/api/models/{model_id}/lora-adapters")
async def list_lora_adapters(model_id: str, is_admin: AdminDep):
    """LoRA adapters in the model folders, each with why it does not fit this model."""
    entry = _require_model(model_id)
    config = _model_config(entry)
    engine_problem = (
        None
        if entry.engine_type in ("batched", "vlm")
        else "LoRA adapters apply only to language and VLM models"
    )

    manager = _get_settings_manager()
    selected = manager.get_settings(model_id).lora_adapter if manager else None

    def _row(adapter_id: str, path: str) -> dict[str, Any] | None:
        info = adapter_info(path)
        if info is None:
            return None
        row = info.to_dict()
        row["id"] = adapter_id
        row["size_formatted"] = format_size(info.size)
        row["problem"] = engine_problem or compatibility_problem(info, config)
        return row

    def _rows() -> list[dict[str, Any]]:
        rows = [
            row
            for adapter_id, path in sorted(_get_engine_pool().lora_adapters().items())
            if (row := _row(adapter_id, path)) is not None
        ]
        # The saved adapter may live elsewhere or be gone; the picker shows why.
        if selected and not any(row["path"] == selected for row in rows):
            row = _row(Path(selected).name, selected) or {
                "id": Path(selected).name,
                "path": selected,
                "rank": 0,
                "targets": [],
                "problem": "the adapter folder was not found",
            }
            rows.append(row)
        return rows

    return {"adapters": await asyncio.to_thread(_rows)}


def _resolve_model_id(engine_pool, model_id: str) -> str:
    resolver = getattr(engine_pool, "resolve_model_id", None)
    if not callable(resolver):
        return model_id
    settings_manager = _get_settings_manager() if _get_settings_manager else None
    resolved = resolver(model_id, settings_manager)
    return resolved if isinstance(resolved, str) else model_id


@router.post("/api/models/{model_id:path}/unload")
async def unload_model(
    model_id: str,
    is_admin: AdminDep,
):
    """Manually unload a model from memory."""
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    resolved_id = _resolve_model_id(engine_pool, model_id)
    entry = engine_pool.get_entry(resolved_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {resolved_id}")
    if entry.is_loading:
        raise HTTPException(
            status_code=409, detail=f"Model still loading: {resolved_id}"
        )

    unloaded = await engine_pool.request_unload(
        resolved_id, reason="manual admin unload"
    )
    if not unloaded:
        logger.info("Queued manual unload for active model: %s", resolved_id)
        return JSONResponse(
            status_code=202,
            content={
                "status": "unloading",
                "model_id": resolved_id,
                "message": f"Aborting active requests before unloading {resolved_id}",
            },
        )

    logger.info("Manually unloaded model: %s", resolved_id)
    return {
        "status": "ok",
        "model_id": resolved_id,
        "message": f"Unloaded {resolved_id}",
    }


@router.post("/api/models/{model_id}/requests/{request_id}/abort")
async def abort_model_request(
    model_id: str,
    request_id: str,
    is_admin: AdminDep,
):
    """Stop one waiting, prefilling or generating request; the model stays loaded."""
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {model_id}")
    abort = getattr(entry.engine, "abort_request", None)
    if not callable(abort):
        raise HTTPException(
            status_code=400,
            detail=f"Model cannot stop a single request: {model_id}",
        )

    found = await abort(
        request_id,
        reason="Request stopped by the server admin",
        error_code="admin_abort",
    )
    if not found:
        raise HTTPException(status_code=404, detail=f"Request not found: {request_id}")
    logger.info("Admin stopped request %s on %s", request_id, model_id)
    return {"status": "ok", "model_id": model_id, "request_id": request_id}


class LoadModelRequest(BaseModel):
    """Optional ephemeral runtime overrides for model load endpoints."""

    max_context_window: int | None = None
    ttl_seconds: int | None = None
    turboquant_kv_bits: float | None = None
    is_pinned: bool | None = None
    echo_load_config: bool = False


def _build_load_config(
    effective_settings: ModelSettings,
    entry: Any,
    *,
    has_overrides: bool,
) -> dict[str, Any]:
    """Build the echoed load_config payload from effective load settings."""
    if has_overrides:
        max_context_window = effective_settings.max_context_window
        ttl_seconds = effective_settings.ttl_seconds
        is_pinned = effective_settings.is_pinned
    else:
        runtime_max_ctx = getattr(entry, "runtime_max_context_window", None)
        runtime_ttl = getattr(entry, "runtime_ttl_seconds", None)
        runtime_pin = getattr(entry, "runtime_pin_override", None)
        max_context_window = (
            runtime_max_ctx
            if runtime_max_ctx is not None
            else effective_settings.max_context_window
        )
        ttl_seconds = (
            runtime_ttl if runtime_ttl is not None else effective_settings.ttl_seconds
        )
        is_pinned = (
            runtime_pin if runtime_pin is not None else effective_settings.is_pinned
        )

    return {
        "max_context_window": max_context_window,
        "ttl_seconds": ttl_seconds,
        "turboquant_kv_enabled": effective_settings.turboquant_kv_enabled,
        "turboquant_kv_bits": (
            effective_settings.turboquant_kv_bits
            if effective_settings.turboquant_kv_enabled
            else None
        ),
        "is_pinned": is_pinned,
    }


async def load_model_with_overrides(
    engine_pool: Any,
    settings_manager: ModelSettingsManager | None,
    resolved_id: str,
    original_model_id: str,
    request: LoadModelRequest | None = None,
) -> dict[str, Any]:
    """Validate optional ephemeral overrides, load a model, and apply runtime state."""
    entry = engine_pool.get_entry(resolved_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model not found: {original_model_id}"
        )

    has_overrides = request is not None and (
        request.max_context_window is not None
        or request.ttl_seconds is not None
        or request.turboquant_kv_bits is not None
        or request.is_pinned is not None
    )

    if (
        not has_overrides
        and entry.engine is not None
        and not entry.pending_unload_reason
    ):
        response: dict[str, Any] = {
            "status": "ok",
            "model_id": resolved_id,
            "message": f"Already loaded: {resolved_id}",
        }
        if request is not None and request.echo_load_config:
            base_settings = (
                settings_manager.get_settings(resolved_id)
                if settings_manager is not None
                else ModelSettings()
            )
            response["load_config"] = _build_load_config(
                base_settings, entry, has_overrides=False
            )
        return response

    if entry.is_loading:
        raise HTTPException(
            status_code=409, detail=f"Model is already loading: {resolved_id}"
        )

    runtime_settings: ModelSettings | None = None
    if has_overrides and request is not None:
        if request.max_context_window is not None and request.max_context_window <= 0:
            raise HTTPException(
                status_code=400,
                detail="max_context_window must be a positive integer",
            )
        if request.ttl_seconds is not None and request.ttl_seconds < 0:
            raise HTTPException(
                status_code=400,
                detail="ttl_seconds must be a non-negative integer",
            )
        base_settings = (
            settings_manager.get_settings(resolved_id)
            if settings_manager is not None
            else ModelSettings()
        )
        override_data = base_settings.to_dict()
        if request.turboquant_kv_bits is not None:
            kv_scheme = override_data.get("turboquant_kv_scheme", "turboquant")
            try:
                validate_kv_compression_settings(kv_scheme, request.turboquant_kv_bits)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            override_data["turboquant_kv_enabled"] = True
            override_data["turboquant_kv_bits"] = request.turboquant_kv_bits
        if request.max_context_window is not None:
            override_data["max_context_window"] = request.max_context_window
        if request.ttl_seconds is not None:
            override_data["ttl_seconds"] = request.ttl_seconds
        if request.is_pinned is not None:
            override_data["is_pinned"] = request.is_pinned
        try:
            runtime_settings = ModelSettings.from_dict(override_data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        if runtime_settings is not None:
            await engine_pool.get_engine(resolved_id, runtime_settings=runtime_settings)
        else:
            await engine_pool.get_engine(resolved_id)
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ModelTooLargeError, InsufficientMemoryError) as e:
        # Both mean "cannot fit": too large for the ceiling, or no room even
        # after eviction. Same mapping as the inference path in server.py.
        raise HTTPException(status_code=507, detail=str(e))
    except (ModelUnavailableError, ModelLoadingError, ModelBusyError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        # Some load failures are not EnginePoolError; keep their reason.
        raise HTTPException(status_code=500, detail=str(e))

    loaded_entry = engine_pool.get_entry(resolved_id) or entry
    if has_overrides and request is not None:
        if request.ttl_seconds is not None:
            loaded_entry.runtime_ttl_seconds = request.ttl_seconds
            loaded_entry.runtime_ttl_never_expire = False
        if request.is_pinned is not None:
            loaded_entry.runtime_pin_override = request.is_pinned
        if request.max_context_window is not None:
            loaded_entry.runtime_max_context_window = request.max_context_window

    logger.info(f"Manually loaded model: {resolved_id}")
    response = {
        "status": "ok",
        "model_id": resolved_id,
        "message": f"Loaded {resolved_id}",
    }
    if request is not None and request.echo_load_config:
        effective_settings = (
            runtime_settings
            if runtime_settings is not None
            else (
                settings_manager.get_settings(resolved_id)
                if settings_manager is not None
                else ModelSettings()
            )
        )
        response["load_config"] = _build_load_config(
            effective_settings, loaded_entry, has_overrides=has_overrides
        )
    return response


@router.post("/api/models/unload-all")
async def unload_all_models(
    is_admin: AdminDep,
):
    """Unload all currently loaded models from memory."""
    assert _get_engine_pool is not None
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    unloaded: list[str] = []
    queued: list[str] = []
    skipped: list[str] = []

    for model_id in sorted(list(engine_pool._entries.keys())):
        entry = engine_pool.get_entry(model_id)
        if entry is None:
            continue
        if entry.is_loading:
            skipped.append(model_id)
            continue
        if entry.engine is None:
            continue
        try:
            unloaded_now = await engine_pool.request_unload(
                model_id, reason="manual admin unload-all"
            )
        except ModelLoadingError:
            skipped.append(model_id)
            continue
        if unloaded_now:
            unloaded.append(model_id)
        else:
            queued.append(model_id)

    parts: list[str] = []
    if unloaded:
        parts.append(f"Unloaded {len(unloaded)}: {', '.join(unloaded)}")
    if queued:
        parts.append(f"Queued {len(queued)}: {', '.join(queued)}")
    if skipped:
        parts.append(f"Skipped {len(skipped)}: {', '.join(skipped)}")
    message = "; ".join(parts) if parts else "No models currently loaded."
    logger.info("Bulk unload result: %s", message)
    return {
        "status": "ok",
        "unloaded": unloaded,
        "queued": queued,
        "skipped": skipped,
        "message": message,
    }


@router.post("/api/models/{model_id:path}/load")
async def load_model(
    model_id: str,
    request: LoadModelRequest | None = None,
    *,
    is_admin: AdminDep,
):
    """Manually load a model into memory."""
    engine_pool = _get_engine_pool() if _get_engine_pool is not None else None
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    resolved_id = _resolve_model_id(engine_pool, model_id)
    settings_manager = _get_settings_manager() if _get_settings_manager else None
    return await load_model_with_overrides(
        engine_pool=engine_pool,
        settings_manager=settings_manager,
        resolved_id=resolved_id,
        original_model_id=model_id,
        request=request,
    )


@router.get("/api/models/{model_id}/moe-offload-fit")
async def get_moe_offload_fit(
    model_id: str,
    mtp_enabled: bool | None = None,
    qwen4_ple_ssd_offload: bool | None = None,
    deepseek_v41_engram_ssd_offload: bool | None = None,
    *,
    is_admin: AdminDep,
):
    """Largest expert-offload residency that leaves prompt room on this machine.

    The query flags override saved settings that change the size estimate, so
    unsaved edits in the dashboard are sized too.
    """
    entry = _require_model(model_id)
    if not moe_offload_compatibility(entry.model_path)[0]:
        raise HTTPException(
            status_code=400,
            detail=f"Model does not support MoE expert offload: {model_id}",
        )
    settings_manager = _get_settings_manager()
    saved = settings_manager.get_settings(model_id) if settings_manager else None
    settings = copy.copy(saved) if saved is not None else ModelSettings()
    for key, value in (
        ("mtp_enabled", mtp_enabled),
        ("qwen4_ple_ssd_offload", qwen4_ple_ssd_offload),
        ("deepseek_v41_engram_ssd_offload", deepseek_v41_engram_ssd_offload),
    ):
        if value is not None:
            setattr(settings, key, value)
    pool = _get_engine_pool()
    # Read the live ceiling here; the per-probe header scans run off the loop.
    return await asyncio.to_thread(
        pool.moe_offload_fit, entry, settings, pool._current_ceiling()
    )


@router.post("/api/models/{model_id}/import-mtplx")
async def import_mtplx(
    model_id: str,
    is_admin: AdminDep,
):
    """Import an MTPLX side-car MTP head into the model's checkpoint index."""
    from ..oq import import_mtplx_sidecar

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    try:
        result = await asyncio.to_thread(import_mtplx_sidecar, entry.model_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    logger.info(f"Imported MTPLX side-car for model: {model_id}")
    if entry.engine is not None:
        result["message"] = "Imported. Reload the model to activate the MTP head."
    return {"status": "ok", "model_id": model_id, **result}


class ImportModelRequest(BaseModel):
    """Request body for importing a local GGUF or MLX model into the primary model dir."""

    path: str
    mode: Literal["symbolic-link", "hard-link", "copy"] = "symbolic-link"
    user_repo: str | None = None
    dry_run: bool = False
    overwrite: bool = False


@router.post("/api/models/import")
async def import_local_model(
    request: ImportModelRequest,
    is_admin: AdminDep,
):
    """Validate and import a local GGUF file/folder or MLX directory into the primary model dir."""
    from .local_import import (
        LocalImportError,
        execute_local_import,
        plan_local_import,
    )

    global_settings = _get_global_settings() if callable(_get_global_settings) else None
    engine_pool = _get_engine_pool() if callable(_get_engine_pool) else None
    if global_settings is None or engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    primary_model_dir = global_settings.model.get_model_dir(global_settings.base_path)

    try:
        plan = await asyncio.to_thread(
            plan_local_import,
            request.path,
            primary_model_dir,
            mode=request.mode,
            user_repo=request.user_repo,
            overwrite=request.overwrite,
        )
    except LocalImportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    if request.dry_run:
        return plan.to_response(
            dry_run=True,
            reloaded=False,
            message=(
                f"Dry run: would import {plan.model_id} ({plan.format}, {plan.mode}) "
                f"to {plan.destination_path}"
            ),
        )

    try:
        await asyncio.to_thread(execute_local_import, plan)
    except LocalImportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to import model: {exc}"
        ) from exc

    success, reload_msg = await _reload_models()
    if not success:
        raise HTTPException(
            status_code=500,
            detail=f"Imported model files to {plan.destination_path}, but reload failed: {reload_msg}",
        )

    logger.info(
        "Imported local %s model '%s' (%s) to %s",
        plan.format,
        plan.model_id,
        plan.mode,
        plan.destination_path,
    )
    return plan.to_response(
        dry_run=False,
        reloaded=True,
        message=f"Imported {plan.model_id} ({plan.format}, {plan.mode}) to {plan.destination_path}",
    )


@router.post("/api/reload")
async def reload_models(is_admin: AdminDep):
    """Reload models: re-read model settings, re-discover models, preload pinned."""
    success, message, settings_result = await _reload_models()
    if success:
        return {
            "status": "ok",
            "message": message,
            "settings_pending": settings_result.pending,
            "settings_error": settings_result.error,
        }
    raise HTTPException(status_code=500, detail=message)


def _release_unused_helper(
    settings_manager: ModelSettingsManager, node_id: str | None
) -> None:
    if node_id is None or any(
        s.prefill_helper_node_id == node_id
        for s in settings_manager.get_all_settings().values()
    ):
        return
    asyncio.get_running_loop().run_in_executor(None, release_prefill_helper, node_id)


_MODEL_PASSTHROUGH_FIELDS = (
    "max_context_window",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "min_p",
    "presence_penalty",
    "force_sampling",
    "enable_thinking",
    "gpu_power_limit_w",
    "preserve_thinking",
    "cache_reasoning_output",
    "chat_template_kwargs",
    "forced_ct_kwargs",
    "ttl_seconds",
    "qwen35_ane_prefill_fraction",
    "a8_prefill_enabled",
    "dflash_verify_mode",
    "vlm_mtp_draft_block_size",
    "embedding_audio_max_seconds",
)

_MODEL_BOOL_FIELDS = (
    "thinking_budget_enabled",
    "activation_fp16_enabled",
    "turboquant_kv_enabled",
    "qwen35_ane_prefill_enabled",
    "qwen35_ane_prefill_dual_ane",
    "qwen35_ane_prefill_gdn",
    "qwen35_ane_prefill_cpu_enabled",
    "qwen35_ane_prefill_fused_down",
    "qwen35_ane_prefill_cpu_shared_resource",
    "qwen35_ane_prefill_causal_pipeline",
    "qwen35_ane_prefill_attn_q_gate",
    "moe_expert_offload_enabled",
    "specprefill_enabled",
    "loopcd_skip_thinking",
    "guided_grammar_enabled",
    "trust_remote_code",
    "skip_vision_encoder",
    "embedding_audio_enabled",
)

_MODEL_OR_NONE_FIELDS = (
    "specprefill_draft_model",
    "specprefill_keep_pct",
    "specprefill_threshold",
    "dflash_draft_model",
    "vlm_mtp_draft_model",
    "reasoning_parser",
)

_MODEL_POSITIVE_OR_NONE_FIELDS = (
    "max_tool_result_tokens",
    "thinking_budget_tokens",
    "dflash_draft_window_size",
    "dflash_block_size",
)

_MODEL_BOUNDED_FIELDS: tuple[tuple[str, float, float | None, Any, str, bool], ...] = (
    (
        "prefill_helper_layers",
        1,
        None,
        int,
        "prefill_helper_layers must be at least 1",
        True,
    ),
    (
        "mtp_adaptive_max_depth",
        1,
        MAX_LIGHTNING_MTP_DRAFT_TOKENS,
        int,
        f"mtp_adaptive_max_depth must be between 1 and {MAX_LIGHTNING_MTP_DRAFT_TOKENS} (or null).",
        True,
    ),
    (
        "mtp_fixed_depth",
        1,
        MAX_LIGHTNING_MTP_DRAFT_TOKENS,
        int,
        f"mtp_fixed_depth must be between 1 and {MAX_LIGHTNING_MTP_DRAFT_TOKENS} (or null).",
        True,
    ),
    (
        "qwen35_ane_prefill_max_layers",
        1,
        None,
        int,
        "ANE MLP layer limit must be positive.",
        False,
    ),
    (
        "qwen35_ane_prefill_gdn_fraction",
        0.05,
        0.90,
        float,
        "GDN ANE fraction must be between 0.05 and 0.90.",
        False,
    ),
    (
        "qwen35_ane_prefill_gdn_max_layers",
        0,
        None,
        int,
        "ANE GDN layer limit must be zero or greater.",
        False,
    ),
    (
        "qwen35_ane_prefill_cpu_fraction",
        0.0,
        0.25,
        float,
        "CPU MLP fraction must be between 0.0 and 0.25.",
        False,
    ),
    (
        "qwen35_ane_prefill_cpu_down_fraction",
        0.0,
        0.50,
        float,
        "CPU MLP down fraction must be between 0.0 and 0.50.",
        False,
    ),
    (
        "qwen35_ane_prefill_cpu_gdn_fraction",
        0.0,
        0.50,
        float,
        "CPU GDN fraction must be between 0.0 and 0.50",
        False,
    ),
    (
        "qwen35_ane_prefill_cpu_threads",
        0,
        64,
        int,
        "CPU worker count must be between 0 and 64.",
        False,
    ),
    (
        "qwen35_ane_prefill_attn_mlp_fraction",
        0.05,
        1.0,
        float,
        "Full-Attention MLP ANE fraction must be between 0.05 and 1.0.",
        True,
    ),
    (
        "a8_prefill_min_tokens",
        1,
        None,
        int,
        "A8 prefill min tokens must be at least 1.",
        False,
    ),
)

_MODEL_RELOAD_SENT_FIELDS = (
    "index_cache_freq",
    "dflash_enabled",
    "dflash_draft_model",
    "dflash_draft_quant_enabled",
    "dflash_draft_quant_weight_bits",
    "dflash_draft_quant_group_size",
    "dflash_draft_window_size",
    "dflash_block_size",
    "dflash_verify_mode",
    "trust_remote_code",
)


def _sync_active_profile(settings_manager, model_id: str, current_settings) -> None:
    if not current_settings.active_profile_name:
        return
    profile = settings_manager.get_profile(
        model_id, current_settings.active_profile_name
    )
    if profile is None:
        current_settings.active_profile_name = None
        return
    profile_settings = profile.get("settings", {}) or {}
    candidate = current_settings.to_dict()
    if any(
        expected is not None and (key not in candidate or candidate[key] != expected)
        for key, expected in profile_settings.items()
    ):
        current_settings.active_profile_name = None
        return
    new_fields = {
        k: v
        for k, v in candidate.items()
        if k not in profile_settings and k not in EXCLUDED_FROM_PROFILES
    }
    if new_fields:
        profile_settings.update(new_fields)
        profile["settings"] = profile_settings
        settings_manager.update_profile(
            model_id, current_settings.active_profile_name, settings=profile_settings
        )


def _check_vlm_mtp_exclusions(request, sent, current_settings) -> None:
    drafter_after = (
        request.vlm_mtp_draft_model
        if "vlm_mtp_draft_model" in sent
        else current_settings.vlm_mtp_draft_model
    )
    if not drafter_after:
        raise HTTPException(
            status_code=400,
            detail=(
                "vlm_mtp_enabled requires vlm_mtp_draft_model "
                "(path to a gemma4_assistant drafter, e.g. 'gemma-4-26B-A4B-it-assistant')."
            ),
        )
    for other_field, other_label in (
        ("dflash_enabled", "DFlash"),
        ("specprefill_enabled", "SpecPrefill"),
        ("mtp_enabled", "MTP"),
        ("turboquant_kv_enabled", "KV cache compression"),
    ):
        other_after = (
            bool(getattr(request, other_field))
            if other_field in sent
            else getattr(current_settings, other_field)
        )
        if other_after:
            raise HTTPException(
                status_code=400,
                detail=f"vlm_mtp_enabled and {other_label} cannot both be enabled; choose one speculative-decoding path.",
            )


@router.put("/api/models/{model_id}/settings")
async def update_model_settings(
    model_id: str,
    request: ModelSettingsRequest,
    is_admin: AdminDep,
):
    """Update settings for a specific model."""
    engine_pool = _get_engine_pool()
    settings_manager = _get_settings_manager()
    server_state = _get_server_state()

    if engine_pool is None or settings_manager is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    current_settings = settings_manager.get_settings(model_id)
    sent = request.model_fields_set
    kv_scheme = current_settings.turboquant_kv_scheme
    kv_bits = current_settings.turboquant_kv_bits
    if "turboquant_kv_scheme" in sent:
        kv_scheme = (
            "turboquant"
            if request.turboquant_kv_scheme is None
            else request.turboquant_kv_scheme
        )
    if "turboquant_kv_bits" in sent:
        kv_bits = (
            4 if request.turboquant_kv_bits is None else request.turboquant_kv_bits
        )
    try:
        if sent & {"turboquant_kv_scheme", "turboquant_kv_bits"}:
            validate_kv_compression_settings(kv_scheme, kv_bits)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    kv_enabled = (
        bool(request.turboquant_kv_enabled)
        if "turboquant_kv_enabled" in sent
        else current_settings.turboquant_kv_enabled
    )
    vlm_mtp_enabled = (
        bool(request.vlm_mtp_enabled)
        if "vlm_mtp_enabled" in sent
        else current_settings.vlm_mtp_enabled
    )
    if not _entry_is_diffusion_model(entry) and kv_enabled and vlm_mtp_enabled:
        raise HTTPException(
            status_code=400,
            detail="vlm_mtp_enabled and KV cache compression cannot both be enabled.",
        )

    prev_engine_type = entry.engine_type
    prev_load_signature = engine_pool._engine_runtime_signature(
        model_id, current_settings
    )
    prev_specprefill_draft = specprefill_draft(current_settings)
    prev_lora_adapter = current_settings.lora_adapter
    is_diffusion_model = _entry_is_diffusion_model(entry)

    if "model_alias" in sent:
        alias_value = (
            request.model_alias.strip() if request.model_alias else None
        ) or None
        if alias_value is not None:
            _raise_if_alias_taken(
                alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
            _raise_if_alias_conflicts_exposed_profiles(
                alias_value=alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
        current_settings.model_alias = alias_value
        if alias_value and alias_value in (current_settings.additional_aliases or []):
            remaining = [
                a
                for a in (current_settings.additional_aliases or [])
                if a != alias_value
            ]
            current_settings.additional_aliases = remaining or None
    if "additional_aliases" in sent:
        additional: list[str] = []
        for raw in request.additional_aliases or []:
            alias_value = raw.strip()
            if (
                not alias_value
                or alias_value in additional
                or alias_value == current_settings.model_alias
            ):
                continue
            _raise_if_alias_taken(
                alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
            if alias_value in settings_manager.get_exposed_profile_model_ids():
                raise HTTPException(
                    status_code=400,
                    detail=f"Alias '{alias_value}' conflicts with an exposed profile model ID",
                )
            additional.append(alias_value)
        current_settings.additional_aliases = additional or None

    if "model_type_override" in sent:
        type_to_engine = {
            "llm": "batched",
            "vlm": "vlm",
            "embedding": "embedding",
            "reranker": "reranker",
            "audio_stt": "audio_stt",
            "audio_tts": "audio_tts",
            "audio_sts": "audio_sts",
            "decision": "decision",
        }
        override_value = request.model_type_override or None
        if override_value is not None and entry.model_format == "gguf":
            raise HTTPException(
                status_code=400, detail="A GGUF model's type comes from its file"
            )
        if override_value is not None and override_value not in type_to_engine:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_type_override: {request.model_type_override}",
            )
        current_settings.model_type_override = override_value
        if override_value:
            entry.model_type = override_value
            entry.engine_type = type_to_engine.get(override_value, "batched")
        else:
            from ..model_discovery import (
                TEXT_ONLY_VLM_ENGINE_MODEL_TYPES,
                detect_model_type,
            )

            detected_type = detect_model_type(Path(entry.model_path))
            entry.model_type = detected_type
            entry.engine_type = type_to_engine.get(detected_type, "batched")
            if detected_type == "llm" and (
                not engine_pool._has_mlx_lm_path(entry)
                or entry.config_model_type in TEXT_ONLY_VLM_ENGINE_MODEL_TYPES
            ):
                entry.engine_type = "vlm"

    for field in _MODEL_PASSTHROUGH_FIELDS:
        if field in sent:
            setattr(current_settings, field, getattr(request, field))
    for field in _MODEL_BOOL_FIELDS:
        if field in sent:
            setattr(current_settings, field, bool(getattr(request, field)))
    for field in _MODEL_OR_NONE_FIELDS:
        if field in sent:
            setattr(current_settings, field, getattr(request, field) or None)
    for field in _MODEL_POSITIVE_OR_NONE_FIELDS:
        if field in sent:
            val = getattr(request, field)
            setattr(current_settings, field, int(val) if val and val > 0 else None)
    for field, lo, hi, caster, detail, allow_none in _MODEL_BOUNDED_FIELDS:
        if field not in sent:
            continue
        val = getattr(request, field)
        if val is None:
            if not allow_none:
                raise HTTPException(status_code=400, detail=detail)
            setattr(current_settings, field, None)
            continue
        if val < lo or (hi is not None and val > hi):
            raise HTTPException(status_code=400, detail=detail)
        setattr(current_settings, field, caster(val))

    is_v41 = (entry.config_model_type or "").replace("-", "_").lower() == "deepseek_v41"
    if "deepseek_v41_ced_prefill_enabled" in sent:
        current_settings.deepseek_v41_ced_prefill_enabled = (
            request.deepseek_v41_ced_prefill_enabled if is_v41 else None
        )
    dropped_helper = None
    if "prefill_helper_node_id" in sent:
        supported = stage_adapter_for(
            entry.config_model_type, entry.engine_type, entry.model_path
        )
        dropped_helper = current_settings.prefill_helper_node_id
        current_settings.prefill_helper_node_id = (
            (request.prefill_helper_node_id or None) if supported else None
        )
    for field, allowed in (
        ("qwen4_ple_ssd_offload", is_qwen4_exp_model_type(entry.config_model_type)),
        ("deepseek_v41_engram_ssd_offload", is_v41),
        ("hy4_engram_ssd_offload", entry.config_model_type == "hy_v4_flash"),
        ("loopcd_enabled", entry.config_model_type == "inkling2_loop"),
    ):
        if field in sent:
            setattr(current_settings, field, bool(getattr(request, field) and allowed))
    if "index_cache_freq" in sent:
        current_settings.index_cache_freq = (
            request.index_cache_freq
            if request.index_cache_freq and request.index_cache_freq >= 2
            else None
        )
    current_settings.turboquant_kv_scheme = kv_scheme
    current_settings.turboquant_kv_bits = kv_bits
    if "turboquant_skip_last" in sent:
        current_settings.turboquant_skip_last = (
            True
            if request.turboquant_skip_last is None
            else bool(request.turboquant_skip_last)
        )
    if "qwen35_ane_prefill_sequence_length" in sent:
        value = request.qwen35_ane_prefill_sequence_length
        if value is None:
            raise HTTPException(
                status_code=400, detail="ANE prompt block cannot be null."
            )
        current_settings.qwen35_ane_prefill_sequence_length = value
        if current_settings.qwen35_ane_prefill_tail_padding_min_tokens >= int(value):
            current_settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
    if "qwen35_ane_prefill_tail_padding_min_tokens" in sent:
        value = request.qwen35_ane_prefill_tail_padding_min_tokens
        sequence_length = int(current_settings.qwen35_ane_prefill_sequence_length)
        if value is None or not 0 <= value < sequence_length:
            raise HTTPException(
                status_code=400,
                detail="ANE tail padding threshold must be zero or less than the ANE prompt block.",
            )
        current_settings.qwen35_ane_prefill_tail_padding_min_tokens = int(value)
    if "qwen35_ane_prefill_shared_fraction" in sent:
        value = request.qwen35_ane_prefill_shared_fraction
        current_settings.qwen35_ane_prefill_shared_fraction = (
            1.0 if value is None else value
        )
    budget_error = _ane_prefill_budget_error(
        current_settings.to_dict(), entry.config_model_type
    )
    if budget_error:
        raise HTTPException(status_code=400, detail=budget_error)
    if "moe_expert_offload_resident_fraction" in sent:
        current_settings.moe_expert_offload_resident_fraction = (
            0.25
            if request.moe_expert_offload_resident_fraction is None
            else request.moe_expert_offload_resident_fraction
        )

    if "external_engine" in sent:
        engine_id = None if is_diffusion_model else request.external_engine or None
        if engine_id is not None and engine_id != current_settings.external_engine:
            if engine_id == TRANSFORMERS_ENGINE:
                reason = transformers_engine_problem(
                    entry.engine_type,
                    _get_global_settings().integrations.transformers_engine_enabled,
                    entry.model_path,
                )
                if reason:
                    raise HTTPException(status_code=400, detail=reason)
            elif engine_id not in EXTERNAL_ENGINES:
                raise HTTPException(
                    status_code=400, detail=f"Unknown external engine: {engine_id}"
                )
            else:
                target, reason = await asyncio.to_thread(
                    engine_pool.splash_target, model_id, current_settings
                )
                if target is None:
                    raise HTTPException(status_code=400, detail=reason)
        current_settings.external_engine = engine_id

    model_info_stub = {
        "model_path": entry.model_path,
        "config_model_type": entry.config_model_type,
        "engine_type": entry.engine_type,
    }
    if "dflash_enabled" in sent:
        new_dflash_enabled = (
            False if is_diffusion_model else bool(request.dflash_enabled)
        )
        if new_dflash_enabled:
            compat_ok, compat_reason = _dflash_compat_for_model(model_info_stub)
            if not compat_ok:
                raise HTTPException(status_code=400, detail=compat_reason)
        current_settings.dflash_enabled = new_dflash_enabled
    for field, caster in (
        ("dflash_draft_quant_enabled", bool),
        ("dflash_draft_quant_weight_bits", int),
        ("dflash_draft_quant_group_size", int),
    ):
        if field in sent:
            val = getattr(request, field)
            setattr(current_settings, field, caster(val) if val is not None else None)

    if "mtp_enabled" in sent:
        new_mtp_enabled = False if is_diffusion_model else bool(request.mtp_enabled)
        if new_mtp_enabled:
            compat_ok, compat_reason = _mtp_compat_for_model(model_info_stub)
            if not compat_ok:
                raise HTTPException(status_code=400, detail=compat_reason)
            dflash_after = (
                bool(request.dflash_enabled)
                if "dflash_enabled" in sent
                else current_settings.dflash_enabled
            )
            if dflash_after:
                raise HTTPException(
                    status_code=400,
                    detail="MTP and DFlash cannot both be enabled; choose one speculative-decoding path.",
                )
        current_settings.mtp_enabled = new_mtp_enabled

    if "vlm_mtp_enabled" in sent:
        new_vlm_mtp = False if is_diffusion_model else bool(request.vlm_mtp_enabled)
        if new_vlm_mtp:
            _check_vlm_mtp_exclusions(request, sent, current_settings)
        current_settings.vlm_mtp_enabled = new_vlm_mtp
    touched = set(sent)
    if "lora_adapter" in sent:
        new_adapter = None if is_diffusion_model else request.lora_adapter or None
        if new_adapter == current_settings.lora_adapter:
            touched.discard("lora_adapter")
        current_settings.lora_adapter = new_adapter

    draft_problem = _draft_usability_problem(current_settings.to_dict(), touched, entry)
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)

    if "guided_grammar" in sent:
        grammar = request.guided_grammar.strip() if request.guided_grammar else None
        current_settings.guided_grammar = grammar or None
    _validate_model_settings(entry, current_settings.to_dict())
    if request.is_pinned is not None:
        current_settings.is_pinned = request.is_pinned
        entry.is_pinned = request.is_pinned
    if request.is_default is not None:
        current_settings.is_default = request.is_default
        if server_state:
            if request.is_default:
                server_state.default_model = model_id
            elif server_state.default_model == model_id:
                server_state.default_model = None
    for flag in ("is_hidden", "is_favorite"):
        val = getattr(request, flag)
        if val is not None:
            setattr(current_settings, flag, val)

    if is_diffusion_model:
        _sanitize_diffusion_model_settings(current_settings)

    _sync_active_profile(settings_manager, model_id, current_settings)

    await asyncio.to_thread(settings_manager.set_settings, model_id, current_settings)
    _release_unused_helper(settings_manager, dropped_helper)
    helper_fields = {"prefill_helper_node_id", "prefill_helper_layers"}
    if not _oq_a8_kernels_available():
        helper_fields |= {"a8_prefill_enabled", "a8_prefill_min_tokens"}
    if helper_fields & set(sent):
        if hasattr(entry.engine, "configure_prefill_helper"):
            entry.engine.configure_prefill_helper(current_settings)
        else:
            prepare_prefill_helper(entry, current_settings)

    current_load_signature = engine_pool._engine_runtime_signature(
        model_id, current_settings
    )
    if entry.load_failed and (
        prev_engine_type != entry.engine_type
        or prev_load_signature != current_load_signature
        or current_settings.lora_adapter != prev_lora_adapter
    ):
        engine_pool._clear_load_failure(entry)
        logger.info(
            "Cleared cached load failure for %s after load-time settings changed.",
            model_id,
        )

    requires_reload = entry.engine is not None and (
        ("model_type_override" in sent and entry.engine_type != prev_engine_type)
        or prev_load_signature != current_load_signature
        or (
            prev_specprefill_draft
            and prev_specprefill_draft != specprefill_draft(current_settings)
            and prev_specprefill_draft
            == getattr(entry.engine, "specprefill_draft_path", None)
        )
        or any(field in sent for field in _MODEL_RELOAD_SENT_FIELDS)
    )
    auto_unloaded = False
    auto_reloaded = False
    reload_deferred = False
    if requires_reload:
        was_pinned = entry.is_pinned
        try:
            logger.info(
                f"Settings changed for loaded model {model_id}, auto-unloading."
            )
            auto_unloaded = await engine_pool.request_unload(
                model_id, reason="settings changed", abort_active=False
            )
            reload_deferred = not auto_unloaded
        except Exception as e:
            logger.warning(f"Auto-unload failed for {model_id}: {e}")
        if auto_unloaded and was_pinned:
            try:
                await engine_pool.get_engine(model_id)
                auto_reloaded = True
                logger.info(f"Auto-reloaded pinned model {model_id} with new settings.")
            except Exception as e:
                logger.warning(f"Auto-reload failed for pinned model {model_id}: {e}")

    if engine_pool is not None and hasattr(engine_pool, "sync_model_lora_adapters"):
        await engine_pool.sync_model_lora_adapters(model_id)

    return {
        "success": True,
        "model_id": model_id,
        "settings": current_settings.to_dict(),
        "model_type": entry.model_type,
        "engine_type": entry.engine_type,
        "requires_reload": requires_reload,
        "auto_unloaded": auto_unloaded,
        "auto_reloaded": auto_reloaded,
        "reload_deferred": reload_deferred,
    }


# =============================================================================
# Profile & Template endpoints
# =============================================================================


def _require_settings_manager():
    mgr = _get_settings_manager()
    if mgr is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return mgr


def _require_model(model_id: str):
    pool = _get_engine_pool() if _get_engine_pool is not None else None
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    entry = pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return entry


def _model_aliases(
    settings_manager, *, exclude_model_id: str | None = None
) -> dict[str, str]:
    return {
        alias.casefold(): mid
        for mid, ms in settings_manager.get_all_settings().items()
        if mid != exclude_model_id
        for alias in ms.all_aliases()
    }


def _raise_if_alias_taken(
    alias_value: str,
    *,
    model_id: str,
    settings_manager,
    engine_pool,
):
    owner = _model_aliases(settings_manager, exclude_model_id=model_id).get(
        alias_value.casefold()
    )
    if owner is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Alias '{alias_value}' is already used by model '{owner}'",
        )
    for mid in engine_pool._entries:
        if mid != model_id and mid.casefold() == alias_value.casefold():
            raise HTTPException(
                status_code=400,
                detail=f"Alias '{alias_value}' conflicts with model directory name '{mid}'",
            )


def _raise_if_profile_id_conflicts_model_id(
    candidate_id: str,
    *,
    model_id: str,
    engine_pool,
):
    candidate_folded = candidate_id.casefold()
    for existing_id in engine_pool.get_model_ids():
        if existing_id != model_id and existing_id.casefold() == candidate_folded:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Exposed profile model ID '{candidate_id}' conflicts with "
                    f"model directory name '{existing_id}'"
                ),
            )


def _raise_if_alias_conflicts_exposed_profiles(
    *,
    alias_value: str,
    model_id: str,
    settings_manager,
    engine_pool,
):
    exposed_ids = {
        eid.casefold() for eid in settings_manager.get_exposed_profile_model_ids()
    }
    if alias_value.casefold() in exposed_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Alias '{alias_value}' conflicts with an exposed profile model ID",
        )

    aliases = _model_aliases(settings_manager, exclude_model_id=model_id)
    for profile in settings_manager.list_profiles(model_id):
        if not profile.get("expose_as_model"):
            continue
        api_name = profile.get("api_name") or profile["name"]
        candidate_id = f"{alias_value}:{api_name}"
        _raise_if_profile_id_conflicts_model_id(
            candidate_id,
            model_id=model_id,
            engine_pool=engine_pool,
        )
        candidate_folded = candidate_id.casefold()
        if candidate_folded in aliases:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Alias '{alias_value}' would expose profile model ID "
                    f"'{candidate_id}', which conflicts with model alias "
                    f"for '{aliases[candidate_folded]}'"
                ),
            )
        other_exposed_ids = settings_manager.get_exposed_profile_model_ids(
            exclude_model_id=model_id,
            exclude_profile_name=profile["name"],
        )
        if candidate_id in other_exposed_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Alias '{alias_value}' would expose duplicate profile "
                    f"model ID '{candidate_id}'"
                ),
            )


def _validate_model_settings(entry, settings):
    from ..model_settings import validate_moe_expert_offload

    if settings.get("lora_adapter"):
        if getattr(entry, "engine_type", None) not in ("batched", "vlm"):
            raise HTTPException(
                status_code=400,
                detail="A LoRA adapter applies only to language and VLM models.",
            )
        conflict = lora_adapter_conflict(settings)
        if conflict:
            raise HTTPException(
                status_code=400,
                detail=f"A LoRA adapter cannot be combined with {conflict}.",
            )
    try:
        validate_moe_expert_offload(
            settings, model_type=getattr(entry, "config_model_type", None)
        )
        if settings.get("moe_expert_offload_enabled"):
            from ..patches.moe_offload_compat import moe_offload_compatibility

            supported, reason = moe_offload_compatibility(entry.model_path)
            if not supported:
                raise ValueError(reason)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if "a8_prefill_min_tokens" in settings:
        value = settings["a8_prefill_min_tokens"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise HTTPException(
                status_code=400, detail="A8 prefill min tokens must be at least 1."
            )
    if (
        settings.get("a8_prefill_enabled") or settings.get("qwen35_ane_prefill_enabled")
    ) and is_oqh_checkpoint(getattr(entry, "model_path", "") or ""):
        raise HTTPException(status_code=400, detail=_OQH_PREFILL_REASON)
    if settings.get("a8_prefill_enabled"):
        if not _oq_a8_model_supported(getattr(entry, "config_model_type", "")):
            raise HTTPException(
                status_code=400,
                detail=(
                    "A8 prefill is available only for Qwen3.5/3.6/3.8, "
                    "Qwen3.8-Flash-Next, DeepSeek V4.1, MiniMax M3, "
                    "Muse Glimmer and Mistral Large 5 models."
                ),
            )
        if settings.get("qwen35_ane_prefill_enabled"):
            raise HTTPException(
                status_code=400,
                detail="ANE prefill and A8 prefill cannot both be enabled.",
            )
    if any(key.startswith("qwen35_ane_prefill_") for key in settings):
        try:
            validate_ane_prefill(settings, entry.config_model_type)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    if entry.config_model_type == "k2_horizon":
        from ..patches.k2_horizon import validate_chat_template_kwargs

        kwargs = dict(settings.get("chat_template_kwargs") or {})
        if settings.get("enable_thinking") is not None:
            kwargs["enable_thinking"] = settings["enable_thinking"]
        validate_chat_template_kwargs(kwargs)

    if not _entry_is_diffusion_model(entry):
        # Use the same conflict rules and output-setting precedence as profile apply.
        resolved, _ = resolve_vlm_mtp_conflicts(settings)
        try:
            ModelSettings.from_dict(resolved)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/api/models/{model_id}/profiles")
async def list_model_profiles(
    model_id: str,
    is_admin: AdminDep,
):
    mgr = _require_settings_manager()
    _require_model(model_id)
    return {"profiles": mgr.list_profiles(model_id)}


@router.post("/api/models/{model_id}/profiles")
async def create_model_profile(
    model_id: str,
    request: CreateProfileRequest,
    is_admin: AdminDep,
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    # Profiles never carry the helper Mac; A8 checks need the model's own.
    helper = mgr.get_settings(model_id).prefill_helper_node_id
    settings = {"prefill_helper_node_id": helper, **(request.settings or {})}
    _validate_model_settings(entry, settings)
    # A profile that turns a feature on owns its draft: an exposed profile is
    # applied at request time, so its content must be loadable too. A profile
    # that only parks a draft stays editable unless it is exposed over a base
    # model that has the feature on.
    draft_problem = _profile_draft_problem(
        mgr, model_id, settings, request.expose_as_model
    )
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)
    engine_pool = _get_engine_pool()
    try:
        profile = mgr.save_profile(
            model_id=model_id,
            name=request.name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings or {},
            source_template=request.source_template,
            expose_as_model=request.expose_as_model,
            api_name=request.api_name,
            reserved_model_ids=(
                set(engine_pool.get_model_ids()) if engine_pool is not None else None
            ),
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    if request.also_save_as_template:
        _save_profile_template(
            mgr,
            request.name,
            request.display_name,
            request.description,
            request.settings or {},
        )
    if engine_pool is not None and hasattr(engine_pool, "sync_model_lora_adapters"):
        await engine_pool.sync_model_lora_adapters(model_id)
    return {"profile": profile}


@router.put("/api/models/{model_id}/profiles/{name}")
async def update_model_profile(
    model_id: str,
    name: str,
    request: UpdateProfileRequest,
    is_admin: AdminDep,
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    # Profiles never carry the helper Mac; A8 checks need the model's own.
    helper = mgr.get_settings(model_id).prefill_helper_node_id
    _validate_model_settings(
        entry, {"prefill_helper_node_id": helper, **(request.settings or {})}
    )
    stored = mgr.get_profile(model_id, name) or {}
    draft_problem = _profile_draft_problem(
        mgr,
        model_id,
        (
            (stored.get("settings") or {})
            if request.settings is None
            else request.settings
        ),
        (
            stored.get("expose_as_model")
            if request.expose_as_model is None
            else request.expose_as_model
        ),
    )
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)
    engine_pool = _get_engine_pool()
    try:
        updated = mgr.update_profile(
            model_id=model_id,
            name=name,
            new_name=request.new_name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings,
            source_template=request.source_template,
            expose_as_model=request.expose_as_model,
            api_name=request.api_name,
            reserved_model_ids=(
                set(engine_pool.get_model_ids()) if engine_pool is not None else None
            ),
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")

    if request.also_save_as_template and request.settings is not None:
        _save_profile_template(
            mgr,
            updated["name"],
            updated["display_name"],
            updated.get("description"),
            request.settings,
        )
    if engine_pool is not None and hasattr(engine_pool, "sync_model_lora_adapters"):
        await engine_pool.sync_model_lora_adapters(model_id)
    return {"profile": updated}


@router.delete("/api/models/{model_id}/profiles/{name}")
async def delete_model_profile(
    model_id: str,
    name: str,
    is_admin: AdminDep,
):
    mgr = _require_settings_manager()
    _require_model(model_id)
    if not mgr.delete_profile(model_id, name):
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    engine_pool = _get_engine_pool() if callable(_get_engine_pool) else None
    if engine_pool is not None and hasattr(engine_pool, "sync_model_lora_adapters"):
        await engine_pool.sync_model_lora_adapters(model_id)
    return {"deleted": True, "name": name}


@router.post("/api/models/{model_id}/profiles/{name}/apply")
async def apply_model_profile(
    model_id: str,
    name: str,
    is_admin: AdminDep,
):
    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    stored = mgr.get_profile(model_id, name)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    # The sanitizer sees the merged result, where every key is present, so the
    # profile's own fields are what decide whether this apply turns a feature
    # on. Without that gate an apply that never enables a feature would be
    # rejected by a draft directory the profile does not even name.
    touched = set(stored.get("settings") or {})
    is_diffusion_model = _entry_is_diffusion_model(entry)

    def sanitizer(settings):
        if is_diffusion_model:
            _sanitize_diffusion_settings_dict(settings)
        _validate_model_settings(entry, settings)
        draft_problem = _draft_usability_problem(settings, touched, entry)
        if draft_problem:
            raise HTTPException(status_code=422, detail=draft_problem)

    try:
        applied = mgr.apply_profile(model_id, name, settings_sanitizer=sanitizer)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if applied is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    if is_diffusion_model:
        _sanitize_diffusion_model_settings(applied)
        await asyncio.to_thread(mgr.set_settings, model_id, applied)
    return {"model_id": model_id, "settings": applied.to_dict()}


@router.post("/api/models/{model_id}/profile-templates/{name}/apply")
async def apply_model_template(
    model_id: str,
    name: str,
    is_admin: AdminDep,
):
    mgr = _require_settings_manager()
    entry = _require_model(model_id)

    def sanitizer(settings):
        if _entry_is_diffusion_model(entry):
            _sanitize_diffusion_settings_dict(settings)
        _validate_model_settings(entry, settings)

    try:
        applied = mgr.apply_template(model_id, name, settings_sanitizer=sanitizer)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if applied is None:
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"model_id": model_id, "settings": applied.to_dict()}


# =============================================================================
# Settings snapshots: reset / recipe / optimal
# =============================================================================

# Benchmark rows are compared at one fixed prompt length so PP numbers are
# comparable; 4096 has the most uploads carrying a settings snapshot.
OPTIMAL_CONTEXT_LENGTH = 4096
# Candidates shown per ranking (best PP, best TG); the user picks one.
OPTIMAL_CANDIDATES_PER_RANK = 3
_NOT_FOR_DIFFUSION = ("dflash", "specprefill", "vlm_mtp", "mtp")


def _installed_model_refs() -> list[tuple[str, str | None]]:
    pool = _get_engine_pool()
    if pool is None:
        return []
    return [
        (model_id, getattr(pool.get_entry(model_id), "model_path", None))
        for model_id in pool.get_model_ids()
    ]


def _resolve_draft(snapshot: dict, key: str, refs, *, use_path: bool) -> str | None:
    """Replace a draft reference with the installed id/path; return a problem."""
    value = snapshot.get(key)
    if not value:
        return f"{key} is required"
    model_id, model_path = resolve_draft_reference(value, refs)
    if model_id is None:
        return f"draft model '{value}' is not installed"
    snapshot[key] = (model_path or model_id) if use_path else model_id
    return None


def _vlm_mtp_recipe_problem(entry, draft_id: str) -> str | None:
    if entry.engine_type != "vlm":
        return "VLM MTP requires a VLM engine"
    draft_entry = _get_engine_pool().get_entry(draft_id)
    try:
        target = json.loads((Path(entry.model_path) / "config.json").read_text())
        draft = json.loads((Path(draft_entry.model_path) / "config.json").read_text())
    except (OSError, ValueError) as error:
        return f"cannot read VLM MTP model configuration: {error}"
    if not isinstance(target, dict) or not isinstance(draft, dict):
        return "VLM MTP model configurations must be JSON objects"
    target_type = str(target.get("model_type", "")).replace("-", "_").lower()
    draft_type = draft.get("model_type")
    if target_type in ("gemma4", "gemma4_unified", "gemma4_text"):
        compatible = draft_type in ("gemma4_assistant", "gemma4_unified_assistant")
    elif target_type.startswith(("qwen3_5", "qwen3_6", "qwen3_8")):
        compatible = draft_type == "qwen3_5_mtp"
    else:
        compatible = False
    if not compatible:
        return f"VLM MTP drafter '{draft_type}' is not compatible with '{target_type}'"
    target_text = target.get("text_config") or target
    draft_text = draft.get("text_config") or draft
    if not isinstance(target_text, dict) or not isinstance(draft_text, dict):
        return "VLM MTP text configurations must be JSON objects"
    for key in ("hidden_size", "vocab_size"):
        target_value = target_text.get(key)
        draft_value = (
            draft.get("backbone_hidden_size")
            if key == "hidden_size" and draft_type.startswith("gemma4")
            else draft_text.get(key)
        )
        if (
            target_value is not None
            and draft_value is not None
            and target_value != draft_value
        ):
            return f"VLM MTP target and drafter have different {key} values"
    return None


def _feature_problem(
    entry, group: FeatureGroup, snapshot: dict, refs, skipped: list
) -> str | None:
    """Return why ``group`` cannot run on ``entry``, patching ``snapshot`` in place.

    Draft references are rewritten to installed paths; that adjustment does
    not reject the group.
    """
    info = {
        "model_path": entry.model_path,
        "config_model_type": entry.config_model_type,
        "engine_type": entry.engine_type,
    }
    name = group.name
    if name in _NOT_FOR_DIFFUSION and _entry_is_diffusion_model(entry):
        return "not supported for diffusion models"
    if name == "dflash":
        if group_enabled(snapshot, group):
            ok, reason = _dflash_compat_for_model(info)
            if not ok:
                return reason or "DFlash is not available for this model"
            problem = _resolve_draft(
                snapshot, "dflash_draft_model", refs, use_path=True
            )
            if problem:
                return problem
        return None
    if name == "specprefill":
        return _resolve_draft(snapshot, "specprefill_draft_model", refs, use_path=True)
    if name == "vlm_mtp":
        problem = _resolve_draft(snapshot, "vlm_mtp_draft_model", refs, use_path=False)
        if problem:
            return problem
        return _vlm_mtp_recipe_problem(entry, snapshot["vlm_mtp_draft_model"])
    if name == "mtp":
        ok, reason = _mtp_compat_for_model(info)
        if not ok:
            return reason or "Lightning MTP is not available for this model"
        for key in ("mtp_adaptive_max_depth", "mtp_fixed_depth"):
            depth = snapshot.get(key)
            if depth is not None and (
                isinstance(depth, bool)
                or not isinstance(depth, int)
                or not 1 <= depth <= MAX_LIGHTNING_MTP_DRAFT_TOKENS
            ):
                snapshot.pop(key, None)
        return None
    if name in ("turboquant", "index_cache"):
        is_paro, reason = _paroquant_compat_for_model(info)
        return reason if is_paro else None
    if name in ("ane_prefill", "a8_prefill") and is_oqh_checkpoint(entry.model_path):
        return _OQH_PREFILL_REASON
    if name == "ane_prefill":
        try:
            validate_ane_prefill(snapshot, entry.config_model_type)
        except ValueError as error:
            return str(error)
        return _ane_prefill_budget_error(snapshot, entry.config_model_type)
    if name == "a8_prefill":
        if not _oq_a8_model_supported(entry.config_model_type):
            return (
                "A8 prefill is available only for Qwen3.5/3.6/3.8, "
                "Qwen3.8-Flash-Next, DeepSeek V4.1, MiniMax M3, "
                "Muse Glimmer and Mistral Large 5 models."
            )
        if not _oq_a8_kernels_available() and not snapshot.get(
            "prefill_helper_node_id"
        ):
            return (
                "A8 prefill needs the native prefill kernels and a Metal "
                "device with native INT8 tensor operations."
            )
        return None
    if name == "moe_expert_offload":
        try:
            validate_moe_expert_offload(snapshot, model_type=entry.config_model_type)
        except ValueError as error:
            return str(error)
        supported, reason = moe_offload_compatibility(entry.model_path)
        return None if supported else (reason or "not supported for this model")
    return None


def _note_conflict(feature: str, conflicts: list, skipped: list) -> None:
    if conflicts:
        skipped.append(
            {
                "feature": feature,
                "reason": f"cannot be combined with {', '.join(conflicts)}",
            }
        )


async def _apply_settings_snapshot(
    entry, model_id: str, snapshot: dict, *, reset: bool = False
) -> dict:
    """Replace a model's settings with a snapshot and persist through the PUT path.

    Scoped fields the snapshot does not name fall back to their defaults, so
    the result matches the environment the snapshot came from. Features this
    install cannot run are dropped and reported in ``skipped``. ``reset``
    applies the model's recommended sampling settings over every settings
    field, so the model returns to the values it started with.
    """
    mgr = _require_settings_manager()
    skipped: list[dict] = []
    if reset:
        cleaned = _get_engine_pool().recommended_sampling_settings(entry)
        scope = set(ALL_FIELDS) & set(ModelSettingsRequest.model_fields)
    else:
        cleaned = clean_snapshot(snapshot)
        if not cleaned:
            raise HTTPException(
                status_code=400, detail="Recipe contains no applicable settings"
            )
        refs = _installed_model_refs()
        for group in FEATURE_GROUPS:
            # Inactive controls can still require local validation.
            if not group_enabled(cleaned, group) and group.name != "ane_prefill":
                continue
            try:
                reason = _feature_problem(entry, group, cleaned, refs, skipped)
            except (TypeError, ValueError) as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            if reason is None:
                continue
            cleaned = drop_group(cleaned, group)
            skipped.append({"feature": group.name, "reason": reason})
        scope = recipe_scope(cleaned, UPLOADED_SETTING_FIELDS)

    current = mgr.get_settings(model_id).to_dict()
    candidate = build_candidate(current, cleaned, scope)
    if _entry_is_diffusion_model(entry):
        _sanitize_diffusion_settings_dict(candidate)
    candidate, conflicts = resolve_vlm_mtp_conflicts(candidate)
    _note_conflict("vlm_mtp", conflicts, skipped)
    candidate, conflicts = resolve_qwen35_prefill_conflicts(candidate)
    _note_conflict("a8_prefill", conflicts, skipped)
    candidate, conflicts = resolve_lora_conflicts(candidate)
    for name in conflicts:
        feature = name.removesuffix("_enabled").removesuffix("_node_id")
        _note_conflict(feature, ["lora_adapter"], skipped)
    try:
        ModelSettings.from_dict(candidate)
        _validate_model_settings(entry, candidate)
        diff = settings_diff(candidate, current, scope)
        request = ModelSettingsRequest(**diff)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if diff:
        result = await update_model_settings(model_id, request, is_admin=True)
    else:
        result = {
            "success": True,
            "model_id": model_id,
            "settings": current,
            "model_type": entry.model_type,
            "engine_type": entry.engine_type,
            "requires_reload": False,
            "auto_unloaded": False,
            "auto_reloaded": False,
            "reload_deferred": False,
        }
    if reset:
        # Metadata the PUT contract does not carry.
        settings = mgr.get_settings(model_id)
        settings.display_name = None
        settings.description = None
        settings.active_profile_name = None
        await asyncio.to_thread(mgr.set_settings, model_id, settings)
        result["settings"] = settings.to_dict()
    saved = result["settings"]
    applied = {
        key: saved.get(key, DEFAULTS[key])
        for key in sorted(ALL_FIELDS if reset else scope)
    }
    return {
        **result,
        "applied": applied,
        "skipped": skipped,
        "changed": saved != current,
    }


async def _fetch_omlx_ai(url: str, params: dict | None = None) -> dict:
    """GET JSON from omlx.ai through the server; failures surface as 502."""
    try:
        resp = await asyncio.to_thread(requests.get, url, params=params, timeout=10)
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"omlx.ai lookup failed: {error}"
        ) from error
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=_sanitize_upload_error(resp))
    try:
        data = resp.json()
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Invalid JSON from omlx.ai: {error}"
        ) from error
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="Unexpected response from omlx.ai")
    return data


def _candidate_summary(row: dict) -> dict:
    return {
        "benchmark_id": row.get("id"),
        "benchmark_url": row.get("url"),
        "pp_tps": row.get("pp_tps"),
        "tg_tps": row.get("tg_tps"),
        "quantization": row.get("quantization"),
        "omlx_version": row.get("omlx_version"),
        "created_at": row.get("created_at"),
        "context_profile": row.get("context_profile"),
        "memory_gb": row.get("memory_gb"),
    }


@router.post("/api/models/{model_id}/settings/reset")
async def reset_model_settings(
    model_id: str,
    is_admin: AdminDep,
):
    """Return every setting of a model to the value it starts with."""
    entry = _require_model(model_id)
    return await _apply_settings_snapshot(entry, model_id, {}, reset=True)


@router.post("/api/models/{model_id}/settings/recipe")
async def apply_settings_recipe(
    model_id: str,
    request: ApplyRecipeRequest,
    is_admin: AdminDep,
):
    """Decode a pasted recipe and apply it, dropping features this install lacks."""
    entry = _require_model(model_id)
    try:
        snapshot = decode_recipe(request.recipe)
    except RecipeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return await _apply_settings_snapshot(entry, model_id, snapshot)


@router.get("/api/models/{model_id}/settings/optimal")
async def list_optimal_candidates(
    model_id: str,
    is_admin: AdminDep,
):
    """Best omlx.ai benchmarks for this chip and model, by PP and by TG.

    Rows from the same chip with the same or less memory qualify, since they
    reproduce on this machine. The lookup is proxied through the server like
    the preset refresh so the browser does not depend on omlx.ai CORS
    headers. Only rows carrying a settings snapshot are returned; the user
    picks one to apply.
    """
    _require_model(model_id)
    device = await asyncio.to_thread(_local_device_info)
    chip_name = device["chip_name"]
    chip_variant = device["chip_variant"] or ""
    model_name = _upload_model_name(model_id)
    groups: dict[str, list[dict]] = {}
    for sort in ("pp", "tg"):
        params = {
            "chip": chip_name,
            "variant": chip_variant,
            "memory_gb": device["memory_gb"],
            "model": model_name,
            "context": OPTIMAL_CONTEXT_LENGTH,
            "limit": OPTIMAL_CANDIDATES_PER_RANK,
            "sort": sort,
        }
        data = await _fetch_omlx_ai(OMLX_AI_BEST_URL, params)
        rows = data.get("results") or []
        groups[sort] = [
            _candidate_summary(row)
            for row in rows
            if isinstance(row, dict) and row.get("id")
        ]
    found = bool(groups["pp"] or groups["tg"])
    return {
        "found": found,
        "model_name": model_name,
        "device": {
            "chip_name": chip_name,
            "chip_variant": chip_variant,
            "memory_gb": device["memory_gb"],
        },
        "context_length": OPTIMAL_CONTEXT_LENGTH,
        "by_pp": groups["pp"],
        "by_tg": groups["tg"],
        "search_url": search_url(
            chip_name,
            chip_variant,
            model_name,
            OPTIMAL_CONTEXT_LENGTH,
            device["memory_gb"],
        ),
    }


@router.post("/api/models/{model_id}/settings/optimal")
async def apply_optimal_settings(
    model_id: str,
    request: ApplyOptimalRequest,
    is_admin: AdminDep,
):
    """Apply the settings snapshot of one omlx.ai benchmark result."""
    entry = _require_model(model_id)
    row = await _fetch_omlx_ai(f"{OMLX_AI_API_URL}/{request.benchmark_id}")
    snapshot = row.get("model_settings")
    if not isinstance(snapshot, dict) or not snapshot:
        raise HTTPException(
            status_code=400, detail="This benchmark result has no settings snapshot"
        )
    applied = await _apply_settings_snapshot(entry, model_id, snapshot)
    summary = _candidate_summary(row)
    summary["benchmark_url"] = (
        f"https://omlx.ai/benchmarks/performance/{request.benchmark_id}"
    )
    return {**summary, **applied}


@router.get("/api/profile-fields")
async def get_profile_fields(is_admin: AdminDep):
    from ..model_profiles import (
        MODEL_SPECIFIC_PROFILE_FIELDS,
        UNIVERSAL_PROFILE_FIELDS,
    )

    return {
        "universal": list(UNIVERSAL_PROFILE_FIELDS),
        "model_specific": list(MODEL_SPECIFIC_PROFILE_FIELDS),
    }


@router.get("/api/profile-templates")
async def list_templates(is_admin: AdminDep):
    mgr = _require_settings_manager()
    return {"templates": mgr.list_templates()}


@router.post("/api/profile-templates")
async def create_template(
    request: CreateTemplateRequest,
    is_admin: AdminDep,
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    try:
        tmpl = mgr.save_template(
            name=request.name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings or {},
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"template": tmpl}


@router.put("/api/profile-templates/{name}")
async def update_template(
    name: str,
    request: UpdateTemplateRequest,
    is_admin: AdminDep,
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    try:
        updated = mgr.update_template(
            name=name,
            new_name=request.new_name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings,
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"template": updated}


@router.delete("/api/profile-templates/{name}")
async def delete_template(
    name: str,
    is_admin: AdminDep,
):
    mgr = _require_settings_manager()
    if not mgr.delete_template(name):
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"deleted": True, "name": name}


# =============================================================================
# Preset refresh (proxy to omlx.ai to avoid CORS)
# =============================================================================


@router.post("/api/presets/refresh")
async def refresh_presets(is_admin: AdminDep):
    """Fetch the latest preset bundle from omlx.ai and return it.

    The client uses this instead of fetching omlx.ai directly so we do not
    depend on CORS headers on the remote host. Any failure is surfaced as 502
    so the client can silently fall back to the bundled presets.
    """
    try:
        resp = await asyncio.to_thread(
            requests.get,
            PRESET_REMOTE_URL,
            timeout=10,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Fetch failed: {e}")
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Remote returned {resp.status_code}",
        )
    try:
        return resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Invalid JSON: {e}")


@router.get("/api/models/{model_id}/generation_config")
async def get_generation_config(
    model_id: str,
    is_admin: AdminDep,
):
    """
    Read model config files and return recommended defaults.

    Returns the sampling settings a new model starts with (see
    EnginePool.recommended_sampling_settings) and reads config.json for
    max_context_window (max_position_embeddings).

    Args:
        model_id: The model identifier.

    Returns:
        JSON with recommended parameters from the model's config files.

    Raises:
        HTTPException: 404 if model not found or no config files exist.
    """
    import json as json_module

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    model_path = Path(entry.model_path)
    result = engine_pool.recommended_sampling_settings(entry)

    # Read config.json for max_position_embeddings → max_context_window
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                model_config = json_module.load(f)

            max_pos = (
                model_config.get("max_position_embeddings")
                or model_config.get("max_seq_len")
                or model_config.get("seq_length")
                or model_config.get("n_positions")
            )

            # Nested config fallback (VLM, MoE models like Qwen3.5, GLM-4V)
            if not max_pos:
                text_config = model_config.get("text_config", {})
                if isinstance(text_config, dict):
                    max_pos = (
                        text_config.get("max_position_embeddings")
                        or text_config.get("max_seq_len")
                        or text_config.get("seq_length")
                        or text_config.get("n_positions")
                    )

            if max_pos and isinstance(max_pos, int):
                result["max_context_window"] = max_pos

        except (json_module.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to parse config.json for {model_id}: {e}")

    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"No config files with defaults found for {model_id}",
        )

    return result


# =============================================================================
# Global Settings API Routes
# =============================================================================


@router.get("/api/server-info")
async def get_server_info(is_admin: AdminDep):
    """Return server connectivity metadata for the dashboard.

    Provides the configured host, port, and the list of user-facing
    aliases (hostnames/IPs) that the dashboard can use to render
    selectable API URL hints.

    Returns:
        JSON object with ``host``, ``port``, and ``aliases``.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    from ..utils.network import detect_server_aliases

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    configured = list(global_settings.server.server_aliases)
    if configured:
        aliases = configured
    else:
        # Fall back to live detection if persisted list is empty.
        aliases = detect_server_aliases(host=global_settings.server.host)

    return {
        "host": global_settings.server.host,
        "port": global_settings.server.port,
        "aliases": aliases,
    }


def _schedule_self_terminate(delay: float = 0.5) -> None:
    """Schedule ``os.kill(getpid(), SIGTERM)`` on the running loop.

    Extracted from the restart handler so tests can patch this seam
    instead of mocking ``asyncio.get_running_loop`` globally (which
    interferes with FastAPI's TestClient portal).
    """
    pid = os.getpid()

    def _kill() -> None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            # Already exited (e.g. concurrent SIGTERM) — nothing to do.
            pass
        except Exception:  # pragma: no cover — best-effort signal.
            logger.exception("Failed to self-terminate for restart")

    asyncio.get_running_loop().call_later(delay, _kill)


@router.post("/api/server/restart")
async def restart_server(is_admin: AdminDep):
    """Trigger a server restart via the menubar supervisor.

    The handler does not perform the restart itself — it returns 202 and
    schedules ``os.kill(os.getpid(), SIGTERM)`` 500ms after the response
    is queued. The menubar app's ``ServerManager._health_check_loop``
    detects the process exit and respawns the server with a short
    backoff (~5s).

    Gated by the ``OMLX_SUPERVISED`` environment variable so plain
    ``omlx serve`` (no supervisor) returns 503 rather than killing the
    server with no respawn path.
    """
    supervisor = os.environ.get("OMLX_SUPERVISED")
    if not supervisor:
        raise HTTPException(
            status_code=503,
            detail=(
                "Server is not running under a supervisor that can "
                "respawn it. Restart unavailable — use the menu bar "
                "app's Restart, or restart from your shell."
            ),
        )

    _schedule_self_terminate(0.5)
    logger.warning("Server restart requested (supervisor=%s)", supervisor)

    # 5s backoff in ServerManager + ~1-2s startup = ~7s downtime budget.
    return JSONResponse(
        status_code=202,
        content={
            "status": "restarting",
            "supervisor": supervisor,
            "expected_downtime_seconds": 7,
        },
    )


@router.get("/api/global-settings")
async def get_global_settings(is_admin: AdminDep):
    """
    Get current global server settings.

    Returns the full global settings including server, model, scheduler,
    cache, and MCP configurations.

    Returns:
        JSON object with global settings.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    global_settings = _get_global_settings()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # The first look at a launcher runs it once; keep that off the loop.
    await asyncio.to_thread(
        find_splash_binary, global_settings.integrations.splash_path
    )
    return _global_settings_response(global_settings)


@router.get("/api/global-settings/defaults")
async def get_global_settings_defaults(is_admin: AdminDep):
    """Return factory defaults without reading overrides or changing saved settings."""
    from ..settings import GlobalSettings

    current = _get_global_settings()
    if current is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    defaults = GlobalSettings(base_path=current.base_path)
    response = _global_settings_response(defaults)
    response["cache"]["ssd_cache_max_size"] = defaults.cache.ssd_cache_max_size
    return response


def _splash_status(global_settings) -> dict:
    """The Splash launcher oMLX would run, and the models it serves now."""
    binary, reason = find_splash_binary(global_settings.integrations.splash_path)
    models = []
    try:
        engine_pool = _get_engine_pool() if _get_engine_pool is not None else None
    except HTTPException:  # the server has not created the pool yet
        engine_pool = None
    entries = getattr(engine_pool, "_entries", None) or {}
    for model_id, entry in list(entries.items()):
        engine = getattr(entry, "engine", None)
        if not isinstance(engine, SplashEngine):
            continue
        stats = engine.get_stats()
        models.append(
            {
                "id": model_id,
                "memory_bytes": stats["process_memory_bytes"],
                "memory_budget_bytes": stats["memory_budget_bytes"],
                "log_path": stats["log_path"],
            }
        )
    return {
        "available": binary is not None,
        "path": str(binary.path) if binary else None,
        "auto_detected": binary.auto_detected if binary else None,
        "version": binary.version if binary else None,
        "label": binary.label if binary else None,
        "reason": reason,
        "install_hint": SPLASH_INSTALL_HINT,
        "models": models,
    }


def _transformers_status(global_settings) -> dict:
    runtime = torch_runtime(global_settings.base_path)
    enabled = global_settings.integrations.transformers_engine_enabled
    loaded = pytorch_version()
    latest = latest_transformers(global_settings.base_path)
    latest_status = latest.status()
    wanted = (
        latest_status["version"]
        if global_settings.integrations.latest_transformers_enabled
        else None
    )
    return {
        "torch_version": loaded,
        "restart_required": (enabled and loaded is None and runtime.installed())
        or (not enabled and runtime.active),
        "runtime": runtime.status(),
        "latest": {
            **latest_status,
            "restart_required": wanted != latest.active_version,
        },
    }


def _require_global_settings():
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return global_settings


@router.get("/api/transformers-runtime")
async def get_transformers_runtime(is_admin: AdminDep):
    """Status of the PyTorch runtime the Transformers engine runs on."""
    return _transformers_status(_require_global_settings())


@router.post("/api/transformers-runtime/download")
async def download_transformers_runtime(is_admin: AdminDep):
    """Start downloading the PyTorch runtime; poll the status for progress."""
    global_settings = _require_global_settings()
    torch_runtime(global_settings.base_path).start_install()
    return _transformers_status(global_settings)


@router.delete("/api/transformers-runtime")
async def remove_transformers_runtime(is_admin: AdminDep):
    """Delete the PyTorch runtime, and turn the engine off when no PyTorch is
    left to run it."""
    global_settings = _require_global_settings()
    runtime = torch_runtime(global_settings.base_path)
    if runtime.installing():
        raise HTTPException(
            status_code=409, detail="The PyTorch runtime is still downloading"
        )
    if runtime.active:
        raise HTTPException(
            status_code=409,
            detail="The server is using the PyTorch runtime. Turn off the "
            "Transformers engine and restart the server before removing it",
        )
    await asyncio.to_thread(runtime.remove)
    if (
        global_settings.integrations.transformers_engine_enabled
        and pytorch_version() is None
    ):
        global_settings.integrations.transformers_engine_enabled = False
        await _save_global_settings_async(global_settings)
    return _transformers_status(global_settings)


class LatestTransformersRequest(BaseModel):
    version: str | None = None


@router.get("/api/transformers-runtime/latest/pypi")
async def get_latest_transformers_on_pypi(is_admin: AdminDep):
    """The latest stable transformers on PyPI."""
    latest = latest_transformers(_require_global_settings().base_path)
    try:
        return await asyncio.to_thread(latest.latest_on_pypi)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=502, detail=f"PyPI: {exc}") from exc


@router.post("/api/transformers-runtime/latest/download")
async def download_latest_transformers(
    request: LatestTransformersRequest | None = None,
    *,
    is_admin: AdminDep,
):
    """Start downloading the latest transformers, or ``version``, with the
    dependencies the bundle does not satisfy; poll the status for progress."""
    global_settings = _require_global_settings()
    version = request.version if request else None
    if version is not None:
        try:
            version = str(Version(version))
        except InvalidVersion as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    latest_transformers(global_settings.base_path).start_install(version)
    return _transformers_status(global_settings)


@router.delete("/api/transformers-runtime/latest")
async def remove_latest_transformers(is_admin: AdminDep):
    """Delete the downloaded transformers the server is not using, and turn
    the option off when none is left."""
    global_settings = _require_global_settings()
    latest = latest_transformers(global_settings.base_path)
    if latest.installing():
        raise HTTPException(status_code=409, detail="transformers is still downloading")
    installed = latest.installed()
    if installed and installed["version"] == latest.active_version:
        raise HTTPException(
            status_code=409,
            detail="The server is using this transformers. Turn off latest "
            "transformers and restart the server before removing it",
        )
    await asyncio.to_thread(latest.remove)
    if (
        global_settings.integrations.latest_transformers_enabled
        and latest.installed() is None
    ):
        global_settings.integrations.latest_transformers_enabled = False
        await _save_global_settings_async(global_settings)
    return _transformers_status(global_settings)


def _copy_attrs(
    obj, attrs: tuple[str, ...], defaults: dict[str, Any] | None = None
) -> dict[str, Any]:
    out = {}
    for attr in attrs:
        if defaults and attr in defaults:
            out[attr] = getattr(obj, attr, defaults[attr])
        else:
            out[attr] = getattr(obj, attr)
    return out


def _recommended_max_memory_bytes() -> int:
    global_settings = _get_global_settings() if _get_global_settings else None
    budget, _ = model_recommender.active_memory_budget(
        getattr(global_settings, "memory", None)
    )
    if budget.usable > 0:
        return budget.usable
    total_bytes = get_system_memory_info()["total_bytes"]
    return int(total_bytes * 0.75) if total_bytes > 0 else 16 * 1024**3


def _global_settings_response(global_settings):
    from ..settings import get_auto_ssd_cache_size

    memory_info = get_system_memory_info()
    budget, memory_binding_limit = model_recommender.active_memory_budget(
        getattr(global_settings, "memory", None)
    )
    cache_dir = global_settings.cache.ssd_cache_dir or str(
        global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
    )
    disk_info = get_ssd_disk_info(cache_dir)
    server_state = _get_server_state() if _get_server_state is not None else None

    server_dict = _copy_attrs(
        global_settings.server,
        (
            "host",
            "port",
            "log_level",
            "sse_keepalive_mode",
            "json_keepalive_mode",
            "auto_start_on_launch",
            "burst_decode_mode",
            "max_audio_upload_size",
            "preserve_mid_system_cache",
            "gpu_keep_warm_interval",
            "gpu_keep_warm_idle_window",
            "distributed_inference_enabled",
        ),
        defaults={
            "json_keepalive_mode": "off",
            "preserve_mid_system_cache": True,
            "gpu_keep_warm_interval": 0.5,
            "gpu_keep_warm_idle_window": 300.0,
            "distributed_inference_enabled": False,
        },
    )
    server_dict["server_aliases"] = list(global_settings.server.server_aliases)
    server_dict["distributed_inference_active"] = bool(
        server_state is not None
        and getattr(server_state, "distributed_inference_enabled", False)
    )

    cache_dict = _copy_attrs(
        global_settings.cache,
        (
            "enabled",
            "ssd_cache_max_size",
            "hot_cache_only",
            "hot_cache_write_through",
            "ane_compile_cache",
            "gdn_ssd_pending_max_size",
            "hot_cache_max_size",
            "initial_cache_blocks",
        ),
    )
    cache_dict.update(
        {
            "ssd_cache_dir": cache_dir,
            "ssd_cache_unavailable": global_settings.cache.is_ssd_cache_dir_unavailable(),
            "ssd_cache_auto_size_bytes": get_auto_ssd_cache_size(Path(cache_dir)),
            "gdn_snapshot_storage": global_settings.cache.get_gdn_snapshot_storage(),
            "gdn_ssd_split_enabled": global_settings.cache.get_gdn_ssd_split_enabled(),
            "gdn_sidecar_precision": global_settings.cache.gdn_sidecar_state_dtype,
        }
    )

    return {
        "base_path": str(global_settings.base_path),
        "server": server_dict,
        "model": {
            "model_dirs": [
                str(d)
                for d in global_settings.model.get_model_dirs(global_settings.base_path)
            ],
            "model_dir": str(
                global_settings.model.get_model_dir(global_settings.base_path)
            ),
            "effective_model_dirs": [
                str(d) for d in global_settings.get_effective_model_dirs()
            ],
            "model_fallback": global_settings.model.model_fallback,
            "hide_helper_models": global_settings.model.hide_helper_models,
            "single_model_mode": global_settings.model.single_model_mode,
            "ollama_models_enabled": global_settings.model.ollama_models_enabled,
            "ollama_models_path": str(global_settings.get_ollama_models_dir()),
            "ollama_models_exists": global_settings.get_ollama_models_dir().is_dir(),
            "lmstudio_models_enabled": global_settings.model.lmstudio_models_enabled,
            "lmstudio_models_path": str(global_settings.get_lmstudio_models_dir()),
            "lmstudio_models_exists": global_settings.get_lmstudio_models_dir().is_dir(),
        },
        "memory": _copy_attrs(
            global_settings.memory,
            (
                "prefill_memory_guard",
                "memory_guard_tier",
                "memory_guard_custom_ceiling_gb",
            ),
        ),
        "scheduler": _copy_attrs(
            global_settings.scheduler,
            (
                "max_concurrent_requests",
                "embedding_batch_size",
                "chunked_prefill",
                "prefill_priority",
                "concurrent_priority",
                "decode_fairness",
            ),
        ),
        "cache": cache_dict,
        "mcp": _copy_attrs(global_settings.mcp, ("config_path", "expose_tools")),
        "usage": {"usage_history": global_settings.usage.usage_history},
        "logging": {"save_to_disk": global_settings.logging.save_to_disk},
        "huggingface": {
            "endpoint": global_settings.huggingface.endpoint,
            "hf_cache_enabled": global_settings.huggingface.hf_cache_enabled,
            "token_set": bool(global_settings.huggingface.token),
            "hf_cache_path": str(global_settings.get_hf_cache_dir()),
        },
        "modelscope": {"endpoint": global_settings.modelscope.endpoint},
        "network": _copy_attrs(
            global_settings.network,
            ("http_proxy", "https_proxy", "no_proxy", "ca_bundle"),
        ),
        "tls": _copy_attrs(
            global_settings.tls, ("enabled", "port", "cert_file", "key_file")
        ),
        "sampling": _copy_attrs(
            global_settings.sampling,
            (
                "max_context_window",
                "max_context_window_policy",
                "max_tokens",
                "temperature",
                "top_p",
                "top_k",
                "repetition_penalty",
            ),
        ),
        "auth": {
            "api_key_set": bool(global_settings.auth.api_key),
            "skip_api_key_verification": global_settings.auth.skip_api_key_verification,
            "allow_unauthenticated_inference": global_settings.auth.allow_unauthenticated_inference,
            "sub_keys": [sk.to_dict() for sk in global_settings.auth.sub_keys],
        },
        "claude_code": _copy_attrs(
            global_settings.claude_code,
            ("mode", "opus_model", "sonnet_model", "haiku_model", "desktop_enabled"),
        ),
        "integrations": {
            **_copy_attrs(
                global_settings.integrations,
                (
                    "codex_model",
                    "opencode_model",
                    "openclaw_model",
                    "hermes_model",
                    "pi_model",
                    "vibe_model",
                    "copilot_model",
                    "dsh_model",
                    "openclaw_tools_profile",
                    "markitdown_enabled",
                    "markitdown_expose_model",
                    "markitdown_max_file_size_mb",
                    "markitdown_max_files_per_request",
                    "markitdown_pdf_processing_engine",
                    "macos_say_enabled",
                    "web_search_provider",
                    "web_search_brave_api_key",
                    "web_search_searxng_url",
                    "web_search_ddgs_backends",
                    "web_search_max_results",
                    "web_search_content_mode",
                    "web_search_content_truncate",
                    "web_search_content_max_chars",
                    "splash_path",
                    "splash_kv_format",
                    "splash_activations",
                    "splash_max_memory_gb",
                    "splash_ssd_cache_gb",
                    "splash_sparse_kv_memory_gb",
                    "splash_ane_prefill",
                    "splash_max_concurrent_requests",
                    "splash_exact_cached_states",
                    "transformers_engine_enabled",
                    "latest_transformers_enabled",
                ),
            ),
            "markitdown_attachments": markitdown_attachment_capabilities(
                global_settings
            ),
        },
        "external_engines": {
            "splash": _splash_status(global_settings),
            "transformers": _transformers_status(global_settings),
        },
        "system": {
            "total_memory_bytes": memory_info["total_bytes"],
            "total_memory": memory_info["total_formatted"],
            "auto_model_memory": memory_info["auto_limit_formatted"],
            "usable_memory_bytes": budget.usable,
            "usable_memory_formatted": (
                format_size(budget.usable) if budget.usable > 0 else ""
            ),
            "memory_ceiling_bytes": budget.ceiling,
            "memory_binding_limit": memory_binding_limit,
            **{
                k: memory_info[k]
                for k in (
                    "available_bytes",
                    "omlx_phys_footprint_bytes",
                    "free_memory_bytes",
                    "inactive_memory_bytes",
                    "active_memory_bytes",
                    "iogpu_wired_limit_bytes",
                    "omlx_wired_limit_request_bytes",
                    "memory_guard_preview",
                )
            },
            "ssd_total_bytes": disk_info["total_bytes"],
            "ssd_total": disk_info["total_formatted"],
        },
        "ui": _copy_attrs(
            global_settings.ui, ("language", "dashboard_layout", "custom_theme")
        ),
        "idle_timeout": {
            "idle_timeout_seconds": global_settings.idle_timeout.idle_timeout_seconds,
        },
    }


def _extract_engine_handles(engine) -> tuple[Any, Any]:
    """Return (scheduler, core) for a pool entry's engine."""
    async_core = getattr(engine, "_engine", None)
    core = getattr(async_core, "engine", None) if async_core is not None else None
    scheduler = getattr(core, "scheduler", None) if core is not None else None
    if scheduler is None:
        scheduler = getattr(engine, "scheduler", None)
    return scheduler, core


def _iter_pool_cores(pool):
    if pool is None:
        return
    for entry in pool._entries.values():
        if entry is None or entry.engine is None:
            continue
        scheduler, core = _extract_engine_handles(entry.engine)
        if core is not None:
            yield core, scheduler, getattr(core, "config", None)


def _sync_env_vars(env_keys: tuple[str, ...], value: str) -> None:
    for key in env_keys:
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)


_GLOBAL_SIMPLE_FIELDS: tuple[tuple[str, str, str, str | None, Any], ...] = (
    ("host", "server", "host", None, None),
    ("port", "server", "port", None, None),
    (
        "auto_start_on_launch",
        "server",
        "auto_start_on_launch",
        "auto_start_on_launch",
        None,
    ),
    (
        "preserve_mid_system_cache",
        "server",
        "preserve_mid_system_cache",
        "preserve_mid_system_cache",
        None,
    ),
    (
        "distributed_inference_enabled",
        "server",
        "distributed_inference_enabled",
        None,
        None,
    ),
    ("model_fallback", "model", "model_fallback", "model_fallback", None),
    ("hide_helper_models", "model", "hide_helper_models", "hide_helper_models", None),
    ("mcp_expose_tools", "mcp", "expose_tools", "mcp_expose_tools", None),
    ("ui_language", "ui", "language", "ui_language", None),
    (
        "skip_api_key_verification",
        "auth",
        "skip_api_key_verification",
        "skip_api_key_verification",
        None,
    ),
    ("tls_enabled", "tls", "enabled", None, None),
    ("tls_port", "tls", "port", None, None),
    ("tls_cert_file", "tls", "cert_file", None, normalize_tls_path),
    ("tls_key_file", "tls", "key_file", None, normalize_tls_path),
    ("save_logs_to_disk", "logging", "save_to_disk", None, None),
)

_GLOBAL_ENV_SPECS: tuple[tuple[str, str, str, tuple[str, ...], str | None], ...] = (
    ("hf_endpoint", "huggingface", "endpoint", ("HF_ENDPOINT",), "hf_endpoint"),
    ("hf_token", "huggingface", "token", ("HF_TOKEN",), "hf_token"),
    ("ms_endpoint", "modelscope", "endpoint", ("MODELSCOPE_DOMAIN",), "ms_endpoint"),
    ("network_http_proxy", "network", "http_proxy", ("HTTP_PROXY", "http_proxy"), None),
    (
        "network_https_proxy",
        "network",
        "https_proxy",
        ("HTTPS_PROXY", "https_proxy"),
        None,
    ),
    ("network_no_proxy", "network", "no_proxy", ("NO_PROXY", "no_proxy"), None),
    (
        "network_ca_bundle",
        "network",
        "ca_bundle",
        ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"),
        None,
    ),
)

_GLOBAL_SAMPLING_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("sampling_max_context_window", "max_context_window", False),
    ("sampling_max_context_window_policy", "max_context_window_policy", True),
    ("sampling_max_tokens", "max_tokens", False),
    ("sampling_temperature", "temperature", False),
    ("sampling_top_p", "top_p", False),
    ("sampling_top_k", "top_k", False),
    ("sampling_repetition_penalty", "repetition_penalty", False),
)

_GLOBAL_CLAUDE_CODE_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("claude_code_mode", "mode", False),
    ("claude_code_opus_model", "opus_model", True),
    ("claude_code_sonnet_model", "sonnet_model", True),
    ("claude_code_haiku_model", "haiku_model", True),
)

_GLOBAL_INTEGRATION_PASSTHROUGH: tuple[tuple[str, str], ...] = (
    ("integrations_copilot_model", "copilot_model"),
    ("integrations_codex_model", "codex_model"),
    ("integrations_opencode_model", "opencode_model"),
    ("integrations_openclaw_model", "openclaw_model"),
    ("integrations_hermes_model", "hermes_model"),
    ("integrations_pi_model", "pi_model"),
    ("integrations_vibe_model", "vibe_model"),
    ("integrations_dsh_model", "dsh_model"),
    ("integrations_openclaw_tools_profile", "openclaw_tools_profile"),
)

_GLOBAL_INTEGRATION_BOOLS: tuple[tuple[str, str], ...] = (
    ("splash_ane_prefill", "splash_ane_prefill"),
    ("splash_exact_cached_states", "splash_exact_cached_states"),
    ("markitdown_enabled", "markitdown_enabled"),
    ("macos_say_enabled", "macos_say_enabled"),
    ("markitdown_expose_model", "markitdown_expose_model"),
    ("web_search_content_truncate", "web_search_content_truncate"),
)

_GLOBAL_CACHE_SIMPLE_FIELDS: tuple[tuple[str, str], ...] = (
    ("cache_enabled", "enabled"),
    ("ssd_cache_max_size", "ssd_cache_max_size"),
    ("hot_cache_only", "hot_cache_only"),
    ("hot_cache_write_through", "hot_cache_write_through"),
    ("gdn_ssd_pending_max_size", "gdn_ssd_pending_max_size"),
    ("hot_cache_max_size", "hot_cache_max_size"),
    ("initial_cache_blocks", "initial_cache_blocks"),
)


def _normalize_web_search_url(value: str | None) -> str:
    url = (value or "").strip().rstrip("/")
    if url and not url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail="web_search_searxng_url must start with http:// or https://",
        )
    return url


def _normalize_ddgs_backends(value: str | None) -> str:
    requested = [b.strip().lower() for b in (value or "").split(",") if b.strip()]
    unknown = [b for b in requested if b not in DDGS_TEXT_BACKENDS]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail="web_search_ddgs_backends contains unknown engines: "
            + ", ".join(unknown),
        )
    return ",".join(dict.fromkeys(requested))


def _normalize_nonempty(label: str):
    def _fn(value: str | None) -> str:
        text = (value or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail=f"{label} must not be empty")
        return text

    return _fn


def _normalize_choice(label: str, valid, *, ordered: bool = False):
    def _fn(value: str | None) -> str:
        norm = (value or "").strip().lower()
        if norm not in valid:
            choices = ", ".join(valid) if ordered else " or ".join(valid)
            msg = (
                f"{label} must be one of: {choices}"
                if ordered
                else f"{label} must be {choices}"
            )
            raise HTTPException(status_code=400, detail=msg)
        return norm

    return _fn


_GLOBAL_INTEGRATION_CHOICES: tuple[tuple[str, Any, str], ...] = (
    ("splash_kv_format", SPLASH_KV_FORMATS, "splash_kv_format"),
    ("splash_activations", SPLASH_ACTIVATIONS, "splash_activations"),
)

_GLOBAL_INTEGRATION_RANGES: tuple[tuple[str, Any, str], ...] = (
    (
        "splash_max_memory_gb",
        lambda v: v is not None and v <= 0,
        "splash_max_memory_gb must be > 0",
    ),
    (
        "splash_ssd_cache_gb",
        lambda v: v is not None and v < 0,
        "splash_ssd_cache_gb must be >= 0",
    ),
    (
        "splash_sparse_kv_memory_gb",
        lambda v: v is not None and v <= 0,
        "splash_sparse_kv_memory_gb must be > 0",
    ),
    (
        "splash_max_concurrent_requests",
        lambda v: v is not None and not (1 <= v <= SPLASH_MAX_CONCURRENT_REQUESTS),
        f"splash_max_concurrent_requests must be between 1 and {SPLASH_MAX_CONCURRENT_REQUESTS}",
    ),
    (
        "markitdown_max_file_size_mb",
        lambda v: v is None or v <= 0,
        "markitdown_max_file_size_mb must be > 0",
    ),
    (
        "markitdown_max_files_per_request",
        lambda v: v is None or v <= 0,
        "markitdown_max_files_per_request must be > 0",
    ),
    (
        "web_search_max_results",
        lambda v: v is None or not 1 <= v <= 10,
        "web_search_max_results must be between 1 and 10",
    ),
    (
        "web_search_content_max_chars",
        lambda v: v is None or v <= 0,
        "web_search_content_max_chars must be > 0",
    ),
)

_GLOBAL_INTEGRATION_TRANSFORMS: tuple[tuple[str, Any], ...] = (
    (
        "markitdown_pdf_processing_engine",
        _normalize_nonempty("markitdown_pdf_processing_engine"),
    ),
    (
        "web_search_provider",
        _normalize_choice(
            "web_search_provider", SUPPORTED_WEB_SEARCH_PROVIDERS, ordered=True
        ),
    ),
    ("web_search_brave_api_key", lambda v: (v or "").strip()),
    ("web_search_searxng_url", _normalize_web_search_url),
    ("web_search_ddgs_backends", _normalize_ddgs_backends),
    (
        "web_search_content_mode",
        _normalize_choice("web_search_content_mode", ("snippet", "full")),
    ),
)


@router.post("/api/global-settings")
@router.put("/api/global-settings")
async def update_global_settings(
    request: GlobalSettingsRequest,
    response: Response,
    http_request: Request,
    is_admin: AdminDep,
):
    """Update global server settings."""
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    from ..server import _server_state
    from ..utils.network import (
        is_loopback_bind,
        is_valid_alias,
        is_valid_bind_host,
        network_auth_error,
    )

    # Infinity would persist and break JSON encoding of the settings response.
    for name in ("gpu_keep_warm_interval", "gpu_keep_warm_idle_window"):
        value = getattr(request, name)
        if value is not None and not math.isfinite(value):
            raise HTTPException(status_code=400, detail=f"{name} must be finite")

    candidate_host = (
        request.host
        if request.host is not None
        else getattr(global_settings.server, "host", "127.0.0.1")
    )
    host_parts = [host.strip() for host in candidate_host.split(",") if host.strip()]
    if not host_parts:
        raise HTTPException(status_code=400, detail="Host cannot be empty")
    for host in host_parts:
        if not is_valid_bind_host(host):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid host: {host!r} (must be a hostname or IP address)",
            )

    if request.api_key is not None:
        is_valid, error_msg = validate_api_key(request.api_key)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
    candidate_api_key = (
        request.api_key if request.api_key is not None else global_settings.auth.api_key
    )
    candidate_skip_verification = (
        request.skip_api_key_verification
        if request.skip_api_key_verification is not None
        else global_settings.auth.skip_api_key_verification
    )
    if auth_error := network_auth_error(
        candidate_host, candidate_api_key, candidate_skip_verification
    ):
        raise HTTPException(status_code=400, detail=auth_error)
    if request.skip_api_key_verification is True and not is_loopback_bind(
        _active_bind_host(global_settings)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "API key verification cannot be skipped while the running server "
                "is bound to a non-loopback host. Save a loopback host and restart "
                "the server first."
            ),
        )

    if (
        request.ui_language is not None
        and request.ui_language not in SUPPORTED_UI_LANGUAGES
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid ui_language: {request.ui_language!r} "
                f"(must be one of {sorted(SUPPORTED_UI_LANGUAGES)})"
            ),
        )

    runtime_applied: list[str] = []
    settings_result = InitialSettingsResult([], [])
    sent = request.model_fields_set

    # Phase 1: Validate all request fields before mutating global_settings or runtime state.
    previous_mcp_config = global_settings.mcp.config_path
    mcp_config_updated = False
    should_reload_mcp = False
    normalized_mcp_config = previous_mcp_config
    if request.mcp_config is not None:
        normalized_mcp_config = request.mcp_config.strip() or None
        should_reload_mcp = normalized_mcp_config != previous_mcp_config or (
            normalized_mcp_config is not None and _server_state.mcp_manager is None
        )
        if should_reload_mcp and normalized_mcp_config is not None:
            try:
                from omlx.mcp import load_mcp_config

                load_mcp_config(normalized_mcp_config)
            except ImportError as exc:
                _server_state.mcp_last_error = (
                    "MCP SDK not installed. Install with: pip install mcp"
                )
                raise HTTPException(
                    status_code=400, detail=f"Invalid MCP config: {exc}"
                ) from exc
            except (FileNotFoundError, ValueError, OSError) as exc:
                _server_state.mcp_last_error = str(exc)
                raise HTTPException(
                    status_code=400, detail=f"Invalid MCP config: {exc}"
                ) from exc
            except Exception as exc:
                _server_state.mcp_last_error = str(exc)
                raise HTTPException(
                    status_code=400, detail=f"Invalid MCP config: {exc}"
                ) from exc
        mcp_config_updated = should_reload_mcp

    if request.sse_keepalive_mode is not None:
        valid_modes = {"chunk", "comment", "off"}
        if request.sse_keepalive_mode not in valid_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid sse_keepalive_mode: {request.sse_keepalive_mode} "
                f"(must be one of {sorted(valid_modes)})",
            )
    if request.json_keepalive_mode is not None:
        valid_json_modes = {"off", "space"}
        if request.json_keepalive_mode not in valid_json_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid json_keepalive_mode: {request.json_keepalive_mode} "
                f"(must be one of {sorted(valid_json_modes)})",
            )
    if (
        request.burst_decode_mode is not None
        and request.burst_decode_mode not in BURST_DECODE_MODES
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid burst_decode_mode: {request.burst_decode_mode} "
            f"(must be one of {sorted(BURST_DECODE_MODES)})",
        )
    if request.max_audio_upload_size is not None:
        from ..config import parse_size

        try:
            audio_upload_size = parse_size(request.max_audio_upload_size)
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid max_audio_upload_size: {exc}"
            ) from exc
        if audio_upload_size <= 0:
            raise HTTPException(
                status_code=400, detail="max_audio_upload_size must be positive"
            )

    cleaned_server_aliases: list[str] | None = None
    if request.server_aliases is not None:
        cleaned_server_aliases = []
        seen_aliases: set[str] = set()
        for alias in request.server_aliases:
            if not isinstance(alias, str):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid server alias: each alias must be a string",
                )
            value = alias.strip()
            if not value or value in seen_aliases:
                continue
            if not is_valid_alias(value):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid server alias: {value!r} (must be a hostname or IP address)",
                )
            seen_aliases.add(value)
            cleaned_server_aliases.append(value)

    if (
        request.memory_guard_tier is not None
        or request.memory_guard_custom_ceiling_gb is not None
    ):
        next_tier = (
            str(request.memory_guard_tier or global_settings.memory.memory_guard_tier)
            .strip()
            .lower()
        )
        next_custom_gb = (
            request.memory_guard_custom_ceiling_gb
            if request.memory_guard_custom_ceiling_gb is not None
            else global_settings.memory.memory_guard_custom_ceiling_gb
        )
        if next_tier == "custom" and float(next_custom_gb or 0) <= 0:
            raise HTTPException(
                status_code=400,
                detail=[
                    "memory_guard_custom_ceiling_gb must be > 0 when "
                    "memory_guard_tier is 'custom'"
                ],
            )

    pending_embedding_batch_size: int | None = None
    if request.embedding_batch_size is not None:
        if request.embedding_batch_size <= 0:
            raise HTTPException(
                status_code=400, detail="Invalid embedding_batch_size: must be > 0"
            )
        pending_embedding_batch_size = request.embedding_batch_size

    normalized_prefill_priority: str | None = None
    if request.prefill_priority is not None:
        normalized_prefill_priority = request.prefill_priority.strip().lower()
        if normalized_prefill_priority not in ("context", "speed"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid prefill_priority: '{request.prefill_priority}' "
                    f"(must be 'context' or 'speed')"
                ),
            )

    if request.hot_cache_max_size is not None:
        try:
            _parse_hot_cache_max_size(request.hot_cache_max_size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.initial_cache_blocks is not None and request.initial_cache_blocks <= 0:
        raise HTTPException(
            status_code=400, detail="initial_cache_blocks must be positive"
        )

    requested_storage = request.gdn_snapshot_storage
    if requested_storage is not None:
        requested_storage = requested_storage.strip().lower()
        requested_storage = {"ssd": "ssd_sidecar", "hot": "embedded"}.get(
            requested_storage, requested_storage
        )
        if requested_storage not in {"auto", "ssd", "ssd_sidecar", "hot", "embedded"}:
            raise HTTPException(
                status_code=400,
                detail="gdn_snapshot_storage must be one of: auto, ssd_sidecar, embedded",
            )
    if requested_storage is not None and request.gdn_ssd_split_enabled is not None:
        raise HTTPException(
            status_code=400,
            detail="gdn_snapshot_storage cannot be combined with the legacy gdn_ssd_split_enabled field",
        )

    current_gdn_raw = getattr(global_settings.cache, "gdn_ssd_split_enabled", False)
    current_hot_only = getattr(global_settings.cache, "hot_cache_only", False)
    effective_hot_only = (
        request.hot_cache_only
        if request.hot_cache_only is not None
        else current_hot_only is True
    )
    current_cache_enabled = getattr(global_settings.cache, "enabled", True)
    effective_cache_enabled = (
        request.cache_enabled
        if request.cache_enabled is not None
        else current_cache_enabled is not False
    )
    if requested_storage == "auto":
        effective_gdn_split = effective_cache_enabled and not effective_hot_only
    elif requested_storage in {"ssd", "ssd_sidecar"}:
        effective_gdn_split = True
    elif requested_storage in {"hot", "embedded"}:
        effective_gdn_split = False
    elif request.gdn_ssd_split_enabled is not None:
        effective_gdn_split = request.gdn_ssd_split_enabled
    elif current_gdn_raw is None:
        effective_gdn_split = effective_cache_enabled and not effective_hot_only
    else:
        effective_gdn_split = current_gdn_raw is True
    if effective_gdn_split and effective_hot_only:
        raise HTTPException(
            status_code=400,
            detail="gdn_ssd_split_enabled cannot be used with hot_cache_only",
        )
    if request.gdn_ssd_pending_max_size is not None:
        from ..config import parse_size

        try:
            pending_size = parse_size(request.gdn_ssd_pending_max_size)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid gdn_ssd_pending_max_size: {exc}"
            ) from exc
        if pending_size <= 0:
            raise HTTPException(
                status_code=400, detail="gdn_ssd_pending_max_size must be positive"
            )
    if (
        request.gdn_sidecar_precision is not None
        and request.gdn_sidecar_precision.lower()
        not in {"fp32", "bf16", "int8", "rht_int8", "rht_int16"}
    ):
        raise HTTPException(
            status_code=400,
            detail="gdn_sidecar_precision must be one of: fp32, bf16, int8, rht_int8, rht_int16",
        )

    normalized_splash_path: str | None = None
    if "splash_path" in sent:
        normalized_splash_path = (request.splash_path or "").strip() or None
        if (
            normalized_splash_path
            and normalized_splash_path != global_settings.integrations.splash_path
        ):
            binary, reason = await asyncio.to_thread(
                inspect_splash_binary,
                Path(normalized_splash_path).expanduser(),
                auto_detected=False,
            )
            if binary is None:
                raise HTTPException(status_code=400, detail=reason)
    for req_attr, valid_set, label in _GLOBAL_INTEGRATION_CHOICES:
        if req_attr in sent:
            val = getattr(request, req_attr)
            if val not in valid_set:
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} must be one of {sorted(valid_set)}",
                )
    for req_attr, check_fn, msg in _GLOBAL_INTEGRATION_RANGES:
        if req_attr in sent:
            val = getattr(request, req_attr)
            if check_fn(val):
                raise HTTPException(status_code=400, detail=msg)
    transformed_integrations: dict[str, Any] = {}
    for req_attr, transform in _GLOBAL_INTEGRATION_TRANSFORMS:
        if req_attr in sent:
            transformed_integrations[req_attr] = transform(getattr(request, req_attr))
    if "transformers_engine_enabled" in sent:
        enabled = bool(request.transformers_engine_enabled)
        if (
            enabled
            and not global_settings.integrations.transformers_engine_enabled
            and pytorch_version() is None
            and not torch_runtime(global_settings.base_path).installed()
        ):
            raise HTTPException(
                status_code=400,
                detail="Download the PyTorch runtime before turning on the Transformers engine",
            )
    if "latest_transformers_enabled" in sent:
        enabled = bool(request.latest_transformers_enabled)
        if (
            enabled
            and latest_transformers(global_settings.base_path).installed() is None
        ):
            raise HTTPException(
                status_code=400,
                detail="Download a transformers release that passes the import check before turning on latest transformers",
            )

    # Compute derived state transitions before mutating global_settings.
    new_dirs: list[str] | None = None
    if request.model_dirs is not None:
        new_dirs = [d for d in request.model_dirs if d.strip()]
    elif request.model_dir is not None:
        new_dirs = [request.model_dir]
    model_dirs_changed = (
        new_dirs is not None and new_dirs != global_settings.model.model_dirs
    )

    pending_max_concurrent_requests: int | None = None
    if (
        request.max_concurrent_requests is not None
        and request.max_concurrent_requests
        != global_settings.scheduler.max_concurrent_requests
    ):
        pending_max_concurrent_requests = request.max_concurrent_requests

    concurrent_priority = request.concurrent_priority
    if concurrent_priority is None and request.decode_fairness is not None:
        current = global_settings.scheduler.concurrent_priority
        if not request.decode_fairness:
            concurrent_priority = "prefill"
        elif current == "prefill":
            concurrent_priority = "balanced"
        else:
            concurrent_priority = current

    cache_changed = any(
        (val := getattr(request, req_attr)) is not None
        and val != getattr(global_settings.cache, cache_attr)
        for req_attr, cache_attr in _GLOBAL_CACHE_SIMPLE_FIELDS
    )
    if request.ssd_cache_dir is not None:
        requested_cache_dir = (
            Path(request.ssd_cache_dir).expanduser().resolve()
            if request.ssd_cache_dir
            else (global_settings.base_path / "cache").resolve()
        )
        if (
            requested_cache_dir
            != global_settings.cache.get_ssd_cache_dir(
                global_settings.base_path
            ).resolve()
        ):
            cache_changed = True
    if requested_storage is not None:
        if requested_storage != global_settings.cache.get_gdn_snapshot_storage():
            cache_changed = True
    elif request.gdn_ssd_split_enabled is not None:
        if request.gdn_ssd_split_enabled != global_settings.cache.gdn_ssd_split_enabled:
            cache_changed = True
    if (
        request.gdn_sidecar_precision is not None
        and request.gdn_sidecar_precision.lower()
        != global_settings.cache.gdn_sidecar_state_dtype
    ):
        cache_changed = True

    external_store_changes: list[str] = []
    if (
        request.hf_cache_enabled is not None
        and global_settings.huggingface.hf_cache_enabled != request.hf_cache_enabled
    ):
        external_store_changes.append("hf_cache_enabled")
    if (
        request.ollama_models_enabled is not None
        and global_settings.model.ollama_models_enabled != request.ollama_models_enabled
    ):
        external_store_changes.append("ollama_models_enabled")
    if (
        request.lmstudio_models_enabled is not None
        and global_settings.model.lmstudio_models_enabled
        != request.lmstudio_models_enabled
    ):
        external_store_changes.append("lmstudio_models_enabled")

    desktop_previously_enabled: bool | None = (
        bool(getattr(global_settings.claude_code, "desktop_enabled", False))
        if "claude_code_desktop_enabled" in sent
        else None
    )

    previous_api_key = global_settings.auth.api_key
    new_secret_key: str | None = None
    caller_session_remember: bool | None = None
    api_key_changed = False
    if request.api_key is not None:
        api_key_changed = previous_api_key is None or not compare_keys(
            request.api_key, previous_api_key
        )
        if api_key_changed:
            caller_session_remember = get_session_remember(http_request)
            new_secret_key = secrets.token_hex(32)

    def _apply_fields(target: Any) -> None:
        for (
            req_attr,
            section_name,
            section_attr,
            _runtime_name,
            coerce,
        ) in _GLOBAL_SIMPLE_FIELDS:
            val = getattr(request, req_attr)
            if val is not None:
                setattr(
                    getattr(target, section_name),
                    section_attr,
                    coerce(val) if coerce else val,
                )
        if request.single_model_mode is not None:
            target.model.single_model_mode = request.single_model_mode
        if request.log_level is not None:
            target.server.log_level = request.log_level
        if request.sse_keepalive_mode is not None:
            target.server.sse_keepalive_mode = request.sse_keepalive_mode
        if request.json_keepalive_mode is not None:
            target.server.json_keepalive_mode = request.json_keepalive_mode
        if request.burst_decode_mode is not None:
            target.server.burst_decode_mode = request.burst_decode_mode
        if request.gpu_keep_warm_interval is not None:
            target.server.gpu_keep_warm_interval = max(
                0.0, float(request.gpu_keep_warm_interval)
            )
        if request.gpu_keep_warm_idle_window is not None:
            target.server.gpu_keep_warm_idle_window = max(
                0.0, float(request.gpu_keep_warm_idle_window)
            )
        if request.max_audio_upload_size is not None:
            target.server.max_audio_upload_size = request.max_audio_upload_size
        if cleaned_server_aliases is not None:
            target.server.server_aliases = list(cleaned_server_aliases)
        if model_dirs_changed and new_dirs is not None:
            target.model.model_dirs = list(new_dirs)
            target.model.model_dir = new_dirs[0] if new_dirs else None
        if request.memory_guard_tier is not None:
            target.memory.memory_guard_tier = request.memory_guard_tier
        if request.memory_guard_custom_ceiling_gb is not None:
            target.memory.memory_guard_custom_ceiling_gb = float(
                request.memory_guard_custom_ceiling_gb
            )
        if request.memory_prefill_memory_guard is not None:
            target.memory.prefill_memory_guard = request.memory_prefill_memory_guard
        if pending_max_concurrent_requests is not None:
            target.scheduler.max_concurrent_requests = pending_max_concurrent_requests
        if pending_embedding_batch_size is not None:
            target.scheduler.embedding_batch_size = pending_embedding_batch_size
        if request.chunked_prefill is not None:
            target.scheduler.chunked_prefill = request.chunked_prefill
        if normalized_prefill_priority is not None:
            target.scheduler.prefill_priority = normalized_prefill_priority
        if concurrent_priority is not None:
            target.scheduler.concurrent_priority = concurrent_priority
        for req_attr, cache_attr in _GLOBAL_CACHE_SIMPLE_FIELDS:
            val = getattr(request, req_attr)
            if val is not None and val != getattr(target.cache, cache_attr):
                setattr(target.cache, cache_attr, val)
        if request.ssd_cache_dir is not None:
            requested_dir = (
                Path(request.ssd_cache_dir).expanduser().resolve()
                if request.ssd_cache_dir
                else (target.base_path / "cache").resolve()
            )
            if (
                requested_dir
                != target.cache.get_ssd_cache_dir(target.base_path).resolve()
            ):
                target.cache.ssd_cache_dir = request.ssd_cache_dir
        if (
            requested_storage is not None
            and requested_storage != target.cache.get_gdn_snapshot_storage()
        ):
            target.cache.set_gdn_snapshot_storage(requested_storage)
        elif (
            requested_storage is None
            and request.gdn_ssd_split_enabled is not None
            and request.gdn_ssd_split_enabled != target.cache.gdn_ssd_split_enabled
        ):
            target.cache.gdn_ssd_split_enabled = request.gdn_ssd_split_enabled
        if request.gdn_sidecar_precision is not None:
            new_sidecar_dtype = request.gdn_sidecar_precision.lower()
            if new_sidecar_dtype != target.cache.gdn_sidecar_state_dtype:
                target.cache.gdn_sidecar_state_dtype = new_sidecar_dtype
        if request.ane_compile_cache is not None:
            target.cache.ane_compile_cache = request.ane_compile_cache
        if request.usage_history is not None:
            target.usage.usage_history = request.usage_history
        for (
            req_attr,
            section_name,
            section_attr,
            _env_keys,
            _runtime_tag,
        ) in _GLOBAL_ENV_SPECS:
            val = getattr(request, req_attr)
            if val is not None:
                setattr(getattr(target, section_name), section_attr, val)
        if request.hf_cache_enabled is not None:
            target.huggingface.hf_cache_enabled = request.hf_cache_enabled
        if request.ollama_models_enabled is not None:
            target.model.ollama_models_enabled = request.ollama_models_enabled
        if request.lmstudio_models_enabled is not None:
            target.model.lmstudio_models_enabled = request.lmstudio_models_enabled
        for req_attr, section_attr, use_set in _GLOBAL_SAMPLING_FIELDS:
            val = getattr(request, req_attr)
            if (req_attr in sent) if use_set else (val is not None):
                setattr(target.sampling, section_attr, val)
        for req_attr, section_attr, use_set in _GLOBAL_CLAUDE_CODE_FIELDS:
            val = getattr(request, req_attr)
            if (req_attr in sent) if use_set else (val is not None):
                setattr(target.claude_code, section_attr, val)
        if "claude_code_desktop_enabled" in sent:
            target.claude_code.desktop_enabled = bool(
                request.claude_code_desktop_enabled
            )
        for req_attr, section_attr in _GLOBAL_INTEGRATION_PASSTHROUGH:
            if req_attr in sent:
                setattr(target.integrations, section_attr, getattr(request, req_attr))
        for req_attr, section_attr in _GLOBAL_INTEGRATION_BOOLS:
            if req_attr in sent:
                setattr(
                    target.integrations, section_attr, bool(getattr(request, req_attr))
                )
        if "splash_path" in sent:
            target.integrations.splash_path = normalized_splash_path
        for req_attr, _valid_set, _label in _GLOBAL_INTEGRATION_CHOICES:
            if req_attr in sent:
                setattr(target.integrations, req_attr, getattr(request, req_attr))
        for req_attr, _check_fn, _msg in _GLOBAL_INTEGRATION_RANGES:
            if req_attr in sent:
                setattr(target.integrations, req_attr, getattr(request, req_attr))
        for req_attr, transformed_val in transformed_integrations.items():
            setattr(target.integrations, req_attr, transformed_val)
        if "transformers_engine_enabled" in sent:
            target.integrations.transformers_engine_enabled = bool(
                request.transformers_engine_enabled
            )
        if "latest_transformers_enabled" in sent:
            target.integrations.latest_transformers_enabled = bool(
                request.latest_transformers_enabled
            )
        if "ui_dashboard_layout" in sent:
            layout = request.ui_dashboard_layout
            target.ui.dashboard_layout = (
                layout.model_dump() if layout is not None else None
            )
        if "ui_custom_theme" in sent:
            theme = request.ui_custom_theme
            target.ui.custom_theme = (
                theme.model_dump()
                if theme is not None and (theme.light or theme.dark)
                else None
            )
        if "idle_timeout_seconds" in sent:
            target.idle_timeout.idle_timeout_seconds = request.idle_timeout_seconds
        if request.api_key is not None:
            if api_key_changed and new_secret_key is not None:
                target.auth.secret_key = new_secret_key
            target.auth.api_key = request.api_key
        if request.allow_unauthenticated_inference is not None:
            target.auth.allow_unauthenticated_inference = (
                request.allow_unauthenticated_inference
            )
        if mcp_config_updated:
            target.mcp.config_path = normalized_mcp_config

    # Validate full settings model on a candidate copy before mutating global_settings.
    candidate_settings = copy.deepcopy(global_settings)
    _apply_fields(candidate_settings)
    errors = candidate_settings.validate()
    if errors:
        raise HTTPException(status_code=400, detail=errors)

    # Validate runtime directory changes before mutating global_settings.
    if model_dirs_changed and new_dirs is not None:
        effective_dirs = [
            str(d) for d in candidate_settings.get_effective_model_dirs(new_dirs)
        ]
        success, msg, settings_result = await _apply_model_dirs_runtime(effective_dirs)
        if not success:
            raise HTTPException(
                status_code=400, detail=f"Failed to change model directories: {msg}"
            )
        runtime_applied.append("model_dirs")
        logger.info(msg)

    if external_store_changes:
        effective_dirs = [str(d) for d in candidate_settings.get_effective_model_dirs()]
        success, msg, settings_result = await _apply_model_dirs_runtime(
            effective_dirs, writable=False
        )
        if not success:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to update external model store discovery: {msg}",
            )
        runtime_applied.extend(external_store_changes)

    # Phase 2: Commit validated changes to global_settings and persist to disk.
    previous_settings = copy.deepcopy(global_settings)
    _apply_fields(global_settings)
    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        for section_name, _section_cls in global_settings._section_fields():
            setattr(
                global_settings, section_name, getattr(previous_settings, section_name)
            )
        raise HTTPException(
            status_code=500, detail=f"Failed to save settings: {e}"
        ) from e

    # Phase 3: Apply runtime side effects after settings are validated and persisted.
    for (
        req_attr,
        _section_name,
        _section_attr,
        runtime_name,
        _coerce,
    ) in _GLOBAL_SIMPLE_FIELDS:
        if getattr(request, req_attr) is not None and runtime_name:
            runtime_applied.append(runtime_name)

    if request.single_model_mode is not None:
        if _server_state.engine_pool is not None:
            _server_state.engine_pool.single_model_mode = request.single_model_mode
        runtime_applied.append("single_model_mode")

    if request.log_level is not None:
        _apply_log_level_runtime(request.log_level)
        runtime_applied.append("log_level")
    if request.sse_keepalive_mode is not None:
        runtime_applied.append("sse_keepalive_mode")
    if request.json_keepalive_mode is not None:
        runtime_applied.append("json_keepalive_mode")
    if request.burst_decode_mode is not None:
        mode = request.burst_decode_mode
        for _key, _value in burst_decode_env(mode).items():
            os.environ[_key] = _value
        max_steps, single_s = BURST_DECODE_MODES[mode]
        for _core, _sched, cfg in _iter_pool_cores(_server_state.engine_pool):
            if cfg is not None and hasattr(cfg, "decode_burst_budget_single_s"):
                cfg.decode_burst_max_steps = max_steps
                cfg.decode_burst_budget_single_s = single_s
        runtime_applied.append("burst_decode_mode")
        logger.info(f"Burst Decode mode set to '{mode}'")
    if request.gpu_keep_warm_interval is not None:
        interval = global_settings.server.gpu_keep_warm_interval
        keep_warm_pool = _server_state.engine_pool
        if keep_warm_pool is not None:
            keep_warm_pool.configure_gpu_keep_warm(interval)
            keep_warm_pool._ensure_gpu_keep_warm_task()
        runtime_applied.append("gpu_keep_warm_interval")
    if request.gpu_keep_warm_idle_window is not None:
        window = global_settings.server.gpu_keep_warm_idle_window
        window_pool = _server_state.engine_pool
        if window_pool is not None:
            window_pool.configure_gpu_keep_warm(
                global_settings.server.gpu_keep_warm_interval, window
            )
        runtime_applied.append("gpu_keep_warm_idle_window")
    if request.max_audio_upload_size is not None:
        runtime_applied.append("max_audio_upload_size")
    if cleaned_server_aliases is not None:
        runtime_applied.append("server_aliases")

    if (
        request.memory_guard_tier is not None
        or request.memory_guard_custom_ceiling_gb is not None
    ):
        try:
            success, msg = await _apply_memory_guard_tier_runtime(
                tier=request.memory_guard_tier,
                custom_ceiling_gb=request.memory_guard_custom_ceiling_gb,
            )
            if success:
                runtime_applied.append("memory_guard_tier")
                logger.info(msg)
            else:
                logger.warning(f"Failed to apply memory_guard_tier: {msg}")
        except Exception as e:
            logger.warning(f"Error applying memory_guard_tier: {e}")

    if request.memory_prefill_memory_guard is not None:
        enforcer: Any = _server_state.process_memory_enforcer
        if enforcer is not None:
            enforcer.prefill_memory_guard = request.memory_prefill_memory_guard
        runtime_applied.append("prefill_memory_guard")
        logger.info(
            f"Prefill memory guard "
            f"{'enabled' if request.memory_prefill_memory_guard else 'disabled'}"
        )

    pool = getattr(_server_state, "engine_pool", None)
    if request.chunked_prefill is not None:
        if pool is not None:
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.chunked_prefill = request.chunked_prefill
            for _core, scheduler, _cfg in _iter_pool_cores(pool):
                if scheduler is not None and hasattr(scheduler, "config"):
                    scheduler.config.chunked_prefill = request.chunked_prefill
        runtime_applied.append("chunked_prefill")

    if normalized_prefill_priority is not None:
        if pool is not None:
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.prefill_speed_priority = (
                    normalized_prefill_priority == "speed"
                )
            for _core, scheduler, _cfg in _iter_pool_cores(pool):
                if scheduler is not None:
                    scheduler._prefill_speed_priority = (
                        normalized_prefill_priority == "speed"
                    )
                    if hasattr(scheduler, "config"):
                        scheduler.config.prefill_speed_priority = (
                            normalized_prefill_priority == "speed"
                        )
        runtime_applied.append("prefill_priority")

    if concurrent_priority is not None:
        enabled = concurrent_priority != "prefill"
        adaptive = concurrent_priority == "balanced"
        if pool is not None:
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.decode_fairness = enabled
                pool_config.adaptive_decode_share = adaptive
            for _core, scheduler, _cfg in _iter_pool_cores(pool):
                if scheduler is not None:
                    scheduler._decode_fairness = enabled
                    scheduler._adaptive_decode_share = adaptive
                    scheduler._decode_time_owed_s = 0.0
                    if hasattr(scheduler, "config"):
                        scheduler.config.decode_fairness = enabled
                        scheduler.config.adaptive_decode_share = adaptive
        runtime_applied.append("concurrent_priority")

    if request.ane_compile_cache is not None:
        _sync_env_vars(
            ("OMLX_QWEN35_ANE_COMPILE_CACHE",),
            "1" if request.ane_compile_cache else "",
        )
    if cache_changed:
        success, msg = await _apply_cache_settings_runtime(
            request.cache_enabled,
            global_settings,
            hot_cache_max_size=request.hot_cache_max_size,
        )
        if success:
            runtime_applied.append("cache")
            logger.info(msg)
        else:
            logger.warning(f"Failed to apply cache settings runtime: {msg}")

    if request.usage_history is not None:
        from ..server_metrics import get_server_metrics

        history = get_server_metrics().usage_history
        if history is not None:
            await asyncio.to_thread(history.set_enabled, request.usage_history)
        runtime_applied.append("usage_history")

    network_changed = False
    for (
        req_attr,
        _section_name,
        _section_attr,
        env_keys,
        runtime_tag,
    ) in _GLOBAL_ENV_SPECS:
        val = getattr(request, req_attr)
        if val is None:
            continue
        _sync_env_vars(env_keys, val)
        if runtime_tag:
            runtime_applied.append(runtime_tag)
        else:
            network_changed = True
    if network_changed:
        runtime_applied.append("network")
        logger.info("Network settings updated")

    sampling_changed = any(
        (req_attr in sent) if use_set else (getattr(request, req_attr) is not None)
        for req_attr, _section_attr, use_set in _GLOBAL_SAMPLING_FIELDS
    )
    if sampling_changed:
        success, msg = _apply_sampling_settings_runtime(
            request.sampling_max_context_window,
            request.sampling_max_context_window_policy,
            "sampling_max_context_window_policy" in sent,
            request.sampling_max_tokens,
            request.sampling_temperature,
            request.sampling_top_p,
            request.sampling_top_k,
            request.sampling_repetition_penalty,
        )
        if success:
            runtime_applied.append("sampling")
            logger.info(msg)

    claude_code_changed = (
        any(
            (req_attr in sent) if use_set else (getattr(request, req_attr) is not None)
            for req_attr, _section_attr, use_set in _GLOBAL_CLAUDE_CODE_FIELDS
        )
        or "claude_code_desktop_enabled" in sent
    )
    if claude_code_changed:
        runtime_applied.append("claude_code")

    integrations_changed = (
        any(req_attr in sent for req_attr, _ in _GLOBAL_INTEGRATION_PASSTHROUGH)
        or any(req_attr in sent for req_attr, _ in _GLOBAL_INTEGRATION_BOOLS)
        or "splash_path" in sent
        or any(req_attr in sent for req_attr, _, _ in _GLOBAL_INTEGRATION_CHOICES)
        or any(req_attr in sent for req_attr, _, _ in _GLOBAL_INTEGRATION_RANGES)
        or bool(transformed_integrations)
        or "transformers_engine_enabled" in sent
        or "latest_transformers_enabled" in sent
    )
    if integrations_changed:
        runtime_applied.append("integrations")

    if "ui_dashboard_layout" in sent:
        runtime_applied.append("ui_dashboard_layout")
    if "ui_custom_theme" in sent:
        runtime_applied.append("ui_custom_theme")
    if "idle_timeout_seconds" in sent:
        runtime_applied.append("idle_timeout_seconds")
    if request.api_key is not None:
        _server_state.api_key = request.api_key
        runtime_applied.append("api_key")
        logger.info("API key updated via admin settings")
    if request.allow_unauthenticated_inference is not None:
        if (
            request.allow_unauthenticated_inference
            and not previous_settings.auth.allow_unauthenticated_inference
        ):
            logger.warning("Unauthenticated inference enabled via admin settings")
        runtime_applied.append("allow_unauthenticated_inference")

    if mcp_config_updated:
        from ..server import reload_mcp

        try:
            await reload_mcp(normalized_mcp_config)
        except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
            global_settings.mcp.config_path = previous_mcp_config
            with suppress(Exception):
                await _save_global_settings_async(global_settings)
            raise HTTPException(
                status_code=400, detail=f"Invalid MCP config: {exc}"
            ) from exc
        except Exception as exc:
            global_settings.mcp.config_path = previous_mcp_config
            with suppress(Exception):
                await _save_global_settings_async(global_settings)
            raise HTTPException(
                status_code=400, detail=f"Failed to load MCP config: {exc}"
            ) from exc
        runtime_applied.append("mcp_config")

    if api_key_changed and new_secret_key is not None:
        init_auth(new_secret_key)
        if caller_session_remember is not None:
            refreshed_token = create_session_token(
                remember=caller_session_remember,
                api_key=request.api_key,
            )
            cookie_max_age = (
                REMEMBER_ME_MAX_AGE if caller_session_remember else SESSION_MAX_AGE
            )
            set_session_cookie(
                response,
                refreshed_token,
                http_request,
                max_age=cookie_max_age,
            )

    if pending_max_concurrent_requests is not None:
        if pool is not None:
            await pool.apply_max_concurrent_requests(pending_max_concurrent_requests)
        runtime_applied.append("max_concurrent_requests")
    if pending_embedding_batch_size is not None:
        if pool is not None:
            await pool.apply_embedding_batch_size(pending_embedding_batch_size)
        runtime_applied.append("embedding_batch_size")

    claude_desktop_result: dict[str, Any] = {"applied": False}
    if desktop_previously_enabled is not None:
        desktop_now_enabled = bool(
            getattr(global_settings.claude_code, "desktop_enabled", False)
        )
        try:
            if desktop_now_enabled != desktop_previously_enabled:
                from ..integrations.claude_desktop import (
                    configure_omlx_gateway,
                    restart_claude_desktop,
                    restore,
                )

                if desktop_now_enabled:
                    port, api_key = _resolve_claude_desktop_target(global_settings)
                    applied = configure_omlx_gateway(port, api_key)
                    action = "configure"
                else:
                    applied = restore()
                    action = "restore"
                claude_desktop_result = {"applied": applied, "action": action}
                if applied:
                    runtime_applied.append("claude_desktop")
                    if request.restart_desktop:
                        restart_claude_desktop()
        except Exception as exc:
            logger.warning("Claude Desktop auto-config failed: %s", exc)
            claude_desktop_result = {"applied": False, "error": str(exc)}

    return {
        "success": True,
        "message": "Settings saved successfully.",
        "runtime_applied": runtime_applied,
        "claude_desktop": claude_desktop_result,
        "settings_pending": settings_result.pending,
        "settings_error": settings_result.error,
    }


def _resolve_claude_desktop_target(
    global_settings, port: int | None = None, api_key: str | None = None
) -> tuple[int, str]:
    """Resolve the oMLX (port, api_key) pair for the Claude Desktop gateway profile.

    Explicit overrides win; otherwise the configured server port and the live
    server API key are used. An empty key falls back to ``"omlx"`` (open server).
    """
    resolved_port = port or getattr(global_settings.server, "port", 8000) or 8000
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        try:
            from ..server import _server_state

            resolved_key = (_server_state.api_key or "").strip()
        except Exception:
            resolved_key = ""
    if not resolved_key:
        resolved_key = (getattr(global_settings.auth, "api_key", "") or "").strip()
    return int(resolved_port), resolved_key or "omlx"


class ClaudeDesktopConfigureRequest(BaseModel):
    """Request model for (re-)applying the Claude Desktop gateway profile."""

    restart_desktop: bool = False
    port: int | None = None
    api_key: str | None = None


class ClaudeDesktopRestoreRequest(BaseModel):
    """Request model for restoring the pre-oMLX Claude Desktop configuration."""

    restart_desktop: bool = False


@router.get("/api/claude-desktop/status")
async def claude_desktop_status(
    is_admin: AdminDep,
):
    """Return whether the oMLX Claude Desktop gateway profile is applied."""
    from ..integrations.claude_desktop import PROFILE_ID, is_configured

    return {
        "configured": bool(is_configured()),
        "profile_id": PROFILE_ID,
    }


@router.post("/api/claude-desktop/configure")
async def claude_desktop_configure(
    request: ClaudeDesktopConfigureRequest,
    is_admin: AdminDep,
):
    """(Re-)apply the oMLX Claude Desktop gateway profile (macOS only).

    Writes the user's Claude Desktop JSON configs — this side effect is
    shown explicitly in the admin panel. Restarting the Claude app is
    opt-in via ``restart_desktop`` and never automatic.
    """
    from ..integrations import claude_desktop as desktop

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    port, api_key = _resolve_claude_desktop_target(
        global_settings, request.port, request.api_key
    )
    try:
        applied = desktop.configure_omlx_gateway(port, api_key)
    except Exception as exc:
        logger.warning("Claude Desktop configure failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Configure failed: {exc}")
    if applied and request.restart_desktop:
        desktop.restart_claude_desktop()
    return {
        "success": True,
        "configured": bool(desktop.is_configured()),
        "applied": applied,
        "profile_id": desktop.PROFILE_ID,
    }


@router.post("/api/claude-desktop/restore")
async def claude_desktop_restore(
    request: ClaudeDesktopRestoreRequest,
    is_admin: AdminDep,
):
    """Restore the pre-oMLX Claude Desktop configuration (macOS only)."""
    from ..integrations import claude_desktop as desktop

    if _get_global_settings() is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    try:
        applied = desktop.restore()
    except Exception as exc:
        logger.warning("Claude Desktop restore failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Restore failed: {exc}")
    if applied and request.restart_desktop:
        desktop.restart_claude_desktop()
    # Keep the persisted flag in sync so the dashboard toggle reflects
    # reality after a direct restore call (not just via the settings PATCH).
    global_settings = _get_global_settings()
    if global_settings is not None and global_settings.claude_code.desktop_enabled:
        global_settings.claude_code.desktop_enabled = False
        try:
            global_settings.save()
        except Exception as e:
            logger.warning("Failed to persist desktop_enabled after restore: %s", e)
    return {
        "success": True,
        "configured": bool(desktop.is_configured()),
        "applied": applied,
        "profile_id": desktop.PROFILE_ID,
    }


class WebSearchTestRequest(BaseModel):
    """Pending settings-form values to validate with one real search."""

    provider: str = "ddgs"
    brave_api_key: str = ""
    searxng_url: str = ""
    ddgs_backends: str = ""
    max_results: int = Field(default=DEFAULT_MAX_RESULTS, ge=1, le=10)


@router.post("/api/web-search/test")
async def test_web_search(
    request: WebSearchTestRequest,
    is_admin: AdminDep,
):
    """
    Run one real search with the pending (unsaved) web search settings.

    Nothing is persisted here; saving stays with POST /api/global-settings.
    Always answers HTTP 200 with an {"ok": bool, ...} payload so the UI
    can show the provider's error message verbatim.
    """
    return await run_web_search_test(
        request.provider,
        brave_api_key=request.brave_api_key,
        searxng_url=request.searxng_url,
        ddgs_backends=request.ddgs_backends,
        max_results=request.max_results,
    )


# =============================================================================
# Logs API Routes
# =============================================================================


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Return True if an If-None-Match header matches the given ETag."""
    if not if_none_match:
        return False
    for candidate in if_none_match.split(","):
        token = candidate.strip()
        if token == "*":
            return True
        if token.startswith("W/"):
            token = token[2:].strip()
        if token == etag:
            return True
    return False


@router.get("/api/logs")
async def get_logs(
    request: Request,
    response: Response,
    lines: int = 100,
    file: str | None = None,
    q: str | None = None,
    *,
    is_admin: AdminDep,
):
    """
    Get server logs.

    Returns the last N lines of the specified log file (or current log).
    Supports viewing historical rotated log files and optional substring filtering.

    Args:
        lines: Number of lines to return (default: 100, max: 10000).
        file: Optional specific log file name. If not specified, uses current log.
        q: Optional case-insensitive substring filter applied to returned lines.

    Returns:
        JSON response with log content and metadata:
        - logs: The log content string
        - total_lines: Total number of lines in the file
        - log_file: Name of the log file being read
        - available_files: List of available log files

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized,
                      400 if invalid file name, 404 if log file not found.
    """
    from ..diagnostics import (
        filter_log_lines,
        list_log_files,
        tail_log_file,
        validate_log_filename,
    )

    global_settings = _get_global_settings()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Limit lines to prevent memory issues
    lines = min(max(1, lines), 10000)

    log_dir = global_settings.logging.get_log_dir(global_settings.base_path)

    # Get available log files
    available_files = await asyncio.to_thread(list_log_files, log_dir)

    # Determine which file to read
    if file:
        try:
            safe_name = validate_log_filename(file, log_dir)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid file name") from None
        log_file = log_dir / safe_name
        try:
            st = await asyncio.to_thread(log_file.stat)
        except FileNotFoundError:
            raise HTTPException(
                status_code=404, detail=f"Log file not found: {file}"
            ) from None
        file_exists = True
    else:
        # Default to current log file
        log_file = log_dir / "server.log"
        try:
            st = await asyncio.to_thread(log_file.stat)
            file_exists = True
        except FileNotFoundError:
            st = None
            file_exists = False

    etag_payload = json.dumps(
        [
            log_file.name,
            st.st_ino if st is not None else 0,
            st.st_size if st is not None else 0,
            st.st_mtime_ns if st is not None else 0,
            lines,
            q or "",
            available_files,
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    etag = f'"{hashlib.sha256(etag_payload).hexdigest()[:32]}"'

    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(
            status_code=304,
            headers={
                "ETag": etag,
                "Cache-Control": "no-cache",
            },
        )

    # Read log content
    if file_exists:
        content, total_lines = await asyncio.to_thread(tail_log_file, log_file, lines)
    else:
        content = ""
        total_lines = 0

    if q:
        content = filter_log_lines(content, q)

    response.headers["ETag"] = etag
    response.headers["Cache-Control"] = "no-cache"

    return {
        "logs": content,
        "total_lines": total_lines,
        "log_file": log_file.name,
        "available_files": available_files,
    }


@router.get("/api/logs/download")
async def download_log(
    file: str | None = None,
    redact: bool = True,
    *,
    is_admin: AdminDep,
):
    """Download a server log file as an attachment, optionally redacted."""
    from ..diagnostics import (
        collect_known_secrets,
        redact_text,
        validate_log_filename,
    )

    global_settings = (
        _get_global_settings() if _get_global_settings is not None else None
    )
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    log_dir = global_settings.logging.get_log_dir(global_settings.base_path)

    if file:
        try:
            safe_name = validate_log_filename(file, log_dir)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid file name") from None
    else:
        safe_name = "server.log"

    log_file = log_dir / safe_name
    if not log_file.exists():
        raise HTTPException(status_code=404, detail=f"Log file not found: {safe_name}")

    def _read_log() -> bytes:
        text: str = log_file.read_text(encoding="utf-8", errors="replace")
        if redact:
            text = redact_text(text, collect_known_secrets(global_settings))
        return text.encode("utf-8")

    payload = await asyncio.to_thread(_read_log)
    return Response(
        content=payload,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/api/diagnostics/bundle")
async def export_diagnostic_bundle(
    lines: int = 2000,
    include_logs: bool = True,
    *,
    is_admin: AdminDep,
):
    """Stream a redacted diagnostic .zip archive with system, kernel, settings, and logs."""
    import io

    from fastapi.responses import StreamingResponse

    from ..diagnostics import build_diagnostic_bundle, default_bundle_filename

    global_settings = (
        _get_global_settings() if _get_global_settings is not None else None
    )
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    zip_bytes, _ = await asyncio.to_thread(
        build_diagnostic_bundle,
        settings=global_settings,
        lines=lines,
        include_logs=include_logs,
    )
    assert zip_bytes is not None
    filename = default_bundle_filename()
    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


# =============================================================================
# Stats API Routes
# =============================================================================


_ENGINE_INFO_CACHE_LOCK = threading.Lock()
_ENGINE_INFO_CACHE: Optional[dict[str, dict[str, Any]]] = None


def _clear_engine_info_cache() -> None:
    """Clear cached package metadata (for unit tests)."""
    global _ENGINE_INFO_CACHE
    with _ENGINE_INFO_CACHE_LOCK:
        _ENGINE_INFO_CACHE = None


def _get_engine_info() -> dict:
    """Get commit SHA and GitHub URL for engine packages.

    Fallback chain:
    1. PEP 610 direct_url.json (pip install git+https://...)
    2. _engine_commits.json (generated by build.py for app bundle)
    3. Parse pyproject.toml at runtime (dev environment)
    """
    global _ENGINE_INFO_CACHE
    with _ENGINE_INFO_CACHE_LOCK:
        if _ENGINE_INFO_CACHE is not None:
            return {k: dict(v) for k, v in _ENGINE_INFO_CACHE.items()}

    import importlib.metadata

    engines = {}
    packages = {
        "mlx": "https://github.com/ml-explore/mlx",
        "mlx-lm": "https://github.com/ml-explore/mlx-lm",
        "mlx-vlm": "https://github.com/Neywa-Labs/mlx-vlm",
        "mlx-embeddings": "https://github.com/Blaizzy/mlx-embeddings",
        "mlx-audio": "https://github.com/Neywa-Labs/mlx-audio",
    }

    fallback_commits = _load_fallback_commits(packages)

    for pkg_name, default_url in packages.items():
        info = {"name": pkg_name, "version": None, "commit": None, "url": None}
        try:
            dist = importlib.metadata.distribution(pkg_name)
            info["version"] = dist.version

            # Method 1: PEP 610 direct_url.json
            commit_info = _get_commit_from_direct_url(dist, default_url)
            if not commit_info:
                # Methods 2+3: _engine_commits.json or pyproject.toml
                commit_info = fallback_commits.get(pkg_name)

            if commit_info:
                info["commit"] = commit_info["commit"]
                info["url"] = commit_info["url"]
        except Exception:
            pass
        engines[pkg_name] = info

    with _ENGINE_INFO_CACHE_LOCK:
        _ENGINE_INFO_CACHE = {k: dict(v) for k, v in engines.items()}
    return engines


def _get_commit_from_direct_url(dist, default_url: str) -> dict | None:
    """Extract commit SHA from PEP 610 direct_url.json."""
    import json

    try:
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            direct_url = json.loads(direct_url_text)
            vcs_info = direct_url.get("vcs_info", {})
            commit = vcs_info.get("commit_id")
            if commit:
                repo_url = direct_url.get("url", default_url).rstrip("/")
                if repo_url.endswith(".git"):
                    repo_url = repo_url[:-4]
                return {"commit": commit, "url": f"{repo_url}/commit/{commit}"}
    except Exception:
        pass
    return None


def _load_fallback_commits(packages: dict[str, str]) -> dict:
    """Load commit SHAs from fallback sources.

    Tries in order:
    1. _engine_commits.json (generated by build.py, lives in omlx package dir)
    2. pyproject.toml (dev environment, lives one level above package dir)
    """
    import json
    from pathlib import Path

    # This file is at omlx/admin/routes.py → package dir is omlx/
    pkg_dir = Path(__file__).resolve().parent.parent

    # Method 2: _engine_commits.json (written by build.py for app bundle)
    commits_file = pkg_dir / "_engine_commits.json"
    if commits_file.is_file():
        try:
            data = json.loads(commits_file.read_text())
            result = {}
            for pkg_name, entry in data.items():
                if isinstance(entry, dict) and "commit" in entry:
                    commit = entry["commit"]
                    repo_url = entry.get("url", packages.get(pkg_name, ""))
                    if "/commit/" not in repo_url:
                        repo_url = f"{repo_url}/commit/{commit}"
                    result[pkg_name] = {"commit": commit, "url": repo_url}
            if result:
                return result
        except Exception:
            pass

    # Method 3: Parse pyproject.toml (dev environment)
    pyproject = pkg_dir.parent / "pyproject.toml"
    if pyproject.is_file():
        try:
            return _parse_commits_from_pyproject(pyproject, packages)
        except Exception:
            pass

    return {}


def _parse_commits_from_pyproject(pyproject_path, packages: dict[str, str]) -> dict:
    """Extract commit SHAs from git+https:// URLs in pyproject.toml."""
    import re
    from pathlib import Path

    content = Path(pyproject_path).read_text()
    commits = {}
    # Match: "mlx-lm @ git+https://github.com/.../mlx-lm@<sha>"
    pattern = r'"(\S+)\s*@\s*git\+https://[^@"]+@([0-9a-f]{7,40})"'
    for match in re.finditer(pattern, content):
        pkg_name = match.group(1).strip().lower().split("[", 1)[0]
        sha = match.group(2)
        if pkg_name in packages:
            repo_url = packages[pkg_name]
            commits[pkg_name] = {
                "commit": sha,
                "url": f"{repo_url}/commit/{sha}",
            }
    return commits


def _distributed_runtime_cache_stats(engine) -> dict | None:
    """Rank zero's telemetry cache counters as a runtime-cache row source.

    Distributed engines own no local scheduler, so the paged hot/SSD stats do
    not exist for them. What rank zero reports is its per-rank prompt cache
    (in-memory LRU) and prompt-snapshot store — returned here under a
    separate ``rank_prompt_cache`` key so callers never confuse it with the
    tiered hot/SSD cache columns or aggregates.
    """

    get_live = getattr(engine, "get_live_metrics", None)
    if not callable(get_live):
        return None
    try:
        live = get_live()
    except Exception:  # noqa: BLE001
        logger.debug("cluster live metrics failed", exc_info=True)
        return None
    if live is None or live.get("stale"):
        return None
    metrics = live.get("metrics")
    cache = metrics.get("cache") if isinstance(metrics, dict) else None
    if not isinstance(cache, dict):
        return None
    return {
        "rank_prompt_cache": {
            "entries": int(cache.get("entries", 0) or 0),
            "bytes": int(cache.get("bytes", 0) or 0),
            "lookups": int(cache.get("lookups", 0) or 0),
            "hits": int(cache.get("hits", 0) or 0),
            "misses": int(cache.get("misses", 0) or 0),
            "hit_rate": float(cache.get("hit_rate", 0.0) or 0.0),
            "tokens_reused": int(cache.get("tokens_reused", 0) or 0),
            "affinity": str(cache.get("affinity", "none")),
        },
    }


def _scan_offline_gdn_sidecars(
    cache_dir: Path, *, clear: bool = False
) -> tuple[int, int]:
    count = total_bytes = 0
    try:
        root_fd = os.open(
            cache_dir / "_gdn_sidecars", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except FileNotFoundError:
        return count, total_bytes
    except OSError as exc:
        logger.warning("Could not open GDN sidecar directory: %s", exc)
        return count, total_bytes

    try:
        # Keep deletion relative to open directories, even if a parent is replaced.
        for _, _, files, directory_fd in os.fwalk(".", dir_fd=root_fd):
            for name in files:
                if not name.endswith(".safetensors"):
                    continue
                try:
                    info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    if clear:
                        os.unlink(name, dir_fd=directory_fd)
                    count += 1
                    total_bytes += info.st_size
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    logger.warning("Could not process GDN sidecar %s: %s", name, exc)
    finally:
        os.close(root_fd)
    return count, total_bytes


def _to_stats_dict(value) -> dict:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value if isinstance(value, dict) else {}


def _int_fields(src: dict, keys: tuple[str, ...]) -> dict[str, int]:
    return {k: int(src.get(k, 0) or 0) for k in keys}


def _build_runtime_cache_observability(
    global_settings,
    model_filter: str = "",
) -> dict:
    """Build runtime cache observability payload for dashboard.

    Includes the effective runtime paths and per-model SSD cache runtime stats
    from loaded schedulers, so users can verify real cache state without manual
    process inspection.
    """
    if global_settings is None:
        return {
            "base_path": "",
            "ssd_cache_dir": "",
            "response_state_dir": "",
            "models": [],
            "total_num_files": 0,
            "total_size_bytes": 0,
            "effective_block_sizes": [],
        }

    cache_dir = global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
    cache_cfg = global_settings.cache
    engine_pool = _get_engine_pool()
    auto_size = cache_cfg.ssd_cache_max_size.lower() == "auto"
    ssd_cache_unavailable = cache_cfg.is_ssd_cache_dir_unavailable()
    try:
        cfg_disk_max = (
            0
            if ssd_cache_unavailable or (auto_size and engine_pool is not None)
            else cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        )
    except (ValueError, OSError, TypeError) as exc:
        logger.warning("Could not read SSD cache max size from config: %s", exc)
        cfg_disk_max = 0

    payload = {
        "base_path": str(global_settings.base_path),
        "ssd_cache_dir": str(cache_dir),
        "ssd_cache_unavailable": ssd_cache_unavailable,
        "response_state_dir": (
            "" if ssd_cache_unavailable else str(cache_dir / "response-state")
        ),
        "models": [],
        "total_num_files": 0,
        "total_size_bytes": 0,
        "effective_block_sizes": [],
        "disk_max_bytes": cfg_disk_max,
        "hot_cache_max_bytes": 0,
        "hot_cache_size_bytes": 0,
        "hot_cache_entries": 0,
    }

    if engine_pool is None:
        return payload

    block_sizes = set()
    live_splash_dirs = set()
    ssd_files: dict[Path, int] = {}

    for model_info in engine_pool.get_status().get("models", []):
        model_id = model_info.get("id")
        if not model_id:
            continue
        if model_filter and model_id != model_filter:
            continue
        if not model_info.get("loaded"):
            continue

        entry = engine_pool._entries.get(model_id)
        if entry is None or entry.engine is None:
            continue

        scheduler, _core = _extract_engine_handles(entry.engine)

        runtime_stats = None
        if scheduler is not None and hasattr(scheduler, "get_ssd_cache_stats"):
            try:
                runtime_stats = scheduler.get_ssd_cache_stats()
            except Exception as exc:
                logger.warning(
                    "Failed to collect runtime cache stats for model '%s': %s",
                    model_id,
                    exc,
                )
                continue
        elif hasattr(entry.engine, "get_runtime_cache_stats"):
            # External engines (Splash) adapt their own cache stats to the
            # same shape.
            try:
                runtime_stats = entry.engine.get_runtime_cache_stats()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to collect runtime cache stats for model '%s': %s",
                    model_id,
                    exc,
                )
                continue

        if not runtime_stats and model_info.get("cluster"):
            # Distributed engines own no local scheduler; fall back to rank
            # zero's telemetry cache counters (kept out of the tiered hot/SSD
            # columns and aggregates — see _distributed_runtime_cache_stats).
            runtime_stats = _distributed_runtime_cache_stats(entry.engine)

        if not runtime_stats:
            continue

        block_size = runtime_stats.get("block_size")
        indexed_blocks = runtime_stats.get("indexed_blocks")

        ssd_stats = _to_stats_dict(runtime_stats.get("ssd_cache"))

        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        scheduler_model_name = getattr(
            getattr(scheduler, "config", None), "model_name", ""
        )
        if ssd_manager is not None and hasattr(ssd_manager, "get_stats_for_model"):
            try:
                scoped_ssd_stats = ssd_manager.get_stats_for_model(
                    scheduler_model_name or model_id
                )
                if is_dataclass(scoped_ssd_stats) or isinstance(scoped_ssd_stats, dict):
                    ssd_stats = _to_stats_dict(scoped_ssd_stats)
            except Exception as exc:
                logger.warning(
                    "Failed to collect model-scoped SSD cache stats for model '%s': %s",
                    model_id,
                    exc,
                )

        prefix_stats = _to_stats_dict(runtime_stats.get("prefix_cache"))

        indexed_blocks_value = indexed_blocks if isinstance(indexed_blocks, int) else 0
        if not isinstance(block_size, int) or block_size <= 0:
            block_size = int(prefix_stats.get("block_size", 0) or 0)

        prefix_ints = _int_fields(
            prefix_stats,
            (
                "partial_block_skips",
                "partial_tokens_skipped",
                "last_partial_tokens_skipped",
                "last_tokens_to_next_block",
                "gdn_checkpoint_loads",
                "gdn_checkpoint_walkbacks",
            ),
        )
        has_sub_block_cache = (
            indexed_blocks_value == 0
            and isinstance(block_size, int)
            and block_size > 0
            and prefix_ints["partial_block_skips"] > 0
        )

        gdn_staging = runtime_stats.get("gdn_staging")
        gdn_staging = gdn_staging if isinstance(gdn_staging, dict) else {}
        gdn_last_restore = prefix_stats.get("gdn_last_restore")
        gdn_last_restore = (
            gdn_last_restore if isinstance(gdn_last_restore, dict) else None
        )
        boundary_snapshots = runtime_stats.get("boundary_snapshots")
        boundary_snapshots = (
            boundary_snapshots if isinstance(boundary_snapshots, dict) else None
        )
        last_prefix_lookup = runtime_stats.get("last_prefix_lookup")
        last_prefix_lookup = (
            last_prefix_lookup if isinstance(last_prefix_lookup, dict) else None
        )

        gdn_staging_payload = {
            **_int_fields(
                gdn_staging,
                (
                    "pending_bytes",
                    "pending_peak_bytes",
                    "state_dequantizations",
                    "encode_failures",
                    "decode_failures",
                    "capability_fallbacks",
                    "legacy_fp32_fallbacks",
                    "sidecar_count",
                    "sidecar_size_bytes",
                ),
            ),
            "backpressure_ms": float(gdn_staging.get("backpressure_ms", 0) or 0),
            "state_dtype": str(gdn_staging.get("state_dtype", "fp32") or "fp32"),
        }
        ssd_counter_fields = (
            "hits",
            "misses",
            "evictions",
            "saves",
            "saves_persisted",
            "loads",
            "errors",
            "ssd_write_drops",
            "ssd_inline_write_fallbacks",
            "evict_unlink_failures",
            "hot_cache_hits",
            "hot_cache_evictions",
            "hot_cache_promotions",
            "hot_cache_promotion_failures",
        )

        model_payload = {
            "id": model_id,
            "block_size": block_size,
            "indexed_blocks": indexed_blocks_value,
            "indexed_blocks_display": (
                f"<{block_size}" if has_sub_block_cache else str(indexed_blocks_value)
            ),
            "has_sub_block_cache": has_sub_block_cache,
            **prefix_ints,
            **_int_fields(
                ssd_stats,
                (
                    "num_files",
                    "total_size_bytes",
                    "max_size_bytes",
                    "hot_cache_max_bytes",
                    "hot_cache_size_bytes",
                    "hot_cache_entries",
                ),
            ),
            "gdn_last_restore": gdn_last_restore,
            "gdn_staging": gdn_staging_payload,
        }

        if boundary_snapshots is not None:
            model_payload["boundary_snapshots"] = boundary_snapshots
        if last_prefix_lookup is not None:
            model_payload["last_prefix_lookup"] = last_prefix_lookup

        for field in ssd_counter_fields:
            if field in ssd_stats:
                model_payload[field] = int(ssd_stats.get(field, 0) or 0)

        cache_rates = runtime_stats.get("cache_rates")
        if cache_rates:
            model_payload["cache_rates"] = cache_rates

        rank_prompt_cache = runtime_stats.get("rank_prompt_cache")
        if isinstance(rank_prompt_cache, dict):
            # Label the row so the UI presents these as rank-local prompt
            # cache/snapshot stats, never as the tiered hot/SSD cache. Every
            # tiered numeric field above stays 0, so the hot-cache and SSD
            # aggregates are unaffected.
            model_payload["cache_tier"] = "rank-prompt-snapshot"
            model_payload["rank_prompt_cache"] = rank_prompt_cache

        splash_cache = runtime_stats.get("splash_cache")
        if isinstance(splash_cache, dict):
            model_payload["cache_tier"] = "splash"
            model_payload["splash_cache"] = splash_cache
            if isinstance(entry.engine, SplashEngine) and entry.engine.ssd_cache_dir:
                live_splash_dirs.add(entry.engine.ssd_cache_dir)

        payload["models"].append(model_payload)
        if ssd_manager is not None and not model_filter:
            # Managers share one SSD directory and budget, and each also tracks
            # blocks of unloaded models. Count every tracked file once.
            ssd_files.update(ssd_manager.get_tracked_files())
        else:
            payload["total_num_files"] += model_payload["num_files"]
            payload["total_size_bytes"] += model_payload["total_size_bytes"]

        if isinstance(block_size, int) and block_size > 0:
            block_sizes.add(block_size)

    payload["total_num_files"] += len(ssd_files)
    payload["total_size_bytes"] += sum(ssd_files.values())
    payload["effective_block_sizes"] = sorted(block_sizes)

    # Aggregate hot-cache and disk-max across models. Hot cache max is a single
    # process-wide budget shared by all loaded model managers, so keep the
    # largest reported cap instead of summing per-model rows. Disk max also
    # keeps the config fallback via max() because a single SSD cache directory
    # is shared — the effective cap is the largest configured limit, not a
    # per-model sum.
    hot_cache_max = 0
    disk_max = payload["disk_max_bytes"]
    hot_cache_size_total = 0
    hot_cache_entries_total = 0
    for m in payload["models"]:
        hot_cache_size_total += m.get("hot_cache_size_bytes", 0)
        hot_cache_entries_total += m.get("hot_cache_entries", 0)
        hot_cache_max = max(hot_cache_max, m.get("hot_cache_max_bytes", 0))
        disk_max = max(disk_max, m.get("max_size_bytes", 0))
    payload["hot_cache_max_bytes"] = hot_cache_max
    payload["hot_cache_size_bytes"] = hot_cache_size_total
    payload["hot_cache_entries"] = hot_cache_entries_total
    if (
        auto_size
        and not payload["models"]
        and engine_pool is not None
        and not ssd_cache_unavailable
    ):
        try:
            disk_max = cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        except (ValueError, OSError, TypeError) as exc:
            logger.warning("Could not read automatic SSD cache limit: %s", exc)
    payload["disk_max_bytes"] = disk_max

    # Fallback: if no loaded models contributed stats, scan the cache
    # directory directly so the dashboard still shows real disk usage.
    if payload["total_num_files"] == 0 and cache_dir.exists():
        try:
            num_files = 0
            total_bytes = 0
            for subdir in "0123456789abcdef":
                subdir_path = cache_dir / subdir
                if not subdir_path.exists():
                    continue
                for f in subdir_path.glob("*.safetensors"):
                    num_files += 1
                    total_bytes += f.stat().st_size
            sidecar_count, sidecar_bytes = _scan_offline_gdn_sidecars(cache_dir)
            payload["total_num_files"] = num_files + sidecar_count
            payload["total_size_bytes"] = total_bytes + sidecar_bytes
        except Exception as exc:
            logger.warning("Failed to scan SSD cache directory: %s", exc)

    try:
        files, size = scan_splash_ssd_cache(
            cache_dir / "splash", exclude=live_splash_dirs
        )
        payload["total_num_files"] += files
        payload["total_size_bytes"] += size
    except OSError as exc:
        logger.warning("Failed to scan Splash SSD cache: %s", exc)
    return payload


@router.get("/api/usage")
def get_usage_history(
    range: Literal["today", "yesterday", "7d", "30d", "90d", "month"] = "today",
    model: str = "",
    include_details: bool = False,
    *,
    is_admin: AdminDep,
):
    """Local hourly serving history. Sync route keeps SQLite off the event loop."""
    from ..server_metrics import get_server_metrics

    history = get_server_metrics().usage_history
    if history is None:
        raise HTTPException(status_code=503, detail="Usage history unavailable")
    try:
        # Exact canonical IDs allow filtering historical models no longer loaded.
        return history.query(range, model, include_details=include_details)
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail="Usage history unavailable"
        ) from exc


@router.get("/api/stats")
async def get_server_stats(
    model: str = "",
    scope: str = "session",
    *,
    is_admin: AdminDep,
):
    """Get server serving stats for the Status dashboard.

    Args:
        model: Filter by model ID. Empty string returns global aggregate.
        scope: "session" for current session, "alltime" for persisted totals.
    """
    from ..server import resolve_model_id
    from ..server_metrics import get_server_metrics

    metrics = get_server_metrics()
    resolved_model = resolve_model_id(model) or model if model else ""
    snapshot = metrics.get_snapshot(model_id=resolved_model, scope=scope)

    global_settings = _get_global_settings()
    host = global_settings.server.host if global_settings else "127.0.0.1"
    port = global_settings.server.port if global_settings else 8000
    scheme = "http"
    if global_settings and global_settings.tls.enabled:
        scheme = "https"
        port = global_settings.tls.port
    api_key_set = bool(global_settings and global_settings.auth.api_key)

    from ..custom_kernels import native_kernel_health
    from ..utils.install import get_cli_prefix

    # Build active_models data for the dashboard card.
    active_models_data = _build_active_models_data()
    runtime_cache_data = await asyncio.to_thread(
        _build_runtime_cache_observability,
        global_settings,
        model_filter=model,
    )
    engines = await asyncio.to_thread(_get_engine_info)

    return {
        **snapshot,
        "scheme": scheme,
        "host": host,
        "port": port,
        "api_key_set": api_key_set,
        "cli_prefix": get_cli_prefix(),
        "engines": engines,
        "custom_kernels": native_kernel_health(),
        "active_models": active_models_data,
        "runtime_cache": runtime_cache_data,
    }


@router.get("/api/activity")
async def get_server_activity(is_admin: AdminDep):
    """Return lightweight current model and request activity for live displays."""
    return {"active_models": _build_active_models_data()}


def _build_active_models_data() -> dict:
    """Build active models status for the dashboard Active Models card."""
    from ..prefill_progress import get_prefill_tracker

    engine_pool = _get_engine_pool()
    server_state = _get_server_state()
    if engine_pool is None:
        return {
            "models": [],
            "model_memory_used": 0,
            "model_memory_max": 0,
            "memory_pressure": {
                "enabled": False,
                "current_bytes": 0,
                "soft_bytes": 0,
                "hard_bytes": 0,
                "current_formatted": "0.0GB",
                "soft_formatted": "0.0GB",
                "hard_formatted": "0.0GB",
                "pressure_level": "ok",
            },
            "total_active_requests": 0,
            "total_waiting_requests": 0,
        }

    now = time.monotonic()
    tracker = get_prefill_tracker()
    status = engine_pool.get_status()
    enforcer = (
        getattr(server_state, "process_memory_enforcer", None)
        if server_state is not None
        else None
    )
    enforcer_status = None
    if enforcer is not None:
        try:
            enforcer_status = enforcer.get_status()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Memory enforcer status unavailable: %s", exc)
    models = []
    total_active = 0
    total_waiting = 0

    for model_info in status.get("models", []):
        if not model_info.get("loaded") and not model_info.get("is_loading"):
            continue

        model_id = model_info["id"]
        active_requests = 0
        waiting_requests = 0
        running_by_id = {}
        has_scheduler_snapshot = False
        waiting_ids = set()
        waiting = []
        activities = []

        # Get per-model active/waiting request counts.
        # Follow the same pattern as server.py /api/status endpoint.
        collector_request_ids: set = set()
        active_request_ids: set = set()
        activity_requests = 0
        entry = engine_pool._entries.get(model_id)
        if entry and entry.engine is not None:
            sched, core = _extract_engine_handles(entry.engine)
            if core is not None:
                collectors = getattr(core, "_output_collectors", {})
                try:
                    collector_request_ids = set(collectors.keys())
                except RuntimeError:
                    collector_request_ids = set()
            if sched is not None and hasattr(sched, "snapshot_for_admin"):
                snap = sched.snapshot_for_admin()
                has_scheduler_snapshot = True
                running_by_id = snap["running_by_id"]
                waiting_queue = snap["waiting"]
                waiting_requests = len(waiting_queue)
                waiting_ids = {req.request_id for req in waiting_queue}
                waiting = [
                    {
                        "request_id": req.request_id,
                        "queue_position": idx,
                        "elapsed_seconds": max(0.0, now - req.arrival_time),
                        "prompt_tokens": getattr(req, "num_prompt_tokens", 0),
                    }
                    for idx, req in enumerate(waiting_queue, start=1)
                ]
            if hasattr(entry.engine, "get_activity_snapshot"):
                # Requests the engine tracks itself (non-streaming and
                # external engines). Counted on top of any scheduler
                # snapshot; the two sources never overlap.
                snapshot = entry.engine.get_activity_snapshot()
                activity_requests = snapshot.get("active_requests", 0)
                activities = snapshot.get("activities", [])

        # Cluster (distributed) engines own no local scheduler or collectors;
        # their live stats come from rank zero's telemetry marker instead.
        cluster_live = None
        if model_info.get("cluster") and entry is not None and entry.engine is not None:
            get_live = getattr(entry.engine, "get_live_metrics", None)
            if callable(get_live):
                try:
                    cluster_live = get_live()
                except Exception:  # noqa: BLE001
                    logger.debug("cluster live metrics failed", exc_info=True)
        # A stale marker proves nothing about the ranks' current state; show
        # the model as idle rather than repeating outdated rates.
        cluster_metrics = (
            cluster_live["metrics"]
            if cluster_live is not None and not cluster_live.get("stale")
            else None
        )

        prefilling = tracker.get_model_progress(model_id)
        prefilling_ids = {p["request_id"] for p in prefilling}
        if has_scheduler_snapshot:
            active_request_ids = set(running_by_id) | prefilling_ids
        elif collector_request_ids:
            active_request_ids = collector_request_ids - waiting_ids
        if has_scheduler_snapshot or collector_request_ids:
            active_requests = len(active_request_ids)
        active_requests += activity_requests
        if cluster_metrics is not None:
            # Rank zero's count is the only live source for distributed rows.
            rank_active = cluster_metrics.get("active_requests", 0)
            active_requests = int(rank_active) if isinstance(rank_active, int) else 0

        # Generating = active requests that finished prefill.
        generating = []
        for rid in sorted(active_request_ids - prefilling_ids - waiting_ids):
            req = running_by_id.get(rid)
            generated_tokens = getattr(req, "num_output_tokens", 0) if req else 0
            started_at = getattr(req, "generation_started_at", None) if req else None
            last_activity_at = getattr(req, "last_activity_at", None) if req else None
            elapsed = max(0.0, now - started_at) if started_at else None
            last_activity_age = (
                max(0.0, now - last_activity_at) if last_activity_at else None
            )
            # Recent speed, so a row shows a speed change within seconds.
            tokens_per_second = live_decode_rate(
                getattr(req, "decode_marks", ()),
                generated_tokens,
                last_activity_at,
                started_at,
                now,
            )
            generating.append(
                {
                    "request_id": rid,
                    "elapsed_seconds": elapsed,
                    "generated_tokens": generated_tokens,
                    "tokens_per_second": tokens_per_second,
                    "last_activity_age_seconds": last_activity_age,
                    "prompt_tokens": getattr(req, "num_prompt_tokens", 0) if req else 0,
                    "max_tokens": getattr(req, "max_tokens", None) if req else None,
                }
            )

        # Engines that run requests outside an oMLX scheduler (Splash) report
        # the same prefill/generate rows themselves.
        get_live_requests = (
            getattr(entry.engine, "get_live_requests", None) if entry else None
        )
        if callable(get_live_requests):
            try:
                live = get_live_requests()
                prefilling = live["prefilling"]
                generating.extend(live["generating"])
                active_requests += len(live["prefilling"]) + len(live["generating"])
            except Exception:  # noqa: BLE001
                logger.debug("live request rows failed", exc_info=True)

        if cluster_metrics is not None:
            # Synthesize scheduler-shaped prefill/generate rows from rank
            # zero's most recent request sample so the existing sub-row
            # rendering applies unchanged.
            last = cluster_metrics.get("last_request")
            if isinstance(last, dict) and last.get("status") == "running":
                progress = last.get("prefill_progress")
                if isinstance(progress, dict) and progress.get("active"):
                    prefilling.append(
                        {
                            "request_id": "rank0",
                            "processed": progress.get("processed", 0),
                            "total": progress.get("total", 0),
                            "speed": progress.get("speed", 0.0),
                            "eta": progress.get("eta"),
                            "elapsed": progress.get("elapsed"),
                            "detail": "cluster prefill",
                        }
                    )
                elif last.get("decode_tps"):
                    generating.append(
                        {
                            "request_id": "rank0",
                            "elapsed_seconds": last.get("elapsed_seconds"),
                            "generated_tokens": last.get("completion_tokens", 0),
                            "tokens_per_second": last.get("decode_tps", 0.0),
                            "last_activity_age_seconds": cluster_live.get(
                                "age_seconds"
                            ),
                            "prompt_tokens": last.get("prompt_tokens", 0),
                            "max_tokens": None,
                        }
                    )

        loading_started_at = model_info.get("loading_started_at")
        loading_elapsed_seconds = (
            max(0.0, now - loading_started_at) if loading_started_at else None
        )
        loading_estimated_seconds = None
        loading_remaining_seconds_estimate = None
        if loading_elapsed_seconds is not None:
            estimated_size_gb = model_info.get("estimated_size", 0) / (1024**3)
            # Model loaders do not expose byte-level progress, so use a
            # deliberately conservative elapsed-time estimate and cap below
            # complete until the model is actually loaded.
            observed_seconds_per_gb = status.get("load_seconds_per_gb_estimate")
            observations = status.get("load_time_observations", 0)
            if observed_seconds_per_gb and observations >= 2:
                # Adapt to this machine/session once we have more than a
                # single potentially-misleading sample.
                loading_estimated_seconds = max(
                    3.0,
                    1.0 + estimated_size_gb * float(observed_seconds_per_gb),
                )
                if loading_elapsed_seconds < loading_estimated_seconds:
                    loading_remaining_seconds_estimate = max(
                        0.0, loading_estimated_seconds - loading_elapsed_seconds
                    )

        # Compute idle time and TTL remaining for loaded models.
        is_loaded = (
            model_info.get("loaded") and entry is not None and entry.engine is not None
        )
        last_access = model_info.get("last_access")
        idle_seconds: float | None = None
        ttl_remaining_seconds: float | None = None

        if is_loaded:
            if active_requests or waiting_requests or getattr(entry, "in_use", 0) > 0:
                idle_seconds = 0.0
            elif last_access is not None and last_access > 0:
                idle_seconds = max(0.0, time.time() - last_access)

        # Determine effective TTL: transient override, then per-model ttl_seconds, then global idle_timeout.
        effective_ttl: int | None = None
        never_expire = bool(
            is_loaded
            and entry is not None
            and getattr(entry, "runtime_ttl_never_expire", False)
        )
        if (
            is_loaded
            and entry is not None
            and not never_expire
            and getattr(entry, "runtime_ttl_seconds", None) is not None
        ):
            effective_ttl = entry.runtime_ttl_seconds
        settings_manager = _get_settings_manager()
        if (
            not never_expire
            and effective_ttl is None
            and is_loaded
            and settings_manager is not None
        ):
            model_settings = settings_manager.get_settings(model_id)
            if (
                model_settings is not None
                and getattr(model_settings, "ttl_seconds", None) is not None
            ):
                effective_ttl = model_settings.ttl_seconds
        if not never_expire and effective_ttl is None:
            global_settings = _get_global_settings()
            if global_settings is not None:
                gt = getattr(global_settings, "idle_timeout", None)
                if gt is not None:
                    effective_ttl = getattr(gt, "idle_timeout_seconds", None)

        if is_loaded and effective_ttl is not None and idle_seconds is not None:
            ttl_remaining_seconds = max(0.0, effective_ttl - idle_seconds)

        # Cluster rows come from rank zero's sample and carry no engine id.
        request_abort = (
            entry is not None
            and callable(getattr(entry.engine, "abort_request", None))
            and not model_info.get("cluster")
        )

        models.append(
            {
                "id": model_id,
                **_model_size_fields(model_info),
                "pinned": model_info.get("pinned", False),
                "is_loading": model_info.get("is_loading", False),
                "loading_elapsed_seconds": loading_elapsed_seconds,
                "loading_estimated_seconds": loading_estimated_seconds,
                "loading_remaining_seconds_estimate": loading_remaining_seconds_estimate,
                "active_requests": active_requests,
                "waiting_requests": waiting_requests,
                "waiting": waiting,
                "activities": activities,
                "prefilling": prefilling,
                "generating": generating,
                "request_abort": request_abort,
                "idle_seconds": idle_seconds,
                "ttl_remaining_seconds": ttl_remaining_seconds,
                "sym_block": model_info.get("sym_block"),
                "drafter_error": model_info.get("drafter_error"),
                "profile_load_failures": model_info.get("profile_load_failures") or {},
                "cluster": (
                    {**model_info["cluster"], "live": cluster_live}
                    if model_info.get("cluster")
                    else None
                ),
            }
        )

        total_active += active_requests
        total_waiting += waiting_requests

    # model_memory_used reports phys_footprint (whole process) when the
    # enforcer is running so the UI's usage bar matches the value used to
    # drive eviction. model_memory_max is the final_ceiling from
    # enforcer.get_final_ceiling().
    es = enforcer_status or {}
    if es.get("enabled"):
        memory_used = es.get("current_bytes", 0)
        memory_max = es.get("ceiling_bytes", 0)
    else:
        memory_used = status.get("current_model_memory", 0)
        memory_max = status.get("final_ceiling", 0)
    return {
        "models": models,
        "model_memory_used": memory_used,
        "model_memory_max": memory_max,
        "memory_pressure": {
            "enabled": bool(es.get("enabled")),
            "current_bytes": es.get("current_bytes", 0),
            "soft_bytes": es.get("soft_bytes", 0),
            "hard_bytes": es.get("hard_bytes", 0),
            "current_formatted": es.get("current_formatted", "0.0GB"),
            "soft_formatted": es.get("soft_formatted", "0.0GB"),
            "hard_formatted": es.get("hard_formatted", "0.0GB"),
            "pressure_level": es.get("pressure_level", "ok"),
        },
        "total_active_requests": total_active,
        "total_waiting_requests": total_waiting,
    }


@router.post("/api/stats/clear")
async def clear_server_stats(is_admin: AdminDep):
    """Clear session server metrics."""
    from ..server_metrics import get_server_metrics

    get_server_metrics().clear_metrics()
    return {"status": "ok"}


@router.post("/api/stats/clear-alltime")
async def clear_alltime_stats(is_admin: AdminDep):
    """Clear all-time server metrics and delete persisted stats file."""
    from ..server_metrics import get_server_metrics

    get_server_metrics().clear_alltime_metrics()
    return {"status": "ok"}


def _iter_loaded_engine_records():
    """Yield (model_id, scheduler-or-None, core) for each loaded model.

    Traverses the internal engine hierarchy: pool entry → async engine →
    core engine → scheduler.
    """
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        return
    for model_info in engine_pool.get_status().get("models", []):
        model_id = model_info.get("id")
        if not model_id or not model_info.get("loaded"):
            continue
        entry = engine_pool._entries.get(model_id)
        if entry is None or entry.engine is None:
            continue
        # DistributedBatchedEngine is stored directly in the pool; local
        # batched engines retain the historical async-wrapper chain.
        direct = entry.engine
        async_core = getattr(direct, "_engine", None)
        core = (
            direct
            if callable(getattr(direct, "clear_prompt_caches", None))
            else getattr(async_core, "engine", None) if async_core is not None else None
        )
        scheduler = getattr(core, "scheduler", None) if core is not None else None
        if scheduler is None:
            scheduler = getattr(direct, "scheduler", None)
        if core is not None:
            yield model_id, scheduler, core


def _iter_loaded_scheduler_records():
    """Yield local scheduler records, excluding distributed proxy engines."""

    for model_id, scheduler, core in _iter_loaded_engine_records():
        if scheduler is not None:
            yield model_id, scheduler, core


async def _clear_distributed_prompt_caches(
    *, ssd: bool = False, hot: bool = False
) -> tuple[int, int, list[str], list[tuple[str, object, object]]]:
    """Clear SSD or hot prompt caches across distributed engines."""
    count = 0
    ranks = 0
    failures: list[str] = []
    local_records: list[tuple[str, object, object]] = []
    field = "ssd_deleted" if ssd else "hot_cleared"
    kind = "SSD" if ssd else "hot"
    kwargs = {"ssd": True} if ssd else {"hot": True}
    for model_id, scheduler, core in _iter_loaded_engine_records():
        distributed_clear = getattr(core, "clear_prompt_caches", None)
        if callable(distributed_clear):
            try:
                report = await distributed_clear(**kwargs)
                count += int(report.get(field, 0))
                ranks += len(report.get("ranks", ()))
            except Exception as exc:
                logger.warning(
                    "Failed to clear distributed %s cache for model '%s': %s",
                    kind,
                    model_id,
                    exc,
                )
                failures.append(f"{model_id}: {exc}")
        else:
            local_records.append((model_id, scheduler, core))
    return count, ranks, failures, local_records


def _clear_ssd_cache_disk_files(cache_dir: Path) -> int:
    """Remove leftover SSD cache safetensors and offline GDN sidecars."""
    deleted = 0
    if not cache_dir.exists():
        return deleted
    try:
        for subdir in "0123456789abcdef":
            subdir_path = cache_dir / subdir
            if not subdir_path.exists():
                continue
            for f in subdir_path.glob("*.safetensors"):
                try:
                    f.unlink()
                    deleted += 1
                except OSError:
                    pass
        sidecar_count, _ = _scan_offline_gdn_sidecars(cache_dir, clear=True)
        deleted += sidecar_count
    except Exception as exc:
        logger.warning("Failed to clean SSD cache directory: %s", exc)
    return deleted


def _clear_local_cluster_cache_roots(cluster_roots: tuple[Path, ...]) -> int:
    """Remove cold local distributed SSD cache trees and return deleted file count."""
    deleted = 0
    for cluster_root in cluster_roots:
        if not cluster_root.exists():
            continue
        try:
            deleted += sum(1 for item in cluster_root.rglob("*") if item.is_file())
            shutil.rmtree(cluster_root)
        except Exception as exc:
            logger.warning(
                "Failed to clean distributed SSD cache directory %s: %s",
                cluster_root,
                exc,
            )
    return deleted


@router.post("/api/ssd-cache/clear")
async def clear_ssd_cache(is_admin: AdminDep):
    """Clear all SSD cache files for all loaded models."""
    total_deleted = 0
    distributed_ranks = 0
    distributed_failures = []

    global_settings = _get_global_settings()
    if global_settings is not None:
        cache_root = (
            global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
            / "splash"
        )
        pool = _get_engine_pool()
        clear_splash = getattr(pool, "clear_splash_ssd_cache", None)
        try:
            if callable(clear_splash):
                total_deleted += await clear_splash(cache_root)
            else:
                splash_deleted, _ = await asyncio.to_thread(
                    scan_splash_ssd_cache, cache_root, clear=True
                )
                total_deleted += splash_deleted
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                status_code=503, detail=f"Could not delete Splash SSD cache: {exc}"
            ) from exc

    dist_deleted, distributed_ranks, distributed_failures, local_records = (
        await _clear_distributed_prompt_caches(ssd=True)
    )
    total_deleted += dist_deleted
    for model_id, scheduler, _core in local_records:
        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        if ssd_manager is not None:
            try:
                total_deleted += await asyncio.to_thread(ssd_manager.clear)
            except Exception as exc:
                logger.warning(
                    "Failed to clear SSD cache for model '%s': %s",
                    model_id,
                    exc,
                )

    # Phase 2: remove any remaining files on disk (covers unloaded models)
    global_settings = _get_global_settings()
    if global_settings is not None:
        cache_dir = global_settings.cache.get_ssd_cache_dir(
            global_settings.base_path,
        )
        total_deleted += await asyncio.to_thread(_clear_ssd_cache_disk_files, cache_dir)

        # When no distributed engine is resident, no rank-local maintenance
        # endpoint exists. Clear the coordinator's cold cluster trees directly
        # and ask every configured peer to resolve and clear its own paths.
        if distributed_ranks == 0:
            cluster_roots = (
                cache_dir / "cluster-prompt-snapshots",
                Path(global_settings.base_path) / "cluster/runtime/prompt-cache-ssd",
            )
            total_deleted += await asyncio.to_thread(
                _clear_local_cluster_cache_roots, cluster_roots
            )
            try:
                remote_deleted, configured_ranks = await asyncio.to_thread(
                    _clear_cold_remote_cluster_cache_roots,
                    cluster_roots,
                )
                total_deleted += remote_deleted
                distributed_ranks = configured_ranks
            except Exception as exc:
                logger.warning("Failed to clean cold peer SSD cache: %s", exc)
                distributed_failures.append(f"cold cluster peers: {exc}")

    if distributed_failures:
        raise HTTPException(
            status_code=503,
            detail="; ".join(distributed_failures)[:1000],
        )
    return {
        "status": "ok",
        "total_deleted": total_deleted,
        "distributed_ranks": distributed_ranks,
    }


@router.post("/api/hot-cache/clear")
async def clear_hot_cache(is_admin: AdminDep):
    """Clear the in-memory hot cache and release the buffers it held.

    Dropping hot cache entries releases Python references, but MLX may keep
    now-unused buffers in its allocator pool. Reclaim through the scheduler's
    synchronized clear path so active engine streams and async store-cache
    workers keep the same Metal safety barriers used by generation.
    """
    import gc

    from ..engine_core import get_mlx_executor
    from ..scheduler import _sync_and_clear_cache
    from ..utils.proc_memory import get_phys_footprint

    footprint_before = get_phys_footprint()
    reclaim_targets = []
    total_cleared, distributed_ranks, distributed_failures, _ = (
        await _clear_distributed_prompt_caches(hot=True)
    )
    for model_id, scheduler, core in _iter_loaded_scheduler_records():
        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        if ssd_manager is not None and hasattr(ssd_manager, "clear_hot_cache"):
            try:
                total_cleared += ssd_manager.clear_hot_cache()
            except Exception as exc:
                logger.warning(
                    "Failed to clear hot cache for model '%s': %s",
                    model_id,
                    exc,
                )
        rate_tracker = getattr(scheduler, "_cache_rate_tracker", None)
        if rate_tracker is not None:
            rate_tracker.clear()
        executor = getattr(core, "_mlx_executor", None)
        if executor is not None:
            reclaim_targets.append(
                (model_id, executor, getattr(scheduler, "_stream", None))
            )

    # Also clear managers orphaned by an abnormal teardown: they hold live
    # hot cache but are no longer attached to a loaded scheduler, so the loop
    # above cannot reach them. The shared budget still references them.
    pool = _get_engine_pool()
    budget = getattr(getattr(pool, "_scheduler_config", None), "hot_cache_budget", None)
    if budget is not None and hasattr(budget, "clear_all_owners"):
        try:
            total_cleared += budget.clear_all_owners()
        except Exception as exc:
            logger.warning("Failed to clear orphaned hot caches: %s", exc)

    # Return pooled buffers to the OS using scheduler._sync_and_clear_cache(),
    # the same lock/synchronize/clear helper used by generation. Run on each
    # loaded engine's executor so its thread-local stream is present. If every
    # model has been unloaded, still run one reclaim on the fallback executor so
    # orphaned/no-loaded hot cache cleanup can release MLX's allocator pool.
    gc.collect()
    loop = asyncio.get_running_loop()
    if reclaim_targets:
        for model_id, executor, stream in reclaim_targets:
            try:
                await loop.run_in_executor(executor, _sync_and_clear_cache, stream)
            except RuntimeError as exc:
                if is_command_buffer_error(exc):
                    # Keep reclaiming the other engines.
                    logger.warning(
                        "Metal command buffer error while reclaiming MLX "
                        "buffers for model '%s': %s",
                        model_id,
                        exc,
                    )
                    continue
                if "cannot schedule new futures after shutdown" not in str(exc):
                    raise
                logger.warning(
                    "Engine executor unavailable while reclaiming MLX buffers "
                    "for model '%s': %s",
                    model_id,
                    exc,
                )
                await loop.run_in_executor(get_mlx_executor(), _sync_and_clear_cache)
    else:
        await loop.run_in_executor(get_mlx_executor(), _sync_and_clear_cache)
    bytes_reclaimed = max(0, footprint_before - get_phys_footprint())

    if distributed_failures:
        raise HTTPException(
            status_code=503,
            detail="; ".join(distributed_failures)[:1000],
        )
    return {
        "status": "ok",
        "total_cleared": total_cleared,
        "bytes_reclaimed": bytes_reclaimed,
        "distributed_ranks": distributed_ranks,
    }


def _normalize_probe_tool_calls(messages: list[dict]) -> list[dict]:
    """Parse echoed tool_call arguments (JSON string -> object) for templating.

    Native tool-calling chat templates (GLM, Qwen3.x, MiniMax) iterate
    ``tool_call.function.arguments.items()``, but the OpenAI wire form sends
    ``arguments`` as a JSON string. Rendering the string form raises
    ``'str object' has no attribute 'items'`` and the probe 400s, so any
    conversation that used tools reports an error (hollow cache dot) instead
    of a real hit/miss. The chat path parses these before rendering; mirror
    that here so (a) tool conversations tokenize and (b) the probe's block
    hashes line up with what a real prefill produced. Returns shallow copies
    so the caller's message dicts are left untouched.
    """
    normalized: list[dict] = []
    for msg in messages:
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not tool_calls:
            normalized.append(msg)
            continue
        new_calls = []
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and "arguments" in fn:
                arguments = _coerce_tool_call_arguments(fn["arguments"])
                tc = {
                    **tc,
                    "function": {**fn, "arguments": _try_parse_json(arguments)},
                }
            new_calls.append(tc)
        normalized.append({**msg, "tool_calls": new_calls})
    return normalized


def _probe_chat_template_kwargs(
    request: "CacheProbeRequest",
    *,
    preserve_thinking_default: bool | None = None,
) -> dict | None:
    """Chat-template kwargs the scheduler would actually prefill this with.

    The probe answers "is this prompt cached", so it has to render byte-for
    byte what a real turn renders. Rendering with the caller's kwargs alone
    ignores the model's own settings — a model with enable_thinking set (or
    any forced/persisted chat_template_kwargs) then hashes a prompt that is
    never prefilled, and since the block walk stops at the first miss, every
    block reports cold.
    """
    settings = None
    if _get_settings_manager is not None:
        try:
            manager = _get_settings_manager()
            if manager is not None:
                settings = manager.get_settings_for_request(
                    request.model_id,
                    resolved_model_id=request.model_id,
                )
        except Exception:
            # A settings lookup failure must not break probing outright —
            # fall back to the caller's kwargs (pre-fix behaviour).
            logger.warning(
                "cache probe: model settings lookup failed for %s; "
                "rendering with request kwargs only",
                request.model_id,
                exc_info=True,
            )
            settings = None
    return (
        merge_chat_template_kwargs(
            settings,
            request.chat_template_kwargs,
            thinking_budget=request.thinking_budget,
            preserve_thinking_default=preserve_thinking_default,
        )
        or None
    )


@router.post("/api/cache/probe")
async def probe_cache(
    request: CacheProbeRequest,
    is_admin: AdminDep,
):
    """Probe cache state for a chat message list.

    Classifies each block of the rendered prompt into one of three buckets:
    - ``blocks_ssd_hot``: in the SSD manager's hot cache (RAM copy of cold
      blocks, ready to mount without disk read)
    - ``blocks_ssd_disk``: only in the SSD index on disk
    - ``blocks_cold``: not cached anywhere (requires full prefill)

    The split is computed via a walk of the chain-hashed block sequence — the
    same hashing the scheduler uses at prefill time. The model must be loaded
    for the probe to run; unloaded models return ``model_loaded: false``.
    """
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool._entries.get(request.model_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model not found: {request.model_id}"
        )
    if entry.engine is None:
        return {
            "model_id": request.model_id,
            "model_loaded": False,
            "reason": "Model is not loaded — load it to enable cache probing.",
        }

    engine = entry.engine
    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        raise HTTPException(
            status_code=400,
            detail="Model tokenizer does not support chat templating.",
        )

    # Reach into the scheduler to access the prefix index and SSD manager.
    async_core = getattr(engine, "_engine", None)
    core = getattr(async_core, "engine", None) if async_core is not None else None
    scheduler = getattr(core, "scheduler", None) if core is not None else None
    if scheduler is None:
        raise HTTPException(
            status_code=500, detail="Scheduler unavailable for loaded model."
        )

    prefix_cache = getattr(scheduler, "block_aware_cache", None)
    ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
    paged_cache = getattr(scheduler, "paged_cache_manager", None)
    block_size = getattr(
        getattr(scheduler, "config", None), "paged_cache_block_size", 0
    )
    if not block_size and prefix_cache is not None:
        block_size = getattr(prefix_cache, "block_size", 0)
    if not block_size:
        raise HTTPException(
            status_code=500,
            detail="Cache block size unavailable — cache may not be enabled.",
        )

    # Render + tokenize the prompt using the same path as generation so the
    # hashes line up with what the scheduler would produce at prefill.
    try:
        messages = _normalize_probe_tool_calls(request.messages)
        if hasattr(engine, "_preprocess_messages"):
            messages = engine._preprocess_messages(messages)
        try:
            from ..api.tool_calling import convert_tools_for_template  # type: ignore

            template_tools = (
                convert_tools_for_template(request.tools) if request.tools else None
            )
        except Exception:
            template_tools = request.tools or None
        if hasattr(engine, "_apply_chat_template"):
            prompt = engine._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=_probe_chat_template_kwargs(
                    request,
                    preserve_thinking_default=getattr(
                        entry, "preserve_thinking_default", None
                    ),
                ),
            )
        else:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        token_ids = list(tokenizer.encode(prompt))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to tokenize messages: {exc}"
        )

    total_tokens = len(token_ids)
    if total_tokens == 0:
        return {
            "model_id": request.model_id,
            "model_loaded": True,
            "total_tokens": 0,
            "block_size": block_size,
            "total_blocks": 0,
            "blocks_ssd_hot": 0,
            "blocks_ssd_disk": 0,
            "blocks_cold": 0,
            "ssd_hit_tokens": 0,
            "cold_tokens": 0,
        }

    # Compute chain-hashed block sequence.
    from ..cache.paged_cache import compute_block_hash

    model_name = getattr(paged_cache, "model_name", None) if paged_cache else None
    ssd_index = getattr(ssd_manager, "_index", None) if ssd_manager else None
    ssd_hot = getattr(ssd_manager, "_hot_cache", None) if ssd_manager else None

    # The cache is a contiguous prefix (each block chain-hashed from the
    # previous), so we walk block-by-block until the first retrievability
    # miss — after that, every subsequent block is necessarily cold.
    #
    # Ground truth for "cached" in paged-SSD mode is retrievability:
    # hot_cache (RAM copy) OR ssd_index (on disk). BlockAwarePrefixCache's
    # internal prefix index is deliberately NOT consulted — it tracks every
    # hash the scheduler has seen and isn't cleared by clear_ssd_cache(),
    # so relying on it would report false positives after a manual wipe.
    blocks_ssd_hot = 0
    blocks_ssd_disk = 0
    ssd_hit_tokens = 0

    parent_hash = b""
    total_blocks = (total_tokens + block_size - 1) // block_size

    for start in range(0, total_tokens, block_size):
        end = min(start + block_size, total_tokens)
        block_tokens = token_ids[start:end]
        if not block_tokens:
            break

        block_hash = compute_block_hash(
            parent_hash,
            block_tokens,
            extra_keys=None,
            model_name=model_name,
            cache_revision=getattr(paged_cache, "cache_revision", None),
        )
        parent_hash = block_hash

        in_ssd_hot = ssd_hot is not None and block_hash in ssd_hot
        in_ssd_disk = False
        if ssd_index is not None:
            try:
                in_ssd_disk = ssd_index.contains(block_hash)
            except Exception:
                in_ssd_disk = False

        if not (in_ssd_hot or in_ssd_disk):
            break

        if in_ssd_hot:
            blocks_ssd_hot += 1
        else:
            blocks_ssd_disk += 1
        ssd_hit_tokens += len(block_tokens)

    cached_blocks = blocks_ssd_hot + blocks_ssd_disk
    blocks_cold = max(total_blocks - cached_blocks, 0)

    return {
        "model_id": request.model_id,
        "model_loaded": True,
        "total_tokens": total_tokens,
        "block_size": block_size,
        "total_blocks": total_blocks,
        "blocks_ssd_hot": blocks_ssd_hot,
        "blocks_ssd_disk": blocks_ssd_disk,
        "blocks_cold": blocks_cold,
        "ssd_hit_tokens": ssd_hit_tokens,
        "cold_tokens": max(total_tokens - ssd_hit_tokens, 0),
    }


# =============================================================================
# HuggingFace Downloader API Routes
# =============================================================================


def _require_downloader(downloader, label: str):
    if downloader is None:
        raise HTTPException(status_code=503, detail=label)
    return downloader


async def _hub_call(provider_name: str, coro):
    try:
        return await coro
    except TimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail=f"{provider_name} API request timed out. The service may be temporarily unavailable.",
        ) from e
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=502, detail=str(e)) from e


async def _dl_start(downloader, label: str, *args, **kwargs):
    dl = _require_downloader(downloader, label)
    try:
        task = await dl.start_download(*args, **kwargs)
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


async def _dl_cancel(downloader, label: str, task_id: str):
    if not await _require_downloader(downloader, label).cancel_download(task_id):
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


async def _dl_pause(downloader, label: str, task_id: str):
    if not await _require_downloader(downloader, label).pause_download(task_id):
        raise HTTPException(status_code=404, detail="Task not found or not pausable")
    return {"success": True}


async def _dl_resume(downloader, label: str, task_id: str, token: str):
    try:
        task = await _require_downloader(downloader, label).resume_download(
            task_id, token
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


async def _dl_retry(downloader, label: str, task_id: str, token: str):
    try:
        task = await _require_downloader(downloader, label).retry_download(
            task_id, token
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _completed_model_paths() -> set[Path]:
    paths: set[Path] = set()
    engine_pool = _get_engine_pool() if _get_engine_pool is not None else None
    if engine_pool is None:
        return paths
    status = engine_pool.get_status()
    for entry in status.get("models", []):
        raw_path = entry.get("model_path") if isinstance(entry, dict) else None
        if not raw_path:
            continue
        try:
            paths.add(Path(raw_path).resolve())
        except (OSError, RuntimeError):
            continue
    return paths


def _dl_remove(downloader, label: str, task_id: str, *, delete_files: bool = False):
    dl = _require_downloader(downloader, label)
    completed_paths = _completed_model_paths() if delete_files else None
    try:
        removed = dl.remove_task(
            task_id,
            delete_files=delete_files,
            completed_model_paths=completed_paths,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    if not removed:
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


def _register_downloader_queue_routes(
    prefix: str,
    dl_attr: str,
    not_init: str,
    start_model,
    retry_model,
    id_field: str,
    token_field: str,
    *,
    pass_files: bool = False,
) -> None:
    def _dl():
        return globals()[dl_attr]

    async def _parse(http_request: Request, model_cls, *, optional: bool = False):
        raw = await http_request.body()
        if optional and not raw.strip():
            return model_cls()
        try:
            payload = json.loads(raw) if raw.strip() else {}
            return model_cls.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def _start(http_request: Request, is_admin: AdminDep):
        req = await _parse(http_request, start_model)
        extra = {"files": req.files} if pass_files else {}
        return await _dl_start(
            _dl(), not_init, getattr(req, id_field), getattr(req, token_field), **extra
        )

    async def _tasks(is_admin: AdminDep):
        dl = _require_downloader(_dl(), not_init)
        return {
            "tasks": dl.get_tasks(),
            "disk_free_bytes": await asyncio.to_thread(
                get_host_disk_free_bytes, dl.model_dir
            ),
            "disk_reserved_bytes": dl.reserved_bytes(),
        }

    async def _cancel(task_id: str, is_admin: AdminDep):
        return await _dl_cancel(_dl(), not_init, task_id)

    async def _pause(task_id: str, is_admin: AdminDep):
        return await _dl_pause(_dl(), not_init, task_id)

    async def _resume(
        task_id: str,
        http_request: Request,
        is_admin: AdminDep,
    ):
        req = await _parse(http_request, retry_model, optional=True)
        return await _dl_resume(_dl(), not_init, task_id, getattr(req, token_field))

    async def _retry(
        task_id: str,
        http_request: Request,
        is_admin: AdminDep,
    ):
        req = await _parse(http_request, retry_model, optional=True)
        return await _dl_retry(_dl(), not_init, task_id, getattr(req, token_field))

    async def _remove(
        task_id: str,
        delete_files: bool = False,
        *,
        is_admin: AdminDep,
    ):
        return _dl_remove(_dl(), not_init, task_id, delete_files=delete_files)

    router.add_api_route(f"/api/{prefix}/download", _start, methods=["POST"])
    router.add_api_route(f"/api/{prefix}/tasks", _tasks, methods=["GET"])
    router.add_api_route(f"/api/{prefix}/cancel/{{task_id}}", _cancel, methods=["POST"])
    router.add_api_route(f"/api/{prefix}/pause/{{task_id}}", _pause, methods=["POST"])
    router.add_api_route(f"/api/{prefix}/resume/{{task_id}}", _resume, methods=["POST"])
    router.add_api_route(f"/api/{prefix}/retry/{{task_id}}", _retry, methods=["POST"])
    router.add_api_route(f"/api/{prefix}/task/{{task_id}}", _remove, methods=["DELETE"])


_HF_NOT_INIT = "Downloader not initialized"
_MS_NOT_INIT = "ModelScope downloader not initialized"
_register_downloader_queue_routes(
    "hf",
    "_hf_downloader",
    _HF_NOT_INIT,
    HFDownloadRequest,
    HFRetryRequest,
    "repo_id",
    "hf_token",
    pass_files=True,
)
_register_downloader_queue_routes(
    "ms",
    "_ms_downloader",
    _MS_NOT_INIT,
    MSDownloadRequest,
    MSRetryRequest,
    "model_id",
    "ms_token",
)


def _hf_model_format(model_format: str | None, mlx_only: bool) -> str:
    """The downloader's format filter; ``mlx_only`` is the older spelling."""
    if model_format is None:
        return "mlx" if mlx_only else "all"
    if model_format not in MODEL_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"model_format must be one of {', '.join(MODEL_FORMATS)}",
        )
    return model_format


@router.get("/api/hf/recommended")
async def get_recommended_models(
    mlx_only: bool = True,
    model_format: str | None = None,
    *,
    is_admin: AdminDep,
):
    """Get recommended models filtered by system memory."""
    _require_downloader(_hf_downloader, "Downloader not initialized")
    resolved_format = _hf_model_format(model_format, mlx_only)
    max_memory = _recommended_max_memory_bytes()
    from .hf_downloader import HFDownloader

    return await _hub_call(
        "HuggingFace",
        HFDownloader.get_recommended_models(
            max_memory_bytes=max_memory,
            result_limit=50,
            model_format=resolved_format,
        ),
    )


def _free_disk_bytes(path: str | Path) -> int:
    """Free bytes on the volume holding `path` (or its nearest existing parent)."""
    free = get_host_disk_free_bytes(path)
    return free if free is not None else 0


@router.get("/api/hf/recommendations")
async def get_model_recommendations(
    is_admin: AdminDep,
):
    """oQ models that fit this Mac, grouped for the downloader's Recommended tab."""
    _require_downloader(_hf_downloader, "Downloader not initialized")
    global_settings = _get_global_settings() if _get_global_settings else None
    result = await _hub_call(
        "HuggingFace",
        model_recommender.recommendations(getattr(global_settings, "memory", None)),
    )
    model_dir = _hf_downloader.model_dir
    result["disk"] = {
        "model_dir": str(model_dir),
        "free_bytes": await asyncio.to_thread(_free_disk_bytes, model_dir),
    }
    return result


@router.get("/api/hf/search")
async def search_hf_models(
    q: str = "",
    sort: str = "trending",
    limit: int = 100,
    mlx_only: bool = True,
    model_format: str | None = None,
    min_params: Optional[int] = None,
    max_params: Optional[int] = None,
    min_size: Optional[int] = None,
    max_size: Optional[int] = None,
    capabilities: str | None = None,
    sort_by_size: bool = False,
    sort_ascending: bool = False,
    *,
    is_admin: AdminDep,
):
    """Search HuggingFace models by query with filtering and sorting."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    resolved_format = _hf_model_format(model_format, mlx_only)
    from .hf_downloader import HFDownloader, parse_capabilities_param

    try:
        parsed_capabilities = parse_capabilities_param(capabilities)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return await _hub_call(
        "HuggingFace",
        HFDownloader.search_models(
            query=q.strip(),
            sort=sort,
            limit=min(limit, 100),
            model_format=resolved_format,
            min_params=min_params,
            max_params=max_params,
            min_size=min_size,
            max_size=max_size,
            capabilities=parsed_capabilities or None,
            sort_by_size=sort_by_size,
            sort_ascending=sort_ascending,
        ),
    )


@router.get("/api/hf/model-info")
async def get_hf_model_info(
    request: Request,
    repo_id: str = "",
    *,
    is_admin: AdminDep,
):
    """Get detailed model information from HuggingFace."""
    if not repo_id.strip():
        raise HTTPException(
            status_code=400, detail="Query parameter 'repo_id' is required"
        )
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    from .hf_downloader import HFDownloader

    repo_id = repo_id.strip()
    local_dir = (
        _hf_downloader.model_dir / repo_id
        if _hf_downloader is not None and _is_repo_id(repo_id)
        else None
    )
    try:
        result = await HFDownloader.get_model_info(
            repo_id=repo_id,
            local_dir=local_dir,
            token=request.headers.get("x-hf-token") or None,
        )
    # GatedRepoError subclasses RepositoryNotFoundError.
    except GatedRepoError:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Repository '{repo_id}' is gated. "
                "Please provide a valid HuggingFace token with access."
            ),
        )
    except RepositoryNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model '{repo_id}' not found")
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="HuggingFace API request timed out. The service may be temporarily unavailable.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))
    if _hf_downloader is not None:
        result["disk_free"] = await asyncio.to_thread(
            get_host_disk_free_bytes, _hf_downloader.model_dir
        )
        # An unfinished download resumes with Retry, not as an update.
        if _hf_downloader.has_unfinished_download(repo_id):
            result["update_files"] = []
    return result


@router.post("/api/hf/updates")
async def check_hf_updates(
    request: HFUpdateCheckRequest,
    is_admin: AdminDep,
):
    """Report downloaded models whose files changed on HuggingFace."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    return await _hf_downloader.check_updates(request.repo_ids, request.hf_token)


@router.get("/api/hf/models")
async def list_hf_models(is_admin: AdminDep):
    """List models in the discovery directories with disk size info."""
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_dirs = global_settings.get_effective_model_dirs()

    # One row per GGUF model, as discovery found them. No repo_id: a repo
    # holds several GGUFs, so one of them does not make the repo downloaded.
    try:
        engine_pool = _get_engine_pool() if _get_engine_pool else None
    except HTTPException:  # the server has not created the pool yet
        engine_pool = None
    pool_models = list(engine_pool.get_status()["models"]) if engine_pool else []

    def _scan_models() -> list[dict]:
        def _add_model(
            model_path: Path,
            model_name: str,
            *,
            source_repo_id: str | None = None,
            repo_id: str | None = None,
            source_type: str = "local",
        ) -> None:
            if model_name in seen_names:
                return
            seen_names.add(model_name)
            total_size = 0
            stack: list[Path | str] = [model_path]
            while stack:
                current = stack.pop()
                try:
                    with os.scandir(current) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    stack.append(entry.path)
                                elif entry.is_file():
                                    total_size += entry.stat().st_size
                            except FileNotFoundError:
                                continue
                except (FileNotFoundError, NotADirectoryError, PermissionError):
                    continue
            models.append(
                {
                    "name": model_name,
                    "path": str(model_path),
                    "display_name": _model_display_name(
                        model_name,
                        model_path,
                        model_dirs,
                        source_repo_id=source_repo_id,
                    ),
                    "size": total_size,
                    "size_formatted": format_size(total_size),
                    # Hub repo the folder came from, when its location reveals it.
                    "repo_id": repo_id or source_repo_id,
                    "source_type": source_type,
                }
            )

        def _add_adapter(model_path: Path, model_name: str, **kwargs) -> None:
            # Listed so it can be deleted; it is applied from a model's settings.
            count = len(models)
            _add_model(model_path, model_name, **kwargs)
            if len(models) > count:
                models[-1]["model_format"] = "lora"

        models: list[dict] = []
        seen_names: set[str] = set()
        # (folder, row name, source type) of folders of GGUF models.
        gguf_folders: list[tuple[Path, str, str]] = []
        for model_dir in model_dirs:
            if model_directory_access_error(
                model_dir
            ) is not None or is_ollama_models_dir(model_dir):
                continue
            dir_source_type = (
                "lmstudio" if is_lmstudio_models_dir(model_dir) else "local"
            )
            for subdir in sorted(model_dir.iterdir()):
                if not subdir.is_dir() or subdir.name.startswith("."):
                    continue

                if gguf.is_gguf_folder(subdir):
                    gguf_folders.append((subdir, subdir.name, dir_source_type))
                elif is_adapter_dir(subdir):
                    _add_adapter(subdir, subdir.name, source_type=dir_source_type)
                elif (subdir / "config.json").exists():
                    # Level 1: direct model folder
                    _add_model(subdir, subdir.name, source_type=dir_source_type)
                else:
                    # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
                    hf_resolved = _resolve_hf_cache_entry(subdir)
                    if hf_resolved is not None:
                        if gguf.is_gguf_folder(hf_resolved.snapshot_path):
                            folder, name = (
                                hf_resolved.snapshot_path,
                                hf_resolved.model_id,
                            )
                            gguf_folders.append((folder, name, "hf_cache"))
                        elif is_adapter_dir(hf_resolved.snapshot_path):
                            _add_adapter(
                                hf_resolved.snapshot_path,
                                hf_resolved.model_id,
                                source_repo_id=hf_resolved.source_repo_id,
                                source_type="hf_cache",
                            )
                        elif _is_hf_cache_mlx_compatible(
                            hf_resolved.snapshot_path, hf_resolved.source_repo_id
                        ):
                            _add_model(
                                hf_resolved.snapshot_path,
                                hf_resolved.model_id,
                                source_repo_id=hf_resolved.source_repo_id,
                                source_type="hf_cache",
                            )
                        continue

                    # Level 2: organization folder - scan children
                    for child in sorted(subdir.iterdir()):
                        if not child.is_dir() or child.name.startswith("."):
                            continue
                        if gguf.is_gguf_folder(child):
                            gguf_folders.append((child, child.name, dir_source_type))
                        elif is_adapter_dir(child):
                            _add_adapter(
                                child,
                                child.name,
                                repo_id=f"{subdir.name}/{child.name}",
                                source_type=dir_source_type,
                            )
                        elif (child / "config.json").exists():
                            _add_model(
                                child,
                                child.name,
                                repo_id=f"{subdir.name}/{child.name}",
                                source_type=dir_source_type,
                            )

        registered: set[Path] = set()
        for info in pool_models:
            if info.get("model_format") != "gguf" or info["id"] in seen_names:
                continue
            seen_names.add(info["id"])
            source = Path(info.get("source_path") or "")
            gguf_info = gguf.source_info(info["model_path"]) or {}
            folder = Path(gguf_info.get("directory") or source.parent)
            parts = gguf_info.get("source_parts") or []
            registered.update((folder / name).resolve() for name in parts)
            models.append(
                {
                    "name": info["id"],
                    "path": info.get("source_path"),
                    "display_name": _model_display_name(
                        info["id"],
                        None,
                        model_dirs,
                        source_repo_id=info.get("source_repo_id"),
                        source_path=info.get("source_path"),
                    ),
                    "size": info.get("estimated_size", 0),
                    "size_formatted": format_size(info.get("estimated_size", 0)),
                    "repo_id": None,
                    "source_type": info.get("source_type", "local"),
                    "model_format": "gguf",
                }
            )

        # A folder with GGUFs no model stands for (an unfinished split, an
        # unreadable file, subfolder copies) is listed whole so it can be deleted.
        for folder, name, source_type in gguf_folders:
            stranded = [
                path
                for path in folder.rglob("*.gguf")
                if path.resolve() not in registered
                and not (path.parent == folder and gguf.file_kind(path.name) != "gguf")
            ]
            if stranded and name not in seen_names:
                _add_model(folder, name, source_type=source_type)
                models[-1]["model_format"] = "gguf"

        # Sort by the UI display name so organization prefixes group together.
        models.sort(key=lambda m: m["display_name"].lower())
        return models

    return {"models": await asyncio.to_thread(_scan_models)}


def _is_listed_model_folder(path: Path) -> bool:
    """A folder /api/hf/models lists whole: a checkpoint, GGUF or LoRA adapter."""
    return (
        (path / "config.json").exists()
        or gguf.is_gguf_folder(path)
        or is_adapter_dir(path)
    )


def _rmtree_ignore_apple_double(path: Path) -> None:
    """Remove a directory tree while ignoring missing AppleDouble files."""

    def _on_exc(_func, failed_path, exc):
        if isinstance(exc, FileNotFoundError) and Path(failed_path).name.startswith(
            "._"
        ):
            logger.debug(f"Ignoring missing resource fork file: {failed_path}")
            return
        raise exc

    def _on_error(_func, failed_path, exc_info):
        _on_exc(_func, failed_path, exc_info[1])

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_exc)
    else:
        shutil.rmtree(path, onerror=_on_error)


def _is_compatible_hf_cache_snapshot(hf_resolved) -> bool:
    return (
        _is_hf_cache_mlx_compatible(
            hf_resolved.snapshot_path, hf_resolved.source_repo_id
        )
        or gguf.is_gguf_folder(hf_resolved.snapshot_path)
        or is_adapter_dir(hf_resolved.snapshot_path)
    )


_READ_ONLY_STORE_LABELS = {
    "ollama": "Ollama",
    "lmstudio": "LM Studio",
}


def _read_only_store_for_path(path: Path, global_settings) -> str | None:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return None
    ollama_dir = global_settings.get_ollama_models_dir()
    if resolved.is_relative_to(ollama_dir) or is_ollama_models_dir(resolved):
        return "ollama"
    lmstudio_dir = global_settings.get_lmstudio_models_dir()
    if resolved.is_relative_to(lmstudio_dir) or is_lmstudio_models_dir(resolved):
        return "lmstudio"
    return None


def _reject_read_only_delete(source_type: str, model_name: str) -> None:
    label = _READ_ONLY_STORE_LABELS.get(source_type, source_type)
    raise HTTPException(
        status_code=403,
        detail=(
            f"Cannot delete read-only {label} model '{model_name}'. "
            f"Manage it in {label} or disable external store discovery in settings."
        ),
    )


@router.delete("/api/hf/models/{model_name}")
async def delete_hf_model(
    model_name: str,
    is_admin: AdminDep,
):
    """Delete a model or HF cache entry from disk and refresh the model pool."""
    global_settings = _get_global_settings()
    engine_pool = _get_engine_pool()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_dirs = global_settings.get_effective_model_dirs()

    entry = engine_pool.get_entry(model_name) if engine_pool is not None else None
    if entry is not None and entry.source_type in _READ_ONLY_STORE_LABELS:
        _reject_read_only_delete(entry.source_type, model_name)
    if entry is not None and entry.model_format == "gguf":
        await _delete_gguf_model(entry, model_dirs, engine_pool, global_settings)
        await _refresh_pool_after_delete_async(model_name, engine_pool, global_settings)
        return {"success": True, "message": f"Model '{model_name}' deleted"}

    def _find_model_to_delete() -> tuple[Path, Path]:
        # Search the discovery directories in flat, HF cache and org-folder layouts
        found_path: Path | None = None
        found_parent: Path | None = None
        found_is_hf_cache = False
        for model_dir in model_dirs:
            if model_directory_access_error(
                model_dir
            ) is not None or is_ollama_models_dir(model_dir):
                continue
            candidate = model_dir / model_name
            if candidate.is_dir() and _is_listed_model_folder(candidate):
                found_path = candidate
                found_parent = model_dir
                break
            for subdir in model_dir.iterdir():
                if not subdir.is_dir() or subdir.name.startswith("."):
                    continue
                hf_resolved = _resolve_hf_cache_entry(subdir)
                if hf_resolved is not None:
                    # The repo dir owns the snapshot symlinks and their blobs, so
                    # it is removed as one unit.
                    if (
                        hf_resolved.model_id == model_name
                        and _is_compatible_hf_cache_snapshot(hf_resolved)
                    ):
                        found_path = subdir
                        found_parent = model_dir
                        found_is_hf_cache = True
                        break
                    continue
                candidate = subdir / model_name
                if candidate.is_dir() and _is_listed_model_folder(candidate):
                    found_path = candidate
                    found_parent = model_dir
                    break
            if found_path is not None:
                break

        if found_path is None or found_parent is None:
            raise HTTPException(status_code=404, detail="Model not found")

        is_symlink_model = found_path.is_symlink()
        if found_is_hf_cache and is_symlink_model:
            raise HTTPException(status_code=400, detail="Not a model directory")

        read_only_source = (
            _read_only_store_for_path(found_path.parent, global_settings)
            if is_symlink_model
            else _read_only_store_for_path(found_path, global_settings)
        ) or _read_only_store_for_path(found_parent, global_settings)
        if read_only_source is not None:
            _reject_read_only_delete(read_only_source, model_name)

        # Validate path traversal against parent model directory.
        # For a symlinked model directory we verify the symlink itself lives inside
        # found_parent (its target may live outside the managed model directory).
        try:
            parent_resolved = found_parent.resolve()
            if is_symlink_model:
                if (
                    "/" in model_name
                    or "\\" in model_name
                    or model_name in ("", ".", "..")
                    or not (
                        found_path.parent.resolve() / found_path.name
                    ).is_relative_to(parent_resolved)
                ):
                    raise HTTPException(status_code=400, detail="Invalid model name")
            elif not found_path.resolve().is_relative_to(parent_resolved):
                raise HTTPException(status_code=400, detail="Invalid model name")
        except ValueError as err:
            raise HTTPException(status_code=400, detail="Invalid model name") from err

        if not is_symlink_model and not found_path.is_dir():
            raise HTTPException(status_code=400, detail="Not a model directory")

        return found_path, found_parent

    model_path, parent_model_dir = await asyncio.to_thread(_find_model_to_delete)

    # A download still writing here would recreate the tree.
    if _hf_downloader is not None:
        await _hf_downloader.cancel_download_for_dir(model_path)

    # Unload model if loaded
    if engine_pool is not None:
        loaded_ids = engine_pool.get_loaded_model_ids()
        if model_name in loaded_ids:
            try:
                await engine_pool._unload_engine(model_name)
                logger.info(f"Unloaded model '{model_name}' before deletion")
            except Exception as e:
                logger.warning(f"Failed to unload model '{model_name}': {e}")

    def _remove_model_dir() -> None:
        try:
            if model_path.is_symlink():
                model_path.unlink()
                logger.info(f"Unlinked symlinked model: {model_path}")
            else:
                _rmtree_ignore_apple_double(model_path)
                logger.info(f"Deleted model directory: {model_path}")
        except Exception as e:
            logger.error(f"Failed to delete model directory {model_path}: {e}")
            raise HTTPException(
                status_code=500, detail=f"Failed to delete model: {e}"
            ) from e

        # If the model was inside an org folder (organized layout) and that
        # folder is now empty, drop it so the listing stays tidy.
        parent = model_path.parent
        if parent != parent_model_dir and parent.exists() and not any(parent.iterdir()):
            try:
                parent.rmdir()
                logger.info(f"Removed empty org folder: {parent}")
            except OSError as e:
                logger.debug(f"Could not remove empty org folder {parent}: {e}")

    await asyncio.to_thread(_remove_model_dir)

    await _refresh_pool_after_delete_async(model_name, engine_pool, global_settings)
    return {"success": True, "message": f"Model '{model_name}' deleted"}


async def _refresh_pool_after_delete_async(
    model_name: str, engine_pool, global_settings
) -> None:
    """Forget a deleted model's entry and settings, then re-discover off the loop."""
    if engine_pool is None:
        return
    settings_manager = _get_settings_manager()
    pinned_models = []
    if settings_manager:
        pinned_models = settings_manager.get_pinned_model_ids()

    engine_pool._entries.pop(model_name, None)
    if settings_manager:
        helper = settings_manager.get_settings(model_name).prefill_helper_node_id
        await asyncio.to_thread(settings_manager.delete_settings, model_name)
        _release_unused_helper(settings_manager, helper)
    await asyncio.to_thread(
        engine_pool.discover_models,
        [str(d) for d in global_settings.get_effective_model_dirs()],
        pinned_models,
    )
    if settings_manager:
        engine_pool.apply_settings_overrides(settings_manager)
    logger.info("Model pool refreshed after deletion")


def _unlink_hf_cache_file(link: Path, repo_dir: Path) -> None:
    """Remove a snapshot link and its blob once no other link uses it."""
    blob = link.resolve()
    link.unlink(missing_ok=True)
    if not blob.is_relative_to(repo_dir / "blobs"):
        return
    for other in (repo_dir / "snapshots").rglob("*"):
        if other.is_symlink() and other.resolve() == blob:
            return
    blob.unlink(missing_ok=True)


async def _delete_gguf_model(
    entry, model_dirs: list[Path], engine_pool, global_settings=None
) -> None:
    """Delete one GGUF model's files; its folder goes with its last GGUF.

    Vision projectors stay while another GGUF in the folder pairs with them.
    """
    if entry.source_type in _READ_ONLY_STORE_LABELS:
        _reject_read_only_delete(entry.source_type, entry.model_id)

    def _resolve_gguf_delete_plan():
        info = gguf.source_info(entry.model_path) or {}
        folder = Path(info.get("directory") or Path(entry.source_path).parent)
        if global_settings is not None:
            read_only_source = _read_only_store_for_path(folder, global_settings)
            if read_only_source is not None:
                _reject_read_only_delete(read_only_source, entry.model_id)
        if not any(
            folder.resolve().is_relative_to(model_dir.resolve())
            for model_dir in model_dirs
        ):
            raise HTTPException(status_code=400, detail="Invalid model name")
        names = info.get("source_parts") or [Path(entry.source_path).name]
        parts = [folder / name for name in names]

        hf_cache = entry.source_type == "hf_cache"
        # snapshots/<revision>/ inside models--Org--Name/
        repo_dir = folder.parent.parent if hf_cache else folder
        remaining = [
            model
            for model in gguf.find_models(folder)
            if model.path not in parts and model.model_id != entry.model_id
        ]
        return folder, parts, hf_cache, repo_dir, remaining

    folder, parts, hf_cache, repo_dir, remaining = await asyncio.to_thread(
        _resolve_gguf_delete_plan
    )
    if _hf_downloader is not None and not hf_cache:
        # The folder goes with its last GGUF, and with it every download
        # into it; otherwise only a download of these files stops.
        await _hf_downloader.cancel_download_for_dir(
            folder,
            (
                [part.relative_to(folder).as_posix() for part in parts]
                if remaining
                else None
            ),
        )
    if entry.model_id in engine_pool.get_loaded_model_ids():
        try:
            await engine_pool._unload_engine(entry.model_id)
            logger.info(f"Unloaded model '{entry.model_id}' before deletion")
        except Exception as e:
            logger.warning(f"Failed to unload model '{entry.model_id}': {e}")

    def _delete_gguf_files() -> None:
        try:
            if hf_cache and not remaining:
                shutil.rmtree(repo_dir)
            elif hf_cache:
                for part in parts:
                    _unlink_hf_cache_file(part, repo_dir)
            else:
                for part in parts:
                    part.unlink(missing_ok=True)
                if not remaining:
                    for projector in folder.glob("*.gguf"):
                        if gguf.file_kind(projector.name) == "mmproj":
                            projector.unlink(missing_ok=True)
                    is_model_dir = any(
                        folder.resolve() == model_dir.resolve()
                        for model_dir in model_dirs
                    )
                    if (
                        not is_model_dir
                        and not gguf.holds_checkpoint(folder)
                        and not any(folder.rglob("*.gguf"))
                    ):
                        shutil.rmtree(folder)
                        parent = folder.parent
                        if (
                            all(parent.resolve() != d.resolve() for d in model_dirs)
                            and parent.exists()
                            and not any(parent.iterdir())
                        ):
                            parent.rmdir()
            deleted = ", ".join(map(str, parts))
            logger.info(f"Deleted GGUF model {entry.model_id}: {deleted}")
        except OSError as e:
            logger.error(f"Failed to delete GGUF model {entry.model_id}: {e}")
            raise HTTPException(
                status_code=500, detail=f"Failed to delete model: {e}"
            ) from e
        shutil.rmtree(entry.model_path, ignore_errors=True)

    await asyncio.to_thread(_delete_gguf_files)


# =============================================================================
# ModelScope Downloader API Routes
# =============================================================================


_MS_NOT_INIT = "ModelScope downloader not initialized"


@router.get("/api/ms/status")
async def ms_status(is_admin: AdminDep):
    """Check if ModelScope downloader is available."""
    return {"available": _ms_downloader is not None}


@router.get("/api/ms/recommended")
async def get_ms_recommended_models(
    mlx_only: bool = True,
    *,
    is_admin: AdminDep,
):
    """Get recommended models from ModelScope filtered by system memory."""
    dl = _require_downloader(_ms_downloader, _MS_NOT_INIT)
    max_memory = _recommended_max_memory_bytes()
    from .ms_downloader import MSDownloader

    result = await _hub_call(
        "ModelScope",
        MSDownloader.get_recommended_models(
            max_memory_bytes=max_memory, result_limit=50, mlx_only=mlx_only
        ),
    )
    model_dir = dl.model_dir
    result["disk"] = {
        "model_dir": str(model_dir),
        "free_bytes": await asyncio.to_thread(_free_disk_bytes, model_dir),
    }
    return result


@router.get("/api/ms/search")
async def search_ms_models(
    q: str = "",
    sort: str = "trending",
    limit: int = 100,
    mlx_only: bool = True,
    model_format: str | None = None,
    capabilities: str | None = None,
    *,
    is_admin: AdminDep,
):
    """Search ModelScope models by query."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    resolved_format = _hf_model_format(model_format, mlx_only)
    from .hf_downloader import parse_capabilities_param
    from .ms_downloader import MSDownloader

    try:
        parsed_capabilities = parse_capabilities_param(capabilities)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return await _hub_call(
        "ModelScope",
        MSDownloader.search_models(
            query=q.strip(),
            sort=sort,
            limit=min(limit, 100),
            mlx_only=(resolved_format == "mlx"),
            model_format=resolved_format,
            capabilities=parsed_capabilities or None,
        ),
    )


@router.get("/api/ms/model-info")
async def get_ms_model_info(
    request: Request,
    model_id: str = "",
    *,
    is_admin: AdminDep,
):
    """Get detailed model information from ModelScope."""
    if not model_id.strip():
        raise HTTPException(
            status_code=400, detail="Query parameter 'model_id' is required"
        )
    from .ms_downloader import MSDownloader

    cleaned_id = model_id.strip()
    local_dir = (
        _ms_downloader.model_dir / cleaned_id
        if _ms_downloader is not None and _is_repo_id(cleaned_id)
        else None
    )
    try:
        result = await MSDownloader.get_model_info(
            model_id=cleaned_id,
            local_dir=local_dir,
            token=request.headers.get("x-ms-token") or None,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="ModelScope API request timed out. The service may be temporarily unavailable.",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        if "NotExistError" in type(e).__name__ or "404" in str(e):
            raise HTTPException(
                status_code=404, detail=f"Model '{cleaned_id}' not found"
            ) from e
        raise HTTPException(status_code=502, detail=str(e))
    if _ms_downloader is not None:
        result["disk_free"] = await asyncio.to_thread(
            get_host_disk_free_bytes, _ms_downloader.model_dir
        )
    return result


# =============================================================================
# Accuracy Benchmark API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


def _drop_idle_gpu_power_cap() -> None:
    # Benchmarks never take a GPU power cap. One still held for the release
    # delay after a capped request would throttle the start of the run.
    state = _get_server_state() if _get_server_state is not None else None
    limiter = getattr(state, "gpu_power_limiter", None)
    if limiter is not None:
        limiter.drop_idle_cap()


def _ensure_benchmarks_idle(
    *,
    check_throughput: bool = False,
    check_context: bool = True,
    check_ane: bool = True,
    check_accuracy: bool = False,
) -> None:
    from .accuracy_benchmark import get_queue_status
    from .ane_tuning import get_active_run as get_active_ane_tuning
    from .benchmark import get_active_run as get_active_throughput_run
    from .context_benchmark import get_active_run as get_active_context_run

    if check_ane:
        tuning_active = get_active_ane_tuning()
        if tuning_active is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"ANE tuning is already running "
                    f"(tuning_id={tuning_active.tuning_id}, "
                    f"model_id={tuning_active.request.model_id})."
                ),
            )
    if check_context:
        context_active = get_active_context_run()
        if context_active is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A context benchmark is already running "
                    f"(bench_id={context_active.bench_id}, "
                    f"model_id={context_active.request.model_id})."
                ),
            )
    if check_throughput:
        throughput_active = get_active_throughput_run()
        if throughput_active is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A throughput benchmark is already running "
                    f"(bench_id={throughput_active.bench_id}, "
                    f"model_id={throughput_active.request.model_id})."
                ),
            )
        if get_throughput_queue():
            raise HTTPException(
                status_code=409,
                detail="Throughput benchmarks are waiting in the queue.",
            )
    if check_accuracy:
        accuracy_status = get_queue_status()
        if accuracy_status.get("running"):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"An accuracy benchmark is already running "
                    f"(model_id={accuracy_status.get('current_model')})."
                ),
            )


def _require_bench_model(
    engine_pool, model_id: str, *, reject_distributed: bool = False
):
    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.model_type not in ("llm", "vlm", None):
        raise HTTPException(
            status_code=400,
            detail=f"Model {model_id} is not a supported model (type: {entry.model_type})",
        )
    if (
        reject_distributed
        and engine_pool._distributed_deployment_for_entry(entry) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model_id} is a cluster deployment; the "
                "throughput benchmark runs only on models served by this Mac."
            ),
        )
    return entry


def _require_bench_run(get_run, bench_id: str, label: str = "Benchmark"):
    run = get_run(bench_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"{label} not found: {bench_id}")
    return run


@router.post("/api/bench/accuracy/queue/add")
async def add_to_accuracy_queue(
    request: Request,
    is_admin: AdminDep,
):
    """Add a model to the accuracy benchmark queue and start if idle."""
    from .accuracy_benchmark import (
        AccuracyBenchmarkRequest,
        add_to_queue,
        get_queue_status,
        start_next_from_queue,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    _ensure_benchmarks_idle()

    body = await request.json()
    try:
        bench_request = AccuracyBenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    if bench_request.external is None:
        _require_bench_model(engine_pool, bench_request.model_id)

    add_to_queue(bench_request)
    logger.info(
        f"Accuracy queue: added {bench_request.model_id} "
        f"benchmarks={list(bench_request.benchmarks.keys())}"
    )
    _drop_idle_gpu_power_cap()
    start_next_from_queue(engine_pool)
    return get_queue_status()


@router.get("/api/bench/accuracy/queue/status")
async def get_accuracy_queue_status(
    is_admin: AdminDep,
):
    """Get accuracy benchmark queue status."""
    from .accuracy_benchmark import get_queue_status

    return get_queue_status()


@router.delete("/api/bench/accuracy/queue/{idx}")
async def remove_from_accuracy_queue(
    idx: int,
    is_admin: AdminDep,
):
    """Remove an item from the accuracy benchmark queue."""
    from .accuracy_benchmark import get_queue_status, remove_from_queue

    if not remove_from_queue(idx):
        raise HTTPException(status_code=404, detail=f"Queue index {idx} not found")

    return get_queue_status()


@router.get("/api/bench/accuracy/results")
async def get_accumulated_accuracy_results(
    is_admin: AdminDep,
):
    """Get all accumulated accuracy benchmark results."""
    from .accuracy_benchmark import get_accumulated_results, get_queue_status

    status = get_queue_status()
    return {
        "results": get_accumulated_results(),
        "running": status["running"],
        "current_model": status["current_model"],
        "current_bench_id": status["current_bench_id"],
    }


@router.post("/api/bench/accuracy/results/reset")
async def reset_accuracy_results(
    is_admin: AdminDep,
):
    """Clear all accumulated accuracy benchmark results."""
    from .accuracy_benchmark import reset_accumulated_results

    reset_accumulated_results()
    return {"status": "reset"}


@router.post("/api/bench/accuracy/cancel")
async def cancel_accuracy_queue(
    is_admin: AdminDep,
):
    """Cancel the current run and clear the queue."""
    from .accuracy_benchmark import cancel_queue

    await cancel_queue()
    return {"status": "cancelled"}


def _sse_benchmark_stream(get_run, bench_id: str, not_found_label: str):
    import json

    from fastapi.responses import StreamingResponse

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail=f"{not_found_label} not found: {bench_id}"
        )

    async def event_generator():
        seen = 0
        try:
            while True:
                async with run.cond:
                    while seen >= len(run.events) and not run.terminal:
                        # Not wait_for: on 3.11 its child task can outlive a
                        # client disconnect and leave run.cond unbalanced.
                        try:
                            async with asyncio.timeout(60.0):
                                await run.cond.wait()
                        except TimeoutError:
                            break
                    new = list(run.events[seen:])
                    seen = len(run.events)
                    done = run.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/bench/accuracy/{bench_id}/stream")
async def stream_accuracy_benchmark(
    bench_id: str,
    is_admin: AdminDep,
):
    """Stream accuracy benchmark progress via Server-Sent Events."""
    from .accuracy_benchmark import get_run

    return _sse_benchmark_stream(get_run, bench_id, "Accuracy benchmark")


# =============================================================================
# ANE Split Tuning API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


@router.post("/api/bench/ane-tune/start")
async def start_ane_tuning(
    request: Request,
    is_admin: AdminDep,
):
    """Tune the model’s ANE/GPU split without changing persisted settings."""
    from .ane_tuning import (
        ANETuningRequest,
        cleanup_old_runs,
        create_run,
        run_tuning,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    _ensure_benchmarks_idle(check_throughput=True, check_accuracy=True)

    body = await request.json()
    try:
        tuning_request = ANETuningRequest(**body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entry = _require_bench_model(engine_pool, tuning_request.model_id)
    manager = _get_settings_manager()
    if (
        manager is not None
        and manager.get_settings(tuning_request.model_id).lora_adapter
    ):
        raise HTTPException(
            status_code=400,
            detail="ANE prefill cannot run with a LoRA adapter; remove the adapter to tune.",
        )

    tuning_request.backend = "k2" if entry.config_model_type == "k2_horizon" else "qwen"
    cleanup_old_runs()
    run = create_run(tuning_request)
    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(run_tuning(run, engine_pool))
    return {"tuning_id": run.tuning_id, "status": "started", "total": run.total}


@router.get("/api/bench/ane-tune/{tuning_id}/results")
async def get_ane_tuning_results(
    tuning_id: str,
    is_admin: AdminDep,
):
    from .ane_tuning import get_run, run_snapshot

    return run_snapshot(_require_bench_run(get_run, tuning_id, "ANE tuning"))


@router.post("/api/bench/ane-tune/{tuning_id}/cancel")
async def cancel_ane_tuning(
    tuning_id: str,
    is_admin: AdminDep,
):
    from .ane_tuning import get_run

    run = _require_bench_run(get_run, tuning_id, "ANE tuning")
    if run.status != "running":
        raise HTTPException(
            status_code=400, detail=f"ANE tuning is not running ({run.status})"
        )
    if run.phase == "cleaning_up":
        return {"status": "cleaning_up", "tuning_id": tuning_id}
    if run.task is not None and not run.task.done():
        run.task.cancel()
    return {"status": "cancelled", "tuning_id": tuning_id}


# =============================================================================
# Context Benchmark API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


@router.get("/api/bench/context/active")
async def get_active_context_benchmark(is_admin: AdminDep):
    """Return the currently-running context benchmark, if any."""
    from .context_benchmark import get_active_run

    run = get_active_run()
    if run is None:
        return {"running": False, "bench_id": None, "model_id": None}
    return {
        "running": True,
        "bench_id": run.bench_id,
        "model_id": run.request.model_id,
        "target_tokens": run.request.target_tokens,
    }


@router.post("/api/bench/context/start")
async def start_context_benchmark(
    request: Request,
    is_admin: AdminDep,
):
    """Start a context window benchmark run."""
    from .context_benchmark import (
        ContextBenchmarkRequest,
        cleanup_old_runs,
        create_run,
        run_context_benchmark,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    _ensure_benchmarks_idle(check_throughput=True, check_accuracy=True)

    from ..server import _server_state

    enforcer = getattr(_server_state, "process_memory_enforcer", None)
    final_ceiling = 0
    if enforcer is not None:
        try:
            final_ceiling = int(enforcer.get_final_ceiling())
        except Exception:
            final_ceiling = 0
    if final_ceiling <= 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Memory Guard is disabled. The context benchmark measures "
                "the guard's admission boundary, and probing without it can "
                "exhaust system memory. Enable Memory Guard and retry."
            ),
        )

    body = await request.json()
    try:
        bench_request = ContextBenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    _require_bench_model(engine_pool, bench_request.model_id)

    cleanup_old_runs()
    run = create_run(bench_request)
    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(run_context_benchmark(run, engine_pool))

    logger.info(
        f"Context benchmark started: {run.bench_id} "
        f"model={bench_request.model_id} target={bench_request.target_tokens}"
    )

    return {
        "bench_id": run.bench_id,
        "status": "started",
        "target_tokens": bench_request.target_tokens,
    }


@router.get("/api/bench/context/{bench_id}/stream")
async def stream_context_benchmark(
    bench_id: str,
    is_admin: AdminDep,
):
    """Stream context benchmark progress via Server-Sent Events."""
    from .context_benchmark import get_run

    return _sse_benchmark_stream(get_run, bench_id, "Benchmark")


@router.post("/api/bench/context/{bench_id}/cancel")
async def cancel_context_benchmark(
    bench_id: str,
    is_admin: AdminDep,
):
    """Cancel a running context benchmark."""
    from .context_benchmark import get_run

    run = _require_bench_run(get_run, bench_id)
    if run.status != "running":
        raise HTTPException(
            status_code=400,
            detail=f"Benchmark is not running (status: {run.status})",
        )
    if run.task and not run.task.done():
        run.task.cancel()
    return {"status": "cancelled", "bench_id": bench_id}


@router.get("/api/bench/context/{bench_id}/results")
async def get_context_benchmark_results(
    bench_id: str,
    is_admin: AdminDep,
):
    """Get status and result of a context benchmark (REST poll surface)."""
    from .context_benchmark import get_run

    run = _require_bench_run(get_run, bench_id)
    return {
        "bench_id": run.bench_id,
        "status": run.status,
        "phase": run.phase,
        "progress": run.progress,
        "message": run.message,
        "result": run.result,
        "error": run.error_message if run.error_message else None,
    }


# =============================================================================
# Benchmark API Routes (Throughput)
# =============================================================================


@router.get("/api/bench/active")
async def get_active_benchmark(is_admin: AdminDep):
    """Return the currently-running throughput benchmark and the queue.

    Symmetric to `/api/bench/accuracy/queue/status` — lets a fresh page
    load or a second tab discover an in-flight run so it can attach to
    the SSE stream. Combined with the replay-on-subscribe stream this
    is what makes the multi-tab + page-refresh story actually work.
    """
    from .benchmark import get_active_run, get_queue

    run = get_active_run()
    if run is None:
        return {
            "running": False,
            "bench_id": None,
            "model_id": None,
            "context_profile": None,
            "queue": get_queue(),
        }
    return {
        "running": True,
        "queue": get_queue(),
        "queue_id": run.queue_id,
        "bench_id": run.bench_id,
        "model_id": run.request.model_id,
        "context_profile": run.request.context_profile.value,
        "force_lm_engine": run.request.force_lm_engine,
        # Reconnecting tabs need this to restore the disabled-dropdown UI
        # state. Never expose base_url/api_key here — model_id already
        # carries the external model name.
        "external": run.request.external is not None,
    }


@router.post("/api/bench/start")
async def start_benchmark(
    request: Request,
    is_admin: AdminDep,
):
    """Start a benchmark run, or queue it behind the running one.

    Validates the model, creates a benchmark run, and starts it
    as an asyncio background task. Two concurrent runs on the same
    engine produce mutually-corrupted measurements, so a request that
    arrives while a throughput bench is running waits in the queue.
    """
    from .benchmark import (
        BenchmarkRequest,
        add_to_queue,
        cleanup_old_runs,
        create_run,
        get_active_run,
        get_queue,
        queue_busy,
        run_queue,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    _ensure_benchmarks_idle()

    body = await request.json()
    try:
        bench_request = BenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    if bench_request.external is None:
        _require_bench_model(
            engine_pool, bench_request.model_id, reject_distributed=True
        )

    if queue_busy() or get_active_run() is not None:
        queue_id = add_to_queue(bench_request)
        return {
            "status": "queued",
            "queue_id": queue_id,
            "queue": get_queue(),
        }

    # Cleanup old runs
    cleanup_old_runs()

    # Create and start the benchmark
    run = create_run(bench_request)
    total_tests = len(bench_request.prompt_lengths) + len(bench_request.batch_sizes) * 2

    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(
        run_queue(run, engine_pool, on_start=_drop_idle_gpu_power_cap)
    )

    logger.info(
        f"Benchmark started: {run.bench_id} model={bench_request.model_id} "
        f"tests={total_tests}"
    )

    return {
        "bench_id": run.bench_id,
        "status": "started",
        "total_tests": total_tests,
    }


@router.delete("/api/bench/queue/{queue_id}")
async def remove_from_benchmark_queue(
    queue_id: str,
    is_admin: AdminDep,
):
    """Remove a request from the throughput benchmark queue by its id."""
    from .benchmark import get_queue, remove_from_queue

    if not remove_from_queue(queue_id):
        raise HTTPException(status_code=404, detail=f"Queue entry {queue_id} not found")
    return {"queue": get_queue()}


@router.get("/api/bench/{bench_id}/stream")
async def stream_benchmark(
    bench_id: str,
    is_admin: AdminDep,
):
    """Stream benchmark progress via Server-Sent Events."""
    from .benchmark import get_run

    return _sse_benchmark_stream(get_run, bench_id, "Benchmark")


@router.post("/api/bench/{bench_id}/cancel")
async def cancel_benchmark(
    bench_id: str,
    is_admin: AdminDep,
):
    """Cancel a running benchmark and clear the queue behind it."""
    from .benchmark import clear_queue, get_active_run, get_run

    run = _require_bench_run(get_run, bench_id)

    uploading = run.task is not None and not run.task.done()
    if run.status == "completed" and uploading and get_active_run() is None:
        clear_queue()
        return {"status": "cancelled", "bench_id": bench_id}

    if run.status != "running":
        raise HTTPException(
            status_code=400,
            detail=f"Benchmark is not running (status: {run.status})",
        )

    clear_queue()
    if run.task and not run.task.done():
        run.task.cancel()

    return {"status": "cancelled", "bench_id": bench_id}


@router.get("/api/bench/{bench_id}/results")
async def get_benchmark_results(
    bench_id: str,
    is_admin: AdminDep,
):
    """Get results from a completed benchmark."""
    from .benchmark import get_run

    run = _require_bench_run(get_run, bench_id)

    return {
        "bench_id": run.bench_id,
        "status": run.status,
        "context_profile": run.request.context_profile.value,
        "results": run.results,
        "error": run.error_message if run.error_message else None,
        "upload_state": run.upload_state,
    }


def _local_device_info() -> dict:
    """Chip, variant, memory and GPU cores in the shape omlx.ai matches on."""
    chip_name, chip_variant = parse_chip_info(get_chip_name())
    return {
        "chip_name": chip_name,
        "chip_variant": chip_variant,
        "memory_gb": round(get_total_memory_gb()),
        "gpu_cores": get_gpu_core_count(),
    }


@router.get("/api/device-info")
async def get_device_info(
    is_admin: AdminDep,
):
    """Get device hardware info and owner_hash for omlx.ai integration."""

    def _collect_device_info() -> tuple[dict, Optional[str]]:
        return _local_device_info(), get_io_platform_uuid()

    device, io_uuid = await asyncio.to_thread(_collect_device_info)
    owner_hash = None
    if io_uuid:
        full_hash = compute_owner_hash(
            io_uuid, device["chip_name"], device["gpu_cores"], device["memory_gb"]
        )
        owner_hash = full_hash[:-1]  # Strip verify character for URL
    return {**device, "owner_hash": owner_hash}


# =============================================================================
# Update Check
# =============================================================================

_update_cache: dict[str, dict[str, Any]] = {}
_update_cache_time: dict[str, float] = {}
_UPDATE_CACHE_TTL = 3600  # 1 hour
_UPDATE_PREFS_PATH = (
    Path.home() / "Library" / "Application Support" / "oMLX" / "update-prefs.json"
)


def _read_update_channel() -> str:
    try:
        data = json.loads(_UPDATE_PREFS_PATH.read_text())
    except Exception:
        return "stable"
    return normalize_update_channel(data.get("channel"))


@router.get("/api/update-check")
async def check_update(
    is_admin: AdminDep,
):
    """Check GitHub Releases for newer oMLX version (cached 24h)."""
    global _update_cache, _update_cache_time

    now = time.time()
    channel = effective_update_channel(_read_update_channel(), _omlx_version)

    if not isinstance(_update_cache, dict) or _update_cache is None:
        _update_cache = {}
    if not isinstance(_update_cache_time, dict) or _update_cache_time is None:
        _update_cache_time = {}

    cached = _update_cache.get(channel)
    cached_time = _update_cache_time.get(channel, 0.0)
    if cached is not None and now - cached_time < _UPDATE_CACHE_TTL:
        return cached

    no_update = {
        "update_available": False,
        "latest_version": None,
        "release_url": None,
        "update_channel": channel,
    }

    try:
        # Use the releases list (not /releases/latest) and filter by the
        # user's update channel. GitHub's prerelease flag has historically
        # been unreliable for rc/dev tags, so release_check validates tags too.
        from .._distribution import github_releases_api_url

        releases_api_url = github_releases_api_url()
        page_size = 20
        page = 1
        while True:
            resp = await asyncio.to_thread(
                requests.get,
                releases_api_url,
                params={"per_page": page_size, "page": page},
                timeout=5,
            )
            if resp.status_code != 200:
                _update_cache[channel] = no_update
                _update_cache_time[channel] = now
                return _update_cache[channel]

            releases = resp.json()
            data = select_latest_release(releases, channel=channel)
            if data is not None:
                break
            if len(releases) < page_size:
                _update_cache[channel] = no_update
                _update_cache_time[channel] = now
                return _update_cache[channel]
            page += 1

        latest = data["tag_name"].lstrip("v")

        try:
            from packaging.version import Version

            update_available = Version(latest) > Version(_omlx_version)
        except Exception:
            update_available = False

        if update_available:
            _update_cache[channel] = {
                "update_available": True,
                "latest_version": latest,
                "release_url": data.get("html_url"),
                "update_channel": channel,
            }
        else:
            _update_cache[channel] = no_update

        _update_cache_time[channel] = now
    except Exception:
        _update_cache[channel] = no_update
        _update_cache_time[channel] = now

    return _update_cache[channel]


# =============================================================================
# oQ Quantization API Routes
# =============================================================================


def _build_sym_preset_manifest() -> list[dict[str, object]]:
    """Build the GoMLX SymBlock preset manifest directly from sym_block_int constants."""
    from ..sym_block_int import (
        _AUTO_BUDGET_BPW,
        _DENSE_ONLY_PRESETS,
        _MOE_EXPERT_PRESETS,
        PRESET_METADATA,
        PRESETS,
    )

    ordered_ids = (
        ["w6s", *[preset_id for preset_id in PRESETS if preset_id != "w6s"]]
        if "w6s" in PRESETS
        else list(PRESETS)
    )
    manifest: list[dict[str, object]] = []
    for preset_id in ordered_ids:
        dense_bits, mlp_bits = PRESETS[preset_id]
        is_dense_only = preset_id in _DENSE_ONLY_PRESETS
        is_moe_preset = preset_id in _MOE_EXPERT_PRESETS
        meta = PRESET_METADATA.get(preset_id, {})
        manifest.append(
            {
                "id": preset_id,
                "label": meta.get("label", preset_id),
                "i18n_key": f"models.oq.sym_preset.{preset_id}",
                "source_pool": "mlx_quantized" if is_dense_only else "full_precision",
                "dense_bits": dense_bits,
                "mlp_bits": mlp_bits,
                "target_bpw": _AUTO_BUDGET_BPW.get(preset_id),
                "supports_experts": not is_dense_only,
                "defaults": {
                    "hadamard": QUANT_DEFAULTS.sym_hadamard,
                    "mse_clip": QUANT_DEFAULTS.sym_mse_clip,
                    "quantize_experts": is_moe_preset,
                    "hessian_refine": QUANT_DEFAULTS.sym_hessian_refine,
                    "include_quantized": is_dense_only,
                },
            }
        )
    return manifest


@router.get("/api/oq/models")
async def list_oq_models(is_admin: AdminDep):
    """List non-quantized models available for oQ quantization."""
    source_models, all_models = await _require_oq().list_quantizable_models()
    return {
        "models": source_models,
        "all_models": all_models,
        "sym_presets": _build_sym_preset_manifest(),
    }


@router.get("/api/oq/presets")
async def list_oq_presets(is_admin: AdminDep):
    """Return canonical GoMLX symmetric block-integer quantization preset metadata."""
    from ..sym_block_int import PRESET_METADATA, PRESETS

    presets = [
        {
            "id": preset_id,
            "dense_bits": PRESETS[preset_id][0],
            "mlp_bits": PRESETS[preset_id][1],
            **PRESET_METADATA[preset_id],
        }
        for preset_id in PRESETS
    ]
    return {"presets": presets}


def _get_configured_model_dirs() -> list[Path]:
    if _oq_manager is not None:
        return list(_oq_manager._model_dirs)
    if _get_global_settings is not None:
        global_settings = _get_global_settings()
        if global_settings is not None:
            return list(global_settings.get_effective_model_dirs())
    return []


@router.get("/api/oq/estimate")
async def estimate_oq(
    model_path: str,
    oq_level: float = QUANT_DEFAULTS.oq_level,
    group_size: int = QUANT_DEFAULTS.group_size,
    quant_format: str = QUANT_DEFAULTS.quant_format,
    sym_preset: str = QUANT_DEFAULTS.sym_preset,
    sym_quantize_experts: bool = QUANT_DEFAULTS.sym_quantize_experts,
    sym_include_quantized: bool = QUANT_DEFAULTS.sym_include_quantized,
    sym_hessian_refine: bool = QUANT_DEFAULTS.sym_hessian_refine,
    preserve_mtp: bool = QUANT_DEFAULTS.preserve_mtp,
    preserve_ngram_table: bool = QUANT_DEFAULTS.preserve_ngram_table,
    text_only: bool = QUANT_DEFAULTS.text_only,
    dtype: str = QUANT_DEFAULTS.dtype,
    mtp_assistant_model_path: str = QUANT_DEFAULTS.mtp_assistant_model_path,
    *,
    is_admin: AdminDep,
):
    """Estimate effective bpw and output size for a model at given oQ or GoMLX preset."""
    from ..quant_preflight import build_hardware_fit, format_size

    model_dirs = _get_configured_model_dirs()
    try:
        resolved_model = resolve_confined_model_path(
            model_path, model_dirs, label="Model path"
        )
        resolved_assistant = (
            resolve_confined_model_path(
                mtp_assistant_model_path,
                model_dirs,
                label="Assistant model path",
            )
            if mtp_assistant_model_path
            else None
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    output_dir = (
        _oq_manager._output_dir if _oq_manager is not None else resolved_model.parent
    )

    if quant_format == "gomlx_sym":
        from ..sym_block_int import PRESETS, estimate_sym_block_int

        if sym_preset not in PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid GoMLX preset. Must be one of {sorted(PRESETS)}",
            )
        try:
            est = await asyncio.to_thread(
                estimate_sym_block_int,
                str(resolved_model),
                sym_preset,
                quantize_experts=sym_quantize_experts,
                include_quantized=sym_include_quantized,
                hessian_refine=sym_hessian_refine,
            )
            fit = build_hardware_fit(
                output_dir,
                int(est["estimated_size_bytes"]),
                int(est["memory_streaming"]),
                memory_mode=str(est.get("memory_mode", "streaming")),
            )
            return {
                **est,
                "output_size_bytes": est["estimated_size_bytes"],
                "output_size_formatted": format_size(est["estimated_size_bytes"]),
                "memory_streaming_formatted": format_size(est["memory_streaming"]),
                **fit,
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    from ..oq import estimate_bpw_and_size

    try:
        result = await asyncio.to_thread(
            estimate_bpw_and_size,
            str(resolved_model),
            oq_level,
            group_size=group_size,
            preserve_mtp=preserve_mtp,
            preserve_ngram_table=preserve_ngram_table,
            text_only=text_only,
            dtype=dtype,
            mtp_assistant_model_path=(
                str(resolved_assistant) if resolved_assistant is not None else ""
            ),
        )
        fit = build_hardware_fit(
            output_dir,
            int(result.get("output_size_bytes") or 0),
            int(result.get("memory_streaming_bytes") or 0),
            memory_mode="streaming",
        )
        return {**result, **fit}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/api/oq/start")
async def start_oq_quantization(
    request: OQStartRequest,
    is_admin: AdminDep,
):
    """Start an oQ or GoMLX SymBlock quantization task."""
    oq_manager = _require_oq()
    hadamard = (
        default_hadamard_for_format(request.quant_format)
        if request.hadamard is None
        else request.hadamard
    )

    if request.quant_format == "gomlx_sym":
        try:
            task = await oq_manager.start_sym_quantization(
                model_path=request.model_path,
                hadamard=hadamard,
                allow_low_memory=request.allow_low_memory,
                **request.sym_kwargs(),
            )
            return {"success": True, "task": task.to_dict()}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    if request.quant_format != "oq":
        raise HTTPException(
            status_code=400,
            detail="Invalid quant_format. Must be 'oq' or 'gomlx_sym'",
        )

    try:
        source = resolve_confined_model_path(
            request.model_path, oq_manager._model_dirs, label="Model path"
        )
        if request.sensitivity_model_path:
            resolve_confined_model_path(
                request.sensitivity_model_path,
                oq_manager._model_dirs,
                label="Sensitivity model path",
            )
        if request.mtp_assistant_model_path:
            resolve_confined_model_path(
                request.mtp_assistant_model_path,
                oq_manager._model_dirs,
                label="Assistant model path",
            )
        resolved_imatrix_cache_path = ""
        if request.imatrix_cache_path:
            resolved_imatrix_cache_path = str(
                resolve_confined_imatrix_cache_path(
                    request.imatrix_cache_path,
                    oq_manager._model_dirs,
                    label="Imatrix cache path",
                )
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    is_paro, _ = _paroquant_compat_for_model({"model_path": str(source)})
    if is_paro:
        raise HTTPException(
            status_code=400,
            detail=(
                "Model is already quantized with paroquant; "
                "oQ re-quantization is not supported"
            ),
        )
    trust_remote_code = False
    if callable(_get_settings_manager) and callable(_get_engine_pool):
        try:
            settings_manager = _get_settings_manager()
            engine_pool = _get_engine_pool()
        except HTTPException as exc:
            if exc.status_code != 503:
                raise
        else:
            entries = getattr(engine_pool, "_entries", None) or {}
            if settings_manager is not None and entries:
                trust_remote_code = any(
                    settings_manager.get_settings(model_id).trust_remote_code
                    for model_id, entry in entries.items()
                    if Path(entry.model_path).resolve() == source
                )
    oq_kwargs = request.oq_kwargs()
    oq_kwargs["imatrix_cache_path"] = resolved_imatrix_cache_path
    try:
        task = await oq_manager.start_quantization(
            model_path=request.model_path,
            hadamard=hadamard,
            trust_remote_code=trust_remote_code,
            allow_low_memory=request.allow_low_memory,
            **oq_kwargs,
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _require_oq():
    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    return _oq_manager


def _require_uploader():
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    return _hf_uploader


@router.get("/api/oq/tasks")
async def list_oq_tasks(is_admin: AdminDep):
    """List all quantization tasks."""
    return {"tasks": _require_oq().get_tasks()}


@router.post("/api/oq/cancel/{task_id}")
async def cancel_oq_task(task_id: str, is_admin: AdminDep):
    """Cancel an active quantization task."""
    if not await _require_oq().cancel_quantization(task_id):
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.delete("/api/oq/task/{task_id}")
async def remove_oq_task(task_id: str, is_admin: AdminDep):
    """Remove a completed/failed/cancelled task."""
    if not _require_oq().remove_task(task_id):
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


# =============================================================================
# HuggingFace Upload Endpoints
# =============================================================================


@router.post("/api/upload/validate-token")
async def validate_upload_token(
    request: HFValidateTokenRequest,
    is_admin: AdminDep,
):
    """Validate a HuggingFace token and return user info."""
    try:
        return await _require_uploader().validate_token(request.hf_token or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/upload/oq-models")
async def list_upload_oq_models(is_admin: AdminDep):
    """List local oQ models available for upload."""
    uploader = _require_uploader()
    oq_models = await uploader.list_oq_models()
    all_models = await uploader.list_all_models()
    return {"oq_models": oq_models, "all_models": all_models}


@router.post("/api/upload/start")
async def start_upload(
    request: HFUploadRequest,
    is_admin: AdminDep,
):
    """Start an upload task to HuggingFace Hub."""
    try:
        task = await _require_uploader().start_upload(
            model_path=request.model_path,
            repo_id=request.repo_id,
            token=request.hf_token or None,
            readme_source_path=request.readme_source_path,
            auto_readme=request.auto_readme,
            redownload_notice=request.redownload_notice,
            private=request.private,
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/upload/tasks")
async def list_upload_tasks(is_admin: AdminDep):
    """List all upload tasks."""
    return {"tasks": _require_uploader().get_tasks()}


@router.post("/api/upload/cancel/{task_id}")
async def cancel_upload_task(task_id: str, is_admin: AdminDep):
    """Cancel an active or pending upload task."""
    if not await _require_uploader().cancel_upload(task_id):
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.delete("/api/upload/task/{task_id}")
async def remove_upload_task(task_id: str, is_admin: AdminDep):
    """Remove a completed/failed/cancelled upload task."""
    if not _require_uploader().remove_task(task_id):
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


class MCPReloadRequest(BaseModel):
    """Optional request body for POST /admin/api/mcp/reload."""

    config_path: str | None = None
    persist: bool = False


class MCPReconnectRequest(BaseModel):
    """Optional request body for POST /admin/api/mcp/reconnect."""

    server: str | None = None


def _build_mcp_status_payload() -> dict[str, Any]:
    from ..server import _server_state, get_mcp_manager

    global_settings = (
        _get_global_settings() if _get_global_settings is not None else None
    )
    env_override = (os.environ.get("OMLX_MCP_CONFIG") or "").strip() or None
    settings_path = (
        getattr(global_settings.mcp, "config_path", None)
        if global_settings is not None
        else None
    )
    expose_tools = (
        bool(getattr(global_settings.mcp, "expose_tools", True))
        if global_settings is not None
        else True
    )
    manager = get_mcp_manager()
    active_config_path = _server_state.mcp_config_path or env_override or settings_path

    all_tools_payload: list[dict[str, Any]] = []
    tools_by_server: dict[str, list[dict[str, Any]]] = {}
    servers_payload: list[dict[str, Any]] = []

    if manager is not None:
        for tool in manager.get_all_tools():
            item = {
                "name": tool.full_name,
                "tool_name": tool.name,
                "description": tool.description,
                "server": tool.server_name,
            }
            all_tools_payload.append(item)
            tools_by_server.setdefault(tool.server_name, []).append(item)

        for status in manager.get_server_status():
            server_tools = tools_by_server.get(status.name, [])
            servers_payload.append(
                {
                    "name": status.name,
                    "state": status.state.value,
                    "transport": status.transport.value,
                    "tools_count": status.tools_count,
                    "error": status.error,
                    "last_connected": status.last_connected,
                    "tools": server_tools,
                }
            )

    connected_count = sum(1 for srv in servers_payload if srv["state"] == "connected")
    return {
        "configured": bool(manager is not None or active_config_path),
        "config_path": settings_path,
        "active_config_path": active_config_path,
        "env_override": env_override,
        "expose_tools": expose_tools,
        "connected_count": connected_count,
        "total_count": len(servers_payload),
        "tools_count": len(all_tools_payload),
        "last_error": _server_state.mcp_last_error,
        "servers": servers_payload,
        "tools": all_tools_payload,
    }


@router.get("/api/mcp/status")
async def get_mcp_status(is_admin: AdminDep):
    """Return live MCP server states, connection errors, and discovered tools."""
    return _build_mcp_status_payload()


@router.post("/api/mcp/reload")
async def reload_mcp_config(
    is_admin: AdminDep,
    request: MCPReloadRequest | None = None,
):
    """Reload the active MCP config file in place without restarting the server."""
    from ..server import _server_state, reload_mcp

    global_settings = (
        _get_global_settings() if _get_global_settings is not None else None
    )
    if request is not None and request.config_path is not None:
        target_path: str | None = request.config_path
    else:
        settings_path = (
            getattr(global_settings.mcp, "config_path", None)
            if global_settings is not None
            else None
        )
        target_path = (
            _server_state.mcp_config_path
            or (os.environ.get("OMLX_MCP_CONFIG") or "").strip()
            or settings_path
            or None
        )

    try:
        await reload_mcp(target_path)
    except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid MCP config: {exc}"
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to reload MCP config: {exc}"
        ) from exc

    if request is not None and request.persist and global_settings is not None:
        previous_mcp_config = global_settings.mcp.config_path
        normalized_mcp_config = (target_path or "").strip() or None
        global_settings.mcp.config_path = normalized_mcp_config

        errors = global_settings.validate()
        if errors:
            global_settings.mcp.config_path = previous_mcp_config
            with suppress(Exception):
                await reload_mcp(previous_mcp_config)
            raise HTTPException(status_code=400, detail=errors)
        try:
            await _save_global_settings_async(global_settings)
        except Exception as exc:
            global_settings.mcp.config_path = previous_mcp_config
            with suppress(Exception):
                await reload_mcp(previous_mcp_config)
            raise HTTPException(
                status_code=500, detail=f"Failed to save settings: {exc}"
            ) from exc

    return _build_mcp_status_payload()


@router.post("/api/mcp/reconnect")
async def reconnect_mcp_servers(
    is_admin: AdminDep,
    request: MCPReconnectRequest | None = None,
):
    """Reconnect a single MCP server or all configured MCP servers."""
    from ..server import get_mcp_manager

    manager = get_mcp_manager()
    if manager is None:
        raise HTTPException(status_code=400, detail="MCP is not configured")

    server_name = (request.server or "").strip() if request is not None else ""
    if server_name:
        if manager.get_client(server_name) is None:
            raise HTTPException(
                status_code=404, detail=f"MCP server '{server_name}' not found"
            )
        await manager.reconnect(server_name)
    else:
        await manager.reconnect()

    return _build_mcp_status_payload()


@router.post("/api/mcp/refresh-tools")
async def refresh_mcp_tools(is_admin: AdminDep):
    """Refresh discovered tools from all connected MCP servers."""
    from ..server import get_mcp_manager

    manager = get_mcp_manager()
    if manager is None:
        raise HTTPException(status_code=400, detail="MCP is not configured")

    await manager.refresh_tools()
    return _build_mcp_status_payload()


# =============================================================================
# Chat History and Attachment Persistence Endpoints
# =============================================================================


class ChatPayloadRequest(BaseModel):
    """Full chat payload for create/update."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str | None = None
    title: str = ""
    manual_title: bool = Field(default=False, alias="manualTitle")
    pinned: bool = False
    model: str | None = None
    system_prompt: str = Field(default="", alias="systemPrompt")
    active_profile: str | None = Field(default=None, alias="activeProfile")
    model_settings: dict[str, Any] | None = Field(default=None, alias="modelSettings")
    speculative_engine: str | None = Field(default=None, alias="speculativeEngine")
    speculative_draft_model: str | None = Field(
        default=None, alias="speculativeDraftModel"
    )
    model_settings_by_model: dict[str, Any] = Field(
        default_factory=dict, alias="modelSettingsByModel"
    )
    context_tokens: int = Field(default=0, alias="contextTokens")
    messages: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: str | None = Field(default=None, alias="updatedAt")


class ChatPatchRequest(BaseModel):
    """Partial metadata update for an existing chat."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    title: str | None = None
    manual_title: bool | None = Field(default=None, alias="manualTitle")
    pinned: bool | None = None
    model: str | None = None
    system_prompt: str | None = Field(default=None, alias="systemPrompt")
    active_profile: str | None = Field(default=None, alias="activeProfile")
    model_settings: dict[str, Any] | None = Field(default=None, alias="modelSettings")
    speculative_engine: str | None = Field(default=None, alias="speculativeEngine")
    speculative_draft_model: str | None = Field(
        default=None, alias="speculativeDraftModel"
    )
    model_settings_by_model: dict[str, Any] | None = Field(
        default=None, alias="modelSettingsByModel"
    )
    context_tokens: int | None = Field(default=None, alias="contextTokens")
    updated_at: str | None = Field(default=None, alias="updatedAt")


class ChatImportRequest(BaseModel):
    """Batch chat import or localStorage migration request."""

    chats: list[dict[str, Any]]
    only_missing: bool = False
    skip_ids: list[str] = Field(default_factory=list)


class ChatAttachmentUploadRequest(BaseModel):
    """Attachment upload request carrying a base64 data URL."""

    data: str
    filename: str = ""
    mime_type: str = ""
    kind: Literal["image", "document", "tool_image"] = "image"


@router.get("/api/chats")
def list_chats(is_admin: AdminDep):
    """List persisted chat metadata without message arrays. Sync route keeps SQLite off the event loop."""
    try:
        return {"chats": _get_chat_store().list_chats()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.get("/api/chats/search")
def search_chats(
    is_admin: AdminDep,
    q: Annotated[str, Query(max_length=500)] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
):
    """Search persisted chats across titles and message bodies using SQLite FTS5."""
    trimmed = q.strip()
    if not trimmed:
        return {"chats": [], "query": ""}
    try:
        return {
            "chats": _get_chat_store().search_chats(trimmed, limit=limit),
            "query": trimmed,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.get("/api/chats/export")
def export_chats(
    is_admin: AdminDep,
    include_attachments: bool = True,
):
    """Export all persisted chats with intact attachment payloads."""
    try:
        chats = _get_chat_store().export_chats(include_attachments=include_attachments)
        return JSONResponse(
            content=chats,
            headers={
                "Content-Disposition": 'attachment; filename="omlx-chats.json"',
                "X-Content-Type-Options": "nosniff",
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.post("/api/chats/import")
def import_chats(
    payload: ChatImportRequest,
    is_admin: AdminDep,
):
    """Import chats or migrate localStorage history without duplicating existing entries."""
    max_image_bytes, max_doc_bytes, max_docs_per_msg = _chat_attachment_limits()
    try:
        store = _get_chat_store()
        imported = store.import_chats(
            payload.chats,
            only_missing=payload.only_missing,
            skip_ids=set(payload.skip_ids) if payload.skip_ids else None,
            max_image_bytes=max_image_bytes,
            max_document_bytes=max_doc_bytes,
            max_documents_per_message=max_docs_per_msg,
        )
        return {"imported": imported, "chats": store.list_chats()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.post("/api/chats/attachments")
def upload_chat_attachment(
    payload: ChatAttachmentUploadRequest,
    is_admin: AdminDep,
):
    """Upload a chat image, document, or tool image into content-addressed disk storage."""
    from ..chat_store import normalize_mime_type, parse_data_url

    parsed = parse_data_url(payload.data)
    if parsed is None:
        raise HTTPException(
            status_code=400, detail="Attachment data must be a valid base64 data URL"
        )
    parsed_mime, raw = parsed
    try:
        if payload.mime_type:
            declared_mime = normalize_mime_type(payload.mime_type)
            if (
                parsed_mime != "application/octet-stream"
                and declared_mime != parsed_mime
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Attachment MIME type does not match data URL",
                )
            mime_type = declared_mime
        else:
            mime_type = parsed_mime
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    max_image_bytes, max_doc_bytes, _ = _chat_attachment_limits()
    limit = max_doc_bytes if payload.kind == "document" else max_image_bytes
    if len(raw) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Attachment exceeds maximum allowed size ({limit} bytes)",
        )
    try:
        return _get_chat_store().save_attachment(
            raw,
            mime_type=mime_type,
            filename=payload.filename,
            kind=payload.kind,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.get("/api/chats/attachments/{attachment_id}")
def get_chat_attachment(
    attachment_id: str,
    is_admin: AdminDep,
):
    """Serve a stored chat attachment with XSS-safe headers and strict path confinement."""
    from ..chat_store import (
        INLINE_SAFE_IMAGE_MIME_TYPES,
        UNSAFE_ACTIVE_MIME_TYPES,
        is_valid_attachment_id,
    )

    if not is_valid_attachment_id(attachment_id):
        raise HTTPException(status_code=404, detail="Attachment not found")
    try:
        loaded = _get_chat_store().get_attachment(attachment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc
    if loaded is None:
        raise HTTPException(status_code=404, detail="Attachment not found")

    meta, path = loaded
    raw_mime = (
        str(meta.get("mime_type") or "application/octet-stream")
        .split(";", 1)[0]
        .strip()
        .lower()
    )
    filename = str(meta.get("filename") or attachment_id)

    is_safe_inline = raw_mime in INLINE_SAFE_IMAGE_MIME_TYPES and meta.get("kind") in (
        "image",
        "tool_image",
    )
    if is_safe_inline:
        media_type = raw_mime
        disposition = "inline"
    else:
        media_type = (
            "application/octet-stream"
            if raw_mime in UNSAFE_ACTIVE_MIME_TYPES or not raw_mime
            else raw_mime
        )
        disposition = f'attachment; filename="{filename}"'

    headers = {
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
        "Content-Disposition": disposition,
        "Cache-Control": "private, max-age=31536000, immutable",
    }
    return FileResponse(path=path, media_type=media_type, headers=headers)


@router.delete("/api/chats")
def clear_all_chats(is_admin: AdminDep):
    """Delete all persisted chats and remove all stored attachment blobs."""
    try:
        deleted_attachments = _get_chat_store().clear_all_chats()
        return {"success": True, "deleted_attachments": deleted_attachments}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, is_admin: AdminDep):
    """Return a single persisted chat including its full messages array."""
    try:
        chat = _get_chat_store().get_chat(chat_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


@router.put("/api/chats/{chat_id}")
def upsert_chat(
    chat_id: str,
    payload: ChatPayloadRequest,
    is_admin: AdminDep,
):
    """Create or update a persisted chat and reconcile its attachment references."""
    data = payload.model_dump(by_alias=True)
    data["id"] = chat_id
    max_image_bytes, max_doc_bytes, max_docs_per_msg = _chat_attachment_limits()
    try:
        return _get_chat_store().upsert_chat(
            data,
            max_image_bytes=max_image_bytes,
            max_document_bytes=max_doc_bytes,
            max_documents_per_message=max_docs_per_msg,
        )
    except ValueError as exc:
        status = 413 if "exceeds limit" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.patch("/api/chats/{chat_id}")
def patch_chat(
    chat_id: str,
    payload: ChatPatchRequest,
    is_admin: AdminDep,
):
    """Update metadata on an existing persisted chat without rewriting messages."""
    updates = payload.model_dump(by_alias=True, exclude_unset=True)
    try:
        updated = _get_chat_store().patch_chat(chat_id, updates)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return updated


@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, is_admin: AdminDep):
    """Delete a persisted chat and garbage-collect unreferenced attachment blobs."""
    try:
        deleted, deleted_attachments = _get_chat_store().delete_chat(chat_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"success": True, "deleted_attachments": deleted_attachments}


class PromptProfilePayloadRequest(BaseModel):
    """Create or update payload for a persisted Web Chat prompt profile."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    name: str | None = None
    content: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    structured_output: dict[str, Any] | None = Field(
        default=None, alias="structuredOutput"
    )
    updated_at: str | None = Field(default=None, alias="updatedAt")


class PromptProfileRenameRequest(BaseModel):
    """Rename request for an existing prompt profile."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    old_name: str = Field(alias="oldName")
    new_name: str = Field(alias="newName")


class PromptProfileImportRequest(BaseModel):
    """Batch prompt profile import or localStorage migration request."""

    model_config = ConfigDict(extra="ignore")

    profiles: Any
    only_missing: bool = False


@router.get("/api/prompt-profiles")
def list_prompt_profiles(is_admin: AdminDep):
    """List all persisted prompt profiles. Sync route keeps SQLite off the event loop."""
    try:
        return {"profiles": _get_chat_store().list_prompt_profiles()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.get("/api/prompt-profiles/export")
def export_prompt_profiles(is_admin: AdminDep):
    """Export all persisted prompt profiles as a downloadable JSON file."""
    try:
        profiles = _get_chat_store().export_prompt_profiles()
        return JSONResponse(
            content=profiles,
            headers={
                "Content-Disposition": 'attachment; filename="omlx-prompt-profiles.json"',
                "X-Content-Type-Options": "nosniff",
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.post("/api/prompt-profiles/import")
def import_prompt_profiles(
    payload: PromptProfileImportRequest,
    is_admin: AdminDep,
):
    """Import prompt profiles or migrate localStorage entries without duplicating existing ones."""
    try:
        store = _get_chat_store()
        imported = store.import_prompt_profiles(
            payload.profiles,
            only_missing=payload.only_missing,
        )
        return {"imported": imported, "profiles": store.list_prompt_profiles()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.post("/api/prompt-profiles/rename")
def rename_prompt_profile(
    payload: PromptProfileRenameRequest,
    is_admin: AdminDep,
):
    """Rename a prompt profile and update matching chats.active_profile in one transaction."""
    try:
        store = _get_chat_store()
        profile = store.rename_prompt_profile(payload.old_name, payload.new_name)
        return {"profile": profile, "profiles": store.list_prompt_profiles()}
    except KeyError as exc:
        detail = exc.args[0] if exc.args else str(exc)
        raise HTTPException(status_code=404, detail=detail) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.post("/api/prompt-profiles")
def create_prompt_profile(
    payload: PromptProfilePayloadRequest,
    is_admin: AdminDep,
):
    """Create a new persisted prompt profile."""
    data = payload.model_dump(by_alias=True, exclude_none=True)
    try:
        return _get_chat_store().create_prompt_profile(data)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.put("/api/prompt-profiles/{profile_name:path}")
def upsert_prompt_profile(
    profile_name: str,
    payload: PromptProfilePayloadRequest,
    is_admin: AdminDep,
):
    """Create or update a persisted prompt profile by name."""
    data = payload.model_dump(by_alias=True, exclude_none=True)
    data["name"] = profile_name
    try:
        return _get_chat_store().upsert_prompt_profile(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc


@router.delete("/api/prompt-profiles/{profile_name:path}")
def delete_prompt_profile(profile_name: str, is_admin: AdminDep):
    """Delete a persisted prompt profile and clear matching chats.active_profile."""
    try:
        store = _get_chat_store()
        deleted = store.delete_prompt_profile(profile_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat storage unavailable") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Prompt profile not found")
    return {"success": True, "profiles": store.list_prompt_profiles()}
