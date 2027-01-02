# SPDX-License-Identifier: Apache-2.0
"""
Engine pool for oMLX multi-model serving.

This module manages multiple model engines with LRU-based eviction
when memory limits are exceeded. It supports:

- Pre-load memory checking to ensure models fit before loading
- LRU eviction of least recently used models
- Model pinning to keep specific models always loaded
- BatchedEngine for all LLM models (continuous batching)
"""

from __future__ import annotations

import asyncio
import copy
import gc
import inspect
import json
import logging
import time
import traceback
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ._lazy import make_lazy_exports

if TYPE_CHECKING:
    from .cluster.deployment import ClusterDeployment
    from .cluster.registry import ClusterRegistry
    from .model_settings import ModelSettingsManager
    from .patches.deepseek_v41.moe_offload import ExpertSavingsSummary
    from .patches.deepseek_v41.residency import EngramResidencyEstimate
    from .patches.mlx_vlm_qwen4_exp_compat.residency import Qwen4ExpResidencyEstimate
    from .patches.moe_expert_offload import OffloadAdmissionSummary

import mlx.core as mx

from . import gguf
from .custom_kernels.nax import is_nax_available
from .custom_kernels.quant_matmul import fast as quant_fast
from .engine_core import get_mlx_executor, shutdown_mlx_executor
from .exceptions import (
    DEFAULT_CEILING_ADVICE,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
    describe_ceiling_binding,
    is_metal_out_of_memory,
)
from .lora_adapters import adapter_info
from .model_discovery import (
    SKIP_VISION_ENCODER_MODEL_TYPES,
    VLM_NATIVE_TEXT_MODEL_TYPES,
    detect_model_type,
    format_size,
    is_realtime_stt_model,
)
from .model_settings import (
    InitialSettingsResult,
    ModelSettings,
    a8_prefill_on,
    ane_prefill_backend,
    ane_prefill_fraction,
    ced_prefill_on,
    dflash_draft_quant_on,
    is_qwen4_exp_model_type,
    specprefill_draft,
    validate_ane_prefill,
)
from .patches.inkling2 import INKLING2_MODEL_TYPES
from .patches.inkling2.dspark import (
    bundled_inkling2_dspark_path,
    load_inkling2_dspark_drafter,
)
from .prefill_helper.adapters import adapter_for_model as prefill_stage_adapter
from .prefill_helper.lending import lending_note
from .prefill_helper.manager import prepare as prepare_prefill_helper
from .scheduler import SchedulerConfig
from .settings import get_settings as get_global_settings
from .torch_runtime import latest_transformers
from .utils.fatal import exit_if_gpu_submissions_ignored, is_command_buffer_error
from .utils.generation_config import SAMPLING_SETTING_KEYS, load_sampling_defaults
from .utils.metal_sync import unreleased_graphics_bytes
from .utils.proc_memory import get_phys_footprint

logger = logging.getLogger(__name__)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseEngine": (".engine", "BaseEngine"),
    "BatchedEngine": (".engine", "BatchedEngine"),
    "DecisionEngine": (".engine.decision", "DecisionEngine"),
    "EXTERNAL_ENGINES": (".engine.splash", "EXTERNAL_ENGINES"),
    "EmbeddingEngine": (".engine.embedding", "EmbeddingEngine"),
    "OCR_MODEL_GENERATION_DEFAULTS": (".engine.vlm", "OCR_MODEL_GENERATION_DEFAULTS"),
    "RerankerEngine": (".engine.reranker", "RerankerEngine"),
    "STSEngine": (".engine.sts", "STSEngine"),
    "STTEngine": (".engine.stt", "STTEngine"),
    "SplashEngine": (".engine.splash", "SplashEngine"),
    "SplashOptions": (".engine.splash", "SplashOptions"),
    "SplashTarget": (".engine.splash", "SplashTarget"),
    "TRANSFORMERS_ENGINE": (".engine.transformers_engine", "TRANSFORMERS_ENGINE"),
    "TTSEngine": (".engine.tts", "TTSEngine"),
    "TransformersLLMEngine": (".engine.transformers_llm", "TransformersLLMEngine"),
    "VLMBatchedEngine": (".engine.vlm", "VLMBatchedEngine"),
    "attach_specprefill_draft": (".specprefill.draft", "attach_specprefill_draft"),
    "bundled_dflash_draft": (".utils.model_loading", "bundled_dflash_draft"),
    "bundled_dspark_path": (".patches.minimax_m3_dspark", "bundled_dspark_path"),
    "context_bytes_per_row": (".speculative.dflash", "context_bytes_per_row"),
    "dflash_batched_supported": (".utils.model_loading", "dflash_batched_supported"),
    "dflash_draft_for": (".utils.model_loading", "dflash_draft_for"),
    "ernie5_5_draft_head_bytes": (".patches.ernie5_5.loading", "draft_head_bytes"),
    "EXPERT_STREAM_FAMILIES": (".engine.splash", "EXPERT_STREAM_FAMILIES"),
    "find_splash_binary": (".engine.splash", "find_splash_binary"),
    "lightning_mtp_supported": (".utils.model_loading", "lightning_mtp_supported"),
    "load_dflash_drafter": (".speculative.dflash", "load_dflash_drafter"),
    "load_minimax_dspark_drafter": (
        ".patches.minimax_m3_dspark",
        "load_minimax_dspark_drafter",
    ),
    "resolve_splash_target": (".engine.splash", "resolve_splash_target"),
    "scan_splash_ssd_cache": (".engine.splash", "scan_ssd_cache"),
    "splash_draft_to_download": (".engine.splash", "splash_draft_to_download"),
    "splash_memory_estimate": (".engine.splash", "splash_memory_estimate"),
    "splash_repo_id": (".engine.splash", "splash_repo_id"),
    "transformers_engine_problem": (
        ".engine.transformers_engine",
        "transformers_engine_problem",
    ),
    "yarn_factor": (".patches.qwen35_yarn", "yarn_factor"),
}


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY_EXPORTS, package=__package__
)


def _gguf_model_root() -> Path | None:
    """Where GGUF model folders are generated; None before settings load."""
    try:
        return get_global_settings().base_path / "gguf"
    except RuntimeError:
        return None


def _touch_gpu() -> None:
    """Run one trivial kernel so the GPU stays out of its idle power state.

    Apple silicon parks the GPU after roughly a second without work, and the
    first command buffer afterwards stalls for a time that grows with the
    idle gap and the resident footprint (156 GB model on an M5 Ultra: +1.0 s
    after 2 s idle, +1.7 s after 6 s — measured on both prefill and decode,
    the kernels themselves run at full speed once it resumes). A request
    arriving after a pause pays that on top of its TTFT. One tiny kernel
    per keep-warm period is enough to prevent it; CPU activity alone is not.
    """
    mx.eval(mx.zeros((1,), dtype=mx.float32) + 1)


# Stop keep-warm ticks after this long without requests, so an idle laptop
# with a resident model still lets the GPU reach its idle power state.
_GPU_KEEP_WARM_IDLE_WINDOW_S = 300.0

# Claude Desktop tier alias slots. When ``ClaudeCodeSettings.desktop_enabled``
# is set, oMLX exposes these slot IDs as derived (non-persisted) model IDs
# that resolve at runtime to the models configured in the Claude Code tiers.
# Each entry maps the public slot ID to the tier attribute name on the
# Claude Code settings object (``opus_model`` / ``sonnet_model`` /
# ``haiku_model``).
CLAUDE_DESKTOP_TIER_SLOTS: tuple[tuple[str, str], ...] = (
    ("claude-opus", "opus"),
    ("claude-sonnet", "sonnet"),
    ("claude-haiku", "haiku"),
)

# Anthropic family tier label exposed per slot in /v1/models metadata.
CLAUDE_DESKTOP_TIER_FAMILY: dict[str, str] = {
    "claude-opus": "opus",
    "claude-sonnet": "sonnet",
    "claude-haiku": "haiku",
}


def build_claude_tier_aliases(claude_code_settings) -> dict[str, str]:
    """Build slot-ID -> tier-model map from Claude Code settings.

    Returns an empty dict when ``desktop_enabled`` is falsy. Tiers with no
    configured model (None/empty) are omitted, so their slot is neither
    exposed nor resolved. Duck-typed on purpose: anything exposing
    ``desktop_enabled`` / ``<tier>_model`` attributes works.
    """
    if claude_code_settings is None or not getattr(
        claude_code_settings, "desktop_enabled", False
    ):
        return {}
    aliases: dict[str, str] = {}
    for slot_id, tier in CLAUDE_DESKTOP_TIER_SLOTS:
        target = getattr(claude_code_settings, f"{tier}_model", None)
        if target:
            aliases[slot_id] = target
    return aliases


_FP16_BYTES = 2
_MAX_AFFINE_BYTES_PER_WEIGHT = 1.0625  # q8 plus fp16 scale/bias per group
_CPU_SHARE_MATERIALIZATION_HEADROOM = 1.5
# Prompt room the expert-offload residency hint keeps below the prompt line.
# Measured on 30B-class MoE: about a 16K-token prompt.
_MOE_OFFLOAD_PROMPT_RESERVE = 4 * 1024**3
_MOE_OFFLOAD_PERCENTS = range(5, 96)
# Cluster ranks load the text model through mlx-lm, so a VLM-classified
# checkpoint is served text-only while its deployment is active.
_CLUSTER_ENGINE_TYPES = frozenset({"batched", "vlm"})


def _positive_int(value: object) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def _aligned_share_rows(outputs: int, fraction: float) -> int:
    if outputs <= 0 or fraction <= 0:
        return 0
    return min(outputs, (int(outputs * fraction) // 64) * 64)


def _qwen35_cpu_share_estimated_bytes(
    model_path: str,
    settings: object | None,
) -> int | None:
    """Estimate peak bytes added while materializing Qwen CPU-share rows.

    The source checkpoint retains its packed weights. Gate/up and GDN add
    eager FP16 row slices, while down sharing additionally retains a copied
    quantized GPU suffix. The final multiplier covers the per-layer
    dequantize/concatenate scratch observed during eager preparation. ``None``
    means CPU sharing was requested for a Qwen checkpoint whose geometry could
    not be established safely; callers must use a conservative fallback.
    """

    if (
        settings is None
        or not bool(getattr(settings, "qwen35_ane_prefill_enabled", False))
        or not bool(getattr(settings, "qwen35_ane_prefill_cpu_enabled", False))
    ):
        return 0

    config_path = Path(model_path) / "config.json"
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(config, dict):
        return None
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = config
    model_type = str(text.get("model_type") or config.get("model_type") or "")
    if not any(token in model_type for token in ("qwen3_5", "qwen3_6", "qwen3_8")):
        return 0

    hidden = _positive_int(text.get("hidden_size"))
    intermediate = _positive_int(text.get("intermediate_size"))
    layer_count = _positive_int(text.get("num_hidden_layers"))
    if not hidden or not intermediate or not layer_count:
        return None
    layer_count = min(
        layer_count,
        max(0, int(getattr(settings, "qwen35_ane_prefill_max_layers", 64) or 0)),
    )

    extra = 0.0
    gate_fraction = float(
        getattr(settings, "qwen35_ane_prefill_cpu_fraction", 0.0) or 0.0
    )
    gate_rows = _aligned_share_rows(intermediate, gate_fraction)
    if gate_rows:
        extra += layer_count * 2 * gate_rows * hidden * _FP16_BYTES
        if bool(getattr(settings, "qwen35_ane_prefill_fused_down", False)):
            # The fused CPU branch keeps the matching hidden-channel columns
            # of down_proj in FP16 as well as the gate/up rows above.
            extra += layer_count * gate_rows * hidden * _FP16_BYTES

    down_fraction = float(
        getattr(settings, "qwen35_ane_prefill_cpu_down_fraction", 0.0) or 0.0
    )
    down_rows = _aligned_share_rows(hidden, down_fraction)
    if down_rows and down_rows < hidden:
        cpu_weight = down_rows * intermediate * _FP16_BYTES
        gpu_suffix = (hidden - down_rows) * intermediate * _MAX_AFFINE_BYTES_PER_WEIGHT
        extra += layer_count * (cpu_weight + gpu_suffix)

    gdn_fraction = float(
        getattr(settings, "qwen35_ane_prefill_cpu_gdn_fraction", 0.0) or 0.0
    )
    if gdn_fraction > 0 and bool(getattr(settings, "qwen35_ane_prefill_gdn", True)):
        key_heads = _positive_int(text.get("linear_num_key_heads"))
        key_dim = _positive_int(text.get("linear_key_head_dim"))
        value_heads = _positive_int(text.get("linear_num_value_heads"))
        value_dim = _positive_int(text.get("linear_value_head_dim"))
        qkv_outputs = 2 * key_heads * key_dim + value_heads * value_dim
        z_outputs = value_heads * value_dim
        if not qkv_outputs or not z_outputs:
            return None
        gdn_rows = min(
            qkv_outputs,
            _aligned_share_rows(qkv_outputs + z_outputs, gdn_fraction),
        )
        layer_types = text.get("layer_types")
        if isinstance(layer_types, list):
            gdn_layers = sum(
                "linear" in str(layer_type).lower() for layer_type in layer_types
            )
        else:
            # Qwen hybrid checkpoints use full attention periodically. Without
            # the explicit map, charging every layer is the safe estimate.
            gdn_layers = _positive_int(text.get("num_hidden_layers"))
        gdn_layers = min(
            gdn_layers,
            max(
                0,
                int(getattr(settings, "qwen35_ane_prefill_gdn_max_layers", 48) or 0),
            ),
        )
        extra += gdn_layers * gdn_rows * hidden * _FP16_BYTES

    return int(extra * _CPU_SHARE_MATERIALIZATION_HEADROOM)


# Re-reads of a dynamic-bound ceiling before a load is refused (1s in total).
_ADMISSION_CEILING_RECHECKS = 4
_ADMISSION_CEILING_RECHECK_S = 0.25


def _settled_phys_footprint() -> int:
    """phys_footprint minus freed Metal buffers the kernel still charges."""
    mlx_bytes = int(mx.get_active_memory()) + int(mx.get_cache_memory())
    return max(0, get_phys_footprint() - unreleased_graphics_bytes(mlx_bytes))


def _set_concurrency_limits(config: object, value: int) -> None:
    config.max_num_seqs = value
    config.completion_batch_size = value


def _set_decode_cap(scheduler: object, value: int) -> None:
    """Set the live decode cap. Must run on the engine's MLX executor.

    The MTP wrapper saves and restores this cap around a generation step, so a
    write from another thread can be lost.
    """
    generator = getattr(scheduler, "batch_generator", None)
    if generator is None:
        return
    try:
        # Same floor as BatchGenerator.__init__.
        generator.completion_batch_size = max(value, generator.prefill_batch_size)
    except Exception:
        logger.warning("Live decode cap update failed", exc_info=True)


def _clear_traceback_locals(exc: BaseException) -> None:
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is not None and id(current) not in seen:
            seen.add(id(current))
            traceback.clear_frames(current.__traceback__)
            if isinstance(current, AttributeError):
                current.obj = None
            pending += (current.__cause__, current.__context__)


@dataclass
class _EntryResidencyCache:
    qwen4_estimate: Qwen4ExpResidencyEstimate | None = None
    deepseek_v41_estimate: EngramResidencyEstimate | None = None
    moe_offload_summaries: dict[bool, OffloadAdmissionSummary] = field(
        default_factory=dict
    )
    deepseek_v41_savings_summary: ExpertSavingsSummary | None = None
    bundled_dflash_loaded: bool = False
    bundled_dflash: str | None = None


_REQUEST_UNLOAD_REASON = "request keep_alive=0"


class PendingUnloadPriority(IntEnum):
    """Strict precedence lattice for pending model unloads (lowest to highest)."""

    NONE = 0
    REQUEST_RESIDENCY = 1  # Per-request keep_alive=0
    CACHE_MAINTENANCE = 2  # Cache maintenance (e.g. delete Splash SSD cache)
    MEMORY_PRESSURE = 3  # ProcessMemoryEnforcer eviction / hard memory pressure
    ADMIN_UNLOAD = 4  # Explicit operator/admin unload or settings-triggered unload

    @classmethod
    def from_reason(cls, reason: str | None) -> PendingUnloadPriority:
        """Map a pending-unload reason string to its lattice priority class."""
        if not reason:
            return cls.NONE
        if reason == _REQUEST_UNLOAD_REASON:
            return cls.REQUEST_RESIDENCY
        if reason == "delete Splash SSD cache":
            return cls.CACHE_MAINTENANCE
        if reason in ("memory pressure eviction", "hard memory pressure"):
            return cls.MEMORY_PRESSURE
        if reason in (
            "manual unload",
            "manual admin unload",
            "manual admin unload-all",
            "settings changed",
        ) or reason.startswith("manual "):
            return cls.ADMIN_UNLOAD
        return cls.CACHE_MAINTENANCE


@dataclass(frozen=True)
class _PendingUnloadMarker:
    """Single active pending-unload intent within the priority lattice."""

    priority: PendingUnloadPriority
    reason: str
    allow_pinned: bool = False
    abort_requested: bool = False


@dataclass
class EngineEntry:
    """Per-model state in the engine pool."""

    model_id: str  # Directory name (e.g., "llama-3b")
    model_path: str  # Full path to model directory
    model_type: Literal[
        "llm",
        "vlm",
        "embedding",
        "reranker",
        "audio_stt",
        "audio_tts",
        "audio_sts",
        "decision",
    ]  # Model type
    engine_type: Literal[
        "batched",
        "simple",
        "embedding",
        "reranker",
        "vlm",
        "audio_stt",
        "audio_tts",
        "audio_sts",
        "decision",
    ]  # Engine type to use
    estimated_size: int  # Pre-calculated from safetensors (bytes)
    text_only_size: int = 0  # Language-only estimate for VLM checkpoints (0 = n/a)
    actual_size: int | None = None  # Observed process-memory delta after load settles
    runtime_estimated_size: int | None = None  # Includes active load-time variants
    runtime_settle_size: int | None = None  # Excludes K2 ANE storage
    config_model_type: str = (
        ""  # Raw model_type from config.json (e.g., "deepseekocr_2")
    )
    realtime_voice: bool = False  # Its model type and config allow /v1/realtime
    thinking_default: bool | None = (
        None  # True if model thinks by default, False if not, None if unknown
    )
    preserve_thinking_default: bool | None = (
        None  # True when template supports preserve_thinking (Qwen 3.6+)
    )
    reasoning_efforts: list[str] | None = (
        None  # Effort levels the template accepts (None = no effort)
    )
    model_context_length: int | None = (
        None  # Declared context length from config.json (None if unknown)
    )
    source_type: str = "local"
    source_repo_id: str | None = None
    is_helper: bool = False  # Speculative-decoding drafter (dFlash/Assistant/MTP)
    model_format: str | None = None  # "gguf": served by an external engine only
    source_path: str | None = None  # The GGUF file a generated folder links to
    sym_block: dict | None = None  # GoMLX SymBlock quantization metadata
    engine: (
        BaseEngine
        | EmbeddingEngine
        | RerankerEngine
        | DecisionEngine
        | STTEngine
        | STSEngine
        | TTSEngine
        | None
    ) = None  # Loaded engine instance
    last_access: float = 0.0  # Latest load/acquire/release for LRU and TTL
    is_loading: bool = False  # Prevent concurrent loads
    loading_started_at: float | None = None  # Timestamp when current load started
    reserved_load_memory: int = 0  # Bytes reserved for an in-flight load
    load_done_event: asyncio.Event | None = None  # Wakes callers waiting on this load
    is_pinned: bool = False  # Never evict if True
    abort_loading: bool = False  # Set by memory enforcer to abort in-progress load
    in_use: int = 0  # in-flight acquire/use lease count; never evict while > 0
    drafter_error: str | None = None
    profile_load_failures: dict[str, str] = field(default_factory=dict)
    _synced_lora_adapters: tuple[str, ...] | None = None
    abort_requested: bool = False  # Set under hard pressure for leased requests
    pending_unload_reason: str | None = None  # Unload as soon as leases/activity drain
    pending_unload_allow_pinned: bool = False  # Explicit unload may override pinning
    _pending_unload_markers: dict[PendingUnloadPriority, _PendingUnloadMarker] = field(
        default_factory=dict, repr=False
    )
    # Requested load-time variant. This deliberately tracks the settings that
    # produced the engine, even when an optional accelerator fails soft and the
    # engine falls back, so identical requests keep reusing that fallback.
    runtime_settings_signature: tuple[tuple[str, str], ...] | None = None
    runtime_ttl_seconds: int | None = None
    runtime_ttl_never_expire: bool = False
    runtime_pin_override: bool | None = None
    runtime_max_context_window: int | None = None
    load_failed: bool = False  # Sticky until the next discovery refresh
    load_failure_message: str | None = None
    _residency_cache: _EntryResidencyCache | None = None

    def clear_residency_cache(self) -> None:
        """Drop cached static checkpoint residency metadata for this entry."""
        self._residency_cache = None

    @property
    def effective_is_pinned(self) -> bool:
        """Return transient pin override when active, else persisted pin state."""
        if self.runtime_pin_override is not None:
            return self.runtime_pin_override
        return self.is_pinned


class EnginePool:
    """
    Manages multiple model engines with LRU-based memory management.

    Features:
    - Pre-load memory checking (evict before load, not after)
    - LRU eviction when memory limit is exceeded
    - Model pinning to prevent eviction
    - Automatic engine type selection based on model type
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig | None = None,
        single_model_mode: bool = False,
    ):
        """
        Initialize the engine pool.

        Args:
            scheduler_config: Configuration for BatchedEngine schedulers

        Note:
            Pre-load admission consults `enforcer.get_final_ceiling()` via
            the `_get_final_ceiling` callback set by `server.init_server()`.
            When that reads 0 (memory guard disabled), the pool falls back
            to `enforcer.get_admission_ceiling()` via `_get_admission_ceiling`
            for best-effort LRU eviction (#2290). Idle-model eviction
            starts at `enforcer.get_admission_soft_target()` via
            `_get_admission_soft_target` so the old model is unloaded
            before the new weights allocate (#2319). Until the callbacks
            are wired up the pool admits unconditionally.
        """
        self._entries: dict[str, EngineEntry] = {}
        self._lock = asyncio.Lock()
        self._load_gate = asyncio.Lock()
        self._current_model_memory = 0
        self._reserved_load_memory = 0
        self._pre_reserved_loads: dict[str, asyncio.Event] = {}
        # Splash engines between launch and load completion, which the memory
        # guard must count before entry.engine is set.
        self._starting_external: dict[str, SplashEngine] = {}
        # Scanned model roots, kept for org-qualified display/upload names.
        self._model_dirs: list[Path] = []
        # LoRA adapter folders found in the model roots, by adapter id.
        self._lora_adapters: dict[str, str] = {}
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._process_memory_enforcer: object | None = None  # Set by server
        self._get_final_ceiling: object | None = None  # Set by server
        self._get_admission_ceiling: object | None = None  # Set by server
        self._get_admission_soft_target: object | None = None  # Set by server
        self._get_residency_ceiling: object | None = None  # Set by server
        self._settings_manager: object | None = None  # Set by server
        self._cluster_registry: ClusterRegistry | None = None  # Set by server
        self._suppress_ttl: bool = False  # Suppress TTL during benchmarks
        self.single_model_mode: bool = bool(single_model_mode)
        self._latest_model_id = ""
        # Requests whose prefill already got a pooled-buffer reclaim pass.
        # Prefill continuously refills MLX's buffer cache, so the reclaim
        # rung can "succeed" marginally on every pass of a long prompt while
        # the durable rung behind it (ANE bank release) is never reached; a
        # request coming back for more headroom escalates instead of
        # reclaiming again first. Values count callback attempts per request
        # (>1 = recurring). Bounded FIFO — request ids are transient.
        self._prefill_headroom_recurring: OrderedDict[str, int] = OrderedDict()
        self._load_seconds_per_gb_ema: float | None = None
        self._load_time_observations: int = 0
        self._lease_release_tasks: set[asyncio.Task[None]] = set()
        self._pending_unload_tasks: dict[str, asyncio.Task[None]] = {}
        self._unloading_models: dict[str, asyncio.Task[None]] = {}
        self._failed_load_reclaim_tasks: set[asyncio.Task[None]] = set()
        self._failed_load_reclaim_task: asyncio.Task[None] | None = None
        self._shutting_down = False
        # Last logged forced-offload state per (model_id, kind).
        self._offload_warn_state: dict[tuple[str, str], bool] = {}
        # Idle GPU keep-warm ticker (see _touch_gpu). Configured by the server
        # from ServerSettings.gpu_keep_warm_interval; started on first load.
        self._gpu_keep_warm_interval: float = 0.0
        self._gpu_keep_warm_idle_window: float = _GPU_KEEP_WARM_IDLE_WINDOW_S
        self._gpu_keep_warm_task: asyncio.Task[None] | None = None
        self._gpu_keep_warm_last_active = 0.0
        self.configure_hot_cache_budget()

    def configure_gpu_keep_warm(
        self, interval_seconds: float, idle_window_seconds: float | None = None
    ) -> None:
        """Set the idle keep-warm period in seconds (0 or less disables it).

        ``idle_window_seconds`` is how long after the last request the ticks
        keep running; None keeps the current window.
        """
        if idle_window_seconds is not None:
            try:
                window = float(idle_window_seconds)
            except (TypeError, ValueError):
                window = _GPU_KEEP_WARM_IDLE_WINDOW_S
            self._gpu_keep_warm_idle_window = max(0.0, window)
        try:
            interval = float(interval_seconds or 0.0)
        except (TypeError, ValueError):
            interval = 0.0
        self._gpu_keep_warm_interval = max(0.0, interval)
        if self._gpu_keep_warm_interval <= 0 and self._gpu_keep_warm_task is not None:
            self._gpu_keep_warm_task.cancel()
            self._gpu_keep_warm_task = None

    def _ensure_gpu_keep_warm_task(self) -> None:
        if self._gpu_keep_warm_interval <= 0 or self._shutting_down:
            return
        task = self._gpu_keep_warm_task
        if task is not None and not task.done():
            return
        self._gpu_keep_warm_task = asyncio.get_running_loop().create_task(
            self._gpu_keep_warm_loop(), name="gpu-keep-warm"
        )

    def _gpu_keep_warm_needed(self) -> bool:
        """True when a model is resident, idle, and used within the idle window."""
        now = time.time()
        last_request = self._gpu_keep_warm_last_active
        loaded = False
        for entry in self._entries.values():
            if entry.engine is None:
                continue
            loaded = True
            if self._entry_has_active_requests(entry):
                # Generation steps already keep the GPU busy.
                self._gpu_keep_warm_last_active = now
                return False
            # Leases refresh last_access at both request start and completion.
            last_request = max(last_request, entry.last_access)
        return loaded and now - last_request < self._gpu_keep_warm_idle_window

    async def _gpu_keep_warm_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._shutting_down:
            interval = self._gpu_keep_warm_interval
            if interval <= 0:
                return
            await asyncio.sleep(interval)
            if not self._gpu_keep_warm_needed():
                continue
            try:
                await loop.run_in_executor(get_mlx_executor(), _touch_gpu)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("GPU keep-warm tick failed: %s", exc)

    async def _stop_gpu_keep_warm(self) -> None:
        task = self._gpu_keep_warm_task
        self._gpu_keep_warm_task = None
        if task is None:
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def _distributed_deployment_for_entry(
        self, entry: EngineEntry
    ) -> ClusterDeployment | None:
        if entry.engine is not None:
            # A newly activated registry record must not retroactively relabel
            # an already-loaded local engine. The deployment applies only
            # after that engine goes through the normal unload/load lifecycle.
            from .cluster.deployment import ClusterDeployment

            deployment = getattr(entry.engine, "deployment", None)
            return deployment if isinstance(deployment, ClusterDeployment) else None
        registry = self._cluster_registry
        if registry is None or entry.engine_type not in _CLUSTER_ENGINE_TYPES:
            return None
        return registry.get_for_model(entry.model_path)

    def _entry_resident_size(self, entry: EngineEntry) -> int:
        """Return this process's planned weights, not the full cluster model."""

        if entry.runtime_estimated_size is not None:
            return entry.runtime_estimated_size

        deployment = self._distributed_deployment_for_entry(entry)
        if deployment is None:
            return entry.estimated_size
        assignment = next(
            (item for item in deployment.assignments if item.rank == 0),
            None,
        )
        return (
            assignment.planned_weight_bytes
            if assignment is not None
            else entry.estimated_size
        )

    @staticmethod
    def _mistral5_compaction_saving(
        entry: EngineEntry, runtime_settings: object
    ) -> int:
        if (
            entry.config_model_type != "mistral_large5"
            or getattr(runtime_settings, "moe_expert_offload_enabled", False)
            or not is_nax_available()
        ):
            return 0
        from .patches.mistral_large5.compact_estimate import compaction_saving_bytes

        return compaction_saving_bytes(entry.model_path)

    def _entry_runtime_resident_size(
        self,
        entry: EngineEntry,
        runtime_settings: object | None,
        *,
        base_size: int | None = None,
        include_ane_reservation: bool = True,
        log_decision: bool = True,
    ) -> int:
        """Include Engram runtime storage and optional K2 ANE reservations.

        ``log_decision=False`` sizes hypothetical settings without logging or
        recording forced offload decisions.
        """

        base = self._entry_resident_size(entry) if base_size is None else base_size
        if self._distributed_deployment_for_entry(entry) is not None:
            return base
        if self.external_engine_id(entry.model_id, runtime_settings):
            # Splash plans its own budget; none of the MLX reservations apply.
            target, _ = self.splash_target(entry.model_id, runtime_settings)
            if target is not None:
                limit = self._splash_admission_target()
                wanted = self._splash_wanted_bytes(
                    entry, runtime_settings, target, limit
                )
                return min(wanted, limit) if limit > 0 else wanted
        qwen4_offload, _, qwen4_estimate = self._qwen4_ple_offload_status(
            entry, runtime_settings, log_decision=log_decision
        )
        if qwen4_estimate is not None:
            base = min(
                base,
                qwen4_estimate.mmap_bytes
                if qwen4_offload
                else qwen4_estimate.resident_bytes,
            )
        v41_offload, _, v41_estimate = self._deepseek_v41_engram_offload_status(
            entry, runtime_settings, log_decision=log_decision
        )
        if v41_estimate is not None:
            base = (
                v41_estimate.mmap_bytes
                if v41_offload
                else v41_estimate.resident_bytes
            )
        if (
            entry.engine_type == "vlm"
            and entry.config_model_type == "hy_v4_flash"
            and getattr(runtime_settings, "hy4_engram_ssd_offload", False)
        ):
            from .patches.hy_v4.engram_ssd import plan_engram_ssd

            # Discovery charges the same 5% allowance on the table payload as
            # on other weights. Keep the allowance on the resident remainder.
            removed = plan_engram_ssd(entry.model_path).table_bytes
            base = min(base, max(0, entry.estimated_size - int(removed * 1.05)))
        if (
            entry.config_model_type in SKIP_VISION_ENCODER_MODEL_TYPES
            and entry.text_only_size
            and getattr(runtime_settings, "skip_vision_encoder", False)
        ):
            base = min(base, entry.text_only_size)
        saved = self._mistral5_compaction_saving(entry, runtime_settings)
        if saved:
            if log_decision:
                logger.info(
                    "Expert compaction takes %s off the projected memory for %s",
                    format_size(saved),
                    entry.model_id,
                )
            base -= saved
        extra = _qwen35_cpu_share_estimated_bytes(entry.model_path, runtime_settings)
        if extra is None:
            # An enabled CPU path with unreadable geometry must not silently
            # retain the quantized estimate. One additional model-sized charge
            # is conservative and lets normal admission produce useful errors.
            extra = entry.estimated_size
            if log_decision:
                logger.warning(
                    "Could not determine Qwen CPU-share geometry for %s; "
                    "reserving one additional model-sized memory allowance",
                    entry.model_id,
                )
        if extra > 0 and log_decision:
            logger.info(
                "Qwen CPU sharing adds %s to the projected memory for %s",
                format_size(extra),
                entry.model_id,
            )
        if (
            include_ane_reservation
            and getattr(runtime_settings, "qwen35_ane_prefill_enabled", False)
            and ane_prefill_backend(entry.config_model_type) == "k2"
        ):
            from .patches.k2_horizon.ane_prefill import prefill_memory_reservation

            config = json.loads((Path(entry.model_path) / "config.json").read_text())
            extra += prefill_memory_reservation(
                config,
                fraction=ane_prefill_fraction(
                    runtime_settings.qwen35_ane_prefill_fraction,
                    entry.config_model_type,
                ),
                shared_fraction=runtime_settings.qwen35_ane_prefill_shared_fraction,
                width=runtime_settings.qwen35_ane_prefill_sequence_length,
            )
        if getattr(runtime_settings, "moe_expert_offload_enabled", False):
            fraction = runtime_settings.moe_expert_offload_resident_fraction
            mtp_resident = bool(getattr(runtime_settings, "mtp_enabled", False))
            if entry.config_model_type == "deepseek_v41":
                if v41_estimate is None:
                    base = max(
                        0,
                        base
                        - self._cached_deepseek_v41_expert_savings(
                            entry,
                            fraction,
                            mtp_resident=mtp_resident,
                        ),
                    )
            elif qwen4_estimate is None:
                base = max(
                    0,
                    self._cached_moe_offload_admission_bytes(
                        entry,
                        base,
                        fraction,
                        mtp_resident=mtp_resident,
                    ),
                )
        drafter_id = self._entry_dflash_draft_for(entry, runtime_settings)
        if drafter_id and _lazy_import('dflash_batched_supported')(
            entry.config_model_type, entry.engine_type
        ):
            extra += self._dflash_drafter_estimated_bytes(drafter_id, runtime_settings)
        elif getattr(runtime_settings, "mtp_enabled", False) and (
            entry.config_model_type in ("minimax_m3", "minimax_m3_vl")
        ):
            # Lightning MTP loads MiniMax's bundled DSpark draft, which takes
            # neither the DFlash quantization nor the window setting.
            dspark_path = _lazy_import('bundled_dspark_path')(entry.model_path)
            if dspark_path is not None:
                extra += self._dflash_drafter_estimated_bytes(str(dspark_path), None)
        elif (
            getattr(runtime_settings, "mtp_enabled", False)
            and entry.config_model_type in INKLING2_MODEL_TYPES
        ):
            draft = bundled_inkling2_dspark_path(entry.model_path)
            if draft is not None:
                # BF16 draft weights plus the folded [vocab, rank] Markov head.
                extra += draft.stat().st_size + 201024 * 256 * 2
        elif (
            getattr(runtime_settings, "mtp_enabled", False)
            and entry.config_model_type == "ernie5_5_moe"
        ):
            extra += _lazy_import('ernie5_5_draft_head_bytes')(entry.model_path)
        lora_path = getattr(runtime_settings, "lora_adapter", None)
        if lora_path and (info := adapter_info(lora_path)) is not None:
            extra += info.resident_bytes
        return base + extra

    def _dflash_drafter_estimated_bytes(
        self, drafter_id: str, runtime_settings: object
    ) -> int:
        """Weights of the batched DFlash drafter plus its per-row context rings."""
        drafter_entry = self._entries.get(drafter_id)
        path = Path(drafter_entry.model_path if drafter_entry else drafter_id)
        try:
            weights = sum(
                f.stat().st_size for f in path.glob("*.safetensors") if f.is_file()
            )
        except OSError:
            weights = 0
        try:
            config = json.loads((path / "config.json").read_text())
        except (OSError, ValueError):
            config = {}
        quantizes = runtime_settings is not None and dflash_draft_quant_on(
            runtime_settings
        )
        if quantizes and not config.get("quantization"):
            bits = int(getattr(runtime_settings, "dflash_draft_quant_weight_bits", 0) or 4)
            # bf16 checkpoints shrink by bits/16 plus scales; the selector
            # codebooks stay unquantized, so keep a third as headroom.
            weights = int(weights * max(bits / 16 + 0.05, 0.34))
        rows = int(getattr(self._scheduler_config, "max_num_seqs", 8) or 8)
        try:
            row_bytes = _lazy_import("context_bytes_per_row")(
                config, getattr(runtime_settings, "dflash_draft_window_size", None)
            )
        except (ValueError, KeyError, TypeError):
            row_bytes = 48 * 1024 * 1024
        return weights + rows * row_bytes

    def _resident_leaves_no_prompt_room(self, estimate: object, ceiling: int) -> bool:
        """Whether a resident load would sit above the prompt admission line.

        The scheduler admits prompts against ceiling x tier headroom, so a
        resident load between that line and the ceiling cannot serve a
        prompt. The checkpoint (the resident estimate without its 5% margin)
        stands in for the footprint, so a load that can still serve stays
        resident.
        """
        enforcer = getattr(self, "_process_memory_enforcer", None)
        headroom = getattr(enforcer, "_prefill_headroom_safety", None)
        if not isinstance(headroom, (int, float)) or not 0 < headroom < 1:
            return False
        if ceiling <= 0 or not getattr(estimate, "supported", False):
            return False
        line = int(ceiling * headroom)
        footprint = int(estimate.resident_bytes / 1.05)
        return footprint > line >= estimate.mmap_bytes

    def moe_offload_fit(
        self, entry: EngineEntry, settings: object | None, ceiling: int
    ) -> dict:
        """Largest expert residency percent that leaves prompt room.

        The budget is the scheduler's prompt line, (ceiling - hot cache) x
        tier headroom, less other loaded models and
        ``_MOE_OFFLOAD_PROMPT_RESERVE``. ``status`` is ``unknown`` (no line),
        ``resident`` (no offload needed), ``fit`` or ``no_fit``.
        """
        result = {
            "status": "unknown",
            "max_percent": None,
            "bytes": 0,
            "reserve_bytes": _MOE_OFFLOAD_PROMPT_RESERVE,
        }
        enforcer = getattr(self, "_process_memory_enforcer", None)
        headroom = getattr(enforcer, "_prefill_headroom_safety", None)
        if not isinstance(headroom, (int, float)) or not 0 < headroom <= 1:
            return result
        if ceiling <= 0 or self._distributed_deployment_for_entry(entry) is not None:
            return result
        if self.external_engine_id(entry.model_id, settings):
            return result
        # Prompts are admitted under min(headroom, hard watermark).
        ratio = min(headroom, getattr(enforcer, "_hard_threshold", headroom))
        hot_cache = int(getattr(self._scheduler_config, "hot_cache_max_size", 0) or 0)
        others = self._tracked_model_memory() - entry.reserved_load_memory
        if entry.engine is not None:
            others -= self._entry_resident_size(entry)
        others = max(0, others)
        budget = (
            int((ceiling - hot_cache) * ratio) - others - _MOE_OFFLOAD_PROMPT_RESERVE
        )
        # A loaded entry's runtime size already includes its offload, so start
        # from the checkpoint like a fresh load does.
        base = entry.estimated_size
        if entry.text_only_size and entry.engine_type == "batched":
            base = entry.text_only_size

        def probe(percent: int | None, table_on_ssd: bool = False) -> object:
            p = copy.copy(settings) if settings is not None else ModelSettings()
            p.moe_expert_offload_enabled = percent is not None
            if percent is not None:
                p.moe_expert_offload_resident_fraction = percent / 100
            if table_on_ssd:
                p.qwen4_ple_ssd_offload = True
                p.deepseek_v41_engram_ssd_offload = True
            return p

        def table_forced(p: object) -> bool:
            """Whether the load would move a PLE or Engram table to mmap itself."""
            _, ple, _ = self._qwen4_ple_offload_status(entry, p, log_decision=False)
            _, engram, _ = self._deepseek_v41_engram_offload_status(
                entry, p, log_decision=False
            )
            return (ple and not getattr(p, "qwen4_ple_ssd_offload", False)) or (
                engram and not getattr(p, "deepseek_v41_engram_ssd_offload", False)
            )

        def fit_size(p: object, allow_forced: bool = False) -> int | None:
            size = self._entry_runtime_resident_size(
                entry, p, base_size=base, log_decision=False
            )
            if size > budget or (not allow_forced and table_forced(p)):
                return None
            return size

        def largest(fits) -> tuple[int, int] | None:
            best = None
            lo, hi = 0, len(_MOE_OFFLOAD_PERCENTS)
            while lo < hi:
                mid = (lo + hi) // 2
                fitted = fits(_MOE_OFFLOAD_PERCENTS[mid])
                if fitted is None:
                    hi = mid
                else:
                    best, lo = (_MOE_OFFLOAD_PERCENTS[mid], fitted), mid + 1
            return best

        if fit_size(probe(None)) is not None:
            result["status"] = "resident"
            return result
        # Sizes grow with the percent until a table is forced to mmap, then
        # drop and grow again. Prefer the table where the settings put it;
        # else take the largest percent the forced mmap fits.
        best = largest(lambda pc: fit_size(probe(pc)))
        model_type = (entry.config_model_type or "").replace("-", "_").lower()
        if best is None and (
            is_qwen4_exp_model_type(model_type) or model_type == "deepseek_v41"
        ):
            mmap = largest(lambda pc: fit_size(probe(pc, True), allow_forced=True))
            if mmap is not None and table_forced(probe(mmap[0])):
                best = mmap
        if best is None:
            result["status"] = "no_fit"
        else:
            result["status"] = "fit"
            result["max_percent"], result["bytes"] = best
        return result

    def _log_offload_decision_once(
        self,
        model_id: str,
        kind: str,
        forced: bool,
        message: str,
        *args: object,
    ) -> None:
        """Log a forced offload only when its state changes for this model.

        The admin model list and the runtime signature resolve it on every poll
        and request.
        """

        state = getattr(self, "_offload_warn_state", None)
        if state is None:
            # Pools built via __new__ (tests, single-purpose embedders) never
            # ran __init__; keep dedup working without requiring it.
            state = {}
            self._offload_warn_state = state
        key = (model_id, kind)
        if state.get(key) == forced:
            return
        state[key] = forced
        if forced:
            logger.warning(message, *args)

    def _resolve_residency_offload_decision(
        self,
        entry: EngineEntry,
        settings: object | None,
        estimate: object,
        *,
        ceiling: int | None,
        setting_name: str,
        forced_msg: str,
        log_decision: bool,
    ) -> tuple[bool, bool, object | None]:
        if ceiling is None:
            ceiling = self._residency_ceiling()
            if ceiling <= 0:
                ceiling = self._fallback_admission_ceiling()
            if ceiling <= 0:
                ceiling = self._current_ceiling()
        forced = estimate.force_ssd_offload(
            ceiling
        ) or self._resident_leaves_no_prompt_room(estimate, ceiling)
        if log_decision:
            self._log_offload_decision_once(
                entry.model_id,
                setting_name,
                forced,
                forced_msg,
                entry.model_id,
                estimate.resident_bytes / 1e9,
                ceiling / 1e9,
                estimate.mmap_bytes / 1e9,
            )
        requested = bool(settings is not None and getattr(settings, setting_name, False))
        return requested or forced, forced, estimate if estimate.supported else None

    @staticmethod
    def _entry_residency_cache(entry: EngineEntry) -> _EntryResidencyCache:
        cache = getattr(entry, "_residency_cache", None)
        if cache is None:
            cache = _EntryResidencyCache()
            entry._residency_cache = cache
        return cache

    @classmethod
    def _cached_qwen4_residency_estimate(
        cls, entry: EngineEntry
    ) -> Qwen4ExpResidencyEstimate:
        cache = cls._entry_residency_cache(entry)
        if cache.qwen4_estimate is None:
            from .patches.mlx_vlm_qwen4_exp_compat.residency import (
                qwen4_exp_residency_estimate,
            )

            cache.qwen4_estimate = qwen4_exp_residency_estimate(entry.model_path)
        return cache.qwen4_estimate

    @classmethod
    def _cached_deepseek_v41_residency_estimate(
        cls, entry: EngineEntry
    ) -> EngramResidencyEstimate:
        cache = cls._entry_residency_cache(entry)
        if cache.deepseek_v41_estimate is None:
            from .patches.deepseek_v41.residency import (
                deepseek_v41_residency_estimate,
            )

            cache.deepseek_v41_estimate = deepseek_v41_residency_estimate(
                entry.model_path
            )
        return cache.deepseek_v41_estimate

    @classmethod
    def _cached_moe_offload_admission_bytes(
        cls,
        entry: EngineEntry,
        full_size: int,
        fraction: float,
        *,
        mtp_resident: bool = False,
    ) -> int:
        from .patches import moe_expert_offload as moe_offload_mod

        if (
            moe_offload_mod.estimate_offload_admission_bytes
            is not moe_offload_mod._estimate_offload_admission_bytes_default
        ):
            return moe_offload_mod.estimate_offload_admission_bytes(
                entry.model_path,
                full_size,
                fraction,
                mtp_resident=mtp_resident,
            )
        cache = cls._entry_residency_cache(entry)
        key = bool(mtp_resident)
        summary = cache.moe_offload_summaries.get(key)
        if summary is None:
            summary = moe_offload_mod.summarize_offload_admission(
                entry.model_path,
                mtp_resident=key,
            )
            cache.moe_offload_summaries[key] = summary
        return summary.admission_bytes(full_size, fraction)

    @classmethod
    def _cached_deepseek_v41_expert_savings(
        cls,
        entry: EngineEntry,
        fraction: float,
        *,
        mtp_resident: bool = False,
    ) -> int:
        from .patches.deepseek_v41 import moe_offload as v41_moe_mod

        if (
            v41_moe_mod.estimate_expert_savings
            is not v41_moe_mod._estimate_expert_savings_default
        ):
            return int(
                v41_moe_mod.estimate_expert_savings(
                    entry.model_path,
                    fraction,
                    mtp_resident=mtp_resident,
                )
            )
        cache = cls._entry_residency_cache(entry)
        if cache.deepseek_v41_savings_summary is None:
            cache.deepseek_v41_savings_summary = v41_moe_mod.summarize_expert_savings(
                entry.model_path
            )
        return cache.deepseek_v41_savings_summary.savings(
            fraction, mtp_resident=mtp_resident
        )

    @classmethod
    def _cached_bundled_dflash_draft(cls, entry: EngineEntry) -> str | None:
        cache = cls._entry_residency_cache(entry)
        if not cache.bundled_dflash_loaded:
            draft = _lazy_import("bundled_dflash_draft")(entry.model_path)
            cache.bundled_dflash = str(draft) if draft is not None else None
            cache.bundled_dflash_loaded = True
        return cache.bundled_dflash

    @classmethod
    def _entry_dflash_draft_for(
        cls, entry: EngineEntry, runtime_settings: object | None
    ) -> str | None:
        if runtime_settings is None or not getattr(
            runtime_settings, "dflash_enabled", False
        ):
            return None
        configured = getattr(runtime_settings, "dflash_draft_model", None)
        if configured and configured.startswith("~"):
            configured = str(Path(configured).expanduser())
        return configured or cls._cached_bundled_dflash_draft(entry)

    def _qwen4_ple_offload_status(
        self,
        entry: EngineEntry,
        settings: object | None,
        *,
        ceiling: int | None = None,
        log_decision: bool = True,
    ) -> tuple[bool, bool, object | None]:
        """Resolve requested/forced Qwen4 PLE mmap mode for this process."""

        if not is_qwen4_exp_model_type(entry.config_model_type):
            return False, False, None
        try:
            estimate = self._cached_qwen4_residency_estimate(entry)
            if getattr(settings, "moe_expert_offload_enabled", False):
                fraction = settings.moe_expert_offload_resident_fraction
                # Price expert residency before deciding whether PLE must use SSD.
                # The entry projection consumes these adjusted estimates once.
                saved = (
                    estimate.checkpoint_bytes
                    - self._cached_moe_offload_admission_bytes(
                        entry,
                        estimate.checkpoint_bytes,
                        fraction,
                        # A resident native MTP head is not discounted as offloaded.
                        mtp_resident=bool(getattr(settings, "mtp_enabled", False)),
                    )
                )
                # PLE estimates include a 5% allowance on checkpoint bytes;
                # offloaded expert bytes must release the same allowance.
                saved = int(saved * 1.05)
                estimate = replace(
                    estimate,
                    resident_bytes=max(0, estimate.resident_bytes - saved),
                    mmap_bytes=max(0, estimate.mmap_bytes - saved),
                )
        except (OSError, TypeError, ValueError):
            logger.debug(
                "Could not inspect Qwen4-Exp PLE residency for %s",
                entry.model_id,
                exc_info=True,
            )
            return False, False, None
        # Normal residency calls use the stable ceiling so a post-unload
        # vm_stat dip cannot pin the new engine to SSD. Pre-load admission may
        # pass its earlier live ceiling explicitly when only mmap fits.
        return self._resolve_residency_offload_decision(
            entry,
            settings,
            estimate,
            ceiling=ceiling,
            setting_name="qwen4_ple_ssd_offload",
            forced_msg=(
                "Qwen4-Exp PLE forced to SSD for %s: resident %.1fGB leaves no "
                "room to serve prompts under the %.1fGB memory ceiling (mmap "
                "needs %.1fGB). Decode will be roughly 2.5x slower than a "
                "resident load."
            ),
            log_decision=log_decision,
        )

    def _effective_qwen4_model_settings(
        self,
        entry: EngineEntry,
        settings: object | None,
        *,
        ceiling: int | None = None,
    ) -> object | None:
        """Apply a forced mmap decision without mutating persisted settings."""

        enabled, forced, _ = self._qwen4_ple_offload_status(
            entry,
            settings,
            ceiling=ceiling,
        )
        if not enabled or not forced or settings is None:
            return settings
        effective = copy.copy(settings)
        setattr(effective, "qwen4_ple_ssd_offload", True)
        return effective

    def _deepseek_v41_engram_offload_status(
        self,
        entry: EngineEntry,
        settings: object | None,
        *,
        ceiling: int | None = None,
        log_decision: bool = True,
    ) -> tuple[bool, bool, object | None]:
        """Resolve requested/forced DeepSeek V4.1 Engram mmap mode for this process."""

        model_type = (entry.config_model_type or "").replace("-", "_").lower()
        if model_type != "deepseek_v41":
            return False, False, None
        try:
            estimate = self._cached_deepseek_v41_residency_estimate(entry)
            if not estimate.supported:
                return False, False, None
            if getattr(settings, "moe_expert_offload_enabled", False):
                saved = self._cached_deepseek_v41_expert_savings(
                    entry,
                    settings.moe_expert_offload_resident_fraction,
                    mtp_resident=bool(getattr(settings, "mtp_enabled", False)),
                )
                estimate = replace(
                    estimate,
                    resident_bytes=max(0, estimate.resident_bytes - int(saved * 1.05)),
                    mmap_bytes=max(0, estimate.mmap_bytes - int(saved * 1.05)),
                )
        except (KeyError, OSError, TypeError, ValueError):
            logger.debug(
                "Could not inspect DeepSeek V4.1 Engram residency for %s",
                entry.model_id,
                exc_info=True,
            )
            return False, False, None
        return self._resolve_residency_offload_decision(
            entry,
            settings,
            estimate,
            ceiling=ceiling,
            setting_name="deepseek_v41_engram_ssd_offload",
            forced_msg=(
                "DeepSeek V4.1 Engram forced to SSD for %s: resident %.1fGB "
                "leaves no room to serve prompts under the %.1fGB memory "
                "ceiling (mmap needs %.1fGB)."
            ),
            log_decision=log_decision,
        )

    def _effective_deepseek_v41_model_settings(
        self,
        entry: EngineEntry,
        settings: object | None,
        *,
        ceiling: int | None = None,
    ) -> object | None:
        """Apply a forced mmap decision without mutating persisted settings."""

        enabled, forced, _ = self._deepseek_v41_engram_offload_status(
            entry,
            settings,
            ceiling=ceiling,
        )
        if not enabled or not forced:
            return settings
        if settings is None:
            from .model_settings import ModelSettings

            settings = ModelSettings()
        effective = copy.copy(settings)
        effective.deepseek_v41_engram_ssd_offload = True
        return effective

    @property
    def current_model_memory(self) -> int:
        """Current memory used by loaded models in bytes."""
        return self._current_model_memory

    @property
    def reserved_load_memory(self) -> int:
        """Current memory reserved by in-flight model loads in bytes."""
        return self._reserved_load_memory

    def _tracked_model_memory(self) -> int:
        return self._current_model_memory + self._reserved_load_memory

    def _reserve_load_memory_locked(self, entry: EngineEntry, size: int) -> None:
        reserved = max(0, int(size))
        delta = reserved - entry.reserved_load_memory
        entry.reserved_load_memory = reserved
        self._reserved_load_memory = max(0, self._reserved_load_memory + delta)

    def _release_load_reservation_locked(self, entry: EngineEntry) -> int:
        released = entry.reserved_load_memory
        if released > 0:
            entry.reserved_load_memory = 0
            self._reserved_load_memory = max(0, self._reserved_load_memory - released)
        return released

    def _begin_loading_locked(
        self, entry: EngineEntry, reserved_bytes: int
    ) -> asyncio.Event:
        entry.is_loading = True
        entry.loading_started_at = time.monotonic()
        entry.abort_loading = False
        event = asyncio.Event()
        entry.load_done_event = event
        self._reserve_load_memory_locked(entry, reserved_bytes)
        return event

    def _finish_loading_locked(
        self,
        entry: EngineEntry,
        *,
        load_completed: bool,
        load_event: asyncio.Event | None,
    ) -> None:
        self._release_load_reservation_locked(entry)
        entry.is_loading = False
        entry.loading_started_at = None
        entry.abort_loading = False
        if not load_completed:
            entry.runtime_estimated_size = None
            entry.runtime_settle_size = None
        if load_event is not None:
            if entry.load_done_event is load_event:
                entry.load_done_event = None
            load_event.set()

    def configure_hot_cache_budget(self) -> None:
        """Ensure loaded schedulers share one process-wide hot cache budget."""
        hot_max = int(getattr(self._scheduler_config, "hot_cache_max_size", 0) or 0)
        if hot_max <= 0:
            self._scheduler_config.hot_cache_budget = None
            return

        current = getattr(self._scheduler_config, "hot_cache_budget", None)
        if current is not None and getattr(current, "max_bytes", None) == hot_max:
            return

        from .cache.paged_ssd_cache import SharedHotCacheBudget

        self._scheduler_config.hot_cache_budget = SharedHotCacheBudget(hot_max)

    def _current_ceiling(self) -> int:
        """Resolve the current memory ceiling via the enforcer callback.

        Returns 0 when no callback is wired up (treated by callers as
        "no limit").
        """
        cb = self._get_final_ceiling
        if cb is None:
            return 0
        try:
            return int(cb())
        except Exception:  # noqa: BLE001
            return 0

    def _fallback_admission_ceiling(self) -> int:
        """Best-effort admission ceiling used when `_current_ceiling()` is 0.

        Wired to `enforcer.get_admission_ceiling`, which keeps returning
        the static ceiling while the memory guard is disabled so a model
        swap still evicts LRU models instead of overcommitting physical
        memory (#2290). Returns 0 when no callback is wired up (standalone
        pools admit unconditionally).
        """
        cb = self._get_admission_ceiling
        if cb is None:
            return 0
        try:
            return int(cb())
        except Exception:  # noqa: BLE001
            return 0

    def _residency_ceiling(self) -> int:
        """Stable ceiling for the resident-vs-mmap call (#PLE residency).

        Wired to `enforcer.get_residency_ceiling`, which drops the vm_stat
        component so a model swap does not push a table that fits onto SSD.
        Returns 0 when no callback is wired up; callers fall back to the
        admission ceiling.
        """
        cb = self._get_residency_ceiling
        if cb is None:
            return 0
        try:
            return int(cb())
        except Exception:  # noqa: BLE001
            return 0

    def _admission_soft_target(self) -> int:
        """Soft watermark that pre-load eviction targets (#2319).

        Wired to `enforcer.get_admission_soft_target`. Eviction of idle
        LRU models starts once the projected total exceeds this, so an
        old model is unloaded *before* the new weights allocate instead
        of after the first request's prefill guard fires. Returns 0 when
        no callback is wired up (callers fall back to the ceiling).
        """
        cb = self._get_admission_soft_target
        if cb is None:
            return 0
        try:
            return int(cb())
        except Exception:  # noqa: BLE001
            return 0

    def _dynamic_ceiling_binds(self) -> bool:
        """Whether the free-memory-derived ceiling is the binding component."""
        enforcer = getattr(self, "_process_memory_enforcer", None)
        getter = getattr(enforcer, "get_ceiling_breakdown", None)
        if not callable(getter):
            return False
        if getattr(enforcer, "memory_guard_tier", "") == "custom":
            return False
        try:
            breakdown = getter()
            dynamic = int(breakdown["dynamic"])
            others = [
                int(breakdown[k]) for k in ("static", "metal_cap") if breakdown[k] > 0
            ]
        except Exception:  # noqa: BLE001
            return False
        return 0 < dynamic < min(others, default=dynamic + 1)

    def _ceiling_binding_and_advice(
        self, *, ceiling: int, current: int, tail: str
    ) -> tuple[str | None, str | None]:
        """Name the ceiling that refused this load and the knob that moves it.

        A load refusal used to say "free system memory or lower
        memory_guard_tier" with no breakdown, which is the wrong knob twice
        over: the tier ladder runs safe → balanced → aggressive, so lowering
        it shrinks the ceiling further, and on a dynamic-bound machine the
        static / metal caps the user is likely to be shown elsewhere have
        room to spare. Reuses the scheduler's advice ladder so both
        rejection paths name the same constraint.

        Returns ``(None, None)`` when the enforcer is not wired up or its
        breakdown is unreadable; callers fall back to the generic advice.
        """
        enforcer = self._process_memory_enforcer
        getter = (
            getattr(enforcer, "get_ceiling_breakdown", None)
            if enforcer is not None
            else None
        )
        if not callable(getter):
            return None, None
        try:
            breakdown = getter()
            static = int(breakdown["static"])
            dynamic = int(breakdown["dynamic"])
            metal_cap = int(breakdown["metal_cap"])
            raw_getter = getattr(enforcer, "_get_effective_metal_cap_bytes", None)
            metal_cap_raw = int(raw_getter()) if callable(raw_getter) else 0
        except Exception:  # noqa: BLE001
            return None, None
        if max(static, dynamic, metal_cap) <= 0:
            return None, None
        return describe_ceiling_binding(
            static=static,
            dynamic=dynamic,
            metal_cap=metal_cap,
            tier=str(getattr(enforcer, "memory_guard_tier", "") or ""),
            current=current,
            fmt=format_size,
            tail=tail,
            metal_cap_raw=metal_cap_raw,
        )

    def _wake_process_memory_enforcer(self, *, active: bool = False) -> None:
        enforcer = self._process_memory_enforcer
        wake = getattr(enforcer, "wake", None) if enforcer is not None else None
        if callable(wake):
            wake(active=active)

    @staticmethod
    def _canonical_signature_value(value: object) -> str:
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, sort_keys=True, separators=(",", ":"))
        return repr(value)

    def _engine_runtime_signature(
        self,
        model_id: str,
        runtime_settings: object | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        settings = runtime_settings
        if settings is None and self._settings_manager is not None:
            get_settings = getattr(self._settings_manager, "get_settings", None)
            if callable(get_settings):
                settings = get_settings(model_id)
        if settings is None:
            return None

        to_dict = getattr(settings, "to_dict", None)
        data = to_dict() if callable(to_dict) else {}
        entry = self._entries.get(model_id)
        is_diffusion = bool(entry and self._entry_is_diffusion_model(entry))

        def has_value(key: str) -> bool:
            value = data.get(key)
            return value is not None and value != ""

        def normalized_index_cache_freq() -> int | None:
            value = data.get("index_cache_freq")
            try:
                freq = int(value) if value is not None else None
            except (TypeError, ValueError):
                return None
            return freq if freq is not None and freq >= 2 else None

        signature: list[tuple[str, str]] = []

        def add(key: str, value: object) -> None:
            signature.append((key, self._canonical_signature_value(value)))

        # Security/load gates.
        add("trust_remote_code", bool(data.get("trust_remote_code", False)))
        add("external_engine", data.get("external_engine") or None)
        add("index_cache_freq", normalized_index_cache_freq())
        add("skip_vision_encoder", bool(data.get("skip_vision_encoder", False)))
        # Embedding audio tower residency is decided at load. The audio length
        # only matters while the tower is loaded.
        audio_active = bool(data.get("embedding_audio_enabled", False))
        add("embedding_audio_enabled", audio_active)
        if audio_active:
            add("embedding_audio_max_seconds", data.get("embedding_audio_max_seconds"))

        # Load-time model variants. Dependent fields only matter when their
        # feature is active; stale draft paths or tuning defaults must not
        # force a reload when the corresponding feature is disabled.
        mtp_active = bool(data.get("mtp_enabled", False))
        add("mtp_enabled", mtp_active)
        # Draft depth is read once at engine construction; it must be in the
        # signature while Lightning MTP is active so a change reloads the
        # engine, but a stale value must not force one when MTP is off.
        if mtp_active:
            add("mtp_adaptive_max_depth", data.get("mtp_adaptive_max_depth"))
            add("mtp_fixed_depth", data.get("mtp_fixed_depth"))
        add(
            "activation_fp16_enabled",
            bool(data.get("activation_fp16_enabled", False)),
        )
        if entry is not None:
            qwen4_offload, _, _ = self._qwen4_ple_offload_status(entry, settings)
            add("qwen4_ple_ssd_offload", qwen4_offload)
            v41_offload, _, _ = self._deepseek_v41_engram_offload_status(
                entry, settings
            )
            add("deepseek_v41_engram_ssd_offload", v41_offload)
            if entry.config_model_type == "hy_v4_flash":
                add(
                    "hy4_engram_ssd_offload",
                    bool(data.get("hy4_engram_ssd_offload", False)),
                )
            add(
                "deepseek_v41_ced_prefill_enabled",
                ced_prefill_on(settings),
            )
            factor = _lazy_import('yarn_factor')(
                entry.config_model_type,
                entry.model_context_length,
                data.get("max_context_window"),
            )
            if factor is not None:
                add("yarn_factor", factor)

        turboquant_active = bool(data.get("turboquant_kv_enabled", False))
        add("turboquant_kv_enabled", turboquant_active)
        if turboquant_active:
            add("turboquant_kv_scheme", data.get("turboquant_kv_scheme", "turboquant"))
            add("turboquant_kv_bits", data.get("turboquant_kv_bits", 4))
            add("turboquant_skip_last", data.get("turboquant_skip_last", True))

        # The oQ A8 patch replaces MLP.__call__ process-wide, registers
        # process-wide projection backends, and caches a prepared plan and
        # metadata on every module it classifies. None of that can be undone
        # in place, so a change here has to land on a fresh engine.
        # Without INT8 tensor units here, A8 only reaches a Prefill Accelerator
        # Mac's layers, which follow it without reloading this model. DeepSeek
        # V4.1 tensor-parallel ranks load A8 by their own hardware, so it reloads.
        deployment = (
            self._distributed_deployment_for_entry(entry) if entry is not None else None
        )
        rank_a8 = (
            deployment is not None
            and deployment.tensor_parallel_size > 1
            and entry.config_model_type == "deepseek_v41"
        )
        oq_a8_active = a8_prefill_on(data) and (quant_fast.oq_a8_available() or rank_a8)
        add("a8_prefill_enabled", oq_a8_active)
        if oq_a8_active:
            add("a8_prefill_min_tokens", data.get("a8_prefill_min_tokens", 128))

        ane_active = bool(data.get("qwen35_ane_prefill_enabled", False))
        model_type = entry.config_model_type if entry else None
        backend = ane_prefill_backend(model_type)
        add("qwen35_ane_prefill_enabled", ane_active)
        # These reject SpecPrefill at load, so a draft cannot be added in place.
        if deployment is not None or (ane_active and backend == "k2"):
            add("specprefill", specprefill_draft(data))
        if ane_active:
            add("ane_prefill_backend", backend)
            add(
                "qwen35_ane_prefill_sequence_length",
                data.get("qwen35_ane_prefill_sequence_length", 2048),
            )
            add(
                "qwen35_ane_prefill_fraction",
                ane_prefill_fraction(
                    data.get("qwen35_ane_prefill_fraction"),
                    model_type,
                ),
            )
            if backend == "k2":
                add(
                    "qwen35_ane_prefill_shared_fraction",
                    data.get("qwen35_ane_prefill_shared_fraction", 1.0),
                )
        if ane_active and backend != "k2":
            add(
                "qwen35_ane_prefill_tail_padding_min_tokens",
                data.get("qwen35_ane_prefill_tail_padding_min_tokens", 0),
            )
            add(
                "qwen35_ane_prefill_fused_down",
                data.get("qwen35_ane_prefill_fused_down", False),
            )
            add("qwen35_ane_prefill_max_layers", data.get("qwen35_ane_prefill_max_layers", 64))
            add("qwen35_ane_prefill_dual_ane", data.get("qwen35_ane_prefill_dual_ane", True))
            causal_active = bool(data.get("qwen35_ane_prefill_causal_pipeline", False))
            if causal_active:
                add("qwen35_ane_prefill_causal_pipeline", True)
                if data.get("qwen35_ane_prefill_attn_mlp_fraction") is not None:
                    add(
                        "qwen35_ane_prefill_attn_mlp_fraction",
                        data.get("qwen35_ane_prefill_attn_mlp_fraction"),
                    )
                add(
                    "qwen35_ane_prefill_attn_q_gate",
                    bool(data.get("qwen35_ane_prefill_attn_q_gate", False)),
                )
            add("qwen35_ane_prefill_gdn", data.get("qwen35_ane_prefill_gdn", True))
            if data.get("qwen35_ane_prefill_gdn", True):
                add(
                    "qwen35_ane_prefill_gdn_fraction",
                    data.get("qwen35_ane_prefill_gdn_fraction", 0.50),
                )
                add(
                    "qwen35_ane_prefill_gdn_max_layers",
                    data.get("qwen35_ane_prefill_gdn_max_layers", 48),
                )
            cpu_active = bool(data.get("qwen35_ane_prefill_cpu_enabled", False))
            add("qwen35_ane_prefill_cpu_enabled", cpu_active)
            if cpu_active:
                add(
                    "qwen35_ane_prefill_cpu_fraction",
                    data.get("qwen35_ane_prefill_cpu_fraction", 0.135),
                )
                add(
                    "qwen35_ane_prefill_cpu_down_fraction",
                    data.get("qwen35_ane_prefill_cpu_down_fraction", 0.0),
                )
                add(
                    "qwen35_ane_prefill_cpu_gdn_fraction",
                    data.get("qwen35_ane_prefill_cpu_gdn_fraction", 0.0),
                )
                add(
                    "qwen35_ane_prefill_cpu_threads",
                    data.get("qwen35_ane_prefill_cpu_threads", 8),
                )
                add(
                    "qwen35_ane_prefill_cpu_shared_resource",
                    data.get("qwen35_ane_prefill_cpu_shared_resource", True),
                )

        moe_offload_active = bool(data.get("moe_expert_offload_enabled", False))
        add("moe_expert_offload_enabled", moe_offload_active)
        if moe_offload_active:
            add(
                "moe_expert_offload_resident_fraction",
                data.get("moe_expert_offload_resident_fraction", 0.25),
            )

        dflash_enabled = bool(data.get("dflash_enabled", False)) and not is_diffusion
        dflash_draft = data.get("dflash_draft_model")
        if dflash_enabled and not dflash_draft and entry is not None:
            dflash_draft = self._cached_bundled_dflash_draft(entry)
        dflash_active = dflash_enabled and bool(dflash_draft)
        add("dflash_enabled", dflash_active)
        if dflash_active:
            add("dflash_draft_model", dflash_draft)
            add("dflash_draft_quant_enabled", dflash_draft_quant_on(data))
            if dflash_draft_quant_on(data):
                add(
                    "dflash_draft_quant_weight_bits",
                    data.get("dflash_draft_quant_weight_bits", 4),
                )
                add(
                    "dflash_draft_quant_group_size",
                    data.get("dflash_draft_quant_group_size", 64),
                )
            add("dflash_draft_window_size", data.get("dflash_draft_window_size"))
            add("dflash_block_size", data.get("dflash_block_size"))
            add("dflash_verify_mode", data.get("dflash_verify_mode"))

        vlm_mtp_active = bool(data.get("vlm_mtp_enabled", False)) and has_value(
            "vlm_mtp_draft_model"
        )
        add("vlm_mtp_enabled", vlm_mtp_active)
        if vlm_mtp_active:
            add("vlm_mtp_draft_model", data.get("vlm_mtp_draft_model"))
            add("vlm_mtp_draft_block_size", data.get("vlm_mtp_draft_block_size"))

        if not self._supports_shared_lora(entry):
            add("lora_adapter", data.get("lora_adapter") or None)

        loopcd_active = bool(data.get("loopcd_enabled", False))
        add("loopcd_enabled", loopcd_active)
        if loopcd_active:
            add("loopcd_skip_thinking", data.get("loopcd_skip_thinking", False))

        return tuple(signature)

    def _wanted_specprefill_draft(
        self, entry: EngineEntry, runtime_settings: object | None
    ) -> str | None:
        """Return the draft these settings need on the loaded engine."""
        if (
            not hasattr(entry.engine, "specprefill_draft_path")
            or isinstance(entry.engine, _lazy_import('TransformersLLMEngine'))
            or self._entry_is_diffusion_model(entry)
        ):
            return None
        settings = runtime_settings
        if settings is None and self._settings_manager is not None:
            settings = self._settings_manager.get_settings(entry.model_id)
        draft = specprefill_draft(settings)
        return None if draft == entry.engine.specprefill_failed_draft else draft

    def _supports_shared_lora(self, entry: EngineEntry | None) -> bool:
        """True when ``entry`` can share one loaded engine across LoRA adapters."""
        if entry is None:
            return False
        return (
            entry.engine_type in ("batched", "vlm")
            and not self._entry_is_diffusion_model(entry)
            and not entry.realtime_voice
            and self._distributed_deployment_for_entry(entry) is None
        )

    def _lora_adapter_set(
        self, model_id: str, runtime_settings: object | None = None
    ) -> tuple[str, ...]:
        """Collect base + exposed-profile LoRA adapter paths for ``model_id``."""
        paths: list[str] = []

        def _add(candidate: object) -> None:
            if isinstance(candidate, str):
                cleaned = candidate.strip()
                if cleaned and cleaned not in paths:
                    paths.append(cleaned)

        _add(getattr(runtime_settings, "lora_adapter", None))
        sm = self._settings_manager
        if sm is not None:
            get_settings = getattr(sm, "get_settings", None)
            if callable(get_settings):
                _add(getattr(get_settings(model_id), "lora_adapter", None))
            list_profiles = getattr(sm, "list_profiles", None)
            if callable(list_profiles):
                for profile in list_profiles(model_id) or ():
                    if isinstance(profile, dict) and (
                        profile.get("expose_as_model") or profile.get("exposed")
                    ):
                        prof_settings = profile.get("settings")
                        if isinstance(prof_settings, dict):
                            _add(prof_settings.get("lora_adapter"))
        return tuple(paths)

    def _map_profile_load_failures(
        self, model_id: str, raw_failures: dict[str, str]
    ) -> dict[str, str]:
        """Map adapter-path load failures to exposed profile names (or path fallback)."""
        if not raw_failures:
            return {}
        mapped: dict[str, str] = {}
        matched_paths: set[str] = set()
        sm = self._settings_manager
        if sm is not None and hasattr(sm, "list_profiles"):
            for profile in sm.list_profiles(model_id) or ():
                if not isinstance(profile, dict) or not (
                    profile.get("expose_as_model") or profile.get("exposed")
                ):
                    continue
                prof_settings = profile.get("settings")
                if not isinstance(prof_settings, dict):
                    continue
                path = prof_settings.get("lora_adapter")
                if isinstance(path, str) and path in raw_failures:
                    key = str(profile.get("name") or profile.get("id") or path)
                    mapped[key] = raw_failures[path]
                    matched_paths.add(path)
        for path, err in raw_failures.items():
            if path not in matched_paths:
                mapped[path] = err
        return mapped

    async def _sync_shared_adapters(
        self,
        entry: EngineEntry | None,
        model_id: str,
        runtime_settings: object | None = None,
    ) -> None:
        """Sync exposed LoRA adapters on an already-loaded shared engine."""
        if (
            entry is None
            or entry.engine is None
            or not self._supports_shared_lora(entry)
        ):
            return
        engine = entry.engine
        sync_adapters = getattr(engine, "sync_lora_adapters", None)
        if not callable(sync_adapters):
            return
        desired = self._lora_adapter_set(model_id, runtime_settings)
        if desired == entry._synced_lora_adapters:
            return
        sync_result = sync_adapters(desired)
        if not inspect.isawaitable(sync_result):
            return
        failures = await sync_result
        entry.profile_load_failures = self._map_profile_load_failures(
            model_id, failures
        )
        switch = getattr(engine, "adapter_switch", None)
        loaded = getattr(switch, "loaded_paths", None) if switch is not None else None
        if isinstance(loaded, (tuple, list, set, frozenset)):
            wanted = {str(Path(path).expanduser()) for path in desired}
            retained = {str(Path(path).expanduser()) for path in loaded} - wanted
            if retained:
                # An active request still pins an adapter that is no longer
                # desired; retry on the next sync once the batch drains.
                entry._synced_lora_adapters = None
                return
        entry._synced_lora_adapters = desired

    async def sync_model_lora_adapters(self, model_id: str) -> dict[str, str]:
        """Force re-sync of exposed LoRA adapters for ``model_id`` if loaded."""
        entry = self._entries.get(model_id)
        if entry is None or entry.engine is None:
            return {}
        entry._synced_lora_adapters = None
        await self._sync_shared_adapters(entry, model_id)
        return dict(entry.profile_load_failures)

    async def _attach_specprefill_draft(self, entry: EngineEntry, draft: str) -> None:
        engine = entry.engine
        task = asyncio.get_running_loop().run_in_executor(
            get_mlx_executor(), _lazy_import('attach_specprefill_draft'), engine, draft
        )
        # A cancelled request still waits, so that no other load overlaps this one.
        cancelled = False
        entry.in_use += 1
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
        finally:
            entry.in_use -= 1
        if cancelled:
            raise asyncio.CancelledError
        if entry.engine is not engine:
            raise ModelBusyError(entry.model_id, "load a SpecPrefill draft")

    @property
    def model_count(self) -> int:
        """Total number of discovered models."""
        return len(self._entries)

    @property
    def loaded_model_count(self) -> int:
        """Number of currently loaded models."""
        return sum(1 for e in self._entries.values() if e.engine is not None)

    async def apply_embedding_batch_size(self, batch_size: int) -> None:
        """Apply embedding batch size to future and currently loaded embedding engines."""
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("embedding batch size must be > 0")

        async with self._lock:
            self._scheduler_config.embedding_batch_size = batch_size
            for entry in list(self._entries.values()):
                engine = entry.engine if entry is not None else None
                if isinstance(engine, _lazy_import('EmbeddingEngine')):
                    engine._batch_size = batch_size

    async def apply_max_concurrent_requests(self, value: int) -> None:
        """Apply max concurrent requests to future and currently loaded engines.

        Sets both the admission cap and the decode batch cap. Lowering the value
        stops new rows only; rows that are decoding finish normally.
        """
        value = int(value)
        if value <= 0:
            raise ValueError("max concurrent requests must be > 0")

        async with self._lock:
            _set_concurrency_limits(self._scheduler_config, value)
            for entry in list(self._entries.values()):
                engine = entry.engine if entry is not None else None
                # Cluster ranks build their schedulers from the deployment.
                if engine is None or getattr(
                    engine, "_prefill_memory_guard_managed_externally", False
                ):
                    continue
                config = getattr(engine, "_scheduler_config", None)
                if config is not None:
                    _set_concurrency_limits(config, value)
                core = getattr(getattr(engine, "_engine", None), "engine", None)
                scheduler = getattr(core, "scheduler", None)
                if scheduler is None:
                    continue
                _set_concurrency_limits(scheduler.config, value)
                executor = getattr(core, "_mlx_executor", None)
                if executor is None:
                    continue
                # A shut-down executor means the engine is stopping.
                with suppress(RuntimeError):
                    executor.submit(_set_decode_cap, scheduler, value)

    def discover_models(
        self,
        model_dirs: str | list[str] | None = None,
        pinned_models: list[str] | None = None,
    ) -> None:
        """
        Discover models in the specified directory or directories.

        Args:
            model_dirs: Model directories to scan. Omit to rescan the current roots.
            pinned_models: List of model IDs to pin (never evict)
        """
        from .model_discovery import discover_models_from_dirs

        if isinstance(model_dirs, str):
            self._model_dirs = [Path(model_dirs)]
        elif model_dirs is not None:
            self._model_dirs = [Path(d) for d in model_dirs]

        gguf_root = _gguf_model_root()
        adapters: dict[str, str] = {}
        discovered = discover_models_from_dirs(self._model_dirs, gguf_root, adapters)
        self._lora_adapters = adapters

        pinned_set = set(pinned_models or [])

        for model_id, info in discovered.items():
            existing = self._entries.get(model_id)
            if existing is not None and (
                existing.engine is not None
                or existing.is_loading
                or model_id in self._unloading_models
            ):
                existing.is_pinned = model_id in pinned_set
                existing.sym_block = getattr(info, "sym_block", existing.sym_block)
                existing.clear_residency_cache()
            else:
                # New or unloaded model: create fresh entry
                self._entries[model_id] = EngineEntry(
                    model_id=model_id,
                    model_path=info.model_path,
                    model_type=info.model_type,
                    engine_type=info.engine_type,
                    estimated_size=info.estimated_size,
                    text_only_size=getattr(info, "text_only_size", 0),
                    config_model_type=getattr(info, "config_model_type", ""),
                    realtime_voice=getattr(info, "realtime_voice", False),
                    thinking_default=getattr(info, "thinking_default", None),
                    preserve_thinking_default=getattr(
                        info, "preserve_thinking_default", None
                    ),
                    reasoning_efforts=getattr(info, "reasoning_efforts", None),
                    model_context_length=getattr(info, "model_context_length", None),
                    source_type=getattr(info, "source_type", "local"),
                    source_repo_id=getattr(info, "source_repo_id", None),
                    is_helper=getattr(info, "is_helper", False),
                    model_format=getattr(info, "model_format", None),
                    source_path=getattr(info, "source_path", None),
                    sym_block=getattr(info, "sym_block", None),
                    is_pinned=model_id in pinned_set,
                )

            if model_id in pinned_set:
                logger.info(f"Pinned model: {model_id}")

        discovered_ids = set(discovered.keys())
        stale = [
            mid
            for mid in self._entries
            if mid not in discovered_ids
            and self._entries[mid].source_type != "cluster"
            and self._entries[mid].engine is None
            and not self._entries[mid].is_loading
            and mid not in self._unloading_models
        ]
        for mid in stale:
            del self._entries[mid]
        if gguf_root is not None:
            # Loaded models keep their folder until they unload.
            in_use = [
                *(entry.model_path for entry in self._entries.values()),
                *(info.model_path for info in discovered.values()),
            ]
            gguf.prune_model_folders(gguf_root, {Path(path).name for path in in_use})

        # Warn about pinned models not found
        found_models = set(self._entries.keys())
        for model_id in pinned_set:
            if model_id not in found_models:
                logger.warning(f"Pinned model not found: {model_id}")

        logger.info(f"Discovered {len(self._entries)} models")

    def lora_adapters(self) -> dict[str, str]:
        """LoRA adapter folders found in the model roots, by adapter id."""
        return dict(self._lora_adapters)

    _MODEL_TYPE_TO_ENGINE: dict[str, str] = {
        "llm": "batched",
        "vlm": "vlm",
        "embedding": "embedding",
        "reranker": "reranker",
        "audio_stt": "audio_stt",
        "audio_tts": "audio_tts",
        "audio_sts": "audio_sts",
        "decision": "decision",
    }

    @staticmethod
    def _entry_is_diffusion_model(entry: EngineEntry) -> bool:
        model_type = (entry.config_model_type or "").lower().replace("-", "_")
        return model_type == "diffusion_gemma"

    def apply_settings_overrides(
        self, settings_manager: ModelSettingsManager
    ) -> InitialSettingsResult:
        """Apply persisted settings to discovered entries.

        Applies model_type_override, then saves the recommended sampling
        settings of generation models that have no saved settings yet. A
        new checkpoint with Lightning MTP weights also starts with MTP on.
        Returns the initial-settings result, including any models whose
        settings could not be saved.
        """
        for model_id, entry in self._entries.items():
            settings = settings_manager.get_settings(model_id)
            if settings.model_type_override:
                entry.model_type = settings.model_type_override
                entry.engine_type = self._MODEL_TYPE_TO_ENGINE.get(
                    settings.model_type_override, "batched"
                )
                logger.info(
                    f"Applied model_type override for {model_id}: "
                    f"type={entry.model_type}, engine={entry.engine_type}"
                )

        initial = {}
        for model_id, entry in self._entries.items():
            if settings_manager.has_settings(model_id):
                continue
            values = self.recommended_sampling_settings(entry)
            if self._starts_with_lightning_mtp(entry):
                values["mtp_enabled"] = True
            if values:
                initial[model_id] = values
        result = settings_manager.add_initial_settings(initial)
        for model_id in result.added:
            logger.info(f"Applied initial settings for {model_id}: {initial[model_id]}")
        if result.pending:
            logger.warning(
                "Could not save initial model settings for %s: %s",
                ", ".join(result.pending),
                result.error,
            )
        return result

    @classmethod
    def _starts_with_lightning_mtp(cls, entry: EngineEntry) -> bool:
        if (
            entry.is_helper
            or entry.source_type == "cluster"
            or entry.model_type not in ("llm", "vlm")
            or cls._entry_is_diffusion_model(entry)
        ):
            return False
        return _lazy_import('lightning_mtp_supported')(entry.model_path)

    @classmethod
    def recommended_sampling_settings(cls, entry: EngineEntry) -> dict:
        """Return the sampling settings a model starts with and resets to.

        Values come from generation_config.json and family defaults. OCR
        defaults replace them, so OCR models keep their request-time values.
        Temporary cluster entries get none.
        """
        if (
            entry.is_helper
            or entry.source_type == "cluster"
            or entry.model_type not in ("llm", "vlm")
        ):
            return {}
        values = load_sampling_defaults(entry.model_path, entry.config_model_type)
        if cls._entry_is_diffusion_model(entry):
            # The diffusion lane ignores every sampling knob except temperature.
            return {k: v for k, v in values.items() if k == "temperature"}
        ocr = _lazy_import('OCR_MODEL_GENERATION_DEFAULTS').get(entry.config_model_type, {})
        values.update({k: v for k, v in ocr.items() if k in SAMPLING_SETTING_KEYS})
        return values

    def get_model_ids(self) -> list[str]:
        """Get list of all discovered model IDs."""
        return list(self._entries.keys())

    def get_loaded_model_ids(self) -> list[str]:
        """Get list of currently loaded model IDs."""
        return [mid for mid, e in self._entries.items() if e.engine is not None]

    def get_entry(self, model_id: str) -> EngineEntry | None:
        """Get entry for a specific model, or None if not found."""
        return self._entries.get(model_id)

    @staticmethod
    def _select_cluster_path_match(
        matches: list[tuple[str, EngineEntry]],
    ) -> tuple[str, EngineEntry]:
        """Choose one public alias when discovery names one path twice.

        Hugging Face snapshots can be discovered once from an explicit model
        directory (the snapshot hash) and once from the HF cache (the repo
        ID). Those are aliases, not ambiguous model contents. Preserve the
        fail-closed behavior only when the aliases disagree about how the
        model must be served.
        """

        signatures = {
            (entry.model_type, entry.engine_type, entry.config_model_type)
            for _, entry in matches
        }
        if len(signatures) > 1:
            raise ValueError(
                "cluster model path is ambiguous across incompatible public "
                "model IDs: "
                + ", ".join(sorted(model_id for model_id, _ in matches))
            )
        return min(
            matches,
            key=lambda item: (
                item[1].engine is None,
                item[1].source_repo_id is None,
                item[0],
            ),
        )

    def resolve_cluster_model_id(self, model_path: str) -> str:
        """Resolve one downloaded LLM path to its public oMLX model ID.

        Cluster deployments are keyed by canonical model path while the public
        API and the engine pool are keyed by model ID.  Activation must join
        those namespaces before it starts a launcher; guessing from the final
        path component can select the wrong model when multiple model roots
        contain the same directory name.
        """

        candidate = Path(model_path).expanduser()
        candidate_key = (
            str(candidate.resolve()) if candidate.exists() else str(candidate)
        )
        matches = []
        for model_id, entry in self._entries.items():
            entry_path = Path(entry.model_path).expanduser()
            entry_key = (
                str(entry_path.resolve()) if entry_path.exists() else str(entry_path)
            )
            if entry_key == candidate_key:
                matches.append((model_id, entry))
        if not matches:
            raise ModelNotFoundError(model_path, list(self._entries.keys()))
        model_id, entry = self._select_cluster_path_match(matches)
        if entry.engine_type not in _CLUSTER_ENGINE_TYPES:
            raise ValueError(
                f"Model '{model_id}' is a {entry.model_type} model. "
                "Distributed cluster inference supports text generation "
                "models only."
            )
        return model_id

    def register_cluster_model(
        self,
        model_path: str,
        *,
        estimated_size: int,
    ) -> tuple[str, bool]:
        """Register a staged remote model without advertising it as local.

        Rank zero may hold only its pipeline stage, so regular discovery
        correctly omits the directory. The distributed engine still needs an
        ``EngineEntry`` for API routing and lifecycle management. This
        synthetic entry always dispatches through ``DistributedBatchedEngine``;
        it can never load the partial directory as a standalone model.
        """

        path = Path(model_path).expanduser().resolve()
        config_path = path / "config.json"
        if not path.is_dir() or not config_path.is_file():
            raise ModelNotFoundError(model_path, list(self._entries.keys()))
        if estimated_size <= 0:
            raise ValueError("cluster model estimated size must be positive")

        candidate_key = str(path)
        exact = [
            (model_id, entry)
            for model_id, entry in self._entries.items()
            if str(Path(entry.model_path).expanduser().resolve()) == candidate_key
        ]
        if exact:
            model_id, entry = self._select_cluster_path_match(exact)
            if entry.engine_type not in _CLUSTER_ENGINE_TYPES:
                raise ValueError(
                    f"Model '{model_id}' is already registered as "
                    f"{entry.model_type}; stop or remove that local model "
                    "before activating it as a cluster model."
                )
            return model_id, False

        try:
            config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cluster model config is unreadable: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError("cluster model config.json must contain an object")

        base_id = path.name or "cluster-model"
        model_id = base_id
        if model_id in self._entries:
            model_id = f"cluster--{base_id}"
        suffix = 2
        while model_id in self._entries:
            model_id = f"cluster--{base_id}-{suffix}"
            suffix += 1

        context = config.get("max_position_embeddings")
        if not isinstance(context, int) or context <= 0:
            context = None
        self._entries[model_id] = EngineEntry(
            model_id=model_id,
            model_path=str(path),
            # Matches the local entry, so media input is refused the same way.
            model_type="vlm" if detect_model_type(path) == "vlm" else "llm",
            engine_type="batched",
            estimated_size=int(estimated_size),
            config_model_type=str(config.get("model_type") or ""),
            model_context_length=context,
            source_type="cluster",
        )
        logger.info(
            "Registered remote-sourced cluster model %s at %s",
            model_id,
            path,
        )
        return model_id, True

    def unregister_cluster_model(self, model_id: str) -> bool:
        """Remove an unloaded synthetic cluster entry after rollback/stop."""

        entry = self._entries.get(model_id)
        if entry is None or entry.source_type != "cluster":
            return False
        if entry.engine is not None or entry.is_loading:
            raise RuntimeError(
                f"cluster model '{model_id}' is still loaded and cannot be removed"
            )
        registry = self._cluster_registry
        if registry is not None and registry.get_for_model(entry.model_path) is not None:
            return False
        del self._entries[model_id]
        logger.info("Removed cluster-only model registration %s", model_id)
        return True

    async def prepare_cluster_reload(
        self, model_id: str, *, local_only: bool = False
    ) -> None:
        """Make a discovered model ready to adopt its registry deployment.

        An engine that was already loaded locally cannot be relabelled as a
        distributed engine after the registry changes.  Unload it under the
        pool lock, while refusing to interrupt any active request.  Pinned
        models may be reloaded because pinning is a residency preference, not
        a request to keep using the old execution topology.
        """

        async with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                raise ModelNotFoundError(model_id, list(self._entries.keys()))
            if entry.engine is not None:
                failed_reason = getattr(entry.engine, "runtime_failed_reason", None)
                if local_only or not (
                    isinstance(failed_reason, str) and failed_reason.strip()
                ):
                    self._raise_if_reload_busy(entry, "activate distributed cluster")
            pending_task = self._pending_unload_tasks.pop(model_id, None)
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
            self._clear_pending_unload_locked(model_id)
            if entry.engine is None:
                self._clear_load_failure(entry)
                return
        await self._unload_engine(
            model_id, **({"local_only": True} if local_only else {})
        )
        async with self._lock:
            current = self._entries.get(model_id)
            if current is not None:
                self._clear_load_failure(current)

    def _clear_load_failure(self, entry: EngineEntry) -> None:
        entry.load_failed = False
        entry.load_failure_message = None

    def _mark_load_failure(self, entry: EngineEntry, exc: BaseException) -> None:
        entry.load_failed = True
        entry.load_failure_message = str(exc) or type(exc).__name__

    def _raise_if_model_path_missing_locked(
        self, model_id: str, entry: EngineEntry
    ) -> None:
        """Drop stale unloaded entries whose backing model directory vanished."""
        model_path = Path(entry.model_path)
        source = entry.source_path
        if (
            model_path.exists()
            and (model_path / "config.json").exists()
            and (source is None or Path(source).exists())
        ):
            return

        if entry.engine is None:
            self._entries.pop(model_id, None)
        available = [mid for mid in self._entries if mid != model_id]
        raise ModelNotFoundError(model_id, available)

    def _raise_if_load_failed(self, model_id: str, entry: EngineEntry) -> None:
        if not entry.load_failed:
            return
        detail = entry.load_failure_message or "previous load attempt failed"
        logger.warning(
            "Skipping load retry for '%s' after cached failure: %s",
            model_id,
            detail,
        )
        raise ModelUnavailableError(
            model_id,
            f"Model '{model_id}' is unavailable after a previous load failure: {detail}. "
            "Reload models after fixing the files to retry.",
        )

    def _case_insensitive_entry_match(self, name: str) -> str | None:
        """Find a model entry matching *name* case-insensitively.

        Returns the actual model_id if found, None otherwise.
        """
        lower = name.lower()
        for mid in self._entries:
            if mid.lower() == lower:
                return mid
        return None

    def resolve_model_id(
        self,
        model_id_or_alias: str,
        settings_manager,
        claude_tier_aliases: dict[str, str] | None = None,
    ) -> str:
        """Resolve a model alias to its actual model_id (directory name).

        Tries exact match in _entries first, then case-insensitive match,
        then active cluster deployment IDs, exposed profile model IDs, and
        model settings aliases. Claude Desktop tier aliases (derived at
        runtime from the Claude Code tier models, passed via
        ``claude_tier_aliases``) resolve AFTER exact directory matches and
        custom ``model_alias`` entries, so a real model or user alias with
        the same name always wins. If those fail and input contains a
        provider prefix (e.g. "omlx/my-model"), strips the prefix and
        retries. Returns the original string if no match is found.
        """
        if model_id_or_alias in self._entries:
            return model_id_or_alias

        # Case-insensitive fallback
        ci_match = self._case_insensitive_entry_match(model_id_or_alias)
        if ci_match is not None:
            return ci_match

        # Cluster deployment IDs are private runtime handles, but older Chat
        # sessions and clients may have persisted one before the public model
        # ID was returned consistently. Accept an active deployment ID as a
        # compatibility alias while keeping /v1/models canonical.
        registry = self._cluster_registry
        if registry is not None:
            deployment = registry.get(model_id_or_alias)
            if deployment is not None:
                try:
                    return self.resolve_cluster_model_id(deployment.model)
                except (ModelNotFoundError, ValueError):
                    # A stale registry record must not make unrelated model
                    # resolution fail. The normal not-found path below will
                    # return the caller's original value.
                    pass

        if settings_manager is not None:
            # Exposed profiles resolve to the physical model they overlay
            # (handles provider prefixes internally).
            if hasattr(settings_manager, "get_exposed_profile_source_model_id"):
                profile_source = settings_manager.get_exposed_profile_source_model_id(
                    model_id_or_alias
                )
                if profile_source is not None:
                    return profile_source
            alias_match = settings_manager.get_model_id_for_alias(model_id_or_alias)
            if isinstance(alias_match, str):
                return alias_match

        # Claude Desktop tier aliases are derived at runtime and resolve only
        # after exact directory matches and custom aliases.
        if claude_tier_aliases:
            tier_target = claude_tier_aliases.get(model_id_or_alias)
            if tier_target is not None:
                return tier_target

        # Strip provider prefix (e.g. "omlx/qwen3.5-35b" -> "qwen3.5-35b")
        if "/" in model_id_or_alias:
            stripped = model_id_or_alias.split("/", 1)[1]
            if stripped in self._entries:
                return stripped
            ci_match = self._case_insensitive_entry_match(stripped)
            if ci_match is not None:
                return ci_match
            if settings_manager is not None:
                alias_match = settings_manager.get_model_id_for_alias(stripped)
                if isinstance(alias_match, str):
                    return alias_match
            if claude_tier_aliases:
                tier_target = claude_tier_aliases.get(stripped)
                if tier_target is not None:
                    return tier_target

        from .api.ollama_utils import ollama_model_id_candidates

        for candidate in ollama_model_id_candidates(model_id_or_alias):
            if candidate in self._entries:
                return candidate
            ci_match = self._case_insensitive_entry_match(candidate)
            if ci_match is not None:
                return ci_match

        return model_id_or_alias

    @staticmethod
    def _entry_has_active_requests(entry: EngineEntry) -> bool:
        engine = entry.engine
        if engine is None:
            return False
        failed_reason = getattr(engine, "runtime_failed_reason", None)
        if isinstance(failed_reason, str) and failed_reason.strip():
            return False
        has_active_requests = getattr(engine, "has_active_requests", None)
        if not callable(has_active_requests):
            return False
        try:
            if has_active_requests() is True:
                return True
        except Exception:
            return True
        # Do not use instance getattr here: test doubles and dynamic proxies
        # can manufacture a truthy method for any name. Only engines whose
        # class explicitly implements rank-side telemetry participate.
        rank_side = getattr(type(engine), "rank_side_active_requests", None)
        if callable(rank_side):
            try:
                remaining = rank_side(engine)
            except Exception:
                remaining = None
            if remaining:
                return True
        return False

    def _entry_is_busy(self, entry: EngineEntry) -> bool:
        return entry.in_use > 0 or self._entry_has_active_requests(entry)

    @staticmethod
    def _has_mlx_lm_path(entry: EngineEntry) -> bool:
        """False for text families that only mlx-vlm implements."""
        model_type = (entry.config_model_type or "").replace("-", "_").lower()
        return model_type not in VLM_NATIVE_TEXT_MODEL_TYPES

    def _force_lm_replaces_engine(self, model_id: str) -> bool:
        """True when ``get_engine(force_lm=True)`` would reload a resident VLM."""
        entry = self._entries.get(model_id)
        return (
            entry is not None
            and isinstance(entry.engine, _lazy_import('VLMBatchedEngine'))
            and self._has_mlx_lm_path(entry)
        )

    def _entry_has_scheduler_work(self, entry: EngineEntry) -> bool:
        """Return True until deferred aborts have actually left the scheduler."""
        scheduler = self._resolve_scheduler_from_engine(entry.engine)
        if scheduler is None:
            return False
        has_requests = getattr(scheduler, "has_requests", None)
        if callable(has_requests):
            try:
                if has_requests():
                    return True
            except Exception:
                return True
        for attr in ("running", "waiting", "prefilling", "requests"):
            if getattr(scheduler, attr, None):
                return True
        return False

    def _entry_is_quiescent(self, entry: EngineEntry) -> bool:
        """Return True only after leases, collectors, and scheduler work drain."""
        failed_reason = getattr(entry.engine, "runtime_failed_reason", None)
        if isinstance(failed_reason, str) and failed_reason.strip():
            return True
        return not (
            entry.in_use > 0
            or self._entry_has_active_requests(entry)
            or self._entry_has_scheduler_work(entry)
        )

    def _raise_if_reload_busy(self, entry: EngineEntry, operation: str) -> None:
        if self._entry_is_busy(entry):
            raise ModelBusyError(entry.model_id, operation)

    @staticmethod
    def _engine_has_usable_tokenizer(engine: object) -> bool:
        tokenizer = getattr(engine, "tokenizer", None)
        return tokenizer is not None and callable(getattr(tokenizer, "encode", None))

    def _splash_draft_candidates(self, model_settings: object | None) -> list[str]:
        """Helper model paths to look for a DFlash2 draft in, configured one first."""
        candidates = []
        draft_id = getattr(model_settings, "dflash_draft_model", None)
        if draft_id:
            draft_entry = self._entries.get(draft_id)
            candidates.append(draft_entry.model_path if draft_entry else draft_id)
        candidates += [e.model_path for e in self._entries.values() if e.is_helper]
        return candidates

    def splash_target(
        self, model_id: str, model_settings: object | None
    ) -> tuple[SplashTarget | None, str]:
        """Whether Splash can serve ``model_id``, and with what; else why not."""
        entry = self._entries.get(model_id)
        if entry is None:
            return None, f"Model '{model_id}' not found"
        if entry.engine_type not in ("batched", "vlm"):
            return None, "Splash serves language models only"
        return _lazy_import('resolve_splash_target')(
            entry.model_path,
            get_global_settings().integrations.splash_path,
            self._splash_draft_candidates(model_settings),
        )

    def splash_draft_to_download(
        self, model_id: str, model_settings: object | None
    ) -> str | None:
        """The DFlash2 draft repo ``model_id`` lacks for Splash, or None."""
        entry = self._entries.get(model_id)
        if entry is None:
            return None
        return _lazy_import('splash_draft_to_download')(
            entry.model_path,
            get_global_settings().integrations.splash_path,
            self._splash_draft_candidates(model_settings),
        )

    def _splash_sizing_context(
        self, entry: EngineEntry, model_settings: object | None, target: SplashTarget
    ) -> int | None:
        # The context the server would accept (get_max_context_window).
        configured = getattr(model_settings, "max_context_window", None)
        if configured:
            return min(int(configured), target.max_context)
        native = entry.model_context_length
        policy = get_global_settings().sampling.max_context_window_policy
        if native:
            return min(native, policy or native, target.max_context)
        return native

    def _splash_wanted_bytes(
        self,
        entry: EngineEntry,
        model_settings: object | None,
        target: SplashTarget,
        room: int,
    ) -> int:
        """The configured Splash memory limit, or enough for the context window."""
        settings = get_global_settings().integrations
        wanted = int((settings.splash_max_memory_gb or 0) * 1024**3)
        if wanted > 0:
            return wanted

        def estimate(context: int | None) -> int:
            return int(
                _lazy_import("splash_memory_estimate")(
                    entry.model_path,
                    target.draft_path,
                    context,
                    target.kv_format_for(settings.splash_kv_format),
                    target.binary.version,
                )
            )

        context = self._splash_sizing_context(entry, model_settings, target)
        wanted = estimate(context)
        if context and context > target.native_context and 0 < room < wanted:
            # Splash keeps the native window then and must not reserve more.
            wanted = estimate(target.native_context)
        return wanted

    def _splash_admission_target(self) -> int:
        """Total the pool fills models up to (as admission does); 0 for no limit.

        Splash grows into its whole budget, so the budget stays under the soft
        watermark where the memory guard starts evicting.
        """
        ceiling = self._current_ceiling() or self._fallback_admission_ceiling()
        if ceiling <= 0:
            return 0
        soft = self._admission_soft_target()
        return min(soft, ceiling) if soft > 0 else ceiling

    def _splash_memory_budget(
        self, entry: EngineEntry, model_settings: object | None, target: SplashTarget
    ) -> int:
        """Bytes Splash may plan: what it wants, within what the target leaves.

        The pool then counts the budget Splash planned as the model's size, so
        admission and the memory guard see Splash's share.
        """
        limit = self._splash_admission_target()
        if limit <= 0:
            return self._splash_wanted_bytes(entry, model_settings, target, 0)
        other_tracked = max(
            0, self._tracked_model_memory() - entry.reserved_load_memory
        )
        room = limit - other_tracked
        if room <= 0:
            raise ModelLoadingError(
                entry.model_id,
                f"Splash cannot serve '{entry.model_id}': the oMLX memory limit "
                "leaves no memory for it",
            )
        return min(room, self._splash_wanted_bytes(entry, model_settings, target, room))

    async def _fit_splash_context(
        self, entry: EngineEntry, model_settings: object | None, engine: SplashEngine
    ) -> None:
        if get_global_settings().integrations.splash_max_memory_gb:
            return
        target, _ = self.splash_target(entry.model_id, model_settings)
        context = self._splash_sizing_context(entry, model_settings, target)
        budget = engine.budget_for_context(context) if context else None
        if budget is None:
            return
        limit = self._splash_admission_target()
        other_tracked = max(
            0, self._tracked_model_memory() - entry.reserved_load_memory
        )
        if 0 < limit < other_tracked + budget:
            return
        logger.info(
            "Splash: a %.1fGB budget does not keep the %d-token context of %s in "
            "memory; restarting it with %.1fGB",
            engine.reserved_bytes() / 1024**3,
            context,
            entry.model_id,
            budget / 1024**3,
        )
        await engine.restart(budget)

    async def _check_splash_launcher(
        self, model_id: str, runtime_settings: object | None
    ) -> None:
        """Run the launcher check off the event loop when a model uses Splash.

        The first look at a launcher runs it to read its version.
        """
        settings = runtime_settings
        if settings is None and self._settings_manager is not None:
            get_settings = getattr(self._settings_manager, "get_settings", None)
            if callable(get_settings):
                settings = get_settings(model_id)
        if self.external_engine_id(model_id, settings):
            await asyncio.to_thread(
                _lazy_import('find_splash_binary'), get_global_settings().integrations.splash_path
            )

    async def external_engine_problem(
        self, model_id: str, model_settings: object | None
    ) -> str:
        """Why no external engine can serve ``model_id``; empty when one can."""
        await self._check_splash_launcher(model_id, model_settings)
        _, reason = self.splash_target(model_id, model_settings)
        return reason

    def external_engine_id(
        self, model_id: str, model_settings: object | None
    ) -> str | None:
        """The out-of-process engine that serves ``model_id``, else None.

        A GGUF, which no in-process engine loads, falls back to the default
        external engine when its settings pick none.
        """
        engine_id = getattr(model_settings, "external_engine", None)
        if engine_id == _lazy_import('TRANSFORMERS_ENGINE'):
            return None
        if engine_id:
            return engine_id
        entry = self._entries.get(model_id)
        if entry is not None and entry.model_format == "gguf":
            return next(iter(_lazy_import('EXTERNAL_ENGINES')))
        return None

    def _selected_splash_target(
        self,
        entry: EngineEntry,
        model_settings: object | None,
        effective_type: str,
    ) -> SplashTarget | None:
        """The Splash target the model's settings select, else None.

        A model that cannot run on its selected engine fails to load with the
        reason instead of falling back to MLX, since the user asked for it.
        """
        engine_id = self.external_engine_id(entry.model_id, model_settings)
        if not engine_id:
            return None
        if engine_id not in _lazy_import('EXTERNAL_ENGINES'):
            raise ModelLoadingError(
                entry.model_id, f"Unknown external engine '{engine_id}'"
            )
        if effective_type not in ("batched", "vlm"):
            raise ModelLoadingError(
                entry.model_id, "Splash serves language models only"
            )
        target, reason = self.splash_target(entry.model_id, model_settings)
        if target is None:
            raise ModelLoadingError(
                entry.model_id, f"Splash cannot serve '{entry.model_id}': {reason}"
            )
        return target

    def _uses_transformers(
        self,
        entry: EngineEntry,
        model_settings: object | None,
        effective_type: str,
    ) -> bool:
        if getattr(model_settings, "external_engine", None) != _lazy_import('TRANSFORMERS_ENGINE'):
            return False
        problem = _lazy_import('transformers_engine_problem')(
            effective_type,
            get_global_settings().integrations.transformers_engine_enabled,
            entry.model_path,
        )
        if problem:
            raise ModelLoadingError(
                entry.model_id,
                f"Transformers cannot serve '{entry.model_id}': {problem}",
            )
        return True

    def _external_engine_for(
        self,
        entry: EngineEntry,
        model_settings: object | None,
        effective_type: str,
    ) -> SplashEngine | None:
        """The external engine the model's settings select, else None."""
        target = self._selected_splash_target(entry, model_settings, effective_type)
        if target is None:
            return None
        logger.info(
            "Serving %s through %s %s (%s)",
            entry.model_id,
            target.binary.label,
            target.binary.version,
            target.binary.path,
        )
        settings = get_global_settings()
        integrations = settings.integrations
        cfg = self._scheduler_config
        cache_disk_bytes = 0
        cache_dir = None
        if getattr(cfg, "paged_ssd_cache_dir", None) and not getattr(
            cfg, "hot_cache_only", False
        ):
            if integrations.splash_ssd_cache_gb is None:
                cache_disk_bytes = int(cfg.paged_ssd_cache_max_size)
            else:
                cache_disk_bytes = int(integrations.splash_ssd_cache_gb * 1024**3)
            slug = _lazy_import('splash_repo_id')(entry.model_id).split("/", 1)[1]
            cache_dir = Path(cfg.paged_ssd_cache_dir) / "splash" / slug
        # Only an explicit limit goes to Splash; otherwise Splash fits the
        # context to its budget and the server adopts what it planned.
        requested_context = getattr(model_settings, "max_context_window", None)
        if requested_context:
            requested_context = min(requested_context, target.max_context)
        budget = self._splash_memory_budget(entry, model_settings, target)
        kv_format = target.kv_format_for(integrations.splash_kv_format)
        splash_decides = (
            target.family in _lazy_import("EXPERT_STREAM_FAMILIES")
            and settings.logging.save_to_disk
        )
        if (
            requested_context
            and not splash_decides
            and budget
            < _lazy_import("splash_memory_estimate")(
                entry.model_path,
                target.draft_path,
                requested_context,
                kv_format,
                target.binary.version,
            )
        ):
            # The budget cannot hold the explicit limit (the room under the
            # memory limit shrank, or splash_max_memory_gb is small), and
            # Splash refuses to start on a limit it cannot hold. Without it
            # Splash fits the context to the budget, and the server still
            # caps prompts at the configured limit.
            logger.warning(
                "Splash: a %.1fGB budget cannot hold the %d-token context of "
                "%s; letting Splash fit the context to the budget",
                budget / 1024**3,
                requested_context,
                entry.model_id,
            )
            requested_context = None
        if requested_context and requested_context > target.native_context:
            logger.warning(
                "Splash: the %d-token context of %s is past the native %d; "
                "YaRN is on and changes answers at every length",
                requested_context,
                entry.model_id,
                target.native_context,
            )
        return _lazy_import("SplashEngine")(
            model_name=entry.model_path,
            model_id=entry.model_id,
            target=target,
            hub_dir=settings.base_path / "splash" / "hub",
            log_dir=(
                settings.logging.get_log_dir(settings.base_path) / "splash"
                if settings.logging.save_to_disk
                else None
            ),
            options=_lazy_import("SplashOptions")(
                max_context=requested_context,
                max_memory_bytes=budget,
                kv_format=kv_format,
                activations=integrations.splash_activations,
                ane_prefill=integrations.splash_ane_prefill,
                cache_disk_bytes=cache_disk_bytes,
                cache_dir=cache_dir,
                max_concurrent_requests=integrations.splash_max_concurrent_requests,
                sparse_kv_memory_bytes=int(
                    (integrations.splash_sparse_kv_memory_gb or 0) * 1024**3
                ),
                exact_cached_states=integrations.splash_exact_cached_states,
            ),
        )

    def external_process_memory_bytes(self) -> int:
        """Memory held by models that run in their own processes (Splash)."""
        engines = [entry.engine for entry in list(self._entries.values())]
        engines += list(self._starting_external.values())
        total = 0
        for engine in engines:
            if not isinstance(engine, _lazy_import('SplashEngine')):
                continue
            try:
                total += engine.process_memory_bytes()
            except Exception:  # noqa: BLE001
                logger.debug("external process memory read failed", exc_info=True)
        return total

    def _start_prefill_helper_early(self, entry: Any, settings: Any) -> bool:
        """Start the chosen Prefill Accelerator while this Mac loads the model."""
        node_id = getattr(settings, "prefill_helper_node_id", None)
        model_type = (entry.config_model_type or "").replace("-", "_").lower()
        adapter = prefill_stage_adapter(
            entry.config_model_type, entry.engine_type, entry.model_path
        )
        if node_id is None or adapter is None:
            return False
        prepare_prefill_helper(
            entry.model_path,
            adapter,
            node_id,
            getattr(settings, "prefill_helper_layers", None),
            launch={
                "model_type": model_type,
                "warm_tokens": self._scheduler_config.prefill_step_size,
                "a8_min_tokens": (
                    int(getattr(settings, "a8_prefill_min_tokens", 128))
                    if a8_prefill_on(settings)
                    else None
                ),
                "activation_fp16": bool(
                    getattr(settings, "activation_fp16_enabled", False)
                ),
            },
        )
        return True

    def _validate_llm_engine_ready(self, model_id: str, engine: object | None) -> None:
        if engine is None:
            raise ModelLoadingError(
                model_id,
                f"Model '{model_id}' did not return a loaded engine.",
            )
        llm_engine_types = [_lazy_import('BaseEngine')]
        if isinstance(_lazy_import('VLMBatchedEngine'), type):
            llm_engine_types.append(_lazy_import('VLMBatchedEngine'))
        if isinstance(engine, tuple(llm_engine_types)) and not (
            self._engine_has_usable_tokenizer(engine)
        ):
            raise ModelLoadingError(
                model_id,
                f"Model '{model_id}' loaded without a usable tokenizer.",
            )

    @staticmethod
    def _sync_pending_unload_markers_locked(entry: EngineEntry) -> None:
        """Reconcile legacy direct field assignments with the priority lattice."""
        if not entry.pending_unload_reason:
            if entry._pending_unload_markers:
                entry._pending_unload_markers.clear()
            return
        if not entry._pending_unload_markers:
            priority = PendingUnloadPriority.from_reason(entry.pending_unload_reason)
            if priority > PendingUnloadPriority.NONE:
                entry._pending_unload_markers[priority] = _PendingUnloadMarker(
                    priority=priority,
                    reason=entry.pending_unload_reason,
                    allow_pinned=entry.pending_unload_allow_pinned,
                    abort_requested=entry.abort_requested,
                )

    @staticmethod
    def _apply_pending_unload_state_locked(entry: EngineEntry) -> None:
        """Project the active pending-unload lattice onto EngineEntry fields."""
        if not entry._pending_unload_markers:
            entry.pending_unload_reason = None
            entry.pending_unload_allow_pinned = False
            entry.abort_requested = False
            return
        highest_priority = max(entry._pending_unload_markers)
        entry.pending_unload_reason = entry._pending_unload_markers[
            highest_priority
        ].reason
        entry.pending_unload_allow_pinned = any(
            marker.allow_pinned for marker in entry._pending_unload_markers.values()
        )
        entry.abort_requested = any(
            marker.abort_requested for marker in entry._pending_unload_markers.values()
        )

    def _mark_pending_unload_locked(
        self,
        model_id: str,
        reason: str,
        *,
        abort_requested: bool = False,
        allow_pinned: bool = False,
    ) -> bool:
        """Mark a loaded model for unload once it is no longer busy.

        Caller must hold ``self._lock``. Returns True when a pending marker was
        installed. The method deliberately does not unload by itself; callers
        holding ``self._lock`` must either schedule teardown with
        ``_schedule_pending_unload_locked`` or ``_unload_pending_if_idle_locked``,
        or claim via ``_claim_pending_unload_locked`` and await ``_unload_engine``
        only after releasing ``self._lock``. Pinning is respected unless an
        explicit caller opts out.

        Pending markers merge monotonically over ``PendingUnloadPriority``:
        - ``pending_unload_reason`` reflects the highest-priority active class.
        - ``pending_unload_allow_pinned`` is the logical OR across active classes.
        - ``abort_requested`` is the logical OR across active abort-owning classes.
        """
        entry = self._entries.get(model_id)
        if (
            entry is None
            or entry.engine is None
            or entry.is_loading
            or (entry.effective_is_pinned and not allow_pinned)
        ):
            return False
        priority = PendingUnloadPriority.from_reason(reason)
        if priority == PendingUnloadPriority.NONE:
            return False
        self._sync_pending_unload_markers_locked(entry)
        existing = entry._pending_unload_markers.get(priority)
        if existing is not None:
            merged_reason = (
                existing.reason
                if existing.reason == "hard memory pressure"
                and reason == "memory pressure eviction"
                else reason
            )
            marker = _PendingUnloadMarker(
                priority=priority,
                reason=merged_reason,
                allow_pinned=existing.allow_pinned or allow_pinned,
                abort_requested=existing.abort_requested or abort_requested,
            )
        else:
            marker = _PendingUnloadMarker(
                priority=priority,
                reason=reason,
                allow_pinned=allow_pinned,
                abort_requested=abort_requested,
            )
        entry._pending_unload_markers[priority] = marker
        self._apply_pending_unload_state_locked(entry)
        return True

    def _clear_pending_unload_locked(
        self,
        model_id: str,
        *,
        priority: PendingUnloadPriority | None = None,
        reason: str | None = None,
    ) -> bool:
        """Clear pending unload marker(s) for a model while holding ``self._lock``.

        When both ``priority`` and ``reason`` are ``None``, clears all active
        pending-unload markers. Otherwise removes only the matching class/reason
        and recomputes ``pending_unload_reason``, ``pending_unload_allow_pinned``,
        and ``abort_requested`` from remaining active markers.
        """
        entry = self._entries.get(model_id)
        if entry is None:
            return False
        self._sync_pending_unload_markers_locked(entry)
        if priority is None and reason is None:
            had_any = bool(
                entry._pending_unload_markers
                or entry.pending_unload_reason
                or entry.pending_unload_allow_pinned
                or entry.abort_requested
            )
            entry._pending_unload_markers.clear()
            self._apply_pending_unload_state_locked(entry)
            return had_any

        target_priority = (
            priority
            if priority is not None
            else PendingUnloadPriority.from_reason(reason)
        )
        existing = entry._pending_unload_markers.get(target_priority)
        if existing is None:
            return False
        if reason is not None and existing.reason != reason:
            return False
        del entry._pending_unload_markers[target_priority]
        self._apply_pending_unload_state_locked(entry)
        return True

    def _find_pending_unload_ready_locked(self) -> str | None:
        candidates: list[tuple[float, str]] = []
        for mid, entry in self._entries.items():
            if not entry.pending_unload_reason:
                continue
            if (
                entry.engine is None
                or entry.is_loading
                or mid in self._unloading_models
                or (entry.effective_is_pinned and not entry.pending_unload_allow_pinned)
                or not self._entry_is_quiescent(entry)
            ):
                continue
            candidates.append((entry.last_access, mid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def _can_claim_pending_unload_locked(self, model_id: str) -> bool:
        entry = self._entries.get(model_id)
        return not (
            entry is None
            or entry.engine is None
            or not entry.pending_unload_reason
            or entry.is_loading
            or model_id in self._unloading_models
            or (entry.effective_is_pinned and not entry.pending_unload_allow_pinned)
            or not self._entry_is_quiescent(entry)
        )

    def _claim_pending_unload_locked(self, model_id: str) -> bool:
        if not self._can_claim_pending_unload_locked(model_id):
            return False
        entry = self._entries[model_id]
        reason = entry.pending_unload_reason
        self._clear_pending_unload_locked(model_id)
        logger.warning(
            "Unloading pending model '%s' after activity drained (%s)",
            model_id,
            reason,
        )
        return True

    async def _unload_pending_if_idle_locked(self, model_id: str) -> bool:
        """Schedule a pending unload if all leases and active requests have drained.

        Caller must hold ``self._lock``. Never awaits ``_unload_engine`` while
        locked; the scheduled task claims and unloads after ``self._lock`` is
        released.
        """
        if not self._can_claim_pending_unload_locked(model_id):
            return False
        self._schedule_pending_unload_locked(model_id)
        return True

    def _finish_pending_unload_task(
        self,
        model_id: str,
        task: asyncio.Task[None],
    ) -> None:
        if self._pending_unload_tasks.get(model_id) is task:
            self._pending_unload_tasks.pop(model_id, None)
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Pending unload task failed for '%s'", model_id)

    def _schedule_pending_unload_locked(self, model_id: str) -> None:
        current = self._pending_unload_tasks.get(model_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(
            self._wait_for_pending_unload(model_id),
            name=f"engine-pending-unload:{model_id}",
        )
        self._pending_unload_tasks[model_id] = task
        task.add_done_callback(
            lambda completed, mid=model_id: self._finish_pending_unload_task(
                mid, completed
            )
        )

    async def _wait_for_pending_unload(self, model_id: str) -> None:
        """Poll scheduler state without ever tearing down an in-flight MLX step."""
        while not self._shutting_down:
            async with self._lock:
                entry = self._entries.get(model_id)
                if (
                    entry is None
                    or entry.engine is None
                    or not entry.pending_unload_reason
                ):
                    return
                claimed = self._claim_pending_unload_locked(model_id)
            if claimed:
                await self._unload_engine(model_id)
                return
            await asyncio.sleep(0.1)

    async def request_unload(
        self,
        model_id: str,
        *,
        reason: str = "manual unload",
        abort_active: bool = True,
    ) -> bool:
        """Unload now when idle, otherwise abort and unload after quiescence.

        Returns True when the engine was unloaded before this call returned and
        False when teardown was queued. New acquisitions are rejected while the
        pending marker is installed, so the engine can drain deterministically.
        With ``abort_active=False`` in-flight work and leases finish first.
        """
        unload_now = False
        abort_entry: EngineEntry | None = None
        async with self._lock:
            if model_id in self._unloading_models:
                unload_now = True
            else:
                entry = self._entries.get(model_id)
                if entry is None or entry.engine is None:
                    return True
                if entry.is_loading:
                    raise ModelLoadingError(
                        model_id,
                        f"Model '{model_id}' is still loading and cannot be unloaded yet",
                    )
                if self._entry_is_quiescent(entry):
                    unload_now = True
                else:
                    self._mark_pending_unload_locked(
                        model_id,
                        reason,
                        abort_requested=abort_active,
                        allow_pinned=True,
                    )
                    if abort_active:
                        abort_entry = entry

        if unload_now:
            await self._unload_engine(model_id)
            return True

        if abort_entry is not None:
            await self._abort_requests_for_unload(abort_entry, model_id)

        async with self._lock:
            claimed = self._claim_pending_unload_locked(model_id)
            if not claimed:
                self._schedule_pending_unload_locked(model_id)

        if claimed:
            await self._unload_engine(model_id)
            return True
        logger.warning(
            "Queued unload for model '%s' until active scheduler work drains",
            model_id,
        )
        return False

    async def _abort_requests_for_unload(
        self, entry: EngineEntry, model_id: str
    ) -> None:
        abort_all = getattr(entry.engine, "abort_all_requests", None)
        if not callable(abort_all):
            return
        try:
            await abort_all(
                reason=f"Request aborted because model '{model_id}' is being unloaded",
                error_code="model_unloading",
            )
        except TypeError:
            await abort_all()
        except Exception:
            logger.warning(
                "Failed to request abort before unloading '%s'",
                model_id,
                exc_info=True,
            )

    def is_abort_requested(self, model_id: str | None) -> bool:
        if model_id is None:
            return False
        entry = self._entries.get(model_id)
        return bool(entry and entry.abort_requested)

    def get_abort_requested_reason(self, model_id: str | None) -> str | None:
        if model_id is None:
            return None
        entry = self._entries.get(model_id)
        if entry is None or not entry.abort_requested:
            return None
        return entry.pending_unload_reason or "request abort"

    @staticmethod
    def _runtime_failed_engine(engine: object) -> bool:
        """True for a distributed engine whose ranks died (it can never serve again)."""
        reason = getattr(engine, "runtime_failed_reason", None)
        return isinstance(reason, str) and bool(reason.strip())

    async def _reloadable_failed_engine(self, model_id: str) -> bool:
        """True when the resident engine is dead AND its deployment can be rebuilt.

        Rebuilding means tearing the old ranks down, and that teardown is
        verified on every Mac. When a peer is off or off the network (the usual
        way a rank dies with ``peer_lost``) it cannot succeed, so the engine is
        left in place and requests keep getting the fast 503 from its health
        gate instead of each one running a doomed teardown. Called outside the
        pool lock: the reachability probe is bounded but is network I/O.
        """
        entry = self._entries.get(model_id)
        engine = entry.engine if entry is not None else None
        if engine is None or not self._runtime_failed_engine(engine):
            return False
        reachable = getattr(engine, "peers_reachable", None)
        if reachable is None:
            return True
        return bool(await reachable())

    def _acquire_loaded_engine(
        self, model_id, force_lm, lease, runtime_settings, reload_failed=False
    ):
        """Lease a ready engine without waiting for another model's disk drain.

        This path has no await: the unload marker and lease update are atomic
        on the pool's event loop. Loads and settings changes still take the lock.
        """
        entry = self._entries.get(model_id)
        if (
            entry is None
            or entry.engine is None
            or entry.is_loading
            or entry.pending_unload_reason
            or model_id in self._unloading_models
            or (force_lm and isinstance(entry.engine, _lazy_import('VLMBatchedEngine')))
            or (reload_failed and self._runtime_failed_engine(entry.engine))
        ):
            return None
        expected = self._engine_runtime_signature(model_id, runtime_settings)
        if (
            expected is not None
            and entry.runtime_settings_signature is not None
            and expected != entry.runtime_settings_signature
        ) or (
            runtime_settings is not None and entry.runtime_settings_signature is None
        ):
            return None
        draft = self._wanted_specprefill_draft(entry, runtime_settings)
        if draft and draft != entry.engine.specprefill_draft_path:
            return None
        self._validate_llm_engine_ready(model_id, entry.engine)
        if entry.runtime_settings_signature is None:
            entry.runtime_settings_signature = expected
        entry.last_access = time.time()
        if lease:
            entry.in_use += 1
        return entry.engine

    async def get_engine(
        self,
        model_id: str,
        force_lm: bool = False,
        _lease: bool = False,
        runtime_settings: object | None = None,
    ) -> (
        BaseEngine
        | EmbeddingEngine
        | RerankerEngine
        | STTEngine
        | STSEngine
        | TTSEngine
    ):
        """
        Get or load engine for the specified model.

        This method implements pre-load memory checking:
        1. Check if model is already loaded -> return immediately
        2. Check if model is too large for memory limit -> raise error
        3. Evict LRU models until there's enough space
        4. Load the model
        5. Return the engine

        Args:
            model_id: The model ID to get engine for
            force_lm: Force loading as LM (BatchedEngine) even for VLM models.
                Useful for text-only tasks like accuracy benchmarks.
            runtime_settings: Optional transient settings used for this engine
                load. When its engine-construction signature differs from the
                currently loaded engine, the old engine is unloaded and the new
                variant is loaded without mutating persisted model settings.

        Returns:
            The loaded engine (BaseEngine for LLM, EmbeddingEngine for embeddings)

        Raises:
            ModelNotFoundError: If model is not discovered
            ModelTooLargeError: If model exceeds memory limit
            InsufficientMemoryError: If can't free enough memory (all pinned)
            ModelLoadingError: If model is already being loaded
        """
        entry = self._entries.get(model_id)
        if force_lm and entry is not None and not self._has_mlx_lm_path(entry):
            # The VLM engine is the only text engine for these families.
            force_lm = False
        reload_failed = await self._reloadable_failed_engine(model_id)
        await self._check_splash_launcher(model_id, runtime_settings)
        ready = self._acquire_loaded_engine(
            model_id, force_lm, _lease, runtime_settings, reload_failed
        )
        if ready is not None:
            await self._sync_shared_adapters(entry, model_id, runtime_settings)
            return ready
        unloaded_for_admission = False
        kept_turns_released = False
        ceiling_rechecks = 0
        while True:
            unload_target: str | None = None
            wait_event: asyncio.Event | None = None
            attach_draft: tuple[EngineEntry, str] | None = None
            loaded_engine = None
            sync_entry: EngineEntry | None = None
            recheck_sleep = False
            load_event: asyncio.Event | None = None
            entry = None
            expected_signature = None
            ngram_admission_override = False
            runtime_load_settings = runtime_settings

            async with self._lock:
                if model_id in self._unloading_models:
                    unload_target = model_id
                else:
                    entry = self._entries.get(model_id)
                    if not entry:
                        raise ModelNotFoundError(model_id, list(self._entries.keys()))
                    if entry.pending_unload_reason:
                        raise ModelBusyError(
                            model_id, "start work while unload is pending"
                        )
                    if entry.is_loading:
                        if entry.load_done_event is not None:
                            wait_event = entry.load_done_event
                        else:
                            raise ModelLoadingError(model_id)
                    else:
                        expected_signature = self._engine_runtime_signature(
                            model_id,
                            runtime_settings,
                        )
                        ngram_admission_ceiling = None
                        model_type = (
                            (entry.config_model_type or "").replace("-", "_").lower()
                        )
                        if (
                            is_qwen4_exp_model_type(model_type)
                            or model_type == "deepseek_v41"
                        ):
                            candidate = self._current_ceiling()
                            if candidate <= 0:
                                candidate = self._fallback_admission_ceiling()
                            if candidate > 0:
                                ngram_admission_ceiling = candidate

                        if (
                            reload_failed
                            and entry.engine is not None
                            and self._runtime_failed_engine(entry.engine)
                        ):
                            logger.warning(
                                "Distributed runtime for %s is no longer serviceable (%s); "
                                "unloading it so this request reloads the deployment",
                                model_id,
                                getattr(entry.engine, "runtime_failed_reason", ""),
                            )
                            unload_target = model_id
                        elif entry.engine is not None:
                            draft = self._wanted_specprefill_draft(
                                entry, runtime_settings
                            )
                            attached = (
                                entry.engine.specprefill_draft_path if draft else None
                            )
                            if (
                                (
                                    expected_signature is not None
                                    and entry.runtime_settings_signature is not None
                                    and entry.runtime_settings_signature
                                    != expected_signature
                                )
                                or (
                                    runtime_settings is not None
                                    and entry.runtime_settings_signature is None
                                )
                                or (attached and attached != draft)
                            ):
                                self._raise_if_reload_busy(
                                    entry,
                                    "reload runtime settings variant",
                                )
                                logger.info(
                                    "Runtime settings variant changed for %s; "
                                    "unloading before reload.",
                                    model_id,
                                )
                                unload_target = model_id
                            elif force_lm and isinstance(
                                entry.engine, _lazy_import("VLMBatchedEngine")
                            ):
                                self._raise_if_reload_busy(entry, "reload as LM")
                                logger.info(
                                    f"Unloading VLM engine for {model_id} "
                                    f"(force_lm=True, reloading as LM)"
                                )
                                unload_target = model_id
                            else:
                                self._validate_llm_engine_ready(model_id, entry.engine)
                                if draft and not attached:
                                    attach_draft = (entry, draft)
                                else:
                                    if entry.runtime_settings_signature is None:
                                        entry.runtime_settings_signature = (
                                            expected_signature
                                        )
                                    entry.last_access = time.time()
                                    if _lease:
                                        entry.in_use += 1
                                    loaded_engine = entry.engine
                                    sync_entry = entry
                        else:
                            self._raise_if_model_path_missing_locked(model_id, entry)
                            self._raise_if_load_failed(model_id, entry)

                            deployment = self._distributed_deployment_for_entry(entry)
                            admission_size = self._entry_resident_size(entry)
                            if (
                                deployment is None
                                and entry.text_only_size
                                and (force_lm or entry.engine_type == "batched")
                            ):
                                admission_size = entry.text_only_size
                            admission_settings = runtime_settings
                            if (
                                admission_settings is None
                                and self._settings_manager is not None
                            ):
                                get_settings = getattr(
                                    self._settings_manager, "get_settings", None
                                )
                                if callable(get_settings):
                                    admission_settings = get_settings(model_id)
                            load_settings = self._effective_qwen4_model_settings(
                                entry,
                                admission_settings,
                                ceiling=ngram_admission_ceiling,
                            )
                            load_settings = self._effective_deepseek_v41_model_settings(
                                entry, load_settings, ceiling=ngram_admission_ceiling
                            )
                            ngram_admission_override = (
                                load_settings is not admission_settings
                            )
                            runtime_load_settings = (
                                load_settings
                                if ngram_admission_override
                                else runtime_settings
                            )
                            self._selected_splash_target(
                                entry, load_settings, entry.engine_type
                            )
                            self._uses_transformers(
                                entry, load_settings, entry.engine_type
                            )
                            await asyncio.to_thread(
                                self._mistral5_compaction_saving, entry, load_settings
                            )
                            admission_size = self._entry_runtime_resident_size(
                                entry,
                                load_settings,
                                base_size=admission_size,
                            )
                            admission_kind = (
                                "local shard" if deployment is not None else "model"
                            )

                            if self.single_model_mode:
                                victim = self._find_lru_victim()
                                if victim is not None:
                                    logger.info(
                                        f"Single-model mode: evicting '{victim}' "
                                        f"before loading '{model_id}'"
                                    )
                                    unload_target = victim
                                else:
                                    for other_id, other_entry in self._entries.items():
                                        if (
                                            other_id != model_id
                                            and other_entry.is_loading
                                            and other_entry.load_done_event is not None
                                        ):
                                            wait_event = other_entry.load_done_event
                                            break

                            if unload_target is None and wait_event is None:
                                ceiling = self._current_ceiling()
                                best_effort = False
                                if ceiling <= 0:
                                    ceiling = self._fallback_admission_ceiling()
                                    best_effort = ceiling > 0
                                if ceiling > 0:
                                    soft_target = self._admission_soft_target()
                                    evict_target = (
                                        min(soft_target, ceiling)
                                        if soft_target > 0
                                        else ceiling
                                    )
                                    tracked = self._tracked_model_memory()
                                    current = max(
                                        mx.get_active_memory(),
                                        _settled_phys_footprint(),
                                        tracked,
                                    )
                                    projected = current + admission_size
                                    if projected > evict_target:
                                        if not kept_turns_released:
                                            kept_turns_released = True
                                            if await self._release_kept_turn_caches(
                                                model_id
                                            ):
                                                continue
                                        victim = self._find_lru_victim()
                                        if victim is not None:
                                            logger.info(
                                                f"Evicting '{victim}' to fit "
                                                f"'{model_id}' under the admission "
                                                f"soft target "
                                                f"({format_size(projected)} > "
                                                f"{format_size(evict_target)})"
                                            )
                                            unload_target = victim
                                        elif projected <= ceiling:
                                            if evict_target < ceiling:
                                                logger.info(
                                                    f"Admitting '{model_id}' above "
                                                    f"the admission soft target with "
                                                    f"no idle model left to evict "
                                                    f"({format_size(projected)} > "
                                                    f"{format_size(evict_target)}, "
                                                    f"ceiling {format_size(ceiling)})"
                                                )
                                        else:
                                            failure_current = current
                                            failure_projected = projected
                                            failure_label = "current"
                                            admitted = False
                                            if unloaded_for_admission:
                                                committed = max(
                                                    mx.get_active_memory(),
                                                    tracked,
                                                )
                                                committed_projected = (
                                                    committed + admission_size
                                                )
                                                if committed_projected <= ceiling:
                                                    logger.info(
                                                        f"Admitting '{model_id}': "
                                                        f"committed baseline "
                                                        f"{format_size(committed_projected)} "
                                                        f"fits ceiling "
                                                        f"{format_size(ceiling)} "
                                                        f"(live footprint "
                                                        f"{format_size(projected)} "
                                                        "included reclaimable residue "
                                                        "from evicted models)"
                                                    )
                                                    admitted = True
                                                else:
                                                    failure_current = committed
                                                    failure_projected = (
                                                        committed_projected
                                                    )
                                                    failure_label = "committed"

                                            if not admitted and best_effort:
                                                logger.warning(
                                                    f"Loading '{model_id}' past the "
                                                    f"static memory ceiling with the "
                                                    f"memory guard disabled "
                                                    f"(projected "
                                                    f"{format_size(failure_projected)} "
                                                    f"> ceiling "
                                                    f"{format_size(ceiling)}, "
                                                    f"{failure_label} baseline) and "
                                                    f"nothing left to evict; the "
                                                    f"system may swap heavily."
                                                )
                                                admitted = True

                                            if not admitted:
                                                if (
                                                    ceiling_rechecks
                                                    < _ADMISSION_CEILING_RECHECKS
                                                    and self._dynamic_ceiling_binds()
                                                ):
                                                    ceiling_rechecks += 1
                                                    recheck_sleep = True
                                                elif admission_size > ceiling:
                                                    binding, advice = (
                                                        self._ceiling_binding_and_advice(
                                                            ceiling=ceiling,
                                                            current=failure_current,
                                                            tail="use a smaller model",
                                                        )
                                                    )
                                                    raise ModelTooLargeError(
                                                        model_id,
                                                        admission_size,
                                                        ceiling,
                                                        binding=binding,
                                                        advice=advice,
                                                    )
                                                else:
                                                    binding, advice = (
                                                        self._ceiling_binding_and_advice(
                                                            ceiling=ceiling,
                                                            current=failure_current,
                                                            tail="unload another model",
                                                        )
                                                    )
                                                    label = (
                                                        f"{binding} memory ceiling"
                                                        if binding
                                                        else "memory ceiling"
                                                    )
                                                    raise InsufficientMemoryError(
                                                        required=admission_size,
                                                        current=failure_current,
                                                        message=(
                                                            f"Cannot load {model_id}: "
                                                            f"projected memory "
                                                            f"{format_size(failure_projected)} "
                                                            f"would exceed the {label} "
                                                            f"{format_size(ceiling)} "
                                                            f"({failure_label}: "
                                                            f"{format_size(failure_current)}, "
                                                            f"{admission_kind}: "
                                                            f"{format_size(admission_size)}). "
                                                            f"{advice or DEFAULT_CEILING_ADVICE}."
                                                            f"{lending_note()}"
                                                        ),
                                                    )

                            if (
                                unload_target is None
                                and wait_event is None
                                and not recheck_sleep
                            ):
                                load_event = self._begin_loading_locked(
                                    entry, admission_size
                                )
                                self._pre_reserved_loads[model_id] = load_event

            if loaded_engine is not None:
                await self._sync_shared_adapters(sync_entry, model_id, runtime_settings)
                return loaded_engine
            if unload_target is not None:
                await self._unload_engine(unload_target)
                if unload_target != model_id or not unloaded_for_admission:
                    unloaded_for_admission = True
                continue
            if wait_event is not None:
                await wait_event.wait()
                continue
            if attach_draft is not None:
                await self._attach_specprefill_draft(*attach_draft)
                continue
            if recheck_sleep:
                await asyncio.sleep(_ADMISSION_CEILING_RECHECK_S)
                continue

            assert entry is not None and load_event is not None
            try:
                await self._load_engine(
                    model_id,
                    force_lm=force_lm,
                    runtime_settings=runtime_load_settings,
                )
            except BaseException:
                if (
                    self._pre_reserved_loads.get(model_id) is load_event
                    or entry.load_done_event is load_event
                ):
                    cancelled_cleanup = False
                    while True:
                        try:
                            await self._lock.acquire()
                            break
                        except asyncio.CancelledError:
                            cancelled_cleanup = True
                    try:
                        if self._pre_reserved_loads.get(model_id) is load_event:
                            self._pre_reserved_loads.pop(model_id, None)
                        if entry.load_done_event is load_event:
                            self._finish_loading_locked(
                                entry, load_completed=False, load_event=load_event
                            )
                    finally:
                        self._lock.release()
                    if cancelled_cleanup:
                        raise asyncio.CancelledError from None
                raise

            async with self._lock:
                if self._pre_reserved_loads.get(model_id) is load_event:
                    self._pre_reserved_loads.pop(model_id, None)
                if entry.load_done_event is load_event:
                    self._finish_loading_locked(
                        entry,
                        load_completed=entry.engine is not None,
                        load_event=load_event,
                    )
                loaded = self._entries.get(model_id)
                if loaded is None or loaded.engine is None:
                    raise ModelLoadingError(
                        model_id,
                        f"Model '{model_id}' is no longer loaded after load completed",
                    )
                if ngram_admission_override and expected_signature is not None:
                    loaded.runtime_settings_signature = expected_signature
                self._validate_llm_engine_ready(model_id, loaded.engine)
                if _lease:
                    loaded.in_use += 1
                self._latest_model_id = model_id
                return loaded.engine

    async def _release_engine_lease(self, model_id: str) -> None:
        # A normal completed request need not wait behind unrelated teardown.
        entry = self._entries.get(model_id)
        if entry is not None and not entry.pending_unload_reason:
            if entry.in_use > 0:
                entry.in_use -= 1
                entry.last_access = time.time()
            return
        async with self._lock:
            e = self._entries.get(model_id)
            if e is not None and e.in_use > 0:
                e.in_use -= 1
                e.last_access = time.time()
            claimed = self._claim_pending_unload_locked(model_id)
            if (
                not claimed
                and e is not None
                and e.pending_unload_reason
                and e.in_use == 0
            ):
                self._schedule_pending_unload_locked(model_id)
        if claimed:
            await self._unload_engine(model_id)

    def _finish_lease_release_task(self, task: asyncio.Task[None]) -> None:
        self._lease_release_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            logger.warning("Engine lease release task was cancelled")
        except Exception:
            logger.exception("Engine lease release task failed")

    async def _drain_lease_release_tasks(self) -> None:
        while self._lease_release_tasks:
            tasks = tuple(self._lease_release_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)

    async def release_engine(self, model_id: str) -> None:
        """Release one in-use lease even if the caller is cancelled.

        ASGI disconnect cancellation can arrive while this release is waiting
        for the pool lock. Run the lock-taking operation in its own task so the
        lease still drains after the cancelled request task exits.
        """
        task = asyncio.create_task(
            self._release_engine_lease(model_id),
            name=f"engine-lease-release:{model_id}",
        )
        self._lease_release_tasks.add(task)
        task.add_done_callback(self._finish_lease_release_task)
        await asyncio.shield(task)

    async def clear_splash_ssd_cache(self, cache_root: Path) -> int:
        """Stop idle Splash writers before deleting their persistent cache."""
        reason = "delete Splash SSD cache"
        async with self._lock:
            entries = [
                entry
                for entry in self._entries.values()
                if isinstance(entry.engine, _lazy_import('SplashEngine')) and entry.engine.ssd_cache_dir
            ]
            for entry in entries:
                if (
                    entry.is_loading
                    or entry.pending_unload_reason
                    or not self._entry_is_quiescent(entry)
                ):
                    raise ModelBusyError(entry.model_id, "delete Splash SSD cache")
            roots = {cache_root}
            for entry in entries:
                roots.add(entry.engine.ssd_cache_dir.parent)
                # The ready-engine fast path bypasses the pool lock.
                self._mark_pending_unload_locked(
                    entry.model_id,
                    reason,
                    abort_requested=False,
                    allow_pinned=True,
                )
        try:
            for entry in entries:
                await self._unload_engine(entry.model_id)
            return sum(
                _lazy_import("scan_splash_ssd_cache")(root, clear=True)[0]
                for root in roots
            )
        finally:
            async with self._lock:
                for entry in entries:
                    self._clear_pending_unload_locked(
                        entry.model_id,
                        reason=reason,
                    )
                    if self._can_claim_pending_unload_locked(entry.model_id):
                        self._schedule_pending_unload_locked(entry.model_id)

    async def unload_if_idle_unpinned(self, model_id: str) -> bool:
        """Unload a loaded engine only when it is idle and not pinned."""
        async with self._lock:
            entry = self._entries.get(model_id)
            if (
                entry is None
                or entry.engine is None
                or entry.is_loading
                or model_id in self._unloading_models
                or entry.effective_is_pinned
                or entry.in_use > 0
            ):
                return False

            if self._entry_has_active_requests(entry):
                entry.last_access = time.time()
                return False

        await self._unload_engine(model_id)
        return True

    @asynccontextmanager
    async def acquire(self, model_id: str, force_lm: bool = False):
        """Acquire an engine with an atomic in-use lease.

        The lease is taken atomically on the pool event loop and always
        released in finally, so the engine cannot be evicted mid-request even
        on exception.
        """
        engine = await self.get_engine(model_id, force_lm=force_lm, _lease=True)
        try:
            yield engine
        finally:
            await self.release_engine(model_id)

    def _find_lru_victim(self, exclude_model_id: str | None = None) -> str | None:
        """
        Find the least recently used non-pinned loaded model.

        Skips models with active inference requests to avoid interrupting
        in-flight generation.

        Returns:
            Model ID of the LRU victim, or None if no evictable model found
        """
        candidates = []
        for mid, e in self._entries.items():
            if (
                mid == exclude_model_id
                or e.engine is None
                or e.effective_is_pinned
                or mid in self._unloading_models
            ):
                continue
            if e.in_use > 0:
                continue
            if self._entry_has_active_requests(e):
                logger.debug(f"Skipping victim '{mid}': has active requests")
                continue
            candidates.append((e.last_access, mid))
        if not candidates:
            return None
        candidates.sort()  # Sort by last_access (oldest first)
        return candidates[0][1]

    def single_model_swap_pending(self, model_id: str) -> bool:
        return self.single_model_mode and any(
            e.engine is not None
            and not e.effective_is_pinned
            and self._entry_is_busy(e)
            for mid, e in self._entries.items()
            if mid != model_id
        )

    async def _unload_idle_models_except(self, model_id: str) -> list[str]:
        unloaded = []
        while (victim := self._find_lru_victim(exclude_model_id=model_id)) is not None:
            logger.info(f"Single model mode: unloading '{victim}' for '{model_id}'")
            await self._unload_engine(victim)
            unloaded.append(victim)
        return unloaded

    @staticmethod
    def _resolve_scheduler_from_engine(engine: object) -> object | None:
        scheduler = getattr(engine, "scheduler", None)
        if scheduler is not None:
            return scheduler
        try:
            return engine._engine.engine.scheduler  # type: ignore[attr-defined]
        except AttributeError:
            return None

    def _is_idle_for_prefill_eviction(self, entry: EngineEntry) -> bool:
        engine = entry.engine
        if (
            engine is None
            or entry.effective_is_pinned
            or entry.is_loading
            or entry.model_id in self._unloading_models
            or entry.in_use > 0
        ):
            return False
        if self._entry_has_active_requests(entry):
            return False

        scheduler = self._resolve_scheduler_from_engine(engine)
        if scheduler is None:
            return True
        for attr in ("running", "waiting", "prefilling", "requests"):
            value = getattr(scheduler, attr, None)
            if value:
                return False
        return True

    def _find_lru_prefill_eviction_victim(self, *, exclude_model_id: str) -> str | None:
        candidates = []
        for mid, entry in self._entries.items():
            if mid == exclude_model_id:
                continue
            if self._is_idle_for_prefill_eviction(entry):
                candidates.append((entry.last_access, mid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    async def _evict_idle_lru_for_prefill(
        self,
        exclude_model_id: str,
        eviction_request: object,
    ) -> bool:
        """Evict idle LRU models until the requested prefill step should fit."""
        target = int(getattr(eviction_request, "target_cap_bytes", 0) or 0)
        predicted = int(getattr(eviction_request, "predicted_transient_bytes", 0) or 0)
        request_id = str(getattr(eviction_request, "request_id", ""))
        if target <= 0 or predicted <= 0:
            return False

        evicted_any = False
        evicted_count = 0
        reclaim_attempted = False
        reclaim_freed = 0
        slots_exhausted = False
        slots_freed = 0
        ane_release_attempted = False
        ane_freed = 0
        hot_cache_attempted = False
        hot_cache_released = False
        reason = str(getattr(eviction_request, "reason", "") or "")
        async with self._lock:
            attempt = self._prefill_headroom_recurring.get(request_id, 0) + 1
            self._prefill_headroom_recurring[request_id] = attempt
            while len(self._prefill_headroom_recurring) > 512:
                self._prefill_headroom_recurring.popitem(last=False)
        # Count no-op calls too so another attempt prioritizes bank release.
        recurring = attempt > 1

        def _log_decision(
            outcome: str,
            active: int,
            footprint: int,
            hot_cache: int,
            tracked_model_memory: int,
        ) -> None:
            if ane_release_attempted:
                action = "release_ane"
            elif slots_freed:
                action = "release_offload_slots"
            elif reclaim_attempted:
                action = "reclaim_pool"
            elif evicted_any:
                action = "evict_model"
            elif hot_cache_released:
                action = "release_hot_cache"
            else:
                action = "already_fit"
            logger.info(
                "[prefill-eviction] request=%s retry=%d reason=%s "
                "action=%s outcome=%s recurring=%s mx_active=%.2fGB "
                "phys_footprint=%.2fGB hot_cache=%.2fGB model_memory=%.2fGB "
                "predicted=%.2fGB target=%.2fGB evicted=%d",
                request_id,
                attempt,
                reason,
                action,
                outcome,
                recurring,
                active / 1024**3,
                footprint / 1024**3,
                hot_cache / 1024**3,
                tracked_model_memory / 1024**3,
                predicted / 1024**3,
                target / 1024**3,
                evicted_count,
            )

        while True:
            async with self._lock:
                active = mx.get_active_memory()
                # Targets subtract the hot-cache reservation, so usage
                # excludes the hot cache, as in Scheduler._current_usage_bytes.
                hot_cache = self._hot_cache_bytes()
                footprint = max(0, _settled_phys_footprint() - hot_cache)
                # Released offload slots are part of the model's admitted size.
                tracked_memory = self._tracked_model_memory()
                model_memory = max(0, tracked_memory - slots_freed)
                current = max(active, footprint, model_memory)
                fits = current + predicted <= target
                victim = (
                    None
                    if fits
                    else self._find_lru_prefill_eviction_victim(
                        exclude_model_id=exclude_model_id
                    )
                )

            if fits:
                # Use the same sample for admission and its decision log.
                _log_decision(
                    "headroom_available", active, footprint, hot_cache, tracked_memory
                )
                return (
                    evicted_any
                    or reclaim_attempted
                    or slots_freed > 0
                    or ane_release_attempted
                    or hot_cache_released
                )

            if not reclaim_attempted and await self._release_kept_turn_caches(
                request_id
            ):
                reclaim_attempted = True
                continue

            if not recurring and not reclaim_attempted and mx.get_cache_memory():
                # Pooled buffers cost nothing to return, so they go first.
                reclaim_attempted = True
                reclaim_freed += await self._reclaim_pooled_buffers_for_prefill(
                    exclude_model_id, request_id
                )
                continue

            if not slots_exhausted:
                # The requesting model's MoE offload slots return at its next
                # decode step, so they go before cached prefixes and models.
                # Sized passes repeat until the step fits or the floor.
                released = await self._release_offload_slots_for_headroom(
                    exclude_model_id, request_id, current + predicted - target
                )
                if released:
                    slots_freed += released
                    continue
                slots_exhausted = True

            if not hot_cache_attempted:
                # Cached prefix blocks give way before any model does.
                hot_cache_attempted = True
                gain = await self._release_hot_cache_for_prefill(
                    exclude_model_id,
                    request_id,
                    current + predicted - target,
                    reason,
                )
                if gain > 0:
                    hot_cache_released = True
                    target += gain
                    continue

            if victim is None:
                # Reclaim pooled buffers first, unless this request has
                # already tried to obtain headroom in a previous callback.
                if recurring and not ane_release_attempted:
                    ane_release_attempted = True
                    ane_freed += await self._release_ane_prefill_for_headroom(
                        exclude_model_id, request_id
                    )
                    # Re-measure regardless of the reported delta: the
                    # footprint reading is process-wide, so concurrent
                    # allocation can mask a real release as 0 bytes.
                    continue
                if not reclaim_attempted:
                    # Return MLX's pooled Metal buffers (freed by
                    # finished requests but still cached, so
                    # get_phys_footprint stays high) to the OS on the
                    # requesting engine's own MLX thread, then let the
                    # loop re-measure.
                    reclaim_attempted = True
                    reclaim_freed += await self._reclaim_pooled_buffers_for_prefill(
                        exclude_model_id, request_id
                    )
                    # Re-measure regardless of the reported delta: the
                    # helper reads the process-wide MLX pool, so
                    # concurrent allocation on another engine can mask a
                    # real reclaim as 0 bytes freed. The loop re-checks
                    # the target with a fresh reading; reclaim_attempted
                    # keeps this branch from running twice.
                    continue
                if not ane_release_attempted:
                    # Last rung before giving up: shed the requesting
                    # model's own ANE prefill banks. The ANE driver wires
                    # their program weights during prefill (~7 GiB for a
                    # 27B at the default fractions) and they are purely
                    # an accelerator -- the per-module failure-latch
                    # fallback serves the same modules on GPU -- so at
                    # long context the trade is a slower-but-unthrottled
                    # prefill instead of chunks collapsing to the floor.
                    # Banks come back at the model's next load.
                    ane_release_attempted = True
                    ane_freed += await self._release_ane_prefill_for_headroom(
                        exclude_model_id, request_id
                    )
                    # Re-measure regardless of the reported delta, for
                    # the same reason as the pooled reclaim above.
                    continue
                if evicted_any:
                    logger.info(
                        "Prefill eviction for request %s stopped with no "
                        "more idle victims (current=%s, predicted=%s, "
                        "target=%s)",
                        request_id,
                        format_size(current),
                        format_size(predicted),
                        format_size(target),
                    )
                # The scheduler may still fit a smaller chunk.
                _log_decision(
                    "insufficient_headroom",
                    active,
                    footprint,
                    hot_cache,
                    tracked_memory,
                )
                return (
                    evicted_any
                    or reclaim_freed > 0
                    or slots_freed > 0
                    or ane_freed > 0
                    or hot_cache_released
                )

            logger.info(
                "Evicting idle model '%s' for prefill headroom on '%s' "
                "(request=%s, projected=%s > target=%s)",
                victim,
                exclude_model_id,
                request_id,
                format_size(current + predicted),
                format_size(target),
            )
            await self._unload_engine(victim)
            evicted_any = True
            evicted_count += 1

    def _hot_cache_bytes(self) -> int:
        budget = getattr(self._scheduler_config, "hot_cache_budget", None)
        if budget is None:
            return 0
        return max(0, int(getattr(budget, "total_bytes", 0) or 0))

    async def _release_hot_cache_for_prefill(
        self, model_id: str, request_id: str, shortfall: int, reason: str
    ) -> int:
        """Release hot cache for a prefill; return how far its target rose.

        Skips requests the scheduler does not hold yet: their prefix blocks
        are not protected (see ``Scheduler._releasable_hot_cache_credit``).
        """
        release = getattr(
            self._process_memory_enforcer, "release_hot_cache_for_prefill", None
        )
        entry = self._entries.get(model_id)
        engine = entry.engine if entry is not None else None
        scheduler = (
            self._resolve_scheduler_from_engine(engine) if engine is not None else None
        )
        limit_factor = getattr(scheduler, "_hot_cache_limit_factor", None)
        if (
            not callable(release)
            or not callable(limit_factor)
            or request_id not in getattr(scheduler, "requests", {})
        ):
            return 0
        if (
            reason == "adaptive_prefill_throttle"
            and getattr(scheduler, "_prefill_speed_priority", False) is not True
        ):
            # The throttle shrinks the chunk instead, so keep the cache.
            return 0
        factor = limit_factor()
        if factor <= 0 or shortfall <= 0:
            return 0
        released = await release(int(shortfall / factor) + 1)
        if released <= 0:
            return 0
        logger.info(
            "Released %s of hot cache for prefill request %s on '%s'",
            format_size(released),
            request_id,
            model_id,
        )
        return int(released * factor)

    @staticmethod
    def _resolve_engine_core_from_engine(engine: object) -> object | None:
        """Resolve the EngineCore owning an entry's scheduler and MLX thread."""
        if getattr(engine, "scheduler", None) is not None:
            return engine
        try:
            return engine._engine.engine  # type: ignore[attr-defined]
        except AttributeError:
            return None

    async def _reclaim_pooled_buffers_for_prefill(
        self, model_id: str, request_id: str
    ) -> int:
        """Return MLX's pooled Metal buffers to the OS; report bytes freed.

        A warm server's resident baseline creeps between requests: finished
        requests free their KV / activation arrays into MLX's buffer *cache*
        (retained for reuse) rather than handing the pages back to the OS, so
        ``get_phys_footprint`` -- the resident figure the prefill guard reads
        -- stays high even though the bytes are reclaimable.

        The clear runs on the requesting engine's own MLX thread through the
        scheduler's ``_reclaim_prefill_headroom``, which synchronizes that
        engine's generation stream under ``_mx_buffer_access_lock`` before
        clearing (issues #300, #888, #1106) -- clearing from any other thread
        could release cached buffers still referenced by in-flight
        ``mx.async_eval`` command buffers. The engine's step loop is parked
        awaiting this eviction callback, so its executor is free. A failing
        reclaim is contained (#435 class): the request is then rejected
        exactly as if nothing had been reclaimable. ``clear_cache`` releases
        only unused cached buffers, so arrays an in-flight request still
        references are never touched, and the shared hot / prefix cache is
        left intact (it is SSD-backed and reclaimed separately by the
        enforcer).

        Returns:
            Pool bytes MLX handed back to the OS (>= 0).
        """
        entry = self._entries.get(model_id)
        engine = entry.engine if entry is not None else None
        core = (
            self._resolve_engine_core_from_engine(engine)
            if engine is not None
            else None
        )
        scheduler = getattr(core, "scheduler", None)
        reclaim = getattr(scheduler, "_reclaim_prefill_headroom", None)
        executor = getattr(core, "_mlx_executor", None)
        if not callable(reclaim) or executor is None:
            # Engine mid-teardown (executor dropped at close) or an engine
            # shape without the scheduler helper: skip -- reject as before.
            return 0

        def _reclaim_on_engine_thread() -> int:
            gc.collect()
            pooled = int(mx.get_cache_memory())
            reclaim()
            return max(0, pooled - int(mx.get_cache_memory()))

        loop = asyncio.get_running_loop()
        try:
            # The footprint keeps charging the released pool for a while, so
            # report the pool bytes MLX actually returned.
            freed = await loop.run_in_executor(executor, _reclaim_on_engine_thread)
        except Exception as e:
            logger.warning(
                "Pooled-buffer reclaim failed for prefill request %s: %s",
                request_id,
                e,
            )
            return 0
        if freed > 0:
            logger.info(
                "Reclaimed %s of pooled Metal buffers for prefill request %s "
                "(no idle model to evict)",
                format_size(freed),
                request_id,
            )
        return freed

    async def _release_kept_turn_caches(self, requester: str) -> bool:
        holders = [
            model_id
            for model_id, entry in self._entries.items()
            if not self._entry_has_active_requests(entry)
            and getattr(
                self._resolve_scheduler_from_engine(entry.engine),
                "holds_kept_turn_cache",
                False,
            )
            is True
        ]
        for model_id in holders:
            logger.info(
                "Releasing the kept turn cache of '%s' for '%s'", model_id, requester
            )
            await self._reclaim_pooled_buffers_for_prefill(model_id, requester)
        return bool(holders)

    async def _release_offload_slots_for_headroom(
        self, model_id: str, request_id: str, shortfall: int
    ) -> int:
        """Release ``shortfall`` bytes of the model's MoE offload slots, rounded up
        to the next release step, on its MLX thread; return the bytes."""
        entry = self._entries.get(model_id)
        engine = entry.engine if entry is not None else None
        core = (
            self._resolve_engine_core_from_engine(engine)
            if engine is not None
            else None
        )
        scheduler = getattr(core, "scheduler", None)
        release = getattr(scheduler, "release_moe_offload_slots", None)
        executor = getattr(core, "_mlx_executor", None)
        if not callable(release) or executor is None:
            return 0
        loop = asyncio.get_running_loop()
        try:
            released = await loop.run_in_executor(
                executor, release, request_id, shortfall
            )
        except Exception as e:
            logger.warning(
                "MoE offload slot release failed for prefill request %s: %s",
                request_id,
                e,
            )
            return 0
        if released > 0:
            logger.info(
                "Released %s of MoE offload slots for prefill request %s",
                format_size(released),
                request_id,
            )
        return released

    async def _release_ane_prefill_for_headroom(
        self, model_id: str, request_id: str
    ) -> int:
        """Release the requesting model's ANE prefill banks; report bytes freed.

        The ANE driver wires the banks' program weights during every
        prefill (about 7 GiB on a 27B at the default split), which the
        admission estimate reserves on top of the KV cache at long context.
        Shedding them is safe:
        the release latches every sliced module through the existing
        per-module failure flags, so the dispatch sites fall back to stock
        GPU compute exactly as they do after a warmup failure. The banks are
        rebuilt at the model's next load.

        Runs on the requesting engine's own MLX thread; its step loop is
        parked awaiting this eviction callback, so no prefill dispatch is in
        flight while references are dropped. A failing release is contained:
        the request is then throttled exactly as if nothing had been
        releasable.

        Returns:
            Bytes handed back to the OS (``get_phys_footprint`` delta, >= 0),
            0 when nothing was released.
        """
        entry = self._entries.get(model_id)
        engine = entry.engine if entry is not None else None
        core = (
            self._resolve_engine_core_from_engine(engine)
            if engine is not None
            else None
        )
        executor = getattr(core, "_mlx_executor", None)
        model = (
            getattr(engine, "_model", None) or getattr(engine, "_vlm_model", None)
            if engine is not None
            else None
        )
        if executor is None or model is None:
            logger.info(
                "ANE bank release skipped for request %s: %s not resolvable "
                "on '%s'",
                request_id,
                "executor" if executor is None else "model object",
                model_id,
            )
            return 0
        try:
            from .patches.qwen35_ane_prefill import release_qwen35_ane_prefill
        except Exception:  # noqa: BLE001 - patch optional at runtime
            return 0

        def _release_on_engine_thread() -> tuple[int, int]:
            released, programs = release_qwen35_ane_prefill(model)
            if released:
                gc.collect()
            return released, programs

        before = get_phys_footprint()
        loop = asyncio.get_running_loop()
        try:
            released, programs = await loop.run_in_executor(
                executor, _release_on_engine_thread
            )
        except Exception as e:
            logger.warning(
                "ANE prefill bank release failed for request %s: %s",
                request_id,
                e,
            )
            return 0
        if not released:
            logger.info(
                "No ANE prefill slices to release on '%s' for request %s",
                model_id,
                request_id,
            )
            return 0
        freed = max(0, before - get_phys_footprint())
        # The load-time admission reservation priced these program weights;
        # drop it so later passes stop pausing for memory that no longer exists.
        # The next load re-prices it from the rebuilt banks.
        monitor = getattr(getattr(core, "scheduler", None), "memory_monitor", None)
        if monitor is not None and hasattr(monitor, "clear_ane_prefill_transient"):
            monitor.clear_ane_prefill_transient()
        logger.warning(
            "Released ANE prefill banks on '%s' for prefill headroom "
            "(request=%s, %d modules, %d programs, freed %s); the model "
            "serves GPU-only prefill until its next load",
            model_id,
            request_id,
            released,
            programs,
            format_size(freed),
        )
        return freed

    def _other_entries_serving(self, model_id: str) -> bool:
        """True when any other entry is serving or loading.

        Used by the settle barrier in ``_unload_engine``: the barrier's
        freed-memory check is a delta of the process-global
        ``mx.get_active_memory()`` gauge, which only measures THIS unload
        while no other engine is allocating concurrently. A loading entry
        (``is_loading=True``, ``engine`` still None) allocates weights at
        full speed, so it must count as concurrent activity too — else the
        barrier burns its rounds against a gauge that can even read
        negative and logs a bogus timeout (#2312).
        """
        # Snapshot the items: admin unload routes call _unload_engine without
        # the pool lock, so discover_models() can mutate _entries mid-iteration.
        for mid, e in list(self._entries.items()):
            if mid == model_id:
                continue
            if e.is_loading:
                return True
            if e.engine is None:
                continue
            if e.in_use > 0:
                return True
            if self._entry_has_active_requests(e):
                return True
        return False

    async def _unload_engine(self, model_id: str, *, local_only: bool = False) -> None:
        task = self._unloading_models.get(model_id)
        if task is None:
            task = asyncio.create_task(
                self._stop_and_unload_engine(
                    model_id, **({"local_only": True} if local_only else {})
                )
            )
            self._unloading_models[model_id] = task
            task.add_done_callback(lambda _: self._unloading_models.pop(model_id))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        task.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _metal_sync_clear_cache(self, model_id: str) -> None:
        """Synchronize and clear the Metal cache during unload."""

        def sync_clear() -> None:
            mx.synchronize()
            mx.clear_cache()

        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(get_mlx_executor(), sync_clear)
        except RuntimeError as e:
            if not is_command_buffer_error(e):
                raise
            exit_if_gpu_submissions_ignored(e)
            # A failed prefill can leave this error pending. MLX clears it when
            # it raises, so one retry lets the unload release its accounting.
            logger.warning(
                f"Metal command-buffer error while unloading '{model_id}': {e}; "
                f"retrying synchronize once"
            )
            await loop.run_in_executor(get_mlx_executor(), sync_clear)

    async def _stop_and_unload_engine(
        self, model_id: str, *, local_only: bool = False
    ) -> None:
        """
        Immediately stop and unload an engine with memory settle barrier.

        After stopping the engine, polls mx.get_active_memory() to verify
        Metal buffers are actually reclaimed before updating the memory
        tracking counter.

        Args:
            model_id: The model ID to unload
        """
        entry = self._entries.get(model_id)
        if not entry or entry.engine is None:
            return

        logger.info(f"Unloading model: {model_id} (immediate abort)")
        distributed = self._distributed_deployment_for_entry(entry) is not None
        # Splash, like cluster ranks, holds its memory in its own process.
        external = distributed or isinstance(entry.engine, _lazy_import('SplashEngine'))
        resident_size = self._entry_resident_size(entry)
        settle_size = (
            entry.runtime_settle_size
            if entry.runtime_settle_size is not None
            else resident_size
        )
        pre_unload_active = 0 if external else mx.get_active_memory()
        pre_unload_footprint = 0 if external else get_phys_footprint()

        if self._entry_has_active_requests(entry):
            await self._abort_requests_for_unload(entry, model_id)
            deadline = time.monotonic() + 5.0
            while (
                self._entry_has_active_requests(entry) and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.1)

        try:
            await entry.engine.stop(
                **({"local_only": True} if local_only and distributed else {})
            )
        except Exception as e:
            if distributed:
                # The supervisor raises (DistributedTeardownError) when the
                # final SIGKILL cannot be verified, so this path is now
                # reachable: keep the supervisor reachable and the planned
                # memory accounted so a later unload can retry process
                # teardown instead of releasing the budget over a live rank.
                logger.error(
                    f"Distributed teardown failed for {model_id} ({e}); "
                    "keeping the engine registered for retry",
                    exc_info=True,
                )
                self._wake_process_memory_enforcer()
                raise
            logger.warning(f"Error stopping engine for {model_id}: {e}")

        # #1595: the immediate-abort stop() above tears the engine down without the normal
        # per-request completion callbacks, so a non-streaming engine's active_requests
        # counter can leak a phantom count (a stale engine then looks permanently busy).
        # Reset it on teardown so has_active_requests() and the status API stay consistent.
        reset = getattr(entry.engine, "_reset_activity_tracking", None)
        if callable(reset):
            try:
                reset()
            except Exception as e:
                logger.warning(f"Error resetting activity counter for {model_id}: {e}")

        # Let cancelled streaming generators release their engine references
        # before gc.collect() and the Metal memory settle barrier. stop() can
        # yield while closing the core, but request cleanup may still have
        # callbacks queued when it returns.
        for _ in range(5):
            await asyncio.sleep(0)

        # Clear engine reference before settle barrier
        async with self._lock:
            entry.engine = None
            entry.last_access = 0.0
            entry.actual_size = None
            self._clear_pending_unload_locked(model_id)
            entry.runtime_settings_signature = None
            entry.runtime_ttl_seconds = None
            entry.runtime_ttl_never_expire = False
            entry.runtime_pin_override = None
            entry.runtime_max_context_window = None
            entry.runtime_estimated_size = None
            entry.runtime_settle_size = None
            entry.drafter_error = None
            entry.profile_load_failures.clear()
            entry._synced_lora_adapters = None
            entry.clear_residency_cache()

        if external:
            # Cluster weights live in supervised rank processes and Splash's
            # in its server process, not this process's Metal allocator.
            # Successful process teardown is the memory barrier; polling
            # mx.get_active_memory() here would wait against an unrelated
            # gauge and then run emergency reclaim.
            gc.collect()
            async with self._lock:
                self._current_model_memory = max(
                    0,
                    self._current_model_memory - resident_size,
                )
            kind = "distributed" if distributed else "Splash"
            logger.info(
                f"Unloaded {kind} model: {model_id}, released its process "
                f"({format_size(resident_size)} planned)"
            )
            self._wake_process_memory_enforcer()
            return

        # Force garbage collection to release memory.
        # Run mx.clear_cache on the global MLX executor to avoid concurrent
        # Metal operations with running engines. See issue #85.
        # Synchronize before clearing to prevent releasing Metal buffers
        # still referenced by in-flight command buffers. See issue #300.
        gc.collect()
        await self._metal_sync_clear_cache(model_id)

        # RAM Engram tables share MLX buffers with CPU views, so their packed
        # bytes are included in both admission and Metal unload settlement.
        # Memory settle barrier: poll actual freed memory instead of
        # trusting the cumulative _current_model_memory estimate.
        # Scale tolerance with model size: estimated_size includes a 5%
        # overhead factor (model_discovery.py) that may not be reflected in
        # actual freed memory. Use 2 GB floor for small models. See #768.
        # K2 retains its original GPU weights for decode/tails, but its extra
        # ANE admission allowance includes private storage and staging that
        # cannot be reclaimed through the MLX allocator. Check the weights;
        # release the full admission charge only after this barrier.
        settle_tolerance = max(2 * 1024**3, int(settle_size * 0.05))
        min_expected_freed = max(0, settle_size - settle_tolerance)
        settled = False
        settle_indeterminate = False
        settle_stalled = False
        last_freed: int | None = None
        for _settle_round in range(10):
            active_now = mx.get_active_memory()
            actual_freed = pre_unload_active - active_now
            # Metal can release arrays before macOS updates its footprint
            # ledger. Admission reads both, so wait for that drop too when
            # measurable; otherwise an immediate settings reload can fail 507.
            footprint_pending = (
                0 < min_expected_freed <= pre_unload_footprint
                and get_phys_footprint()
                > pre_unload_footprint - min_expected_freed
            )
            if actual_freed >= min_expected_freed and not footprint_pending:
                settled = True
                logger.debug(
                    f"Settle round {_settle_round + 1} for '{model_id}': "
                    f"freed={format_size(actual_freed)} "
                    f"(need>={format_size(min_expected_freed)}) - settled"
                )
                break
            if self._other_entries_serving(model_id):
                # actual_freed is a delta of the process-global MLX gauge,
                # so while another engine allocates (prefill/KV growth) the
                # amount freed by THIS unload is unmeasurable — the delta can
                # even read negative. Burning settle rounds here serializes
                # gc/synchronize/clear_cache against live decode for seconds,
                # under memory pressure, with the enforcer holding the pool
                # lock. Bail out instead: pre-load admission re-reads the
                # live gauge, so nothing downstream trusts this sample.
                settle_indeterminate = True
                logger.info(
                    f"Settle for '{model_id}' indeterminate under concurrent "
                    f"activity (freed={format_size(actual_freed)}, "
                    f"need>={format_size(min_expected_freed)}); skipping "
                    f"settle wait"
                )
                break
            if (
                last_freed is not None
                and actual_freed == last_freed
                and actual_freed > 0
                and not footprint_pending
            ):
                # A non-zero plateau means gc/clear_cache stopped releasing
                # memory. A zero plateau still gets the full barrier.
                settle_stalled = True
                logger.info(
                    f"Settle for '{model_id}' stalled at "
                    f"{format_size(actual_freed)} across two rounds "
                    f"(need>={format_size(min_expected_freed)}); "
                    f"skipping further settle rounds"
                )
                break
            last_freed = actual_freed
            logger.debug(
                f"Settle round {_settle_round + 1} for '{model_id}': "
                f"freed={format_size(actual_freed)} "
                f"(need>={format_size(min_expected_freed)}), "
                f"footprint_pending={footprint_pending} - retry"
            )
            await asyncio.sleep(0.5)
            gc.collect()
            await self._metal_sync_clear_cache(model_id)

        # Release memory tracking AFTER barrier
        async with self._lock:
            self._current_model_memory = max(
                0, self._current_model_memory - resident_size
            )

        if settled:
            logger.info(
                f"Unloaded model: {model_id}, "
                f"freed={format_size(actual_freed)} "
                f"(expected>={format_size(min_expected_freed)}), "
                f"active_memory: {format_size(active_now)} (settled)"
            )
        elif settle_indeterminate:
            # Settle wait skipped (logged above). Emergency reclaim is
            # deliberately skipped too: its gc + synchronize + clear_cache
            # rounds would stall the live engines that made the measurement
            # indeterminate in the first place. Recovery is not lost:
            # _wake_process_memory_enforcer() below triggers an immediate
            # enforcer re-poll, and pre-load admission re-reads the live gauge
            # alongside the tracked accumulator (the #1623 max() in
            # get_engine), so any unreleased memory stays visible to both.
            pass
        elif settle_stalled:
            # Emergency reclaim repeats the gc/clear_cache work that just stalled.
            pass
        else:
            # Barrier timed out - try emergency reclaim
            logger.warning(
                f"Settle barrier timed out for '{model_id}': "
                f"freed={format_size(actual_freed)} "
                f"(need>={format_size(min_expected_freed)})"
            )
            for _ in range(3):
                gc.collect()
                await self._metal_sync_clear_cache(model_id)
                await asyncio.sleep(1.0)
            active_after = mx.get_active_memory()
            if active_after > self._current_model_memory + 5 * 1024**3:
                logger.error(
                    f"Emergency reclaim failed for '{model_id}': "
                    f"active_memory={format_size(active_after)} "
                    f"exceeds safe threshold "
                    f"({format_size(self._current_model_memory + 5 * 1024**3)})"
                )
            else:
                logger.info(
                    f"Emergency reclaim succeeded: "
                    f"active_memory={format_size(active_after)}"
                )

        self._wake_process_memory_enforcer()

    def _finish_failed_load_reclaim_task(self, task: asyncio.Task[None]) -> None:
        self._failed_load_reclaim_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Post-failed-load reclaim task failed")

    def _schedule_failed_load_reclaim(
        self, model_id: str, pre_load_memory: int
    ) -> None:
        """Reclaim memory left behind by a failed model load.

        When a load raises partway through (e.g. weights loaded, processor
        construction failed), the weights are often reachable only via the
        propagating exception's traceback frames. Spawn a background task
        that waits briefly for the exception to be handled and dropped, then
        runs gc + synchronize + clear_cache rounds until the live memory
        reading returns near its pre-load level (or rounds are exhausted).
        """

        async def _reclaim() -> None:
            loop = asyncio.get_running_loop()
            # 2 GB slack over the pre-load level mirrors the unload settle
            # barrier's small-model tolerance floor.
            target = pre_load_memory + 2 * 1024**3
            current = 0
            for _round in range(6):
                await asyncio.sleep(0.5 if _round == 0 else 1.0)
                gc.collect()
                await loop.run_in_executor(
                    get_mlx_executor(),
                    lambda: (mx.synchronize(), mx.clear_cache()),
                )
                current = max(mx.get_active_memory(), get_phys_footprint())
                if current <= target:
                    logger.info(
                        f"Reclaimed memory after failed load of '{model_id}': "
                        f"current={format_size(current)} "
                        f"(pre-load={format_size(pre_load_memory)})"
                    )
                    self._wake_process_memory_enforcer()
                    return
            logger.warning(
                f"Post-failed-load reclaim for '{model_id}' did not settle: "
                f"current={format_size(current)} "
                f"(pre-load={format_size(pre_load_memory)}). A server restart "
                f"may be required to release the leaked memory."
            )
            self._wake_process_memory_enforcer()

        # Keep every task reachable until it finishes. Concurrent load failures
        # can overlap, and shutdown must cancel/drain all of them before the
        # process-wide MLX executor is reclaimed.
        task = asyncio.get_running_loop().create_task(
            _reclaim(), name=f"engine-failed-load-reclaim:{model_id}"
        )
        self._failed_load_reclaim_task = task
        self._failed_load_reclaim_tasks.add(task)
        task.add_done_callback(self._finish_failed_load_reclaim_task)

    @staticmethod
    async def _start_engine(engine) -> None:
        """Drain startup before stopping an engine whose acquisition was cancelled."""
        if isinstance(engine, _lazy_import('SplashEngine')):
            # Splash stops its subprocess when readiness is cancelled; do not
            # defer that cleanup until its startup timeout expires.
            await engine.start()
            return
        task = asyncio.create_task(engine.start())
        cancelled = False
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
        finally:
            if cancelled:
                # start() can own a running core while awaiting a loader thread.
                # Keep that thread alive until startup settles, then stop the
                # unregistered engine before _load_engine clears is_loading.
                with suppress(Exception, asyncio.CancelledError):
                    task.result()
                stop_task = asyncio.create_task(engine.stop())
                try:
                    while not stop_task.done():
                        with suppress(asyncio.CancelledError):
                            await asyncio.shield(stop_task)
                    stop_task.result()
                except Exception:
                    logger.warning(
                        "Error stopping engine after cancelled startup", exc_info=True
                    )
                raise asyncio.CancelledError
        task.result()

    async def _stop_uncommitted_engine(
        self, engine: Any, model_id: str, reason: str
    ) -> None:
        stop_fn = getattr(engine, "stop", None)
        if callable(stop_fn):
            try:
                stop_result = stop_fn()
                if inspect.isawaitable(stop_result):
                    stop_task = asyncio.ensure_future(stop_result)
                    while not stop_task.done():
                        with suppress(asyncio.CancelledError):
                            await asyncio.shield(stop_task)
                    stop_task.result()
            except Exception as e:
                logger.warning(f"Error stopping {reason} engine for {model_id}: {e}")
        gc.collect()
        loop = asyncio.get_running_loop()
        with suppress(asyncio.CancelledError, Exception):
            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: (mx.synchronize(), mx.clear_cache()),
            )

    async def _load_engine(
        self,
        model_id: str,
        force_lm: bool = False,
        runtime_settings: object | None = None,
    ) -> None:
        """
        Load an engine for the specified model.

        Args:
            model_id: The model ID to load
            force_lm: Force loading as BatchedEngine even for VLM models.

        Raises:
            ModelLoadingError: If model is already being loaded
        """
        async with self._lock:
            entry = self._entries[model_id]
            pre_reserved_event = self._pre_reserved_loads.pop(model_id, None)
            if (
                pre_reserved_event is not None
                and entry.load_done_event is pre_reserved_event
            ):
                load_event = pre_reserved_event
            else:
                if entry.is_loading:
                    raise ModelLoadingError(model_id)
                load_event = self._begin_loading_locked(
                    entry, self._entry_resident_size(entry)
                )

        self._wake_process_memory_enforcer(active=True)
        load_started_at = entry.loading_started_at
        load_completed = False
        entry_detached = False
        resident_size = self._entry_resident_size(entry)
        pre_load_memory = max(mx.get_active_memory(), get_phys_footprint())
        engine = None
        engine_started = False
        engine_stopped = False
        load_gate_acquired = False
        try:
            await self._load_gate.acquire()
            load_gate_acquired = True
            if self._entries.get(model_id) is not entry:
                entry_detached = True
                raise ModelLoadingError(
                    model_id,
                    f"Model '{model_id}' was removed or replaced while it "
                    "was loading; retry the request.",
                )
            if entry.abort_loading:
                logger.warning(
                    f"Model load aborted by memory enforcer before start: {model_id}"
                )
                raise ModelLoadingError(
                    model_id,
                    f"Model '{model_id}' load aborted: process memory limit exceeded",
                )

            await self._check_splash_launcher(model_id, runtime_settings)
            pre_load_memory = max(mx.get_active_memory(), get_phys_footprint())

            effective_type = entry.engine_type
            if force_lm and effective_type == "vlm":
                effective_type = "batched"
                logger.info(f"Loading model as LM (force_lm=True): {model_id}")
            else:
                logger.info(f"Loading model: {model_id}")

            # Retrieve per-model settings for post-load transforms
            model_settings = runtime_settings
            if model_settings is None and self._settings_manager is not None:
                model_settings = self._settings_manager.get_settings(model_id)
            # A status read may have logged a forced offload long before this
            # load. Log it again next to the load.
            for kind in ("qwen4_ple_ssd_offload", "deepseek_v41_engram_ssd_offload"):
                self._offload_warn_state.pop((model_id, kind), None)
            model_settings = self._effective_qwen4_model_settings(entry, model_settings)
            model_settings = self._effective_deepseek_v41_model_settings(
                entry, model_settings
            )
            hy4_engram_on_ssd = entry.config_model_type == "hy_v4_flash" and getattr(
                model_settings, "hy4_engram_ssd_offload", False
            )
            if hy4_engram_on_ssd and effective_type != "vlm":
                raise ValueError("Hy4 Engram SSD offload requires the VLM engine")
            if getattr(model_settings, "qwen35_ane_prefill_enabled", False):
                validate_ane_prefill(model_settings.to_dict(), entry.config_model_type)

            deployment = self._distributed_deployment_for_entry(entry)
            if getattr(model_settings, "lora_adapter", None) and (
                deployment is not None or effective_type not in ("batched", "vlm")
            ):
                raise ValueError(
                    "A LoRA adapter applies only to a language or vision-language "
                    f"model served on this Mac; remove it from {model_id}'s settings"
                )
            base_resident_size = self._entry_resident_size(entry)
            if (
                deployment is None
                and entry.text_only_size
                and (force_lm or entry.engine_type == "batched")
            ):
                base_resident_size = entry.text_only_size
            resident_size = self._entry_runtime_resident_size(
                entry,
                model_settings,
                base_size=base_resident_size,
            )
            entry.runtime_estimated_size = resident_size
            entry.runtime_settle_size = self._entry_runtime_resident_size(
                entry,
                model_settings,
                base_size=base_resident_size,
                include_ane_reservation=False,
            )

            # Wire the correct model_id / model_path into the shared scheduler
            # config so every engine (Batched/VLM/Embedding) sees the
            # right values when it builds `SchedulerConfig` internally.
            self._scheduler_config.model_name = model_id
            self._scheduler_config.model_path = entry.model_path

            # Native MTP forces LM-only dispatch even for VLM models. Vision
            # encoder weights are ignored because the patched mtp_forward only
            # exists on the language model path. mtp_enabled was already
            # validated as mutually exclusive with dflash in
            # metal-knowledge: with the mlx-vlm runtime MTP patch (see
            # omlx/patches/mlx_vlm_mtp/qwen35_moe_vlm_runtime.py) VLM models
            # can run MTP natively while keeping vision intact. The old
            # force-LM-dispatch shortcut here is obsolete for patched
            # model families; let VLMBatchedEngine handle MTP-enabled VLMs.
            pass

            # An external engine replaces every in-process engine.
            engine = self._external_engine_for(entry, model_settings, effective_type)
            transformers = self._uses_transformers(
                entry, model_settings, effective_type
            )
            if transformers:
                # mlx: mx.get_active_memory() does not count PyTorch MPS buffers.
                entry.runtime_settle_size = 0
            deployment = deployment if effective_type in _CLUSTER_ENGINE_TYPES else None
            # Decision models never decode, so speculative decoding settings
            # saved for the same checkpoint do not apply.
            if (
                engine is None
                and deployment is None
                and model_settings is not None
                and effective_type != "decision"
            ):
                dflash_enabled = getattr(model_settings, "dflash_enabled", False)
                dflash_draft = _lazy_import('dflash_draft_for')(model_settings, entry.model_path)
                if dflash_enabled and self._entry_is_diffusion_model(entry):
                    logger.warning(
                        "DFlash is not supported for diffusion models; "
                        "loading %s with its native VLM engine",
                        model_id,
                    )
                elif dflash_enabled and not dflash_draft:
                    logger.warning(
                        "DFlash enabled for %s but no draft model is set; "
                        "loading without DFlash. Set dflash_draft_model to "
                        "enable it.",
                        model_id,
                    )
                elif dflash_enabled and not _lazy_import('dflash_batched_supported')(
                    entry.config_model_type, effective_type
                ):
                    logger.warning(
                        "DFlash is not supported for %s (model_type=%s, "
                        "engine=%s); loading without DFlash",
                        model_id,
                        entry.config_model_type,
                        effective_type,
                    )
                elif dflash_enabled:
                    # The drafter is attached after start below.
                    logger.info(
                        "DFlash enabled for %s as a batched drafter, draft=%s",
                        model_id,
                        dflash_draft,
                    )

            # Per-model trust_remote_code (security opt-in, issue #926).
            # When unset, defaults to False -- repos with custom modeling_*.py
            # will fail to load until the user explicitly toggles this on
            # in the admin UI's model settings modal.
            trc = (
                bool(getattr(model_settings, "trust_remote_code", False))
                if model_settings
                else False
            )

            async def prefill_eviction_callback(
                eviction_request: object,
                *,
                _model_id: str = model_id,
            ) -> bool:
                return await self._evict_idle_lru_for_prefill(
                    exclude_model_id=_model_id,
                    eviction_request=eviction_request,
                )

            llm_engine_kwargs = {
                "model_name": entry.model_path,
                "trust_remote_code": trc,
                "scheduler_config": self._scheduler_config,
                "model_settings": model_settings,
                "prefill_eviction_callback": prefill_eviction_callback,
            }

            async def _fallback_start(
                fallback_cls: type, start_error: Exception, warn_msg: str, err_prefix: str
            ) -> object:
                nonlocal engine
                logger.warning(warn_msg, model_id, start_error)
                try:
                    await engine.stop()
                except Exception:
                    pass
                engine = None
                _clear_traceback_locals(start_error)
                gc.collect()
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    get_mlx_executor(),
                    lambda: (mx.synchronize(), mx.clear_cache()),
                )
                fallback_engine = fallback_cls(**llm_engine_kwargs)
                if self._supports_shared_lora(entry):
                    fallback_engine._initial_lora_adapters = self._lora_adapter_set(
                        model_id, model_settings
                    )
                try:
                    await self._start_engine(fallback_engine)
                except Exception as fallback_error:
                    raise RuntimeError(
                        f"{err_prefix}: {fallback_error}"
                    ) from start_error
                return fallback_engine

            # Create engine based on engine type
            if engine is None:
                if deployment is not None:
                    from .engine.distributed import DistributedBatchedEngine

                    deployment = replace(
                        deployment,
                        trust_remote_code=trc,
                    )
                    engine = DistributedBatchedEngine(
                        deployment,
                        enable_thinking=getattr(
                            model_settings, "enable_thinking", None
                        ),
                        model_settings=model_settings,
                        vision_checkpoint=entry.model_type == "vlm",
                        config_model_type=entry.config_model_type,
                    )
                    logger.info(
                        "Distributed inference enabled for %s: ranks=%d "
                        "backend=%s plan=%s",
                        model_id,
                        deployment.world_size,
                        deployment.backend,
                        deployment.plan_hash[:16],
                    )
                elif transformers and effective_type in ("batched", "vlm"):
                    engine = _lazy_import('TransformersLLMEngine')(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        scheduler_config=self._scheduler_config,
                    )
                elif effective_type == "embedding":
                    engine = _lazy_import('EmbeddingEngine')(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        scheduler_config=self._scheduler_config,
                        audio_enabled=bool(
                            getattr(model_settings, "embedding_audio_enabled", False)
                        ),
                        audio_max_seconds=getattr(
                            model_settings, "embedding_audio_max_seconds", None
                        ),
                        transformers=transformers,
                    )
                elif effective_type == "reranker":
                    engine = _lazy_import('RerankerEngine')(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        transformers=transformers,
                    )
                elif effective_type == "decision":
                    engine = _lazy_import('DecisionEngine')(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        scheduler_config=self._scheduler_config,
                    )
                elif effective_type == "vlm":
                    engine = _lazy_import('VLMBatchedEngine')(**llm_engine_kwargs)
                elif entry.engine_type == "audio_stt":
                    engine = _lazy_import('STTEngine')(model_name=entry.model_path)
                elif entry.engine_type == "audio_tts":
                    engine = _lazy_import('TTSEngine')(model_name=entry.model_path)
                elif entry.engine_type == "audio_sts":
                    engine = _lazy_import('STSEngine')(
                        model_name=entry.model_path,
                        config_model_type=entry.config_model_type,
                    )
                else:
                    engine = _lazy_import("BatchedEngine")(**llm_engine_kwargs)

            initial_lora_adapters: tuple[str, ...] = ()
            if self._supports_shared_lora(entry) and effective_type in (
                "batched",
                "vlm",
            ):
                initial_lora_adapters = self._lora_adapter_set(model_id, model_settings)
                if hasattr(engine, "_apply_post_offload_weight_transforms"):
                    engine_obj: Any = engine
                    engine_obj._initial_lora_adapters = initial_lora_adapters

            if isinstance(engine, _lazy_import('SplashEngine')):
                self._starting_external[model_id] = engine
            early_helper = hasattr(
                type(engine), "prefill_helper"
            ) and self._start_prefill_helper_early(entry, model_settings)
            try:
                await self._start_engine(engine)
                if isinstance(engine, _lazy_import('SplashEngine')):
                    await self._fit_splash_context(entry, model_settings, engine)
            except Exception as start_error:
                if isinstance(engine, _lazy_import('SplashEngine')):
                    await engine.stop()
                    raise
                if transformers and (
                    version := latest_transformers(
                        get_global_settings().base_path
                    ).active_version
                ):
                    raise RuntimeError(
                        f"{start_error}. The server runs the downloaded transformers "
                        f"{version}; turning off Use latest transformers in Settings "
                        "> Integrations and restarting the server may fix this"
                    ) from start_error
                if hy4_engram_on_ssd or transformers or deployment is not None:
                    raise
                if force_lm and entry.engine_type == "vlm":
                    engine = await _fallback_start(
                        _lazy_import('VLMBatchedEngine'),
                        start_error,
                        "LM loading failed for VLM model %s (force_lm=True), "
                        "falling back to VLM engine: %s",
                        f"LM load failed (force_lm=True): {start_error}; VLM fallback also failed",
                    )
                    logger.info(
                        f"Successfully loaded {model_id} as VLM "
                        f"(fallback from force_lm)"
                    )
                elif entry.engine_type == "vlm" and self._has_mlx_lm_path(entry):
                    engine = await _fallback_start(
                        _lazy_import('BatchedEngine'),
                        start_error,
                        "VLM loading failed for %s, falling back to LLM: %s",
                        f"VLM load failed: {start_error}; LLM fallback also failed",
                    )
                    entry.model_type = "llm"
                    entry.engine_type = "batched"
                    effective_type = "batched"
                    logger.info(
                        f"Successfully loaded {model_id} as LLM (fallback from VLM)"
                    )
                else:
                    raise
            finally:
                self._starting_external.pop(model_id, None)
                if early_helper and getattr(engine, "prefill_helper", None) is None:
                    # No loaded model will take the started helper over.
                    prepare_prefill_helper(entry.model_path, None, None, None)

            engine_started = True

            # Check if memory enforcer requested abort during loading
            if entry.abort_loading:
                logger.warning(f"Model load aborted by memory enforcer: {model_id}")
                engine_stopped = True
                await self._stop_uncommitted_engine(engine, model_id, "aborted")
                raise ModelLoadingError(
                    model_id,
                    f"Model '{model_id}' load aborted: process memory limit exceeded",
                )

            self._validate_llm_engine_ready(model_id, engine)
            if isinstance(engine, _lazy_import('SplashEngine')) and engine.reserved_bytes() > 0:
                # Splash may grow into the whole budget it planned, so the
                # pool counts that instead of the weights estimate.
                resident_size = engine.reserved_bytes()
                entry.runtime_estimated_size = resident_size
                entry.runtime_settle_size = resident_size

            # Batched DFlash: load the block drafter and attach it to the
            # Lightning MTP verify path. Fail-soft like the VLM MTP drafter.
            drafter_error: str | None = None
            drafter_id = _lazy_import('dflash_draft_for')(model_settings, entry.model_path)
            if (
                drafter_id
                and not transformers
                and _lazy_import('dflash_batched_supported')(entry.config_model_type, effective_type)
                and hasattr(engine, "set_dflash_drafter")
            ):
                drafter_entry = self._entries.get(drafter_id)
                drafter_path = drafter_entry.model_path if drafter_entry else drafter_id

                def _load_dflash_sync(path: str = drafter_path):
                    return _lazy_import('load_dflash_drafter')(
                        path,
                        engine.prepare_dflash_target(),
                        tokenizer=engine.tokenizer,
                        block_size=getattr(model_settings, "dflash_block_size", None),
                        quant_enabled=dflash_draft_quant_on(model_settings),
                        quant_bits=int(
                            getattr(model_settings, "dflash_draft_quant_weight_bits", 0)
                            or 4
                        ),
                        quant_group_size=int(
                            getattr(model_settings, "dflash_draft_quant_group_size", 0)
                            or 64
                        ),
                        verify_mode=getattr(model_settings, "dflash_verify_mode", None),
                        window_size=getattr(
                            model_settings, "dflash_draft_window_size", None
                        ),
                    )

                loop = asyncio.get_running_loop()
                try:
                    drafter = await loop.run_in_executor(
                        get_mlx_executor(), _load_dflash_sync
                    )
                except Exception as e:
                    logger.warning(
                        f"DFlash drafter load raised for {model_id} "
                        f"(drafter={drafter_id}): {e} -- toggle ignored"
                    )
                    drafter_error = f"DFlash drafter ({drafter_id}): {e}"
                    drafter = None
                if drafter is not None:
                    engine.set_dflash_drafter(drafter)

            # MiniMax M3.1 bundles its DSpark draft in dspark/; Lightning MTP
            # runs it through the same block-drafter verify path.
            if (
                model_settings is not None
                and not transformers
                and getattr(model_settings, "mtp_enabled", False)
                and entry.config_model_type in ("minimax_m3", "minimax_m3_vl")
                and hasattr(engine, "set_dflash_drafter")
            ):
                dspark_path = _lazy_import('bundled_dspark_path')(entry.model_path)
                fixed = getattr(model_settings, "mtp_fixed_depth", None)
                depth = fixed or getattr(model_settings, "mtp_adaptive_max_depth", None)
                if dspark_path is not None:
                    try:
                        drafter = await asyncio.get_running_loop().run_in_executor(
                            get_mlx_executor(),
                            _lazy_import('load_minimax_dspark_drafter'),
                            dspark_path,
                            engine.vlm_model,
                            depth,
                            bool(fixed),
                        )
                    except Exception as e:
                        logger.warning(
                            f"MiniMax DSpark drafter load raised for {model_id}: "
                            f"{e} -- Lightning MTP stays off"
                        )
                        drafter_error = f"MiniMax DSpark drafter: {e}"
                    else:
                        engine.set_dflash_drafter(drafter)

            # Inkling 2 bundles its DSpark draft as mtp.safetensors.
            if (
                model_settings is not None
                and not transformers
                and getattr(model_settings, "mtp_enabled", False)
                and entry.config_model_type in INKLING2_MODEL_TYPES
                and hasattr(engine, "prepare_dflash_target")
            ):
                draft_path = bundled_inkling2_dspark_path(entry.model_path)
                fixed = getattr(model_settings, "mtp_fixed_depth", None)
                depth = fixed or getattr(model_settings, "mtp_adaptive_max_depth", None)
                if draft_path is not None:
                    try:
                        drafter = await asyncio.get_running_loop().run_in_executor(
                            get_mlx_executor(),
                            load_inkling2_dspark_drafter,
                            entry.model_path,
                            engine.prepare_dflash_target(),
                            depth,
                            bool(fixed),
                        )
                    except Exception as e:
                        logger.warning(
                            f"Inkling 2 DSpark drafter load raised for {model_id}: "
                            f"{e} -- Lightning MTP stays off"
                        )
                        drafter_error = f"Inkling 2 DSpark drafter: {e}"
                    else:
                        engine.set_dflash_drafter(drafter)

            # VLM MTP: load MTP drafter (gemma4_assistant or qwen3_5_mtp) and attach to engine.
            # Fail-soft -- drafter load issues never block the target engine.
            if (
                model_settings is not None
                and getattr(model_settings, "vlm_mtp_enabled", False)
                and getattr(model_settings, "vlm_mtp_draft_model", None)
                and hasattr(engine, "set_vlm_mtp_drafter")
            ):
                drafter_id = model_settings.vlm_mtp_draft_model
                drafter_entry = self._entries.get(drafter_id)
                drafter_path = drafter_entry.model_path if drafter_entry else drafter_id

                def _load_drafter_sync(path: str = drafter_path):
                    from .speculative.vlm_mtp import load_vlm_mtp_drafter

                    return load_vlm_mtp_drafter(path)

                loop = asyncio.get_running_loop()
                try:
                    drafter = await loop.run_in_executor(
                        get_mlx_executor(), _load_drafter_sync
                    )
                except Exception as e:
                    logger.warning(
                        f"VLM MTP drafter load raised for {model_id} "
                        f"(drafter={drafter_id}): {e} -- toggle ignored"
                    )
                    drafter_error = f"VLM MTP drafter ({drafter_id}): {e}"
                    drafter = None
                if drafter is not None:
                    engine.set_vlm_mtp_drafter(drafter)
                    logger.info(f"VLM MTP enabled for {model_id}, drafter={drafter_id}")
                else:
                    if drafter_error is None:
                        drafter_error = f"VLM MTP drafter ({drafter_id}) failed to load"
                    logger.warning(
                        f"VLM MTP toggle on for {model_id} but drafter "
                        f"load failed; toggle ignored"
                    )

            # Keep the requested construction variant as the reuse key. DFlash
            # and VLM MTP are fail-soft: either can leave a normal engine in
            # place. Recording that effective engine as a different variant
            # makes the next identical concurrent request attempt a reload and
            # fail with ModelBusyError before it reaches the scheduler (#2406).
            runtime_sig = self._engine_runtime_signature(model_id, model_settings)

            # Release intermediate Metal buffers from model loading.
            # mlx_lm.load() creates large temporaries (weight transforms,
            # quantization intermediates) that stay in the Metal buffer pool
            # because mx.set_cache_limit(total_mem) prevents automatic release.
            # Without this, memory stays at ~2x model size until the first
            # inference request triggers a clear. (#429)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: (mx.synchronize(), mx.clear_cache()),
            )

            post_load_memory = max(mx.get_active_memory(), get_phys_footprint())
            observed_delta = max(0, post_load_memory - pre_load_memory)
            if isinstance(engine, _lazy_import("SplashEngine")):
                # The weights live in the Splash process, not this one.
                observed_delta = 0

            # Re-acquire self._lock to verify entry identity and abort state
            # before committing the engine and moving reserved bytes into
            # _current_model_memory.
            aborted_before_commit = False
            async with self._lock:
                if self._entries.get(model_id) is not entry:
                    entry_detached = True
                elif entry.abort_loading:
                    aborted_before_commit = True
                else:
                    entry.runtime_settings_signature = runtime_sig
                    entry.actual_size = observed_delta or resident_size
                    entry.engine = engine
                    entry.drafter_error = drafter_error
                    raw_adapter_failures = getattr(
                        engine, "adapter_load_failures", None
                    )
                    entry.profile_load_failures = (
                        self._map_profile_load_failures(model_id, raw_adapter_failures)
                        if isinstance(raw_adapter_failures, dict)
                        else {}
                    )
                    entry._synced_lora_adapters = (
                        initial_lora_adapters
                        if self._supports_shared_lora(entry)
                        else None
                    )
                    entry.last_access = time.time()
                    self._release_load_reservation_locked(entry)
                    self._current_model_memory += resident_size
                    load_completed = True
                    self._clear_load_failure(entry)
                    self._ensure_gpu_keep_warm_task()

            if entry_detached:
                logger.warning(
                    f"Registry entry for '{model_id}' changed during load; "
                    f"releasing the freshly loaded engine "
                    f"({format_size(resident_size)})"
                )
                engine_stopped = True
                await self._stop_uncommitted_engine(engine, model_id, "orphaned")
                raise ModelLoadingError(
                    model_id,
                    f"Model '{model_id}' was removed or replaced while it "
                    "was loading; the loaded engine was released. Retry "
                    "the request.",
                )

            if aborted_before_commit:
                logger.warning(f"Model load aborted by memory enforcer: {model_id}")
                engine_stopped = True
                await self._stop_uncommitted_engine(engine, model_id, "aborted")
                raise ModelLoadingError(
                    model_id,
                    f"Model '{model_id}' load aborted: process memory limit exceeded",
                )

            if self._process_memory_enforcer is not None:
                self._process_memory_enforcer._propagate_memory_limit()

            logger.info(
                f"Loaded model: {model_id} "
                f"(actual: {format_size(entry.actual_size)}, "
                f"local estimate: {format_size(resident_size)}, "
                f"full model: {format_size(entry.estimated_size)}, "
                f"total: {format_size(self._current_model_memory)})"
            )
        except asyncio.CancelledError:
            if not load_completed:
                if engine is not None and engine_started and not engine_stopped:
                    engine_stopped = True
                    await self._stop_uncommitted_engine(engine, model_id, "cancelled")
                self._schedule_failed_load_reclaim(model_id, pre_load_memory)
            raise
        except Exception as exc:
            if not load_completed and engine is not None and not engine_stopped:
                engine_stopped = True
                await self._stop_uncommitted_engine(engine, model_id, "failed")
            # A failed load can leave tens of GB of just-loaded weights
            # reachable only through the propagating exception's traceback
            # frames (loader-internal locals). Running gc/clear_cache
            # synchronously here is useless -- the exception is still alive
            # in the caller. Schedule a deferred reclaim that runs after the
            # exception has been handled and dropped, so the buffers are
            # actually released; otherwise the process footprint stays
            # inflated and the memory-ceiling admission check rejects all
            # subsequent loads until a server restart.
            self._schedule_failed_load_reclaim(model_id, pre_load_memory)
            if (
                not entry.abort_loading
                and not entry_detached
                and is_metal_out_of_memory(exc)
            ):
                # Depends on what else is resident, so do not cache it: a retry
                # after memory is freed can succeed with the same files.
                logger.exception(
                    "Model load for '%s' ran out of Metal memory", model_id
                )
                raise InsufficientMemoryError(
                    required=resident_size,
                    current=pre_load_memory,
                    message=(
                        f"Model '{model_id}' ran out of GPU memory while "
                        f"loading: {exc}. Free memory (for example, unload "
                        "another model) and retry."
                    ),
                ) from exc
            if not entry.abort_loading and not entry_detached:
                self._mark_load_failure(entry, exc)
                logger.exception(
                    "Model load failed for '%s'; caching failure until next discovery refresh",
                    model_id,
                )
                raise ModelUnavailableError(
                    model_id,
                    f"Model '{model_id}' failed to load: {entry.load_failure_message}. "
                    "Reload models after fixing the files to retry.",
                ) from exc
            raise
        finally:
            if load_completed and load_started_at is not None and resident_size > 0:
                elapsed = max(0.0, time.monotonic() - load_started_at)
                size_gb = resident_size / (1024**3)
                if size_gb > 0 and elapsed > 0:
                    sample = elapsed / size_gb
                    if self._load_seconds_per_gb_ema is None:
                        self._load_seconds_per_gb_ema = sample
                    else:
                        self._load_seconds_per_gb_ema = (
                            self._load_seconds_per_gb_ema * 0.9 + sample * 0.1
                        )
                    self._load_time_observations += 1
                    logger.debug(
                        f"Observed model load speed: {sample:.2f}s/GB "
                        f"for {model_id} ({elapsed:.1f}s, "
                        f"{format_size(resident_size)} local); "
                        f"EMA={self._load_seconds_per_gb_ema:.2f}s/GB"
                    )
            if load_gate_acquired:
                self._load_gate.release()
            cancelled_during_cleanup = False
            while True:
                try:
                    await self._lock.acquire()
                    break
                except asyncio.CancelledError:
                    cancelled_during_cleanup = True
            try:
                self._finish_loading_locked(
                    entry,
                    load_completed=load_completed,
                    load_event=load_event,
                )
            finally:
                self._lock.release()
            self._wake_process_memory_enforcer()
            if cancelled_during_cleanup:
                raise asyncio.CancelledError

    async def preload_pinned_models(self) -> None:
        """
        Preload all pinned models at startup.

        This ensures pinned models are always available.
        """
        pinned_models = [
            model_id for model_id, e in self._entries.items() if e.is_pinned
        ]

        for model_id in pinned_models:
            try:
                logger.info(f"Preloading pinned model: {model_id}")
                await self.get_engine(model_id)
            except Exception as e:
                logger.error(f"Failed to preload pinned model {model_id}: {e}")

    async def shutdown(self) -> None:
        """Shutdown all engines gracefully."""
        self._shutting_down = True
        await self._stop_gpu_keep_warm()
        reclaim_tasks = tuple(self._failed_load_reclaim_tasks)
        for task in reclaim_tasks:
            task.cancel()
        if reclaim_tasks:
            await asyncio.gather(*reclaim_tasks, return_exceptions=True)
        self._failed_load_reclaim_tasks.clear()
        self._failed_load_reclaim_task = None
        pending_tasks = tuple(self._pending_unload_tasks.values())
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        await self._drain_lease_release_tasks()
        async with self._lock:
            loaded_ids = [
                model_id
                for model_id, entry in self._entries.items()
                if entry.engine is not None
            ]
        for model_id in loaded_ids:
            try:
                await self._unload_engine(model_id)
            except Exception as e:
                logger.error(f"Error unloading {model_id} during shutdown: {e}")

        shutdown_mlx_executor()
        logger.info("Engine pool shutdown complete")

    def get_status(self) -> dict:
        """
        Get pool status for monitoring endpoints.

        Returns:
            Dictionary with pool status information
        """
        models = []
        for mid, e in sorted(self._entries.items()):
            deployment = self._distributed_deployment_for_entry(e)
            actual_size = e.actual_size
            external_engine = None
            if isinstance(e.engine, _lazy_import('SplashEngine')):
                # Report the live footprint of the Splash process group.
                external_engine = "splash"
                actual_size = e.engine.process_memory_bytes() or actual_size
            models.append(
                {
                    "id": mid,
                    "model_path": e.model_path,
                    "loaded": e.engine is not None,
                    "is_loading": e.is_loading,
                    "loading_started_at": e.loading_started_at,
                    "estimated_size": e.estimated_size,
                    "resident_estimated_size": self._entry_resident_size(e),
                    "text_only_size": e.text_only_size,
                    "distributed": deployment is not None,
                    "cluster": (
                        self._cluster_status_payload(deployment)
                        if deployment is not None
                        else None
                    ),
                    "actual_size": actual_size,
                    "external_engine": external_engine,
                    "pinned": e.effective_is_pinned,
                    "engine_type": e.engine_type,
                    "model_type": e.model_type,
                    "config_model_type": e.config_model_type,
                    "realtime_stt": is_realtime_stt_model(
                        e.model_type, e.config_model_type
                    ),
                    # d1 decision checkpoints share lfm3_omni but run on the decision engine.
                    "realtime_voice": e.engine_type == "vlm" and e.realtime_voice,
                    "model_context_length": e.model_context_length,
                    "is_helper": e.is_helper,
                    "thinking_default": e.thinking_default,
                    "preserve_thinking_default": e.preserve_thinking_default,
                    "reasoning_efforts": e.reasoning_efforts,
                    "source_type": e.source_type,
                    "source_repo_id": e.source_repo_id,
                    "model_format": e.model_format,
                    "source_path": e.source_path,
                    "sym_block": e.sym_block,
                    "drafter_error": e.drafter_error,
                    "profile_load_failures": dict(e.profile_load_failures),
                    "last_access": e.last_access if e.last_access > 0 else None,
                }
            )
        return {
            "final_ceiling": self._current_ceiling(),
            "current_model_memory": self._current_model_memory,
            "model_count": len(self._entries),
            "loaded_count": sum(
                1 for e in self._entries.values() if e.engine is not None
            ),
            "load_seconds_per_gb_estimate": self._load_seconds_per_gb_ema,
            "load_time_observations": self._load_time_observations,
            "models": models,
        }

    @staticmethod
    def _cluster_status_payload(deployment: ClusterDeployment) -> dict:
        """Badge/cluster topology summary for dashboard model rows."""

        world_size = deployment.world_size
        tensor_parallel_size = deployment.tensor_parallel_size
        return {
            "deployment_id": deployment.deployment_id,
            "world_size": world_size,
            "tensor_parallel_size": tensor_parallel_size,
            "pipeline_stages": world_size // tensor_parallel_size,
            "strategy": (
                "tensor"
                if tensor_parallel_size == world_size
                else "pipeline"
                if tensor_parallel_size == 1
                else "hybrid"
            ),
            "backend": str(deployment.backend),
            "target_context_tokens": deployment.target_context_tokens,
            "profile": deployment.execution.profile,
        }

    _REQUEST_UNLOAD_REASON = _REQUEST_UNLOAD_REASON

    async def apply_request_residency(
        self,
        model_id: str | None,
        residency_seconds: int | None,
    ) -> None:
        """Apply a per-request keep_alive / ttl residency override to a loaded model."""
        if model_id is None or residency_seconds is None:
            return

        claimed = False
        async with self._lock:
            entry = self._entries.get(model_id)
            if entry is None or entry.engine is None:
                return

            if residency_seconds > 0:
                entry.runtime_ttl_seconds = residency_seconds
                entry.runtime_ttl_never_expire = False
                self._clear_pending_unload_locked(
                    model_id,
                    priority=PendingUnloadPriority.REQUEST_RESIDENCY,
                )
                return

            if residency_seconds == -1:
                entry.runtime_ttl_seconds = None
                entry.runtime_ttl_never_expire = True
                self._clear_pending_unload_locked(
                    model_id,
                    priority=PendingUnloadPriority.REQUEST_RESIDENCY,
                )
                return

            if residency_seconds == 0:
                if entry.effective_is_pinned:
                    return
                entry.runtime_ttl_never_expire = False
                entry.runtime_ttl_seconds = 0
                marked = self._mark_pending_unload_locked(
                    model_id,
                    self._REQUEST_UNLOAD_REASON,
                    abort_requested=False,
                    allow_pinned=False,
                )
                if marked:
                    claimed = self._claim_pending_unload_locked(model_id)
                    if not claimed and entry.in_use == 0:
                        self._schedule_pending_unload_locked(model_id)

        if claimed:
            await self._unload_engine(model_id)

    async def check_ttl_expirations(
        self,
        settings_manager: ModelSettingsManager,
        global_idle_timeout_seconds: int | None = None,
    ) -> list[str]:
        """Check and unload models that have exceeded their TTL.

        Pinned models are skipped (TTL is ignored for pinned models).
        Models with active requests are skipped and their last_access is refreshed.
        Suppressed during benchmark runs via _suppress_ttl flag.

        Args:
            settings_manager: The settings manager to read TTL values from.
            global_idle_timeout_seconds: Global idle timeout fallback (None = no global TTL).

        Returns:
            List of model IDs that were unloaded.
        """
        if self._suppress_ttl:
            return []

        now = time.time()
        expired: list[str] = []

        async with self._lock:
            candidate_ids = list(self._entries.keys())

        for model_id in candidate_ids:
            should_unload = False
            async with self._lock:
                entry = self._entries.get(model_id)
                if (
                    entry is None
                    or entry.engine is None
                    or entry.is_loading
                    or model_id in self._unloading_models
                    or entry.effective_is_pinned
                    or entry.runtime_ttl_never_expire
                ):
                    continue

                if entry.runtime_ttl_seconds is not None:
                    effective_ttl: int | None = entry.runtime_ttl_seconds
                else:
                    settings = settings_manager.get_settings(model_id)
                    effective_ttl = settings.ttl_seconds
                if effective_ttl is None:
                    effective_ttl = global_idle_timeout_seconds
                if effective_ttl is None:
                    continue

                idle_time = now - entry.last_access
                if idle_time < effective_ttl:
                    continue

                # Check if model has active requests
                has_active = entry.engine.has_active_requests() or entry.in_use > 0

                if has_active:
                    entry.last_access = now
                    continue

                logger.info(
                    f"TTL expired for model '{model_id}' "
                    f"(idle {idle_time:.0f}s > ttl {effective_ttl}s)"
                )
                should_unload = True

            if should_unload:
                await self._unload_engine(model_id)
                expired.append(model_id)

        if self.single_model_mode:
            async with self._lock:
                latest = self._entries.get(self._latest_model_id)
                latest_id = (
                    latest.model_id
                    if latest is not None and latest.engine is not None
                    else None
                )
            if latest_id is not None:
                expired += await self._unload_idle_models_except(latest_id)

        return expired
