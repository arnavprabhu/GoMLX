# SPDX-License-Identifier: Apache-2.0
"""
OpenAI-compatible API server for oMLX.

This module provides a FastAPI server that exposes an OpenAI-compatible
API for LLM inference using MLX on Apple Silicon.

Features:
- Multi-model serving with LRU-based memory management
- Continuous batching for high throughput
- Paged KV cache with prefix sharing
- OpenAI-compatible chat/completions API
- Anthropic Messages API compatibility
- Streaming responses
- MCP (Model Context Protocol) tool integration
- Tool calling (Qwen/Llama formats)
- Structured output (JSON schema validation)

Usage:
    # Multi-model serving
    omlx serve --model-dir /path/to/models --max-model-memory 32GB

    # With pinned models
    omlx serve --model-dir /path/to/models --max-model-memory 48GB --pin llama-3b,qwen-7b

    # With MCP tools
    omlx serve --model-dir /path/to/models --max-model-memory 32GB --mcp-config mcp.json

The server provides:
    - POST /v1/completions - Text completions
    - POST /v1/chat/completions - Chat completions
    - POST /v1/messages - Anthropic Messages API
    - POST /v1/responses - OpenAI Responses API (Codex compatibility)
    - GET /v1/models - List available models (with load status)
    - GET /health - Health check
    - GET /v1/mcp/tools - List MCP tools
    - GET /v1/mcp/servers - MCP server status
    - POST /v1/mcp/execute - Execute MCP tool
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Optional, Union
from weakref import WeakKeyDictionary

if TYPE_CHECKING:
    from .engine import (
        BaseEngine,
        DecisionEngine,
        EmbeddingEngine,
        GenerationOutput,
        RerankerEngine,
    )
    from .model_settings import ModelSettingsManager

import anyio
import pydantic_core
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi import Request as FastAPIRequest
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from omlx._lazy import make_lazy_exports
from omlx._version import __version__

from .admin.routes import LoadModelRequest, load_model_with_overrides
from .api.anthropic_models import (
    MessagesRequest as AnthropicMessagesRequest,
)
from .api.anthropic_models import (
    TokenCountRequest,
    TokenCountResponse,
)
from .api.anthropic_utils import (
    convert_anthropic_to_internal,
    convert_anthropic_to_internal_harmony,
    convert_anthropic_tools_to_internal,
    convert_internal_to_anthropic_response,
    create_content_block_start_event,
    create_content_block_stop_event,
    create_error_event,
    create_input_json_delta_event,
    create_message_delta_event,
    create_message_start_event,
    create_message_stop_event,
    create_text_delta_event,
    create_thinking_delta_event,
    is_auto_mode_classifier_request,
    map_finish_reason_to_stop_reason,
    request_has_cache_control,
)
from .api.anthropic_web_search import maybe_handle_anthropic_web_search
from .api.body_limit import RequestBodySizeLimitMiddleware
from .api.decisions_models import DecisionRequest
from .api.embedding_models import EmbeddingRequest
from .api.embedding_utils import (
    encode_embedding_base64,
    find_non_finite_embeddings,
    normalize_embedding_items,
    normalize_input,
    truncate_embedding,
)
from .api.grammar import (
    compile_mistral5_grammar,
    compile_qwen4_grammar,
    forced_tool_call_format,
    with_tool_call_alternative,
)
from .api.markitdown import (
    MARKITDOWN_MODEL_ID,
    MarkItDownRequestError,
    convert_messages_to_markdown_async,
    is_markitdown_model,
    markitdown_model_visible,
    preprocess_markitdown_file_parts_async,
    request_has_file_parts,
    stream_messages_to_markdown_async,
)
from .api.mcp_routes import router as mcp_router
from .api.mcp_routes import set_mcp_manager_getter, set_mcp_tools_exposed_getter
from .api.ollama_routes import router as ollama_router
from .api.ollama_utils import ollama_model_id_candidates

# Import from new modular API
from .api.openai_models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    ClaudeTierModelInfo,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionTokensDetails,
    DetokenizeRequest,
    DetokenizeResponse,
    Message,
    ModelInfo,
    PromptTokensDetails,
    TokenizeChatRequest,
    TokenizeRequest,
    TokenizeResponse,
    TopLogprob,
    Usage,
)
from .api.parser_tool_calls import (
    convert_parser_tool_calls as _convert_parser_tool_calls,
)
from .api.rerank_models import (
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankUsage,
)
from .api.responses_models import (
    OutputItem,
    ResponseObject,
    ResponsesRequest,
)
from .api.responses_utils import (
    ResponseStateCorruptError,
    ResponseStateNotFoundError,
    ResponseStore,
    apply_namespace_tool_aliases,
    build_function_call_output_item,
    build_message_output_item,
    build_reasoning_output_item,
    build_response_store_record,
    build_response_usage,
    convert_responses_input_to_messages,
    convert_responses_tools,
    format_sse_event,
    normalize_response_output_to_messages,
    resolve_additional_tools,
    split_namespace_tool_name,
)
from .api.stream_lifecycle import AnthropicStreamState as _AnthropicStreamState
from .api.stream_lifecycle import ResponsesStreamState as _ResponsesStreamState
from .api.stream_lifecycle import (
    StreamProtocol,
    format_json_error_body,
    format_openai_sse_error_body,
    format_sse_error_frames,
    resolve_stream_protocol,
)
from .api.stream_lifecycle import aclose_async_iterator as _aclose_async_iterator
from .api.stream_lifecycle import anthropic_error_body as _anthropic_error_body
from .api.stream_lifecycle import (
    decode_memory_error_body as _decode_memory_openai_error_body,
)
from .api.stream_lifecycle import openai_error_body as _openai_error_body
from .api.stream_lifecycle import (
    prefill_memory_error_body as _prefill_memory_openai_error_body,
)
from .api.stream_lifecycle import (
    prefill_memory_error_detail as _prefill_memory_error_detail,
)
from .api.stream_lifecycle import release_after_stream as _release_after_stream
from .api.systemone_models import SystemOneRequest
from .api.thinking import (
    ThinkingParser,
    extract_thinking,
    leading_thinking_only,
    prompt_opens_thinking,
    resolve_thinking_budget,
    resolve_thinking_intent_and_budget,
)
from .api.tool_calling import (
    ToolCallExtraction,
    ToolCallStreamFilter,
    ToolCallStreamSegment,
    ToolChoicePolicy,
    build_forced_tool_choice_prompt,
    build_json_system_prompt,
    convert_tools_for_template,
    enrich_tool_params_for_gemma4,
    extract_tool_calls_with_thinking,
    parse_json_output,
    parse_qwen_tool_calls,
    parse_tool_choice,
    restore_gemma4_param_names,
    sanitize_tool_call_markup,
)
from .api.utils import (
    _drop_void_assistant_messages,
    cache_reasoning_output,
    clean_special_tokens,
    detect_and_strip_partial,
    extract_multimodal_content,
    extract_text_content,
    find_lone_surrogate,
    has_nonleading_system_message,
    prepare_system_messages_for_template,
    uses_native_reasoning_content,
)
from .engine_pool import (
    CLAUDE_DESKTOP_TIER_FAMILY,
    EnginePool,
    build_claude_tier_aliases,
)
from .exceptions import (
    DecodeMemoryExceededError,
    DistributedInferenceError,
    EnginePoolError,
    InsufficientMemoryError,
    InvalidRequestError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
    PrefillMemoryExceededError,
    RequestAbortedError,
    SchedulerQueueFullError,
)
from .model_settings import (
    ModelSettings,
    forced_ct_keys,
    merge_chat_template_kwargs,
    specprefill_draft,
)
from .patches.inkling2 import INKLING2_MODEL_TYPES
from .patches.inkling2.grammar import compile_answer_grammar
from .patches.specprefill import DEFAULT_KEEP_RATE, DEFAULT_THRESHOLD
from .prefill_helper.routes import router as prefill_helper_router
from .prefill_helper.routes import set_engine_pool_getter as set_prefill_helper_pool
from .prefill_progress import get_prefill_tracker
from .server_metrics import (
    classify_route_group,
    get_server_metrics,
    reset_server_metrics,
)
from .settings import create_model_dir
from .utils import gpu_power, macos_say
from .utils.network import is_loopback_bind

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_LAZY_MODULE_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseEngine": (".engine", "BaseEngine"),
    "BatchedEngine": (".engine", "BatchedEngine"),
    "GenerationOutput": (".engine", "GenerationOutput"),
    "VLMBatchedEngine": (".engine", "VLMBatchedEngine"),
    "TransformersLLMEngine": (".engine.transformers_llm", "TransformersLLMEngine"),
    "MINIMAX_M3_MODEL_TYPES": (".engine.vlm", "MINIMAX_M3_MODEL_TYPES"),
    "_apply_qwen4_moe_reasoning_mode": (
        ".engine.vlm",
        "_apply_qwen4_moe_reasoning_mode",
    ),
    "EmbeddingEngine": (".engine.embedding", "EmbeddingEngine"),
    "RerankerEngine": (".engine.reranker", "RerankerEngine"),
    "DecisionEngine": (".engine.decision", "DecisionEngine"),
    "DecisionContextLengthError": (".models.decision", "DecisionContextLengthError"),
    "DecisionRequestError": (".models.decision", "DecisionRequestError"),
    "READOUT_TEMPLATE_KWARGS": (".api.decisions", "READOUT_TEMPLATE_KWARGS"),
    "DecisionsRequestError": (".api.decisions", "DecisionsRequestError"),
    "decide": (".api.decisions", "decide"),
    "decisions_request": (".api.decisions", "decisions_request"),
    "from_systemone": (".api.decisions", "from_systemone"),
    "systemone_answers": (".api.decisions", "systemone_answers"),
    "to_systemone": (".api.decisions", "to_systemone"),
}


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY_MODULE_EXPORTS, package=__package__
)


# Security bearer for API key authentication
security = HTTPBearer(auto_error=False)


# =============================================================================
# Server State
# =============================================================================


class EngineType(Enum):
    """Type of engine to retrieve."""

    LLM = "llm"
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    DECISION = "decision"


@dataclass
class SamplingDefaults:
    """Default sampling parameters."""

    # Fallback context length used by ``get_max_context_window`` only
    # when neither a per-model override nor a model-config-discovered
    # native context length is available. Setting this does NOT cap
    # models that declare their own context — use
    # ``max_context_window_policy`` for the operator-policy cap.
    max_context_window: int = 32768
    # Optional operator policy cap. When set, models whose native
    # context length is discovered get ``min(native, policy)``. Per-model
    # overrides and the fallback default above are not affected — those
    # represent explicit choices that the policy cannot override
    # without surprising migration semantics for existing
    # ``settings.json`` files.
    max_context_window_policy: int | None = None
    max_tokens: int = 32768
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0
    force_sampling: bool = False


@dataclass
class ServerState:
    """
    Encapsulated server state.

    This class holds all global state for the server, making it easier
    to manage and test.
    """

    engine_pool: Optional[EnginePool] = None
    default_model: Optional[str] = None
    mcp_manager: Any | None = None
    mcp_config_path: str | None = None
    mcp_last_error: str | None = None
    sampling: SamplingDefaults = field(default_factory=SamplingDefaults)
    api_key: Optional[str] = None
    # Bind address snapshot for security checks. Unlike GlobalSettings.server.host,
    # this remains unchanged until the process restarts on the new address.
    bind_host: str | None = None
    settings_manager: ModelSettingsManager | None = None
    global_settings: Any | None = None  # GlobalSettings
    hf_downloader: Optional[object] = None  # HFDownloader
    ms_downloader: Optional[object] = None  # MSDownloader
    process_memory_enforcer: Optional[object] = None  # ProcessMemoryEnforcer
    gpu_power_limiter: Optional[gpu_power.GpuPowerLimiter] = None
    responses_store: ResponseStore = field(default_factory=ResponseStore)
    oq_manager: Optional[object] = None  # OQManager
    hf_uploader: Optional[object] = None  # HFUploader
    # False while the startup pinned-model preload is still running.
    # /health returns 503 with status "loading" until it flips to True so
    # port watchdogs see liveness instead of a closed port (#2184).
    pinned_preload_complete: bool = True
    # Snapshot at init_server(). Settings may be edited while this process is
    # running, but routes, navigation, and Bonjour switch together on restart.
    distributed_inference_enabled: bool = False


# Global server state instance
_server_state: ServerState = ServerState()


def get_server_state() -> ServerState:
    """Get the global server state."""
    return _server_state


def get_engine_pool() -> EnginePool:
    """Get the engine pool, raising error if not initialized."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return _server_state.engine_pool


def get_mcp_manager():
    """Get the MCP manager instance (may be None)."""
    return _server_state.mcp_manager


def mcp_tools_exposed() -> bool:
    """Whether backend MCP tools are exposed to clients.

    Controlled by the dashboard toggle (Settings > Global Settings > MCP).
    Defaults to True (backward compatible) when global settings are
    unavailable, e.g. when MCP was started via env var/CLI without a
    settings file.
    """
    gs = _server_state.global_settings
    if gs is None:
        return True
    return bool(getattr(gs.mcp, "expose_tools", True))


async def require_mcp_tools_exposed() -> bool:
    """Block /v1/mcp/* endpoints when backend MCP tools are not exposed."""
    if not mcp_tools_exposed():
        raise HTTPException(
            status_code=403, detail="MCP tools are not exposed to clients"
        )
    return True


def _accepts_requests_without_key() -> bool:
    global_settings = _server_state.global_settings
    configured_host = getattr(getattr(global_settings, "server", None), "host", None)
    if not isinstance(configured_host, str):
        configured_host = None
    bind_host = getattr(_server_state, "bind_host", None)
    active_host = bind_host if isinstance(bind_host, str) else configured_host
    if not (active_host is None or is_loopback_bind(active_host)):
        return False
    return _server_state.api_key is None or (
        global_settings is not None and global_settings.auth.skip_api_key_verification
    )


async def _verify_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials | None,
    verify: Callable[[str, str], bool],
    rejected_label: str,
) -> bool:
    if _accepts_requests_without_key() and is_local_origin(request):
        return True
    main_key = _server_state.api_key
    if main_key is None:
        raise HTTPException(status_code=401, detail="API key required")

    if credentials is not None:
        api_key_value = credentials.credentials
    else:
        api_key_value = request.headers.get("x-api-key")
        if api_key_value is None:
            raise HTTPException(status_code=401, detail="API key required")

    if not check_api_key(request, lambda: verify(api_key_value, main_key)):
        logger.warning(
            "Rejected %s (fp=%s)", rejected_label, fingerprint_key(api_key_value)
        )
        raise HTTPException(status_code=401, detail="Invalid API key")

    return True


async def verify_api_key(
    request: FastAPIRequest,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(security)
    ] = None,
) -> bool:
    """Verify API key unless an explicitly loopback-only server allows no auth.

    Checks the provided Bearer token against the main API key and all sub keys.
    Also accepts the x-api-key header as a fallback (Anthropic SDK compatibility).
    """
    global_settings = _server_state.global_settings
    sub_keys = global_settings.auth.sub_keys if global_settings is not None else []
    return await _verify_key(
        request,
        credentials,
        lambda value, main_key: verify_any_api_key(value, main_key, sub_keys),
        "API key",
    )


async def verify_admin_api_key(
    request: FastAPIRequest,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(security)
    ] = None,
) -> bool:
    """Verify the main admin API key unless loopback no-auth mode is active.

    Accepts the main API key via Bearer token or x-api-key header and rejects
    inference-only sub-keys.
    """
    from .admin.auth import verify_api_key as verify_main_api_key

    return await _verify_key(request, credentials, verify_main_api_key, "admin API key")


def allows_unauthenticated_inference() -> bool:
    settings = _server_state.global_settings
    return (
        settings is not None and settings.auth.allow_unauthenticated_inference is True
    )


async def verify_inference_api_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """Allow the manual inference opt-in without changing management auth."""
    if allows_unauthenticated_inference():
        return True
    return await verify_api_key(request, credentials)


async def verify_tool_api_key(
    request: FastAPIRequest,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
) -> bool:
    """Require an API key for cross-site browser origins on tool routes."""
    from .admin.auth import is_other_site_page

    if is_other_site_page(request):
        return await verify_api_key(request, credentials)
    return await verify_inference_api_key(request, credentials)


ApiKeyDep = Annotated[bool, Depends(verify_api_key)]
AdminApiKeyDep = Annotated[bool, Depends(verify_admin_api_key)]
InferenceApiKeyDep = Annotated[bool, Depends(verify_inference_api_key)]


def distributed_inference_enabled() -> bool:
    """Whether the experimental distributed surface is exposed this run."""

    return _server_state.distributed_inference_enabled


async def require_distributed_inference_enabled() -> bool:
    """Hide the experimental cluster surface until explicitly enabled."""

    if not distributed_inference_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    return True


def _reset_boundary_snapshots_for_server() -> None:
    """Reset ephemeral boundary snapshots at server lifecycle boundaries."""
    engine_pool = _server_state.engine_pool
    if engine_pool is None:
        return

    scheduler_config = getattr(engine_pool, "_scheduler_config", None)
    cache_dir = getattr(scheduler_config, "paged_ssd_cache_dir", None)
    if not cache_dir:
        return

    try:
        from .cache.boundary_snapshot_store import reset_boundary_snapshot_root

        reset_boundary_snapshot_root(Path(cache_dir))
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        logger.warning("Failed to reset boundary snapshot directory: %s", exc)


def _remove_legacy_ced_ssd_cache_for_server() -> None:
    """Remove the retired DeepSeek V4.1 CED SSD cache directory."""
    engine_pool = _server_state.engine_pool
    if engine_pool is None:
        return

    scheduler_config = getattr(engine_pool, "_scheduler_config", None)
    cache_dir = getattr(scheduler_config, "paged_ssd_cache_dir", None)
    if not cache_dir:
        return

    # Older versions kept CED prefill blocks here under a separate size budget.
    legacy_dir = Path(cache_dir) / "deepseek_v41_ced_v1"
    if legacy_dir.is_symlink() or not legacy_dir.is_dir():
        return
    try:
        shutil.rmtree(legacy_dir)
    except OSError as exc:
        logger.warning("Failed to remove legacy CED SSD cache %s: %s", legacy_dir, exc)
        return
    logger.info("Removed legacy CED SSD cache directory: %s", legacy_dir)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan for startup/shutdown events."""
    from .cluster.discovery import BonjourPublisher

    bonjour_publisher = None
    bonjour_task = None
    # Startup: Auto-populate server aliases for the admin dashboard
    # so users get sensible hostname/IP options for API URL hints
    # without manual configuration. Only runs when the persisted list
    # is empty so user-curated aliases are never overwritten.
    if (
        _server_state.global_settings is not None
        and not _server_state.global_settings.server.server_aliases
    ):
        try:
            from .utils.network import detect_server_aliases

            detected = detect_server_aliases(
                host=_server_state.global_settings.server.host
            )
            if detected:
                _server_state.global_settings.server.server_aliases = detected
                try:
                    _server_state.global_settings.save()
                except Exception as save_exc:  # pragma: no cover - filesystem race
                    logger.warning(
                        "Auto-detected server aliases but could not persist: %s",
                        save_exc,
                    )
                logger.info("Auto-detected server aliases: %s", detected)
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("Server alias auto-detection failed: %s", exc)

    _reset_boundary_snapshots_for_server()
    _remove_legacy_ced_ssd_cache_for_server()

    # Reap distributed ranks orphaned by a crashed previous coordinator
    # (G8): all teardown used to live in-process, so a SIGKILL/panic of
    # omlx-server stranded loaded ranks with no owner. The launch manifest
    # written at spawn lets this new coordinator finish the teardown.
    # Best effort: a reaping failure must never block server startup.
    try:
        from .cluster.launch import reap_orphaned_launches

        orphan_report = await asyncio.to_thread(reap_orphaned_launches)
        if orphan_report["reaped"] or orphan_report["failures"]:
            logger.warning(
                "Reaped orphaned distributed launches from a previous "
                "coordinator: %s",
                orphan_report,
            )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Orphaned-launch reaper failed at startup: %s", exc)

    # Publish the interpreter another Mac's coordinator discovers over SSH.
    # Without it a packaged-app peer fails every discovery candidate and gets
    # reported as "worker runtime is not installed" (#2680). Best effort: a
    # read-only home must never keep this node from serving inference.
    try:
        from .cluster.worker_shim import ensure_cluster_python_shim

        ensure_cluster_python_shim()
    except (ImportError, OSError, RuntimeError) as exc:
        # RuntimeError: Path.home() cannot resolve a home directory.
        # Anything outside this set is a real bug and should surface loudly
        # rather than be swallowed by a start-up convenience path.
        logger.warning(
            "Could not publish the cluster interpreter shim; a peer "
            "coordinator may not discover this node over SSH: %r",
            exc,
        )

    # Advertise this oMLX instance so another Mac can identify it by hostname
    # and API port without asking the user to type an SSH target. Publication
    # is best-effort: inference remains available if Bonjour is disabled.
    if _server_state.global_settings is not None and distributed_inference_enabled():
        bonjour_publisher = BonjourPublisher(
            port=_server_state.global_settings.server.port,
            version=__version__,
        )
        bonjour_publisher.start()

        async def _bonjour_supervisor() -> None:
            while True:
                try:
                    bonjour_publisher.ensure_running()
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    break

        bonjour_task = asyncio.create_task(_bonjour_supervisor())

    # Cluster: always-on peer discovery (mDNS + IPv6 multicast fallback +
    # manual + Tailscale). Best-effort: discovery failures must never block
    # serving.
    discovery_service = None
    if distributed_inference_enabled():
        try:
            from .cluster.discovery import (
                DiscoveryConfig,
                DiscoveryService,
                configure_discovery_service,
                load_cluster_name,
            )
            from .cluster.identity import get_node_identity
            from .cluster.registry import get_device_registry

            cluster_base = (
                Path(_server_state.global_settings.base_path)
                if _server_state.global_settings is not None
                else Path.home() / ".omlx"
            )
            discovery_service = DiscoveryService(
                get_node_identity(),
                get_device_registry(),
                DiscoveryConfig(
                    cluster_name=load_cluster_name(cluster_base),
                    http_port=(
                        _server_state.global_settings.server.port
                        if _server_state.global_settings is not None
                        else 8000
                    ),
                ),
            )
            bind_host = _server_state.bind_host
            discovery_service.config.caps.loopback_only = isinstance(
                bind_host, str
            ) and is_loopback_bind(bind_host)
            configure_discovery_service(discovery_service)
            await asyncio.to_thread(discovery_service.start)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Cluster discovery service failed to start: %s", exc)
            discovery_service = None

    # Start process memory enforcer if configured
    if (
        _server_state.global_settings is not None
        and _server_state.engine_pool is not None
    ):
        from .process_memory_enforcer import ProcessMemoryEnforcer

        memory_settings = _server_state.global_settings.memory
        enforcer = ProcessMemoryEnforcer(
            engine_pool=_server_state.engine_pool,
            memory_guard_tier=memory_settings.memory_guard_tier,
            memory_guard_custom_ceiling_gb=memory_settings.memory_guard_custom_ceiling_gb,
            settings_manager=_server_state.settings_manager,
            prefill_memory_guard=memory_settings.prefill_memory_guard,
            global_settings=_server_state.global_settings,
            soft_threshold=memory_settings.soft_threshold,
            hard_threshold=memory_settings.hard_threshold,
            prefill_safe_zone_ratio=memory_settings.prefill_safe_zone_ratio,
            prefill_min_chunk_tokens=memory_settings.prefill_min_chunk_tokens,
        )
        _server_state.process_memory_enforcer = enforcer
        _server_state.engine_pool._process_memory_enforcer = enforcer
        # Engine pool consults the enforcer for the pre-load ceiling.
        _server_state.engine_pool._get_final_ceiling = enforcer.get_final_ceiling
        # Best-effort fallback so model-swap eviction keeps working when
        # the memory guard is disabled (#2290).
        _server_state.engine_pool._get_admission_ceiling = (
            enforcer.get_admission_ceiling
        )
        # Pre-load eviction targets the soft watermark so idle models are
        # unloaded before the new weights allocate (#2319).
        _server_state.engine_pool._get_admission_soft_target = (
            enforcer.get_admission_soft_target
        )
        # Resident-vs-mmap is a throughput call and must not read the
        # instantaneous ceiling, which dips right after a model swap.
        _server_state.engine_pool._get_residency_ceiling = (
            enforcer.get_residency_ceiling
        )
        enforcer.start()

    # Startup: Preload pinned models in the background so uvicorn binds the
    # HTTP port immediately after this lifespan yields. A large pinned
    # preload (hundreds of GB) otherwise keeps the port closed for minutes,
    # and anything watchdogging the port hard-kills the process mid-load —
    # the worst moment for the kernel wired-memory stranding in #2184.
    # /health answers 503 with status "loading" until the preload finishes.
    # Runs after the enforcer wiring above so the preload sees the final
    # memory ceiling.
    preload_task = None
    if _server_state.engine_pool is not None:
        _server_state.pinned_preload_complete = False

        async def _preload_pinned() -> None:
            try:
                await _server_state.engine_pool.preload_pinned_models()
            finally:
                _server_state.pinned_preload_complete = True

        preload_task = asyncio.create_task(_preload_pinned())

    # Start TTL-only checker if process memory enforcer is not running
    # (enforcer already includes TTL checks in its polling loop)
    ttl_task = None
    if (
        _server_state.process_memory_enforcer is None
        and _server_state.engine_pool is not None
    ):

        async def _ttl_check_loop():
            while True:
                try:
                    if _server_state.settings_manager is not None:
                        await _server_state.engine_pool.check_ttl_expirations(
                            _server_state.settings_manager,
                            global_idle_timeout_seconds=(
                                _server_state.global_settings.idle_timeout.idle_timeout_seconds
                                if _server_state.global_settings
                                else None
                            ),
                        )
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"TTL check error: {e}")
                await asyncio.sleep(1.0)

        ttl_task = asyncio.create_task(_ttl_check_loop())

    # Initialize MCP if config provided
    # Priority: env var > settings.json
    mcp_config = os.environ.get("OMLX_MCP_CONFIG")
    if not mcp_config and _server_state.global_settings:
        mcp_config = _server_state.global_settings.mcp.config_path
    if mcp_config:
        await init_mcp(mcp_config)

    # Resume persisted download queues after settings and model dirs are set.
    if _server_state.hf_downloader is not None:
        try:
            await _server_state.hf_downloader.restore_tasks()
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("HF download queue restore failed: %s", exc)
    if _server_state.ms_downloader is not None:
        try:
            await _server_state.ms_downloader.restore_tasks()
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("MS download queue restore failed: %s", exc)

    yield

    # Shutdown: Save all-time stats, stop TTL task, process memory enforcer, etc.
    # The GPU power cap affects the whole Mac, so remove it before slow steps.
    if _server_state.gpu_power_limiter is not None:
        await _server_state.gpu_power_limiter.close()
    if bonjour_task is not None:
        bonjour_task.cancel()
        with suppress(asyncio.CancelledError):
            await bonjour_task
    if bonjour_publisher is not None:
        bonjour_publisher.stop()
    if discovery_service is not None:
        try:
            from .cluster.discovery import configure_discovery_service

            await asyncio.to_thread(discovery_service.stop)
            configure_discovery_service(None)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Cluster discovery service failed to stop: %s", exc)
    if preload_task is not None and not preload_task.done():
        # SIGTERM arrived while pinned models were still loading. Cancel the
        # await; engine_pool.shutdown() below unloads whatever finished.
        preload_task.cancel()
        with suppress(asyncio.CancelledError):
            await preload_task
    get_server_metrics().close()
    if ttl_task is not None:
        ttl_task.cancel()
        try:
            await ttl_task
        except asyncio.CancelledError:
            pass
    if _server_state.process_memory_enforcer is not None:
        await _server_state.process_memory_enforcer.stop()
        if _server_state.engine_pool is not None:
            _server_state.engine_pool._process_memory_enforcer = None
        logger.info("Process memory enforcer stopped")
    if _server_state.hf_downloader is not None:
        await _server_state.hf_downloader.shutdown()
        logger.info("HF Downloader stopped")
    if _server_state.ms_downloader is not None:
        await _server_state.ms_downloader.shutdown()
        logger.info("MS Downloader stopped")
    if _server_state.mcp_manager is not None:
        stop_fn = getattr(_server_state.mcp_manager, "stop", None)
        if inspect.iscoroutinefunction(stop_fn):
            await stop_fn()
        logger.info("MCP manager stopped")
    if _server_state.engine_pool is not None:
        await _server_state.engine_pool.shutdown()
        _reset_boundary_snapshots_for_server()
        logger.info("Engine pool shutdown")
    responses_store = getattr(_server_state, "responses_store", None)
    aclose = getattr(responses_store, "aclose", None)
    if inspect.iscoroutinefunction(aclose):
        await aclose()


app = FastAPI(
    title="oMLX API",
    description="LLM inference, optimized for your Mac",
    version=__version__,
    lifespan=lifespan,
)

# Include MCP routes
set_mcp_manager_getter(get_mcp_manager)
set_mcp_tools_exposed_getter(mcp_tools_exposed)
app.include_router(
    mcp_router,
    dependencies=[
        Depends(verify_tool_api_key),
        Depends(require_mcp_tools_exposed),
    ],
)

# Include web search routes (chat UI built-in web_search / fetch_url tools)
from .api.websearch_routes import router as websearch_router
from .api.websearch_routes import set_global_settings_getter as _set_websearch_settings

_set_websearch_settings(lambda: _server_state.global_settings)
app.include_router(websearch_router, dependencies=[Depends(verify_tool_api_key)])
app.include_router(ollama_router, dependencies=[Depends(verify_inference_api_key)])

# Include audio routes only when mlx-audio is installed.
# audio_routes.py itself only imports fastapi/stdlib at module level, so it
# would always import successfully — we need an explicit mlx-audio check.
if importlib.util.find_spec("mlx_audio") is not None:
    from .api.audio_routes import realtime_router as audio_realtime_router
    from .api.audio_routes import router as audio_router

    app.include_router(audio_router, dependencies=[Depends(verify_inference_api_key)])
    # The realtime WebSocket router authenticates in-band (first message):
    # HTTP auth dependencies cannot resolve WebSocket scopes, and browsers cannot set an
    # Authorization header on WebSocket connections.
    app.include_router(audio_realtime_router)

# Include admin routes
from .admin.auth import (
    _RedirectToLogin,
    check_api_key,
    fingerprint_key,
    is_local_origin,
    require_admin,
    set_web_ui_enabled,
    verify_any_api_key,
)
from .admin.routes import (
    configured_api_key,
    configured_custom_theme,
    configured_ui_language,
    is_admin_request,
    reasoning_levels,
    set_admin_getters,
)
from .admin.routes import router as admin_router

set_admin_getters(
    get_server_state,
    get_engine_pool,
    lambda: _server_state.settings_manager,
    lambda: _server_state.global_settings,
)


def _load_web_ui():
    """Return the omlx_web package, or None to serve the API only."""
    if os.environ.get("OMLX_HEADLESS", "0") == "1":
        logger.info("Headless mode: serving the API without the web UI")
        return None
    if importlib.util.find_spec("omlx_web") is None:
        logger.warning("Web UI package omlx_web is not installed; serving the API only")
        return None
    return importlib.import_module("omlx_web")


_web_ui = _load_web_ui()
if _web_ui is None:
    set_web_ui_enabled(False)
else:
    from ._distribution import (
        CUDA_HELPER_IMAGE,
        HOMEBREW_INSTALL_COMMAND,
        HOMEBREW_UPGRADE_COMMAND,
        PRODUCT_NAME,
        REPO_URL,
    )
    from .admin.routes import can_setup_keyless_local

    _web_ui.set_host(
        _web_ui.WebUIHost(
            version=__version__,
            require_admin=require_admin,
            is_admin=is_admin_request,
            ui_language=configured_ui_language,
            main_api_key=configured_api_key,
            custom_theme=configured_custom_theme,
            accepts_keyless_api=_accepts_requests_without_key,
            can_setup_keyless_local=can_setup_keyless_local,
            product_name=PRODUCT_NAME,
            repo_url=REPO_URL,
            homebrew_install_command=HOMEBREW_INSTALL_COMMAND,
            homebrew_upgrade_command=HOMEBREW_UPGRADE_COMMAND,
            cuda_helper_image=CUDA_HELPER_IMAGE,
        )
    )
    # Before admin_router so the page routes keep their original order.
    app.include_router(_web_ui.router)
app.include_router(admin_router)

_cluster_routes_registered = False


def _get_cluster_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()

    def _add(raw_dirs: Any) -> None:
        if not raw_dirs:
            return
        for raw_dir in raw_dirs:
            if not str(raw_dir).strip():
                continue
            try:
                resolved = Path(raw_dir).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            if resolved not in seen:
                seen.add(resolved)
                dirs.append(resolved)

    global_settings = _server_state.global_settings
    if global_settings is not None and hasattr(
        global_settings, "get_effective_model_dirs"
    ):
        _add(global_settings.get_effective_model_dirs())
    pool = _server_state.engine_pool
    if pool is not None:
        _add(getattr(pool, "_model_dirs", None))
    return dirs


def _register_cluster_routes() -> None:
    """Register experimental routes only for an opted-in server process."""

    global _cluster_routes_registered
    if _cluster_routes_registered:
        return
    from .cluster.routes import router as cluster_router
    from .cluster.routes import set_cluster_getters

    set_cluster_getters(
        get_engine_pool,
        lambda: _server_state.settings_manager,
        _get_cluster_model_dirs,
    )
    app.include_router(
        cluster_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    # Cluster: /api/cluster/node_id is a deliberately unauthenticated,
    # rate-limited probe peers use to verify announced addresses before any
    # pairing trust exists; /api/cluster/devices requires admin per-route.
    from .cluster.discovery_routes import discovery_router

    app.include_router(
        discovery_router,
        dependencies=[Depends(require_distributed_inference_enabled)],
    )
    # Cluster pairing (Module B): pair/request carries only a salted PBKDF2
    # verifier bound to the node and SSH identities; pair/status returns a
    # code-encrypted cluster key only after admin approval. Approve and deny
    # are admin-only like every other cluster mutation.
    from .cluster.pairing_routes import pair_admin_router, pair_router

    app.include_router(
        pair_router,
        dependencies=[Depends(require_distributed_inference_enabled)],
    )
    app.include_router(
        pair_admin_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    # Prefill Accelerator: helpers are paired Macs, so it shares the gate.
    set_prefill_helper_pool(get_engine_pool)
    app.include_router(
        prefill_helper_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    _cluster_routes_registered = True


@app.exception_handler(_RedirectToLogin)
async def redirect_to_login_handler(request, exc):
    """Redirect unauthenticated browser requests to the admin login page."""
    return RedirectResponse(url="/admin", status_code=302)


# vLLM serves its tokenizer API at the root, outside /v1.
_ROOT_API_ROUTES = frozenset({"/tokenize", "/detokenize"})


def _is_api_route(request: FastAPIRequest) -> bool:
    """Check if request targets an OpenAI-compatible API route.

    Path-prefix only. This assumes the FastAPI app is mounted at root
    (the oMLX deployment shape) and that route paths are case-sensitive
    — both true today. If a future deployment mounts this app under a
    prefix (``app.mount("/api", ...)``), ``request.url.path`` returns
    the full mounted path and every ``/v1/...`` route would be
    classified as non-API. Switch to ``request.scope.get("route")``
    matching at that point.
    """

    path = request.url.path
    return path.startswith("/v1/") or path in _ROOT_API_ROUTES


def _is_anthropic_route(request: FastAPIRequest) -> bool:
    return request.url.path.startswith("/v1/messages")


_OLLAMA_API_ROUTES = frozenset(
    {
        "/api/version",
        "/api/tags",
        "/api/ps",
        "/api/show",
        "/api/chat",
        "/api/generate",
        "/api/embed",
        "/api/embeddings",
        "/api/pull",
        "/api/push",
        "/api/copy",
        "/api/create",
    }
)


def _is_ollama_route(request: FastAPIRequest) -> bool:
    return request.url.path in _OLLAMA_API_ROUTES


def _error_body_for(
    request: FastAPIRequest, message, status_code: int, *, param=None, code=None
) -> dict:
    if _is_ollama_route(request):
        return {"error": str(message)}
    if not _is_api_route(request):
        return {"detail": message}
    if _is_anthropic_route(request):
        return _anthropic_error_body(message, status_code)
    return _openai_error_body(message, status_code, param=param, code=code)


def _record_http_error(request: FastAPIRequest, status_code: int) -> None:
    path = request.url.path
    if status_code == 401 and path.startswith("/admin/") and path != "/admin/api/login":
        return
    get_server_metrics().record_http_error(status_code, classify_route_group(path))


def _route_group_for_request(
    http_request: FastAPIRequest | None, default: str = "other"
) -> str:
    if http_request is None:
        return default
    url = getattr(http_request, "url", None)
    path = getattr(url, "path", None)
    if isinstance(path, str):
        return classify_route_group(path)
    scope = getattr(http_request, "scope", None)
    if isinstance(scope, dict):
        scope_path = scope.get("path")
        if isinstance(scope_path, str):
            return classify_route_group(scope_path)
    return default


def _record_stream_exception(exc: Exception, route_group: str = "other") -> None:
    reason = (
        "prefill_rejected"
        if isinstance(exc, PrefillMemoryExceededError)
        else "stream_error"
    )
    get_server_metrics().record_stream_abort(reason, route_group)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: FastAPIRequest, exc: HTTPException):
    """Log all HTTP errors (4xx/5xx) before returning the response."""
    # Admin session expiry from dashboard polling — not worth logging.
    # But keep /admin/api/login 401s visible (possible brute force attempts).
    _is_admin_session_expiry = (
        request.url.path.startswith("/admin/")
        and request.url.path != "/admin/api/login"
        and exc.status_code == 401
    )
    if not _is_admin_session_expiry:
        _record_http_error(request, exc.status_code)
        logger.warning(
            "%s %s → %d: %s",
            request.method,
            request.url.path,
            exc.status_code,
            exc.detail,
        )
    content = _error_body_for(
        request, exc.detail, exc.status_code, code=getattr(exc, "code", None)
    )
    return JSONResponse(
        status_code=exc.status_code, content=content, headers=exc.headers
    )


@app.exception_handler(StarletteHTTPException)
async def starlette_http_exception_handler(
    request: FastAPIRequest, exc: StarletteHTTPException
):
    _record_http_error(request, exc.status_code)
    content = _error_body_for(request, exc.detail, exc.status_code)
    return JSONResponse(
        status_code=exc.status_code, content=content, headers=exc.headers
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: FastAPIRequest, exc: RequestValidationError
):
    """Log request validation errors (422, or 400 on Anthropic/Ollama routes)."""
    status_code = (
        400 if (_is_anthropic_route(request) or _is_ollama_route(request)) else 422
    )
    _record_http_error(request, status_code)
    logger.warning(
        "%s %s → %d: %s",
        request.method,
        request.url.path,
        status_code,
        exc.errors(),
    )
    if _is_api_route(request) or _is_ollama_route(request):
        errors = exc.errors()
        parts = []
        for err in errors:
            loc = " -> ".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail_str = "; ".join(parts)
        param = errors[0].get("loc", [None])[-1] if errors else None
        content = _error_body_for(request, detail_str, status_code, param=param)
    else:
        content = {"detail": jsonable_encoder(exc.errors())}
    return JSONResponse(status_code=status_code, content=content)


@app.exception_handler(InvalidRequestError)
async def invalid_request_error_handler(
    request: FastAPIRequest, exc: InvalidRequestError
):
    """Map internal request validation failures to the route's 400 envelope."""
    _record_http_error(request, 400)
    logger.warning(
        "%s %s -> 400: %s",
        request.method,
        request.url.path,
        exc,
    )
    content = _error_body_for(request, str(exc), 400, param=exc.field)
    return JSONResponse(status_code=400, content=content)


@app.exception_handler(RequestAbortedError)
async def request_aborted_handler(request: FastAPIRequest, exc: RequestAbortedError):
    """Map a request aborted by a model unload to HTTP 409."""
    if _is_anthropic_route(request):
        _record_http_error(request, 409)
        logger.warning(
            "%s %s → 409: %s",
            request.method,
            request.url.path,
            exc,
        )
        return JSONResponse(
            status_code=409,
            content=_anthropic_error_body(str(exc), error_type="api_error"),
        )
    return await http_exception_handler(
        request, HTTPException(status_code=409, detail=str(exc))
    )


@app.exception_handler(SchedulerQueueFullError)
async def scheduler_queue_full_handler(
    request: FastAPIRequest, exc: SchedulerQueueFullError
):
    """Map scheduler queue cap exhaustion to HTTP 503 + Retry-After."""
    _record_http_error(request, 503)
    logger.warning(
        "%s %s → 503: %s",
        request.method,
        request.url.path,
        exc,
    )
    detail = (
        f"Scheduler waiting queue full ({exc.current_depth}/{exc.max_depth}). "
        f"Try again shortly."
    )
    content = _error_body_for(request, detail, 503)
    return JSONResponse(
        status_code=503,
        content=content,
        headers={"Retry-After": "1"},
    )


@app.exception_handler(DistributedInferenceError)
async def distributed_unavailable_handler(
    request: FastAPIRequest, exc: DistributedInferenceError
):
    """Map a failed distributed cluster check to a clean HTTP 503.

    The distributed engine's preflight health gate raises this before the
    StreamingResponse is built, which is what turns a dead or half-dead
    cluster into an honest error instead of an empty 200 whose failure only
    surfaces mid-stream (#2708). Errors raised after streaming has started
    still land in-band; this handler covers every pre-commit path.
    """
    _record_http_error(request, 503)
    logger.warning(
        "%s %s -> 503: %s",
        request.method,
        request.url.path,
        exc,
    )
    content = _error_body_for(request, str(exc), 503)
    return JSONResponse(status_code=503, content=content)


def _log_stream_exception(e: Exception, context: str) -> None:
    if isinstance(e, PrefillMemoryExceededError):
        logger.warning(f"{context} prefill rejected: {e}")
    elif isinstance(e, DecodeMemoryExceededError):
        logger.warning(f"{context} decode memory exceeded: {e}")
    elif isinstance(
        e,
        (
            InvalidRequestError,
            RequestAbortedError,
            SchedulerQueueFullError,
            HTTPException,
        ),
    ):
        logger.warning(f"{context} aborted/failed: {e}")
    else:
        logger.error(f"Error during {context}: {e}")


def _handle_stream_exception(
    exc: Exception,
    *,
    protocol: StreamProtocol,
    context: str,
    route_group: str,
    anthropic_state: _AnthropicStreamState | None = None,
    responses_state: _ResponsesStreamState | None = None,
) -> tuple[str, ...]:
    _record_stream_exception(exc, route_group=route_group)
    if responses_state is not None:
        responses_state.prefilling = False
    _log_stream_exception(exc, context)
    return format_sse_error_frames(
        protocol,
        exc,
        anthropic_state=anthropic_state,
        responses_state=responses_state,
    )


def _streaming_error_payload(e: Exception, context: str) -> dict:
    """Error body for a failure inside an OpenAI SSE generator."""
    _log_stream_exception(e, context)
    return format_openai_sse_error_body(e)


@app.exception_handler(DecodeMemoryExceededError)
async def decode_memory_exceeded_handler(
    request: FastAPIRequest, exc: DecodeMemoryExceededError
):
    """Map a Metal allocation refusal during decode to HTTP 503."""
    _record_http_error(request, 503)
    logger.warning("%s %s -> 503: %s", request.method, request.url.path, exc)
    content = _decode_memory_openai_error_body(
        exc, anthropic=_is_anthropic_route(request)
    )
    return JSONResponse(status_code=503, content=content)


@app.exception_handler(PrefillMemoryExceededError)
async def prefill_memory_exceeded_handler(
    request: FastAPIRequest, exc: PrefillMemoryExceededError
):
    """Map prefill peak overshoot to HTTP 400 with a clear JSON body.

    The synchronous prefill memory guard in ``Scheduler.add_request`` raises
    this when the estimated KV+SDPA peak for a request would push memory
    past the user-configured memory guard ceiling. The caller's prompt
    fits in the model's context window but is too large for the host's
    headroom.

    This is an actionable request rejection, not an HTTP body-size
    rejection. HTTP 400 also prevents Anthropic clients from collapsing
    this oMLX memory-guard failure into Anthropic's generic
    "Request too large (max 32MB)" body-size error.
    """
    detail = _prefill_memory_error_detail(exc)
    status_code = 400
    _record_http_error(request, status_code)
    logger.warning(
        "%s %s → %d: %s",
        request.method,
        request.url.path,
        status_code,
        detail,
    )
    if _is_ollama_route(request):
        content = {"error": detail}
    elif _is_api_route(request):
        # code="prefill_memory_exceeded" lets OpenAI-SDK clients branch
        # on the failure mode. Without it, "context window too small"
        # and "host has no memory headroom" both surface as
        # invalid_request_error with code=None and clients can only
        # tell the user "shorten your prompt" — which is wrong when
        # the actual fix is to loosen the memory guard.
        # Surface the structured fields so clients can branch on
        # numeric values instead of regex-matching the human message.
        # OpenAI clients ignore unknown error fields so this is a
        # forward-compatible extension.
        content = _prefill_memory_openai_error_body(exc, status_code=status_code)
    else:
        content = {
            "detail": detail,
            "omlx_code": "prefill_memory_exceeded",
        }
        if exc.estimated_bytes is not None:
            content["estimated_bytes"] = exc.estimated_bytes
        if exc.limit_bytes is not None:
            content["limit_bytes"] = exc.limit_bytes
    return JSONResponse(status_code=status_code, content=content)


def _metal_compiler_daemon_down(exc: BaseException | None) -> bool:
    while exc is not None:
        if "MTLCompilerService" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: FastAPIRequest, exc: Exception):
    """Log unhandled exceptions as 500 errors."""
    status_code, message = 500, "Internal server error"
    if _metal_compiler_daemon_down(exc):
        status_code = 503
        message = (
            "Apple's Metal shader compiler service is unreachable; "
            "restart the oMLX server, and restart the Mac if it recurs."
        )
    _record_http_error(request, status_code)
    logger.error(
        "%s %s → %d (unhandled): %s",
        request.method,
        request.url.path,
        status_code,
        exc,
        exc_info=exc,
    )
    content = _error_body_for(request, message, status_code)
    return JSONResponse(status_code=status_code, content=content)


_TEXTUAL_BODY_CONTENT_TYPES = (
    "application/json",
    "application/x-www-form-urlencoded",
    "text/",
)


def _is_textual_body(content_type: str) -> bool:
    """True when a request body is safe to dump into the log as text."""
    ct = content_type.split(";", 1)[0].strip().lower()
    return ct.startswith(_TEXTUAL_BODY_CONTENT_TYPES) or ct.endswith("+json")


class DebugRequestLoggingMiddleware:
    """Pure ASGI middleware for trace-level request body logging.

    Uses raw ASGI protocol instead of BaseHTTPMiddleware to avoid
    wrapping StreamingResponse in an intermediate pipe layer, which
    causes connection corruption on HTTP keep-alive connections.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or not logger.isEnabledFor(5)
            or scope.get("method") != "POST"
            or scope["path"].startswith(
                ("/admin/", scope.get("root_path", "") + "/admin/")
            )
        ):
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        content_type = headers.get("content-type", "")
        if not _is_textual_body(content_type):
            # Multipart / binary uploads (audio files can be 100 MB):
            # dumping the raw bytes garbles the terminal and buffering
            # the whole body just for logging wastes memory — log a
            # summary and stream the body through untouched.
            logger.log(
                5,
                "Incoming %s %s — body: <%s, %s bytes omitted>",
                scope["method"],
                scope["path"],
                content_type or "unknown content-type",
                headers.get("content-length", "?"),
            )
            await self.app(scope, receive, send)
            return

        # Read and cache the request body for logging
        body_parts = []
        while True:
            message = await receive()
            body_parts.append(message)
            if not message.get("more_body", False):
                break

        body = b"".join(part.get("body", b"") for part in body_parts)
        logger.log(
            5,
            "Incoming %s %s — body: %s",
            scope["method"],
            scope["path"],
            body.decode("utf-8", errors="replace"),
        )

        # Replay cached body for inner app, then forward real receive
        body_sent = False

        async def cached_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, cached_receive, send)


_DISCONNECT_SIGNAL_SCOPE_KEY = "omlx.client_disconnect_signal"
_CLIENT_WRITE_STALL_S = 60.0
_disconnect_callback_tasks: set[asyncio.Task] = set()


class _ClientDisconnectSignal:
    """Fan one ASGI disconnect message out to request-owned cleanup hooks.

    Starlette's ``StreamingResponse`` and ``Request.is_disconnected()`` both
    consume the same one-shot ``http.disconnect`` receive message.  Whichever
    one wins used to hide it from the other.  In particular, a real Uvicorn
    socket could close while a long distributed prefill kept running because
    the response generator never reached its nested ``aclose()`` chain.

    The outer ASGI middleware records the message before either consumer sees
    it, then schedules request-scoped callbacks outside Starlette's response
    cancellation scope.  A callback is keyed by the inference request id, so
    cancelling one client can never fall back to aborting every active request.
    """

    def __init__(self, route_group: str = "other") -> None:
        self._disconnected = False
        self._next_token = 0
        self._callbacks: dict[int, Callable[[], Awaitable[None]]] = {}
        self.route_group = route_group
        self._active_tracked_streams = 0
        self._disconnect_recorded = False

    def register(self, callback: Callable[[], Awaitable[None]]) -> int:
        self._next_token += 1
        token = self._next_token
        if self._disconnected:
            self._spawn(callback)
        else:
            self._callbacks[token] = callback
        return token

    def unregister(self, token: int) -> None:
        self._callbacks.pop(token, None)

    def enter_tracked_stream(self, route_group: str | None = None) -> None:
        if (
            route_group is not None
            and self.route_group == "other"
            and route_group != "other"
        ):
            self.route_group = route_group
        self._active_tracked_streams += 1
        if self._disconnected:
            self.record_client_disconnect()

    def exit_tracked_stream(self) -> None:
        if self._active_tracked_streams > 0:
            self._active_tracked_streams -= 1

    def record_client_disconnect(self, route_group: str | None = None) -> bool:
        if self._disconnect_recorded:
            return False
        self._disconnect_recorded = True
        get_server_metrics().record_stream_abort(
            "client_disconnect",
            route_group if route_group is not None else self.route_group,
        )
        return True

    def disconnect(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        if self._active_tracked_streams > 0:
            self.record_client_disconnect()
        callbacks = tuple(self._callbacks.values())
        self._callbacks.clear()
        for callback in callbacks:
            self._spawn(callback)

    @staticmethod
    def _spawn(callback: Callable[[], Awaitable[None]]) -> None:
        async def run_callback() -> None:
            try:
                await callback()
            except Exception:
                logger.exception("Request-scoped disconnect callback failed")

        task = asyncio.create_task(run_callback())
        # asyncio only holds weak task references.  Retain the detached abort
        # until it completes; Starlette may already be cancelling the response
        # task that observed the disconnect.
        _disconnect_callback_tasks.add(task)
        task.add_done_callback(_disconnect_callback_tasks.discard)


class ClientDisconnectTrackingMiddleware:
    """Record ``http.disconnect`` before competing ASGI consumers receive it.

    A client that stops reading counts as disconnected once one response write
    stays blocked for ``_CLIENT_WRITE_STALL_S``.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        signal = _ClientDisconnectSignal(
            route_group=classify_route_group(scope.get("path", ""))
        )
        scope[_DISCONNECT_SIGNAL_SCOPE_KEY] = signal
        loop = asyncio.get_running_loop()
        loop_time = loop.time
        stall_s = _CLIENT_WRITE_STALL_S
        stalled = False
        in_send = False
        send_deadline = 0.0
        send_task: asyncio.Task[object] | None = None
        timed_out_send = False
        watchdog: asyncio.TimerHandle | None = None

        def check_stall() -> None:
            nonlocal watchdog, stalled, timed_out_send
            watchdog = None
            if stalled:
                return
            if in_send:
                remaining = send_deadline - loop_time()
                if remaining <= 0.0:
                    stalled = True
                    logger.warning(
                        "Client stopped reading for %.0fs, treating it as disconnected",
                        stall_s,
                    )
                    signal.disconnect()
                    if send_task is not None and not send_task.done():
                        timed_out_send = True
                        send_task.cancel()
                    return
                watchdog = loop.call_later(remaining, check_stall)
            else:
                watchdog = loop.call_later(stall_s, check_stall)

        async def tracked_receive():
            if stalled:
                return {"type": "http.disconnect"}
            message = await receive()
            if message.get("type") == "http.disconnect":
                signal.disconnect()
            return message

        async def tracked_send(message):
            nonlocal in_send, send_deadline, send_task, timed_out_send, watchdog
            if stalled:
                return
            if watchdog is None:
                watchdog = loop.call_later(stall_s, check_stall)
            task = asyncio.current_task()
            send_task = task
            send_deadline = loop_time() + stall_s
            in_send = True
            try:
                await send(message)
            except asyncio.CancelledError:
                if not timed_out_send:
                    raise
                timed_out_send = False
                if task is not None and task.uncancel() > 0:
                    raise
            finally:
                in_send = False
                send_task = None
                if timed_out_send:
                    timed_out_send = False
                    if task is not None:
                        task.uncancel()

        try:
            await self.app(scope, tracked_receive, tracked_send)
        finally:
            if watchdog is not None:
                watchdog.cancel()


# Keep this outside response middleware so every consumer of ASGI ``receive``
# passes through the same one-shot disconnect fan-out.
app.add_middleware(ClientDisconnectTrackingMiddleware)
app.add_middleware(DebugRequestLoggingMiddleware)
# Outermost so oversized bodies are rejected before any buffering below
# (the debug middleware caches the whole textual body at trace level).
app.add_middleware(RequestBodySizeLimitMiddleware)


# =============================================================================
# Engine Getters
# =============================================================================


def _wake_process_memory_enforcer(*, active: bool = False) -> None:
    enforcer = _server_state.process_memory_enforcer
    wake = getattr(enforcer, "wake", None) if enforcer is not None else None
    if callable(wake):
        wake(active=active)


async def _load_or_wait(
    pool: EnginePool, model_id: str, http_request: FastAPIRequest | None, **kwargs
) -> BaseEngine:
    while True:
        try:
            return await pool.get_engine(model_id, **kwargs)
        except InsufficientMemoryError:
            if http_request is None or not pool.single_model_swap_pending(model_id):
                raise
        logger.info("'%s' waits for the busy model to finish", model_id)
        while pool.single_model_swap_pending(model_id):
            await asyncio.sleep(0.1)
            if await http_request.is_disconnected():
                raise HTTPException(status_code=499, detail="Client disconnected")


async def get_engine(
    model_id: str | None = None,
    engine_type: EngineType = EngineType.LLM,
    _lease: bool = False,
    _leased_out: list | None = None,
    _allow_embedding: bool = False,
    http_request: FastAPIRequest | None = None,
) -> BaseEngine | EmbeddingEngine | RerankerEngine | DecisionEngine:
    """
    Get engine for the specified model and type.

    This is the unified engine getter that handles LLM, embedding, reranker,
    and decision models.

    Args:
        model_id: Model ID to get engine for, or None for default (LLM only)
        engine_type: Type of engine to retrieve (LLM, EMBEDDING, RERANKER, or
            DECISION)
        _lease: When True, take an atomic in-use lease on the engine that the
            pool actually loaded (eviction-proof until released). The caller
            MUST release exactly one lease per successful leased call.
        _leased_out: When _lease is True, the EXACT pool model_id that was
            leased is appended to this list. Release using that id (not the
            request model) so the lease/release ids always match even when the
            pool falls back to the default model.
        _allow_embedding: With EngineType.LLM, also accept an EmbeddingEngine
            (for /tokenize and /detokenize). Model resolution stays LLM.

    Returns:
        The loaded engine of the appropriate type

    Raises:
        HTTPException: If model not found, wrong type, or memory error
    """
    pool = get_engine_pool()

    # Default model only applies to LLM
    if model_id is None:
        if engine_type != EngineType.LLM:
            raise HTTPException(
                status_code=400,
                detail=f"Model ID is required for {engine_type.value} engines",
            )
        model_id = _server_state.default_model

    if model_id is None:
        raise HTTPException(
            status_code=400, detail="No model specified and no default model set"
        )

    # Resolve alias/profile request to the physical model. Exposed profiles
    # may carry engine-construction settings (MTP/DFlash/etc.); pass those
    # transient settings to the pool so the loaded variant can switch without
    # mutating the base model's persisted settings.
    requested_model_id = model_id
    runtime_settings = None
    sm = _server_state.settings_manager
    if (
        engine_type == EngineType.LLM
        and sm is not None
        and hasattr(sm, "get_exposed_profile_runtime_settings_for_request")
    ):
        runtime = sm.get_exposed_profile_runtime_settings_for_request(
            requested_model_id
        )
        if runtime is not None:
            model_id, runtime_settings = runtime
        else:
            model_id = _pool_resolve_model_id(
                pool, model_id, sm, get_claude_tier_aliases()
            )
    else:
        model_id = _pool_resolve_model_id(pool, model_id, sm, get_claude_tier_aliases())
    _wake_process_memory_enforcer(active=True)

    # Only thread optional kwargs through when they are needed, so the common
    # path keeps the original pool.get_engine(model_id) call shape.
    _lease_kwargs = {"_lease": True} if _lease else {}
    if runtime_settings is not None:
        _lease_kwargs["runtime_settings"] = runtime_settings
    try:
        engine = await _load_or_wait(pool, model_id, http_request, **_lease_kwargs)
        if _lease and _leased_out is not None:
            _leased_out.append(model_id)
    except ModelNotFoundError as e:
        # Fallback to default model if enabled (LLM only)
        if (
            engine_type == EngineType.LLM
            and _server_state.global_settings
            and _server_state.global_settings.model.model_fallback
            and _server_state.default_model
        ):
            logger.info(
                f"Model '{model_id}' not found, falling back to "
                f"default model '{_server_state.default_model}'"
            )
            try:
                _wake_process_memory_enforcer(active=True)
                _fallback_kwargs = {"_lease": True} if _lease else {}
                fb_engine = await _load_or_wait(
                    pool, _server_state.default_model, http_request, **_fallback_kwargs
                )
                if _lease and _leased_out is not None:
                    _leased_out.append(_server_state.default_model)
                return fb_engine
            except Exception:
                pass  # Fall through to original 404

        # Show aliases instead of directory names for user-friendly display
        available = e.available_models
        sm = _server_state.settings_manager
        if sm:
            display = []
            for mid in available:
                ms = sm.get_settings(mid)
                display.append(ms.model_alias if ms.model_alias else mid)
            available = display
        detail = (
            f"Model '{model_id}' not found. "
            f"Available models: {', '.join(available) if available else '(none)'}"
        )
        raise HTTPException(status_code=404, detail=detail)
    except Exception as e:
        status_code = next(
            (code for exc_cls, code in _MODEL_LOAD_STATUS if isinstance(e, exc_cls)),
            None,
        )
        if status_code is not None:
            raise HTTPException(status_code=status_code, detail=str(e)) from e
        if isinstance(e, EnginePoolError):
            raise HTTPException(status_code=500, detail=str(e))
        raise

    # Validate engine type. If a lease was taken above but validation fails,
    # release it before raising so a rejected request never leaks an in_use
    # count (which would pin the engine non-evictable forever).
    try:
        if engine_type == EngineType.EMBEDDING:
            if not isinstance(engine, _lazy_import("EmbeddingEngine")):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not an embedding model. "
                    f"Use /v1/chat/completions for LLM models.",
                )
        elif engine_type == EngineType.RERANKER:
            if not isinstance(engine, _lazy_import("RerankerEngine")):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not a reranker model. "
                    f"Use a SequenceClassification model for reranking.",
                )
        elif engine_type == EngineType.DECISION:
            if not isinstance(engine, _lazy_import("DecisionEngine")):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not a decision model. "
                    f"Use a decision model such as Clef, OpenJev or Decision 3.0.",
                )
        elif engine_type == EngineType.LLM:
            # #507: non-LLM engines (STT/TTS/STS/Embedding/Reranker) previously
            # fell through and crashed on `engine.model_type` with an unhandled
            # 500. Reject with a clear 400 pointing the caller at the right
            # endpoint.
            if not isinstance(engine, _lazy_import("BaseEngine")) and not (
                _allow_embedding and isinstance(engine, _lazy_import("EmbeddingEngine"))
            ):
                _endpoint_hint = _suggest_endpoint_for_engine(engine)
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Model '{model_id}' is not an LLM / chat model. "
                        f"{_endpoint_hint}"
                    ),
                )
    except BaseException:
        if _lease and _leased_out:
            await pool.release_engine(_leased_out.pop())
        raise

    return engine


def _suggest_endpoint_for_engine(engine: object) -> str:
    """Return a one-line hint pointing at the correct endpoint for a non-LLM engine."""
    # Import audio engine classes lazily so that oMLX without the [audio]
    # extra still imports this module.
    try:
        from omlx.engine.stt import STTEngine as stt_engine_cls
    except Exception:  # pragma: no cover - defensive
        stt_engine_cls = None
    try:
        from omlx.engine.tts import TTSEngine as tts_engine_cls
    except Exception:  # pragma: no cover - defensive
        tts_engine_cls = None
    try:
        from omlx.engine.sts import STSEngine as sts_engine_cls
    except Exception:  # pragma: no cover - defensive
        sts_engine_cls = None

    if stt_engine_cls is not None and isinstance(engine, stt_engine_cls):
        return "Use /v1/audio/transcriptions for speech-to-text models."
    if tts_engine_cls is not None and isinstance(engine, tts_engine_cls):
        return "Use /v1/audio/speech for text-to-speech models."
    if sts_engine_cls is not None and isinstance(engine, sts_engine_cls):
        return "Use /v1/audio/process for speech-to-speech / audio processing models."
    if isinstance(engine, _lazy_import("EmbeddingEngine")):
        return "Use /v1/embeddings for embedding models."
    if isinstance(engine, _lazy_import("RerankerEngine")):
        return "Use /v1/rerank for reranker models."
    if isinstance(engine, _lazy_import("DecisionEngine")):
        return "Use /v1/systemone for decision models."
    return "Use the model's dedicated endpoint (see /v1/models)."


def _reject_lone_surrogates(request: BaseModel) -> None:
    # JSON allows lone surrogate escapes, but the tokenizer cannot encode them.
    field = find_lone_surrogate(request.model_dump(exclude_none=True))
    if field:
        raise InvalidRequestError(
            f"Invalid string in '{field}': unpaired UTF-16 surrogate "
            "(text was likely truncated through an emoji)",
            field=field,
        )


@dataclass
class _LLMEngineLease:
    """Release handle for an LLM engine lease taken from EnginePool."""

    model_id: str | None = None
    released: bool = False
    gpu_power_w: int | None = None
    http_request: FastAPIRequest | None = None

    def limit_gpu_power(self, watts: int | None) -> None:
        limiter = _server_state.gpu_power_limiter
        if watts is None or limiter is None or self.gpu_power_w is not None:
            return
        self.gpu_power_w = watts
        limiter.acquire(watts)

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        limiter = _server_state.gpu_power_limiter
        try:
            if self.gpu_power_w is not None and limiter is not None:
                limiter.release(self.gpu_power_w)
        finally:
            if self.model_id is not None:
                await get_engine_pool().release_engine(self.model_id)

    def abort_requested(self) -> bool:
        return self.abort_reason() is not None

    def abort_reason(self) -> str | None:
        if self.model_id is None or self.released:
            return None
        pool = _server_state.engine_pool
        if pool is None:
            return None
        get_reason = getattr(pool, "get_abort_requested_reason", None)
        if callable(get_reason):
            return get_reason(self.model_id)
        is_abort_requested = getattr(pool, "is_abort_requested", None)
        if not callable(is_abort_requested):
            return None
        return "hard memory pressure" if is_abort_requested(self.model_id) else None


async def _raise_if_llm_lease_abort_requested(lease: _LLMEngineLease) -> None:
    abort_reason = getattr(lease, "abort_reason", None)
    reason = abort_reason() if callable(abort_reason) else None
    if reason in ("manual admin unload", "manual unload"):
        raise HTTPException(
            status_code=409,
            detail="Request aborted because this model is being unloaded.",
        )
    if reason is not None:
        raise HTTPException(
            status_code=507,
            detail=(
                "Request aborted before scheduling because process memory "
                "pressure requested this model to unload. Retry with a shorter "
                "context or after memory pressure drops."
            ),
        )


async def get_engine_for_model(
    model: str | None = None,
    *,
    lease: _LLMEngineLease | None = None,
    allow_embedding: bool = False,
) -> BaseEngine:
    """
    Get LLM engine for the specified model (or default).

    This is a convenience wrapper around get_engine() for LLM models.

    Args:
        model: Model ID to get engine for, or None for default
        allow_embedding: Also accept an EmbeddingEngine (tokenizer routes).

    Returns:
        The loaded engine

    Raises:
        HTTPException: If model not found or memory error
    """
    if lease is None:
        return await get_engine(model, EngineType.LLM, _allow_embedding=allow_embedding)

    leased: list[str] = []
    engine = await get_engine(
        model,
        EngineType.LLM,
        _lease=True,
        _leased_out=leased,
        _allow_embedding=allow_embedding,
        http_request=lease.http_request,
    )
    if leased:
        lease.model_id = leased[0]
    return engine


def _serving_model_id(
    lease: _LLMEngineLease,
    requested_model: str | None,
) -> str | None:
    """Return the exact pool model selected for an LLM request."""
    return lease.model_id or resolve_model_id(requested_model) or requested_model


def _serving_attribution(
    resolved_model: str | None,
    requested_model: str | None,
) -> str | None:
    if resolved_model == resolve_model_id(requested_model):
        return None
    return resolved_model


async def _apply_request_residency(
    model_id: str | None,
    residency_seconds: int | None,
) -> None:
    if model_id is None or residency_seconds is None:
        return
    await get_engine_pool().apply_request_residency(model_id, residency_seconds)


async def get_embedding_engine(
    model: str, http_request: FastAPIRequest | None = None
) -> EmbeddingEngine:
    """
    Get embedding engine for the specified model.

    This is a convenience wrapper around get_engine() for embedding models.

    Args:
        model: Model ID to get engine for

    Returns:
        The loaded embedding engine

    Raises:
        HTTPException: If model not found, is not an embedding model, or memory error
    """
    return await get_engine(model, EngineType.EMBEDDING, http_request=http_request)


async def get_reranker_engine(
    model: str, http_request: FastAPIRequest
) -> RerankerEngine:
    """
    Get reranker engine for the specified model.

    This is a convenience wrapper around get_engine() for reranker models.

    Args:
        model: Model ID to get engine for

    Returns:
        The loaded reranker engine

    Raises:
        HTTPException: If model not found, is not a reranker model, or memory error
    """
    return await get_engine(model, EngineType.RERANKER, http_request=http_request)


@asynccontextmanager
async def acquire_embedding_engine(
    model: str,
    http_request: FastAPIRequest | None = None,
    *,
    residency_seconds: int | None = None,
):
    """Acquire an embedding engine with an atomic, eviction-proof in-use lease.

    Resolves + loads + validates exactly like get_embedding_engine, but holds
    the engine non-evictable for the duration of the request and releases the
    lease on the EXACT pool model_id the pool loaded (handles default-model
    fallback) in finally.
    """
    leased: list = []
    engine = await get_engine(
        model,
        EngineType.EMBEDDING,
        _lease=True,
        _leased_out=leased,
        http_request=http_request,
    )
    try:
        if leased:
            await _apply_request_residency(leased[0], residency_seconds)
        yield engine
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


@asynccontextmanager
async def acquire_reranker_engine(model: str, http_request: FastAPIRequest):
    """Acquire a reranker engine with an atomic, eviction-proof in-use lease.

    See acquire_embedding_engine for the lease/release contract.
    """
    leased: list = []
    engine = await get_engine(
        model,
        EngineType.RERANKER,
        _lease=True,
        _leased_out=leased,
        http_request=http_request,
    )
    try:
        yield engine
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


async def get_decision_engine(model: str, lease: _LLMEngineLease) -> DecisionEngine:
    """Get the decision engine for ``model`` and hold it under ``lease``.

    See get_engine for errors.
    """
    leased: list[str] = []
    engine = await get_engine(
        model,
        EngineType.DECISION,
        _lease=True,
        _leased_out=leased,
        http_request=lease.http_request,
    )
    if leased:
        lease.model_id = leased[0]
    lease.limit_gpu_power(_resolve_gpu_power_limit(None, model))
    return engine


def _resolve_baseline_sampling(
    model_settings: ModelSettings | None,
    global_sampling: SamplingDefaults,
    ocr_defaults: dict | None,
) -> tuple[dict[str, float | int | bool], dict[str, str]]:
    effective: dict[str, float | int | bool] = {}
    sources: dict[str, str] = {}

    def _set(key: str, value: float | int | bool, source: str) -> None:
        effective[key] = value
        sources[key] = source

    model_force = bool(getattr(model_settings, "force_sampling", False))
    global_force = bool(global_sampling.force_sampling)
    force = global_force or model_force
    _set(
        "force_sampling",
        force,
        "model" if model_force else ("global" if global_force else "default"),
    )

    temp = getattr(model_settings, "temperature", None)
    if temp is not None:
        _set("temperature", temp, "model")
    elif ocr_defaults and "temperature" in ocr_defaults:
        _set("temperature", ocr_defaults["temperature"], "ocr_default")
    else:
        _set("temperature", global_sampling.temperature, "global")

    top_p = getattr(model_settings, "top_p", None)
    if top_p is not None:
        _set("top_p", top_p, "model")
    else:
        _set("top_p", global_sampling.top_p, "global")

    top_k = getattr(model_settings, "top_k", None)
    if top_k is not None:
        _set("top_k", top_k, "model")
    elif not force and ocr_defaults and "top_k" in ocr_defaults:
        _set("top_k", ocr_defaults["top_k"], "ocr_default")
    else:
        _set("top_k", global_sampling.top_k, "global")

    min_p = getattr(model_settings, "min_p", None)
    if min_p is not None:
        _set("min_p", min_p, "model")
    else:
        _set("min_p", 0.0, "default")

    rep_penalty = getattr(model_settings, "repetition_penalty", None)
    if rep_penalty is not None:
        _set("repetition_penalty", rep_penalty, "model")
    elif ocr_defaults and "repetition_penalty" in ocr_defaults:
        _set("repetition_penalty", ocr_defaults["repetition_penalty"], "ocr_default")
    else:
        _set("repetition_penalty", global_sampling.repetition_penalty, "global")

    presence_penalty = getattr(model_settings, "presence_penalty", None)
    if presence_penalty is not None:
        _set("presence_penalty", presence_penalty, "model")
    else:
        _set("presence_penalty", 0.0, "default")

    return effective, sources


def _resolve_max_tokens(
    req_max_tokens: int | None,
    model_settings: ModelSettings | None,
    ocr_defaults: dict | None,
) -> int:
    if req_max_tokens is not None:
        return req_max_tokens
    if model_settings is not None and model_settings.max_tokens is not None:
        return model_settings.max_tokens
    if ocr_defaults and "max_tokens" in ocr_defaults:
        return ocr_defaults["max_tokens"]
    return _server_state.sampling.max_tokens


def get_sampling_params(
    req_temperature: float | None,
    req_top_p: float | None,
    model_id: str | None = None,
    req_top_k: int | None = None,
    req_repetition_penalty: float | None = None,
    req_min_p: float | None = None,
    req_presence_penalty: float | None = None,
    req_frequency_penalty: float | None = None,
    req_max_tokens: int | None = None,
    ocr_defaults: dict | None = None,
    req_xtc_probability: float | None = None,
    req_xtc_threshold: float | None = None,
) -> tuple[float, float, int, float, float, float, float, int, float, float]:
    """
    Get effective sampling parameters with per-model settings support.

    Priority:
    - If force_sampling is True (global or model level): force sampling knobs
      that affect token selection.
    - max_tokens is an output length cap, so it always uses
      request > model settings > ocr_defaults > global defaults.
    - Otherwise: request > model settings > ocr_defaults > global defaults.

    Returns:
        tuple of (temperature, top_p, top_k, repetition_penalty, min_p, presence_penalty, frequency_penalty, max_tokens, xtc_probability, xtc_threshold)
    """
    global_sampling = _server_state.sampling

    # Get per-model (or exposed-profile) settings if available
    model_settings = get_model_settings_for_request(model_id)

    # Resolve alias so physical-model defaults can still be found by real model ID
    model_id = resolve_model_id(model_id)

    # Resolve OCR defaults if not provided by caller
    if ocr_defaults is None and model_id:
        ocr_defaults = _get_ocr_defaults(model_id)

    baseline, _ = _resolve_baseline_sampling(
        model_settings, global_sampling, ocr_defaults
    )
    force = bool(baseline["force_sampling"])

    temperature = (
        req_temperature
        if not force and req_temperature is not None
        else float(baseline["temperature"])
    )
    top_p = (
        req_top_p if not force and req_top_p is not None else float(baseline["top_p"])
    )
    top_k = req_top_k if not force and req_top_k is not None else int(baseline["top_k"])
    repetition_penalty = (
        req_repetition_penalty
        if req_repetition_penalty is not None
        else float(baseline["repetition_penalty"])
    )
    min_p = req_min_p if req_min_p is not None else float(baseline["min_p"])
    presence_penalty = (
        req_presence_penalty
        if req_presence_penalty is not None
        else float(baseline["presence_penalty"])
    )

    # Frequency penalty: request > model settings > default (0.0)
    if req_frequency_penalty is not None:
        frequency_penalty = req_frequency_penalty
    elif (
        model_settings
        and getattr(model_settings, "frequency_penalty", None) is not None
    ):
        frequency_penalty = model_settings.frequency_penalty
    else:
        frequency_penalty = 0.0

    max_tokens = _resolve_max_tokens(req_max_tokens, model_settings, ocr_defaults)

    xtc_probability = req_xtc_probability if req_xtc_probability is not None else 0.0
    xtc_threshold = req_xtc_threshold if req_xtc_threshold is not None else 0.1

    logger.debug(
        f"Sampling params: temperature={temperature}, top_p={top_p}, top_k={top_k}, "
        f"repetition_penalty={repetition_penalty}, min_p={min_p}, presence_penalty={presence_penalty}, "
        f"frequency_penalty={frequency_penalty}, max_tokens={max_tokens}, "
        f"xtc_probability={xtc_probability}, xtc_threshold={xtc_threshold}"
        f"{' (forced)' if force else ''}"
        f"{f' (model: {model_id})' if model_id else ''}"
    )
    return (
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
        presence_penalty,
        frequency_penalty,
        max_tokens,
        xtc_probability,
        xtc_threshold,
    )


def _strip_synthetic_think_prefix(chunk_text: str, think_tag: str) -> str:
    return (
        chunk_text[len(think_tag) :] if chunk_text.startswith(think_tag) else chunk_text
    )


def _resolve_thinking_budget(request, model_id: str | None) -> int | None:
    """Resolve thinking budget: request param > model settings > None."""
    ms = get_model_settings_for_request(model_id)
    return resolve_thinking_budget(request, ms)


def _resolve_gpu_power_limit(request, model_id: str | None) -> int | None:
    """Return the lower of the request and model-settings GPU power caps."""
    limits = [getattr(request, "gpu_power_limit_w", None)]
    ms = get_model_settings_for_request(model_id)
    if ms:
        limits.append(ms.gpu_power_limit_w)
    # Responses requests keep extra fields unvalidated.
    limits = [
        watts
        for watts in limits
        if type(watts) is int and gpu_power.MIN_WATTS <= watts <= gpu_power.MAX_WATTS
    ]
    return min(limits) if limits else None


def _no_repeat_ngram_kwargs(request) -> dict[str, int]:
    size = getattr(request, "no_repeat_ngram_size", None)
    if not size:
        return {}
    window = getattr(request, "ngram_window", None) or 0
    return {"no_repeat_ngram_size": size, "ngram_window": window}


def _reject_unsupported_fields(request, engine: BaseEngine) -> None:
    for name in getattr(engine, "unsupported_request_fields", ()):
        if getattr(request, name, None):
            raise InvalidRequestError(
                f"{name} is not supported for this model.", field=name
            )


_MAX_LOGIT_BIAS_ENTRIES = 300


def _parse_logit_bias(
    request: object, engine: BaseEngine
) -> dict[str, dict[int, float]]:
    raw = getattr(request, "logit_bias", None)
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise InvalidRequestError(
            "logit_bias must be a JSON object mapping token ids to biases.",
            field="logit_bias",
        )
    if len(raw) > _MAX_LOGIT_BIAS_ENTRIES:
        raise InvalidRequestError(
            f"logit_bias names {len(raw)} tokens; at most {_MAX_LOGIT_BIAS_ENTRIES} are allowed.",
            field="logit_bias",
        )
    from .utils.tokenizer import resolve_vocab_size

    vocab_size = resolve_vocab_size(
        getattr(engine, "_vlm_model", None) or getattr(engine, "_model", None)
    )
    bias: dict[int, float] = {}
    for key, value in raw.items():
        if not (isinstance(key, str) and key.isascii() and key.isdigit()):
            raise InvalidRequestError(
                f"logit_bias key {key!r} is not a non-negative integer token id.",
                field="logit_bias",
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -100.0 <= float(value) <= 100.0
        ):
            raise InvalidRequestError(
                f"logit_bias value for token {key!r} must be between -100 and 100.",
                field="logit_bias",
            )
        token_id = int(key)
        if vocab_size is not None and token_id >= vocab_size:
            raise InvalidRequestError(
                f"logit_bias token id {token_id} is out of range for vocabulary size {vocab_size}.",
                field="logit_bias",
            )
        bias[token_id] = float(value)
    return {"logit_bias": bias}


_SAMPLING_NUMBER_RANGES = (
    ("min_p", 0.0, 1.0),
    ("xtc_probability", 0.0, 1.0),
    ("xtc_threshold", 0.0, 0.5),
    ("repetition_penalty", 0.0, None),
    ("temperature", None, None),
    ("top_p", None, None),
    ("presence_penalty", None, None),
    ("frequency_penalty", None, None),
)


def _validate_sampling_params(request) -> None:
    for name, low, high in _SAMPLING_NUMBER_RANGES:
        if name == "xtc_threshold" and not getattr(request, "xtc_probability", None):
            continue
        value = getattr(request, name, None)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (low is not None and value < low)
            or (high is not None and value > high)
        ):
            expected = "a finite number"
            if low is not None and high is not None:
                expected = f"a number between {low} and {high}"
            elif low is not None:
                expected = f"a number of at least {low}"
            raise InvalidRequestError(
                f"{name} must be {expected}, but is {value!r}.",
                field=name,
            )


def _ignore_eos_kwargs(request) -> dict[str, bool]:
    return {"ignore_eos": True} if getattr(request, "ignore_eos", False) else {}


def _lora_adapter_kwargs(
    engine: BaseEngine, model_id: str, resolved_model: str | None
) -> dict[str, str | None]:
    """Return the per-request ``lora_adapter`` for shared multi-LoRA engines."""
    sm = _server_state.settings_manager
    if sm is None or getattr(engine, "adapter_switch", None) is None:
        return {}
    runtime = sm.get_exposed_profile_runtime_settings_for_request(model_id)
    settings = runtime[1] if runtime else sm.get_settings(resolved_model or model_id)
    adapter = getattr(settings, "lora_adapter", None)
    return {"lora_adapter": adapter if adapter else None}


def _specprefill_kwargs(
    engine: BaseEngine, model_id: str, resolved_model: str
) -> dict[str, bool | float]:
    """Return the SpecPrefill values of the requested model or exposed profile.

    The attached draft serves requests with different values, so each one carries its own.
    """
    sm = _server_state.settings_manager
    if sm is None or not getattr(engine, "specprefill_draft_path", None):
        return {}
    runtime = sm.get_exposed_profile_runtime_settings_for_request(model_id)
    settings = runtime[1] if runtime else sm.get_settings(resolved_model)
    return {
        "specprefill": specprefill_draft(settings) == engine.specprefill_draft_path,
        "specprefill_keep_pct": settings.specprefill_keep_pct or DEFAULT_KEEP_RATE,
        "specprefill_threshold": settings.specprefill_threshold or DEFAULT_THRESHOLD,
    }


def _cache_kwargs(http_request: FastAPIRequest | None) -> dict[str, bool]:
    if http_request is None:
        return {}
    headers = http_request.headers
    if headers.get("X-oMLX-Cache", "").strip().lower() == "off":
        return {"bypass_prefix_cache": True}
    if headers.get("X-oMLX-Cache-Store", "").strip().lower() == "off":
        return {"skip_cache_store": True}
    return {}


def get_model_settings_for_request(model_id: str | None):
    """Return settings for the requested API model name via ModelSettingsManager."""
    sm = _server_state.settings_manager
    if not model_id or sm is None:
        return None

    resolved_model_id = resolve_model_id(model_id)
    if not hasattr(sm, "get_settings_for_request"):
        return sm.get_settings(resolved_model_id or model_id)

    return sm.get_settings_for_request(
        model_id,
        resolved_model_id=resolved_model_id,
    )


def get_claude_tier_aliases() -> dict[str, str]:
    """Return derived Claude Desktop tier aliases from global settings.

    Each entry maps a public slot ID (``claude-opus`` /
    ``claude-sonnet`` / ``claude-haiku``) to the model
    configured in the matching Claude Code tier. Returns an empty dict
    when Claude Desktop exposure is disabled (the default) or no tier is
    configured.
    """
    gs = _server_state.global_settings
    if gs is None:
        return {}
    return build_claude_tier_aliases(getattr(gs, "claude_code", None))


def _pool_resolve_model_id(
    pool, model_id: str, settings_manager, tier_aliases=None
) -> str:
    """Resolve via the pool, threading Claude tier aliases when present."""
    resolver = getattr(pool, "resolve_model_id", None)
    if not callable(resolver):
        return model_id
    if not tier_aliases:
        resolved = resolver(model_id, settings_manager)
    else:
        resolved = resolver(
            model_id, settings_manager, claude_tier_aliases=tier_aliases
        )
    return resolved if isinstance(resolved, str) else model_id


def resolve_model_id(model_id: str | None) -> str | None:
    """Resolve a model alias to its real model ID.

    Returns the resolved ID, or the original value if no alias match.
    """
    if model_id is None:
        return None
    pool = _server_state.engine_pool
    if pool is None:
        return model_id
    tier_aliases = get_claude_tier_aliases()
    resolved = _pool_resolve_model_id(
        pool, model_id, _server_state.settings_manager, tier_aliases
    )
    if resolved != model_id:
        return resolved

    entries = getattr(pool, "_entries", None)
    if isinstance(entries, dict) and model_id in entries:
        return resolved

    for candidate in ollama_model_id_candidates(model_id):
        if isinstance(entries, dict) and candidate in entries:
            return candidate
        candidate_resolved = _pool_resolve_model_id(
            pool, candidate, _server_state.settings_manager, tier_aliases
        )
        if candidate_resolved != candidate or (
            isinstance(entries, dict) and candidate_resolved in entries
        ):
            return candidate_resolved
    return resolved


async def _ensure_tokenizer_for_system_probe(
    engine: BaseEngine, messages: list
) -> None:
    """Load lazy engines before probing mid-conversation system placement."""
    if not has_nonleading_system_message(messages):
        return
    if getattr(engine, "tokenizer", None) is not None:
        return
    await engine.start()


def _unsupported_mid_system_policy() -> str:
    settings = _server_state.global_settings
    preserve_cache = True
    if settings is not None:
        preserve_cache = bool(
            getattr(settings.server, "preserve_mid_system_cache", True)
        )
    return "user_note_safe" if preserve_cache else "strict"


def _format_generation_speed_for_log(
    output,
    tokens_per_sec: float,
    *,
    is_diffusion: bool,
) -> str:
    if not is_diffusion:
        return f"{tokens_per_sec:.1f} tok/s"

    parts = [f"{tokens_per_sec:.1f} tok/s e2e"]
    output_tps = float(getattr(output, "generation_tps", 0.0) or 0.0)
    if output_tps > 0:
        parts.append(f"output={output_tps:.1f} tok/s")
    canvas_tps = float(getattr(output, "diffusion_canvas_tps", 0.0) or 0.0)
    if canvas_tps > 0:
        parts.append(f"canvas={canvas_tps:.1f} tok/s")
    prompt_tps = float(getattr(output, "prompt_tps", 0.0) or 0.0)
    if prompt_tps > 0:
        parts.append(f"prompt={prompt_tps:.1f} tok/s")
    work_tps = float(getattr(output, "diffusion_work_tps", 0.0) or 0.0)
    if work_tps > 0:
        parts.append(f"work={work_tps:.1f} tok/s")
    steps = int(getattr(output, "diffusion_denoising_steps", 0) or 0)
    if steps > 0:
        parts.append(f"steps={steps}")
    return ", ".join(parts)


def _resolve_metric_durations(
    output,
    *,
    is_diffusion: bool,
    prefill_duration: float = 0.0,
    generation_duration: float = 0.0,
) -> tuple[float, float]:
    if not is_diffusion:
        return prefill_duration, generation_duration

    prompt_tps = float(getattr(output, "prompt_tps", 0.0) or 0.0)
    if prompt_tps > 0:
        prefill_duration = output.prompt_tokens / prompt_tps

    generation_tps = float(getattr(output, "generation_tps", 0.0) or 0.0)
    if generation_tps > 0:
        generation_duration = output.completion_tokens / generation_tps

    return prefill_duration, generation_duration


def _usage_timing_fields(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    ttft: float | None,
    prefill_duration: float,
    generation_duration: float,
    cached_tokens: int = 0,
) -> dict:
    """Timing fields for a non-streaming Usage, computed like the final streaming chunk.

    The prompt rate counts only the tokens prefilled in this request: cached
    prefix tokens were restored, not computed, during prefill_duration.
    """
    computed = max(prompt_tokens - (cached_tokens or 0), 0)
    return {
        "time_to_first_token": round(ttft, 2) if ttft is not None else None,
        "prompt_eval_duration": (
            round(prefill_duration, 2) if prefill_duration > 0 else None
        ),
        "generation_duration": round(generation_duration, 2),
        "prompt_tokens_per_second": (
            round(computed / prefill_duration, 2) if prefill_duration > 0 else None
        ),
        "generation_tokens_per_second": (
            round(completion_tokens / generation_duration, 2)
            if generation_duration > 0
            else None
        ),
    }


def _get_ocr_defaults(model_id: str | None) -> dict | None:
    """Get OCR generation defaults for a model, or None if not an OCR model."""
    if model_id is None:
        return None
    pool = _server_state.engine_pool
    if pool is None:
        return None
    entry = pool.get_entry(model_id)
    if entry is None:
        return None
    from .engine.vlm import OCR_MODEL_GENERATION_DEFAULTS, OCR_MODEL_TYPES

    cmt = getattr(entry, "config_model_type", "")
    if cmt in OCR_MODEL_TYPES:
        return OCR_MODEL_GENERATION_DEFAULTS.get(cmt)
    return None


def _configured_max_context_window(model_id: str | None = None) -> int | None:
    """
    Get the configured max context window limit.

    Resolution:
        1. **Per-model override** (admin UI / settings.json) — always
           wins. An operator who has set a per-model number knows what
           they want; ``max_context_window_policy`` does not clamp it.
        2. **Model-config-discovered native context length** (#1308),
           optionally clamped by the operator policy: if
           ``sampling.max_context_window_policy`` is set, return
           ``min(native, policy)``; otherwise return ``native`` as-is.
        3. **Fallback default** from ``SamplingSettings.max_context_window``
           — only used when neither tier 1 nor tier 2 yields a value.
           Treated as a default, NOT capped by the policy; existing
           ``settings.json`` files carrying the historical ``32768``
           default keep working unchanged after upgrade.

    The policy field is intentionally nullable and unset by default so
    no existing install behavior shifts. Setting it engages
    ``min(native, policy)`` across every model whose native context is
    discoverable; per-model overrides remain the operator's escape
    hatch for individual models that should exceed the policy.

    Returns:
        Max context window token count, or ``None`` if no tier resolves
        (only possible when neither the model nor the global default
        provides a value, which shouldn't happen in practice).
    """
    # Resolve alias for physical model metadata, but keep requested alias settings.
    requested_model_id = model_id
    model_settings = get_model_settings_for_request(requested_model_id)
    model_id = resolve_model_id(model_id)

    # Priority 1: transient load override, then explicit per-model override (not capped by policy)
    pool = _server_state.engine_pool
    if model_id and pool is not None:
        entry = pool.get_entry(model_id)
        runtime_ctx = (
            getattr(entry, "runtime_max_context_window", None)
            if entry is not None
            else None
        )
        if isinstance(runtime_ctx, int):
            return runtime_ctx
    if model_settings and model_settings.max_context_window is not None:
        return model_settings.max_context_window

    # Priority 2: model-native context, optionally clamped by policy
    if model_id and pool is not None:
        entry = pool.get_entry(model_id)
        if entry is not None and entry.model_context_length is not None:
            native = entry.model_context_length
            policy = getattr(_server_state.sampling, "max_context_window_policy", None)
            if policy is not None and policy > 0:
                return min(native, policy)
            return native

    # Priority 3: fallback default (not capped — preserves legacy
    # settings.json behavior).
    return _server_state.sampling.max_context_window


def get_max_context_window(model_id: str | None = None) -> int | None:
    """
    Get effective max context window limit.

    The configured limit (see ``_configured_max_context_window``), lowered to
    the context a loaded engine planned for itself: Splash fits its window to
    its memory budget, and a longer prompt should get the standard context
    overflow error here rather than a failure inside Splash.
    """
    pool = _server_state.engine_pool
    settings = _server_state.global_settings
    model_settings = getattr(settings, "model", None)
    if (
        model_id
        and pool is not None
        and getattr(model_settings, "model_fallback", False)
    ):
        resolved_id = resolve_model_id(model_id)
        if resolved_id is not None and pool.get_entry(resolved_id) is None:
            model_id = _server_state.default_model or model_id
    limit = _configured_max_context_window(model_id)
    if not model_id or pool is None:
        return limit
    entry = pool.get_entry(resolve_model_id(model_id))
    planned = getattr(getattr(entry, "engine", None), "max_context_tokens", None)
    if isinstance(planned, int) and planned > 0 and (limit is None or planned < limit):
        return planned
    return limit


def get_embedding_max_length(
    model_id: str | None = None,
    request_max_length: int | None = None,
) -> int | None:
    """Get max token length for embedding requests.

    Returns ``None`` when neither the request nor the server's
    ``max_context_window`` pins a limit, so the embedding model resolves its
    own configured context length (``max_position_embeddings`` / tokenizer
    ``model_max_length`` in ``MLXEmbeddingModel._resolve_max_length``) instead
    of re-truncating long-context models at the legacy 512-token cap (#1687).
    """
    if request_max_length is not None:
        return request_max_length

    return get_max_context_window(model_id)


def get_rerank_max_length(
    model_id: str | None = None,
    request_max_length: int | None = None,
) -> int | None:
    """Get max token length for a rerank query-document pair.

    Mirrors ``get_embedding_max_length`` (#1687). An explicit request value
    wins; otherwise a per-model ``max_context_window`` override (set in the
    admin model settings, the same field LLM/VLM and embedding models use)
    applies. When neither is set it returns ``None`` so the reranker resolves
    its own declared ``model_max_length`` instead of being capped at the
    legacy 8192 default. The global sampling default is deliberately not
    consulted here: it is tuned for chat models and would under- or over-cap a
    reranker whose ceiling is a property of the weights, not the session.
    """
    if request_max_length is not None:
        return request_max_length

    settings = get_model_settings_for_request(model_id)
    if settings is not None and settings.max_context_window is not None:
        return settings.max_context_window
    return None


def _attach_prepared_prompt_kwargs(
    chat_kwargs: dict[str, Any],
    prepared_prompt: tuple[str, list[int]] | None,
) -> None:
    if prepared_prompt is None:
        return
    prepared_media = getattr(prepared_prompt, "media", None)
    if prepared_media is not None:
        chat_kwargs["_prepared_prompt"] = (prepared_prompt[0], prepared_prompt[1])
        chat_kwargs["_prepared_media"] = prepared_media
    else:
        chat_kwargs["_prepared_prompt"] = prepared_prompt


def _prepare_chat_prompt_for_request(
    engine: BaseEngine,
    messages: list,
    tools: list | None = None,
    chat_template_kwargs: dict | None = None,
    is_partial: bool | None = None,
) -> tuple[int, tuple[str, list[int]] | None]:
    # Subclasses (e.g. distributed) have their own prompt handling;
    # TransformersLLMEngine reuses BatchedEngine's _prepared_prompt for text
    # requests and replaces it with _ImagePrompt when images are present.
    engine_type = type(engine)
    if engine_type in (
        _lazy_import("BatchedEngine"),
        _lazy_import("VLMBatchedEngine"),
    ) or (
        engine_type.__name__ == "TransformersLLMEngine"
        and engine_type is _lazy_import("TransformersLLMEngine")
    ):
        prepared = engine.prepare_chat_prompt(
            messages, tools, chat_template_kwargs, is_partial
        )
        return len(prepared[1]), prepared
    return (
        engine.count_chat_tokens(
            messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
        ),
        None,
    )


def _encode_completion_prompt(engine: BaseEngine, prompt: str) -> list[int]:
    return list(engine.tokenizer.encode(prompt))


async def _prepare_prompt_off_loop(engine: BaseEngine, prepare, *args, **kwargs):
    """Call ``prepare(engine, ...)`` in a worker thread for BaseEngine instances.

    Encoding a long prompt on the event loop stalls every other stream.
    """
    if isinstance(engine, _lazy_import("BaseEngine")):
        return await asyncio.to_thread(prepare, engine, *args, **kwargs)
    return prepare(engine, *args, **kwargs)


async def _compile_grammar_off_loop(
    engine: BaseEngine,
    structured_outputs: object | None = None,
    response_format: object | None = None,
    chat_template_kwargs: dict | None = None,
    reasoning_parser: str | None = None,
    tools: object | None = None,
    tool_choice_policy: ToolChoicePolicy | None = None,
) -> object | None:
    is_forced_tool = tool_choice_policy is not None and tool_choice_policy.is_forced
    if (
        not is_forced_tool
        and _build_format_element(structured_outputs, response_format) is None
    ):
        return None
    return await asyncio.to_thread(
        _compile_grammar_for_request,
        engine,
        structured_outputs=structured_outputs,
        response_format=response_format,
        chat_template_kwargs=chat_template_kwargs,
        reasoning_parser=reasoning_parser,
        tools=tools,
        tool_choice_policy=tool_choice_policy,
    )


class _ContextLengthExceededError(HTTPException):
    # Clients compact only on overflow errors they recognize: this OpenAI code,
    # "prompt is too long: N tokens > M", or "maximum context length".
    code = "context_length_exceeded"


def validate_context_window(
    num_prompt_tokens: int, model_id: str | None = None
) -> None:
    """
    Validate that prompt token count does not exceed max context window.

    Raises HTTPException 400 if the prompt is too long.
    """
    max_ctx = get_max_context_window(model_id)
    if max_ctx and num_prompt_tokens > max_ctx:
        raise _ContextLengthExceededError(
            status_code=400,
            detail=(
                f"Prompt is too long: {num_prompt_tokens} tokens > "
                f"{max_ctx} maximum context length"
            ),
        )


def init_server(
    model_dirs: str | list[str],
    scheduler_config=None,
    api_key: str | None = None,
    global_settings: Any | None = None,
):
    """
    Initialize server with model directories for multi-model serving.

    Args:
        model_dirs: Path or list of paths to directories containing model subdirectories
        scheduler_config: Scheduler config for BatchedEngine
        api_key: API key for authentication (optional)
        global_settings: GlobalSettings instance (optional)

    Note:
        - Pinned models and default model are managed via admin page (model_settings.json)
        - Sampling parameters (max_tokens, temperature, etc.) are per-model settings

    Raises:
        ValueError: If network authentication is unsafe, the model directory
            doesn't exist, or no models are found.
    """
    from pathlib import Path

    from .model_settings import ModelSettingsManager
    from .utils.network import network_auth_error

    if global_settings is not None:
        auth_error = network_auth_error(
            global_settings.server.host,
            api_key,
            global_settings.auth.skip_api_key_verification,
        )
        if auth_error:
            raise ValueError(auth_error)

    if global_settings is not None:
        global_settings.ensure_inference_auth_setting()

    # Store API key
    _server_state.api_key = api_key
    _server_state.global_settings = global_settings
    _server_state.bind_host = (
        global_settings.server.host if global_settings is not None else None
    )
    if allows_unauthenticated_inference():
        logger.warning(
            "Unauthenticated inference is enabled on %s. Anyone who can connect "
            "can use inference, stored Responses, audio, MCP tools, and web "
            "search/fetch. Management endpoints still require authentication "
            "on non-loopback binds.",
            _server_state.bind_host,
        )
    from .custom_kernels.quant_matmul.fast import mlx_lacks_nax_kernels

    if mlx_lacks_nax_kernels():
        logger.warning(
            "This Mac supports NAX, but the installed mlx.metallib has no NAX "
            "kernels, so models run slower. Install the macos26-27 DMG or an "
            "mlx-metal wheel for macOS 26 or newer."
        )
    from .cluster.exposure import distributed_inference_enabled as is_enabled

    _server_state.distributed_inference_enabled = is_enabled(global_settings)
    if _server_state.distributed_inference_enabled:
        _register_cluster_routes()
    response_state_dir = None
    # Keep Responses state in memory while the SSD cache dir is unavailable.
    if global_settings and not global_settings.cache.is_ssd_cache_dir_unavailable():
        response_state_dir = (
            global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
            / "response-state"
        )
    _server_state.responses_store = ResponseStore(state_dir=response_state_dir)

    # Initialize auth with persistent secret key
    if global_settings:
        if not global_settings.auth.secret_key:
            import secrets as _secrets

            global_settings.auth.secret_key = _secrets.token_hex(32)
            global_settings.save()
            logger.info("Generated and saved new auth secret key")
        from .admin.auth import init_auth

        init_auth(
            global_settings.auth.secret_key, lambda: _server_state.global_settings
        )

    # Configure CORS middleware from settings
    cors_origins = global_settings.server.cors_origins if global_settings else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"CORS origins: {cors_origins}")

    # Initialize model settings manager
    base_path = (
        Path(global_settings.base_path) if global_settings else Path.home() / ".omlx"
    )
    _server_state.settings_manager = ModelSettingsManager(base_path)
    _server_state.gpu_power_limiter = gpu_power.GpuPowerLimiter(base_path)
    _server_state.gpu_power_limiter.recover()

    # Get pinned models from settings file only (managed via admin page)
    pinned_models = _server_state.settings_manager.get_pinned_model_ids()

    # Get default model from settings file only (managed via admin page)
    settings_default = _server_state.settings_manager.get_default_model_id()

    # Load default sampling values from global settings
    # Per-model settings will override these via get_sampling_params()
    if global_settings and global_settings.sampling:
        _server_state.sampling = SamplingDefaults(
            max_context_window=global_settings.sampling.max_context_window,
            max_context_window_policy=getattr(
                global_settings.sampling, "max_context_window_policy", None
            ),
            max_tokens=global_settings.sampling.max_tokens,
            temperature=global_settings.sampling.temperature,
            top_p=global_settings.sampling.top_p,
            top_k=global_settings.sampling.top_k,
            repetition_penalty=getattr(
                global_settings.sampling, "repetition_penalty", 1.0
            ),
        )
    else:
        _server_state.sampling = SamplingDefaults()

    # Normalize model_dirs to list
    dir_list = [model_dirs] if isinstance(model_dirs, str) else list(model_dirs)
    if global_settings and hasattr(global_settings, "get_effective_model_dirs"):
        dir_list = [str(d) for d in global_settings.get_effective_model_dirs()]

    # Create directories if needed
    for md in dir_list:
        try:
            if create_model_dir(Path(md)):
                logger.warning(f"Model directory created (empty): {md}")
        except OSError as e:
            logger.warning(f"Model directory unavailable, skipping: {md} ({e})")

    # Create engine pool. The pool consults enforcer.get_final_ceiling()
    # for pre-load admission — wired up later in startup once the enforcer
    # is constructed.
    _server_state.engine_pool = EnginePool(
        scheduler_config=scheduler_config,
    )
    _server_state.engine_pool.configure_gpu_keep_warm(
        global_settings.server.gpu_keep_warm_interval if global_settings else 0.5,
        (
            global_settings.server.gpu_keep_warm_idle_window
            if global_settings
            else 300.0
        ),
    )
    from .cluster.pairing import configure_pairing_manager
    from .cluster.registry import (
        configure_cluster_registry,
        configure_device_registry,
        get_device_registry,
    )
    from .cluster.strategy_benchmarks import configure_strategy_benchmark_store

    _server_state.engine_pool._cluster_registry = configure_cluster_registry(base_path)
    configure_strategy_benchmark_store(base_path)
    # Cluster: stable node identity + trusted device inventory. Best
    # effort — a failure here must never block local inference. Configured
    # before the pairing manager so pairing approvals persist into the real
    # device registry instead of the schema-compatible fallback store.
    try:
        from .cluster.identity import configure_node_identity

        configure_node_identity(base_path)
        configure_device_registry(base_path / "cluster" / "devices.json")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Cluster identity/device stores unavailable: %s", exc)
    try:
        device_registry = get_device_registry()
    except RuntimeError:
        device_registry = None
    # Cluster pairing manager, bridged onto Module A's DeviceRegistry when
    # available (DeviceRegistryBridge adapts the API and fails loudly on
    # drift); otherwise the schema-compatible fallback store is used. Resolve
    # capabilities lazily because the discovery service starts later.
    from .cluster.discovery import announced_addrs, announced_caps

    configure_pairing_manager(
        base_path,
        registry=device_registry,
        caps_provider=announced_caps,
        address_provider=announced_addrs,
        http_port=global_settings.server.port if global_settings else 8000,
    )

    # Discover models (use pinned models from settings file)
    _server_state.engine_pool._settings_manager = _server_state.settings_manager
    if global_settings is not None:
        _server_state.engine_pool.single_model_mode = (
            global_settings.model.single_model_mode
        )
    _server_state.engine_pool.discover_models(dir_list, pinned_models)
    _server_state.engine_pool.apply_settings_overrides(_server_state.settings_manager)

    if _server_state.engine_pool.model_count == 0:
        logger.warning(
            f"No models found in {', '.join(dir_list)}. Add models to serve them."
        )

    # Set default model (from settings file, fallback to first model)
    available_models = _server_state.engine_pool.get_model_ids()
    if available_models:
        if settings_default:
            if settings_default in available_models:
                _server_state.default_model = settings_default
            else:
                logger.warning(
                    f"Default model '{settings_default}' not found, using first model"
                )
                _server_state.default_model = available_models[0]
        else:
            _server_state.default_model = available_models[0]
    else:
        _server_state.default_model = None

    # Reset server metrics for fresh start (with all-time persistence)
    stats_path = base_path / "stats.json"
    reset_server_metrics(
        stats_path=stats_path,
        usage_history_enabled=getattr(
            getattr(global_settings, "usage", None), "usage_history", True
        ),
    )

    logger.info(
        f"Server initialized with {_server_state.engine_pool.model_count} models"
    )
    if _server_state.default_model:
        logger.info(f"Default model: {_server_state.default_model}")
    else:
        logger.info("No default model (no models available)")
    if global_settings and getattr(global_settings, "memory", None):
        logger.info(
            f"Memory guard tier: {global_settings.memory.memory_guard_tier} "
            f"(guard {'on' if global_settings.memory.prefill_memory_guard else 'off'})"
        )
    logger.info(f"Default max tokens: {_server_state.sampling.max_tokens}")
    if api_key:
        logger.info("API key authentication: enabled")

    # Initialize HuggingFace downloader
    from .admin.hf_downloader import HFDownloader
    from .admin.routes import set_hf_downloader
    from .settings import resolve_default_base_path

    tasks_base = (
        Path(global_settings.base_path)
        if global_settings is not None
        else resolve_default_base_path()
    )

    async def _refresh_models_after_download():
        if _server_state.engine_pool and _server_state.settings_manager:
            pinned = _server_state.settings_manager.get_pinned_model_ids()
            _server_state.engine_pool.discover_models(pinned_models=pinned)
            _server_state.engine_pool.apply_settings_overrides(
                _server_state.settings_manager
            )
            logger.info("Model pool refreshed after download completion")

    _server_state.hf_downloader = HFDownloader(
        model_dir=dir_list[0],  # Downloads go to primary directory
        on_complete=_refresh_models_after_download,
        tasks_file=tasks_base / "hf_download_tasks.json",
    )
    set_hf_downloader(_server_state.hf_downloader)
    logger.info("HF Downloader initialized")

    # Initialize ModelScope downloader (optional - requires modelscope SDK)
    try:
        from .admin.ms_downloader import MS_SDK_AVAILABLE, MSDownloader

        if MS_SDK_AVAILABLE:
            from .admin.routes import set_ms_downloader

            _server_state.ms_downloader = MSDownloader(
                model_dir=dir_list[0],
                on_complete=_refresh_models_after_download,
                tasks_file=tasks_base / "ms_download_tasks.json",
            )
            set_ms_downloader(_server_state.ms_downloader)
            logger.info("ModelScope Downloader initialized")
        else:
            logger.info("ModelScope SDK not installed, MS downloader disabled")
    except ImportError:
        logger.info("ModelScope support not available")

    # Initialize oQ Quantizer
    from .admin.oq_manager import OQManager
    from .admin.routes import set_oq_manager

    _server_state.oq_manager = OQManager(
        model_dirs=[str(d) for d in dir_list],
        on_complete=_refresh_models_after_download,
    )
    set_oq_manager(_server_state.oq_manager)
    logger.info("oQ Quantizer initialized")

    # Initialize HuggingFace uploader
    from .admin.hf_uploader import HFUploader
    from .admin.routes import set_hf_uploader

    _server_state.hf_uploader = HFUploader(
        model_dirs=[str(d) for d in dir_list],
    )
    set_hf_uploader(_server_state.hf_uploader)
    logger.info("HF Uploader initialized")


_KEEPALIVE_SENTINEL = object()

_KEEPALIVE_COMMENT = ": keep-alive\n\n"
# The delta carries "role":"assistant" because this frame is the FIRST event
# of every stream and some accumulators type the whole stream from the first
# chunk's role: LangChain.js builds a generic ChatMessageChunk when it is
# absent, and merging the real chunks into it silently discards all
# tool_call_chunks (#2074, hits n8n AI Agent workflows). Cloud APIs open every
# stream with a role chunk, so clients rely on it; the OpenAI SDKs, openai-go,
# and LangChain all tolerate the duplicate role in later chunks.
_KEEPALIVE_CHAT_CHUNK = (
    'data: {"id":"chatcmpl-keepalive","object":"chat.completion.chunk",'
    '"created":0,"model":"keepalive",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":""},'
    '"finish_reason":null}]}\n\n'
)
_KEEPALIVE_COMPLETION_CHUNK = (
    'data: {"id":"cmpl-keepalive","object":"text_completion","created":0,'
    '"model":"keepalive",'
    '"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":null}]}\n\n'
)


def _completion_keepalive_chunk(response_id: str, model: str) -> str:
    """Keepalive with the stream's id/model and a current creation timestamp.

    See ``_chat_keepalive_chunk`` for why each identity field must match.
    """
    return (
        'data: {"id":"' + response_id + '","object":"text_completion",'
        '"created":' + str(int(time.time())) + ","
        '"model":' + json.dumps(model) + ","
        '"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":null}]}\n\n'
    )


_KEEPALIVE_ANTHROPIC_PING = 'event: ping\ndata: {"type":"ping"}\n\n'


def _resolve_keepalive(
    protocol: str, *, responses_state: _ResponsesStreamState | None = None
) -> str | Callable[[], str | None] | None:
    """Pick a wire-level keepalive frame for the given API protocol.

    Returns None when the configured mode disables keepalive for this protocol.
    Modes: "chunk" (default, protocol-aware), "comment" (legacy SSE comment),
    "off" (no keepalive). Some clients (e.g. OpenClaw / WorkBuddy) cannot parse
    SSE comment lines, so the chunk mode emits valid no-op events instead.
    """
    global_settings = _server_state.global_settings
    mode = "chunk"
    if global_settings is not None:
        mode = getattr(global_settings.server, "sse_keepalive_mode", "chunk")
    if mode == "off":
        return None
    if mode == "comment":
        return _KEEPALIVE_COMMENT
    if protocol == "openai_chat":
        return _KEEPALIVE_CHAT_CHUNK
    if protocol == "openai_completion":
        return _KEEPALIVE_COMPLETION_CHUNK
    if protocol == "anthropic":
        return _KEEPALIVE_ANTHROPIC_PING
    if protocol == "openai_responses":
        # Responses events need the real response id and a fresh sequence
        # number, so a static frame cannot be reused here.
        return responses_state.keepalive if responses_state is not None else None
    return None


def _chat_keepalive_chunk(response_id: str, model: str) -> str:
    """Keepalive with the stream's id/model and a current creation timestamp.

    The static ``_KEEPALIVE_CHAT_CHUNK`` carries a sentinel id
    (``chatcmpl-keepalive``) that differs from the real completion chunks.
    Strict OpenAI stream accumulators (e.g. the official ``openai-go`` SDK)
    assume every chunk in one streamed completion shares a single ``id``: they
    latch the first chunk's id and silently drop later chunks whose id differs,
    discarding the real ``tool_calls``/``finish_reason``/``usage``. Emitting the
    keepalive with the stream's own ``response_id`` makes it a true no-op for
    those clients while remaining a parseable data event for clients that can't
    handle SSE comment lines.

    Callers pass ``request.model`` because every real chunk carries it: clients
    that latch the stream's model and ``created`` from the first chunk would
    otherwise report the sentinel ``"keepalive"`` model and epoch 0. The frame
    is built when the stream is set up, so ``created`` is stamped then, just as
    each real chunk stamps its own creation time.

    The delta must also carry ``"role":"assistant"`` — see the comment on
    ``_KEEPALIVE_CHAT_CHUNK`` (accumulators that type the stream from the
    first chunk's role drop tool_call_chunks without it, #2074).
    """
    return (
        'data: {"id":"' + response_id + '","object":"chat.completion.chunk",'
        '"created":' + str(int(time.time())) + ","
        '"model":' + json.dumps(model) + ","
        '"choices":[{"index":0,"delta":{"role":"assistant","content":""},'
        '"finish_reason":null}]}\n\n'
    )


async def _safe_anext(ait):
    """Wrapper for __anext__ that converts StopAsyncIteration to a sentinel.

    StopAsyncIteration cannot propagate through asyncio.Task (raises RuntimeError),
    so we catch it here and return a sentinel value instead.
    """
    try:
        return await ait.__anext__()
    except StopAsyncIteration:
        return _KEEPALIVE_SENTINEL


_PROMPT_PROGRESS_POLL_S = 0.5


@dataclass(frozen=True)
class _PromptProgress:
    """llama.cpp ``prompt_progress`` payload. Token counts include the cache."""

    total: int
    cache: int
    processed: int
    time_ms: int


async def _with_prompt_progress(
    outputs: AsyncIterator[GenerationOutput],
    request_id: str,
) -> AsyncIterator[GenerationOutput | _PromptProgress]:
    """Interleave ``_PromptProgress`` events before the first engine output.

    Event order matches llama.cpp: 0% (``processed == cache``), strictly
    increasing updates, then 100% right before the first output.
    """
    tracker = get_prefill_tracker()
    ait = outputs.__aiter__()
    start = time.monotonic()
    task: asyncio.Future | None = asyncio.ensure_future(_safe_anext(ait))
    totals: tuple[int, int] | None = None
    sent = -1
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_PROMPT_PROGRESS_POLL_S)
            if done:
                break
            entry = tracker.get(request_id)
            # SpecPrefill phases count draft-scored and sparse tokens, not the prompt.
            if (
                not entry
                or entry.get("phase") != "prefill"
                or not entry.get("prompt_tokens")
                or entry["total"] <= 0
            ):
                continue
            if totals is None:
                totals = (entry["prompt_tokens"], entry["cached_tokens"])
                # Like llama.cpp, count time from prefill start, not queue entry.
                start = entry.get("prefill_started_at") or start
                yield _PromptProgress(totals[0], totals[1], totals[1], 0)
                sent = totals[1]
            total, cache = totals
            # Tracker counts cover only the uncached suffix.
            processed = cache + (total - cache) * entry["processed"] // entry["total"]
            if sent < processed < total:
                # Stamp with the scheduler's update time, not the poll time.
                time_ms = int((entry["last_time"] - start) * 1000)
                yield _PromptProgress(total, cache, processed, time_ms)
                sent = processed
        first = task.result()
        task = None
        if first is _KEEPALIVE_SENTINEL:
            return
        if totals is None and first.prompt_tokens > 0:
            cache = min(first.cached_tokens, first.prompt_tokens)
            totals = (first.prompt_tokens, cache)
            yield _PromptProgress(totals[0], totals[1], totals[1], 0)
            sent = totals[1]
        if totals is not None and sent < totals[0]:
            time_ms = int((time.monotonic() - start) * 1000)
            yield _PromptProgress(totals[0], totals[1], totals[0], time_ms)
        yield first
        async for output in ait:
            yield output
    finally:
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await _aclose_async_iterator(outputs)


# Carries the engine request id, the id /admin/api/stats lists.
_REQUEST_ID_HEADER = "X-oMLX-Request-ID"


def _get_disconnect_signal(
    http_request: FastAPIRequest | None,
) -> _ClientDisconnectSignal | None:
    if http_request is None:
        return None
    scope = getattr(http_request, "scope", None)
    if not isinstance(scope, dict):
        return None
    signal = scope.get(_DISCONNECT_SIGNAL_SCOPE_KEY)
    return signal if isinstance(signal, _ClientDisconnectSignal) else None


class _StreamDisconnectTracker:
    def __init__(self, http_request: FastAPIRequest | None) -> None:
        self.route_group = _route_group_for_request(http_request)
        self._signal = _get_disconnect_signal(http_request)
        self.completed = False
        self.error_recorded = False
        self._disconnect_recorded = False

    def __enter__(self) -> _StreamDisconnectTracker:
        if self._signal is not None:
            self._signal.enter_tracked_stream(self.route_group)
        return self

    def record_disconnect(self) -> None:
        if self._signal is not None:
            self._signal.record_client_disconnect(self.route_group)
            self._disconnect_recorded = True
            return
        if not self._disconnect_recorded:
            self._disconnect_recorded = True
            get_server_metrics().record_stream_abort(
                "client_disconnect", self.route_group
            )

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None and issubclass(exc_type, Exception):
            self.error_recorded = True
        if not self.completed and not self.error_recorded:
            self.record_disconnect()
        if self._signal is not None:
            self._signal.exit_tracked_stream()


async def _with_request_disconnect_abort(
    generator: AsyncIterator[str],
    http_request: FastAPIRequest,
    engine: BaseEngine,
    request_id: str,
) -> AsyncIterator[str]:
    """Bind one public response transport to one inference request."""

    route_group = _route_group_for_request(http_request)
    signal = _get_disconnect_signal(http_request)
    abort = getattr(engine, "abort_request", None)
    token: int | None = None
    if signal is not None:
        signal.enter_tracked_stream(route_group)
    if (
        getattr(engine, "supports_request_scoped_abort", False)
        and callable(abort)
        and signal is not None
    ):

        async def abort_disconnected_request() -> None:
            signal.record_client_disconnect(route_group)
            await abort(
                request_id,
                reason="public client transport disconnected",
                error_code="client_disconnected",
            )

        token = signal.register(abort_disconnected_request)

    try:
        async for chunk in generator:
            yield chunk
    finally:
        if token is not None and signal is not None:
            signal.unregister(token)
        if signal is not None:
            signal.exit_tracked_stream()
        await _aclose_async_iterator(generator)


async def _with_sse_keepalive(
    generator: AsyncIterator[str],
    http_request: Optional["FastAPIRequest"] = None,
    interval: float = 10.0,
    disconnect_poll: float = 2.0,
    keepalive_chunk: str | Callable[[], str | None] | None = _KEEPALIVE_COMMENT,
    *,
    protocol: str | StreamProtocol = StreamProtocol.OPENAI_CHAT,
    responses_state: _ResponsesStreamState | None = None,
    anthropic_state: _AnthropicStreamState | None = None,
) -> AsyncIterator[str]:
    """Wrap an SSE generator to send periodic keepalive frames.

    During long prefill (e.g. 90k tokens), no SSE events are emitted,
    causing clients with read timeouts (like Claude Code) to disconnect.
    This wrapper periodically yields a keepalive frame to hold the
    connection open. The frame format depends on caller-supplied
    keepalive_chunk: a legacy SSE comment, a protocol-aware no-op event,
    or None to disable emission entirely. A callable can build a fresh event
    with per-stream state, returning None when no keepalive should be emitted.

    When http_request is provided, also polls for client disconnect
    between prefill steps. This detects cancellation during long prefills
    where uvicorn's ASGI disconnect message is not delivered until after
    the generator yields.
    """
    ait = generator.__aiter__()
    anext = ait.__anext__
    loop = asyncio.get_running_loop()
    task = None
    keepalive_elapsed = 0.0
    next_disconnect_check = (
        time.monotonic() + disconnect_poll if http_request is not None else None
    )

    async def client_disconnected() -> bool:
        try:
            disconnected = await http_request.is_disconnected()
        except Exception as e:
            logger.debug(f"is_disconnected() check failed: {e}")
            return False  # is_disconnected() can fail if scope is already closed
        if disconnected:
            logger.info(
                "Client disconnected during streaming (is_disconnected), cancelling"
            )
        return disconnected

    async def resume_anext(awaitable, yielded):
        while True:
            try:
                if yielded is None:
                    await asyncio.sleep(0)
                    value = None
                else:
                    if getattr(yielded, "_asyncio_future_blocking", False):
                        yielded._asyncio_future_blocking = False
                    value = await yielded
            except BaseException as exc:
                try:
                    yielded = awaitable.throw(exc)
                except StopIteration as stop:
                    return stop.value
                except StopAsyncIteration:
                    return _KEEPALIVE_SENTINEL
            else:
                try:
                    yielded = awaitable.send(value)
                except StopIteration as stop:
                    return stop.value
                except StopAsyncIteration:
                    return _KEEPALIVE_SENTINEL

    async def await_anext(awaitable):
        try:
            return await awaitable
        except StopAsyncIteration:
            return _KEEPALIVE_SENTINEL

    with _StreamDisconnectTracker(http_request) as tracker:
        try:
            # Send initial keepalive immediately so clients with short read
            # timeouts (e.g. openclaw ~15s) don't disconnect during prefill.
            if keepalive_chunk is not None:
                chunk = (
                    keepalive_chunk() if callable(keepalive_chunk) else keepalive_chunk
                )
                if chunk is not None:
                    yield chunk

            while True:
                # A continuously-ready token stream never enters the timeout branch
                # below. Probe on elapsed wall time as well so aborting a fast client
                # still closes the upstream generator and its inference request.
                if (
                    next_disconnect_check is not None
                    and time.monotonic() >= next_disconnect_check
                ):
                    next_disconnect_check = time.monotonic() + disconnect_poll
                    if await client_disconnected():
                        tracker.record_disconnect()
                        return
                task = None
                failure = None
                result = ""
                keepalive_elapsed = 0.0
                try:
                    awaitable = anext()
                    send = getattr(awaitable, "send", None)
                    if send is None:
                        task = loop.create_task(await_anext(awaitable))
                    else:
                        try:
                            yielded = send(None)
                        except StopIteration as stop:
                            if stop.value is _KEEPALIVE_SENTINEL:
                                tracker.completed = True
                                return
                            result = stop.value
                        else:
                            task = loop.create_task(resume_anext(awaitable, yielded))
                except StopAsyncIteration:
                    tracker.completed = True
                    return
                except Exception as e:
                    failure = e
                if task is not None:
                    while not task.done():
                        # Use shorter poll interval for disconnect detection,
                        # accumulate time for keepalive emission
                        wait_time = disconnect_poll if http_request else interval
                        done, _ = await asyncio.wait({task}, timeout=wait_time)
                        if done:
                            break
                        # Check for client disconnect
                        if http_request is not None:
                            next_disconnect_check = time.monotonic() + disconnect_poll
                            if await client_disconnected():
                                tracker.record_disconnect()
                                return
                        # Send keepalive at the configured interval
                        keepalive_elapsed += wait_time
                        if keepalive_elapsed >= interval:
                            keepalive_elapsed = 0.0
                            if keepalive_chunk is not None:
                                chunk = (
                                    keepalive_chunk()
                                    if callable(keepalive_chunk)
                                    else keepalive_chunk
                                )
                                if chunk is not None:
                                    yield chunk
                    if task.done():
                        finished_task = task
                        task = None
                        try:
                            result = finished_task.result()
                        except Exception as e:
                            failure = e
                        else:
                            if result is _KEEPALIVE_SENTINEL:
                                tracker.completed = True
                                return
                if failure is not None:
                    _record_stream_exception(failure, route_group=tracker.route_group)
                    tracker.error_recorded = True
                    _log_stream_exception(failure, "SSE generator")
                    for frame in format_sse_error_frames(
                        protocol,
                        failure,
                        responses_state=responses_state,
                        anthropic_state=anthropic_state,
                    ):
                        yield frame
                    return
                yield result
        finally:
            # Starlette's cancelled response scope would cancel this cleanup again
            # and cut it short, e.g. closing an upstream connection.
            with anyio.CancelScope(shield=True):
                try:
                    if task is not None:
                        if not task.done():
                            task.cancel()
                            try:
                                await task
                            except (
                                asyncio.CancelledError,
                                StopAsyncIteration,
                                RequestAbortedError,
                            ):
                                pass
                            except Exception as e:
                                logger.debug(
                                    f"SSE generator raised during teardown: {e}"
                                )
                        elif not task.cancelled():
                            exc = task.exception()
                            if exc is not None and not isinstance(
                                exc, (StopAsyncIteration, RequestAbortedError)
                            ):
                                if not isinstance(exc, Exception):
                                    raise exc
                                logger.debug(
                                    f"SSE generator failed before teardown: {exc}"
                                )
                finally:
                    if hasattr(ait, "aclose"):
                        await ait.aclose()


async def _run_with_disconnect_guard(
    http_request: FastAPIRequest | None,
    coro,
    poll_interval: float = 1.0,
):
    """Run a coroutine with client disconnect detection.

    For non-streaming requests, FastAPI/uvicorn does NOT automatically cancel
    the handler coroutine when a client disconnects. This helper polls
    is_disconnected() periodically and cancels the task on disconnect,
    which triggers CancelledError -> abort_request() in EngineCore.generate()
    to free scheduler/GPU resources.
    """
    with _StreamDisconnectTracker(http_request) as tracker:
        task = asyncio.create_task(coro)
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=poll_interval)
                if done:
                    break
                if http_request is not None and await http_request.is_disconnected():
                    tracker.record_disconnect()
                    logger.info("Client disconnected, cancelling generation task")
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    return None
            result = task.result()
            tracker.completed = True
            return result
        finally:
            if not task.done():
                task.cancel()
                with anyio.CancelScope(shield=True):
                    with suppress(BaseException):
                        await task


# Below this, prefer racing the coroutine to a real HTTP status code over
# committing early to the keepalive-streaming fallback (see
# _json_response_or_keepalive). Matches the keepalive loop's own
# disconnect_poll cadence -- short enough that ordinary requests never
# notice it, long enough that it isn't just a formality.
_JSON_KEEPALIVE_GRACE_S = 2.0


def _json_keepalive_mode() -> str:
    global_settings = _server_state.global_settings
    if global_settings is not None:
        return getattr(global_settings.server, "json_keepalive_mode", "off")
    return "off"


async def _with_json_keepalive(
    http_request: FastAPIRequest,
    coro_or_task,
    interval: float = 10.0,
    disconnect_poll: float = 2.0,
    *,
    protocol: str | StreamProtocol | None = None,
) -> AsyncIterator[str]:
    """Send keepalive spaces while waiting for a coroutine or task.

    For non-streaming requests, the HTTP response body is buffered until
    generation finishes, causing client read timeouts on long prefills.
    This wrapper uses StreamingResponse to send space characters as
    keepalive. JSON parsers ignore leading whitespace, so the final
    response parses normally.

    Callers reaching this generator via ``_json_response_or_keepalive``
    have already confirmed the task is still running past the grace period
    -- from this point on, HTTP has committed the response status to 200
    (the status line ships with the first byte), so a failure discovered
    here can only be reported through the JSON body, never the status code.
    ``asyncio.ensure_future`` is a no-op when given an already-scheduled
    task, so passing either shape is safe.
    """
    resolved_protocol = resolve_stream_protocol(protocol, request=http_request)
    task = asyncio.ensure_future(coro_or_task)
    keepalive_elapsed = 0.0

    with _StreamDisconnectTracker(http_request) as tracker:
        try:
            yield " "
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=disconnect_poll)
                if done:
                    break
                if http_request is not None:
                    try:
                        disconnected = await http_request.is_disconnected()
                        if disconnected:
                            tracker.record_disconnect()
                            logger.info(
                                "Client disconnected during non-streaming response, cancelling"
                            )
                            task.cancel()
                            with suppress(asyncio.CancelledError, StopAsyncIteration):
                                await task
                            return
                    except Exception:
                        pass
                keepalive_elapsed += disconnect_poll
                if keepalive_elapsed >= interval:
                    keepalive_elapsed = 0.0
                    yield " "
            try:
                result = task.result()
            except PrefillMemoryExceededError as e:
                _record_stream_exception(e, route_group=tracker.route_group)
                tracker.error_recorded = True
                if http_request is not None:
                    _record_http_error(http_request, 400)
                logger.warning(f"JSON keepalive prefill rejected: {e}")
                yield json.dumps(format_json_error_body(resolved_protocol, e))
                return
            except DecodeMemoryExceededError as e:
                _record_stream_exception(e, route_group=tracker.route_group)
                tracker.error_recorded = True
                if http_request is not None:
                    _record_http_error(http_request, 503)
                logger.warning(f"JSON keepalive decode memory exceeded: {e}")
                yield json.dumps(format_json_error_body(resolved_protocol, e))
                return
            except RequestAbortedError as e:
                _record_stream_exception(e, route_group=tracker.route_group)
                tracker.error_recorded = True
                if http_request is not None:
                    _record_http_error(http_request, 409)
                logger.warning("JSON keepalive request aborted: %s", e)
                yield json.dumps(format_json_error_body(resolved_protocol, e))
                return
            except HTTPException as e:
                # Headers are already sent; preserve the API error in the body.
                _record_stream_exception(e, route_group=tracker.route_group)
                tracker.error_recorded = True
                if http_request is not None:
                    _record_http_error(http_request, e.status_code)
                logger.warning(
                    "JSON keepalive request failed (%d): %s", e.status_code, e.detail
                )
                yield json.dumps(format_json_error_body(resolved_protocol, e))
                return
            except Exception as e:
                _record_stream_exception(e, route_group=tracker.route_group)
                tracker.error_recorded = True
                if (
                    http_request is not None
                    and hasattr(http_request, "url")
                    and hasattr(http_request, "method")
                ):
                    handler = next(
                        (
                            app.exception_handlers[cls]
                            for cls in type(e).__mro__
                            if cls in app.exception_handlers
                        ),
                        None,
                    )
                    if handler is not None:
                        handled = handler(http_request, e)
                        response = (
                            await handled if inspect.isawaitable(handled) else handled
                        )
                        yield bytes(response.body).decode()
                        return
                if http_request is not None:
                    _record_http_error(http_request, 500)
                logger.error("JSON keepalive request error: %s", e)
                yield json.dumps(format_json_error_body(resolved_protocol, e))
                return
            if result is not None:
                yield result
            tracker.completed = True
        finally:
            if not task.done():
                task.cancel()
                # Same shielded drain as _with_sse_keepalive.
                with anyio.CancelScope(shield=True):
                    with suppress(asyncio.CancelledError, StopAsyncIteration):
                        await task


class _CleanupStreamingResponse(StreamingResponse):
    """StreamingResponse that runs ``on_unstarted`` if ASGI finishes before body iteration starts.

    When a client disconnects or ASGI aborts before Starlette enters
    ``body_iterator``, a generator wrapped with ``_release_after_stream``
    never starts and its ``finally`` block never runs, leaking the
    ``EnginePool`` lease. Tracking whether iteration started guarantees
    immediate cleanup on unstarted streams.
    """

    def __init__(
        self,
        content: AsyncIterator[Any],
        *args: Any,
        on_unstarted: Callable[[], Awaitable[None]] | None = None,
        **kwargs: Any,
    ) -> None:
        self._body_started = False
        self._cleanup_ran = False
        self._on_unstarted = on_unstarted
        super().__init__(self._track_body(content), *args, **kwargs)

    async def _track_body(self, content: AsyncIterator[Any]) -> AsyncIterator[Any]:
        self._body_started = True
        async for chunk in content:
            yield chunk

    async def cleanup_if_unstarted(self) -> None:
        if (
            not self._body_started
            and not self._cleanup_ran
            and self._on_unstarted is not None
        ):
            self._cleanup_ran = True
            await self._on_unstarted()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.cleanup_if_unstarted()


async def _json_response_or_keepalive(
    http_request: FastAPIRequest,
    coro,
    *,
    media_type: str = "application/json",
    headers: dict | None = None,
    lease: "_LLMEngineLease | None" = None,
    protocol: str | StreamProtocol | None = None,
) -> Response:
    """Resolve a non-streaming JSON-body coroutine.

    In the default ``"off"`` mode, runs ``coro`` under disconnect detection,
    releases ``lease`` on exit, lets exceptions propagate to FastAPI's
    exception handlers for real HTTP 4xx/5xx status codes, and returns a
    plain ``Response``.

    In opt-in ``"space"`` mode, races ``coro`` against
    ``_JSON_KEEPALIVE_GRACE_S`` and falls back to leading-space keepalive
    streaming for long-running requests.
    """
    resolved_protocol = resolve_stream_protocol(protocol, request=http_request)
    if lease is not None:
        try:
            await _raise_if_llm_lease_abort_requested(lease)
        except BaseException:
            if inspect.iscoroutine(coro):
                coro.close()
            await lease.release()
            raise

    if _json_keepalive_mode() != "space":
        try:
            result = await _run_with_disconnect_guard(http_request, coro)
        finally:
            if lease is not None:
                with anyio.CancelScope(shield=True):
                    await lease.release()
        return Response(
            content=result if result is not None else b"",
            media_type=media_type,
            headers=headers,
        )
    task = asyncio.ensure_future(coro)
    try:
        done, _pending = await asyncio.wait({task}, timeout=_JSON_KEEPALIVE_GRACE_S)
    except BaseException:
        # The handler can unwind during the grace period (server shutdown,
        # middleware cancellation, or another request-level abort). The task
        # was scheduled independently by ensure_future(), so cancellation does
        # not propagate into it automatically. Drain it before releasing the
        # lease; otherwise inference can continue after ModelRegistry considers
        # the engine idle and eligible for unload.
        task.cancel()
        with suppress(BaseException):
            await task
        if lease is not None:
            await lease.release()
        raise
    if done:
        if lease is not None:
            await lease.release()
        try:
            result = task.result()
        except PrefillMemoryExceededError as e:
            _record_http_error(http_request, 400)
            logger.warning(f"JSON keepalive prefill rejected (fast path): {e}")
            return JSONResponse(
                status_code=400,
                content=format_json_error_body(resolved_protocol, e),
                headers=headers,
            )
        except DecodeMemoryExceededError as e:
            _record_http_error(http_request, 503)
            logger.warning(f"JSON keepalive decode memory exceeded (fast path): {e}")
            return JSONResponse(
                status_code=503,
                content=format_json_error_body(resolved_protocol, e),
                headers=headers,
            )
        return Response(content=result, media_type=media_type, headers=headers)

    if lease is not None:
        try:
            await _raise_if_llm_lease_abort_requested(lease)
        except BaseException:
            task.cancel()
            with suppress(BaseException):
                await task
            await lease.release()
            raise

    generator = _with_json_keepalive(http_request, task, protocol=resolved_protocol)
    if lease is not None:
        generator = _release_after_stream(generator, lease)

    async def _cleanup_unstarted_keepalive() -> None:
        task.cancel()
        with suppress(BaseException):
            await task
        if lease is not None:
            await lease.release()

    return _CleanupStreamingResponse(
        generator,
        media_type=media_type,
        headers=headers,
        on_unstarted=_cleanup_unstarted_keepalive,
    )


@app.get("/health")
async def health(response: Response):
    """Health check endpoint.

    Answers 503 with status "loading" while the startup pinned-model
    preload is still running: the port is already bound (liveness for
    watchdogs, #2184) but the server is not ready to serve those models.
    """
    mcp_info = None
    if _server_state.mcp_manager is not None:
        connected = sum(
            1
            for s in _server_state.mcp_manager.get_server_status()
            if s.state.value == "connected"
        )
        total = len(_server_state.mcp_manager.get_server_status())
        mcp_info = {
            "enabled": True,
            "servers_connected": connected,
            "servers_total": total,
            "tools_available": len(_server_state.mcp_manager.get_all_tools()),
        }

    pool_status = None
    if _server_state.engine_pool is not None:
        enforcer = _server_state.process_memory_enforcer
        ceiling = 0
        if enforcer is not None:
            try:
                ceiling = enforcer.get_final_ceiling()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Health memory ceiling unavailable: %s", exc)
        pool_status = {
            "model_count": _server_state.engine_pool.model_count,
            "loaded_count": _server_state.engine_pool.loaded_model_count,
            "final_ceiling": ceiling,
            "current_model_memory": _server_state.engine_pool.current_model_memory,
        }

    from .custom_kernels import native_kernel_status

    loading = not _server_state.pinned_preload_complete
    if loading:
        response.status_code = 503
    return {
        "status": "loading" if loading else "healthy",
        "default_model": _server_state.default_model,
        "engine_pool": pool_status,
        "mcp": mcp_info,
        "pid": os.getpid(),
        "custom_kernels": native_kernel_status(),
    }


@app.get("/api/status")
async def server_status(_: ApiKeyDep):
    """Lightweight status endpoint for external tool polling (statuslines, scripts)."""
    from .custom_kernels import native_kernel_status
    from .model_discovery import format_size
    from .server_metrics import get_server_metrics

    metrics = get_server_metrics()
    snapshot = metrics.get_snapshot()

    pool = _server_state.engine_pool

    models_discovered = 0
    models_loaded = 0
    models_loading = 0
    loaded_models = []
    model_memory_used = 0
    model_memory_max = None

    if pool is not None:
        models_discovered = pool.model_count
        models_loaded = pool.loaded_model_count
        loaded_models = pool.get_loaded_model_ids()
        model_memory_used = pool.current_model_memory
        enforcer = _server_state.process_memory_enforcer
        if enforcer is not None:
            try:
                model_memory_max = enforcer.get_final_ceiling()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Status memory ceiling unavailable: %s", exc)
        for entry in pool._entries.values():
            if entry.is_loading:
                models_loading += 1

    # Aggregate active/waiting requests across all loaded engines
    active_requests = 0
    waiting_requests = 0
    if pool is not None:
        for entry in pool._entries.values():
            engine = entry.engine
            if engine is None:
                continue
            active_requests += engine.active_request_count()
            async_core = getattr(engine, "_engine", None)
            if async_core is None:
                continue
            core = getattr(async_core, "engine", None)
            if core is None:
                continue
            sched = getattr(core, "scheduler", None)
            if sched is not None:
                waiting_requests += len(getattr(sched, "waiting", []))

    return {
        "status": "ok",
        "version": __version__,
        "uptime_seconds": snapshot["uptime_seconds"],
        "models_discovered": models_discovered,
        "models_loaded": models_loaded,
        "models_loading": models_loading,
        "default_model": _server_state.default_model,
        "loaded_models": loaded_models,
        "total_requests": snapshot["total_requests"],
        "active_requests": active_requests,
        "waiting_requests": waiting_requests,
        "total_prompt_tokens": snapshot["total_prompt_tokens"],
        "total_completion_tokens": snapshot["total_completion_tokens"],
        "total_cached_tokens": snapshot["total_cached_tokens"],
        "cache_efficiency": snapshot["cache_efficiency"],
        "avg_prefill_tps": snapshot["avg_prefill_tps"],
        "avg_generation_tps": snapshot["avg_generation_tps"],
        "model_memory_used": model_memory_used,
        "model_memory_max": model_memory_max,
        "model_memory_used_formatted": (
            format_size(model_memory_used) if model_memory_used else "0B"
        ),
        "model_memory_max_formatted": (
            format_size(model_memory_max) if model_memory_max else "unlimited"
        ),
        "custom_kernels": native_kernel_status(),
        "ane_prefill": _ane_prefill_status(pool),
        "reliability": snapshot["reliability"],
    }


def _ane_prefill_status(pool) -> dict:
    """Aggregate the Qwen ANE prefill state across loaded models.

    Best-effort and defensive: any model that never attempted ANE prefill is
    omitted, so an empty ``models`` list means no loaded model uses it. Lets a
    statusline distinguish "ANE active on N layers" from a silent no-op.
    """
    result = {"patch_available": False, "configured_models": 0, "models": []}
    if pool is None:
        return result
    try:
        from .patches.qwen35_ane_prefill import qwen35_ane_prefill_status
    except Exception:  # noqa: BLE001 - patch optional at runtime
        return result
    # "patch importable", not "ANE hardware present": eligibility is decided
    # per model at enable time and reported through the per-model entries.
    result["patch_available"] = True
    try:
        for model_id, entry in pool._entries.items():
            engine = getattr(entry, "engine", None)
            mdl = (
                getattr(engine, "_model", None) or getattr(engine, "_vlm_model", None)
                if engine is not None
                else None
            )
            if mdl is None:
                continue
            st = qwen35_ane_prefill_status(mdl)
            if not st["attempted"]:
                continue
            st["model_id"] = model_id
            result["models"].append(st)
            if st["configured"]:
                result["configured_models"] += 1
    except Exception as exc:  # noqa: BLE001 - status must never fail the endpoint
        logger.warning("ANE prefill status unavailable: %s", exc)
    return result


def _markitdown_virtual_model_status() -> dict:
    return {
        "id": MARKITDOWN_MODEL_ID,
        "model_path": "builtin://markitdown",
        "loaded": True,
        "is_loading": False,
        "loading_started_at": None,
        "estimated_size": 0,
        "actual_size": 0,
        "pinned": False,
        "engine_type": "markitdown",
        "model_type": "markitdown",
        "config_model_type": "markitdown",
        "thinking_default": None,
        "preserve_thinking_default": None,
        "source_type": "builtin",
        "source_repo_id": None,
        "last_access": None,
    }


def _markitdown_is_visible() -> bool:
    return markitdown_model_visible(_server_state.global_settings)


def _with_markitdown_status(status: dict) -> dict:
    if not _markitdown_is_visible():
        return status

    augmented = dict(status)
    models = list(augmented.get("models", []))
    if not any(m.get("id") == MARKITDOWN_MODEL_ID for m in models):
        models.append(_markitdown_virtual_model_status())
    augmented["models"] = models
    augmented["model_count"] = len(models)
    augmented["loaded_count"] = sum(1 for m in models if m.get("loaded"))
    return augmented


def _with_exposed_profile_status(status: dict) -> dict:
    settings_manager = _server_state.settings_manager
    if settings_manager is None:
        return status

    list_profiles = getattr(settings_manager, "list_exposed_profile_models", None)
    if not callable(list_profiles):
        return status

    augmented = dict(status)
    models = [dict(m) for m in augmented.get("models", [])]
    by_id = {m.get("id"): m for m in models}
    existing_ids = set(by_id)
    for profile in list_profiles():
        source_model_id = profile.get("source_model_id")
        profile_model_id = profile.get("model_id")
        if (
            not source_model_id
            or not profile_model_id
            or source_model_id not in by_id
            or profile_model_id in existing_ids
        ):
            continue
        profile_status = dict(by_id[source_model_id])
        profile_status.update(
            {
                "id": profile_model_id,
                "source_model_id": source_model_id,
                "profile_name": profile.get("name"),
                "profile_api_name": profile.get("api_name"),
                "profile_display_name": profile.get("display_name"),
            }
        )
        models.append(profile_status)
        existing_ids.add(profile_model_id)

    augmented["models"] = models
    augmented["model_count"] = len(models)
    augmented["loaded_count"] = sum(1 for m in models if m.get("loaded"))
    return augmented


async def _preprocess_markitdown_files_for_llm(
    request: ChatCompletionRequest,
) -> ChatCompletionRequest:
    if not request_has_file_parts(request.messages):
        return request

    try:
        messages = await preprocess_markitdown_file_parts_async(
            request.messages,
            global_settings=_server_state.global_settings,
            engine_pool=_server_state.engine_pool,
            settings_manager=_server_state.settings_manager,
            get_sampling_params=get_sampling_params,
            fail_when_disabled=True,
            allow_missing_historical_files=True,
        )
    except MarkItDownRequestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return request.model_copy(update={"messages": messages})


def _build_markitdown_chat_response(
    request: ChatCompletionRequest,
    markdown: str,
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(content=markdown),
                finish_reason="stop",
            )
        ],
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )


async def _stream_markitdown_chat_response(
    request: ChatCompletionRequest,
    markdown_chunks: AsyncIterator[str],
    response_id: str | None = None,
) -> AsyncIterator[str]:
    response_id = response_id or f"chatcmpl-{uuid.uuid4().hex[:8]}"
    role_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(role="assistant"),
            )
        ],
    )
    yield f"data: {role_chunk.model_dump_json(exclude_none=True)}\n\n"

    emitted = False
    async for markdown in markdown_chunks:
        if not markdown:
            continue
        emitted = True
        content_chunk = ChatCompletionChunk(
            id=response_id,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(content=markdown),
                )
            ],
        )
        yield f"data: {content_chunk.model_dump_json(exclude_none=True)}\n\n"

    if not emitted:
        raise MarkItDownRequestError(
            "No text or supported file content found for MarkItDown.",
            status_code=400,
        )

    final_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(),
                finish_reason="stop",
            )
        ],
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"

    if request.stream_options and request.stream_options.include_usage:
        usage_chunk = ChatCompletionChunk(
            id=response_id,
            model=request.model,
            choices=[],
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )
        yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

    yield "data: [DONE]\n\n"


async def _create_markitdown_chat_completion(
    request: ChatCompletionRequest,
    http_request: FastAPIRequest,
):
    if not _markitdown_is_visible():
        raise HTTPException(
            status_code=404,
            detail=f"Model not found: {MARKITDOWN_MODEL_ID}",
        )

    if request.stream:
        response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        keepalive = _resolve_keepalive("openai_chat")
        if keepalive == _KEEPALIVE_CHAT_CHUNK:
            keepalive = _chat_keepalive_chunk(response_id, request.model)
        markdown_chunks = stream_messages_to_markdown_async(
            request.messages,
            global_settings=_server_state.global_settings,
            engine_pool=_server_state.engine_pool,
            settings_manager=_server_state.settings_manager,
            get_sampling_params=get_sampling_params,
            latest_user_only=True,
        )
        return StreamingResponse(
            _with_sse_keepalive(
                _stream_markitdown_chat_response(
                    request,
                    markdown_chunks,
                    response_id=response_id,
                ),
                http_request=http_request,
                keepalive_chunk=keepalive,
            ),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )

    async def _build_markitdown_completion():
        try:
            markdown = await convert_messages_to_markdown_async(
                request.messages,
                global_settings=_server_state.global_settings,
                engine_pool=_server_state.engine_pool,
                settings_manager=_server_state.settings_manager,
                get_sampling_params=get_sampling_params,
                latest_user_only=True,
            )
        except MarkItDownRequestError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not markdown:
            raise HTTPException(
                status_code=400,
                detail="No text or supported file content found for MarkItDown.",
            )

        logger.info("MarkItDown completion converted request to markdown")
        return _build_markitdown_chat_response(
            request,
            markdown,
        ).model_dump_json(exclude_none=True)

    return await _json_response_or_keepalive(
        http_request, _build_markitdown_completion()
    )


async def _list_visible_models() -> list[ModelInfo]:
    models = []
    favorite_ids: set[str] = set()

    if _server_state.engine_pool is not None:
        status = _server_state.engine_pool.get_status()
        model_types = {m["id"]: m.get("model_type") for m in status["models"]}
        settings_manager = _server_state.settings_manager

        hide_helpers = bool(
            _server_state.global_settings is not None
            and _server_state.global_settings.model.hide_helper_models
        )
        # Set of draft-model references (paths / repo ids) pointed at by other
        # models' speculative settings — used to flag "helper" drafters that
        # only differ from a chat model by being referenced elsewhere.
        referenced_drafts: set[str] = (
            settings_manager.get_referenced_draft_models()
            if hide_helpers and settings_manager
            else set()
        )

        excluded_model_ids: set[str] = set()
        for m in status["models"]:
            model_id = m["id"]
            display_id = model_id
            ms = None
            if settings_manager:
                ms = settings_manager.get_settings(model_id)
                if ms.model_alias:
                    display_id = ms.model_alias
            # Per-model hide: user-selected, always applied.
            is_hidden = ms is not None and ms.is_hidden
            # Global helper hide: skip drafters when the toggle is on. A model
            # is a drafter if intrinsically flagged at discovery (config marker)
            # or referenced as another model's draft.
            is_hidden_helper = hide_helpers and (
                m.get("is_helper")
                or model_id in referenced_drafts
                or m.get("model_path") in referenced_drafts
                or (m.get("source_repo_id") in referenced_drafts)
            )
            # A GGUF no external engine can serve is listed in the admin only.
            unservable = m.get("model_format") == "gguf" and bool(
                await _server_state.engine_pool.external_engine_problem(model_id, ms)
            )
            if is_hidden or is_hidden_helper or unservable:
                excluded_model_ids.add(model_id)
                continue
            if ms is not None and ms.is_favorite:
                favorite_ids.add(display_id)
            models.append(
                ModelInfo(
                    id=display_id,
                    owned_by="omlx",
                    model_type=m.get("model_type"),
                    max_model_len=get_max_context_window(model_id),
                )
            )
            extra_ids = [a for a in ms.all_aliases() if a != display_id] if ms else []
            for extra_id in extra_ids:
                if ms is not None and ms.is_favorite:
                    favorite_ids.add(extra_id)
                models.append(
                    ModelInfo(
                        id=extra_id,
                        owned_by="omlx",
                        model_type=m.get("model_type"),
                        max_model_len=get_max_context_window(model_id),
                    )
                )
        # Both sets are needed by the exposed-profile and Claude tier-alias
        # blocks below, and the latter runs with or without a settings manager,
        # so they are built here rather than inside the settings guard.
        physical_ids = set(model_types)
        existing_ids = {m.id for m in models}
        if settings_manager:
            for profile in settings_manager.list_exposed_profile_models():
                source_model_id = profile["source_model_id"]
                profile_model_id = profile["model_id"]
                if (
                    source_model_id not in physical_ids
                    or source_model_id in excluded_model_ids
                    or profile_model_id in existing_ids
                ):
                    continue
                models.append(
                    ModelInfo(
                        id=profile_model_id,
                        owned_by="omlx",
                        model_type=model_types.get(source_model_id),
                        max_model_len=get_max_context_window(profile_model_id),
                    )
                )
                existing_ids.add(profile_model_id)

        # Claude Desktop tier aliases: derived, non-persisted slot IDs
        # that resolve at runtime to the configured Claude Code tier models.
        # Skipped (with a warning, never a crash) when the slot collides with
        # an existing model ID or an exposed custom alias, and when the tier
        # names a model that is not discovered: resolution hands the raw tier
        # value to pool.get_engine, which only accepts physical model IDs, so
        # a stale or aliased tier would list a slot no request can serve.
        tier_aliases = get_claude_tier_aliases()
        if tier_aliases:
            custom_aliases = (
                settings_manager.get_custom_aliases() if settings_manager else set()
            )
            created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            for slot_id, tier_model in tier_aliases.items():
                if (
                    slot_id in existing_ids
                    or slot_id in physical_ids
                    or slot_id in custom_aliases
                ):
                    logger.warning(
                        "Skipping Claude Desktop tier alias %r: collides with "
                        "an existing model ID or custom alias",
                        slot_id,
                    )
                    continue
                if tier_model not in physical_ids:
                    logger.warning(
                        "Skipping Claude Desktop tier alias %r: tier model %r "
                        "is not an available model",
                        slot_id,
                        tier_model,
                    )
                    continue
                max_tokens = _server_state.sampling.max_tokens
                tier_ms = get_model_settings_for_request(tier_model)
                if tier_ms is not None and tier_ms.max_tokens is not None:
                    max_tokens = tier_ms.max_tokens
                models.append(
                    ClaudeTierModelInfo(
                        id=slot_id,
                        owned_by="omlx",
                        model_type=model_types.get(tier_model),
                        max_model_len=get_max_context_window(tier_model),
                        display_name=tier_model,
                        created_at=created_at,
                        anthropic_family_tier=CLAUDE_DESKTOP_TIER_FAMILY.get(slot_id),
                        is_family_default=True,
                        max_tokens=max_tokens,
                    )
                )
                existing_ids.add(slot_id)

    if _markitdown_is_visible() and not any(
        m.id == MARKITDOWN_MODEL_ID for m in models
    ):
        models.append(
            ModelInfo(id=MARKITDOWN_MODEL_ID, owned_by="omlx", model_type="markitdown")
        )

    if macos_say.enabled(_server_state.global_settings):
        models.append(
            ModelInfo(id=macos_say.MODEL_ID, owned_by="omlx", model_type="audio_tts")
        )

    # Favorites first; stable sort keeps alphabetical order within groups.
    if favorite_ids:
        models.sort(key=lambda m: m.id not in favorite_ids)

    return models


@app.get("/v1/models", response_model=None)
async def list_models(_: InferenceApiKeyDep) -> JSONResponse:
    """List all available models with load status."""
    models = await _list_visible_models()

    # Serialize explicitly: FastAPI's jsonable_encoder and the
    # ``ModelsResponse`` container both serialize items as the base
    # ``ModelInfo`` (dropping the tier metadata), while a route-level
    # exclude would drop upstream fields like ``max_model_len: null``.
    # Per-item ``model_dump()`` honors each instance's own field config:
    # standard entries omit tier fields; aliases carry them.
    return JSONResponse(
        content={
            "object": "list",
            "data": [m.model_dump() for m in models],
        }
    )


def _resolve_model_status_settings(
    ms: ModelSettings | None,
    model: dict,
    global_sampling: SamplingDefaults,
    ocr_defaults: dict | None,
) -> tuple[dict[str, object], dict[str, str]]:
    baseline, sources = _resolve_baseline_sampling(ms, global_sampling, ocr_defaults)
    effective: dict[str, object] = dict(baseline)

    def _set(key: str, value: object, source: str) -> None:
        effective[key] = value
        sources[key] = source

    max_tool_tokens = getattr(ms, "max_tool_result_tokens", None)
    if max_tool_tokens is not None and max_tool_tokens > 0:
        _set("max_tool_result_tokens", max_tool_tokens, "model")
    else:
        _set("max_tool_result_tokens", None, "default")

    specprefill_enabled = specprefill_draft(ms) is not None
    _set(
        "specprefill_enabled",
        specprefill_enabled,
        "model" if specprefill_enabled else "default",
    )
    if specprefill_enabled:
        keep_pct = getattr(ms, "specprefill_keep_pct", None)
        if keep_pct:
            _set("specprefill_keep_pct", keep_pct, "model")
        else:
            _set("specprefill_keep_pct", DEFAULT_KEEP_RATE, "default")
    else:
        _set("specprefill_keep_pct", None, "default")

    merged_ct = merge_chat_template_kwargs(ms) if isinstance(ms, ModelSettings) else {}
    raw_ct_kwargs = getattr(ms, "chat_template_kwargs", None)
    if raw_ct_kwargs:
        ct_kwargs = copy.deepcopy(raw_ct_kwargs)
        for key in ("enable_thinking", "preserve_thinking"):
            if key in ct_kwargs and key in merged_ct:
                ct_kwargs[key] = merged_ct[key]
        _set("chat_template_kwargs", ct_kwargs, "model")
    else:
        _set("chat_template_kwargs", None, "default")

    forced_ct = getattr(ms, "forced_ct_kwargs", None)
    if forced_ct:
        _set("forced_ct_kwargs", list(forced_ct), "model")
    else:
        _set("forced_ct_kwargs", None, "default")

    effective_thinking = merged_ct.get("enable_thinking")
    if effective_thinking is not None:
        _set("enable_thinking", bool(effective_thinking), "model")
    else:
        _set("enable_thinking", None, "default")

    tq_enabled = bool(getattr(ms, "turboquant_kv_enabled", False))
    _set(
        "turboquant_kv_enabled",
        tq_enabled,
        "model" if tq_enabled else "default",
    )
    if tq_enabled:
        tq_bits = getattr(ms, "turboquant_kv_bits", None)
        if tq_bits is not None:
            _set("turboquant_kv_bits", tq_bits, "model")
        else:
            _set("turboquant_kv_bits", 4.0, "default")
    else:
        _set("turboquant_kv_bits", None, "default")

    mtp_enabled = bool(getattr(ms, "mtp_enabled", False))
    _set("mtp_enabled", mtp_enabled, "model" if mtp_enabled else "default")

    from .utils.model_loading import dflash_batched_supported, dflash_draft_for

    dflash_enabled = (
        dflash_batched_supported(
            model.get("config_model_type"), model.get("engine_type")
        )
        and dflash_draft_for(ms, model.get("model_path")) is not None
    )
    _set("dflash_enabled", dflash_enabled, "model" if dflash_enabled else "default")

    return effective, sources


@app.get("/v1/models/status")
async def list_models_status(_: ApiKeyDep):
    """
    List all available models with detailed status.

    Extended endpoint that provides more information than /v1/models.
    """
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    status = _with_exposed_profile_status(
        _with_markitdown_status(_server_state.engine_pool.get_status())
    )
    for m in status["models"]:
        model_id = m["id"]
        if is_markitdown_model(model_id):
            m["max_context_window"] = None
            m["max_tokens"] = None
            m["is_favorite"] = False
            m["is_hidden"] = False
            m["settings"] = None
            m["settings_sources"] = None
            continue

        m["max_context_window"] = get_max_context_window(model_id)
        # The chat UI's stops, for clients that offer effort per model.
        m["reasoning_levels"] = reasoning_levels(m)
        source_model_id = m.get("source_model_id") or model_id

        ms = None
        if _server_state.settings_manager:
            sm = _server_state.settings_manager
            if hasattr(sm, "get_settings_for_request"):
                ms = sm.get_settings_for_request(
                    model_id,
                    resolved_model_id=source_model_id,
                )
            else:
                ms = sm.get_settings(source_model_id)
            base_ms = sm.get_settings(source_model_id)
            if base_ms and base_ms.model_alias and source_model_id == model_id:
                m["model_alias"] = base_ms.model_alias
            if base_ms and base_ms.additional_aliases and source_model_id == model_id:
                m["additional_aliases"] = list(base_ms.additional_aliases)
            m["is_favorite"] = base_ms is not None and base_ms.is_favorite
            m["is_hidden"] = base_ms is not None and base_ms.is_hidden
        else:
            m["is_favorite"] = False
            m["is_hidden"] = False
        ocr_defaults = _get_ocr_defaults(source_model_id)
        m["max_tokens"] = _resolve_max_tokens(None, ms, ocr_defaults)
        if source_model_id != model_id and _server_state.settings_manager is not None:
            try:
                profile_runtime = _server_state.settings_manager.get_exposed_profile_runtime_settings_for_request(
                    model_id
                )
            except ValueError:
                m["settings"] = None
                m["settings_sources"] = None
                continue
            if profile_runtime is not None:
                _resolved_id, ms = profile_runtime
        m["settings"], m["settings_sources"] = _resolve_model_status_settings(
            ms, m, _server_state.sampling, ocr_defaults
        )
    return status


@app.get("/v1/models/{model_id:path}", response_model=None)
async def retrieve_model(model_id: str, _: InferenceApiKeyDep) -> JSONResponse:
    """Return one visible model, matching an OpenAI retrieve call."""
    for model in await _list_visible_models():
        if model.id == model_id:
            return JSONResponse(content=model.model_dump())
    raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")


def _resolve_configured_alias(model_id: str) -> str:
    if (
        _server_state.engine_pool is not None
        and _server_state.engine_pool.get_entry(model_id) is not None
    ):
        return model_id
    if _server_state.settings_manager is None:
        return model_id
    return _server_state.settings_manager.get_model_id_for_alias(model_id) or model_id


@app.post("/v1/models/{model_id:path}/unload")
async def unload_model(model_id: str, _: AdminApiKeyDep):
    """Manually unload a model from memory."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    resolved_id = _resolve_configured_alias(model_id)
    entry = _server_state.engine_pool.get_entry(resolved_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {resolved_id}")
    if entry.is_loading:
        raise HTTPException(
            status_code=409, detail=f"Model still loading: {resolved_id}"
        )

    # _unload_engine alone leaves active streams open; abort them first.
    unloaded = await _server_state.engine_pool.request_unload(
        resolved_id, reason="manual unload"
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
    return {"status": "ok", "model_id": resolved_id}


_MODEL_LOAD_STATUS: tuple[tuple[type[Exception], int], ...] = (
    (ModelNotFoundError, 404),
    (ModelTooLargeError, 507),
    (InsufficientMemoryError, 507),
    (ModelUnavailableError, 409),
    (ModelLoadingError, 409),
    (ModelBusyError, 409),
)


@app.post("/v1/models/{model_id:path}/load")
async def load_model_public(
    model_id: str,
    request: LoadModelRequest | None = None,
    *,
    _: AdminApiKeyDep,
):
    """Load a discovered model into memory. Blocks until loading completes."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    resolved_id = _resolve_configured_alias(model_id)
    return await load_model_with_overrides(
        engine_pool=_server_state.engine_pool,
        settings_manager=_server_state.settings_manager,
        resolved_id=resolved_id,
        original_model_id=model_id,
        request=request,
    )


# =============================================================================
# Embeddings Endpoint
# =============================================================================


_EMBEDDING_JSON_FLOAT_CHUNK_BUDGET = 65_536


def _prepare_embeddings_payload(
    embeddings: Sequence[Sequence[float]],
    dimensions: int | None,
    encoding_format: str,
) -> tuple[list[int], list[list[float] | str]]:
    """Validate finiteness and format embeddings off the event loop."""
    non_finite = find_non_finite_embeddings(embeddings)
    if non_finite:
        return non_finite, []

    formatted: list[list[float] | str] = []
    for raw_embedding in embeddings:
        embedding = (
            raw_embedding if isinstance(raw_embedding, list) else list(raw_embedding)
        )
        if dimensions and dimensions < len(embedding):
            embedding = truncate_embedding(embedding, dimensions)

        if encoding_format == "base64":
            formatted.append(encode_embedding_base64(embedding))
        else:
            formatted.append(embedding)

    return [], formatted


async def _serialize_embeddings_response_json(
    formatted_embeddings: Sequence[list[float] | str],
    *,
    model: str,
    total_tokens: int,
    float_chunk_budget: int = _EMBEDDING_JSON_FLOAT_CHUNK_BUDGET,
) -> bytes:
    """Serialize an OpenAI-compatible embeddings payload in bounded chunks."""
    parts: list[bytes] = [b'{"object":"list","data":[']
    chunk_items: list[dict[str, Any]] = []
    chunk_cost = 0
    wrote_chunk = False

    for index, formatted_embedding in enumerate(formatted_embeddings):
        item_cost = (
            max(1, len(formatted_embedding) // 4)
            if isinstance(formatted_embedding, str)
            else max(1, len(formatted_embedding))
        )
        if chunk_items and chunk_cost + item_cost > float_chunk_budget:
            if wrote_chunk:
                parts.append(b",")
            parts.append(pydantic_core.to_json(chunk_items)[1:-1])
            wrote_chunk = True
            chunk_items = []
            chunk_cost = 0
            await asyncio.sleep(0)

        chunk_items.append(
            {
                "object": "embedding",
                "index": index,
                "embedding": formatted_embedding,
            }
        )
        chunk_cost += item_cost

    if chunk_items:
        if wrote_chunk:
            parts.append(b",")
        parts.append(pydantic_core.to_json(chunk_items)[1:-1])

    tail = pydantic_core.to_json(
        {
            "model": model,
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens,
            },
        }
    )
    parts.append(b"],")
    parts.append(tail[1:])
    return b"".join(parts)


@app.post("/v1/embeddings")
async def create_embeddings(
    request: EmbeddingRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """
    Create embeddings for input text(s).

    OpenAI-compatible endpoint for generating text embeddings.

    Example request:
    ```json
    {
        "model": "all-MiniLM-L6-v2",
        "input": ["Hello, world!", "How are you?"],
        "encoding_format": "float"
    }
    ```

    Supports:
    - Single text or list of texts
    - float or base64 encoding format
    - Optional dimension reduction (with renormalization)
    """
    _require_not_quantizing()

    # Validate the model up front (resolves + loads + type-checks) so a bad
    # model still 400/404s before we start the streaming response. The actual
    # eviction-proof lease is taken inside _build_embeddings, which is where
    # the engine is used (the StreamingResponse runs that coroutine later).
    await get_embedding_engine(request.model, http_request)

    if request.items is not None:
        embedding_inputs = normalize_embedding_items(request.items)
    elif request.input is not None:
        embedding_inputs = normalize_input(request.input)
    else:
        embedding_inputs = []

    if not embedding_inputs:
        raise HTTPException(status_code=400, detail="Input cannot be empty")

    max_length = get_embedding_max_length(request.model, request.max_length)

    async def _build_embeddings():
        start_time = time.perf_counter()
        residency_seconds = request.resolved_residency_seconds()
        acquire_ctx = (
            acquire_embedding_engine(request.model, http_request)
            if residency_seconds is None
            else acquire_embedding_engine(
                request.model,
                http_request,
                residency_seconds=residency_seconds,
            )
        )
        try:
            async with acquire_ctx as engine:
                output = await engine.embed(
                    embedding_inputs,
                    max_length=max_length,
                    truncation=request.truncation,
                )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except TypeError as e:
            raise HTTPException(status_code=400, detail=str(e))

        elapsed = time.perf_counter() - start_time
        resolved_model = resolve_model_id(request.model) or request.model

        # A NaN/Inf vector has no JSON representation: FastAPI would ship it
        # as null-filled arrays inside a 200, and a RAG pipeline stores the
        # corrupt vectors without noticing. Fail the request instead.
        non_finite, formatted_embeddings = await asyncio.to_thread(
            _prepare_embeddings_payload,
            output.embeddings,
            request.dimensions,
            request.encoding_format,
        )
        if non_finite:
            logger.error(
                f"Embedding: model={resolved_model} returned non-finite values "
                f"for input item(s) {non_finite} of {len(embedding_inputs)}"
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "Embedding model returned non-finite (NaN/Inf) values for "
                    f"input item(s) {non_finite}. The response was rejected "
                    "instead of returning null vectors; try sending the affected "
                    "inputs one per request or batching inputs of equal length."
                ),
            )

        logger.info(
            f"Embedding: model={resolved_model}, "
            f"{len(embedding_inputs)} inputs, {output.dimensions} dims, "
            f"{output.total_tokens} tokens, max_length={max_length}, "
            f"truncation={request.truncation} in {elapsed:.3f}s"
        )
        _record_prompt_only_request_metrics(
            output.total_tokens,
            elapsed,
            resolved_model,
        )

        return await _serialize_embeddings_response_json(
            formatted_embeddings,
            model=request.model,
            total_tokens=output.total_tokens,
        )

    return await _json_response_or_keepalive(http_request, _build_embeddings())


# =============================================================================
# Rerank Endpoint
# =============================================================================


def normalize_documents(documents: list[str] | list[dict]) -> list[str]:
    """Normalize document input to list of strings."""
    result = []
    for doc in documents:
        if isinstance(doc, str):
            result.append(doc)
        elif isinstance(doc, dict):
            result.append(doc.get("text", ""))
        else:
            result.append(str(doc))
    return result


@app.post("/v1/rerank")
async def create_rerank(
    request: RerankRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
) -> RerankResponse:
    """
    Rerank documents by relevance to a query.

    Cohere/Jina-compatible endpoint for document reranking.

    Example request:
    ```json
    {
        "model": "bge-reranker-v2-m3",
        "query": "What is machine learning?",
        "documents": [
            "Machine learning is a subset of AI...",
            "The weather today is sunny...",
            "Deep learning uses neural networks..."
        ],
        "top_n": 2
    }
    ```

    Supports:
    - String documents or dict documents with 'text' field
    - Optional top_n to limit results
    - Optional max_length to limit tokens per query-document pair
    - Optional return_documents to include document text in response
    """
    _require_not_quantizing()

    # Validate the model up front (resolves + loads + type-checks). The
    # eviction-proof lease is held only around the actual rerank() call below.
    await get_reranker_engine(request.model, http_request)

    # Preserve original structure for the engine (multimodal rerankers need
    # dicts with 'image'), but keep a normalized text view for logging and
    # emptiness checks.
    documents_raw = request.documents
    documents_text = normalize_documents(documents_raw)

    if not documents_text:
        raise HTTPException(status_code=400, detail="Documents cannot be empty")

    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Perform reranking
    start_time = time.perf_counter()

    max_length = get_rerank_max_length(request.model, request.max_length)

    async with acquire_reranker_engine(request.model, http_request) as engine:
        output = await engine.rerank(
            query=request.query,
            documents=documents_raw,
            top_n=request.top_n,
            max_length=max_length,
            instruction=request.instruction,
        )

    elapsed = time.perf_counter() - start_time
    resolved_model = resolve_model_id(request.model) or request.model
    logger.info(
        f"Rerank: model={resolved_model}, {len(documents_raw)} docs, "
        f"{output.total_tokens} tokens in {elapsed:.3f}s"
    )
    _record_prompt_only_request_metrics(
        output.total_tokens,
        elapsed,
        resolved_model,
    )

    # Format response - results sorted by score (descending). Strings wrap
    # into {"text": "..."}; dict inputs pass through as-is so multimodal
    # callers get their original 'image' back.
    results = []
    for idx in output.indices:
        if request.return_documents:
            orig = documents_raw[idx]
            display_doc = orig if isinstance(orig, dict) else {"text": orig}
        else:
            display_doc = None
        result = RerankResult(
            index=idx,
            relevance_score=output.scores[idx],
            document=display_doc,
        )
        results.append(result)

    return RerankResponse(
        results=results,
        model=request.model,
        usage=RerankUsage(total_tokens=output.total_tokens),
    )


def _record_prompt_only_request_metrics(
    prompt_tokens: int,
    elapsed: float,
    resolved_model: str,
    *,
    cached_tokens: int = 0,
) -> None:
    get_server_metrics().record_request_complete(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        cached_tokens=cached_tokens,
        prefill_duration=elapsed,
        model_id=resolved_model,
        request_duration=elapsed,
    )


async def _encode_decision_plan(engine, payload, **kwargs):
    try:
        return await engine.encode(payload, **kwargs)
    except _lazy_import("DecisionContextLengthError") as e:
        raise HTTPException(status_code=413, detail=str(e)) from e
    except _lazy_import("DecisionRequestError") as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


async def _run_decision_endpoint(
    request: SystemOneRequest | DecisionRequest,
    http_request: FastAPIRequest,
    *,
    log_label: str,
    encode_payload: Callable[[], dict[str, Any]],
    encode_kwargs: dict[str, Any] | None = None,
    format_decision_answers: Callable[[Any], Any] | None = None,
    to_chat_request: Callable[[], DecisionRequest] | None = None,
    format_chat_answers: Callable[[Any], Any] | None = None,
    require_answer: bool = True,
    require_d1: bool = False,
    object_name: str | None = None,
):
    _require_not_quantizing()
    _reject_lone_surrogates(request)

    # Tokenize and preprocess images before the keepalive response starts, so
    # request errors keep their real status codes.
    # The lease keeps the model loaded from encode() to the response.
    lease = _LLMEngineLease(http_request=http_request)
    try:
        if _is_decision_model(request.model):
            engine = await get_decision_engine(request.model, lease)
            if require_d1 and engine.kind != "d1":
                raise HTTPException(400, detail="Text questions require a d1 model.")
            plan = await _encode_decision_plan(
                engine, encode_payload(), **(encode_kwargs or {})
            )

            async def _decide():
                start_time = time.perf_counter()
                result = await engine.systemone(plan)
                answers = result["answers"]
                if format_decision_answers is not None:
                    answers = format_decision_answers(answers)
                return (
                    answers,
                    result["input_tokens"],
                    result.get("cached_tokens", 0),
                    time.perf_counter() - start_time,
                )

        else:
            if require_d1:
                raise HTTPException(400, detail="Text questions require a d1 model.")
            if to_chat_request is not None:
                try:
                    chat_request = to_chat_request()
                except _lazy_import("DecisionsRequestError") as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e
            elif isinstance(request, DecisionRequest):
                chat_request = request
            else:
                raise TypeError(f"Unsupported decision request type: {type(request)!r}")
            readouts = await _chat_model_decisions(
                chat_request, lease, require_answer=require_answer
            )
            if format_chat_answers is not None:

                async def _decide():
                    answers, *usage = await readouts()
                    try:
                        return format_chat_answers(answers), *usage
                    except _lazy_import("DecisionsRequestError") as e:
                        raise HTTPException(status_code=400, detail=str(e)) from e

            else:
                _decide = readouts

        return await _json_response_or_keepalive(
            http_request,
            _decision_json_body(
                log_label,
                request.model,
                len(request.questions),
                _decide(),
                lease,
                object_name=object_name,
            ),
            lease=lease,
        )
    except BaseException:
        await lease.release()
        raise


@app.post("/v1/systemone")
async def create_systemone(
    request: SystemOneRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """
    Answer typed questions about a state with a decision or chat model.

    TypeSafe System One compatible endpoint. Every answer carries a
    probability for each option of a ``noul`` (yes/no), ``choice`` or
    ``score`` question. With d1, a ``text`` question returns an extracted
    span and a probability that the value was found.

    Example request:
    ```json
    {
        "model": "clef-flash-4bit",
        "state": "Checkout fails for every customer since the last deploy.",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Is this urgent?"}
        }
    }
    ```
    """
    reads_text = any(question.type == "text" for question in request.questions.values())
    return await _run_decision_endpoint(
        request,
        http_request,
        log_label="SystemOne",
        encode_payload=request.model_dump,
        encode_kwargs={"truncate": request.truncate},
        to_chat_request=lambda: _lazy_import("decisions_request")(request),
        format_chat_answers=lambda answers: _lazy_import("systemone_answers")(
            request, answers
        ),
        # System One has no refusal answer.
        require_answer=False,
        require_d1=reads_text,
    )


async def _decision_json_body(
    log_label: str,
    model: str,
    question_count: int,
    run,
    lease: _LLMEngineLease,
    *,
    object_name: str | None = None,
) -> str:
    answers, input_tokens, cached_tokens, elapsed = await run
    resolved_model = _serving_model_id(lease, model)
    logger.info(
        f"{log_label}: model={resolved_model}, {question_count} "
        f"questions, {input_tokens} tokens in {elapsed:.3f}s"
    )
    _record_prompt_only_request_metrics(
        input_tokens,
        elapsed,
        resolved_model or model,
        cached_tokens=cached_tokens,
    )
    body = {
        "model": model,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
    }
    if object_name is not None:
        body = {"object": object_name, **body}
    return json.dumps(body, ensure_ascii=False)


def _is_decision_model(model: str) -> bool:
    pool = get_engine_pool()
    entry = pool.get_entry(pool.resolve_model_id(model, _server_state.settings_manager))
    return entry is not None and entry.engine_type == "decision"


@app.post("/v1/decisions")
async def create_decisions(
    request: DecisionRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """
    Answer typed questions about an input with option probabilities.

    OpenAI Decisions API compatible endpoint. Chat models answer each
    ``predicate``, ``choice`` or ``score`` question from the next-token
    probabilities of the option letters; decision models use their own heads.

    Example request:
    ```json
    {
        "model": "qwen3-8b",
        "input": "Checkout fails for every customer since the last deploy.",
        "questions": [
            {"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"}
        ]
    }
    ```
    """
    return await _run_decision_endpoint(
        request,
        http_request,
        log_label="Decisions",
        encode_payload=lambda: _lazy_import("to_systemone")(request),
        format_decision_answers=lambda answers: _lazy_import("from_systemone")(
            request, answers
        ),
        object_name="decision",
    )


async def _chat_model_decisions(
    request: DecisionRequest, lease: _LLMEngineLease, require_answer: bool = True
):
    """Lease the chat model and return the readout runner for ``request``."""
    engine = await get_engine_for_model(request.model, lease=lease)
    lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))
    multimodal = isinstance(engine, _lazy_import("VLMBatchedEngine")) or getattr(
        engine, "supports_multimodal_fallback", False
    )
    serving_model_id = _serving_model_id(lease, request.model) or request.model
    chat_kwargs: dict[str, Any] = dict(
        _specprefill_kwargs(engine, request.model, serving_model_id)
    )
    chat_kwargs.update(_lora_adapter_kwargs(engine, request.model, serving_model_id))

    async def _prepare_readout(messages):
        try:
            num_prompt_tokens, prepared = await _prepare_prompt_off_loop(
                engine,
                _prepare_chat_prompt_for_request,
                messages,
                chat_template_kwargs=_lazy_import("READOUT_TEMPLATE_KWARGS"),
                is_partial=True,
            )
        except Exception as e:
            if _is_chat_template_error(e):
                raise HTTPException(
                    status_code=400, detail=f"Chat template error: {e}"
                ) from e
            raise
        validate_context_window(num_prompt_tokens, request.model)
        if prepared is None:
            return chat_kwargs
        readout_kwargs = dict(chat_kwargs)
        _attach_prepared_prompt_kwargs(readout_kwargs, prepared)
        return readout_kwargs

    async def _decide():
        await _raise_if_llm_lease_abort_requested(lease)
        start_time = time.perf_counter()
        try:
            result = await _lazy_import("decide")(
                engine,
                request,
                multimodal,
                prepare=_prepare_readout,
                require_answer=require_answer,
            )
        except _lazy_import("DecisionsRequestError") as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return (
            result["answers"],
            result["input_tokens"],
            result["cached_tokens"],
            time.perf_counter() - start_time,
        )

    return _decide


def _require_not_quantizing() -> None:
    oq_manager = getattr(_server_state, "oq_manager", None)
    if oq_manager and oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )


def _build_sampling_generation_kwargs(
    request: object,
    engine: BaseEngine,
    resolved_model: str | None,
    *,
    http_request: FastAPIRequest | None = None,
    req_max_tokens: int | None = None,
    thinking_budget: int | None = None,
    include_seed: bool = False,
    cache_kwargs: dict[str, bool] | None = None,
) -> tuple[dict, float, float, int]:
    _validate_sampling_params(request)
    (
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
        presence_penalty,
        frequency_penalty,
        max_tokens,
        xtc_probability,
        xtc_threshold,
    ) = get_sampling_params(
        request.temperature,
        request.top_p,
        request.model,
        req_top_k=getattr(request, "top_k", None),
        req_repetition_penalty=getattr(request, "repetition_penalty", None),
        req_min_p=getattr(request, "min_p", None),
        req_presence_penalty=getattr(request, "presence_penalty", None),
        req_frequency_penalty=getattr(request, "frequency_penalty", None),
        req_max_tokens=req_max_tokens,
        req_xtc_probability=getattr(request, "xtc_probability", None),
        req_xtc_threshold=getattr(request, "xtc_threshold", None),
    )
    gen_kwargs: dict = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repetition_penalty": repetition_penalty,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "xtc_probability": xtc_probability,
        "xtc_threshold": xtc_threshold,
    }
    repetition_context_size = getattr(request, "repetition_context_size", None)
    if repetition_context_size is not None:
        gen_kwargs["repetition_context_size"] = repetition_context_size
    gen_kwargs.update(_no_repeat_ngram_kwargs(request))
    gen_kwargs.update(_ignore_eos_kwargs(request))
    gen_kwargs.update(_parse_logit_bias(request, engine))
    if http_request is not None:
        gen_kwargs.update(_cache_kwargs(http_request))
    elif cache_kwargs:
        gen_kwargs.update(cache_kwargs)
    gen_kwargs.update(
        _specprefill_kwargs(engine, request.model, resolved_model or request.model)
    )
    req_model = str(getattr(request, "model", ""))
    gen_kwargs.update(
        _lora_adapter_kwargs(engine, req_model, resolved_model or req_model)
    )
    seed = getattr(request, "seed", None)
    if include_seed and seed is not None:
        gen_kwargs["seed"] = seed
    if thinking_budget is not None:
        gen_kwargs["thinking_budget"] = thinking_budget
    return gen_kwargs, temperature, top_p, max_tokens


async def _streaming_sse_response(
    stream_gen: AsyncIterator[str],
    http_request: FastAPIRequest,
    engine: BaseEngine,
    lease: _LLMEngineLease,
    inference_request_id: str,
    *,
    keepalive_chunk,
    protocol: str | StreamProtocol = StreamProtocol.OPENAI_CHAT,
    responses_state: _ResponsesStreamState | None = None,
    anthropic_state: _AnthropicStreamState | None = None,
    serving_attribution: str | None = None,
    response_format_warning: str | None = None,
) -> StreamingResponse:
    try:
        await _raise_if_llm_lease_abort_requested(lease)
    except BaseException:
        await _aclose_async_iterator(stream_gen)
        raise
    headers = {
        "X-Accel-Buffering": "no",
        "Cache-Control": "no-cache",
        _REQUEST_ID_HEADER: inference_request_id,
    }
    if serving_attribution:
        headers["x-omlx-serving-model"] = serving_attribution
    if response_format_warning:
        headers["Warning"] = response_format_warning

    async def _cleanup_unstarted_sse() -> None:
        await _aclose_async_iterator(stream_gen)
        await lease.release()

    return _CleanupStreamingResponse(
        _release_after_stream(
            _with_request_disconnect_abort(
                _with_sse_keepalive(
                    stream_gen,
                    http_request=http_request,
                    keepalive_chunk=keepalive_chunk,
                    protocol=protocol,
                    responses_state=responses_state,
                    anthropic_state=anthropic_state,
                ),
                http_request,
                engine,
                inference_request_id,
            ),
            lease,
        ),
        media_type="text/event-stream",
        headers=headers,
        on_unstarted=_cleanup_unstarted_sse,
    )


def _create_stream_tool_filters(
    engine: BaseEngine,
    tools: object,
    *,
    capture_ordered_segments: bool = False,
) -> tuple[ToolCallStreamFilter | None, ToolCallStreamFilter | None, bool]:
    if not tools:
        return None, None, True
    content_filter = ToolCallStreamFilter(
        engine.tokenizer,
        tools=tools,
        capture_ordered_segments=capture_ordered_segments,
    )
    thinking_filter = ToolCallStreamFilter(
        engine.tokenizer,
        tools=tools,
        consume_dsml_separator=False,
    )
    if content_filter.active:
        return content_filter, thinking_filter, True
    return None, None, False


def _restore_gemma_tool_calls(tool_calls: list | None, model_name: str | None) -> None:
    if not tool_calls or "gemma" not in (model_name or "").lower():
        return
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        if fn and fn.arguments:
            try:
                args = json.loads(fn.arguments)
                args = restore_gemma4_param_names(args)
                fn.arguments = json.dumps(args, ensure_ascii=False)
            except (json.JSONDecodeError, AttributeError):
                pass


def _resolve_nonstream_tool_calls(
    engine: BaseEngine,
    output: GenerationOutput,
    thinking_content: str,
    regular_content: str,
    tools: object,
    *,
    start_in_thinking: bool,
    route_group: str = "other",
) -> tuple[str, list | None, str]:
    if output.tool_calls:
        return (
            regular_content,
            _convert_parser_tool_calls(output.tool_calls),
            sanitize_tool_call_markup(thinking_content, engine.tokenizer),
        )
    extraction = extract_tool_calls_with_thinking(
        thinking_content,
        regular_content,
        tokenizer=engine.tokenizer,
        tools=tools,
        finish_reason=output.finish_reason,
    )
    cleaned_text = extraction.cleaned_text
    recovered, withheld_payload = _nonstream_recovery_text(
        extraction,
        regular_content,
        output,
        engine.tokenizer,
        tools,
        start_in_thinking=start_in_thinking,
    )
    if recovered is not None:
        cleaned_text = recovered
    elif failure := _tool_call_failure(
        extraction,
        withheld_payload=withheld_payload,
        finish_reason=output.finish_reason,
    ):
        get_server_metrics().record_tool_failure(route_group)
        raise _ToolCallGenerationError(failure["error"])
    return cleaned_text, extraction.tool_calls, extraction.cleaned_thinking


def _resolve_stream_terminal_tool_calls(
    engine: BaseEngine,
    last_output: GenerationOutput | None,
    accumulated_text: str,
    tools: object,
    *,
    leading_only: bool,
    start_in_thinking: bool,
) -> tuple[str, list | None, dict | None, tuple, str, str]:
    finish_reason = last_output.finish_reason if last_output else "stop"
    thinking_content, regular_content = extract_thinking(
        accumulated_text,
        leading_only=leading_only,
        start_in_thinking=start_in_thinking,
        truncated=last_output is not None and last_output.finish_reason == "length",
    )
    if last_output and last_output.tool_calls:
        return (
            (
                clean_special_tokens(regular_content, engine.tokenizer)
                if regular_content
                else ""
            ),
            _convert_parser_tool_calls(last_output.tool_calls),
            None,
            (),
            sanitize_tool_call_markup(thinking_content, engine.tokenizer),
            regular_content,
        )
    extraction = extract_tool_calls_with_thinking(
        thinking_content,
        regular_content,
        tokenizer=engine.tokenizer,
        tools=tools,
        finish_reason=finish_reason,
    )
    tool_failure = _tool_call_failure(extraction, finish_reason=finish_reason)
    return (
        extraction.cleaned_text,
        extraction.tool_calls,
        tool_failure,
        extraction.parse_errors,
        extraction.cleaned_thinking,
        regular_content,
    )


def _resolve_stream_terminal_phase(
    engine: BaseEngine,
    last_output: GenerationOutput | None,
    accumulated_text: str,
    tools: object,
    *,
    leading_only: bool,
    start_in_thinking: bool,
    tool_filter: ToolCallStreamFilter | None,
    thinking_filter: ToolCallStreamFilter | None,
    streamed_tool_calls: list | None = None,
) -> tuple[str, list | None, dict | None, str, str, str, str]:
    cleaned_text = accumulated_text
    tool_calls = None
    tool_failure = None
    parse_errors: tuple = ()
    cleaned_thinking = ""
    regular_content = ""
    if (last_output and last_output.tool_calls) or tools:
        (
            cleaned_text,
            tool_calls,
            tool_failure,
            parse_errors,
            cleaned_thinking,
            regular_content,
        ) = _resolve_stream_terminal_tool_calls(
            engine,
            last_output,
            accumulated_text,
            tools,
            leading_only=leading_only,
            start_in_thinking=start_in_thinking,
        )
    recovered_thinking, recovered_content, tool_failure = _finalize_withheld_recovery(
        tool_filter,
        thinking_filter,
        tool_calls,
        parse_errors,
        tool_failure,
        streamed_tool_calls,
        finish_reason=last_output.finish_reason if last_output else "stop",
    )
    return (
        cleaned_text,
        tool_calls,
        tool_failure,
        cleaned_thinking,
        regular_content,
        recovered_thinking,
        recovered_content,
    )


def _record_generation_metrics(
    engine: BaseEngine,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    start_time: float,
    first_token_time: float | None,
    resolved_model: str,
    output: object | None = None,
    none_ttft_uses_total: bool = False,
    clamp_ttft: bool = False,
) -> tuple[float, float, float, float | None, float]:
    end_time = time.perf_counter()
    total_duration = end_time - start_time
    if first_token_time is not None:
        raw_ttft = first_token_time - start_time
        ttft: float | None = max(0.0, raw_ttft) if clamp_ttft else raw_ttft
    else:
        ttft = total_duration if none_ttft_uses_total else None
    is_diffusion = getattr(engine, "is_diffusion_model", False)
    if is_diffusion:
        gen_duration = total_duration
    elif first_token_time is not None:
        raw_gen = end_time - first_token_time
        gen_duration = max(0.0, raw_gen) if clamp_ttft else raw_gen
    else:
        gen_duration = (
            total_duration
            if clamp_ttft
            else (total_duration - (ttft if ttft and ttft > 0 else 0.0))
        )
    prefill_arg = (
        ttft if ttft is not None else (total_duration if none_ttft_uses_total else 0.0)
    )
    if output is not None:
        metric_prefill, metric_gen = _resolve_metric_durations(
            output,
            is_diffusion=is_diffusion,
            prefill_duration=prefill_arg,
            generation_duration=gen_duration,
        )
    else:
        metric_prefill, metric_gen = prefill_arg, gen_duration
    get_server_metrics().record_request_complete(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        prefill_duration=metric_prefill,
        generation_duration=metric_gen,
        model_id=resolved_model,
        request_duration=total_duration,
    )
    speed_duration = total_duration if is_diffusion else gen_duration
    tokens_per_sec = completion_tokens / speed_duration if speed_duration > 0 else 0
    return (
        total_duration,
        metric_prefill,
        metric_gen,
        ttft,
        tokens_per_sec,
    )


def _record_stream_generation_metrics(
    engine: BaseEngine,
    last_output: GenerationOutput | None,
    *,
    start_time: float,
    first_token_time: float | None,
    resolved_model: str,
    require_finished: bool = True,
    pass_output: bool = False,
    clamp_ttft: bool = False,
    none_ttft_uses_total: bool = False,
) -> tuple[float, float, float, float | None, float] | None:
    if not last_output or (require_finished and not last_output.finished):
        return None
    return _record_generation_metrics(
        engine,
        prompt_tokens=last_output.prompt_tokens,
        completion_tokens=last_output.completion_tokens,
        cached_tokens=last_output.cached_tokens,
        start_time=start_time,
        first_token_time=first_token_time,
        resolved_model=resolved_model,
        output=last_output if pass_output else None,
        clamp_ttft=clamp_ttft,
        none_ttft_uses_total=none_ttft_uses_total,
    )


def _apply_message_extractor(
    engine: BaseEngine,
    messages: Sequence[Any],
    max_tool_result_tokens: int | None,
) -> list[dict[str, Any]] | None:
    extractor = getattr(engine, "message_extractor", None)
    if extractor is None:
        return None
    extractor_kwargs = {}
    try:
        if "consolidate_system_messages" in inspect.signature(extractor).parameters:
            extractor_kwargs["consolidate_system_messages"] = False
    except (TypeError, ValueError):
        pass
    return extractor(
        messages,
        max_tool_result_tokens,
        engine.tokenizer,
        **extractor_kwargs,
    )


def _resolve_tools_for_template(
    engine: BaseEngine,
    user_tools: object,
    *,
    tools_disabled: bool = False,
    tool_choice_policy: ToolChoicePolicy | None = None,
    resolved_model: str | None,
    convert_user_tools: bool = True,
    use_all_tools_openai: bool = False,
) -> list[dict] | None:
    effective_disabled = tools_disabled or (
        tool_choice_policy is not None
        and tool_choice_policy.tools_disabled
        and not _keeps_uncallable_tools(engine, user_tools)
    )
    if getattr(engine, "is_diffusion_model", False) and not getattr(
        engine, "supports_tool_calling", False
    ):
        if (
            user_tools
            or (tool_choice_policy is not None and tool_choice_policy.is_forced)
        ) and not effective_disabled:
            raise InvalidRequestError(
                "Tool calling is not supported for this diffusion model "
                "(no tool parser matched its chat template).",
                field="tools",
            )
        effective_disabled = True
    effective_tools = None if effective_disabled else user_tools
    if _server_state.mcp_manager and not effective_disabled and mcp_tools_exposed():
        if use_all_tools_openai:
            mcp_openai_tools = _server_state.mcp_manager.get_all_tools_openai()
            combined = (mcp_openai_tools or []) + (effective_tools or [])
            if combined:
                seen = {
                    tool.get("function", {}).get("name", ""): tool for tool in combined
                }
                effective_tools = list(seen.values())
            else:
                effective_tools = None
            convert_user_tools = False
        else:
            if convert_user_tools and effective_tools:
                effective_tools = [
                    t.model_dump() if hasattr(t, "model_dump") else t
                    for t in effective_tools
                ]
            effective_tools = _server_state.mcp_manager.get_merged_tools(
                effective_tools
            )

    tools_for_template = (
        convert_tools_for_template(effective_tools)
        if effective_tools and convert_user_tools
        else (effective_tools or None)
    )
    if tool_choice_policy is not None and not effective_disabled:
        if tool_choice_policy.allowed_names is not None:
            available_names = set(_extract_tool_names(tools_for_template))
            missing = [
                name
                for name in tool_choice_policy.allowed_names
                if name not in available_names
            ]
            if missing:
                if len(missing) == 1:
                    detail = (
                        f"Tool '{missing[0]}' specified in tool_choice "
                        "was not found in tools."
                    )
                else:
                    joined = ", ".join(f"'{name}'" for name in missing)
                    detail = (
                        f"Tools {joined} specified in tool_choice "
                        "were not found in tools."
                    )
                raise InvalidRequestError(detail, field="tool_choice")
            allowed_set = set(tool_choice_policy.allowed_names)
            tools_for_template = [
                tool
                for tool in (
                    tools_for_template if isinstance(tools_for_template, list) else []
                )
                if isinstance(tool, dict)
                and isinstance(tool.get("function"), dict)
                and tool["function"].get("name") in allowed_set
            ]
        if tool_choice_policy.is_forced and not tools_for_template:
            raise InvalidRequestError(
                "tool_choice requires at least one tool to be provided in tools.",
                field="tool_choice",
            )
    if not isinstance(tools_for_template, list):
        return None
    if tools_for_template and "gemma" in (resolved_model or "").lower():
        tools_for_template = enrich_tool_params_for_gemma4(tools_for_template)
    return tools_for_template


def _tools_for_template(
    tools: list | None, resolved_model: str | None
) -> list[dict] | None:
    tools_for_template = convert_tools_for_template(tools)
    # Gemma 4 drops required params that lack descriptions — enrich them
    if tools_for_template and "gemma" in (resolved_model or "").lower():
        tools_for_template = enrich_tool_params_for_gemma4(tools_for_template)
    return tools_for_template


async def _prepare_structured_output(
    engine: BaseEngine,
    messages: list,
    *,
    response_format=None,
    grammar_response_format=None,
    structured_outputs=None,
    request_guided_grammar=None,
    settings_guided_grammar=None,
    merged_ct_kwargs: dict | None = None,
    reasoning_parser: str | None = None,
    tools=None,
    is_partial: bool = False,
    tool_choice_policy: ToolChoicePolicy | None = None,
) -> tuple[list, object | None, dict | None, str | None, str | None]:
    is_forced_tool = tool_choice_policy is not None and tool_choice_policy.is_forced
    rf_for_grammar = (
        grammar_response_format
        if grammar_response_format is not None
        else response_format
    )
    if is_forced_tool and (
        structured_outputs is not None
        or bool(request_guided_grammar)
        or _response_format_requests_grammar(rf_for_grammar)
    ):
        raise InvalidRequestError(
            "Forced tool_choice cannot be combined with response_format or "
            "structured_outputs.",
            field="tool_choice",
        )
    guided_grammar = _effective_guided_grammar(
        structured_outputs=structured_outputs,
        response_format=response_format,
        request_guided_grammar=request_guided_grammar,
        settings_guided_grammar=None if is_forced_tool else settings_guided_grammar,
    )
    norm_structured = _normalize_structured_outputs(structured_outputs, guided_grammar)
    _reject_diffusion_structured_outputs(
        engine,
        response_format=response_format,
        structured_outputs=norm_structured,
        guided_grammar=guided_grammar,
    )
    native_rf = _native_response_format(engine, response_format, norm_structured)
    if native_rf is None and (
        norm_structured is not None or response_format or is_forced_tool
    ):
        await engine.start()
        reasoning_parser = _grammar_reasoning_parser(engine, reasoning_parser)
    compiled_grammar = (
        None
        if native_rf is not None
        else await _compile_grammar_off_loop(
            engine,
            structured_outputs=norm_structured,
            response_format=rf_for_grammar,
            chat_template_kwargs=(
                {"enable_thinking": False} if is_partial else merged_ct_kwargs or None
            ),
            reasoning_parser=reasoning_parser,
            tools=tools,
            tool_choice_policy=tool_choice_policy,
        )
    )
    response_format_warning = None
    if native_rf is None:
        if is_forced_tool and compiled_grammar is None:
            assert tool_choice_policy is not None
            response_format_warning = _forced_tool_choice_warning_header(
                tool_choice_policy
            )
            tool_instruction = build_forced_tool_choice_prompt(
                tool_choice_policy, tools
            )
            messages = _inject_json_instruction(messages, tool_instruction)
        elif compiled_grammar is None and _response_format_requests_grammar(
            rf_for_grammar
        ):
            response_format_warning = _response_format_warning_header(rf_for_grammar)
            json_instruction = _json_instruction_for_request(
                rf_for_grammar,
                structured_outputs=norm_structured,
                tools=tools,
            )
            if json_instruction:
                messages = _inject_json_instruction(messages, json_instruction)
        elif compiled_grammar is not None and tools and not is_forced_tool:
            json_instruction = _json_instruction_for_request(
                rf_for_grammar,
                structured_outputs=norm_structured,
                tools=tools,
            )
            if json_instruction:
                messages = _inject_json_instruction(messages, json_instruction)
    return (
        messages,
        compiled_grammar,
        native_rf,
        response_format_warning,
        reasoning_parser,
    )


async def _prepare_and_validate_prompt(
    engine: BaseEngine,
    messages: list,
    tools_for_template: list[dict] | None,
    merged_ct_kwargs: dict,
    *,
    resolved_model: str | None,
    is_partial: bool,
    model: str,
) -> tuple[list, tuple[str, list[int]] | None]:
    _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)
    await _ensure_tokenizer_for_system_probe(engine, messages)
    messages = prepare_system_messages_for_template(
        messages,
        engine.tokenizer,
        tools=tools_for_template,
        chat_template_kwargs=merged_ct_kwargs or None,
        is_partial=is_partial,
        unsupported_mid_system_policy=_unsupported_mid_system_policy(),
    )
    try:
        num_prompt_tokens, prepared_prompt = await _prepare_prompt_off_loop(
            engine,
            _prepare_chat_prompt_for_request,
            messages,
            tools_for_template,
            chat_template_kwargs=merged_ct_kwargs or None,
            is_partial=is_partial,
        )
    except Exception as e:
        if _is_chat_template_error(e):
            raise HTTPException(status_code=400, detail=f"Chat template error: {e}")
        raise
    validate_context_window(num_prompt_tokens, model)
    return messages, prepared_prompt


async def _preflight_chat_request(
    engine: BaseEngine,
    lease: _LLMEngineLease,
    messages: list,
    http_request: FastAPIRequest,
    chat_kwargs: dict,
) -> str:
    await _raise_if_llm_lease_abort_requested(lease)
    await engine.preflight_chat(
        messages,
        request_id=http_request.headers.get("x-request-id"),
        **chat_kwargs,
    )
    await _raise_if_llm_lease_abort_requested(lease)
    inference_request_id = str(uuid.uuid4())
    chat_kwargs["_request_id"] = inference_request_id
    return inference_request_id


@dataclass(slots=True)
class _PreparedChatRequest:
    chat_kwargs: dict
    temperature: float
    top_p: float
    max_tokens: int
    inference_request_id: str


async def _prepare_chat_generation_request(
    request: object,
    engine: BaseEngine,
    lease: _LLMEngineLease,
    messages: list,
    http_request: FastAPIRequest,
    *,
    resolved_model: str | None,
    req_max_tokens: int | None,
    thinking_budget: int | None,
    model_settings: object | None,
    native_reasoning: bool,
    prepared_prompt: object | None = None,
    compiled_grammar: object | None = None,
    reasoning_parser: str | None = None,
    native_response_format: dict | None = None,
    tools: object | None = None,
    uncallable_tools: object | None = None,
    chat_template_kwargs: dict | None = None,
    is_partial: bool | None = None,
    include_seed: bool = False,
    include_logprobs: bool = False,
    include_specprefill_overrides: bool = False,
    stop: object | None = None,
) -> _PreparedChatRequest:
    chat_kwargs, temperature, top_p, max_tokens = _build_sampling_generation_kwargs(
        request,
        engine,
        resolved_model,
        http_request=http_request,
        req_max_tokens=req_max_tokens,
        thinking_budget=thinking_budget,
        include_seed=include_seed,
    )

    if include_logprobs and getattr(request, "logprobs", False):
        chat_kwargs["logprobs"] = True
        chat_kwargs["top_logprobs"] = getattr(request, "top_logprobs", None) or 0

    if prepared_prompt is not None:
        chat_kwargs["_prepared_prompt"] = prepared_prompt

    _apply_compiled_grammar_kwargs(
        chat_kwargs, compiled_grammar, reasoning_parser, max_tokens
    )
    if native_response_format is not None:
        chat_kwargs["response_format"] = native_response_format

    if tools:
        chat_kwargs["tools"] = tools
    elif uncallable_tools:
        chat_kwargs["uncallable_tools"] = uncallable_tools

    if chat_template_kwargs:
        chat_kwargs["chat_template_kwargs"] = chat_template_kwargs

    if is_partial is not None:
        chat_kwargs["is_partial"] = is_partial
    chat_kwargs["preserve_reasoning"] = cache_reasoning_output(
        model_settings,
        native_reasoning=native_reasoning,
        chat_template_kwargs=chat_template_kwargs,
    )

    if include_specprefill_overrides:
        specprefill = getattr(request, "specprefill", None)
        if specprefill is not None:
            chat_kwargs["specprefill"] = specprefill
        specprefill_keep_pct = getattr(request, "specprefill_keep_pct", None)
        if specprefill_keep_pct is not None:
            chat_kwargs["specprefill_keep_pct"] = specprefill_keep_pct
        specprefill_threshold = getattr(request, "specprefill_threshold", None)
        if specprefill_threshold is not None:
            chat_kwargs["specprefill_threshold"] = specprefill_threshold

    if stop:
        chat_kwargs["stop"] = stop
        # Reasoning comes back separately, so stop strings skip it (#3943).
        chat_kwargs["stop_skips_reasoning"] = True

    inference_request_id = await _preflight_chat_request(
        engine, lease, messages, http_request, chat_kwargs
    )
    return _PreparedChatRequest(
        chat_kwargs=chat_kwargs,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        inference_request_id=inference_request_id,
    )


def _extract_stream_first_token_time(output: object) -> float | None:
    produced_at = getattr(output, "first_token_at", None)
    if produced_at is None:
        produced_at = getattr(output, "generated_at", None)
    if produced_at is not None:
        return float(produced_at)
    if (
        getattr(output, "completion_tokens", 0) > 0
        or getattr(output, "new_text", None)
        or getattr(output, "tool_calls", None)
    ):
        return time.perf_counter()
    return None


@dataclass(slots=True)
class _StreamTextState:
    thinking_parser: ThinkingParser
    tool_filter: ToolCallStreamFilter | None
    thinking_filter: ToolCallStreamFilter | None
    stream_content: bool
    accumulated_text: str = ""
    first_token_time: float | None = None
    last_output: GenerationOutput | None = None

    def observe_output(self, output: GenerationOutput) -> None:
        if self.first_token_time is None:
            self.first_token_time = _extract_stream_first_token_time(output)
        self.last_output = output
        if output.new_text:
            self.accumulated_text += output.new_text

    def flush(self) -> tuple[str, str, str]:
        if not self.stream_content:
            return "", "", ""
        return _flush_stream_text_filters(
            self.thinking_parser,
            self.thinking_filter,
            self.tool_filter,
            self.last_output,
        )


@dataclass(slots=True)
class _StreamTerminalPhase:
    cleaned_text: str
    tool_calls: list | None
    tool_failure: dict | None
    cleaned_thinking: str
    regular_content: str
    recovered_thinking: str
    recovered_content: str


def _finalize_nonstream_tool_calls_and_json(
    engine: BaseEngine,
    output: GenerationOutput,
    thinking_content: str,
    regular_content: str,
    tools: object,
    *,
    start_in_thinking: bool,
    response_format=None,
    resolved_model: str | None = None,
    restore_before_json: bool = False,
    route_group: str = "other",
) -> tuple[str, list | None, str]:
    cleaned_text, tool_calls, cleaned_thinking = _resolve_nonstream_tool_calls(
        engine,
        output,
        thinking_content,
        regular_content,
        tools,
        start_in_thinking=start_in_thinking,
        route_group=route_group,
    )
    if restore_before_json:
        _restore_gemma_tool_calls(tool_calls, resolved_model)
    if response_format and not tool_calls:
        cleaned_text, _, is_valid, error = parse_json_output(
            cleaned_text, response_format
        )
        if not is_valid:
            logger.warning(f"JSON validation failed: {error}")
    if not restore_before_json:
        _restore_gemma_tool_calls(tool_calls, resolved_model)
    return cleaned_text, tool_calls, cleaned_thinking


@dataclass
class _NonstreamChatResult:
    output: GenerationOutput
    cleaned_text: str
    tool_calls: list | None
    cleaned_thinking: str
    elapsed: float
    metric_prefill_duration: float
    metric_gen_duration: float
    ttft: float | None
    tokens_per_sec: float
    speed_text: str


async def _run_nonstream_chat_and_extract(
    engine: BaseEngine,
    lease: _LLMEngineLease,
    messages: list,
    chat_kwargs: dict,
    *,
    resolved_model: str | None,
    tools: object,
    response_format=None,
    restore_before_json: bool = False,
    route_group: str = "other",
) -> _NonstreamChatResult:
    await _raise_if_llm_lease_abort_requested(lease)
    start_time = time.perf_counter()

    output = await engine.chat(messages=messages, **chat_kwargs)

    (
        elapsed,
        metric_prefill_duration,
        metric_gen_duration,
        ttft,
        tokens_per_sec,
    ) = _record_generation_metrics(
        engine,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        cached_tokens=output.cached_tokens,
        start_time=start_time,
        first_token_time=getattr(output, "first_token_at", None),
        resolved_model=resolved_model,
        output=output,
    )
    speed_text = _format_generation_speed_for_log(
        output,
        tokens_per_sec,
        is_diffusion=getattr(engine, "is_diffusion_model", False),
    )

    raw_text = (
        clean_special_tokens(output.text, engine.tokenizer) if output.text else ""
    )
    start_in_thinking = _chat_prompt_opens_thinking(engine, messages, chat_kwargs)
    thinking_content, regular_content = extract_thinking(
        raw_text,
        leading_only=_leading_thinking_only(engine),
        truncated=output.finish_reason == "length",
        start_in_thinking=start_in_thinking,
    )
    cleaned_text, tool_calls, cleaned_thinking = (
        _finalize_nonstream_tool_calls_and_json(
            engine,
            output,
            thinking_content,
            regular_content,
            tools,
            start_in_thinking=start_in_thinking,
            response_format=response_format,
            resolved_model=resolved_model,
            restore_before_json=restore_before_json,
            route_group=route_group,
        )
    )
    return _NonstreamChatResult(
        output=output,
        cleaned_text=cleaned_text,
        tool_calls=tool_calls,
        cleaned_thinking=cleaned_thinking,
        elapsed=elapsed,
        metric_prefill_duration=metric_prefill_duration,
        metric_gen_duration=metric_gen_duration,
        ttft=ttft,
        tokens_per_sec=tokens_per_sec,
        speed_text=speed_text,
    )


def _flush_stream_text_filters(
    thinking_parser: ThinkingParser,
    thinking_filter: ToolCallStreamFilter | None,
    tool_filter: ToolCallStreamFilter | None,
    last_output: GenerationOutput | None,
) -> tuple[str, str, str]:
    thinking_delta, content_delta = thinking_parser.finish(
        truncated=last_output is not None and last_output.finish_reason == "length",
        has_tool_calls=bool(last_output and last_output.tool_calls)
        or (thinking_filter is not None and thinking_filter.call_markup_seen),
    )
    if thinking_delta and thinking_filter:
        thinking_delta = thinking_filter.feed(thinking_delta)
    if thinking_filter:
        thinking_delta = (thinking_delta or "") + (thinking_filter.finish() or "")
    if content_delta and tool_filter:
        content_delta = tool_filter.feed(content_delta)
    filter_tail = tool_filter.finish() if tool_filter else ""
    return thinking_delta or "", content_delta or "", filter_tail or ""


def _unpack_tool_call(
    tc: object, namespace_aliases: dict | None
) -> tuple[str, str | None, str, str] | None:
    if hasattr(tc, "function"):
        call_id = tc.id
        name = tc.function.name
        arguments = tc.function.arguments
    elif isinstance(tc, dict):
        call_id = tc.get("call_id", tc.get("id", f"call_{uuid.uuid4().hex[:8]}"))
        name = tc.get("name", "")
        arguments = tc.get("arguments", "{}")
    else:
        return None
    namespace, name = split_namespace_tool_name(name, namespace_aliases)
    return call_id, namespace, name, arguments


def _apply_compiled_grammar_kwargs(
    chat_kwargs: dict,
    compiled_grammar: object | None,
    reasoning_parser: str | None,
    max_tokens: int,
) -> None:
    if compiled_grammar is None:
        return
    chat_kwargs["compiled_grammar"] = compiled_grammar
    if reasoning_parser and "thinking_budget" not in chat_kwargs:
        default_budget = min(max_tokens // 2, 4096)
        chat_kwargs["thinking_budget"] = default_budget
        logger.debug(
            "Auto-set thinking_budget=%d for grammar-constrained request",
            default_budget,
        )


def _build_usage_model(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    *,
    model_load_duration: float = 0.0,
    total_duration: float,
    ttft: float | None,
    prefill_duration: float,
    generation_duration: float,
    reasoning_tokens: int | None = None,
    visible_ttft: float | None = None,
    include_timing: bool = True,
) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        completion_tokens_details=(
            CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
            if reasoning_tokens is not None
            else None
        ),
        model_load_duration=(
            round(model_load_duration, 2) if model_load_duration > 1.0 else None
        ),
        time_to_first_visible_token=(
            round(visible_ttft, 2) if visible_ttft is not None else None
        ),
        total_time=round(total_duration, 2),
        **(
            _usage_timing_fields(
                prompt_tokens,
                completion_tokens,
                ttft=ttft,
                prefill_duration=prefill_duration,
                generation_duration=generation_duration,
                cached_tokens=cached_tokens,
            )
            if include_timing
            else {}
        ),
    )


# =============================================================================
# Completion Endpoints
# =============================================================================


@app.post("/v1/completions")
async def create_completion(
    request: CompletionRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """Create a text completion."""
    _reject_lone_surrogates(request)
    unsupported = [
        name
        for name, value in (("logprobs", request.logprobs), ("echo", request.echo))
        if value
    ]
    if unsupported:
        names = " and ".join(unsupported)
        raise InvalidRequestError(
            f"{names} not supported on /v1/completions; use /v1/chat/completions "
            "for logprobs or drop the flag."
        )
    if isinstance(request.prompt, list) and not request.prompt:
        raise InvalidRequestError(
            "prompt must not be an empty list.",
            field="prompt",
        )
    _require_not_quantizing()
    lease = _LLMEngineLease(http_request=http_request)
    try:
        load_start = time.perf_counter()
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        _reject_unsupported_fields(request, engine)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))
        resolved_model = _serving_model_id(lease, request.model)
        await _apply_request_residency(
            resolved_model, request.resolved_residency_seconds()
        )

        # Handle single prompt or list of prompts
        prompts = (
            request.prompt if isinstance(request.prompt, list) else [request.prompt]
        )

        # Validate context window for each prompt
        if len(prompts) == 1:
            prompt_token_ids = await _prepare_prompt_off_loop(
                engine, _encode_completion_prompt, prompts[0]
            )
            validate_context_window(len(prompt_token_ids), request.model)
            prompt_token_ids_by_prompt = [prompt_token_ids]
        else:
            prompt_token_ids_by_prompt = list(
                await asyncio.gather(
                    *(
                        _prepare_prompt_off_loop(
                            engine, _encode_completion_prompt, prompt
                        )
                        for prompt in prompts
                    )
                )
            )
            for prompt_token_ids in prompt_token_ids_by_prompt:
                validate_context_window(len(prompt_token_ids), request.model)

        # Pre-flight prefill memory guard — see create_chat_completion for
        # the reason this must precede any StreamingResponse return.
        # Thread the client-provided X-Request-ID when present so the 400
        # log line and the FastAPI handler trace correlate with whatever
        # the client is using on its side.
        upstream_request_id = http_request.headers.get("x-request-id")
        await _raise_if_llm_lease_abort_requested(lease)
        if len(prompts) == 1:
            await engine.preflight_completion(
                prompts[0],
                request_id=upstream_request_id,
                prompt_token_ids=prompt_token_ids_by_prompt[0],
            )
        else:
            preflight_tasks = [
                asyncio.create_task(
                    engine.preflight_completion(
                        prompt,
                        request_id=upstream_request_id,
                        prompt_token_ids=prompt_token_ids,
                    )
                )
                for prompt, prompt_token_ids in zip(prompts, prompt_token_ids_by_prompt)
            ]
            try:
                await asyncio.gather(*preflight_tasks)
            except BaseException:
                for task in preflight_tasks:
                    if not task.done():
                        task.cancel()
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(*preflight_tasks, return_exceptions=True)
                raise
        await _raise_if_llm_lease_abort_requested(lease)
        inference_request_id = str(uuid.uuid4())
        _reject_diffusion_structured_outputs(engine, guided_grammar=request.grammar)
        compiled_grammar = await _compile_grammar_off_loop(
            engine,
            structured_outputs=_normalize_structured_outputs(None, request.grammar),
        )

        gen_kwargs, _temperature, _top_p, max_tokens = (
            _build_sampling_generation_kwargs(
                request,
                engine,
                resolved_model,
                http_request=http_request,
                req_max_tokens=request.max_tokens,
            )
        )
        _apply_compiled_grammar_kwargs(gen_kwargs, compiled_grammar, None, max_tokens)
        thinking_budget = _resolve_thinking_budget(request, request.model)
        if thinking_budget is not None:
            gen_kwargs["thinking_budget"] = thinking_budget

        if request.stream:
            response_id = f"cmpl-{uuid.uuid4().hex[:8]}"
            keepalive = _resolve_keepalive("openai_completion")
            if keepalive == _KEEPALIVE_COMPLETION_CHUNK:
                keepalive = _completion_keepalive_chunk(response_id, request.model)
            return await _streaming_sse_response(
                stream_completion(
                    engine,
                    prompts,
                    request,
                    model_load_duration=model_load_duration,
                    prompt_token_ids=prompt_token_ids_by_prompt,
                    resolved_model=resolved_model,
                    response_id=response_id,
                    inference_request_id=(
                        inference_request_id if len(prompts) == 1 else None
                    ),
                    cache_kwargs=_cache_kwargs(http_request),
                    compiled_grammar=compiled_grammar,
                    route_group=_route_group_for_request(
                        http_request, default="completions"
                    ),
                    gen_kwargs=gen_kwargs,
                ),
                http_request,
                engine,
                lease,
                inference_request_id,
                keepalive_chunk=keepalive,
                protocol=StreamProtocol.OPENAI_COMPLETION,
            )

        # Non-streaming response with keepalive during prefill
        async def _build_completion():
            await _raise_if_llm_lease_abort_requested(lease)
            start_time = time.perf_counter()
            choices = []
            total_completion_tokens = 0
            total_prompt_tokens = 0
            total_cached_tokens = 0

            first_token_at: float | None = None
            use_prompt_token_ids = type(engine) in (
                _lazy_import("BatchedEngine"),
                _lazy_import("VLMBatchedEngine"),
            )
            if len(prompts) == 1:
                gen_kwargs["_request_id"] = inference_request_id
                prompt_token_ids = prompt_token_ids_by_prompt[0]
                engine_prompt: str | list[int] = (
                    prompt_token_ids
                    if use_prompt_token_ids and prompt_token_ids is not None
                    else prompts[0]
                )
                outputs = [
                    await engine.generate(
                        prompt=engine_prompt,
                        stop=request.stop,
                        seed=request.seed,
                        **gen_kwargs,
                    )
                ]
            else:
                base_gen_kwargs = dict(gen_kwargs)
                base_gen_kwargs.pop("_request_id", None)
                gen_tasks = [
                    asyncio.create_task(
                        engine.generate(
                            prompt=(
                                prompt_token_ids
                                if use_prompt_token_ids and prompt_token_ids is not None
                                else prompt
                            ),
                            stop=request.stop,
                            seed=request.seed,
                            **dict(base_gen_kwargs),
                        )
                    )
                    for prompt, prompt_token_ids in zip(
                        prompts, prompt_token_ids_by_prompt
                    )
                ]
                try:
                    outputs = list(await asyncio.gather(*gen_tasks))
                except BaseException:
                    for task in gen_tasks:
                        if not task.done():
                            task.cancel()
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(*gen_tasks, return_exceptions=True)
                    raise

            for i, output in enumerate(outputs):
                output_first_token_at = getattr(output, "first_token_at", None)
                if output_first_token_at is not None and (
                    first_token_at is None or output_first_token_at < first_token_at
                ):
                    first_token_at = output_first_token_at

                choices.append(
                    CompletionChoice(
                        index=i,
                        text=output.text,
                        finish_reason=output.finish_reason,
                    )
                )
                total_completion_tokens += output.completion_tokens
                total_prompt_tokens += output.prompt_tokens
                total_cached_tokens += output.cached_tokens

            elapsed, prefill_duration, gen_duration, ttft, tokens_per_sec = (
                _record_generation_metrics(
                    engine,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    start_time=start_time,
                    first_token_time=first_token_at,
                    resolved_model=resolved_model,
                )
            )
            logger.info(
                f"Completion: model={resolved_model}, "
                f"{total_completion_tokens} tokens in {elapsed:.2f}s "
                f"({tokens_per_sec:.1f} tok/s), prompt: {total_prompt_tokens}"
            )

            return CompletionResponse(
                model=request.model,
                choices=choices,
                usage=_build_usage_model(
                    total_prompt_tokens,
                    total_completion_tokens,
                    total_cached_tokens,
                    model_load_duration=model_load_duration,
                    total_duration=elapsed,
                    ttft=ttft,
                    prefill_duration=prefill_duration,
                    generation_duration=gen_duration,
                    include_timing=len(prompts) == 1,
                ),
            ).model_dump_json(exclude_none=True)

        completion_headers = None
        if len(prompts) == 1:
            completion_headers = {_REQUEST_ID_HEADER: inference_request_id}
            serving_attribution = _serving_attribution(resolved_model, request.model)
            if serving_attribution:
                completion_headers["x-omlx-serving-model"] = serving_attribution
        return await _json_response_or_keepalive(
            http_request,
            _build_completion(),
            lease=lease,
            headers=completion_headers,
            protocol=StreamProtocol.OPENAI_COMPLETION,
        )
    except BaseException:
        await lease.release()
        raise


def _merge_chat_template_kwargs(
    request, ms, *, effort: str | None = None
) -> tuple[dict, int | None]:
    """Return the merged chat template kwargs and the thinking budget."""
    resolved = resolve_thinking_intent_and_budget(request, ms, effort=effort)
    return resolved.chat_template_kwargs, resolved.thinking_budget


@dataclass
class _ChatTemplateMessages:
    messages: list[dict]
    is_partial: bool
    native_reasoning: bool


_UNSET_ENTRY = object()


def _resolve_native_reasoning(
    resolved_model: str | None,
    engine: BaseEngine,
    entry: object = _UNSET_ENTRY,
) -> bool:
    if entry is _UNSET_ENTRY:
        entry = (
            get_engine_pool().get_entry(resolved_model)
            if resolved_model is not None
            else None
        )
    return uses_native_reasoning_content(
        resolved_model,
        config_model_type=(
            getattr(entry, "config_model_type", None) if entry is not None else None
        ),
        engine_model_type=getattr(engine, "model_type", None),
        preserve_thinking_default=(
            getattr(entry, "preserve_thinking_default", None)
            if entry is not None
            else None
        ),
    )


def _normalize_messages_for_engine(
    raw_messages: Sequence[Message | dict[str, Any]],
    engine: BaseEngine,
    resolved_model: str | None,
    max_tool_result_tokens: int | None,
    *,
    strip_gpt_oss_reasoning: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    native_reasoning = _resolve_native_reasoning(resolved_model, engine)
    extracted = _apply_message_extractor(engine, raw_messages, max_tool_result_tokens)
    if extracted is not None:
        return extracted, native_reasoning
    normalized_input: Sequence[Message | dict[str, Any]] = raw_messages
    if strip_gpt_oss_reasoning and getattr(engine, "model_type", None) == "gpt_oss":
        # Same history shape as extract_harmony_messages. The Harmony template
        # can reject reasoning_content, which transformers renders as thinking.
        normalized_input = [
            (
                {k: v for k, v in msg.items() if k != "reasoning_content"}
                if isinstance(msg, dict)
                else msg
            )
            for msg in raw_messages
        ]
    if _engine_accepts_images(engine):
        messages = extract_multimodal_content(
            normalized_input,
            max_tool_result_tokens,
            engine.tokenizer,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )
    else:
        messages = extract_text_content(
            normalized_input,
            max_tool_result_tokens,
            engine.tokenizer,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )
    return messages, native_reasoning


def _extract_chat_messages(
    request: ChatCompletionRequest,
    engine: BaseEngine,
    resolved_model: str | None,
    max_tool_result_tokens: int | None,
) -> _ChatTemplateMessages:
    """Convert request messages into the dicts the engine chat template takes."""
    messages, native_reasoning = _normalize_messages_for_engine(
        request.messages,
        engine,
        resolved_model,
        max_tool_result_tokens,
    )

    # Detect and strip partial mode at the API boundary — exactly once,
    # before any chat template application.  The boolean result is forwarded
    # as an explicit parameter so the engine never has to re-derive it.
    is_partial = detect_and_strip_partial(messages)
    return _ChatTemplateMessages(
        messages=messages,
        is_partial=is_partial,
        native_reasoning=native_reasoning,
    )


def _engine_accepts_images(engine: BaseEngine) -> bool:
    """Whether image content parts should reach ``engine``.

    In-process VLMs read them, and an external engine can declare it (Splash
    serving a checkpoint with a vision tower). Other engines get text only.
    """
    return isinstance(engine, _lazy_import("VLMBatchedEngine")) or bool(
        getattr(engine, "accepts_image_input", False)
    )


def _keeps_uncallable_tools(engine: BaseEngine, tools: object) -> bool:
    return bool(tools) and getattr(engine, "handles_tool_choice", False)


def _resolve_template_tools(
    request: ChatCompletionRequest,
    engine: BaseEngine,
    resolved_model: str | None,
    *,
    tool_choice_policy: ToolChoicePolicy | None = None,
) -> list[dict] | None:
    """Return the request tools, plus exposed MCP tools, in template form."""
    policy = (
        tool_choice_policy
        if tool_choice_policy is not None
        else parse_tool_choice(request.tool_choice, api="openai")
    )
    return _resolve_tools_for_template(
        engine,
        request.tools,
        tool_choice_policy=policy,
        resolved_model=resolved_model,
    )


def _is_chat_template_error(e: Exception) -> bool:
    # Jinja2 TemplateError, AssertionError from strict role validation,
    # ValueError, etc.
    err_name = type(e).__name__.lower()
    err_msg = str(e).lower()
    return (
        "template" in err_name
        or "template" in err_msg
        or isinstance(e, (AssertionError, ValueError))
    )


def _apply_preserve_thinking_default(
    resolved_model: str | None, merged_ct_kwargs: dict
) -> None:
    # Auto-set preserve_thinking only when the template advertises support
    # for it (Qwen 3.6+). Other templates silently ignore unknown kwargs
    # today but strict templates could raise, so gate on the detected flag.
    _entry = get_engine_pool().get_entry(resolved_model)
    if (
        _entry is not None
        and _entry.preserve_thinking_default is True
        and merged_ct_kwargs.get("enable_thinking") is not False
        and "preserve_thinking" not in merged_ct_kwargs
    ):
        merged_ct_kwargs["preserve_thinking"] = True


@app.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """
    Create a chat completion.

    Structured output (JSON mode):
    ```json
    response_format={"type": "json_object"}
    ```

    Structured output (JSON Schema):
    ```json
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "my_schema",
            "schema": {"type": "object", "properties": {...}}
        }
    }
    ```
    """
    _reject_lone_surrogates(request)
    # Log incoming request summary at debug, message content at trace
    logger.debug(
        f"Chat completion request received: model={request.model}, "
        f"messages={len(request.messages)}, stream={request.stream}, "
        f"max_tokens={request.max_tokens}, temp={request.temperature}"
    )
    if logger.isEnabledFor(5):
        for i, msg in enumerate(request.messages):
            content_preview = str(msg.content)[:200] if msg.content else "(empty)"
            logger.log(
                5, "  Message[%d]: role=%s, content=%s...", i, msg.role, content_preview
            )

    if is_markitdown_model(request.model):
        return await _create_markitdown_chat_completion(request, http_request)

    request = await _preprocess_markitdown_files_for_llm(request)

    # Block inference during quantization to prevent GPU Metal errors
    _require_not_quantizing()

    lease = _LLMEngineLease(http_request=http_request)
    try:
        load_start = time.perf_counter()
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        # Use the exact model selected by the pool, including fallback.
        resolved_model = _serving_model_id(lease, request.model)
        await _apply_request_residency(
            resolved_model, request.resolved_residency_seconds()
        )
        serving_attribution = _serving_attribution(resolved_model, request.model)

        # Get per-model settings
        max_tool_result_tokens = None
        reasoning_parser = None
        settings_guided_grammar = None
        ms = get_model_settings_for_request(request.model)
        if ms:
            max_tool_result_tokens = ms.max_tool_result_tokens
            reasoning_parser = ms.reasoning_parser
            settings_guided_grammar = _settings_guided_grammar(ms)
        merged_ct_kwargs, thinking_budget = _merge_chat_template_kwargs(request, ms)

        chat_messages = _extract_chat_messages(
            request, engine, resolved_model, max_tool_result_tokens
        )
        messages = chat_messages.messages
        is_partial = chat_messages.is_partial
        native_reasoning = chat_messages.native_reasoning

        if request.logprobs and not engine.supports_logprobs:
            raise InvalidRequestError(
                "logprobs is not supported for this model.", field="logprobs"
            )
        _reject_unsupported_fields(request, engine)
        tool_choice_policy = parse_tool_choice(request.tool_choice, api="openai")
        tools_for_template = _resolve_template_tools(
            request,
            engine,
            resolved_model,
            tool_choice_policy=tool_choice_policy,
        )
        response_format = request.response_format
        (
            messages,
            compiled_grammar,
            native_response_format,
            response_format_warning,
            reasoning_parser,
        ) = await _prepare_structured_output(
            engine,
            messages,
            response_format=response_format,
            structured_outputs=request.structured_outputs,
            request_guided_grammar=request.guided_grammar,
            settings_guided_grammar=settings_guided_grammar,
            merged_ct_kwargs=merged_ct_kwargs,
            reasoning_parser=reasoning_parser,
            tools=tools_for_template,
            is_partial=is_partial,
            tool_choice_policy=tool_choice_policy,
        )

        messages, prepared_prompt = await _prepare_and_validate_prompt(
            engine,
            messages,
            tools_for_template,
            merged_ct_kwargs,
            resolved_model=resolved_model,
            is_partial=is_partial,
            model=request.model,
        )

        uncallable_tools = None
        if tools_for_template and request.tool_choice == "none":
            uncallable_tools = tools_for_template
            tools_for_template = None

        prepared = await _prepare_chat_generation_request(
            request,
            engine,
            lease,
            messages,
            http_request,
            resolved_model=resolved_model,
            req_max_tokens=request.max_tokens,
            thinking_budget=thinking_budget,
            model_settings=ms,
            native_reasoning=native_reasoning,
            prepared_prompt=prepared_prompt,
            compiled_grammar=compiled_grammar,
            reasoning_parser=reasoning_parser,
            native_response_format=native_response_format,
            tools=tools_for_template,
            uncallable_tools=uncallable_tools,
            chat_template_kwargs=merged_ct_kwargs,
            is_partial=is_partial,
            include_seed=True,
            include_logprobs=True,
            include_specprefill_overrides=True,
            stop=request.stop,
        )
        chat_kwargs = prepared.chat_kwargs
        max_tokens = prepared.max_tokens
        inference_request_id = prepared.inference_request_id

        if request.stream:
            # Pre-mint the completion id so the keepalive frame (emitted before the
            # generator starts) can share it. See _chat_keepalive_chunk.
            response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            keepalive = _resolve_keepalive("openai_chat")
            if keepalive == _KEEPALIVE_CHAT_CHUNK:
                keepalive = _chat_keepalive_chunk(response_id, request.model)
            return await _streaming_sse_response(
                stream_chat_completion(
                    engine,
                    messages,
                    request,
                    model_load_duration=model_load_duration,
                    resolved_model=resolved_model,
                    response_id=response_id,
                    route_group=_route_group_for_request(http_request, default="chat"),
                    **chat_kwargs,
                ),
                http_request,
                engine,
                lease,
                inference_request_id,
                keepalive_chunk=keepalive,
                protocol=StreamProtocol.OPENAI_CHAT,
                serving_attribution=serving_attribution,
                response_format_warning=response_format_warning,
            )

        # Non-streaming response with keepalive during prefill
        async def _build_chat_completion():
            result = await _run_nonstream_chat_and_extract(
                engine,
                lease,
                messages,
                chat_kwargs,
                resolved_model=resolved_model,
                tools=tools_for_template,
                response_format=response_format,
                route_group="chat",
            )
            output = result.output
            cleaned_text = result.cleaned_text
            tool_calls = result.tool_calls
            cleaned_thinking = result.cleaned_thinking
            logger.info(
                f"Chat completion: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {result.elapsed:.2f}s "
                f"({result.speed_text}), prompt: {output.prompt_tokens}, "
                f"finish_reason={output.finish_reason}, max_tokens={max_tokens}, "
                f"request_max_tokens={request.max_tokens}"
            )

            # A length stop can cut a later call, so it wins over tool_calls.
            finish_reason = (
                "tool_calls"
                if tool_calls and output.finish_reason != "length"
                else output.finish_reason
            )
            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, cleaned_thinking, output.completion_tokens
            )

            return ChatCompletionResponse(
                model=request.model,
                serving_model_id=serving_attribution,
                choices=[
                    ChatCompletionChoice(
                        message=AssistantMessage(
                            content=cleaned_text.strip() if cleaned_text else None,
                            reasoning_content=(
                                cleaned_thinking if cleaned_thinking else None
                            ),
                            tool_calls=tool_calls,
                        ),
                        logprobs=(
                            _choice_logprobs(output.logprobs)
                            if request.logprobs
                            else None
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=_build_usage_model(
                    output.prompt_tokens,
                    output.completion_tokens,
                    output.cached_tokens,
                    model_load_duration=model_load_duration,
                    total_duration=result.elapsed,
                    ttft=result.ttft,
                    prefill_duration=result.metric_prefill_duration,
                    generation_duration=result.metric_gen_duration,
                    reasoning_tokens=reasoning_token_count,
                ),
            ).model_dump_json(exclude_none=True)

        json_headers = {_REQUEST_ID_HEADER: inference_request_id}
        if serving_attribution:
            json_headers["x-omlx-serving-model"] = serving_attribution
        if response_format_warning:
            json_headers["Warning"] = response_format_warning
        return await _json_response_or_keepalive(
            http_request,
            _build_chat_completion(),
            lease=lease,
            headers=json_headers,
            protocol=StreamProtocol.OPENAI_CHAT,
        )

    except BaseException:
        await lease.release()
        raise


def _inject_json_instruction(messages: list, instruction: str) -> list:
    """
    Inject JSON instruction into messages.

    If a system message exists, append to it. Otherwise, prepend a new system message.
    """
    messages = list(messages)  # Make a copy

    # Only attach to a leading system message. A mid-conversation system
    # message may be intentionally placed there to preserve prefix cache hits.
    system_idx = None
    if messages:
        first = messages[0]
        role = (
            first.get("role")
            if isinstance(first, dict)
            else getattr(first, "role", None)
        )
        if role == "system":
            system_idx = 0

    if system_idx is not None:
        # Append to existing system message
        msg = messages[system_idx]
        if isinstance(msg, dict):
            existing = msg.get("content", "")
            msg["content"] = f"{existing}\n\n{instruction}"
        else:
            existing = getattr(msg, "content", "") or ""
            msg.content = f"{existing}\n\n{instruction}"
    else:
        # Prepend new system message
        messages.insert(0, {"role": "system", "content": instruction})

    return messages


def _normalize_structured_outputs(
    structured_outputs=None, guided_grammar: str | None = None
):
    """Fold guided_grammar into the existing structured_outputs grammar shape."""
    if structured_outputs is not None:
        return structured_outputs
    if guided_grammar:
        return {"grammar": guided_grammar}
    return None


def _estimate_reasoning_tokens(
    tokenizer, reasoning_text: str, completion_tokens: int
) -> int:
    if not reasoning_text:
        return 0
    token_ids = tokenizer.encode(reasoning_text.strip(), add_special_tokens=False)
    return min(len(token_ids), completion_tokens)


def _choice_logprobs(entries) -> ChoiceLogprobs:
    return ChoiceLogprobs(
        content=[
            ChatCompletionTokenLogprob(
                token=entry.text,
                logprob=entry.logprob,
                bytes=entry.token_bytes,
                top_logprobs=[
                    TopLogprob(
                        token=alt.text, logprob=alt.logprob, bytes=alt.token_bytes
                    )
                    for alt in entry.top
                ],
            )
            for entry in entries or []
        ]
    )


def _reject_diffusion_structured_outputs(
    engine: BaseEngine,
    *,
    response_format=None,
    structured_outputs=None,
    guided_grammar: str | None = None,
) -> None:
    if not getattr(engine, "is_diffusion_model", False):
        return
    # ``response_format`` (json_object / json_schema) is NOT rejected here:
    # it degrades to prompt-injected JSON with a Warning header, the same
    # fallback used when xgrammar is unavailable (#1241).  Only explicit
    # grammar requests — ``structured_outputs`` and ``guided_grammar`` —
    # are rejected, because logit-mask enforcement has no equivalent in
    # the parallel denoising loop.
    if structured_outputs is None and not guided_grammar:
        return
    raise InvalidRequestError(
        "structured_outputs and guided grammar are not supported "
        "with diffusion models (response_format degrades to "
        "prompt-injected JSON).",
        field="response_format",
    )


def _settings_guided_grammar(settings) -> str | None:
    """Return a non-empty enabled model-level guided grammar."""
    if not settings:
        return None
    if not getattr(settings, "guided_grammar_enabled", False):
        return None
    grammar = getattr(settings, "guided_grammar", None)
    if not grammar:
        return None
    grammar = grammar.strip()
    return grammar or None


def _effective_guided_grammar(
    structured_outputs=None,
    response_format=None,
    request_guided_grammar: str | None = None,
    settings_guided_grammar: str | None = None,
) -> str | None:
    """Choose the request grammar alias or eligible model default."""
    if request_guided_grammar:
        return request_guided_grammar
    if structured_outputs is None and response_format is None:
        return settings_guided_grammar
    return None


def _build_format_element(structured_outputs=None, response_format=None):
    """Build an xgrammar structural-tag format element from the request.

    Returns a format dict (e.g. ``{"type": "json_schema", ...}``) suitable
    for embedding in a structural tag, or ``None`` if no grammar is needed.
    Also returns ``"bare"`` compilation hint when the grammar should be
    compiled directly (EBNF / regex / choice) rather than via structural tag.
    """
    import json as _json

    from .api.openai_models import StructuredOutputOptions

    if structured_outputs is not None:
        if isinstance(structured_outputs, dict):
            structured_outputs = StructuredOutputOptions(**structured_outputs)

        if structured_outputs.json_schema is not None:
            schema = structured_outputs.json_schema
            if isinstance(schema, str):
                schema = _json.loads(schema)
            return {"type": "json_schema", "json_schema": schema}
        if structured_outputs.grammar is not None:
            return {"type": "grammar", "grammar": structured_outputs.grammar}
        if structured_outputs.regex is not None:
            return {"type": "regex", "pattern": structured_outputs.regex}
        if structured_outputs.choice is not None:
            ebnf = "root ::= " + " | ".join(
                _json.dumps(c) for c in structured_outputs.choice
            )
            return {"type": "grammar", "grammar": ebnf}

    if response_format is not None:
        rf = response_format
        rf_type = rf.get("type") if isinstance(rf, dict) else getattr(rf, "type", None)
        if rf_type == "json_schema":
            js = (
                rf.get("json_schema")
                if isinstance(rf, dict)
                else getattr(rf, "json_schema", None)
            )
            if js is not None:
                schema = (
                    js.get("schema")
                    if isinstance(js, dict)
                    else getattr(js, "schema_", None)
                )
                if schema is not None:
                    return {"type": "json_schema", "json_schema": schema}
        elif rf_type == "json_object":
            return {"type": "json_schema", "json_schema": {}}

    return None


def _patch_output_format(tag_dict: dict, user_grammar: dict) -> bool:
    """Replace the output ``any_text`` slot in a builtin structural tag.

    Walks the structural tag dict produced by
    ``xgrammar.get_builtin_structural_tag`` and swaps the ``any_text``
    element that represents the model's output with ``user_grammar``.

    Returns ``True`` if a replacement was made.
    """
    fmt = tag_dict.get("format", tag_dict)

    if fmt.get("type") == "any_text":
        tag_dict["format"] = user_grammar
        return True

    if fmt.get("type") == "sequence":
        for i in range(len(fmt["elements"]) - 1, -1, -1):
            if fmt["elements"][i].get("type") == "any_text":
                fmt["elements"][i] = user_grammar
                return True

    if fmt.get("type") == "tags_with_separator":
        for tag in reversed(fmt["tags"]):
            if tag.get("type") == "tag" and "final" in tag.get("begin", ""):
                tag["content"] = user_grammar
                return True
        if fmt["tags"]:
            fmt["tags"][-1]["content"] = user_grammar
            return True

    return False


def _minimax_m3_reasoning_mode(chat_template_kwargs: dict) -> str:
    """Return the xgrammar reasoning mode that matches the M3 generation prompt.

    Uses the same precedence as the M3 ``thinking_mode`` translator. The
    template renders a missing or unknown mode as adaptive, which leaves no
    ``<mm:think>`` opener in the prompt; xgrammar calls that mode "auto".
    """
    if "thinking_mode" in chat_template_kwargs:
        mode = chat_template_kwargs["thinking_mode"]
    elif chat_template_kwargs.get("enable_thinking") is True:
        mode = "enabled"
    elif chat_template_kwargs.get("enable_thinking") is False:
        mode = "disabled"
    else:
        mode = None
    return mode if mode in ("enabled", "disabled") else "auto"


def _allow_reasoning_opener(tag_dict: dict) -> None:
    """Let an already-open reasoning block start with its own opener.

    The grammar is compiled before the prompt is rendered, so the opener may be
    in the prompt (Qwen3.5) or left to the model (Qwen3). xgrammar 0.2.8
    excludes it from the reasoning body, which masks the model's first token in
    the second case.
    """
    fmt = tag_dict.get("format", tag_dict)
    if fmt.get("type") != "sequence" or not fmt.get("elements"):
        return
    prefix = fmt["elements"][0]
    if prefix.get("type") == "sequence" and prefix.get("elements"):
        prefix = prefix["elements"][0]
    end = prefix.get("end", "")
    if (
        prefix.get("type") != "tag"
        or prefix.get("begin") != ""
        or not end.startswith("</")
    ):
        return
    opener = "<" + end[2:]
    content = prefix.get("content") or {}
    if opener in (content.get("excludes") or []):
        content["excludes"] = [x for x in content["excludes"] if x != opener]


def _end_harmony_final_on_stop(tag_dict: dict) -> None:
    """Let the Harmony final message end with the model's stop token.

    ``<|return|>`` is the gpt-oss EOS, so xgrammar accepts it only as a stop
    token and never as tag end text. The builtin end list then leaves only
    ``<|end|>``, after which the model opens another message.
    """
    for tag in tag_dict["format"]["tags"]:
        if tag.get("begin") == "<|channel|>final<|message|>":
            tag["end"] = ""


_MUSE_GLIMMER_MODEL_TYPES = frozenset(
    {"muse_glimmer", "muse_glimmer_text", "muse_spark"}
)


def _grammar_reasoning_parser(engine, reasoning_parser: str | None) -> str | None:
    """Return the structural tag parser for a grammar-constrained request."""
    # gpt-oss output always goes through the Harmony parser, which needs the
    # channel headers that a bare grammar would mask.
    if reasoning_parser is None and engine.model_type == "gpt_oss":
        return "harmony"
    if reasoning_parser is None and engine.model_type in INKLING2_MODEL_TYPES:
        return "inkling2"
    if reasoning_parser is None and engine.model_type == "qwen4_moe":
        return "qwen4"
    if reasoning_parser is None and engine.model_type == "mistral_large5":
        return "mistral_large5"
    if reasoning_parser is None and engine.model_type == "qwen4_exp":
        return "qwen_3_5"
    if reasoning_parser is None and engine.model_type in _MUSE_GLIMMER_MODEL_TYPES:
        return "muse_glimmer"
    return reasoning_parser


def _compile_with_structural_tag(
    compiler,
    fmt: dict,
    reasoning_parser: str,
    chat_template_kwargs: dict | None,
    *,
    tools=None,
):
    """Compile a grammar wrapped in an xgrammar builtin structural tag.

    Uses ``xgrammar.get_builtin_structural_tag`` to obtain the model's
    protocol structure (thinking tags, channel markers, etc.) and patches
    the user's grammar into the output slot.
    """
    from omlx._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    ct_kwargs = chat_template_kwargs or {}
    if reasoning_parser == "qwen4":
        template_kwargs = dict(ct_kwargs)
        _lazy_import("_apply_qwen4_moe_reasoning_mode")("qwen4_moe", template_kwargs)
        return compile_qwen4_grammar(
            compiler,
            fmt,
            thinking=(
                template_kwargs.get("enable_thinking") is not False
                and template_kwargs.get("reasoning_effort") != "off"
            ),
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
        )
    if reasoning_parser == "inkling2":
        return compile_answer_grammar(
            compiler,
            fmt,
            ct_kwargs,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
            tools=tools,
        )
    if reasoning_parser == "mistral_large5":
        return compile_mistral5_grammar(
            compiler, fmt, max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT
        )
    if reasoning_parser == "muse_glimmer":
        from .adapter.muse_glimmer import compile_muse_glimmer_grammar

        return compile_muse_glimmer_grammar(
            compiler,
            fmt,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
            tools=tools,
        )
    reasoning: bool | str
    if reasoning_parser == "minimax_m3":
        reasoning = _minimax_m3_reasoning_mode(ct_kwargs)
    else:
        reasoning = ct_kwargs.get("enable_thinking") is not False
    tag = xgr.get_builtin_structural_tag(reasoning_parser, reasoning=reasoning)
    tag_dict = tag.model_dump()
    _allow_reasoning_opener(tag_dict)
    if fmt["type"] == "json_schema":
        fmt = {**fmt, "max_whitespace_cnt": _JSON_SCHEMA_MAX_WHITESPACE_CNT}
    if reasoning_parser == "harmony":
        _end_harmony_final_on_stop(tag_dict)
    # Compiling the tag without the user grammar would leave the answer
    # unconstrained, so fail and let the caller report it.
    if not _patch_output_format(tag_dict, fmt):
        raise ValueError(
            f"reasoning_parser={reasoning_parser!r} has no output slot for "
            "the requested format"
        )
    from .api.grammar import mark_grammar_thinking_phase

    return mark_grammar_thinking_phase(
        compiler.compile_structural_tag(tag_dict),
        enabled=reasoning not in (False, "disabled"),
        optional=reasoning == "auto",
    )


_JSON_SCHEMA_MAX_WHITESPACE_CNT = 32
_SEPARATE_TOOL_MESSAGE_PARSERS = frozenset({"harmony", "inkling2", "muse_glimmer"})


def _grammar_tool_markers(
    engine, reasoning_parser: str | None = None
) -> tuple[str, str | None] | None:
    """Return ``(tool_call_start, tool_call_end)`` when tool calls share the output slot."""
    if reasoning_parser in _SEPARATE_TOOL_MESSAGE_PARSERS:
        return None
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return None
    start = getattr(tokenizer, "tool_call_start", None)
    if not isinstance(start, str) or not start:
        return None
    end = getattr(tokenizer, "tool_call_end", None)
    if not isinstance(end, str) or not end:
        end = None
    return start, end


def _json_instruction_for_request(
    response_format=None,
    structured_outputs=None,
    *,
    tools=None,
) -> str | None:
    """Build a JSON system prompt instruction for response_format or structured_outputs."""
    tools_available = bool(tools)
    if response_format is not None:
        return build_json_system_prompt(
            response_format, tools_available=tools_available
        )
    if structured_outputs is not None:
        schema = (
            structured_outputs.get("json_schema")
            if isinstance(structured_outputs, dict)
            else getattr(structured_outputs, "json_schema", None)
        )
        if schema is not None:
            if isinstance(schema, str):
                try:
                    schema = json.loads(schema)
                except ValueError:
                    return None
            return build_json_system_prompt(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": schema},
                },
                tools_available=tools_available,
            )
    return None


def _compile_bare_grammar(compiler, fmt: dict):
    """Compile a grammar without any structural tag wrapping."""
    if fmt["type"] == "json_schema":
        import json as _json

        schema = fmt["json_schema"]
        if not schema:
            return compiler.compile_builtin_json_grammar()
        schema_str = _json.dumps(schema) if isinstance(schema, dict) else schema
        # An unlimited whitespace run can trap a grammar-constrained decoder
        # after an early string termination: whitespace remains valid while
        # every useful token is masked.  Keep the bound local to the compiler
        # call so ordinary JSON and user-supplied EBNF/regex grammars retain
        # their existing behavior.
        return compiler.compile_json_schema(
            schema_str,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
        )
    elif fmt["type"] == "grammar":
        return compiler.compile_grammar(fmt["grammar"])
    elif fmt["type"] == "regex":
        return compiler.compile_regex(fmt["pattern"])
    elif fmt["type"] in ("or", "sequence", "plus", "tag"):
        return compiler.compile_structural_tag(
            {"type": "structural_tag", "format": fmt}
        )
    return None


def _response_format_requests_strict(response_format) -> bool:
    """True when an OpenAI ``response_format`` demands strict json_schema output.

    A ``json_schema`` response_format with ``strict: true`` signals that the
    caller expects schema-conformant output, not best-effort.  When
    grammar-constrained decoding is unavailable the request still falls back to
    prompt injection, but the downgrade is logged at a level that names the
    unhonored ``strict`` intent so it is not silent (issue #1241).
    """
    if response_format is None:
        return False
    rf = response_format
    rf_type = rf.get("type") if isinstance(rf, dict) else getattr(rf, "type", None)
    if rf_type != "json_schema":
        return False
    js = (
        rf.get("json_schema")
        if isinstance(rf, dict)
        else getattr(rf, "json_schema", None)
    )
    if js is None:
        return False
    strict = js.get("strict") if isinstance(js, dict) else getattr(js, "strict", None)
    return bool(strict)


def _response_format_requests_grammar(response_format) -> bool:
    """True when an OpenAI ``response_format`` maps to grammar-constrained JSON.

    Delegates to :func:`_build_format_element` so the unenforced-degrade signal
    stays in sync with what actually gets compiled: a format earns the
    Warning header / prompt-injection fallback only when a grammar element would
    have been built for it.  That is non-``None`` exactly for ``json_object``
    and a ``json_schema`` carrying a schema; a plain ``{"type": "text"}`` (or a
    json_schema with no schema) maps to nothing and must not warn.  Sharing the
    one source of truth keeps the header consistent with the server-side warn
    log and avoids claiming "grammar-constrained decoding unavailable" for a
    request that never described an enforceable grammar (#1241 review).
    """
    if response_format is None:
        return False
    return _build_format_element(response_format=response_format) is not None


def _native_response_format(
    engine, response_format, structured_outputs=None
) -> dict | None:
    """Return ``response_format`` as an OpenAI wire dict for engines that enforce it.

    Engines with ``supports_native_response_format`` (Splash) validate
    structured output in their own process, so oMLX forwards the format
    instead of compiling a grammar or injecting a JSON instruction.
    Returns None for every other engine, when there is no format, or when
    ``structured_outputs`` asks for oMLX's own grammar path.
    """
    if response_format is None or structured_outputs is not None:
        return None
    if not getattr(engine, "supports_native_response_format", False):
        return None
    if hasattr(response_format, "model_dump"):
        return response_format.model_dump(by_alias=True, exclude_none=True)
    if isinstance(response_format, dict):
        return dict(response_format)
    return None


def _extract_tool_names(tools: object) -> list[str]:
    """Extract function tool names from resolved OpenAI-format tool definitions."""
    if not isinstance(tools, list):
        return []
    names: list[str] = []
    for tool in tools:
        if isinstance(tool, dict):
            fn = tool.get("function")
            if isinstance(fn, dict):
                name = fn.get("name")
                if isinstance(name, str) and name:
                    names.append(name)
    return names


def _warn_forced_tool_choice_not_enforced(
    policy: ToolChoicePolicy, *, reason: str | None = None
) -> None:
    suffix = f" ({reason})" if reason else ""
    target = (
        ", ".join(policy.allowed_names)
        if policy.allowed_names
        else "any available tool"
    )
    logger.warning(
        "Forced tool_choice (%s) could not be grammar-enforced; falling back to "
        "prompt guidance%s.",
        target,
        suffix,
    )


def _forced_tool_choice_warning_header(policy: ToolChoicePolicy) -> str:
    """Build an RFC 7234 ``Warning`` header when forced tool_choice degrades to prompt guidance."""
    if policy.allowed_names and len(policy.allowed_names) == 1:
        text = (
            f"forced tool_choice '{policy.allowed_names[0]}' not grammar-enforced; "
            "falling back to prompt guidance"
        )
    else:
        text = (
            "forced tool_choice not grammar-enforced; "
            "falling back to prompt guidance"
        )
    return f'199 omlx "{text}"'


def _compile_grammar_for_request(
    engine: BaseEngine,
    structured_outputs=None,
    response_format=None,
    chat_template_kwargs=None,
    reasoning_parser=None,
    tools=None,
    tool_choice_policy: ToolChoicePolicy | None = None,
):
    """Compile a grammar from structured_outputs, response_format, or forced tool_choice.

    When ``reasoning_parser`` is set (e.g. ``"qwen"``, ``"harmony"``),
    the user's grammar is wrapped in an xgrammar builtin structural tag
    so that protocol tokens (thinking tags, channel markers) are handled
    automatically.  When not set, the grammar is compiled bare.

    Returns a compiled grammar object or ``None``.  ``structured_outputs``
    raises :class:`HTTPException` when grammar is unavailable or fails to
    compile.  A ``response_format`` or forced ``tool_choice`` degrades to
    ``None`` so the caller can fall back to prompt injection; the downgrade is
    logged (and named as an unhonored strict request when ``strict: true`` was
    set) rather than being silent (#1241).
    """
    if tool_choice_policy is not None and tool_choice_policy.is_forced:
        tool_markers = _grammar_tool_markers(engine, reasoning_parser)
        tool_names = _extract_tool_names(tools)
        if tool_markers is None or not tool_names:
            reason = (
                f"reasoning_parser={reasoning_parser!r} uses separate tool messages"
                if reasoning_parser in _SEPARATE_TOOL_MESSAGE_PARSERS
                else "tokenizer has no tool_call_start marker"
            )
            _warn_forced_tool_choice_not_enforced(tool_choice_policy, reason=reason)
            return None
        compiler = getattr(engine, "grammar_compiler", None)
        if compiler is None:
            _warn_forced_tool_choice_not_enforced(
                tool_choice_policy, reason="xgrammar compiler unavailable"
            )
            return None
        try:
            fmt = forced_tool_call_format(tool_names, *tool_markers)
            if reasoning_parser:
                return _compile_with_structural_tag(
                    compiler,
                    fmt,
                    reasoning_parser,
                    chat_template_kwargs,
                )
            return _compile_bare_grammar(compiler, fmt)
        except Exception as e:
            _warn_forced_tool_choice_not_enforced(tool_choice_policy, reason=str(e))
            return None

    fmt = _build_format_element(structured_outputs, response_format)
    if fmt is None:
        # ``grammar_compiler`` builds an xgrammar TokenizerInfo over the
        # full vocab on first access, so plain text must not touch it.
        return None

    if tools:
        tool_markers = _grammar_tool_markers(engine, reasoning_parser)
        if tool_markers is not None:
            fmt = with_tool_call_alternative(fmt, *tool_markers)
        elif structured_outputs is None and reasoning_parser not in (
            "inkling2",
            "muse_glimmer",
        ):
            if response_format is not None:
                _warn_response_format_not_enforced(response_format)
            return None

    compiler = getattr(engine, "grammar_compiler", None)

    if compiler is None:
        if structured_outputs is not None:
            from omlx.utils.install import get_install_method

            method = get_install_method()
            if method == "homebrew":
                detail = (
                    "Structured output requires xgrammar. "
                    "Reinstall with: brew reinstall omlx --with-grammar"
                )
            elif method == "dmg":
                # DMG bundles xgrammar with a torch stub; reaching this
                # branch means the bundled load failed (e.g. native binding
                # incompatibility). Surface it instead of pointing users to
                # a different install method.
                detail = (
                    "Structured output is unavailable: xgrammar failed to "
                    "load in this build. Please report this issue."
                )
            else:
                detail = (
                    "Structured output requires xgrammar. "
                    "Install with: pip install 'omlx[grammar]'"
                )
            raise HTTPException(status_code=400, detail=detail)
        if response_format is not None:
            _warn_response_format_not_enforced(response_format)
        return None

    try:
        if reasoning_parser:
            return _compile_with_structural_tag(
                compiler,
                fmt,
                reasoning_parser,
                chat_template_kwargs,
                tools=tools,
            )
        return _compile_bare_grammar(compiler, fmt)
    except Exception as e:
        if structured_outputs is not None:
            raise HTTPException(
                status_code=400,
                detail=f"Grammar compilation error: {e}",
            )
        _warn_response_format_not_enforced(response_format, error=e)
    return None


def _warn_response_format_not_enforced(response_format, error=None):
    """Log that a ``response_format`` request fell back to prompt injection.

    Previously a ``response_format`` that could not be grammar-constrained
    (no compiler available, or a compilation error) degraded to best-effort
    prompt injection silently, giving the client no signal that the schema was
    not enforced (#1241).  A ``strict: true`` request gets a message that names
    the unhonored strict intent.
    """
    reason = f" ({error})" if error is not None else ""
    if _response_format_requests_strict(response_format):
        logger.warning(
            "response_format requested strict json_schema output but "
            "grammar-constrained decoding is unavailable; strict enforcement "
            "cannot be honored, falling back to best-effort prompt injection "
            "(output is NOT schema-enforced)%s.",
            reason,
        )
    else:
        logger.warning(
            "response_format requested but grammar-constrained decoding is "
            "unavailable; output will not be schema-enforced (falling back to "
            "prompt injection)%s.",
            reason,
        )


def _response_format_warning_header(response_format) -> str:
    """Build an RFC 7234 ``Warning`` header for an unenforced response_format.

    The server already logs the downgrade (see
    :func:`_warn_response_format_not_enforced`), but that signal is only
    visible to the operator.  This header surfaces the same fact to the API
    caller so a client can tell that ``response_format`` fell back to
    best-effort prompt injection rather than schema-enforced output (#1241).
    Header values must be single-line ASCII, so the text is terse.
    """
    if _response_format_requests_strict(response_format):
        text = (
            "response_format strict json_schema not enforced; "
            "grammar-constrained decoding unavailable, output is "
            "best-effort and NOT schema-enforced"
        )
    else:
        text = (
            "response_format not enforced; grammar-constrained decoding "
            "unavailable, output is best-effort"
        )
    return f'199 omlx "{text}"'


# =============================================================================
# Streaming Helpers
# =============================================================================


class _CompletionSSEChunkEncoder:
    """Pre-formatted SSE encoder for text_completion streaming deltas."""

    __slots__ = ("_prefix", "_unfinished_suffix")

    def __init__(
        self,
        response_id: str,
        model: str,
        created: int | None = None,
        choice_index: int = 0,
    ) -> None:
        ts = int(time.time()) if created is None else created
        self._prefix = (
            f'data: {{"id": {json.dumps(response_id)}, "object": "text_completion", '
            f'"created": {ts}, "model": {json.dumps(model)}, '
            f'"choices": [{{"index": {choice_index}, "text": '
        )
        self._unfinished_suffix = ', "finish_reason": null}]}\n\n'

    def chunk(self, text: str, finish_reason: str | None = None) -> str:
        if finish_reason is None:
            return self._prefix + json.dumps(text) + self._unfinished_suffix
        return (
            self._prefix
            + json.dumps(text)
            + f', "finish_reason": {json.dumps(finish_reason)}}}]}}\n\n'
        )


async def stream_completion(
    engine: BaseEngine,
    prompt: str | list[str],
    request: CompletionRequest,
    model_load_duration: float = 0.0,
    prompt_token_ids: list[int] | list[list[int]] | None = None,
    resolved_model: str | None = None,
    response_id: str | None = None,
    inference_request_id: str | None = None,
    cache_kwargs: dict[str, bool] | None = None,
    compiled_grammar: object | None = None,
    gen_kwargs: dict | None = None,
    *,
    route_group: str = "completions",
) -> AsyncIterator[str]:
    """Stream completion response."""
    response_id = response_id or f"cmpl-{uuid.uuid4().hex[:8]}"
    prompts: list[str] = prompt if isinstance(prompt, list) else [prompt]
    token_ids_by_prompt: list[list[int] | None]
    if prompt_token_ids is None:
        token_ids_by_prompt = [None] * len(prompts)
    elif prompt_token_ids and isinstance(prompt_token_ids[0], list):
        nested_ids: list[list[int] | None] = [
            item if isinstance(item, list) else None for item in prompt_token_ids
        ]
        if len(nested_ids) < len(prompts):
            nested_ids.extend([None] * (len(prompts) - len(nested_ids)))
        token_ids_by_prompt = nested_ids[: len(prompts)]
    elif isinstance(prompt, list):
        flat_ids: list[int] | None = [
            item for item in prompt_token_ids if isinstance(item, int)
        ]
        token_ids_by_prompt = [flat_ids] if len(prompts) == 1 else [None] * len(prompts)
    else:
        token_ids_by_prompt = [
            [item for item in prompt_token_ids if isinstance(item, int)]
        ]

    if gen_kwargs is None:
        gen_kwargs, _, _, max_tokens = _build_sampling_generation_kwargs(
            request,
            engine,
            resolved_model,
            req_max_tokens=request.max_tokens,
            cache_kwargs=cache_kwargs,
        )
        _apply_compiled_grammar_kwargs(gen_kwargs, compiled_grammar, None, max_tokens)
        thinking_budget = _resolve_thinking_budget(request, request.model)
        if thinking_budget is not None:
            gen_kwargs["thinking_budget"] = thinking_budget
    base_gen_kwargs = dict(gen_kwargs)

    single_prompt = len(prompts) == 1
    start_time = time.perf_counter()
    first_token_time = None
    last_output = None
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    finished_prompts = 0

    use_prompt_token_ids = type(engine) in (
        _lazy_import("BatchedEngine"),
        _lazy_import("VLMBatchedEngine"),
    )

    if single_prompt:
        item_prompt = prompts[0]
        item_prompt_token_ids = token_ids_by_prompt[0]
        sse_encoder = _CompletionSSEChunkEncoder(
            response_id, request.model, choice_index=0
        )
        # Parity with the non-streaming path: when the prompt opens a thinking
        # block, the first chunk carries the scheduler's synthetic think opener;
        # strip it once so the stream is a pure continuation of the prompt.
        pending_think_prefix_strip, think_tag = prompt_opens_thinking(
            getattr(engine, "tokenizer", None),
            item_prompt,
            prompt_token_ids=item_prompt_token_ids,
        )
        gen_kwargs = dict(base_gen_kwargs)
        if inference_request_id is not None:
            gen_kwargs["_request_id"] = inference_request_id
        else:
            gen_kwargs.pop("_request_id", None)
        progress_request_id = None
        if request.return_progress:
            # The engine keys the prefill tracker by this id.
            progress_request_id = gen_kwargs.setdefault(
                "_request_id", str(uuid.uuid4())
            )

        outputs = None
        prompt_last_output = None
        engine_prompt: str | list[int] = (
            item_prompt_token_ids
            if use_prompt_token_ids and item_prompt_token_ids is not None
            else item_prompt
        )
        try:
            outputs = engine.stream_generate(
                prompt=engine_prompt,
                stop=request.stop,
                seed=request.seed,
                **gen_kwargs,
            )
            if progress_request_id is not None:
                outputs = _with_prompt_progress(outputs, progress_request_id)
            async for output in outputs:
                if isinstance(output, _PromptProgress):
                    data = {
                        "id": response_id,
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{"index": 0, "text": "", "finish_reason": None}],
                        "prompt_progress": asdict(output),
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                    continue
                if first_token_time is None and output.new_text:
                    first_token_time = time.perf_counter()
                prompt_last_output = output
                last_output = output

                chunk_text = output.new_text
                if pending_think_prefix_strip and chunk_text:
                    chunk_text = _strip_synthetic_think_prefix(chunk_text, think_tag)
                    pending_think_prefix_strip = False

                yield sse_encoder.chunk(
                    chunk_text, output.finish_reason if output.finished else None
                )
        except Exception as e:
            _record_stream_exception(e, route_group=route_group)
            _log_stream_exception(e, "completion streaming")
            for frame in format_sse_error_frames(StreamProtocol.OPENAI_COMPLETION, e):
                yield frame
            return
        finally:
            if outputs is not None:
                await _aclose_async_iterator(outputs)

        if prompt_last_output and prompt_last_output.finished:
            finished_prompts += 1
            total_prompt_tokens += prompt_last_output.prompt_tokens
            total_completion_tokens += prompt_last_output.completion_tokens
            total_cached_tokens += prompt_last_output.cached_tokens
    else:
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(
            maxsize=max(64, len(prompts) * 4)
        )

        async def _produce_prompt(
            choice_index: int,
            item_prompt: str,
            item_prompt_token_ids: list[int] | None,
        ) -> None:
            nonlocal first_token_time
            sse_encoder = _CompletionSSEChunkEncoder(
                response_id, request.model, choice_index=choice_index
            )
            pending_think_prefix_strip, think_tag = prompt_opens_thinking(
                getattr(engine, "tokenizer", None),
                item_prompt,
                prompt_token_ids=item_prompt_token_ids,
            )
            prompt_gen_kwargs = dict(base_gen_kwargs)
            prompt_gen_kwargs.pop("_request_id", None)
            progress_request_id = None
            if request.return_progress:
                progress_request_id = prompt_gen_kwargs.setdefault(
                    "_request_id", str(uuid.uuid4())
                )

            outputs = None
            prompt_last_output = None
            engine_prompt: str | list[int] = (
                item_prompt_token_ids
                if use_prompt_token_ids and item_prompt_token_ids is not None
                else item_prompt
            )
            try:
                outputs = engine.stream_generate(
                    prompt=engine_prompt,
                    stop=request.stop,
                    seed=request.seed,
                    **prompt_gen_kwargs,
                )
                if progress_request_id is not None:
                    outputs = _with_prompt_progress(outputs, progress_request_id)
                async for output in outputs:
                    if isinstance(output, _PromptProgress):
                        data = {
                            "id": response_id,
                            "object": "text_completion",
                            "created": int(time.time()),
                            "model": request.model,
                            "choices": [
                                {
                                    "index": choice_index,
                                    "text": "",
                                    "finish_reason": None,
                                }
                            ],
                            "prompt_progress": asdict(output),
                        }
                        await queue.put(("frame", f"data: {json.dumps(data)}\n\n"))
                        continue
                    if first_token_time is None and output.new_text:
                        first_token_time = time.perf_counter()
                    prompt_last_output = output

                    chunk_text = output.new_text
                    if pending_think_prefix_strip and chunk_text:
                        chunk_text = _strip_synthetic_think_prefix(
                            chunk_text, think_tag
                        )
                        pending_think_prefix_strip = False

                    await queue.put(
                        (
                            "frame",
                            sse_encoder.chunk(
                                chunk_text,
                                output.finish_reason if output.finished else None,
                            ),
                        )
                    )
                await queue.put(("done", prompt_last_output))
            except Exception as exc:
                await queue.put(("error", exc))
            finally:
                if outputs is not None:
                    await _aclose_async_iterator(outputs)

        producer_tasks = [
            asyncio.create_task(
                _produce_prompt(choice_index, item_prompt, item_prompt_token_ids)
            )
            for choice_index, (item_prompt, item_prompt_token_ids) in enumerate(
                zip(prompts, token_ids_by_prompt)
            )
        ]
        remaining = len(producer_tasks)
        stream_error: Exception | None = None
        try:
            while remaining > 0:
                kind, payload = await queue.get()
                if kind == "frame" and isinstance(payload, str):
                    yield payload
                elif kind == "done":
                    remaining -= 1
                    if payload and getattr(payload, "finished", False):
                        finished_prompts += 1
                        total_prompt_tokens += payload.prompt_tokens
                        total_completion_tokens += payload.completion_tokens
                        total_cached_tokens += payload.cached_tokens
                elif kind == "error":
                    stream_error = (
                        payload
                        if isinstance(payload, Exception)
                        else RuntimeError(str(payload))
                    )
                    break
        finally:
            for task in producer_tasks:
                if not task.done():
                    task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*producer_tasks, return_exceptions=True)

        if stream_error is not None:
            _record_stream_exception(stream_error, route_group=route_group)
            _log_stream_exception(stream_error, "completion streaming")
            for frame in format_sse_error_frames(
                StreamProtocol.OPENAI_COMPLETION, stream_error
            ):
                yield frame
            return

    # Record metrics
    if finished_prompts > 0:
        serving_model = (
            resolved_model or resolve_model_id(request.model) or request.model
        )
        metric_output = last_output if single_prompt else None
        (
            total_duration,
            metric_prefill_duration,
            metric_gen_duration,
            ttft,
            tokens_per_sec,
        ) = _record_generation_metrics(
            engine,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            cached_tokens=total_cached_tokens,
            start_time=start_time,
            first_token_time=first_token_time,
            resolved_model=serving_model,
            output=metric_output,
            none_ttft_uses_total=True,
        )
        speed_text = _format_generation_speed_for_log(
            metric_output,
            tokens_per_sec,
            is_diffusion=getattr(engine, "is_diffusion_model", False),
        )
        logger.info(
            f"Completion: model={serving_model}, "
            f"{total_completion_tokens} tokens in "
            f"{total_duration:.2f}s ({speed_text}), "
            f"prompt: {total_prompt_tokens}"
        )

        # Emit usage chunk if requested
        if request.stream_options and request.stream_options.include_usage:
            usage_data = {
                "id": response_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [],
                "usage": _build_usage_model(
                    total_prompt_tokens,
                    total_completion_tokens,
                    total_cached_tokens,
                    model_load_duration=model_load_duration,
                    total_duration=total_duration,
                    ttft=ttft,
                    prefill_duration=metric_prefill_duration,
                    generation_duration=metric_gen_duration,
                    include_timing=single_prompt,
                ).model_dump(exclude_none=True),
            }
            yield f"data: {json.dumps(usage_data)}\n\n"

    yield "data: [DONE]\n\n"


def _copy_chat_template_messages(messages: list) -> list:
    return [
        dict(message) if isinstance(message, dict) else message for message in messages
    ]


def _render_chat_prompt_for_thinking_detection(
    engine: BaseEngine,
    messages: list,
    kwargs: dict,
) -> tuple[str, list[int] | None]:
    prepared = kwargs.get("_prepared_prompt")
    if prepared is not None:
        return prepared
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return "", None

    template_messages = _copy_chat_template_messages(messages)
    tools = kwargs.get("tools")
    chat_template_kwargs = kwargs.get("chat_template_kwargs")
    is_partial = kwargs.get("is_partial")
    engine_renderer = getattr(engine, "_apply_chat_template", None)

    if is_partial is not None:
        for message in template_messages:
            if isinstance(message, dict):
                message.pop("partial", None)

    if callable(engine_renderer):
        prompt = engine_renderer(
            template_messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
        )
    else:
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": not bool(is_partial),
        }
        if is_partial:
            template_kwargs["continue_final_message"] = True
        if tools:
            template_kwargs["tools"] = tools
        from .model_settings import sanitize_chat_template_kwargs

        safe_ct_kwargs = sanitize_chat_template_kwargs(chat_template_kwargs)
        if safe_ct_kwargs:
            template_kwargs.update(safe_ct_kwargs)

        try:
            prompt = tokenizer.apply_chat_template(template_messages, **template_kwargs)
        except TypeError:
            if safe_ct_kwargs:
                for key in safe_ct_kwargs:
                    template_kwargs.pop(key, None)
            template_kwargs.pop("tools", None)
            template_kwargs.pop("enable_thinking", None)
            prompt = tokenizer.apply_chat_template(template_messages, **template_kwargs)

    if isinstance(prompt, str):
        return prompt, None
    if isinstance(prompt, list):
        try:
            return "", [int(token_id) for token_id in prompt]
        except (TypeError, ValueError):
            return str(prompt), None
    return str(prompt), None


def _leading_thinking_only(engine: BaseEngine) -> bool:
    return leading_thinking_only(getattr(engine, "tokenizer", None))


def _chat_prompt_opens_thinking(
    engine: BaseEngine,
    messages: list,
    kwargs: dict,
) -> bool:
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return False
    try:
        prompt, prompt_token_ids = _render_chat_prompt_for_thinking_detection(
            engine, messages, kwargs
        )
        opened, _ = prompt_opens_thinking(
            tokenizer, prompt, prompt_token_ids=prompt_token_ids
        )
    except Exception as exc:
        logger.debug("Could not detect chat prompt thinking state: %s", exc)
        return False
    return opened


def _init_stream_thinking_parser(
    engine: BaseEngine,
    messages: list,
    kwargs: dict,
) -> tuple[ThinkingParser, bool, bool]:
    start_in_thinking = _chat_prompt_opens_thinking(engine, messages, kwargs)
    leading_only = _leading_thinking_only(engine)
    return (
        ThinkingParser(
            start_in_thinking=start_in_thinking,
            leading_only=leading_only,
        ),
        leading_only,
        start_in_thinking,
    )


class _ToolCallGenerationError(HTTPException):
    """Keep generation failure codes through JSON keepalive responses."""

    def __init__(self, error: dict):
        super().__init__(status_code=500, detail=error["message"])
        self.code = error["code"]


def _tool_call_failure(
    extraction: ToolCallExtraction | None = None,
    *,
    withheld_payload: bool = False,
    finish_reason: str | None = None,
) -> dict | None:
    failed = () if extraction is None else extraction.parse_errors
    if finish_reason == "length":
        # The length finish reports a call cut by the token limit.
        failed = tuple(error for error in failed if error != "incomplete")
    has_calls = bool(extraction and extraction.tool_calls)
    if "incomplete" in failed or (withheld_payload and not has_calls):
        code = "incomplete_tool_call"
    elif failed:
        code = "invalid_tool_call"
    else:
        return None
    message = (
        "Model output contains an unrecoverable tool call. "
        "Previously delivered tool calls must not be executed again on retry."
    )
    logger.warning(
        "Tool call generation failed: code=%s, failed_calls=%d",
        code,
        len(failed) or 1,
    )
    return _openai_error_body(message, 500, code=code)


def _take_recoverable_withheld_text(
    tool_filter: ToolCallStreamFilter | None,
    thinking_filter: ToolCallStreamFilter | None,
    tool_calls: object,
    parse_errors: tuple,
    streamed_tool_calls: list | None = None,
    finish_reason: str | None = None,
) -> tuple[str, str, bool]:
    """Drain withheld envelope text and return (thinking, content, payload).

    A marker quoted in prose fails parsing as "incomplete" like a truncated
    call. Recover the text only when no call was produced, every error is
    "incomplete", and no withheld opener in either channel starts a payload.
    A content payload is never recovered, even when parse_errors is empty
    (parsers other than qwen3_coder do not populate parse_errors).
    ``payload`` reports only the content channel: reasoning may quote an
    opener without making a call. A length cut keeps its own finish reason.
    """
    content_payload = bool(tool_filter and tool_filter.recovery_candidate_is_payload())
    is_payload = content_payload or bool(
        thinking_filter and thinking_filter.recovery_candidate_is_payload()
    )
    stopped_in_call = content_payload and finish_reason != "length"
    thinking = thinking_filter.take_recovery_candidate() if thinking_filter else ""
    content = tool_filter.take_recovery_candidate() if tool_filter else ""
    if (
        tool_calls
        or streamed_tool_calls
        or stopped_in_call
        or any(error != "incomplete" for error in parse_errors)
        or (parse_errors and is_payload)
    ):
        return "", "", stopped_in_call
    return thinking, content, False


def _finalize_withheld_recovery(
    tool_filter: ToolCallStreamFilter | None,
    thinking_filter: ToolCallStreamFilter | None,
    tool_calls: object,
    parse_errors: tuple,
    tool_failure: dict | None,
    streamed_tool_calls: list | None = None,
    *,
    finish_reason: str | None,
) -> tuple[str, str, dict | None]:
    """Recover quoted-marker prose, or fail a withheld truncated payload.

    Do not clear an existing tool_failure when recovery is skipped because
    the withheld tail is a payload. Surface incomplete_tool_call when content
    withheld a payload and no structured tool_calls were produced, even if
    parse_errors is empty.
    """
    recovered_thinking, recovered_content, withheld_payload = (
        _take_recoverable_withheld_text(
            tool_filter,
            thinking_filter,
            tool_calls,
            parse_errors,
            streamed_tool_calls,
            finish_reason,
        )
    )
    if recovered_thinking or recovered_content:
        # The marker was quoted in prose, so this is not a failed tool call.
        return recovered_thinking, recovered_content, None
    if not tool_failure and withheld_payload and not tool_calls:
        tool_failure = _tool_call_failure(withheld_payload=True)
    return recovered_thinking, recovered_content, tool_failure


def _nonstream_recovery_text(
    extraction: ToolCallExtraction,
    raw_text: str,
    output: GenerationOutput,
    tokenizer: object,
    tools: object,
    *,
    start_in_thinking: bool,
) -> tuple[str | None, bool]:
    """Return (recovered answer, withheld_payload).

    Recover the raw answer only when the withheld tail is a marker quoted
    in prose. A truncated call payload is never recovered as content, even
    when parse_errors is empty (non-qwen3_coder).
    """
    # Streams filter tool markup only when tools are declared.
    if extraction.tool_calls or not tools:
        return None, False
    failed = extraction.parse_errors
    if any(error != "incomplete" for error in failed):
        return None, False
    # Judge the text the stream filter would see, before special tokens are
    # cleaned out of it.
    _, generated = extract_thinking(
        output.text or "",
        truncated=output.finish_reason == "length",
        start_in_thinking=start_in_thinking,
        leading_only=leading_thinking_only(tokenizer),
    )
    probe = ToolCallStreamFilter(tokenizer, tools=tools)
    probe.feed(generated)
    probe.finish()
    withheld_payload = probe.recovery_candidate_is_payload()
    recovered = probe.take_recovery_candidate()
    if withheld_payload:
        # A length cut keeps its own finish reason.
        return None, output.finish_reason != "length"
    if recovered:
        return raw_text, False
    return None, False


def _registered_tool_names(tools: object) -> set[str]:
    """Return nonempty function names explicitly registered by the request."""

    names: set[str] = set()
    for tool in tools or []:
        function = (
            tool.get("function")
            if isinstance(tool, dict)
            else getattr(tool, "function", None)
        )
        name = (
            function.get("name")
            if isinstance(function, dict)
            else getattr(function, "name", None)
        )
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _tool_call_semantic_key(tool_call: object) -> tuple[str, str] | None:
    """Canonical name/JSON-object identity, or ``None`` when malformed.

    Unknown names remain callable output for client-side error feedback.
    This is syntactic validation, not full JSON Schema argument validation.
    """

    function = getattr(tool_call, "function", None)
    name = getattr(function, "name", None)
    arguments = getattr(function, "arguments", None)
    if not isinstance(name, str) or not name or not isinstance(arguments, str):
        return None
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    canonical = json.dumps(
        parsed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return name, canonical


def _chat_can_stream_qwen_tool_envelopes(engine: BaseEngine) -> bool:
    """Narrow Chat-only early-tool gate.

    The engine capability is authoritative and defaults false. The tokenizer
    must independently expose mlx-lm's qwen3_coder parser; all other APIs and
    parser families remain terminal-buffered.
    """

    if getattr(engine, "supports_early_tool_call_streaming", False) is not True:
        return False
    tokenizer = getattr(engine, "tokenizer", None)
    parser = getattr(tokenizer, "tool_parser", None)
    try:
        from mlx_lm.tool_parsers.qwen3_coder import (
            parse_tool_call as expected_parser,
        )
    except ImportError:
        return False
    return bool(
        parser is expected_parser
        and getattr(parser, "__name__", None) == "parse_tool_call"
        and getattr(parser, "__module__", None) == "mlx_lm.tool_parsers.qwen3_coder"
    )


def _merge_streamed_tool_call_prefix(streamed: list, terminal: list | None) -> list:
    """Keep validated early calls as an occurrence-aware semantic prefix."""

    remaining = list(terminal or [])
    merged = list(streamed)
    for early in streamed:
        key = _tool_call_semantic_key(early)
        if key is None:
            continue
        for index, candidate in enumerate(remaining):
            if _tool_call_semantic_key(candidate) == key:
                remaining.pop(index)
                break
    merged.extend(remaining)
    return merged


_ORIG_CHAT_CHUNK_DUMP_JSON = ChatCompletionChunk.model_dump_json


class _ChatSSEChunkEncoder:
    """Pre-formatted SSE encoder for normal OpenAI chat streaming deltas."""

    __slots__ = (
        "_id",
        "_model",
        "_created",
        "_content_prefix",
        "_reasoning_prefix",
        "_suffix",
    )

    def __init__(
        self, response_id: str, model: str, created: int | None = None
    ) -> None:
        ts = int(time.time()) if created is None else created
        self._id = response_id
        self._model = model
        self._created = ts
        head = (
            f'data: {{"id":{json.dumps(response_id, ensure_ascii=False)},'
            f'"object":"chat.completion.chunk","created":{ts},'
            f'"model":{json.dumps(model, ensure_ascii=False)},'
            f'"choices":[{{"index":0,"delta":{{'
        )
        self._content_prefix = head + '"content":'
        self._reasoning_prefix = head + '"reasoning_content":'
        self._suffix = "}}]}\n\n"

    def content(self, text: str) -> str:
        if ChatCompletionChunk.model_dump_json is not _ORIG_CHAT_CHUNK_DUMP_JSON:
            chunk = ChatCompletionChunk(
                id=self._id,
                created=self._created,
                model=self._model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0, delta=ChatCompletionChunkDelta(content=text)
                    )
                ],
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
        return (
            self._content_prefix + json.dumps(text, ensure_ascii=False) + self._suffix
        )

    def reasoning(self, text: str) -> str:
        if ChatCompletionChunk.model_dump_json is not _ORIG_CHAT_CHUNK_DUMP_JSON:
            chunk = ChatCompletionChunk(
                id=self._id,
                created=self._created,
                model=self._model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=ChatCompletionChunkDelta(reasoning_content=text),
                    )
                ],
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
        return (
            self._reasoning_prefix + json.dumps(text, ensure_ascii=False) + self._suffix
        )


def _chat_tool_call_sse_event(
    response_id: str, model: str, index: int, tc: object
) -> str:
    tc_chunk = ChatCompletionChunk(
        id=response_id,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(
                    tool_calls=[
                        {
                            "index": index,
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                    ]
                ),
                finish_reason=None,
            )
        ],
    )
    return f"data: {tc_chunk.model_dump_json(exclude_none=True)}\n\n"


async def stream_chat_completion(
    engine: BaseEngine,
    messages: list,
    request: ChatCompletionRequest,
    model_load_duration: float = 0.0,
    resolved_model: Optional[str] = None,
    response_id: Optional[str] = None,
    *,
    route_group: str = "chat",
    **kwargs,
) -> AsyncIterator[str]:
    """Stream chat completion response.

    Streams content tokens with reasoning/thinking separation, then at
    completion parses tool calls from accumulated text and emits them
    as structured tool_calls chunks (OpenAI streaming format).
    """
    start_time = time.perf_counter()
    first_visible_time = None
    accumulated_reasoning = ""
    has_tools = bool(kwargs.get("tools"))
    thinking_parser, leading_only, start_in_thinking = _init_stream_thinking_parser(
        engine, messages, kwargs
    )

    def mark_visible_delta() -> None:
        nonlocal first_visible_time
        if first_visible_time is None:
            first_visible_time = time.perf_counter()

    # Token logprobs ride on the next emitted delta; the finish chunk takes
    # whatever is left.
    pending_logprobs: list = []

    def take_logprobs() -> Optional[ChoiceLogprobs]:
        if not pending_logprobs:
            return None
        choice_logprobs = _choice_logprobs(pending_logprobs)
        pending_logprobs.clear()
        return choice_logprobs

    # Reuse the id pre-minted by the caller (so the keepalive frame can share
    # it); otherwise mint one for direct/non-streaming callers.
    response_id = response_id or f"chatcmpl-{uuid.uuid4().hex[:8]}"
    sse_encoder = _ChatSSEChunkEncoder(response_id, request.model)

    def _sse_delta_event(
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        logprobs: Optional[ChoiceLogprobs] = None,
    ) -> str:
        if logprobs is None:
            if content is not None:
                return sse_encoder.content(content)
            if reasoning_content is not None:
                return sse_encoder.reasoning(reasoning_content)
        chunk = ChatCompletionChunk(
            id=response_id,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(
                        content=content,
                        reasoning_content=reasoning_content,
                    ),
                    logprobs=logprobs,
                    finish_reason=None,
                )
            ],
        )
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    # First chunk with role
    first_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(role="assistant"),
            )
        ],
    )
    yield f"data: {first_chunk.model_dump_json(exclude_none=True)}\n\n"

    # Stream content token-by-token. When tools are present, a
    # ToolCallStreamFilter suppresses known tool-call control markup so
    # clients do not see raw envelopes/tags in assistant content deltas.
    streamed_tool_calls = []
    stream_tool_sequence_safe = True
    qwen_tool_envelope_streaming_capable = bool(
        has_tools
        and _registered_tool_names(kwargs.get("tools"))
        and _chat_can_stream_qwen_tool_envelopes(engine)
    )
    stream_completed_qwen_tools = qwen_tool_envelope_streaming_capable
    tool_filter, thinking_filter, stream_content = _create_stream_tool_filters(
        engine,
        kwargs.get("tools"),
        capture_ordered_segments=stream_completed_qwen_tools,
    )
    text_state = _StreamTextState(
        thinking_parser=thinking_parser,
        tool_filter=tool_filter,
        thinking_filter=thinking_filter,
        stream_content=stream_content,
    )
    progress_request_id = None
    if request.return_progress:
        # The engine keys the prefill tracker by this id.
        progress_request_id = kwargs.setdefault("_request_id", str(uuid.uuid4()))
    engine_stream = engine.stream_chat(messages=messages, **kwargs)
    if progress_request_id is not None:
        engine_stream = _with_prompt_progress(engine_stream, progress_request_id)
    try:
        async for output in engine_stream:
            if isinstance(output, _PromptProgress):
                progress_chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                role="assistant", content=""
                            ),
                        )
                    ],
                ).model_dump(exclude_none=True)
                progress_chunk["prompt_progress"] = asdict(output)
                yield f"data: {json.dumps(progress_chunk)}\n\n"
                continue
            text_state.observe_output(output)
            if request.logprobs and output.logprobs:
                pending_logprobs.extend(output.logprobs)
            if output.tool_calls:
                # A structured producer is authoritative. Correct engines keep
                # the explicit capability false; this guard also prevents a
                # same-output raw envelope from racing its structured result.
                stream_completed_qwen_tools = False
                stream_tool_sequence_safe = False

            if text_state.stream_content and output.new_text:
                thinking_delta, content_delta = text_state.thinking_parser.feed(
                    output.new_text
                )

                # Emit reasoning_content delta
                if thinking_delta:
                    if text_state.thinking_filter:
                        thinking_delta = text_state.thinking_filter.feed(thinking_delta)
                        # Thinking-channel calls are terminal fallback only:
                        # content-channel calls take precedence, so they cannot
                        # be streamed safely before the turn finishes.
                        text_state.thinking_filter.take_completed_envelopes()
                    if thinking_delta:
                        accumulated_reasoning += thinking_delta
                        event = _sse_delta_event(
                            reasoning_content=thinking_delta,
                            logprobs=take_logprobs(),
                        )
                        mark_visible_delta()
                        yield event

                # Emit content delta -- filter out tool-call markup when
                # tools are present so clients see clean streamed text.
                if content_delta:
                    ordered_segments: list[ToolCallStreamSegment] = []
                    if text_state.tool_filter:
                        content_delta = text_state.tool_filter.feed(content_delta)
                        if stream_completed_qwen_tools:
                            ordered_segments = (
                                text_state.tool_filter.take_ordered_segments()
                            )
                            # The legacy completed queue shares the same string
                            # objects; drain it so ordered capture adds no
                            # retained duplicate state.
                            text_state.tool_filter.take_completed_envelopes()
                            if text_state.tool_filter.completed_envelope_overflowed:
                                logger.warning(
                                    "Early qwen tool streaming disabled for this "
                                    "Chat turn: completed-envelope queue exceeded "
                                    "its count or byte bound"
                                )
                                stream_completed_qwen_tools = False
                                stream_tool_sequence_safe = False
                                ordered_segments = [
                                    segment
                                    for segment in ordered_segments
                                    if segment.kind == "content"
                                ]
                        else:
                            text_state.tool_filter.take_ordered_segments()
                            text_state.tool_filter.take_completed_envelopes()
                    if not ordered_segments and content_delta:
                        ordered_segments = [
                            ToolCallStreamSegment("content", content_delta)
                        ]

                    for segment in ordered_segments:
                        if segment.kind == "content":
                            event = _sse_delta_event(
                                content=segment.text,
                                logprobs=take_logprobs(),
                            )
                            mark_visible_delta()
                            yield event
                            continue

                        if segment.kind != "envelope":
                            stream_tool_sequence_safe = False
                            continue
                        _, completed_calls, _ = parse_qwen_tool_calls(
                            segment.text,
                            engine.tokenizer,
                            kwargs.get("tools"),
                            finish_reason="stop",
                        )
                        completed_calls = completed_calls or []
                        completed_keys = [
                            _tool_call_semantic_key(tc) for tc in completed_calls
                        ]
                        if not completed_calls or any(
                            key is None for key in completed_keys
                        ):
                            stream_tool_sequence_safe = False
                            continue
                        if not stream_tool_sequence_safe:
                            continue
                        for tc in completed_calls:
                            index = len(streamed_tool_calls)
                            streamed_tool_calls.append(tc)
                            event = _chat_tool_call_sse_event(
                                response_id, request.model, index, tc
                            )
                            mark_visible_delta()
                            yield event
    except Exception as e:
        for frame in _handle_stream_exception(
            e,
            protocol=StreamProtocol.OPENAI_CHAT,
            context="chat streaming",
            route_group=route_group,
        ):
            yield frame
        return

    finally:
        await _aclose_async_iterator(engine_stream)

    last_output = text_state.last_output

    # Flush remaining buffered content from thinking/tool-call parsers
    if text_state.stream_content:
        flushed_thinking, flushed_content, flushed_tail = text_state.flush()
        if flushed_thinking:
            accumulated_reasoning += flushed_thinking
            mark_visible_delta()
            yield _sse_delta_event(reasoning_content=flushed_thinking)
        for text_part in (flushed_content, flushed_tail):
            if text_part:
                mark_visible_delta()
                yield _sse_delta_event(content=text_part)

    # Parse tool calls from accumulated text
    terminal_tool_calls_authoritative = bool(last_output and last_output.tool_calls)
    terminal = _StreamTerminalPhase(
        *_resolve_stream_terminal_phase(
            engine,
            last_output,
            text_state.accumulated_text,
            kwargs.get("tools"),
            leading_only=leading_only,
            start_in_thinking=start_in_thinking,
            tool_filter=text_state.tool_filter,
            thinking_filter=text_state.thinking_filter,
            streamed_tool_calls=streamed_tool_calls,
        )
    )
    cleaned_text = terminal.cleaned_text
    tool_calls = terminal.tool_calls
    tool_failure = terminal.tool_failure
    cleaned_thinking = terminal.cleaned_thinking
    recovered_thinking = terminal.recovered_thinking
    recovered_content = terminal.recovered_content
    if has_tools and not terminal_tool_calls_authoritative:
        # Process response_format if specified
        if request.response_format and not tool_calls:
            cleaned_text, _, is_valid, error = parse_json_output(
                cleaned_text, request.response_format
            )
            if not is_valid:
                logger.warning(f"JSON validation failed: {error}")

        # Buffered mode: emit thinking and cleaned content now
        if not stream_content:
            if cleaned_thinking:
                mark_visible_delta()
                yield _sse_delta_event(reasoning_content=cleaned_thinking)
            if cleaned_text:
                mark_visible_delta()
                yield _sse_delta_event(content=cleaned_text)
    if not tool_calls and not tool_failure:
        if recovered_thinking:
            accumulated_reasoning += recovered_thinking
            mark_visible_delta()
            yield _sse_delta_event(reasoning_content=recovered_thinking)
        if recovered_content:
            mark_visible_delta()
            yield _sse_delta_event(content=recovered_content)

    # A qwen3_coder raw-envelope stream has no engine-side structured parser,
    # so preserve each already-emitted validated occurrence even if malformed
    # later markup makes terminal extraction partial. Structured engine output
    # is authoritative and, by capability contract, can never race this path.
    if streamed_tool_calls and not terminal_tool_calls_authoritative:
        tool_calls = _merge_streamed_tool_call_prefix(
            streamed_tool_calls,
            tool_calls,
        )

    # Reconcile by canonical JSON semantics plus occurrence—not raw argument
    # formatting or list position. Repeated identical calls remain distinct.
    streamed_by_fingerprint: dict[tuple[str, str], list] = {}
    reconcilable_streamed = (
        [] if terminal_tool_calls_authoritative else streamed_tool_calls
    )
    for streamed in reconcilable_streamed:
        fingerprint = _tool_call_semantic_key(streamed)
        if fingerprint is not None:
            streamed_by_fingerprint.setdefault(fingerprint, []).append(streamed)
    streamed_tool_call_ids: set[str] = set()
    for final in tool_calls or []:
        fingerprint = _tool_call_semantic_key(final)
        if fingerprint is None:
            continue
        candidates = streamed_by_fingerprint.get(fingerprint) or []
        if candidates:
            streamed = candidates.pop(0)
            final.id = streamed.id
            streamed_tool_call_ids.add(streamed.id)

    _restore_gemma_tool_calls(tool_calls, resolved_model or request.model)

    # Emit tool call chunks if found
    if tool_calls:
        for i, tc in enumerate(tool_calls):
            if tc.id in streamed_tool_call_ids:
                continue
            event = _chat_tool_call_sse_event(response_id, request.model, i, tc)
            mark_visible_delta()
            yield event

    if tool_failure:
        get_server_metrics().record_tool_failure("chat")
        yield f"data: {json.dumps(tool_failure)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # Final chunk with finish_reason
    output_finish = last_output.finish_reason if last_output else "stop"
    # A length stop can cut a later call, so it wins over tool_calls.
    finish_reason = (
        "tool_calls" if tool_calls and output_finish != "length" else output_finish
    )
    final_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(),
                logprobs=take_logprobs(),
                finish_reason=finish_reason,
            )
        ],
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"

    # Record metrics and emit usage chunk
    metrics = _record_stream_generation_metrics(
        engine,
        last_output,
        start_time=start_time,
        first_token_time=text_state.first_token_time,
        resolved_model=resolved_model or request.model,
        require_finished=True,
        pass_output=True,
        clamp_ttft=True,
        none_ttft_uses_total=False,
    )
    if metrics is not None:
        (
            total_duration,
            metric_prefill_duration,
            metric_gen_duration,
            model_ttft,
            tokens_per_sec,
        ) = metrics
        visible_ttft = (
            max(0.0, first_visible_time - start_time)
            if first_visible_time is not None
            else None
        )
        speed_text = _format_generation_speed_for_log(
            last_output,
            tokens_per_sec,
            is_diffusion=getattr(engine, "is_diffusion_model", False),
        )
        model_ttft_text = (
            f"{model_ttft:.2f}s" if model_ttft is not None else "unavailable"
        )
        visible_ttft_text = (
            f"{visible_ttft:.2f}s" if visible_ttft is not None else "unavailable"
        )
        logger.info(
            f"Chat completion: model={resolved_model or request.model}, "
            f"{last_output.completion_tokens} tokens in "
            f"{total_duration:.2f}s ({speed_text}), "
            f"prompt: {last_output.prompt_tokens}, finish_reason={finish_reason}, "
            f"max_tokens={kwargs.get('max_tokens')}, "
            f"request_max_tokens={request.max_tokens}, "
            f"stream_model_ttft={model_ttft_text}, "
            f"stream_visible_ttft={visible_ttft_text}"
        )

        # Emit usage chunk if requested
        if request.stream_options and request.stream_options.include_usage:
            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, accumulated_reasoning, last_output.completion_tokens
            )
            usage_chunk = ChatCompletionChunk(
                id=response_id,
                model=request.model,
                choices=[],
                usage=_build_usage_model(
                    last_output.prompt_tokens,
                    last_output.completion_tokens,
                    last_output.cached_tokens,
                    model_load_duration=model_load_duration,
                    total_duration=total_duration,
                    ttft=model_ttft,
                    prefill_duration=metric_prefill_duration,
                    generation_duration=metric_gen_duration,
                    reasoning_tokens=reasoning_token_count,
                    visible_ttft=visible_ttft,
                ),
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

    yield "data: [DONE]\n\n"


# =============================================================================
# Anthropic Messages API
# =============================================================================


async def stream_anthropic_messages(
    engine: BaseEngine,
    messages: list,
    request: AnthropicMessagesRequest,
    resolved_model: Optional[str] = None,
    *,
    route_group: str = "messages",
    anthropic_state: _AnthropicStreamState | None = None,
    estimated_input_tokens: int | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """
    Stream Anthropic Messages API response.

    For Harmony models (gpt-oss), separates analysis and final channels:
    - index=0: analysis channel (<think>...</think>) - displayed as thinking
    - index=1: final channel (response text) - displayed as message

    For other models:
    - index=0: all text

    Emits events in Anthropic SSE format:
    1. message_start - Initial message
    2. content_block_start - Start block(s)
    3. content_block_delta - Text chunks
    4. content_block_stop - End block(s)
    5. (tool blocks if present)
    6. message_delta - Final stop_reason and usage
    7. message_stop - End marker
    """
    start_time = time.perf_counter()

    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    engine_stream = None
    stream_state = (
        anthropic_state if anthropic_state is not None else _AnthropicStreamState()
    )

    try:
        # Track content blocks with thinking separation. Some templates open the
        # thinking block in the prompt itself, so the generated text starts with
        # reasoning body and only later emits </think>.
        thinking_parser, leading_only, start_in_thinking = _init_stream_thinking_parser(
            engine, messages, kwargs
        )

        # Filter tool-call markup from streamed content when tools are present.
        tool_filter, thinking_filter, stream_content = _create_stream_tool_filters(
            engine, kwargs.get("tools")
        )
        text_state = _StreamTextState(
            thinking_parser=thinking_parser,
            tool_filter=tool_filter,
            thinking_filter=thinking_filter,
            stream_content=stream_content,
        )

        # Does the client opt into Anthropic's cache_control accounting?
        # When yes, message_start.input_tokens reports the post-partition value
        # (0 here, since we approximate the whole prompt as belonging to the
        # cache_control region — the final message_delta refines with the real
        # cache hit count). When no, input_tokens carries the full prompt count.
        uses_cache_control = request_has_cache_control(request)

        # Calculate input tokens before streaming starts
        # This is needed for message_start event
        message_start_input_tokens = 0
        if not uses_cache_control:
            if estimated_input_tokens is not None:
                message_start_input_tokens = estimated_input_tokens
            else:
                try:
                    prepared = kwargs.get("_prepared_prompt")
                    if prepared is not None:
                        message_start_input_tokens = len(prepared[1])
                    elif hasattr(engine, "tokenizer") and engine.tokenizer is not None:

                        def _estimate_tokens() -> int:
                            # Build the prompt using chat template
                            template_kwargs = {
                                "tokenize": False,
                                "add_generation_prompt": True,
                            }
                            if tools := kwargs.get("tools") or kwargs.get(
                                "uncallable_tools"
                            ):
                                template_kwargs["tools"] = tools
                            if kwargs.get("chat_template_kwargs"):
                                from .model_settings import (
                                    sanitize_chat_template_kwargs,
                                )

                                template_kwargs.update(
                                    sanitize_chat_template_kwargs(
                                        kwargs["chat_template_kwargs"]
                                    )
                                )
                            prompt = engine.tokenizer.apply_chat_template(
                                messages, **template_kwargs
                            )
                            # Tokenize to count
                            tokens = engine.tokenizer.encode(prompt)
                            return len(tokens)

                        message_start_input_tokens = await asyncio.to_thread(
                            _estimate_tokens
                        )
                except Exception as e:
                    logger.debug(f"Could not estimate input tokens: {e}")

        # 1. Send message_start with estimated input tokens
        yield create_message_start_event(
            message_id=message_id,
            model=request.model,
            input_tokens=message_start_input_tokens,
        )

        def _emit_thinking_events(text: str):
            if not text:
                return ()
            events = []
            if stream_state.open_block_type == "text":
                events.append(
                    create_content_block_stop_event(index=stream_state.block_index)
                )
                stream_state.close_block(advance=True)
            if stream_state.open_block_type != "thinking":
                events.append(
                    create_content_block_start_event(
                        index=stream_state.block_index, block_type="thinking"
                    )
                )
                stream_state.open_block("thinking")
            events.append(
                create_thinking_delta_event(
                    index=stream_state.block_index, thinking=text
                )
            )
            return events

        def _emit_text_events(text: str, *, skip_leading_ws: bool = False):
            if not text:
                return ()
            if (
                skip_leading_ws
                and stream_state.open_block_type != "text"
                and kwargs.get("tools")
                and not text.strip()
            ):
                return ()
            events = []
            if stream_state.open_block_type == "thinking":
                events.append(
                    create_content_block_stop_event(index=stream_state.block_index)
                )
                stream_state.close_block(advance=True)
            if stream_state.open_block_type != "text":
                events.append(
                    create_content_block_start_event(
                        index=stream_state.block_index, block_type="text"
                    )
                )
                stream_state.open_block("text")
            events.append(
                create_text_delta_event(index=stream_state.block_index, text=text)
            )
            return events

        # 3. Stream content with thinking/content separation
        engine_stream = engine.stream_chat(messages=messages, **kwargs)
        try:
            async for output in engine_stream:
                text_state.observe_output(output)

                if text_state.stream_content and output.new_text:
                    thinking_delta, content_delta = text_state.thinking_parser.feed(
                        output.new_text
                    )

                    if thinking_delta:
                        if text_state.thinking_filter:
                            thinking_delta = text_state.thinking_filter.feed(
                                thinking_delta
                            )
                        for ev in _emit_thinking_events(thinking_delta):
                            yield ev

                    if content_delta:
                        if text_state.tool_filter:
                            content_delta = text_state.tool_filter.feed(content_delta)
                        for ev in _emit_text_events(
                            content_delta, skip_leading_ws=True
                        ):
                            yield ev

                if output.finished and output.finish_reason != "error":
                    break
        finally:
            await _aclose_async_iterator(engine_stream)
            engine_stream = None

        last_output = text_state.last_output

        # Flush remaining buffered content from thinking parser
        if text_state.stream_content:
            flushed_thinking, flushed_content, flushed_tail = text_state.flush()
            for ev in _emit_thinking_events(flushed_thinking):
                yield ev
            for ev in _emit_text_events(flushed_content):
                yield ev
            for ev in _emit_text_events(flushed_tail, skip_leading_ws=True):
                yield ev

        # 5. Handle tool calls (moved before block-closing so empty-text-block
        # emission can skip when tool_use blocks will follow).
        # For Harmony models, use tool_calls from output (parsed by HarmonyStreamingParser)
        # For other models, parse from accumulated text
        terminal = _StreamTerminalPhase(
            *_resolve_stream_terminal_phase(
                engine,
                last_output,
                text_state.accumulated_text,
                kwargs.get("tools"),
                leading_only=leading_only,
                start_in_thinking=start_in_thinking,
                tool_filter=text_state.tool_filter,
                thinking_filter=text_state.thinking_filter,
            )
        )
        tool_calls = terminal.tool_calls
        tool_failure = terminal.tool_failure
        if not text_state.stream_content:
            for ev in _emit_thinking_events(terminal.cleaned_thinking):
                yield ev
            for ev in _emit_text_events(terminal.cleaned_text, skip_leading_ws=True):
                yield ev
        if not tool_calls and not tool_failure:
            for ev in _emit_thinking_events(terminal.recovered_thinking):
                yield ev
            for ev in _emit_text_events(terminal.recovered_content):
                yield ev

        # 4. Close any open thinking or text block before handling tool
        # failures, fallback empty text blocks, or tool_use blocks.
        closed_event = stream_state.close_open_block_event(advance=True)
        if closed_event is not None:
            yield closed_event

        if tool_failure:
            get_server_metrics().record_tool_failure("messages")
            error = tool_failure["error"]
            yield create_error_event("api_error", error["message"])
            return

        if stream_state.block_index == 0 and not tool_calls:
            # No content AND no tool_calls — emit an empty text block so the
            # message is well-formed. When tool_calls will follow, skip this —
            # the tool_use blocks carry the semantic content, and an empty
            # preceding text block confuses SDK clients that treat content[0]
            # as authoritative.
            yield create_content_block_start_event(
                index=stream_state.block_index, block_type="text"
            )
            yield create_content_block_stop_event(index=stream_state.block_index)
            stream_state.block_index += 1

        _restore_gemma_tool_calls(tool_calls, resolved_model or request.model)

        # Emit tool_use blocks if present
        if tool_calls:
            for i, tc in enumerate(tool_calls, start=stream_state.block_index):
                # Start tool_use block
                yield create_content_block_start_event(
                    index=i,
                    block_type="tool_use",
                    id=tc.id,
                    name=tc.function.name,
                )
                # Send input as delta
                yield create_input_json_delta_event(
                    index=i, partial_json=tc.function.arguments
                )
                # Close tool block
                yield create_content_block_stop_event(index=i)
            stream_state.block_index += len(tool_calls)

        # 6. Send message_delta with stop_reason and actual token counts
        final_finish_reason = last_output.finish_reason if last_output else "stop"
        matched_stop_sequence = (
            getattr(last_output, "matched_stop_sequence", None) if last_output else None
        )
        stop_reason = map_finish_reason_to_stop_reason(
            final_finish_reason,
            bool(tool_calls),
            stop_sequence=matched_stop_sequence,
        )
        emitted_stop_sequence = (
            matched_stop_sequence
            if stop_reason == "stop_sequence" and matched_stop_sequence
            else None
        )
        # Use actual token counts from the last output
        actual_input_tokens = last_output.prompt_tokens if last_output else 0
        actual_output_tokens = last_output.completion_tokens if last_output else 0
        actual_cached_tokens = last_output.cached_tokens if last_output else 0
        yield create_message_delta_event(
            stop_reason=stop_reason,
            output_tokens=actual_output_tokens,
            stop_sequence=emitted_stop_sequence,
            input_tokens=actual_input_tokens,
            cached_tokens=actual_cached_tokens,
            request_uses_cache_control=uses_cache_control,
        )

        # Record metrics
        serving_model = resolved_model or request.model
        metrics = _record_stream_generation_metrics(
            engine,
            last_output,
            start_time=start_time,
            first_token_time=text_state.first_token_time,
            resolved_model=serving_model,
            require_finished=False,
            pass_output=False,
            clamp_ttft=False,
            none_ttft_uses_total=True,
        )
        if metrics is not None:
            total_duration, _, _, _, tokens_per_sec = metrics
            logger.info(
                f"Anthropic message: model={serving_model}, "
                f"{last_output.completion_tokens} tokens in {total_duration:.2f}s "
                f"({tokens_per_sec:.1f} tok/s)"
            )

        # 7. Send message_stop
        yield create_message_stop_event()
    except Exception as e:
        for frame in _handle_stream_exception(
            e,
            protocol=StreamProtocol.ANTHROPIC,
            context="Anthropic streaming",
            route_group=route_group,
            anthropic_state=stream_state,
        ):
            yield frame
        return
    finally:
        if engine_stream is not None:
            await _aclose_async_iterator(engine_stream)


# Fits the first classifier stage in Claude Code's 60 s deadline at about
# 10 tok/s. Reasoning models that skip thinking often break the verdict format.
_AUTO_MODE_CLASSIFIER_THINKING_BUDGET = 256


@dataclass
class _AnthropicPrompt:
    messages: list[dict]
    tools: list[dict] | None
    chat_template_kwargs: dict
    is_partial: bool
    native_reasoning: bool
    thinking_budget: int | None
    model_settings: object | None
    tool_choice_policy: ToolChoicePolicy = field(default_factory=ToolChoicePolicy)
    reasoning_parser: str | None = None


async def _prepare_anthropic_prompt(
    request: AnthropicMessagesRequest,
    engine: BaseEngine,
    resolved_model: str | None,
) -> _AnthropicPrompt:
    """Build the messages, tools and template kwargs /v1/messages renders.

    /v1/messages/count_tokens calls this too, so the count is taken on the
    prompt generation would see.
    """
    max_tool_result_tokens = None
    ms = get_model_settings_for_request(request.model)
    if ms:
        max_tool_result_tokens = ms.max_tool_result_tokens
    forced_keys = forced_ct_keys(ms)
    _entry = get_engine_pool().get_entry(resolved_model)

    resolved_thinking = resolve_thinking_intent_and_budget(request, ms)
    merged_ct_kwargs = resolved_thinking.chat_template_kwargs
    thinking_budget = resolved_thinking.thinking_budget
    if (
        getattr(request.thinking, "type", None) == "adaptive"
        and "enable_thinking" not in forced_keys
        and "thinking_mode" not in forced_keys
        and getattr(_entry, "config_model_type", None)
        in _lazy_import("MINIMAX_M3_MODEL_TYPES")
    ):
        merged_ct_kwargs.setdefault("thinking_mode", "adaptive")

    logger.debug(
        f"Tool result truncation config: max_tokens={max_tool_result_tokens}, "
        f"has_tokenizer={engine.tokenizer is not None}"
    )

    # Convert Anthropic format to internal format
    # Harmony models need special handling to preserve tool format
    is_vlm = _engine_accepts_images(engine)
    native_reasoning = _resolve_native_reasoning(resolved_model, engine, entry=_entry)
    if engine.model_type == "gpt_oss":
        messages = convert_anthropic_to_internal_harmony(
            request,
            max_tool_result_tokens,
            engine.tokenizer,
            consolidate_system_messages=False,
        )
        messages = _drop_void_assistant_messages(messages)
    else:
        messages = convert_anthropic_to_internal(
            request,
            max_tool_result_tokens,
            engine.tokenizer,
            preserve_images=is_vlm,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )

        # Apply model-specific message extraction (e.g. Gemma 4 converts
        # role=tool messages into tool_responses on assistant turns).
        extracted = _apply_message_extractor(engine, messages, max_tool_result_tokens)
        if extracted is not None:
            messages = extracted

    # Detect and strip partial mode at the API boundary — exactly once.
    is_partial = detect_and_strip_partial(messages)

    _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)

    # Merge MCP tools with user-provided Anthropic tools unless
    # tool_choice is {"type": "none"}, same as /v1/chat/completions.
    tool_choice_policy = parse_tool_choice(request.tool_choice, api="anthropic")
    user_internal = (
        None
        if tool_choice_policy.tools_disabled
        and not _keeps_uncallable_tools(engine, request.tools)
        else convert_anthropic_tools_to_internal(request.tools)
    )
    internal_tools = _resolve_tools_for_template(
        engine,
        user_internal,
        tool_choice_policy=tool_choice_policy,
        resolved_model=resolved_model,
        convert_user_tools=False,
        use_all_tools_openai=True,
    )

    await _ensure_tokenizer_for_system_probe(engine, messages)
    messages = prepare_system_messages_for_template(
        messages,
        engine.tokenizer,
        tools=internal_tools,
        chat_template_kwargs=merged_ct_kwargs or None,
        is_partial=is_partial,
        unsupported_mid_system_policy=_unsupported_mid_system_policy(),
    )
    return _AnthropicPrompt(
        messages=messages,
        tools=internal_tools,
        chat_template_kwargs=merged_ct_kwargs,
        is_partial=is_partial,
        native_reasoning=native_reasoning,
        thinking_budget=thinking_budget,
        model_settings=ms,
        tool_choice_policy=tool_choice_policy,
        reasoning_parser=ms.reasoning_parser if ms else None,
    )


def _count_anthropic_prompt(
    engine: BaseEngine, prompt: _AnthropicPrompt
) -> tuple[int, tuple[str, list[int]] | None]:
    try:
        return _prepare_chat_prompt_for_request(
            engine,
            prompt.messages,
            prompt.tools,
            chat_template_kwargs=prompt.chat_template_kwargs or None,
            is_partial=prompt.is_partial,
        )
    except Exception as e:
        if _is_chat_template_error(e):
            raise HTTPException(status_code=400, detail=f"Chat template error: {e}")
        raise


@app.post("/v1/messages")
async def create_anthropic_message(
    request: AnthropicMessagesRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """
    Create a message using Anthropic Messages API format.

    This endpoint provides compatibility with Anthropic's Messages API,
    allowing clients that use Anthropic SDK to work with oMLX.

    Example request:
    ```json
    {
        "model": "claude-3-sonnet",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ]
    }
    ```

    Streaming is supported with `stream: true`.
    """
    _reject_lone_surrogates(request)
    logger.debug(
        f"Anthropic Messages request: model={request.model}, "
        f"messages={len(request.messages)}, stream={request.stream}, "
        f"max_tokens={request.max_tokens}"
    )

    web_search_response = await maybe_handle_anthropic_web_search(
        request, _server_state.global_settings
    )
    if web_search_response is not None:
        return web_search_response

    _require_not_quantizing()

    lease = _LLMEngineLease(http_request=http_request)
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        # Use the exact model selected by the pool, including fallback.
        resolved_model = _serving_model_id(lease, request.model)
        await _apply_request_residency(
            resolved_model, request.resolved_residency_seconds()
        )

        prompt = await _prepare_anthropic_prompt(request, engine, resolved_model)
        messages = prompt.messages
        internal_tools = prompt.tools
        merged_ct_kwargs = prompt.chat_template_kwargs
        ms = prompt.model_settings
        compiled_grammar = None
        response_format_warning = None
        reasoning_parser = prompt.reasoning_parser
        if prompt.tool_choice_policy.is_forced:
            (
                messages,
                compiled_grammar,
                _native_rf,
                response_format_warning,
                reasoning_parser,
            ) = await _prepare_structured_output(
                engine,
                messages,
                merged_ct_kwargs=merged_ct_kwargs,
                reasoning_parser=reasoning_parser,
                tools=internal_tools,
                tool_choice_policy=prompt.tool_choice_policy,
            )
            if response_format_warning is not None:
                messages = prepare_system_messages_for_template(
                    messages,
                    engine.tokenizer,
                    tools=internal_tools,
                    chat_template_kwargs=merged_ct_kwargs or None,
                    is_partial=prompt.is_partial,
                    unsupported_mid_system_policy=_unsupported_mid_system_policy(),
                )
                prompt.messages = messages

        # Validate context window before sending to model
        num_prompt_tokens, prepared_prompt = await _prepare_prompt_off_loop(
            engine, _count_anthropic_prompt, prompt
        )
        validate_context_window(num_prompt_tokens, request.model)

        thinking_budget = prompt.thinking_budget
        if is_auto_mode_classifier_request(request):
            # Claude Code sends no thinking field here for non-Claude model
            # names. Bound reasoning to its deadline, but do not turn it on.
            thinking_budget = _AUTO_MODE_CLASSIFIER_THINKING_BUDGET

        uncallable_tools = None
        if internal_tools and getattr(request.tool_choice, "type", None) == "none":
            uncallable_tools = internal_tools
            internal_tools = None

        # Pre-flight prefill memory guard -- must precede any StreamingResponse
        # return so PrefillMemoryExceededError can be mapped to HTTP 400.
        prepared = await _prepare_chat_generation_request(
            request,
            engine,
            lease,
            messages,
            http_request,
            resolved_model=resolved_model,
            req_max_tokens=request.max_tokens,
            thinking_budget=thinking_budget,
            model_settings=ms,
            native_reasoning=prompt.native_reasoning,
            prepared_prompt=prepared_prompt,
            compiled_grammar=compiled_grammar,
            reasoning_parser=reasoning_parser,
            tools=internal_tools,
            uncallable_tools=uncallable_tools,
            chat_template_kwargs=merged_ct_kwargs,
            is_partial=prompt.is_partial,
            stop=request.stop_sequences,
        )
        chat_kwargs = prepared.chat_kwargs
        inference_request_id = prepared.inference_request_id

        if request.stream:
            anthropic_state = _AnthropicStreamState()
            return await _streaming_sse_response(
                stream_anthropic_messages(
                    engine,
                    messages,
                    request,
                    resolved_model=resolved_model,
                    route_group=_route_group_for_request(
                        http_request, default="messages"
                    ),
                    anthropic_state=anthropic_state,
                    estimated_input_tokens=num_prompt_tokens,
                    **chat_kwargs,
                ),
                http_request,
                engine,
                lease,
                inference_request_id,
                keepalive_chunk=_resolve_keepalive("anthropic"),
                protocol=StreamProtocol.ANTHROPIC,
                anthropic_state=anthropic_state,
                response_format_warning=response_format_warning,
            )

        # Non-streaming response with keepalive during prefill
        async def _build_anthropic_message():
            result = await _run_nonstream_chat_and_extract(
                engine,
                lease,
                messages,
                chat_kwargs,
                resolved_model=resolved_model,
                tools=internal_tools,
                route_group="messages",
            )
            output = result.output
            cleaned_text = result.cleaned_text
            tool_calls = result.tool_calls
            cleaned_thinking = result.cleaned_thinking
            logger.info(
                f"Anthropic message: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {result.elapsed:.2f}s "
                f"({result.speed_text})"
            )

            response = convert_internal_to_anthropic_response(
                text=cleaned_text.strip() if cleaned_text else "",
                model=request.model,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                tool_calls=tool_calls,
                thinking=cleaned_thinking if cleaned_thinking else None,
                cached_tokens=output.cached_tokens,
                request_uses_cache_control=request_has_cache_control(request),
                stop_sequence=getattr(output, "matched_stop_sequence", None),
            )

            return response.model_dump_json()

        json_headers = {_REQUEST_ID_HEADER: inference_request_id}
        if response_format_warning:
            json_headers["Warning"] = response_format_warning
        return await _json_response_or_keepalive(
            http_request,
            _build_anthropic_message(),
            lease=lease,
            headers=json_headers,
            protocol=StreamProtocol.ANTHROPIC,
        )

    except BaseException:
        await lease.release()
        raise


@app.post("/v1/messages/count_tokens")
async def count_anthropic_tokens(
    request: TokenCountRequest,
    _: InferenceApiKeyDep,
):
    """
    Count tokens in a message request.

    Uses the loaded model's tokenizer to accurately count tokens
    including system prompt, messages, and tools.

    This is compatible with Anthropic's token counting API.
    """
    _reject_lone_surrogates(request)
    _require_not_quantizing()

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        await _raise_if_llm_lease_abort_requested(lease)

        resolved_model = _serving_model_id(lease, request.model)

        # Count through the /v1/messages prompt path so tools, thinking and
        # model-settings template kwargs render the way generation sees them.
        temp_request = AnthropicMessagesRequest(
            model=request.model,
            max_tokens=1,  # Dummy value, not used for token counting
            messages=request.messages,
            system=request.system,
            tools=request.tools,
            tool_choice=request.tool_choice,
            thinking=request.thinking,
            output_config=request.output_config,
            chat_template_kwargs=request.chat_template_kwargs,
        )
        prompt = await _prepare_anthropic_prompt(temp_request, engine, resolved_model)
        input_tokens, _ = await _prepare_prompt_off_loop(
            engine, _count_anthropic_prompt, prompt
        )
        logger.debug(
            f"Token count: {input_tokens} tokens for {len(prompt.messages)} messages"
        )

        return TokenCountResponse(input_tokens=input_tokens)

    finally:
        await lease.release()


# =============================================================================
# Tokenizer API (/tokenize, /detokenize) - vLLM-compatible extension
# =============================================================================

# Content parts that need media or file preprocessing before templating.
_TOKENIZE_UNSUPPORTED_PART_TYPES = frozenset(
    {
        "image_url",
        "input_image",
        "image",
        "video_url",
        "input_video",
        "video",
        "input_audio",
        "audio",
        "file",
        "input_file",
    }
)


def _reject_tokenize_media_parts(messages: list) -> None:
    for i, msg in enumerate(messages):
        if not isinstance(msg.content, list):
            continue
        for part in msg.content:
            part_type = (
                part.get("type")
                if isinstance(part, dict)
                else getattr(part, "type", None)
            )
            if part_type in _TOKENIZE_UNSUPPORTED_PART_TYPES:
                raise InvalidRequestError(
                    f"Content part type '{part_type}' is not supported by "
                    "/tokenize; only text content can be tokenized.",
                    field=f"messages[{i}].content",
                )


def _token_strings(tokenizer, token_ids: list[int]) -> list[str]:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(convert):
        return [str(token) for token in convert(token_ids)]
    return [tokenizer.decode([token_id]) for token_id in token_ids]


def _embedding_tokenizer(engine: EmbeddingEngine, model: str | None):
    # mlx-embeddings returns either a tokenizer or a processor that holds one.
    # count_tokens() falls back to a whitespace estimate; /tokenize must not.
    processor = engine.processor
    # TokenizerWrapper forwards attributes but not len().
    if type(processor).__name__ == "TokenizerWrapper":
        processor = processor._tokenizer
    for candidate in (processor, getattr(processor, "tokenizer", None)):
        if callable(getattr(candidate, "encode", None)) and callable(
            getattr(candidate, "decode", None)
        ):
            return candidate
    raise InvalidRequestError(
        f"Model '{model}' does not expose a tokenizer with encode/decode, "
        "so it cannot be tokenized.",
        field="model",
    )


def _encode_prompt(tokenizer, request) -> tuple[list[int], list[str] | None]:
    token_ids = list(
        tokenizer.encode(request.prompt, add_special_tokens=request.add_special_tokens)
    )
    if not request.return_token_strs:
        return token_ids, None
    return token_ids, _token_strings(tokenizer, token_ids)


def _decode_token_ids(tokenizer, token_ids: list[int], vocab_size: int) -> str:
    for i, token_id in enumerate(token_ids):
        if token_id >= vocab_size:
            raise InvalidRequestError(
                f"Token id {token_id} is out of vocabulary (size {vocab_size}).",
                field=f"tokens[{i}]",
            )
    return tokenizer.decode(token_ids)


async def _tokenize_chat_messages(
    request: TokenizeChatRequest,
    engine: BaseEngine,
    resolved_model: str | None,
) -> list[int]:
    chat_request = ChatCompletionRequest(
        model=request.model or resolved_model,
        messages=request.messages,
        tools=request.tools,
        chat_template_kwargs=request.chat_template_kwargs,
    )
    ms = get_model_settings_for_request(chat_request.model)
    max_tool_result_tokens = ms.max_tool_result_tokens if ms else None
    merged_ct_kwargs, _ = _merge_chat_template_kwargs(chat_request, ms)
    chat_messages = _extract_chat_messages(
        chat_request, engine, resolved_model, max_tool_result_tokens
    )
    is_partial = chat_messages.is_partial or request.continue_final_message
    tools_for_template = _resolve_template_tools(chat_request, engine, resolved_model)
    _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)
    await _ensure_tokenizer_for_system_probe(engine, chat_messages.messages)
    messages = prepare_system_messages_for_template(
        chat_messages.messages,
        engine.tokenizer,
        tools=tools_for_template,
        chat_template_kwargs=merged_ct_kwargs or None,
        is_partial=is_partial,
        unsupported_mid_system_policy=_unsupported_mid_system_policy(),
    )
    add_generation_prompt = (
        None if is_partial or request.add_generation_prompt else False
    )
    try:
        return await engine.tokenize_chat(
            messages,
            tools_for_template,
            chat_template_kwargs=merged_ct_kwargs or None,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
            add_special_tokens=request.add_special_tokens,
        )
    except NotImplementedError as e:
        raise InvalidRequestError(
            "Tokenization is not supported for this model.", field="model"
        ) from e
    except Exception as e:
        if _is_chat_template_error(e):
            raise HTTPException(
                status_code=400, detail=f"Chat template error: {e}"
            ) from e
        raise


@app.post("/tokenize", response_model=TokenizeResponse)
@app.post("/v1/tokenize", response_model=TokenizeResponse)
async def tokenize(
    request: TokenizeRequest,
    _: InferenceApiKeyDep,
) -> TokenizeResponse:
    """Tokenize a prompt or chat messages (vLLM-compatible).

    A ``prompt`` is encoded like /v1/completions. ``messages`` go through the
    /v1/chat/completions preparation and the engine's own prompt rendering, so
    the IDs are the ones generation would see. The context window is not
    enforced; ``max_model_len`` reports it instead.

    Embedding models accept only ``prompt``, encoded with their tokenizer;
    ``max_model_len`` is the per-input limit /v1/embeddings truncates at.
    """
    _reject_lone_surrogates(request)
    if isinstance(request, TokenizeChatRequest):
        if request.chat_template is not None:
            raise InvalidRequestError(
                "Per-request chat_template is not supported; the model's chat "
                "template is always used.",
                field="chat_template",
            )
        _reject_tokenize_media_parts(request.messages)
    _require_not_quantizing()

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(
            request.model, lease=lease, allow_embedding=True
        )
        await _raise_if_llm_lease_abort_requested(lease)
        resolved_model = _serving_model_id(lease, request.model)
        if isinstance(engine, EmbeddingEngine):
            if isinstance(request, TokenizeChatRequest):
                raise InvalidRequestError(
                    "Embedding models have no chat template; tokenize a "
                    "'prompt' instead of 'messages'.",
                    field="messages",
                )
            tokenizer = _embedding_tokenizer(engine, request.model or resolved_model)
            token_ids, token_strs = await engine.run_tokenizer(
                lambda: _encode_prompt(tokenizer, request)
            )
            max_model_len = engine.max_input_tokens(
                get_embedding_max_length(request.model or resolved_model)
            )
        else:
            tokenizer = engine.tokenizer
            if isinstance(request, TokenizeChatRequest):
                token_ids = await _tokenize_chat_messages(
                    request, engine, resolved_model
                )
                token_strs = (
                    _token_strings(tokenizer, token_ids)
                    if request.return_token_strs
                    else None
                )
            else:
                token_ids, token_strs = _encode_prompt(tokenizer, request)
            max_model_len = get_max_context_window(request.model or resolved_model)
        return TokenizeResponse(
            count=len(token_ids),
            max_model_len=max_model_len,
            tokens=token_ids,
            token_strs=token_strs,
        )
    finally:
        await lease.release()


@app.post("/detokenize", response_model=DetokenizeResponse)
@app.post("/v1/detokenize", response_model=DetokenizeResponse)
async def detokenize(
    request: DetokenizeRequest,
    _: InferenceApiKeyDep,
) -> DetokenizeResponse:
    """Decode token IDs to text, keeping special tokens (vLLM-compatible)."""
    _require_not_quantizing()

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(
            request.model, lease=lease, allow_embedding=True
        )
        await _raise_if_llm_lease_abort_requested(lease)
        if isinstance(engine, EmbeddingEngine):
            tokenizer = _embedding_tokenizer(
                engine, request.model or _serving_model_id(lease, request.model)
            )
            prompt = await engine.run_tokenizer(
                lambda: _decode_token_ids(tokenizer, request.tokens, len(tokenizer))
            )
        else:
            tokenizer = engine.tokenizer
            prompt = _decode_token_ids(tokenizer, request.tokens, len(tokenizer))
        return DetokenizeResponse(prompt=prompt)
    finally:
        await lease.release()


# =============================================================================
# Responses API (/v1/responses) — OpenAI Codex compatibility
# =============================================================================


def _should_store_response(store_flag: Optional[bool]) -> bool:
    """OpenAI Responses defaults to storing responses unless explicitly disabled."""
    return store_flag is not False


def _resolve_previous_response_messages(previous_response_id: str) -> list[dict]:
    """Resolve a previous_response_id chain into chat messages."""
    try:
        return _server_state.responses_store.resolve_chain_messages(
            previous_response_id
        )
    except ResponseStateNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                "Response state not found for previous_response_id. "
                "It may have been deleted, evicted, or lost after restart."
            ),
        ) from exc
    except ResponseStateCorruptError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                "Stored response state is incomplete or corrupted for "
                "previous_response_id."
            ),
        ) from exc


def _prepare_response_store_record(
    public_response: dict[str, Any],
    input_messages: list[dict[str, Any]],
) -> dict[str, Any]:
    output_messages = normalize_response_output_to_messages(
        public_response.get("output", [])
    )
    return build_response_store_record(
        public_response,
        input_messages=input_messages,
        output_messages=output_messages,
    )


async def _store_response_state_async(
    public_response: dict[str, Any],
    input_messages: list[dict[str, Any]],
) -> None:
    record = _prepare_response_store_record(public_response, input_messages)
    await _server_state.responses_store.aput(
        public_response["id"], record, copy_record=False
    )


@app.post("/v1/responses")
async def create_response(
    request: ResponsesRequest,
    http_request: FastAPIRequest,
    _: InferenceApiKeyDep,
):
    """Create a response (OpenAI Responses API)."""
    _reject_lone_surrogates(request)
    _require_not_quantizing()

    logger.debug(
        f"Responses API request: model={request.model}, stream={request.stream}"
    )

    load_start = time.perf_counter()
    lease = _LLMEngineLease(http_request=http_request)
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        _reject_unsupported_fields(request, engine)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        resolved_model = _serving_model_id(lease, request.model)
        await _apply_request_residency(
            resolved_model, request.resolved_residency_seconds()
        )

        # Images in function_call_output lists survive only for engines that
        # can extract them; text engines get a placeholder instead so base64
        # payloads never reach the prompt (#2989).
        preserve_tool_images = _engine_accepts_images(engine)
        should_store = _should_store_response(request.store)

        converted_input_messages = convert_responses_input_to_messages(
            request.input,
            consolidate_system_messages=False,
            preserve_images=preserve_tool_images,
        )
        current_input_messages = (
            copy.deepcopy(converted_input_messages) if should_store else []
        )

        # Build previous context from previous_response_id
        previous_messages = None
        if request.previous_response_id:
            previous_messages = _resolve_previous_response_messages(
                request.previous_response_id
            )

        messages: list[dict[str, Any]] = []
        if request.instructions:
            messages.append({"role": "system", "content": request.instructions})
        if previous_messages:
            messages.extend(previous_messages)
        messages.extend(converted_input_messages)
        message_extractor = getattr(engine, "message_extractor", None)
        if message_extractor is not None:
            from .adapter.gemma4 import (
                blank_tool_call_whitespace,
                extract_gemma4_messages,
            )

            if message_extractor is extract_gemma4_messages:
                for msg in messages:
                    blank_tool_call_whitespace(msg)

        # Convert tools: flat → nested. namespace_aliases maps each expanded
        # namespace member's wire name back for the return path.
        namespace_aliases: dict = {}
        openai_tools = convert_responses_tools(request.tools, namespace_aliases)
        is_diffusion = getattr(engine, "is_diffusion_model", False)
        tools_disabled = request.tool_choice == "none" or (
            is_diffusion and not getattr(engine, "supports_tool_calling", False)
        )
        adds_tools_in_place = (
            type(engine)
            in (_lazy_import("BatchedEngine"), _lazy_import("VLMBatchedEngine"))
            and not is_diffusion
            and not tools_disabled
        )
        if _server_state.mcp_manager and not tools_disabled and mcp_tools_exposed():
            openai_tools = _server_state.mcp_manager.get_merged_tools(openai_tools)
        messages, openai_tools, callable_tools = resolve_additional_tools(
            messages,
            openai_tools,
            namespace_aliases,
            to_template=(
                (
                    lambda tools: _tools_for_template(
                        tools, resolved_model=resolved_model
                    )
                    or []
                )
                if adds_tools_in_place
                else None
            ),
        )
        apply_namespace_tool_aliases(messages, namespace_aliases)

        ms = get_model_settings_for_request(request.model)
        max_tool_result_tokens = ms.max_tool_result_tokens if ms else None
        messages, _ = _normalize_messages_for_engine(
            messages,
            engine,
            resolved_model,
            max_tool_result_tokens,
            strip_gpt_oss_reasoning=True,
        )

        if (
            getattr(engine, "is_diffusion_model", False)
            and not getattr(engine, "supports_tool_calling", False)
            and openai_tools
        ):
            raise InvalidRequestError(
                "Tool calling is not supported for this diffusion model "
                "(no tool parser matched its chat template).",
                field="tools",
            )

        reasoning_parser = ms.reasoning_parser if ms else None
        effort = (
            request.reasoning.get("effort")
            if isinstance(request.reasoning, dict)
            else None
        )
        merged_ct_kwargs, thinking_budget = _merge_chat_template_kwargs(
            request, ms, effort=effort
        )
        _entry = get_engine_pool().get_entry(resolved_model) if resolved_model else None

        tool_choice_policy = parse_tool_choice(
            request.tool_choice,
            api="responses",
            namespace_aliases=namespace_aliases,
        )
        tools_for_template = _resolve_tools_for_template(
            engine,
            openai_tools,
            tool_choice_policy=tool_choice_policy,
            resolved_model=resolved_model,
        )

        # Handle text.format (structured output) and forced tool_choice
        response_format: dict[str, Any] | None = None
        compiled_grammar = None
        response_format_warning = None
        native_response_format = None
        if request.text and request.text.format:
            fmt = request.text.format
            if fmt.type == "json_object":
                response_format = {"type": "json_object"}
            elif fmt.type == "json_schema":
                json_schema_spec = {
                    "name": fmt.name or "response",
                    "schema": fmt.schema_ or {},
                    "strict": fmt.strict or False,
                }
                if fmt.description:
                    json_schema_spec["description"] = fmt.description
                response_format = {
                    "type": "json_schema",
                    "json_schema": json_schema_spec,
                }
        if response_format or tool_choice_policy.is_forced:
            from .api.openai_models import ResponseFormat

            (
                messages,
                compiled_grammar,
                native_response_format,
                response_format_warning,
                reasoning_parser,
            ) = await _prepare_structured_output(
                engine,
                messages,
                response_format=response_format,
                grammar_response_format=(
                    ResponseFormat(**response_format) if response_format else None
                ),
                merged_ct_kwargs=merged_ct_kwargs,
                reasoning_parser=reasoning_parser,
                tools=(
                    tools_for_template
                    if tool_choice_policy.allowed_names is not None
                    else (callable_tools or tools_for_template)
                ),
                tool_choice_policy=tool_choice_policy,
            )

        messages, prepared_prompt = await _prepare_and_validate_prompt(
            engine,
            messages,
            tools_for_template,
            merged_ct_kwargs,
            resolved_model=resolved_model,
            is_partial=False,
            model=request.model,
        )

        uncallable_tools = None
        if tools_for_template and request.tool_choice == "none":
            uncallable_tools = tools_for_template
            tools_for_template = None

        # Pre-flight prefill memory guard -- must precede any StreamingResponse
        # return so PrefillMemoryExceededError can be mapped to HTTP 400.
        prepared = await _prepare_chat_generation_request(
            request,
            engine,
            lease,
            messages,
            http_request,
            resolved_model=resolved_model,
            req_max_tokens=request.max_output_tokens,
            thinking_budget=thinking_budget,
            model_settings=ms,
            native_reasoning=_resolve_native_reasoning(
                resolved_model, engine, entry=_entry
            ),
            prepared_prompt=prepared_prompt,
            compiled_grammar=compiled_grammar,
            reasoning_parser=reasoning_parser,
            native_response_format=native_response_format,
            tools=tools_for_template,
            uncallable_tools=uncallable_tools,
            chat_template_kwargs=merged_ct_kwargs,
            include_seed=True,
        )
        chat_kwargs = prepared.chat_kwargs
        parser_tools = tools_for_template
        if callable_tools:
            parser_tools = _tools_for_template(callable_tools, resolved_model)
            chat_kwargs["parser_tools"] = parser_tools
        temperature = prepared.temperature
        top_p = prepared.top_p
        inference_request_id = prepared.inference_request_id

        if request.stream:
            stream_state = _ResponsesStreamState()
            stream_kwargs = dict(chat_kwargs)
            stream_kwargs["_native_response_format"] = stream_kwargs.pop(
                "response_format", None
            )
            return await _streaming_sse_response(
                stream_responses_api(
                    engine,
                    messages,
                    request,
                    input_messages=current_input_messages,
                    store_response=should_store,
                    model_load_duration=model_load_duration,
                    resolved_model=resolved_model,
                    response_format=response_format,
                    namespace_aliases=namespace_aliases,
                    stream_state=stream_state,
                    route_group=_route_group_for_request(
                        http_request, default="responses"
                    ),
                    **stream_kwargs,
                ),
                http_request,
                engine,
                lease,
                inference_request_id,
                keepalive_chunk=_resolve_keepalive(
                    "openai_responses", responses_state=stream_state
                ),
                protocol=StreamProtocol.OPENAI_RESPONSES,
                responses_state=stream_state,
                response_format_warning=response_format_warning,
            )

        # Non-streaming with keepalive during prefill
        async def _build_responses_api():
            result = await _run_nonstream_chat_and_extract(
                engine,
                lease,
                messages,
                chat_kwargs,
                resolved_model=resolved_model,
                tools=parser_tools,
                response_format=response_format,
                restore_before_json=True,
                route_group="responses",
            )
            output = result.output
            cleaned_text = result.cleaned_text
            tool_calls = result.tool_calls
            cleaned_thinking = result.cleaned_thinking
            logger.info(
                f"Responses API: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {result.elapsed:.2f}s "
                f"({result.speed_text})"
            )

            # Build output items
            truncated = getattr(output, "finish_reason", None) == "length"
            item_status = "incomplete" if truncated else "completed"
            output_items: list[OutputItem] = []
            reasoning_text = (cleaned_thinking or "").strip()
            if reasoning_text:
                output_items.append(
                    build_reasoning_output_item(reasoning_text, status=item_status)
                )
            message_text = cleaned_text.strip() if cleaned_text else ""
            if message_text or not tool_calls:
                output_items.append(
                    build_message_output_item(
                        message_text,
                        status=item_status,
                    )
                )

            for tc in tool_calls or ():
                unpacked = _unpack_tool_call(tc, namespace_aliases)
                if unpacked is None:
                    continue
                call_id, namespace, name, arguments = unpacked
                output_items.append(
                    build_function_call_output_item(
                        name=name,
                        arguments=arguments,
                        call_id=call_id,
                        status=item_status,
                        namespace=namespace,
                    )
                )

            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, reasoning_text, output.completion_tokens
            )
            usage = build_response_usage(
                input_tokens=output.prompt_tokens,
                output_tokens=output.completion_tokens,
                reasoning_tokens=reasoning_token_count,
                cached_tokens=output.cached_tokens,
            )

            # Surface max_output_tokens truncation so clients can tell an
            # incomplete turn from a natural stop. The Responses API has no
            # finish_reason field; status + incomplete_details is the signal.
            response_obj = ResponseObject(
                model=request.model,
                status="incomplete" if truncated else "completed",
                output=output_items,
                usage=usage,
                tools=request.tools or [],
                tool_choice=request.tool_choice or "auto",
                temperature=temperature,
                top_p=top_p,
                max_output_tokens=request.max_output_tokens,
                previous_response_id=request.previous_response_id,
                incomplete_details=(
                    {"reason": "max_output_tokens"} if truncated else None
                ),
            )

            # Store response
            if should_store:
                await _store_response_state_async(
                    response_obj.model_dump(exclude_none=True),
                    input_messages=current_input_messages,
                )

            return response_obj.model_dump_json(exclude_none=True)

        json_headers = {_REQUEST_ID_HEADER: inference_request_id}
        if response_format_warning:
            json_headers["Warning"] = response_format_warning
        return await _json_response_or_keepalive(
            http_request,
            _build_responses_api(),
            lease=lease,
            headers=json_headers,
            protocol=StreamProtocol.OPENAI_RESPONSES,
        )

    except BaseException:
        await lease.release()
        raise


async def stream_responses_api(
    engine: BaseEngine,
    messages: list,
    request: ResponsesRequest,
    input_messages: Optional[list[dict]] = None,
    store_response: bool = True,
    model_load_duration: float = 0.0,
    resolved_model: Optional[str] = None,
    response_format=None,
    namespace_aliases: Optional[dict] = None,
    stream_state: _ResponsesStreamState | None = None,
    *,
    route_group: str = "responses",
    **kwargs,
) -> AsyncIterator[str]:
    """Stream Responses API events (SSE with named event types)."""
    from .api.shared_models import IDPrefix, generate_id

    stream_state = stream_state or _ResponsesStreamState()
    engine_stream = None

    try:
        start_time = time.perf_counter()
        accumulated_reasoning = ""
        message_deltas = []
        buffer_for_json = bool(
            response_format and _response_format_requests_grammar(response_format)
        )
        buffered_message_deltas: list[str] = []
        parser_tools = kwargs.get("parser_tools") or kwargs.get("tools")
        has_tools = bool(parser_tools)
        # Some templates open the thinking block in the prompt itself, so the
        # generated text starts with reasoning body and only later emits </think>.
        # Template-level preserve_thinking does not imply this prompt leaves it open.
        thinking_parser, leading_only, start_in_thinking = _init_stream_thinking_parser(
            engine, messages, kwargs
        )

        def _emit(event_type: str, data: dict) -> str:
            return format_sse_event(
                event_type,
                {
                    "type": event_type,
                    **data,
                    "sequence_number": stream_state.next_sequence(),
                },
            )

        response_id = generate_id(IDPrefix.RESPONSE)
        msg_id = generate_id(IDPrefix.MESSAGE)
        reasoning_id = generate_id(IDPrefix.REASONING)

        # Lazy item emission state — items are opened on first token
        reasoning_opened = False
        reasoning_closed = False
        message_opened = False
        held_whitespace = ""
        next_output_index = 0
        reasoning_output_index: Optional[int] = None
        msg_output_index: Optional[int] = None
        reasoning_delta_prefix = ""
        message_delta_prefix = ""
        completed_output_items: dict[int, dict] = {}
        reasoning_texts: list[str] = []

        # Build initial response object (in_progress, empty output)
        initial_response = ResponseObject(
            id=response_id,
            model=request.model,
            status="in_progress",
            output=[],
            tools=request.tools or [],
            tool_choice=request.tool_choice or "auto",
            temperature=kwargs.get("temperature"),
            top_p=kwargs.get("top_p"),
            max_output_tokens=request.max_output_tokens,
            previous_response_id=request.previous_response_id,
        )
        initial_data = initial_response.model_dump(exclude_none=True)
        stream_state.response = initial_data

        yield _emit("response.created", {"response": initial_data})
        yield _emit("response.in_progress", {"response": initial_data})

        # --- helper closures for lazy item emission ----------------------
        def _open_item(kind: str):
            nonlocal reasoning_id, reasoning_opened, reasoning_closed
            nonlocal reasoning_output_index, reasoning_delta_prefix, accumulated_reasoning
            nonlocal message_opened, msg_output_index, message_delta_prefix, next_output_index
            if kind == "reasoning":
                if reasoning_opened and not reasoning_closed:
                    return []
                if reasoning_closed:
                    reasoning_id = generate_id(IDPrefix.REASONING)
                    accumulated_reasoning = ""
                reasoning_opened = True
                reasoning_closed = False
                item_id = reasoning_id
                delta_event = "response.reasoning_summary_text.delta"
                index_field = "summary_index"
                item = {
                    "type": "reasoning",
                    "id": reasoning_id,
                    "status": "in_progress",
                    "summary": [],
                }
                part_event = "response.reasoning_summary_part.added"
                part: dict[str, Any] = {"type": "summary_text", "text": ""}
            else:
                if message_opened:
                    return []
                message_opened = True
                item_id = msg_id
                delta_event = "response.output_text.delta"
                index_field = "content_index"
                item = {
                    "type": "message",
                    "id": msg_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                }
                part_event = "response.content_part.added"
                part = {"type": "output_text", "text": "", "annotations": []}

            stream_state.prefilling = False
            output_index = next_output_index
            next_output_index += 1
            delta_prefix = (
                f"event: {delta_event}\n"
                f'data: {{"type": "{delta_event}", '
                f'"item_id": {json.dumps(item_id)}, '
                f'"output_index": {output_index}, "{index_field}": 0, "delta": '
            )
            if kind == "reasoning":
                reasoning_output_index = output_index
                reasoning_delta_prefix = delta_prefix
            else:
                msg_output_index = output_index
                message_delta_prefix = delta_prefix
            return [
                _emit(
                    "response.output_item.added",
                    {"output_index": output_index, "item": item},
                ),
                _emit(
                    part_event,
                    {
                        "item_id": item_id,
                        "output_index": output_index,
                        index_field: 0,
                        "part": part,
                    },
                ),
            ]

        def _close_reasoning(status: str = "completed"):
            nonlocal reasoning_closed
            if reasoning_closed or not reasoning_opened:
                return []
            reasoning_closed = True
            reasoning_text = accumulated_reasoning
            reasoning_texts.append(reasoning_text)
            part = {"type": "summary_text", "text": reasoning_text}
            completed_reasoning_item = {
                "type": "reasoning",
                "id": reasoning_id,
                "status": status,
                "summary": [part],
            }
            completed_output_items[reasoning_output_index] = completed_reasoning_item
            return [
                _emit(
                    "response.reasoning_summary_text.done",
                    {
                        "item_id": reasoning_id,
                        "output_index": reasoning_output_index,
                        "summary_index": 0,
                        "text": reasoning_text,
                    },
                ),
                _emit(
                    "response.reasoning_summary_part.done",
                    {
                        "item_id": reasoning_id,
                        "output_index": reasoning_output_index,
                        "summary_index": 0,
                        "part": part,
                    },
                ),
                _emit(
                    "response.output_item.done",
                    {
                        "output_index": reasoning_output_index,
                        "item": completed_reasoning_item,
                    },
                ),
            ]

        def _emit_reasoning_delta(delta: str):
            nonlocal accumulated_reasoning
            if not delta:
                return []
            events = _open_item("reasoning")
            accumulated_reasoning += delta
            events.append(
                reasoning_delta_prefix
                + json.dumps(delta)
                + f', "sequence_number": {stream_state.next_sequence()}}}\n\n'
            )
            return events

        def _emit_message_delta(delta: str, *, force: bool = False):
            nonlocal held_whitespace
            if not delta:
                return []
            if buffer_for_json and not force:
                buffered_message_deltas.append(delta)
                return []
            if not message_opened and not delta.strip():
                held_whitespace += delta
                return []
            delta = held_whitespace + delta
            held_whitespace = ""
            events = []
            if reasoning_opened and not reasoning_closed:
                events.extend(_close_reasoning())
            events.extend(_open_item("message"))
            message_deltas.append(delta)
            events.append(
                message_delta_prefix
                + json.dumps(delta)
                + f', "sequence_number": {stream_state.next_sequence()}}}\n\n'
            )
            return events

        # -----------------------------------------------------------------

        # Open message/reasoning items lazily so non-native <think> blocks can still
        # become a leading Responses reasoning item.

        # Stream tokens
        tool_filter, thinking_filter, stream_content = _create_stream_tool_filters(
            engine, parser_tools
        )
        text_state = _StreamTextState(
            thinking_parser=thinking_parser,
            tool_filter=tool_filter,
            thinking_filter=thinking_filter,
            stream_content=stream_content,
        )

        if "_native_response_format" in kwargs:
            native_response_format = kwargs.pop("_native_response_format")
        else:
            native_response_format = _native_response_format(engine, response_format)
        if native_response_format is not None:
            kwargs = {**kwargs, "response_format": native_response_format}
        engine_stream = engine.stream_chat(messages=messages, **kwargs)
        try:
            async for output in engine_stream:
                text_state.observe_output(output)

                if text_state.stream_content and output.new_text:
                    thinking_delta, content_delta = text_state.thinking_parser.feed(
                        output.new_text
                    )

                    if thinking_delta:
                        if text_state.thinking_filter:
                            thinking_delta = text_state.thinking_filter.feed(
                                thinking_delta
                            )
                        for ev in _emit_reasoning_delta(thinking_delta):
                            yield ev

                    if content_delta:
                        if text_state.tool_filter:
                            content_delta = text_state.tool_filter.feed(content_delta)
                        for ev in _emit_message_delta(content_delta):
                            yield ev
        finally:
            stream_state.prefilling = False
            await _aclose_async_iterator(engine_stream)
            engine_stream = None

        last_output = text_state.last_output
        truncated = getattr(last_output, "finish_reason", None) == "length"
        terminal_item_status = "incomplete" if truncated else "completed"

        # Flush remaining content from parsers
        if text_state.stream_content:
            flushed_thinking, flushed_content, flushed_tail = text_state.flush()
            for ev in _emit_reasoning_delta(flushed_thinking):
                yield ev
            for text_part in (flushed_content, flushed_tail):
                for ev in _emit_message_delta(text_part):
                    yield ev

        # Parse tool calls from accumulated text
        terminal_tool_calls_authoritative = bool(last_output and last_output.tool_calls)
        (
            cleaned_text,
            tool_calls,
            tool_failure,
            cleaned_thinking_val,
            regular_content,
            recovered_thinking,
            recovered_content,
        ) = _resolve_stream_terminal_phase(
            engine,
            last_output,
            text_state.accumulated_text,
            parser_tools,
            leading_only=leading_only,
            start_in_thinking=start_in_thinking,
            tool_filter=text_state.tool_filter,
            thinking_filter=text_state.thinking_filter,
        )
        if has_tools:
            if not text_state.stream_content:
                for ev in _emit_reasoning_delta((cleaned_thinking_val or "").strip()):
                    yield ev
                if reasoning_opened and not reasoning_closed:
                    for ev in _close_reasoning(
                        status="completed" if cleaned_text else terminal_item_status
                    ):
                        yield ev
                if cleaned_text:
                    for ev in _emit_message_delta(cleaned_text):
                        yield ev
        elif not terminal_tool_calls_authoritative:
            # No tools -- use raw accumulated text minus thinking.
            _, regular_content = extract_thinking(
                text_state.accumulated_text,
                leading_only=leading_only,
                start_in_thinking=start_in_thinking,
                truncated=truncated,
            )
            cleaned_text = (
                clean_special_tokens(regular_content, engine.tokenizer)
                if regular_content
                else ""
            )
        if not tool_calls and not tool_failure:
            for ev in _emit_reasoning_delta(recovered_thinking):
                yield ev
            for ev in _emit_message_delta(recovered_content):
                yield ev

        _restore_gemma_tool_calls(tool_calls, resolved_model or request.model)

        if buffer_for_json:
            raw_msg = "".join(buffered_message_deltas)
            if not tool_calls:
                json_text, _, is_valid, error = parse_json_output(
                    raw_msg, response_format
                )
                cleaned_msg = json_text if json_text != raw_msg.strip() else raw_msg
                if not is_valid:
                    logger.warning(f"JSON validation failed: {error}")
            else:
                cleaned_msg = raw_msg
            for ev in _emit_message_delta(cleaned_msg, force=True):
                yield ev
        elif response_format and not tool_calls:
            _, _, is_valid, error = parse_json_output(
                "".join(message_deltas), response_format
            )
            if not is_valid:
                logger.warning(f"JSON validation failed: {error}")

        # Final message content must preserve the bytes already emitted to clients.
        final_text = "".join(message_deltas)

        if reasoning_opened and not reasoning_closed:
            for ev in _close_reasoning(status=terminal_item_status):
                yield ev

        has_message = message_opened or not tool_calls
        if has_message:
            for ev in _open_item("message"):
                yield ev

            assert msg_output_index is not None
            final_part = {"type": "output_text", "text": final_text, "annotations": []}
            completed_message_item = {
                "type": "message",
                "id": msg_id,
                "status": terminal_item_status,
                "role": "assistant",
                "content": [final_part],
            }
            completed_output_items[msg_output_index] = completed_message_item

            yield _emit(
                "response.output_text.done",
                {
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "text": final_text,
                },
            )
            yield _emit(
                "response.content_part.done",
                {
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": final_part,
                },
            )
            yield _emit(
                "response.output_item.done",
                {
                    "output_index": msg_output_index,
                    "item": completed_message_item,
                },
            )

        # Emit function call items if present
        for tc in tool_calls or ():
            unpacked = _unpack_tool_call(tc, namespace_aliases)
            if unpacked is None:
                continue
            call_id, namespace, name, arguments = unpacked
            fc_id = generate_id(IDPrefix.FUNCTION_CALL)
            fc_base = {
                "type": "function_call",
                "id": fc_id,
                "call_id": call_id,
                "name": name,
            }
            if namespace:
                fc_base["namespace"] = namespace

            yield _emit(
                "response.output_item.added",
                {
                    "output_index": next_output_index,
                    "item": {**fc_base, "arguments": "", "status": "in_progress"},
                },
            )
            yield _emit(
                "response.function_call_arguments.delta",
                {
                    "item_id": fc_id,
                    "output_index": next_output_index,
                    "delta": arguments,
                },
            )
            yield _emit(
                "response.function_call_arguments.done",
                {
                    "item_id": fc_id,
                    "output_index": next_output_index,
                    "arguments": arguments,
                },
            )
            completed_fc = {
                **fc_base,
                "arguments": arguments,
                "status": terminal_item_status,
            }
            yield _emit(
                "response.output_item.done",
                {"output_index": next_output_index, "item": completed_fc},
            )
            completed_output_items[next_output_index] = completed_fc
            next_output_index += 1

        output_items = [
            completed_output_items[idx] for idx in sorted(completed_output_items)
        ]
        reasoning_text = "\n".join(reasoning_texts)

        if tool_failure:
            get_server_metrics().record_tool_failure("responses")
            yield _emit(
                "response.failed",
                {
                    "response": {
                        **initial_data,
                        "status": "failed",
                        "output": output_items,
                        "error": tool_failure["error"],
                    },
                },
            )
            return

        # Record metrics
        usage_data = None
        serving_model = resolved_model or request.model
        metrics = _record_stream_generation_metrics(
            engine,
            last_output,
            start_time=start_time,
            first_token_time=text_state.first_token_time,
            resolved_model=serving_model,
            require_finished=True,
            pass_output=False,
            clamp_ttft=False,
            none_ttft_uses_total=True,
        )
        if metrics is not None:
            total_duration, _, _, _, tokens_per_sec = metrics
            logger.info(
                f"Responses API: model={serving_model}, "
                f"{last_output.completion_tokens} tokens in {total_duration:.2f}s "
                f"({tokens_per_sec:.1f} tok/s)"
            )
            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, reasoning_text, last_output.completion_tokens
            )
            usage_data = {
                "input_tokens": last_output.prompt_tokens,
                "output_tokens": last_output.completion_tokens,
                "total_tokens": (
                    last_output.prompt_tokens + last_output.completion_tokens
                    if last_output is not None
                    else 0
                ),
                "input_tokens_details": {"cached_tokens": last_output.cached_tokens},
                "output_tokens_details": {"reasoning_tokens": reasoning_token_count},
            }

        # 13. Emit the terminal event matching the final response status.
        terminal_event = "response.incomplete" if truncated else "response.completed"
        final_response = {
            "id": response_id,
            "object": "response",
            "created_at": initial_response.created_at,
            "model": request.model,
            "status": "incomplete" if truncated else "completed",
            "output": output_items,
            "usage": usage_data,
            "tool_choice": request.tool_choice or "auto",
            "tools": (
                [t.model_dump(exclude_none=True) for t in request.tools]
                if request.tools
                else []
            ),
            "temperature": kwargs.get("temperature"),
            "top_p": kwargs.get("top_p"),
            "max_output_tokens": request.max_output_tokens,
        }
        if truncated:
            final_response["incomplete_details"] = {"reason": "max_output_tokens"}
        if request.previous_response_id:
            final_response["previous_response_id"] = request.previous_response_id
        final_response = {k: v for k, v in final_response.items() if v is not None}

        yield _emit(terminal_event, {"response": final_response})

        # Store for future previous_response_id usage
        if store_response:
            await _store_response_state_async(
                final_response, input_messages=input_messages or []
            )
    except Exception as e:
        for frame in _handle_stream_exception(
            e,
            protocol=StreamProtocol.OPENAI_RESPONSES,
            context="Responses API streaming",
            route_group=route_group,
            responses_state=stream_state,
        ):
            yield frame
        return
    finally:
        stream_state.prefilling = False
        if engine_stream is not None:
            await _aclose_async_iterator(engine_stream)


@app.get("/v1/responses/{response_id}")
async def get_response(
    response_id: str,
    _: InferenceApiKeyDep,
):
    """Retrieve a stored response."""
    data = _server_state.responses_store.get(response_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Response not found")
    return data


@app.delete("/v1/responses/{response_id}")
async def delete_response(
    response_id: str,
    _: InferenceApiKeyDep,
):
    """Delete a stored response."""
    if not await _server_state.responses_store.adelete(response_id):
        raise HTTPException(status_code=404, detail="Response not found")
    return {"id": response_id, "object": "response.deleted", "deleted": True}


# =============================================================================
# MCP Initialization
# =============================================================================


_mcp_reload_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def _get_mcp_reload_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _mcp_reload_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _mcp_reload_locks[loop] = lock
    return lock


async def reload_mcp(config_path: str | None):
    """Validate and hot-reload the MCP client manager in place."""
    normalized = (config_path or "").strip() or None
    async with _get_mcp_reload_lock():
        if normalized is None:
            old_manager = _server_state.mcp_manager
            _server_state.mcp_manager = None
            _server_state.mcp_config_path = None
            _server_state.mcp_last_error = None
            if old_manager is not None:
                stop_fn = getattr(old_manager, "stop", None)
                if inspect.iscoroutinefunction(stop_fn):
                    try:
                        await stop_fn()
                    except Exception as exc:
                        logger.warning("Failed to stop previous MCP manager: %s", exc)
            logger.info("MCP disabled and active clients disconnected")
            return None

        try:
            from omlx.mcp import MCPClientManager, load_mcp_config
        except ImportError:
            _server_state.mcp_last_error = (
                "MCP SDK not installed. Install with: pip install mcp"
            )
            raise

        try:
            config = load_mcp_config(normalized)
        except Exception as exc:
            _server_state.mcp_last_error = str(exc)
            raise

        new_manager = MCPClientManager(config)
        try:
            await new_manager.start()
        except Exception as exc:
            with suppress(Exception):
                await new_manager.stop()
            _server_state.mcp_last_error = str(exc)
            raise

        old_manager = _server_state.mcp_manager
        _server_state.mcp_manager = new_manager
        _server_state.mcp_config_path = normalized
        _server_state.mcp_last_error = None

        if old_manager is not None and old_manager is not new_manager:
            stop_fn = getattr(old_manager, "stop", None)
            if inspect.iscoroutinefunction(stop_fn):
                try:
                    await stop_fn()
                except Exception as exc:
                    logger.warning("Failed to stop previous MCP manager: %s", exc)

        logger.info("MCP initialized with %d tools", len(new_manager.get_all_tools()))
        return new_manager


async def init_mcp(config_path: str):
    """Initialize MCP manager from config file at server startup."""
    try:
        await reload_mcp(config_path)
    except ImportError:
        logger.warning(
            "MCP SDK not installed. MCP features disabled. "
            "Install with: pip install mcp"
        )
    except Exception as exc:
        logger.error("Failed to initialize MCP: %s", exc)


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    """Run the server (use omlx CLI instead)."""
    parser = argparse.ArgumentParser(
        description="oMLX multi-model serving for Apple Silicon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Multi-model serving
    python -m omlx.server --model-dir /path/to/models

    # With MCP tools
    python -m omlx.server --model-dir /path/to/models --mcp-config mcp.json

Note: Use the omlx CLI for full feature support. Pinned models, default
model and sampling defaults are managed via the admin page.
        """,
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory containing model subdirectories",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind to (default: settings or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=None,
        help="Path to MCP configuration file (JSON/YAML)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for authentication (required for non-loopback binds)",
    )

    args = parser.parse_args()

    # Set MCP config for lifespan
    if args.mcp_config:
        os.environ["OMLX_MCP_CONFIG"] = args.mcp_config

    # Load settings and hand them to init_server the way the omlx CLI
    # does. The admin page resolves settings through
    # _server_state.global_settings, so booting without them leaves
    # _get_global_settings() returning None and the initial API-key
    # setup form crashing with a 500 (#2282). Passing api_key keeps the
    # two entry points enforcing the same auth. Scheduler/cache wiring
    # stays CLI-only on purpose; this entry point remains minimal.
    from .settings import GRACEFUL_SHUTDOWN_TIMEOUT_S, init_settings

    settings = init_settings()
    settings.model.model_dirs = [args.model_dir]
    if args.host is not None:
        settings.server.host = args.host
    if args.api_key is not None:
        settings.auth.api_key = args.api_key
    errors = settings.validate()
    if errors:
        for error in errors:
            print(f"Configuration error: {error}")
        raise SystemExit(1)
    settings.ensure_directories()

    # Match the cli.py launcher: keep freed GPU buffers in the pool so
    # allocator::free() never releases a buffer the GPU may still be
    # using (kernel panics on M4 otherwise; see cli.py and issue #300).
    # EnginePool eviction also assumes this cache limit is in place.
    import mlx.core as mx

    total_mem = mx.device_info().get("memory_size", 0)
    if total_mem > 0:
        mx.set_cache_limit(total_mem)

    # Initialize server
    init_server(
        model_dirs=args.model_dir,
        api_key=settings.auth.api_key,
        global_settings=settings,
    )

    # Start server
    import uvicorn

    uvicorn.run(
        app,
        host=settings.server.host,
        port=args.port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )


if __name__ == "__main__":
    # ``python -m omlx.server`` executes this file as the ``__main__``
    # module, but the admin routes import it back as ``omlx.server`` at
    # request time. Without this alias that import executes the module a
    # SECOND time, and the fresh copy's module-level set_admin_getters()
    # call repoints the admin state getters at a server state that
    # init_server() never touched, so the settings main() wires in are
    # invisible to /admin (#2282). Alias the canonical name to this
    # instance so every later import resolves to the running server.
    import sys

    sys.modules.setdefault("omlx.server", sys.modules[__name__])
    main()
