# SPDX-License-Identifier: Apache-2.0
"""
Base engine interface for oMLX inference.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import hashlib
import logging
import threading
import time
import typing
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import mlx.core as mx

from omlx.request import TokenLogprob

if typing.TYPE_CHECKING:
    from omlx.engine_core import AsyncEngineCore

logger = logging.getLogger(__name__)
_preflight_logger = logging.getLogger("omlx.engine.preflight")

_PREFLIGHT_CLEANUP_WAIT_TIMEOUT_S = 4.0
_PREFLIGHT_CLEANUP_POLL_INTERVAL_S = 0.05

# Per-process record of (engine_class_name, method) pairs that have
# already logged a "scheduler unreachable" warning. The warning marks a
# wrapper-chain misconfiguration — a deployment bug rather than a
# runtime condition — so once-per-pair is enough to alert oncall
# without flooding the journal at request rate.
_PREFLIGHT_UNREACHABLE_WARNED: set[tuple[str, str]] = set()


async def _close_engine_core(engine) -> bool:
    """Finish off-loop close even when its caller is cancelled.

    Return cancellation to the wrapper so it can clear its references first.
    """
    task = asyncio.create_task(asyncio.to_thread(engine.close))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    return cancelled


def _clear_teardown_references(
    engine: object,
    *,
    none_attrs: tuple[str, ...],
    false_attrs: tuple[str, ...] = (),
) -> None:
    """Clear wrapper-side references in a consistent stop() teardown pass."""
    for attr in none_attrs:
        setattr(engine, attr, None)
    for attr in false_attrs:
        setattr(engine, attr, False)


def _warn_scheduler_unreachable_once(
    engine: object, method: str, detail: str = ""
) -> None:
    """Emit a one-shot WARNING when the wrapper chain doesn't expose a
    scheduler. Subsequent calls with the same (engine type, method) pair
    are silent so a misconfigured engine doesn't spam logs at request
    rate.
    """
    key = (type(engine).__name__, method)
    if key in _PREFLIGHT_UNREACHABLE_WARNED:
        return
    _PREFLIGHT_UNREACHABLE_WARNED.add(key)
    suffix = f" — {detail}" if detail else ""
    _preflight_logger.warning(
        "%s.%s: scheduler unreachable via _engine.engine.scheduler"
        "%s; preflight check skipped (further occurrences suppressed)",
        type(engine).__name__,
        method,
        suffix,
    )


async def _run_scheduler_preflight_with_cleanup_retry(
    scheduler: Any,
    *,
    num_prompt_tokens: int,
    request_id: str | None,
    eviction_callback: Any | None,
    executor: Any | None = None,
) -> None:
    """Run route preflight after transient post-request cleanup settles.

    A finished request can remain resident while its asynchronous cache store
    owns the extracted KV and while the scheduler's deferred Metal clear is
    pending. Charging a new request against that temporary footprint produces
    a false rejection. Only defer a preflight that would otherwise need
    eviction or rejection; requests that already fit keep the fast path.

    Cleanup remains owned by ``Scheduler.step()``. This helper never drains
    request state, synchronizes a stream, or clears the Metal pool, so active
    batched work is not interrupted.
    """
    started = time.monotonic()
    deadline = started + _PREFLIGHT_CLEANUP_WAIT_TIMEOUT_S
    waited_for_cleanup = False

    while True:
        eviction_request = scheduler.preflight_eviction_request(
            num_prompt_tokens=num_prompt_tokens,
            request_id=request_id,
        )
        if eviction_request is None:
            scheduler.preflight_or_raise(
                num_prompt_tokens=num_prompt_tokens,
                request_id=request_id,
            )
            return

        cleanup_pending_fn = getattr(
            scheduler, "has_pending_route_preflight_cleanup", None
        )
        cleanup_pending = (
            cleanup_pending_fn() is True if callable(cleanup_pending_fn) else False
        )
        now = time.monotonic()
        if cleanup_pending:
            deadline = max(
                deadline,
                min(
                    started + scheduler.route_preflight_store_timeout_s(),
                    now + _PREFLIGHT_CLEANUP_WAIT_TIMEOUT_S,
                ),
            )
        if cleanup_pending and now < deadline:
            if not waited_for_cleanup:
                waited_for_cleanup = True
                _preflight_logger.debug(
                    "Deferring preflight rejection for request %s until "
                    "post-request cache cleanup settles",
                    request_id or "preflight",
                )
            await asyncio.sleep(_PREFLIGHT_CLEANUP_POLL_INTERVAL_S)
            continue

        # An idle scheduler has no step boundary to refresh its executor-owned
        # MLX active-memory sample. If that stale sample is the only reason the
        # first estimate requested eviction, re-measure once before evicting.
        if (
            getattr(eviction_request, "stale_usage", False) is True
            and executor is not None
        ):
            refresh_usage = getattr(scheduler, "refresh_route_preflight_usage", None)
            if callable(refresh_usage):
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, refresh_usage)
                continue

        # Dropping the last Request/KV references and clearing MLX's pool do
        # not make macOS phys_footprint settle atomically. Once a transient
        # rejection has observed pending cleanup, keep re-measuring for the
        # same bounded window even after the scheduler bookkeeping is clear.
        # This also avoids evicting an idle model for bytes that IOKit is
        # already returning asynchronously.
        if waited_for_cleanup and now < deadline:
            refresh_usage = getattr(
                scheduler, "refresh_route_preflight_usage", None
            )
            if executor is not None and callable(refresh_usage):
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, refresh_usage)
            await asyncio.sleep(_PREFLIGHT_CLEANUP_POLL_INTERVAL_S)
            continue

        if cleanup_pending and waited_for_cleanup:
            _preflight_logger.warning(
                "Post-request cache cleanup did not settle within %.1fs before "
                "preflight for request %s; using the current memory snapshot",
                deadline - started,
                request_id or "preflight",
            )

        if eviction_callback is not None:
            _preflight_logger.info(
                "Running preflight LRU eviction for request %s",
                eviction_request.request_id,
            )
            await eviction_callback(eviction_request)
            # The pool re-measures after eviction/reclaim, but its reading
            # does not update this scheduler's cached MLX sample. Refresh
            # even when the callback reports no action: it may already see
            # enough headroom while this scheduler still charges old bytes.
            refresh_usage = getattr(scheduler, "refresh_route_preflight_usage", None)
            if executor is not None and callable(refresh_usage):
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, refresh_usage)
        scheduler.preflight_or_raise(
            num_prompt_tokens=num_prompt_tokens,
            request_id=request_id,
        )
        return


@dataclass
class GenerationOutput:
    """
    Output from generation.

    Compatible with both simple and batched engines.
    """

    text: str
    tokens: List[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Optional[str] = "stop"
    matched_stop_sequence: Optional[str] = None
    # For streaming
    new_text: str = ""
    finished: bool = True
    # For tool calling (Harmony and other models)
    tool_calls: Optional[List[Dict[str, Any]]] = None
    # Per-token logprobs: the new tokens when streaming, all tokens otherwise.
    logprobs: Optional[List[TokenLogprob]] = None
    # Prefix cache stats
    cached_tokens: int = 0
    # Optional engine-native throughput stats. Diffusion models report
    # generation after prefill separately from end-to-end request time.
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    diffusion_canvas_tokens: int = 0
    diffusion_denoising_steps: int = 0
    diffusion_work_tokens: int = 0
    diffusion_canvas_tps: float = 0.0
    diffusion_work_tps: float = 0.0
    generated_at: Optional[float] = None
    generated_until: Optional[float] = None
    first_token_at: Optional[float] = None
    # Internal scheduler trace populated only by local benchmark requests.
    benchmark_prefill_chunks: List[int] = field(default_factory=list)
    benchmark_requested_steps: List[int] = field(default_factory=list)
    benchmark_boundary_enabled: bool = False
    benchmark_cache_block_size: int = 0


class BaseEngine(ABC):
    """
    Abstract base class for inference engines.

    Both SimpleEngine and BatchedEngine implement this interface,
    allowing the server to use either without code changes.
    """

    @property
    def supports_early_tool_call_streaming(self) -> bool:
        """Whether Chat may parse raw tool envelopes before engine finish.

        Default-false by design. An engine may opt in only when its underlying
        producer cannot also return authoritative structured ``tool_calls`` for
        the same stream; otherwise the API layer cannot safely emit before the
        terminal output arrives.
        """

        return False

    @property
    def unsupported_request_fields(self) -> tuple[str, ...]:
        """Sampling fields the API rejects because the engine cannot apply them."""
        return ()

    @property
    def supports_logprobs(self) -> bool:
        """Whether chat outputs can carry per-token logprobs."""
        return False

    def _generation_prompt_text(
        self,
        chat_template_kwargs: Optional[Dict[str, Any]],
        is_partial: Optional[bool],
    ) -> tuple[Optional[str], bool]:
        """Return ``(suffix, persists)`` for the template's generation prompt.

        ``persists`` is True when an assistant turn followed by a user turn still
        renders that suffix, so cache state past it stays reusable. Memoized.
        """
        render = getattr(self, "_apply_chat_template", None)
        if is_partial or not callable(render):
            return None, False
        key = repr(sorted((chat_template_kwargs or {}).items(), key=repr))
        cache = self.__dict__.setdefault("_generation_prompt_cache", {})
        if key in cache:
            return cache[key]
        suffix: Optional[str] = None
        persists = False
        try:
            probe = [{"role": "user", "content": "probe"}]
            with_prompt = render(
                [dict(m) for m in probe],
                None,
                chat_template_kwargs=chat_template_kwargs,
                is_partial=False,
            )
            without = render(
                [dict(m) for m in probe],
                None,
                chat_template_kwargs=chat_template_kwargs,
                is_partial=False,
                add_generation_prompt=False,
            )
            if (
                isinstance(with_prompt, str)
                and isinstance(without, str)
                and len(without) < len(with_prompt)
                and with_prompt.startswith(without)
            ):
                suffix = with_prompt[len(without) :]
                # The reply must sit before a later user turn: templates
                # keep reasoning only on the final assistant turn.
                history = render(
                    [dict(m) for m in probe]
                    + [
                        {"role": "assistant", "content": "reply"},
                        {"role": "user", "content": "next"},
                    ],
                    None,
                    chat_template_kwargs=chat_template_kwargs,
                    is_partial=False,
                    add_generation_prompt=False,
                )
                persists = isinstance(history, str) and history.startswith(with_prompt)
        except Exception as e:
            logger.debug(f"Generation prompt suffix calc failed: {e}")
        if len(cache) >= 16:
            cache.clear()
        cache[key] = (suffix, persists)
        return suffix, persists

    def _system_prefix_ids(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        chat_template_kwargs: Optional[Dict[str, Any]],
    ) -> Optional[List[int]]:
        """Return token ids of the leading system block as rendered before any user.

        Requests that differ only after it share these tokens. Returns None the
        first time a block is seen: a one-off system prompt is not worth a
        shared snapshot.
        """
        render = getattr(self, "_apply_chat_template", None)
        if not callable(render):
            return None
        head = []
        for message in messages:
            if message.get("role") not in ("system", "developer"):
                break
            head.append(dict(message))
        if not head and not tools:
            return None
        key = hashlib.blake2b(
            repr(
                (head, tools, sorted((chat_template_kwargs or {}).items(), key=repr))
            ).encode(),
            digest_size=16,
        ).digest()
        cache = self.__dict__.setdefault("_system_prefix_cache", OrderedDict())
        if key not in cache:
            cache[key] = False  # Seen once, not rendered yet.
            if len(cache) > 32:
                cache.popitem(last=False)
            return None
        cache.move_to_end(key)
        if cache[key] is not False:
            return cache[key]
        ids: Optional[List[int]] = None
        try:
            # Two probe users: the rendered texts agree up to the user content.
            a, b = (
                render(
                    [dict(m) for m in head] + [{"role": "user", "content": probe}],
                    tools,
                    chat_template_kwargs=chat_template_kwargs,
                    is_partial=False,
                    add_generation_prompt=False,
                )
                for probe in ("A", "B")
            )
            if isinstance(a, str) and isinstance(b, str):
                n = next(
                    (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                    min(len(a), len(b)),
                )
                if n:
                    ids = list(self.tokenizer.encode(a[:n]))
        except Exception as e:
            logger.debug(f"System prefix calc failed: {e}")
        cache[key] = ids
        return ids

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass

    @property
    @abstractmethod
    def tokenizer(self) -> Any:
        """Get the tokenizer."""
        pass

    @abstractmethod
    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        pass

    @abstractmethod
    async def generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate a complete response (non-streaming).

        Args:
            prompt: Input text or token IDs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            stop: Stop sequences
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with complete text
        """
        pass

    @abstractmethod
    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream generation token by token.

        Args:
            prompt: Input text or token IDs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            stop: Stop sequences
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        pass

    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[dict]] = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Chat completion (non-streaming).

        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            tools: Optional tool definitions
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with assistant response
        """
        pass

    @abstractmethod
    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[dict]] = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream chat completion token by token.

        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            tools: Optional tool definitions
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        pass

    @property
    @abstractmethod
    def model_type(self) -> Optional[str]:
        """Get the model type from config.json (e.g., 'gpt_oss', 'llama', 'qwen2').

        This can be used to apply model-specific processing.

        Returns:
            Model type string or None if not available.
        """
        pass

    @property
    def grammar_compiler(self):
        """Return the grammar compiler for this engine, or ``None``.

        Subclasses that support xgrammar should override this with a
        lazy-initializing property.
        """
        return None

    @property
    def prefix_cache_enabled(self) -> bool:
        """Whether automatic prefix caching is active on this engine.

        Subclasses that wire up a BlockAwarePrefixCache should override this.
        """
        return False

    def has_active_requests(self) -> bool:
        """Check if the engine has active in-flight requests.

        Used by EnginePool.check_ttl_expirations() to prevent unloading
        a model while requests are still being processed.

        Returns:
            True if there are active requests, False otherwise.
        """
        return False

    def active_request_count(self) -> int:
        """Return the number of in-flight requests (0/1 unless overridden)."""
        return 1 if self.has_active_requests() else 0

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics.

        Returns:
            Dictionary containing engine statistics.
        """
        pass

    @abstractmethod
    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """Get cache statistics.

        Returns:
            Dictionary containing cache statistics, or None if not applicable.
        """
        pass

    async def preflight_chat(
        self,
        messages: list,
        tools: Optional[list] = None,
        request_id: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Optional prefill-memory preflight check for chat requests.

        Default no-op; engines that implement the prefill memory guard
        (``BatchedEngine``, ``VLMBatchedEngine``) override this with the
        actual estimation logic. The base no-op lets simpler engines
        (SimpleEngine, embedding/reranker engines, test stubs) be
        invoked from the server endpoints without additional wrapping.
        """
        return None

    async def preflight_completion(
        self,
        prompt: str,
        request_id: str | None = None,
        prompt_token_ids: list[int] | None = None,
        **kwargs,
    ) -> None:
        """Optional prefill-memory preflight check for completion requests.

        See :meth:`preflight_chat` for the rationale.
        """
        return None

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        """Return the prompt token IDs that ``chat()`` submits for ``messages``.

        ``add_generation_prompt`` overrides the partial-derived default.
        ``add_special_tokens=None`` keeps the engine's own generation behavior.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support chat tokenization"
        )


class ActivityTrackingMixin:
    """In-flight operation tracking for admin visibility.

    Engines that don't run requests through a Scheduler (non-streaming
    and external engines) have no scheduler snapshot for the admin
    Active Models card to read, so they track their own operations here
    and expose them via get_activity_snapshot().
    """

    def __init__(self):
        super().__init__()
        self._active_count = 0
        self._active_lock = threading.Lock()
        self._activities: Dict[str, Dict[str, Any]] = {}

    def has_active_requests(self) -> bool:
        """Check if the engine has active in-flight requests."""
        with self._active_lock:
            return self._active_count > 0

    def active_request_count(self) -> int:
        """Return the number of tracked in-flight operations."""
        with self._active_lock:
            return self._active_count

    def _reset_activity_tracking(self) -> None:
        """Clear the in-flight activity counter + records on engine teardown.

        #1595: the memory-enforcer's immediate-abort eviction stops the engine WITHOUT
        running the normal per-request completion callbacks (_end_activity), so the
        ``_active_count`` atomic counter can be left non-zero. That phantom 'busy' count
        both corrupts the status API and (via has_active_requests()) can make a stale
        engine look permanently non-evictable. Called from EnginePool._unload_engine().
        """
        with self._active_lock:
            self._active_count = 0
            self._activities.clear()

    _ACTIVITY_RESERVED_KEYS = {
        "request_id",
        "kind",
        "detail",
        "started_at",
        "last_activity_at",
        "total_items",
    }

    def _sanitize_activity_metadata(
        self, metadata: Dict[str, Any] | None
    ) -> Dict[str, Any]:
        """Drop reserved activity keys from caller-provided metadata.

        Timing keys are owned by the tracker: _begin_activity sets them and
        _update_activity always advances last_activity_at to "now".
        """
        if not metadata:
            return {}
        return {
            key: value
            for key, value in metadata.items()
            if key not in self._ACTIVITY_RESERVED_KEYS
        }

    def _begin_activity(
        self,
        kind: str,
        detail: str | None = None,
        total_items: int | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> str:
        """Track a non-streaming operation for admin visibility."""
        activity_id = str(uuid.uuid4())
        now = time.monotonic()
        with self._active_lock:
            self._active_count += 1
            activity = {
                "request_id": activity_id,
                "kind": kind,
                "detail": detail or kind,
                "started_at": now,
                "last_activity_at": now,
                "total_items": total_items,
            }
            activity.update(self._sanitize_activity_metadata(metadata))
            self._activities[activity_id] = activity
        return activity_id

    def _update_activity(self, activity_id: str, **updates: Any) -> None:
        """Update tracked non-streaming operation metadata."""
        with self._active_lock:
            activity = self._activities.get(activity_id)
            if activity is None:
                return
            activity.update(self._sanitize_activity_metadata(updates))
            activity["last_activity_at"] = time.monotonic()

    def _end_activity(self, activity_id: str) -> None:
        """End an activity."""
        with self._active_lock:
            removed = self._activities.pop(activity_id, None)
            if removed is None:
                raise RuntimeError(
                    f"Activity {activity_id} ended more than once or was never started"
                )
            self._active_count -= 1
            if self._active_count < 0:
                raise RuntimeError("Active request count became negative")

    async def _finish_activity(self, activity_id: str) -> None:
        """End an activity and clear the Metal buffer pool.

        Always clears per request. Gating the clear on `_active_count == 0`
        caused unbounded Metal pool growth under concurrent workloads (#684),
        because indexing clients keep the active count above zero indefinitely.
        `mx.synchronize()` is required before `mx.clear_cache()` to avoid
        Metal buffer races on M3/M4 (#300, #888, #1106).
        """
        self._end_activity(activity_id)
        from omlx.engine_core import get_mlx_executor

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            get_mlx_executor(),
            lambda: (mx.synchronize(), mx.clear_cache()),
        )

    def get_activity_snapshot(self) -> Dict[str, Any]:
        """Return active non-streaming operations for admin display."""
        now = time.monotonic()
        with self._active_lock:
            activities = []
            for activity in self._activities.values():
                item = dict(activity)
                started_at = item.pop("started_at", None)
                last_activity_at = item.pop("last_activity_at", None)
                item["elapsed_seconds"] = (
                    max(0.0, now - started_at) if started_at is not None else None
                )
                item["last_activity_age_seconds"] = (
                    max(0.0, now - last_activity_at)
                    if last_activity_at is not None
                    else None
                )
                activities.append(item)
            return {
                "active_requests": self._active_count,
                "activities": activities,
            }


class BaseNonStreamingEngine(ActivityTrackingMixin, ABC):
    """Base class for non-streaming engines (decision, embedding, reranker, STS, STT, TTS).

    These engines compute outputs in a single forward pass and don't
    support streaming or chat completion interfaces.
    """

    def set_memory_soft_limit(self, soft_limit_bytes: int) -> None:
        """Receive the enforcer's soft watermark; override when needed."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass

    @abstractmethod
    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics.

        Returns:
            Dictionary containing engine statistics.
        """
        pass


class _NonStreamingEngineBase(BaseNonStreamingEngine):
    """Shared lifecycle, statistics, and formatting base for non-streaming engines."""

    _engine_label: str = "non-streaming"
    _clear_mlx_cache_on_stop: bool = True
    _model_name: str
    _model: Any

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    async def _before_model_clear(
        self, model: Any, loop: asyncio.AbstractEventLoop
    ) -> None:
        """Hook called during stop() before ``self._model`` is cleared."""

    async def _after_model_clear(
        self, model: Any, loop: asyncio.AbstractEventLoop
    ) -> None:
        """Hook called during stop() after ``self._model`` is cleared."""

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        if self._model is None:
            return

        label = self._engine_label
        logger.info(f"Stopping {label} engine: {self._model_name}")
        model = self._model
        loop = asyncio.get_running_loop()
        await self._before_model_clear(model, loop)
        self._model = None
        await self._after_model_clear(model, loop)
        del model
        gc.collect()
        if self._clear_mlx_cache_on_stop:
            from ..engine_core import get_mlx_executor

            def _clear_mlx_cache() -> None:
                mx.synchronize()
                mx.clear_cache()

            await loop.run_in_executor(get_mlx_executor(), _clear_mlx_cache)
        capitalized = f"{label[:1].upper()}{label[1:]}"
        logger.info(f"{capitalized} engine stopped: {self._model_name}")

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        return {
            "model_name": self._model_name,
            "loaded": self._model is not None,
        }

    def __repr__(self) -> str:
        status = "running" if self._model is not None else "stopped"
        return f"<{type(self).__name__} model={self._model_name} status={status}>"


class _DualBackendNonStreamingEngineBase(_NonStreamingEngineBase):
    """Shared dual-backend (MLX / PyTorch) base for EmbeddingEngine and RerankerEngine."""

    _transformers: bool

    def _executor(self) -> Executor:
        from ..engine_core import get_mlx_executor, get_torch_executor

        return get_torch_executor() if self._transformers else get_mlx_executor()

    @property
    def processor(self) -> Any:
        """Get the processor/tokenizer."""
        return self._model.processor if self._model else None

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model."""
        if self._model is None:
            return {"loaded": False, "model_name": self._model_name}
        info: dict[str, Any] = self._model.get_model_info()
        return info


class _BatchedEngineBase(BaseEngine):
    """Shared lifecycle, prompt, sampling, and core-wiring base for BatchedEngine and VLMBatchedEngine."""

    def _init_batched_state(
        self,
        model_name: str,
        trust_remote_code: bool,
        scheduler_config: Any | None,
        stream_interval: int,
        enable_thinking: bool | None,
        model_settings: Any | None,
        prefill_eviction_callback: Any | None,
    ) -> None:
        self._model_name = model_name
        self._trust_remote_code = trust_remote_code
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._enable_thinking = enable_thinking
        self._model_settings = model_settings
        self._prefill_eviction_callback = prefill_eviction_callback
        self._tokenizer = None
        self._prefix_tokens = None
        self._engine: AsyncEngineCore | None = None
        self._loaded = False
        self._dflash_drafter: Any | None = None
        self.specprefill_draft_path: str | None = None
        self.specprefill_failed_draft: str | None = None
        self._grammar_compiler = None
        self._grammar_compiler_init_attempted = False
        self._grammar_compiler_lock = threading.Lock()

    def _loaded_model(self) -> Any:
        return getattr(self, "_model", None)

    def _grammar_target_model(self) -> Any:
        return self._loaded_model()

    def _grammar_cache_limit_bytes(self) -> int | None:
        return None

    async def _preflight_or_raise_with_eviction(
        self,
        scheduler: Any,
        *,
        num_prompt_tokens: int,
        request_id: str | None,
    ) -> None:
        await _run_scheduler_preflight_with_cleanup_retry(
            scheduler,
            num_prompt_tokens=num_prompt_tokens,
            request_id=request_id,
            eviction_callback=self._prefill_eviction_callback,
            executor=getattr(
                getattr(getattr(self, "_engine", None), "engine", None),
                "_mlx_executor",
                None,
            ),
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def supports_early_tool_call_streaming(self) -> bool:
        """Opt in only when the local scheduler has no structured parser."""
        scheduler = getattr(
            getattr(getattr(self, "_engine", None), "engine", None),
            "scheduler",
            None,
        )
        return bool(
            scheduler is not None
            and hasattr(scheduler, "_output_parser_factory")
            and scheduler._output_parser_factory is None
        )

    @property
    def dflash_drafter(self) -> Any | None:
        return self._dflash_drafter

    def _dflash_target_host(self) -> Any:
        model = self._loaded_model()
        return getattr(model, "language_model", model)

    def _dflash_attach_host(self) -> Any:
        return self._dflash_target_host()

    def prepare_dflash_target(self) -> Any:
        """Return the model a DFlash drafter binds to, ready for captures.

        Models without speculative rollback gain layer captures and rollback
        here, before the drafter binds.
        """
        host = self._dflash_target_host()
        if not hasattr(host, "rollback_speculative_cache"):
            from ..patches.mlx_lm_mtp import drafter_target

            drafter_target.apply(host)
        return self._loaded_model()

    def set_dflash_drafter(self, drafter: Any) -> None:
        """Attach a DFlash block drafter to the Lightning MTP decode path."""
        from ..speculative.dflash import attach_drafter

        attach_drafter(self._dflash_attach_host(), drafter)
        self._dflash_drafter = drafter
        logger.info(
            "DFlash drafter attached to engine: %s (kind=%s, block=%d, layers=%s)",
            self._model_name,
            drafter.kind,
            drafter.block_size,
            drafter.target_layer_ids,
        )

    @property
    def prefix_cache_enabled(self) -> bool:
        """True when the scheduler has a BlockAwarePrefixCache wired up."""
        if self._engine is None:
            return False
        try:
            return self._engine.engine.scheduler.block_aware_cache is not None
        except AttributeError:
            return False

    def _model_config_for_extractor(self) -> dict[str, Any] | None:
        model = self._loaded_model()
        if model is not None and hasattr(model, "config"):
            cfg = model.config
            if hasattr(cfg, "model_type"):
                return {"model_type": cfg.model_type}
            if isinstance(cfg, dict):
                return cfg
        if (model_type := self.model_type) is not None:
            return {"model_type": model_type}
        return None

    @property
    def message_extractor(self):
        """Return the model-specific message extractor function, or ``None``."""
        try:
            from ..adapter.output_parser import detect_message_extractor

            return detect_message_extractor(
                self._model_name, self._model_config_for_extractor()
            )
        except Exception:
            return None

    def _init_grammar_compiler(self) -> Any:
        if self._grammar_compiler is not None:
            return self._grammar_compiler
        if self._grammar_compiler_init_attempted:
            return None
        self._grammar_compiler_init_attempted = True
        try:
            from ..api.grammar import create_grammar_compiler

            kwargs: dict[str, Any] = {
                "stop_token_ids": self._engine.engine.scheduler._get_stop_tokens(),
            }
            limit = self._grammar_cache_limit_bytes()
            if limit is not None:
                kwargs["cache_limit_bytes"] = limit
            self._grammar_compiler = create_grammar_compiler(
                self._tokenizer,
                self._grammar_target_model(),
                **kwargs,
            )
            logger.info("GrammarCompiler initialized for %s", self._model_name)
        except Exception:
            from ..utils.install import get_install_method

            method = get_install_method()
            if self.model_type == "k2_horizon":
                logger.info(
                    "K2 tool grammar is unavailable; generating unconstrained "
                    "tool calls with normal API parsing. Install omlx[grammar] "
                    "to enable tool-name constraints."
                )
            elif method == "dmg":
                logger.warning(
                    "GrammarCompiler initialization failed for %s on the "
                    "DMG build. The bundle ships xgrammar against a torch "
                    "stub; this usually means the bundled xgrammar / tvm-"
                    "ffi version drifted past what the stub covers.",
                    self._model_name,
                )
            elif method == "homebrew":
                logger.info(
                    "Structured output requires xgrammar. "
                    "Reinstall with: brew reinstall omlx --with-grammar"
                )
            else:
                logger.info(
                    "Structured output requires xgrammar. "
                    "Install with: pip install 'omlx[grammar]'"
                )
        return self._grammar_compiler

    @property
    def grammar_compiler(self):
        """Lazily create and return a GrammarCompiler for this model."""
        if self._grammar_compiler is not None:
            return self._grammar_compiler
        lock = getattr(self, "_grammar_compiler_lock", None)
        if lock is not None:
            with lock:
                return _BatchedEngineBase._init_grammar_compiler(self)
        return _BatchedEngineBase._init_grammar_compiler(self)

    def active_request_count(self) -> int:
        engine_core = getattr(self, "_engine", None)
        if engine_core is not None:
            inner = getattr(engine_core, "engine", None)
            if inner is not None:
                return len(getattr(inner, "_output_collectors", {}))
        return 0

    def has_active_requests(self) -> bool:
        return self.active_request_count() > 0

    def get_cache_stats(self) -> dict[str, Any] | None:
        if self._engine:
            return self._engine.get_cache_stats()
        return None

    async def abort_request(
        self,
        request_id: str,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        """Abort one live request; False when it is unknown or already finished."""
        core = self._engine.engine if self._engine else None
        if (
            core is None
            or request_id not in core._output_collectors
            or request_id in core._finished_at
        ):
            return False
        return await core.abort_request(
            request_id, reason=reason, error_code=error_code
        )

    async def abort_all_requests(
        self,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> int:
        if self._engine and self._engine.engine:
            return await self._engine.engine.abort_all_requests(
                reason=reason,
                error_code=error_code,
            )
        return 0

    @staticmethod
    def _pop_specprefill_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Pop per-request prompt overrides out of ``kwargs``."""
        specprefill_kwargs: dict[str, Any] = {}
        for key in (
            "specprefill",
            "specprefill_keep_pct",
            "specprefill_threshold",
            "specprefill_system_end",
            "generation_prompt_text",
            "generation_prompt_persists",
            "system_prefix_ids",
        ):
            if kwargs.get(key) is not None:
                specprefill_kwargs[key] = kwargs.pop(key)
        return specprefill_kwargs

    def _render_specprefill_non_system_prompt(
        self,
        non_system: list[dict[str, Any]],
        template_tools: Any,
        ct_kwargs: dict[str, Any] | None,
    ) -> str:
        raise NotImplementedError

    def _inject_specprefill_system_end(
        self,
        messages: list[dict[str, Any]],
        prompt: str | list[int],
        kwargs: dict[str, Any],
        *,
        template_tools: Any = None,
        ct_kwargs: dict[str, Any] | None = None,
        full_prompt_token_count: int | None = None,
    ) -> None:
        """Compute the system-prompt token boundary and add it to ``kwargs``."""
        enabled = kwargs.get("specprefill")
        if enabled is None:
            enabled = getattr(
                getattr(self, "_model_settings", None), "specprefill_enabled", False
            )
        if not enabled:
            return
        non_system = [
            m for m in messages if m.get("role") not in ("system", "developer")
        ]
        if len(non_system) < len(messages) and non_system:
            try:
                non_system_prompt = self._render_specprefill_non_system_prompt(
                    non_system, template_tools, ct_kwargs
                )
                if full_prompt_token_count is not None:
                    full_tokens = full_prompt_token_count
                elif isinstance(prompt, str):
                    full_tokens = len(self._tokenizer.encode(prompt))
                else:
                    full_tokens = len(prompt)
                non_system_tokens = len(self._tokenizer.encode(non_system_prompt))
                system_end = full_tokens - non_system_tokens
                if system_end > 0:
                    kwargs["specprefill_system_end"] = system_end
            except Exception as e:
                logger.debug(f"SpecPrefill: system_end calc failed: {e}")

    def _prepare_k2_tool_grammar(self, tools, kwargs) -> None:
        if self.model_type == "k2_horizon" and tools:
            from ..api.tool_calling import convert_tools_for_template
            from ..patches.k2_horizon.tool_grammar import compile_tool_grammar

            kwargs["compiled_grammar"] = compile_tool_grammar(
                self.grammar_compiler,
                convert_tools_for_template(tools),
                kwargs.get("compiled_grammar"),
            )

    async def _prepare_k2_tool_grammar_off_loop(
        self, tools: list[dict] | None, kwargs: dict
    ) -> None:
        if self.model_type != "k2_horizon" or not tools:
            return
        await asyncio.to_thread(self._prepare_k2_tool_grammar, tools, kwargs)

    def _repetition_context_size(self, kwargs: dict[str, Any]) -> int | None:
        return kwargs.get("repetition_context_size")

    def _build_sampling_params(
        self,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        stop: list[str] | None,
        kwargs: dict[str, Any],
        stop_token_ids: list[int] | None = None,
    ) -> Any:
        from ..request import SamplingParams

        sp_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "xtc_probability": kwargs.get("xtc_probability", 0.0),
            "xtc_threshold": kwargs.get("xtc_threshold", 0.1),
            "repetition_penalty": repetition_penalty,
            "repetition_context_size": self._repetition_context_size(kwargs),
            "no_repeat_ngram_size": kwargs.get("no_repeat_ngram_size", 0),
            "ngram_window": kwargs.get("ngram_window", 0),
            "presence_penalty": presence_penalty,
            "frequency_penalty": kwargs.get("frequency_penalty", 0.0),
            "stop": stop or [],
            "ignore_eos": bool(kwargs.get("ignore_eos", False)),
            "thinking_budget": kwargs.get("thinking_budget", None),
            "compiled_grammar": kwargs.get("compiled_grammar", None),
            "seed": kwargs.get("seed", None),
            "stop_skips_reasoning": kwargs.get("stop_skips_reasoning", False),
            "logits_observer": kwargs.get("logits_observer"),
            "logprobs": bool(kwargs.get("logprobs", False)),
            "top_logprobs": kwargs.get("top_logprobs"),
            "logit_bias": kwargs.get("logit_bias"),
        }
        if stop_token_ids is not None:
            sp_kwargs["stop_token_ids"] = stop_token_ids
        return SamplingParams(**sp_kwargs)

    def _to_generation_output(
        self, output: Any, *, streaming: bool = False
    ) -> GenerationOutput:
        from ..api.utils import clean_special_tokens

        text = clean_special_tokens(
            output.output_text, getattr(self, "_tokenizer", None)
        )
        if not streaming:
            return GenerationOutput(
                text=text,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                matched_stop_sequence=getattr(output, "matched_stop_sequence", None),
                tool_calls=output.tool_calls,
                logprobs=output.logprobs,
                cached_tokens=output.cached_tokens,
                first_token_at=output.first_token_at,
            )
        return GenerationOutput(
            text=text,
            new_text=output.new_text,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finished=output.finished,
            finish_reason=output.finish_reason,
            matched_stop_sequence=getattr(output, "matched_stop_sequence", None),
            tool_calls=output.tool_calls,
            logprobs=output.logprobs,
            cached_tokens=output.cached_tokens,
            generated_at=getattr(output, "generated_at", None),
            generated_until=getattr(output, "generated_until", None),
            first_token_at=getattr(output, "first_token_at", None),
            benchmark_prefill_chunks=(
                list(chunks)
                if (chunks := getattr(output, "benchmark_prefill_chunks", []))
                else []
            ),
            benchmark_requested_steps=(
                list(steps)
                if (steps := getattr(output, "benchmark_requested_steps", []))
                else []
            ),
            benchmark_boundary_enabled=bool(
                getattr(output, "benchmark_boundary_enabled", False)
            ),
            benchmark_cache_block_size=int(
                getattr(output, "benchmark_cache_block_size", 0) or 0
            ),
        )

    async def _stream_core_outputs(
        self,
        *,
        prompt: str | list[int],
        sampling_params: Any,
        tools: list[dict] | None,
        specprefill_kwargs: dict[str, Any],
        kwargs: dict[str, Any],
        log_tag: str,
        extra_add_request_kwargs: dict[str, Any] | None = None,
    ) -> AsyncIterator[GenerationOutput]:
        engine = self._engine
        if "lora_adapter" in kwargs:
            effective_lora = kwargs.pop("lora_adapter")
        else:
            effective_lora = getattr(self._model_settings, "lora_adapter", None)
        lora_cache_keys = self.lora_cache_keys_for(effective_lora)
        request_id = await engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=kwargs.pop("_request_id", None),
            tools=tools,
            skip_cache_store=bool(kwargs.get("skip_cache_store", False)),
            bypass_prefix_cache=bool(kwargs.get("bypass_prefix_cache", False)),
            preserve_reasoning=bool(kwargs.get("preserve_reasoning", False)),
            benchmark_trace=bool(kwargs.get("benchmark_trace", False)),
            benchmark_ane_sequence_length=int(
                kwargs.get("benchmark_ane_sequence_length", 0) or 0
            ),
            lora_adapter=effective_lora,
            lora_cache_keys=lora_cache_keys,
            **(extra_add_request_kwargs or {}),
            **specprefill_kwargs,
        )

        finished_normally = False
        try:
            async for output in engine.stream_outputs(request_id):
                if output.finished:
                    finished_normally = True
                yield self._to_generation_output(output, streaming=True)
        except GeneratorExit:
            logger.info(f"[{log_tag}] GeneratorExit caught for request {request_id}")
        finally:
            if not finished_normally:
                logger.info(
                    f"[{log_tag}] Aborting request {request_id} (finished_normally={finished_normally})"
                )
                await engine.abort_request(request_id)

    def _prepare_template_kwargs_hook(
        self,
        template_kwargs: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        is_partial: bool,
    ) -> None:
        pass

    def _on_missing_chat_template(
        self,
        exc: ValueError,
        messages: list[dict[str, Any]],
        is_partial: bool,
        add_generation_prompt: bool,
    ) -> str:
        raise exc

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
    ) -> str:
        from ..api.utils import detect_and_strip_partial
        from ..model_settings import sanitize_chat_template_kwargs
        from ..reasoning_effort import (
            apply_chat_template_with_reasoning_effort_fallback,
        )

        if not hasattr(self._tokenizer, "apply_chat_template"):
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            return prompt + "\nassistant:"

        if is_partial is None:
            is_partial = detect_and_strip_partial(messages)
        else:
            for msg in messages:
                msg.pop("partial", None)
        if add_generation_prompt is None:
            add_generation_prompt = not is_partial
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if is_partial:
            template_kwargs["continue_final_message"] = True
        if tools:
            template_kwargs["tools"] = tools
        if self._enable_thinking is not None:
            template_kwargs["enable_thinking"] = self._enable_thinking
        safe_ct_kwargs = sanitize_chat_template_kwargs(chat_template_kwargs)
        if safe_ct_kwargs:
            template_kwargs.update(safe_ct_kwargs)

        self._prepare_template_kwargs_hook(template_kwargs, messages, tools, is_partial)

        try:
            return apply_chat_template_with_reasoning_effort_fallback(
                self._tokenizer,
                messages,
                template_kwargs,
                is_harmony=self.model_type == "gpt_oss",
            )
        except TypeError:
            if safe_ct_kwargs:
                for key in safe_ct_kwargs:
                    template_kwargs.pop(key, None)
            template_kwargs.pop("tools", None)
            template_kwargs.pop("enable_thinking", None)
            return self._tokenizer.apply_chat_template(messages, **template_kwargs)
        except ValueError as exc:
            return self._on_missing_chat_template(
                exc, messages, is_partial, add_generation_prompt
            )
        except Exception as e:
            logger.error(f"Chat template rendering failed: {e}")
            raise

    def _populate_chat_prompt_metadata(
        self,
        messages: list[dict[str, Any]],
        template_tools: Any,
        ct_kwargs: dict[str, Any] | None,
        partial: bool | None,
        kwargs: dict[str, Any],
    ) -> None:
        generation_prompt, persists = self._generation_prompt_text(ct_kwargs, partial)
        if generation_prompt:
            kwargs["generation_prompt_text"] = generation_prompt
            kwargs["generation_prompt_persists"] = persists
        system_prefix = self._system_prefix_ids(messages, template_tools, ct_kwargs)
        if system_prefix:
            kwargs["system_prefix_ids"] = system_prefix

    def _prepare_chat_prompt_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return messages

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        """Count prompt tokens for chat messages after applying chat template."""
        _, token_ids = self.prepare_chat_prompt(
            messages, tools, chat_template_kwargs, is_partial
        )
        return len(token_ids)

    def prepare_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
        *,
        _messages_prepared: bool = False,
    ) -> tuple[str, list[int]]:
        """Render and tokenize a chat prompt for reuse within one request."""
        from ..api.tool_calling import convert_tools_for_template
        from ..patches.ernie5_5.processing import TokenizedPrompt
        from ..utils.prefix_tokens import encode_prompt

        if not _messages_prepared:
            messages = self._prepare_chat_prompt_messages(messages)
        template_tools = convert_tools_for_template(tools) if tools else None
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
        )
        if isinstance(prompt, TokenizedPrompt):
            return prompt, list(prompt.token_ids)
        if add_special_tokens is None:
            return prompt, encode_prompt(
                self._tokenizer, getattr(self, "_prefix_tokens", None), prompt
            )
        return prompt, list(
            self._tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        )

    async def preflight_completion(
        self,
        prompt: str,
        request_id: str | None = None,
        prompt_token_ids: list[int] | None = None,
        **kwargs,
    ) -> None:
        """Early prefill memory check for plain /v1/completions calls."""
        if not self._loaded:
            await self.start()
        if prompt_token_ids is not None:
            num_tokens = len(prompt_token_ids)
        else:
            try:
                tokenizer = self._tokenizer
                if tokenizer is None:
                    raise RuntimeError("tokenizer is not loaded")
                num_tokens = len(tokenizer.encode(prompt))
            except Exception as e:
                logger.warning(
                    "%s.preflight_completion: tokenizer.encode raised %s; "
                    "skipping prefill memory check, real completion path will "
                    "surface the error",
                    type(self).__name__,
                    type(e).__name__,
                )
                return
        scheduler = getattr(getattr(self._engine, "engine", None), "scheduler", None)
        if scheduler is None:
            _warn_scheduler_unreachable_once(self, "preflight_completion")
            return
        await self._preflight_or_raise_with_eviction(
            scheduler, num_prompt_tokens=num_tokens, request_id=request_id
        )

    async def _apply_moe_expert_offload(
        self, model: Any, loop: asyncio.AbstractEventLoop
    ) -> tuple[int, Any, Any, Any, Any]:
        from omlx.engine_core import get_mlx_executor

        moe_offload_wrapped = 0
        offload_stats = offload_release = offload_restore = offload_releasable = None
        if getattr(self._model_settings, "moe_expert_offload_enabled", False):
            from ..patches.moe_expert_offload import (
                apply_moe_expert_offload,
                materialize_offload_state,
                moe_offload_caches,
                moe_offload_stats,
                releasable_moe_offload_bytes,
                release_moe_offload_slots,
                restore_moe_offload_slots,
            )

            fraction = float(
                getattr(
                    self._model_settings,
                    "moe_expert_offload_resident_fraction",
                    0.25,
                )
            )
            moe_offload_wrapped = await loop.run_in_executor(
                get_mlx_executor(),
                functools.partial(
                    apply_moe_expert_offload,
                    mtp_resident=bool(
                        getattr(self._model_settings, "mtp_enabled", False)
                    ),
                ),
                model,
                self._model_name,
                fraction,
            )
            if moe_offload_wrapped:
                await loop.run_in_executor(
                    get_mlx_executor(), materialize_offload_state, model
                )
                caches = moe_offload_caches(model)
                offload_stats = functools.partial(moe_offload_stats, caches=caches)
                offload_release = functools.partial(release_moe_offload_slots, caches)
                offload_restore = functools.partial(restore_moe_offload_slots, caches)
                offload_releasable = functools.partial(
                    releasable_moe_offload_bytes, caches
                )
        return (
            moe_offload_wrapped,
            offload_stats,
            offload_release,
            offload_restore,
            offload_releasable,
        )

    async def _apply_post_offload_weight_transforms(
        self,
        model: Any,
        loop: asyncio.AbstractEventLoop,
        moe_offload_wrapped: int,
        *,
        free_t5: bool = False,
        apply_adapter_fn: Any = None,
    ) -> None:
        from omlx.engine_core import get_mlx_executor

        from ..utils.model_loading import apply_activation_fp16, materialize_lazy_state

        await loop.run_in_executor(get_mlx_executor(), materialize_lazy_state, model)
        await loop.run_in_executor(
            get_mlx_executor(), apply_activation_fp16, model, self._model_settings
        )
        if free_t5:
            try:
                from ..patches.bonsai_t5_load import free_t5_biases

                freed = await loop.run_in_executor(
                    get_mlx_executor(), free_t5_biases, model
                )
                if freed > 0:
                    logger.info(
                        "t5 bias tensors freed: %.0f MB recovered", freed / 1e6
                    )
            except Exception:
                logger.debug("t5 bias free skipped", exc_info=True)

        lora_paths: list[str] = []
        initial_adapters = getattr(self, "_initial_lora_adapters", None) or ()
        for candidate in initial_adapters:
            if candidate and candidate not in lora_paths:
                lora_paths.append(candidate)
        lora_path = getattr(self._model_settings, "lora_adapter", None)
        if lora_path and lora_path not in lora_paths:
            lora_paths.insert(0, lora_path)

        if apply_adapter_fn is not None and lora_path:
            wrapped = await loop.run_in_executor(
                get_mlx_executor(), apply_adapter_fn, model, lora_path
            )
            logger.info("LoRA adapter %s: %d projections", lora_path, wrapped)
        else:
            from ..lora_adapters import AdapterSwitch

            def _init_adapter_switch() -> tuple[AdapterSwitch, dict[str, str]]:
                switch = AdapterSwitch(model)
                failures: dict[str, str] = {}
                for path in lora_paths:
                    try:
                        count = switch.load(path)
                        logger.info(
                            "LoRA adapter %s staged lazily (%d projections)",
                            path,
                            count,
                        )
                    except Exception as exc:
                        if path == lora_path:
                            raise
                        failures[path] = str(exc)
                        logger.warning(
                            "Shared LoRA adapter %s failed to load: %s", path, exc
                        )
                return switch, failures

            switch, failures = await loop.run_in_executor(
                get_mlx_executor(), _init_adapter_switch
            )
            self._adapter_switch = switch
            self._adapter_load_failures = failures

        if moe_offload_wrapped:
            logger.info(
                "moe expert offload active (%d layers): skipping gate/up fusion",
                moe_offload_wrapped,
            )
        elif (
            getattr(self._model_settings, "moe_gate_up_fusion_enabled", True)
            is not False
        ):
            try:
                from ..patches.moe_gate_up_fusion import apply_moe_gate_up_fusion

                await loop.run_in_executor(
                    get_mlx_executor(), apply_moe_gate_up_fusion, model
                )
            except Exception:
                logger.debug("MoE gate+up fusion not applied", exc_info=True)

    def _qwen_ane_prefill_kwargs(
        self,
        ane_fraction: float,
        requested_seq_len: int,
        *,
        install_dispatch: bool,
        packed_projections: bool,
    ) -> dict[str, Any]:
        s = self._model_settings
        cpu_on = bool(getattr(s, "qwen35_ane_prefill_cpu_enabled", False))
        fused_down = getattr(s, "qwen35_ane_prefill_fused_down", False)
        kwargs: dict[str, Any] = {
            "sequence_length": requested_seq_len,
            "tail_padding_min_tokens": int(
                getattr(s, "qwen35_ane_prefill_tail_padding_min_tokens", 0) or 0
            ),
            "fraction": ane_fraction,
            "max_layers": getattr(s, "qwen35_ane_prefill_max_layers", 64),
            "gdn": getattr(s, "qwen35_ane_prefill_gdn", True),
            "gdn_fraction": getattr(s, "qwen35_ane_prefill_gdn_fraction", 0.50),
            "gdn_max_layers": getattr(s, "qwen35_ane_prefill_gdn_max_layers", 48),
            "dual_ane": getattr(s, "qwen35_ane_prefill_dual_ane", True),
            "ane_down_fraction": ane_fraction if fused_down else 0.0,
            "fused_down": fused_down,
            "cpu_fraction": (
                getattr(s, "qwen35_ane_prefill_cpu_fraction", 0.135) if cpu_on else 0.0
            ),
            "cpu_down_fraction": (
                getattr(s, "qwen35_ane_prefill_cpu_down_fraction", 0.0)
                if cpu_on
                else 0.0
            ),
            "cpu_gdn_fraction": (
                getattr(s, "qwen35_ane_prefill_cpu_gdn_fraction", 0.0)
                if cpu_on
                else 0.0
            ),
            "cpu_threads": getattr(s, "qwen35_ane_prefill_cpu_threads", 8),
            "cpu_shared_resource": getattr(
                s, "qwen35_ane_prefill_cpu_shared_resource", True
            ),
            "causal_pipeline": bool(
                getattr(s, "qwen35_ane_prefill_causal_pipeline", False)
            ),
            "attn_mlp_fraction": getattr(
                s, "qwen35_ane_prefill_attn_mlp_fraction", None
            ),
            "attn_q_gate": bool(getattr(s, "qwen35_ane_prefill_attn_q_gate", False)),
        }
        if not install_dispatch:
            kwargs["install_dispatch"] = False
        if packed_projections:
            kwargs["packed_projections"] = True
        return kwargs

    def _apply_common_attention_and_moe_patches(self) -> None:
        s = self._model_settings
        for setting, default, mod_path, fn_names, label in (
            (
                "sdpa256_prefill_enabled",
                True,
                "..patches.sdpa256_attention",
                ("apply_sdpa256_attention_patch",),
                "sdpa256 attention",
            ),
            (
                "fa256_steel_prefill_enabled",
                True,
                "..patches.qwen35_fa256_attention",
                ("apply_qwen35_fa256_attention_patch",),
                "Qwen FA-256 steel",
            ),
            (
                None,
                True,
                "..patches.qwen35_moe_router",
                ("apply_qwen35_moe_router_patch",),
                "Qwen MoE router",
            ),
            (
                "qwen35_moe_weighted_sum_enabled",
                True,
                "..patches.qwen35_moe_weighted_sum",
                ("apply_qwen35_moe_weighted_sum_patch",),
                "Qwen MoE weighted-sum",
            ),
            (
                "qwen35_ragged_decode_fallback_enabled",
                True,
                "..patches.qwen35_ragged_decode",
                ("apply_qwen35_ragged_decode_patch",),
                "qwen3_5 ragged decode",
            ),
        ):
            if setting is not None and getattr(s, setting, default) is False:
                continue
            try:
                import importlib

                mod = importlib.import_module(mod_path, package=__package__)
                for fn_name in fn_names:
                    getattr(mod, fn_name)()
            except Exception:
                logger.debug("%s patch not applied", label, exc_info=True)

    def _apply_gdn_prefill_patch(self) -> None:
        gdn_prefill_enabled = getattr(
            self._model_settings,
            "gdn_prefill_enabled",
            getattr(self._model_settings, "gdn_chunked_prefill_enabled", True),
        )
        if gdn_prefill_enabled is False:
            return
        try:
            from ..patches.qwen35_gdn_chunked import apply_qwen35_gdn_prefill_patch

            apply_qwen35_gdn_prefill_patch()
        except Exception:
            logger.debug("GDN prefill patch not applied", exc_info=True)

    @property
    def adapter_switch(self) -> Any:
        """The lazy AdapterSwitch managing shared LoRA adapters on this engine."""
        return getattr(self, "_adapter_switch", None)

    @property
    def adapter_load_failures(self) -> dict[str, str]:
        """Per-adapter load failures recorded during lazy staging or sync."""
        return dict(getattr(self, "_adapter_load_failures", None) or {})

    def _resolve_scheduler(self) -> Any:
        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None:
            return scheduler
        return getattr(
            getattr(getattr(self, "_engine", None), "engine", None), "scheduler", None
        )

    def _active_lora_adapter_paths(self) -> tuple[str, ...] | None:
        """Snapshot adapter paths referenced by active scheduler batches."""
        scheduler = self._resolve_scheduler()
        if scheduler is None:
            return None
        helper = getattr(scheduler, "_active_adapter_paths", None)
        if callable(helper):
            return tuple(helper() or ())
        paths: list[str] = []
        running = getattr(scheduler, "running", None) or {}
        running_values = running.values() if isinstance(running, dict) else running
        for request in list(running_values):
            path = getattr(request, "lora_adapter", None)
            if path and path not in paths:
                paths.append(path)
        for request in list(getattr(scheduler, "prefilling", None) or ()):
            path = getattr(request, "lora_adapter", None)
            if path and path not in paths:
                paths.append(path)
        return tuple(paths)

    async def sync_lora_adapters(
        self, paths: list[str] | tuple[str, ...] | set[str]
    ) -> dict[str, str]:
        """Synchronize loaded LoRA adapters on the resident AdapterSwitch without reloading."""
        switch = getattr(self, "_adapter_switch", None)
        if switch is None:
            return {}
        from omlx.engine_core import get_mlx_executor

        protected = self._active_lora_adapter_paths()
        from ..lora_adapters import AdapterSwitch

        def _sync() -> dict[str, str]:
            if isinstance(switch, AdapterSwitch):
                return switch.sync(list(paths), protected_paths=protected)
            return dict(switch.sync(list(paths)))

        loop = asyncio.get_running_loop()
        failures: dict[str, str] = dict(
            await loop.run_in_executor(get_mlx_executor(), _sync)
        )
        self._adapter_load_failures = failures
        return dict(failures)

    def lora_cache_keys_for(self, adapter_path: str | None) -> tuple[str, ...] | None:
        """Return cache isolation key tuple for ``adapter_path`` on this engine, or None for base."""
        if not adapter_path:
            return None
        switch = getattr(self, "_adapter_switch", None)
        if switch is not None:
            key = switch.cache_key(adapter_path)
            if key is not None:
                return (key,)
        from ..lora_adapters import fingerprint

        try:
            return (f"lora:{fingerprint(adapter_path)}",)
        except Exception:
            return (f"lora:{adapter_path}",)

    def _wire_scheduler_offload_and_tq(
        self,
        scheduler: Any,
        offload_hooks: tuple[Any, Any, Any, Any],
        *,
        tq_warn_glm5: bool = False,
        tq_log_label: str = "KV cache compression enabled",
        packs_own_kv: bool = False,
    ) -> None:
        offload_stats, offload_release, offload_restore, offload_releasable = (
            offload_hooks
        )
        scheduler.moe_offload_stats = offload_stats
        scheduler.moe_offload_release = offload_release
        scheduler.moe_offload_restore = offload_restore
        scheduler.moe_offload_releasable = offload_releasable
        if getattr(self, "_adapter_switch", None) is not None and hasattr(
            scheduler, "set_adapter_switch"
        ):
            scheduler.set_adapter_switch(self._adapter_switch)
        if self._model_settings is None:
            return
        tq_enabled = getattr(self._model_settings, "turboquant_kv_enabled", False)
        if tq_enabled and tq_warn_glm5 and self.model_type == "glm5_next":
            logger.warning(
                "TurboQuant KV cache is not supported for GLM-5.3-Flash's "
                "composite latent/indexer cache; using the native cache layout"
            )
            tq_enabled = False
        if tq_enabled and not packs_own_kv:
            from ..patches.turboquant_attention import apply_turboquant_attention_patch

            apply_turboquant_attention_patch()
            tq_bits = float(getattr(self._model_settings, "turboquant_kv_bits", 4))
            scheduler._turboquant_kv_bits = tq_bits
            scheduler._turboquant_kv_scheme = getattr(
                self._model_settings, "turboquant_kv_scheme", "turboquant"
            )
            scheduler._turboquant_skip_last = getattr(
                self._model_settings, "turboquant_skip_last", True
            )
            inferred = scheduler._infer_live_layer_cache_types()
            if inferred is not None and inferred[1] is None:
                logger.warning(
                    "KV cache compression (%s, %s bits) is not supported "
                    "for this model's cache layout; using the native cache layout",
                    scheduler._turboquant_kv_scheme,
                    tq_bits,
                )
                scheduler._turboquant_kv_bits = None
            else:
                logger.info(
                    "%s: %s, %s bits",
                    tq_log_label,
                    scheduler._turboquant_kv_scheme,
                    tq_bits,
                )
            scheduler._set_model_info_for_monitor()

    @staticmethod
    def _release_ane_on_stop(model: Any) -> None:
        if model is None:
            return
        try:
            from ..patches.qwen35_ane_prefill import release_qwen35_ane_prefill

            released, programs = release_qwen35_ane_prefill(model)
            if released:
                logger.info(
                    "Released %d ANE prefill module state(s) (%d program(s)) "
                    "on engine stop",
                    released,
                    programs,
                )
        except Exception:
            logger.warning(
                "ANE prefill state release failed during stop", exc_info=True
            )
