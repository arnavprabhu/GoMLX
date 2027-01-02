# SPDX-License-Identifier: Apache-2.0
"""HuggingFace model downloader for oMLX admin panel.

Downloads models with huggingface_hub's snapshot_download, filesystem-based
progress polling fed by disk allocation and xet wire bytes, and an isolated
HTTP retry for xet transport failures. The task queue persists beside
settings.json so a restart resumes interrupted downloads.
"""

import asyncio
import errno
import fcntl
import functools
import glob
import json
import logging
import os
import re
import shutil
import signal
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub._local_folder import read_download_metadata
from huggingface_hub.utils import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    filter_repo_objects,
)
from huggingface_hub.utils import tqdm as _hf_tqdm

# Private-module imports (also read_download_metadata above); the pyproject floor
# (huggingface-hub>=1.19.0) guarantees them. Re-verify both when bumping the hub.
from huggingface_hub.utils._xet import abort_xet_session

from .. import gguf
from ..model_discovery import discover_models
from ..utils.formatting import format_bytes
from ._disk_preflight import (
    InsufficientDiskSpaceError,
    check_disk_space,
    same_volume,
)
from ._path_confinement import resolve_confined_model_path

logger = logging.getLogger(__name__)

# Timeout for HuggingFace API calls (seconds).
# Prevents server from hanging when HF is unreachable.
_HF_API_TIMEOUT = 10

# Seconds with no disk or wire activity before considering the download
# stalled.
_STALL_TIMEOUT = 300

# A separate first-activity deadline catches xet token/CAS hangs that never
# move the wire counter or create a payload file. Once any payload activity
# is observed, the more tolerant stall timeout above applies so slow but
# active connections are left alone.
_STARTUP_STALL_TIMEOUT = 120

_PROGRESS_POLL_INTERVAL = 0.5
_SUBPROCESS_TERMINATE_TIMEOUT = 5

# Seconds between xet aborts while a cancelled download's worker unwinds.
_REAP_INTERVAL = 0.5

# Seconds of byte-count history the reported speed averages over.
_SPEED_WINDOW = 1.0

# Seconds of byte-count history the ETA averages over.
_ETA_WINDOW = 60.0

# Seconds of transfer before the ETA shows; the slow start reads as hours.
_ETA_WARMUP = 10.0


class _SlidingRate:
    """Mean bytes/second over a sliding window of cumulative byte samples."""

    def __init__(self, window: float = _SPEED_WINDOW) -> None:
        self.window = window
        self._samples: deque[tuple[float, float]] = deque()

    def _record(self, total: float, now: float) -> float:
        self._samples.append((now, float(total)))
        # Keep one sample older than the window as the anchor.
        while len(self._samples) > 2 and self._samples[1][0] < now - self.window:
            self._samples.popleft()
        if len(self._samples) < 2:
            return 0.0
        start_t, start_b = self._samples[0]
        end_t, end_b = self._samples[-1]
        span = end_t - start_t
        if span <= 0:
            return 0.0
        return (end_b - start_b) / span


class _SpeedMeter(_SlidingRate):
    """Bytes/second from per-file allocated-block growth between walks.

    Only growth of a path seen in the previous walk counts, so files that
    appear at full size (resume, partial walk) do not read as a spike.
    """

    def __init__(self, window: float = _SPEED_WINDOW) -> None:
        super().__init__(window)
        self._prev: dict[str, int] = {}

    def add(self, files: dict, now: float | None = None) -> float:
        """Record a per-file sample and return the mean rate over the window."""
        now = time.monotonic() if now is None else now
        growth = 0
        prev = self._prev
        for path, allocated in files.items():
            before = prev.get(path)
            if before is not None and allocated > before:
                growth += allocated - before
        # Replace, not merge: vanished paths drop their baseline.
        self._prev = dict(files)
        total = (self._samples[-1][1] if self._samples else 0.0) + growth
        return self._record(total, now)


_NON_XET_WORKER_MODULE = "omlx._hf_download_worker"

_XET_ERROR_MARKERS = (
    "cas service error",
    "cas client",
    "hf_xet",
    "reqwestmiddleware",
    "xet-read-token",
    "xet storage",
    "/xet-",
)

# Cache of (configured_endpoint -> resolved_endpoint) so we only probe each
# endpoint once per process lifetime. Mirrors like hf-mirror.com permanently
# 308-redirect to huggingface.co when accessed from IPs outside their region;
# huggingface_hub does NOT follow those cross-origin 308s during HEAD probes,
# so downloads fail. We resolve the redirect chain upfront and pin HfApi to
# the final origin.
_endpoint_resolution_cache: dict[str, str] = {}


def _resolve_endpoint(endpoint: str) -> str:
    """Follow permanent (301/308) cross-origin redirects on `endpoint`.

    Returns the final origin (scheme://host[:port]) the endpoint resolves to.
    Used to work around `huggingface_hub`'s inability to follow cross-origin
    308 redirects during file-download HEAD probes.

    Probes a known-stable HF API path (`/api/models/gpt2`) with HEAD; if the
    server returns a 301/308 with a Location pointing at a different host,
    the redirected origin is returned (and cached). Network errors fall back
    to the original endpoint.
    """
    endpoint = endpoint.rstrip("/")
    if endpoint in _endpoint_resolution_cache:
        return _endpoint_resolution_cache[endpoint]

    try:
        import httpx
    except ImportError:
        return endpoint

    probe = f"{endpoint}/api/models/gpt2"
    original_host = urlparse(endpoint).netloc
    resolved = endpoint
    try:
        with httpx.Client(follow_redirects=False, timeout=5.0) as client:
            r = client.head(probe)
            # Walk up to 3 permanent hops; stop on first non-permanent status.
            hops = 0
            current_url = probe
            while r.status_code in (301, 308) and "location" in r.headers:
                hops += 1
                if hops > 3:
                    break
                location = r.headers["location"]
                if location.startswith("/"):
                    # Relative redirect — same origin, no rewrite needed.
                    break
                target = urlparse(location)
                if not target.netloc:
                    break
                if target.netloc != original_host:
                    # Cross-origin permanent redirect: rewrite the endpoint.
                    port = f":{target.port}" if target.port else ""
                    resolved = f"{target.scheme}://{target.hostname}{port}"
                    original_host = target.netloc
                current_url = location
                r = client.head(current_url)
    except Exception as e:  # noqa: BLE001 — probe is best-effort
        logger.debug(f"HF endpoint probe failed for {endpoint}: {e}")
        return endpoint

    if resolved != endpoint:
        logger.info(
            f"HuggingFace endpoint {endpoint} permanently redirects to "
            f"{resolved}; using resolved origin for downloads."
        )
    _endpoint_resolution_cache[endpoint] = resolved
    return resolved


class _DownloadCancelled(Exception):
    """Raised inside the download thread to interrupt a cancelled download."""


class _DownloadStalledError(RuntimeError):
    """Raised when a monitored transfer stops making observable progress."""

    def __init__(self, *, transport: str, phase: str, timeout: float):
        self.transport = transport
        self.phase = phase
        self.timeout = timeout
        if phase == "startup":
            detail = "no initial download activity"
        else:
            detail = "no download progress"
        super().__init__(f"{transport} download stalled: {detail} for {timeout:g}s")


class _NonXetDownloadError(RuntimeError):
    """Raised when the isolated HTTP fallback process fails."""


class _MissingFilesError(ValueError):
    """Raised when selected files are not in the repository."""


class _UnsupportedRepoError(ValueError):
    """Raised for a repository no engine oMLX runs can load."""


def _unsupported_repo_reason(model_info) -> str | None:
    if getattr(model_info, "library_name", None) != "splash":
        return None
    card = getattr(model_info, "card_data", None)
    base = getattr(card, "base_model", None) or []
    base = [base] if isinstance(base, str) else list(base)
    mlx = next((name for name in base if name.startswith("mlx-community/")), None)
    instead = mlx or "an MLX or GGUF checkpoint of the model"
    return (
        "This is a Splash package, a prebuilt format Splash stopped loading in "
        f"1.3.1. Download {instead} instead."
    )


def _check_selected_files(task: "DownloadTask", model_info) -> None:
    siblings = getattr(model_info, "siblings", None)
    if not task.files or not isinstance(siblings, (list, tuple)):
        return
    names = {getattr(sibling, "rfilename", None) for sibling in siblings}
    missing = [name for name in task.files if name not in names]
    if missing:
        raise _MissingFilesError(
            f"Not in repository '{task.repo_id}': {', '.join(missing)}"
        )


@dataclass(frozen=True)
class _DownloadActivity:
    """Filesystem signals used to distinguish slow transfers from stalls."""

    file_count: int = 0
    logical_size: int = 0
    allocated_size: int = 0
    latest_mtime_ns: int = 0
    # Per-file allocated bytes for _SpeedMeter.
    files: dict = field(default_factory=dict)


def _is_xet_transport_error(error: BaseException) -> bool:
    """Return whether an exception identifies the xet/CAS transport path."""
    if isinstance(
        error,
        (
            _DownloadCancelled,
            _DownloadStalledError,
            GatedRepoError,
            RepositoryNotFoundError,
        ),
    ):
        return False
    if isinstance(error, OSError) and error.errno in {
        errno.EACCES,
        errno.ENOSPC,
        errno.EROFS,
    }:
        return False
    detail = f"{type(error).__name__}: {error}".lower()
    return any(marker in detail for marker in _XET_ERROR_MARKERS)


class _WireCounter:
    """Cumulative network bytes from xet's transfer progress bar.

    During xet's fetch phase bytes arrive on the wire long before they are
    written to disk, so the disk meter alone reads 0 B/s.
    """

    __slots__ = ("_value", "_lock")

    def __init__(self) -> None:
        self._value = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> None:
        if n <= 0:
            return
        with self._lock:
            self._value += int(n)

    @property
    def value(self) -> int:
        with self._lock:
            return self._value


class _WireSpeedMeter(_SlidingRate):
    """Sliding-window bytes/second over a cumulative wire-byte counter."""

    def add(self, total: int, now: float | None = None) -> float:
        """Record a cumulative sample and return the mean rate over the window."""
        now = time.monotonic() if now is None else now
        return self._record(max(0.0, float(total)), now)


def _make_cancellable_tqdm(
    should_cancel: Callable[[], bool],
    on_wire_bytes: Callable[[int], None] | None = None,
) -> type:
    """Build a tqdm subclass that aborts the download when cancelled.

    huggingface_hub's http_get calls ``progress.update(len(chunk))`` once per
    downloaded chunk (DOWNLOAD_CHUNK_SIZE, 10MB). A running thread can't be
    force-stopped and snapshot_download takes no cancel token, so we cooperate
    from the progress callback: raising here unwinds the download thread
    cleanly within one chunk, releasing its buffers and connection.

    Note: this only interrupts the Python http_get path, which xet-less repos
    and mirror endpoints still use. On the xet path the Rust side defers a
    callback exception until the whole transfer finishes (issue #1322), so
    cancellation there is driven by ``abort_xet_session()`` instead; this
    class is kept as the raise-on-next-chunk backstop for http_get.

    When ``on_wire_bytes`` is given, increments of snapshot_download's xet
    transfer bar are passed to it. That bar is the only one whose format
    has no ``{total_fmt}``, so disk and file-count bars are not counted.
    """

    class _CancellableTqdm(_hf_tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            fmt = kwargs.get("bar_format")
            self._wire_bar = (
                on_wire_bytes is not None
                and isinstance(fmt, str)
                and "total_fmt" not in fmt
            )

        def update(self, n=1):
            if self._wire_bar and n:
                try:
                    on_wire_bytes(int(n))
                except Exception:  # noqa: BLE001 - metering must not break a transfer
                    logger.debug("wire-byte hook failed", exc_info=True)
            if should_cancel():
                raise _DownloadCancelled()
            return super().update(n)

    return _CancellableTqdm


def _get_hf_api() -> tuple[HfApi, str | None]:
    """Create HfApi instance with configured endpoint.

    Only the admin UI's `huggingface.endpoint` setting is honored here.
    When that's empty, return `HfApi()` with no explicit endpoint so
    `huggingface_hub` falls back to its own resolution (which already
    honors the `HF_ENDPOINT` env var). The configured endpoint, when
    present, is run through `_resolve_endpoint()` to follow permanent
    cross-origin redirects (e.g. hf-mirror.com → huggingface.co from
    non-CN IPs) so downstream HF library code sees a stable origin.

    Returns:
        Tuple of (HfApi instance, endpoint URL or None).
    """
    endpoint: str | None = None
    try:
        from ..settings import get_settings

        endpoint = get_settings().huggingface.endpoint or None
    except (RuntimeError, AttributeError):
        endpoint = None

    if endpoint:
        resolved = _resolve_endpoint(endpoint)
        return HfApi(endpoint=resolved), resolved
    return HfApi(), None


def _list_models_stale_token_fallback(api: HfApi, kwargs: dict) -> tuple[list, bool]:
    """Drain list_models, retrying anonymously when the stored token is rejected.

    huggingface_hub attaches the locally stored credential (HF_TOKEN env var or
    the hf auth login token file) to every request, so a stale token 401s even
    the public model listing (#2276, #2310). Listing needs no auth, so retry
    once with token=False and report the rejected token to the caller.
    """
    try:
        return list(api.list_models(**kwargs)), False
    except HfHubHTTPError as e:
        if e.response is None or e.response.status_code != 401:
            raise
        logger.warning(
            "HF model listing rejected the stored token (401): %s. "
            "Retrying anonymously.",
            e,
        )
        return list(api.list_models(token=False, **kwargs)), True


class DownloadStatus(StrEnum):
    """Status of a download task."""

    PENDING = "pending"
    DOWNLOADING = "downloading"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class DownloadTask:
    """Represents a single model download task."""

    task_id: str
    repo_id: str
    status: DownloadStatus = DownloadStatus.PENDING
    progress: float = 0.0
    total_size: int = 0
    downloaded_size: int = 0
    # Bytes/second over the last _SPEED_WINDOW; 0.0 when not transferring.
    speed_bps: float = 0.0
    # Bytes/second over the last _ETA_WINDOW. Never in to_dict().
    eta_speed_bps: float = 0.0
    error: str = ""
    # Request-supplied HF/MS token for restart resume. Never in to_dict().
    token: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    retry_count: int = 0
    # Repo paths to fetch; None fetches the whole repo.
    files: list[str] | None = None
    # Partial bytes on disk for failed/cancelled tasks, scanned once (None = not
    # scanned yet) so polling the task list never re-walks the directory.
    partial_bytes_on_disk: int | None = None

    def eta_seconds(self) -> int | None:
        """Seconds left at the _ETA_WINDOW rate, or None when unknown."""
        remaining = self.total_size - self.downloaded_size
        if self.total_size <= 0 or remaining <= 0 or self.eta_speed_bps <= 0:
            return None
        return round(remaining / self.eta_speed_bps)

    def to_dict(self) -> dict:
        """Serialize task to a JSON-compatible dict."""
        models = gguf.model_ids(self.files or [])
        return {
            "task_id": self.task_id,
            "repo_id": self.repo_id,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "total_size": self.total_size,
            "downloaded_size": self.downloaded_size,
            "speed_bps": round(self.speed_bps, 1),
            "eta_seconds": self.eta_seconds(),
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "retry_count": self.retry_count,
            "files": self.files,
            "gguf_files": list(models),
            "gguf_model_id": next(iter(models.values()), None),
            "partial_bytes_on_disk": (
                int(self.partial_bytes_on_disk or 0)
                if self.status
                in (
                    DownloadStatus.FAILED,
                    DownloadStatus.CANCELLED,
                    DownloadStatus.PAUSED,
                )
                else 0
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DownloadTask":
        """Rebuild a persisted task row."""
        return cls(
            task_id=data["task_id"],
            repo_id=data["repo_id"],
            status=DownloadStatus(data["status"]),
            progress=float(data.get("progress", 0.0)),
            total_size=int(data.get("total_size", 0)),
            downloaded_size=int(data.get("downloaded_size", 0)),
            error=data.get("error", ""),
            token=data.get("token", ""),
            created_at=float(data.get("created_at", time.time())),
            started_at=float(data.get("started_at", 0.0)),
            completed_at=float(data.get("completed_at", 0.0)),
            retry_count=int(data.get("retry_count", 0)),
            files=data.get("files") or None,
        )


_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1,
}

# Minimum downloads to be included in recommendations.
_MIN_DOWNLOADS = 100

# Follow-up model_info(files_metadata=True) calls for U32-packed repos.
_BLOB_FETCH_CONCURRENCY = 8
_BLOB_FETCH_BATCH_TIMEOUT = 15
_BLOB_SIZE_CACHE_TTL = 3600.0
_BLOB_SIZE_CACHE_MAX = 512
_blob_size_cache: dict[str, tuple[int, float]] = {}


MODEL_CAPABILITIES: tuple[str, ...] = ("vision", "tools", "reasoning", "embedding")
_VALID_CAPABILITIES: frozenset[str] = frozenset(MODEL_CAPABILITIES)
_PIPELINE_TAG_FOR_CAPABILITY: dict[str, str] = {
    "vision": "image-text-to-text",
    "embedding": "feature-extraction",
}

_VISION_PIPELINE_TAGS: frozenset[str] = frozenset(
    {
        "image-text-to-text",
        "image-to-text",
        "visual-question-answering",
        "document-question-answering",
        "video-text-to-text",
        "any-to-any",
    }
)
_VISION_TAGS: frozenset[str] = _VISION_PIPELINE_TAGS | frozenset(
    {
        "vision",
        "multimodal",
        "multi-modal",
        "vlm",
        "mlx-vlm",
    }
)
_VISION_ARCH_TOKENS: frozenset[str] = frozenset(
    {
        "vl",
        "vlm",
        "vision",
        "llava",
        "pixtral",
        "internvl",
        "paligemma",
        "idefics",
        "mllama",
        "minicpmv",
        "molmo",
        "florence",
        "clip",
    }
)

_TOOLS_TAGS: frozenset[str] = frozenset(
    {
        "tool-use",
        "tool_use",
        "tools",
        "tool-calling",
        "tool_calling",
        "function-calling",
        "function_calling",
        "agent",
        "agentic",
    }
)
_TOOLS_TAG_PREFIXES: tuple[str, ...] = (
    "tool-use",
    "tool_use",
    "tool-calling",
    "tool_calling",
    "function-calling",
    "function_calling",
)

_REASONING_TAGS: frozenset[str] = frozenset(
    {
        "reasoning",
        "thinking",
        "chain-of-thought",
        "cot",
        "reasoning-model",
        "thinking-model",
        "extended-thinking",
        "deep-thinking",
    }
)

_EMBEDDING_PIPELINE_TAGS: frozenset[str] = frozenset(
    {
        "feature-extraction",
        "sentence-similarity",
        "text-embeddings-inference",
        "sentence-embedding",
        "text-embedding",
    }
)
_EMBEDDING_TAGS: frozenset[str] = _EMBEDDING_PIPELINE_TAGS | frozenset(
    {
        "sentence-transformers",
        "embedding",
        "embeddings",
        "text-embeddings",
        "mlx-embeddings",
        "mteb",
    }
)
_EMBEDDING_ARCH_TOKENS: frozenset[str] = frozenset(
    {
        "bert",
        "roberta",
        "xlmroberta",
        "mpnet",
        "nomic",
        "bge",
        "e5",
        "jina",
        "embed",
        "embedding",
        "embeddings",
    }
)


def parse_capabilities_param(raw: str | Iterable[str] | None) -> list[str]:
    """Parse and validate a capabilities query parameter or iterable.

    Ignores empty tokens safely and raises ValueError for unknown capabilities.
    Returns deduplicated capabilities in canonical order.
    """
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = []
        for item in raw:
            if isinstance(item, str):
                parts.extend(item.split(","))
            else:
                raise ValueError(
                    f"Unsupported capability: {item!r}. "
                    f"Must be one of: {', '.join(MODEL_CAPABILITIES)}"
                )
    for part in parts:
        token = part.strip().lower()
        if not token:
            continue
        if token not in _VALID_CAPABILITIES:
            raise ValueError(
                f"Unsupported capability: {token!r}. "
                f"Must be one of: {', '.join(MODEL_CAPABILITIES)}"
            )
        tokens.append(token)
    requested = set(tokens)
    return [cap for cap in MODEL_CAPABILITIES if cap in requested]


def extract_model_capabilities(
    pipeline_tag: str | None = None,
    tags: Iterable[str] | None = None,
    architecture: str | None = None,
) -> list[str]:
    """Map hub pipeline_tag, tags, and architecture cues to canonical capabilities."""
    found: set[str] = set()

    pt = pipeline_tag.strip().lower() if isinstance(pipeline_tag, str) else ""
    tag_list: list[str] = []
    if tags is not None and not isinstance(tags, (str, bytes)):
        for tag in tags:
            if isinstance(tag, str):
                cleaned = tag.strip().lower()
                if cleaned:
                    tag_list.append(cleaned)
    tag_set = set(tag_list)

    arch = architecture.strip().lower() if isinstance(architecture, str) else ""
    arch_tokens = [tok for tok in re.split(r"[^a-z0-9]+", arch) if tok]

    if (
        pt in _VISION_PIPELINE_TAGS
        or bool(tag_set & _VISION_TAGS)
        or any(
            tok in _VISION_ARCH_TOKENS
            or tok.endswith("vl")
            or tok.startswith("internvl")
            for tok in arch_tokens
        )
    ):
        found.add("vision")

    if bool(tag_set & _TOOLS_TAGS) or any(
        t.startswith(_TOOLS_TAG_PREFIXES) for t in tag_list
    ):
        found.add("tools")

    if bool(tag_set & _REASONING_TAGS):
        found.add("reasoning")

    if (
        pt in _EMBEDDING_PIPELINE_TAGS
        or bool(tag_set & _EMBEDDING_TAGS)
        or any(tok in _EMBEDDING_ARCH_TOKENS for tok in arch_tokens)
    ):
        found.add("embedding")

    return [cap for cap in MODEL_CAPABILITIES if cap in found]


def _format_model_entry(
    model,
    name: str,
    size: int,
    params: int | None,
) -> dict:
    architecture = _gguf_architecture(model)
    capabilities = extract_model_capabilities(
        pipeline_tag=getattr(model, "pipeline_tag", None),
        tags=getattr(model, "tags", None),
        architecture=architecture,
    )
    return {
        "repo_id": model.id,
        "name": name,
        "architecture": architecture,
        "capabilities": capabilities,
        "downloads": model.downloads or 0,
        "likes": model.likes or 0,
        "trending_score": model.trending_score or 0,
        "size": size,
        "size_formatted": _format_model_size(size) if size > 0 else "",
        "params": params,
        "params_formatted": _format_param_count(params) if params else None,
    }


def _stale_local_files(local_dir: Path, dry_result) -> dict[str, tuple[int, int]]:
    """Map local files snapshot_download will refetch to (inode, size).

    The dry run reports outdated files as cached; only kept files get the
    target commit in their metadata.
    """
    stale: dict[str, tuple[int, int]] = {}
    for info in dry_result:
        # Keyed like _get_download_activity's scan of the same directory.
        path = Path(local_dir) / info.filename
        try:
            stat = path.stat()
        except OSError:
            continue
        if not info.will_download:
            metadata = read_download_metadata(local_dir, info.filename)
            if metadata is not None and metadata.commit_hash == info.commit_hash:
                continue
        stale[str(path)] = (stat.st_ino, stat.st_size)
    return stale


def _stale_bytes(stale: dict[str, tuple[int, int]], files: dict) -> int:
    """Sum outdated bytes in one scan; forget files deleted or replaced (new inode)."""
    total = 0
    for path, (inode, size) in list(stale.items()):
        if path not in files:
            del stale[path]
            continue
        try:
            if os.stat(path).st_ino != inode:
                del stale[path]
                continue
        except OSError:
            pass  # Deleted after the scan, which still counted it.
        total += size
    return total


def _hub_lock_held(staging_dir: Path) -> bool:
    """True when a hub file lock in ``staging_dir`` is held or cannot be checked.

    Hub holds a file's lock for as long as its temp file exists.
    """
    for lock_path in staging_dir.rglob("*.lock"):
        try:
            fd = os.open(lock_path, os.O_RDONLY)
        except FileNotFoundError:
            continue  # Released by a holder that removes its lock file.
        except OSError:
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        finally:
            os.close(fd)  # Also releases a lock taken above.
    return False


def _safetensors_parameters(safetensors) -> dict:
    """Return the dtype → count map from HF safetensors metadata."""
    if not safetensors:
        return {}
    if isinstance(safetensors, dict):
        params = safetensors.get("parameters") or {}
        return params if isinstance(params, dict) else {}
    params = getattr(safetensors, "parameters", None)
    return params if isinstance(params, dict) else {}


def _histogram_has_packed_u32(safetensors) -> bool:
    """True when HF reports U32 weights — packed MLX quants, not 4-byte params."""
    return "U32" in _safetensors_parameters(safetensors)


def _sibling_sizes(siblings) -> dict[str, int]:
    """Map model_info siblings with a known size to that size."""
    sizes: dict[str, int] = {}
    if not isinstance(siblings, (list, tuple)):
        return sizes
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None)
        if not name:
            continue
        try:
            size = int(getattr(sibling, "size", None) or 0)
        except (TypeError, ValueError):
            continue
        if size > 0:
            sizes[str(name)] = size
    return sizes


def _sum_safetensors_blob_bytes(siblings) -> int | None:
    """Sum current-revision *.safetensors blob sizes from model_info siblings.

    Returns None when siblings are missing or have no sizes (list_models does
    not populate them). Does not use usedStorage, which includes old revisions.
    """
    sizes = [
        size
        for name, size in _sibling_sizes(siblings).items()
        if name.endswith(".safetensors")
    ]
    return sum(sizes) if sizes else None


def _sum_snapshot_bytes(
    siblings,
    ignore_patterns: list[str] | None,
    allow_patterns: list[str] | None = None,
) -> int | None:
    """Sum sizes of the files snapshot_download fetches under these patterns.

    Returns None when siblings are missing or have no sizes.
    """
    sizes = _sibling_sizes(siblings)
    if not sizes:
        return None
    kept = filter_repo_objects(
        sizes, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns
    )
    return sum(sizes[name] for name in kept)


def _normalize_files(files) -> list[str] | None:
    if files is None:
        return None
    cleaned: set[str] = set()
    for name in files:
        if not isinstance(name, str):
            raise ValueError(f"Invalid file path: {name!r}")
        name = name.strip()
        parts = name.split("/")
        if not name or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"Invalid file path: '{name}'")
        cleaned.add(name)
    if not cleaned:
        raise ValueError("No files selected")
    return sorted(cleaned)


def _file_patterns(files: list[str]) -> list[str]:
    """Hub matches allow_patterns with fnmatch; escape names to match literally."""
    return [glob.escape(name) for name in files]


MODEL_FORMATS = ("mlx", "gguf", "all")

# PyTorch copies a whole-repo download skips when safetensors exist.
_SAFETENSORS_REPO_IGNORE = ["*.bin", "original/**", "consolidated.*.pth"]

# Files a safetensors checkpoint loads without: docs, media, other formats.
_OPTIONAL_SUFFIXES = (
    ".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".pdf",
    ".gguf", ".bin", ".pth", ".pt", ".onnx", ".onnx_data", ".h5",
    ".msgpack", ".ckpt", ".tflite",
)
_OPTIONAL_DIRS = frozenset({"original", "onnx", "openvino", "coreml"})


def _repo_layout(names: list[str]) -> str:
    """'safetensors', 'gguf' or 'other', by the weight files a repo holds."""
    if any(name.endswith(".safetensors") for name in names):
        return "safetensors"
    if any(name.lower().endswith(".gguf") for name in names):
        return "gguf"
    return "other"


def _optional_for_safetensors(name: str) -> bool:
    lower = name.lower()
    # Ming-3.0-tts reads its CAM++ speaker encoder for voice clones from here.
    if lower == "campplus.onnx":
        return False
    parts = lower.split("/")
    if any(part.startswith(".") or part == "__pycache__" for part in parts):
        return True
    if parts[-1].startswith(("readme", "license")):
        return True
    if "/" in lower and lower.split("/", 1)[0] in _OPTIONAL_DIRS:
        return True
    return lower.endswith(_OPTIONAL_SUFFIXES)


def _default_mmproj(names: list[str]) -> dict[str, str]:
    """Map each folder to the vision projector its GGUFs pair with."""
    by_folder: dict[str, list[str]] = {}
    for name in names:
        if name.lower().endswith(".gguf") and gguf.file_kind(name) == "mmproj":
            by_folder.setdefault(name.rpartition("/")[0], []).append(name)
    return {
        folder: min(candidates, key=gguf.projector_rank)
        for folder, candidates in by_folder.items()
    }


def _is_repo_id(repo_id: str) -> bool:
    parts = repo_id.split("/")
    return len(parts) == 2 and not any(part in ("", ".", "..") for part in parts)


def _remote_etags(siblings) -> dict[str, str]:
    """Map repo paths to the etag hub records for a local copy.

    LFS files use the content sha256, other files the git blob id.
    """
    etags: dict[str, str] = {}
    if not isinstance(siblings, (list, tuple)):
        return etags
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None)
        lfs = getattr(sibling, "lfs", None)
        etag = (
            getattr(lfs, "sha256", None) if lfs else getattr(sibling, "blob_id", None)
        )
        if isinstance(name, str) and isinstance(etag, str):
            etags[name] = etag
    return etags


def _records_dir(local_dir: Path) -> Path:
    return local_dir / ".cache" / "huggingface" / "download"


def _download_record(local_dir: Path, name: str) -> tuple[str, float] | None:
    """(etag, timestamp) hub recorded when it last fetched or verified ``name``.

    Read directly: hub's reader creates folders and lock files.
    """
    record = _records_dir(local_dir) / f"{name}.metadata"
    try:
        _commit, etag, timestamp = record.read_text(encoding="utf-8").splitlines()[:3]
        return etag.strip(), float(timestamp)
    except (OSError, ValueError):
        return None


def _has_download_records(local_dir: Path) -> bool:
    return any(_records_dir(local_dir).rglob("*.metadata"))


def _local_state(local_dir: Path, name: str, size: int, etag: str | None) -> str | None:
    """'current' or 'outdated' for a repo file in ``local_dir``, None if absent.

    A hub record compares the etag the file was fetched at, so a local edit
    is not a Hub change.
    """
    path = local_dir / name
    try:
        if not path.is_file():
            return None
        local_size = path.stat().st_size
    except OSError:
        return None
    record = _download_record(local_dir, name) if etag else None
    if record is not None:
        return "current" if record[0] == etag else "outdated"
    # Without a hub record only a size change is visible.
    return "current" if size <= 0 or local_size == size else "outdated"


def _checkpoint_folder(name: str) -> str:
    """Top-level folder holding the checkpoint `name` belongs to ('' = repo root)."""
    return name.split("/", 1)[0] if "/" in name else ""


# `2-bit`, `4bit`, `6.0-bit`: the same checkpoint published at another precision.
_PRECISION_FOLDER_RE = re.compile(r"^\d+(?:\.\d+)?(?:-|_)?bit$", re.IGNORECASE)


def _default_safetensors_checkpoint(names: list[str]) -> str | None:
    """Checkpoint a safetensors repo loads by default; None when ambiguous.

    Multi-precision repos keep `2-bit/`, `4-bit/`, ... next to the root copy
    the repo serves by default; a lone weight folder is equally unambiguous.
    Anything else stays whole-repo (#4932).
    """
    folders = {
        _checkpoint_folder(name) for name in names if name.endswith(".safetensors")
    }
    if "" in folders:
        return ""
    if len(folders) == 1:
        return folders.pop()
    return None


def _update_files(files: list[dict], local_dir: Path | None) -> list[str]:
    """Files that bring a downloaded copy up to date with the repo.

    Changed files plus required files the copy lacks. Empty unless hub
    downloaded into the folder and a required file changed or is missing, so
    a model card edit alone is not an update. Without hub records the files
    an update replaces could not be told from the user's own.
    """
    if local_dir is None or not _has_download_records(local_dir):
        return []
    if not any(row["local"] or row["outdated"] for row in files):
        return []
    if all(row["local"] for row in files if row["required"]):
        return []
    return [
        row["name"]
        for row in files
        if row["outdated"] or (row["required"] and not row["local"])
    ]


def _remove_deleted_files(local_dir: Path, remote_names: list[str]) -> list[str]:
    """Delete files hub fetched into ``local_dir`` that the repo no longer has.

    Loaders glob every *.safetensors in a folder, so a shard of an older
    layout would load beside its replacement. Files changed after hub
    recorded them stay.
    """
    records = _records_dir(local_dir)
    keep = set(remote_names)
    folded = {name.casefold(): name for name in remote_names}
    removed = []
    for record in sorted(records.rglob("*.metadata")):
        name = record.relative_to(records).as_posix().removesuffix(".metadata")
        if name in keep:
            continue
        path = local_dir / name
        twin = folded.get(name.casefold())
        try:
            # On a case-insensitive volume a renamed file is its replacement.
            if twin is not None and path.samefile(local_dir / twin):
                continue
        except OSError:
            pass
        try:
            if path.is_file():
                entry = _download_record(local_dir, name)
                if entry is None or path.stat().st_mtime - 1 > entry[1]:
                    continue
                path.unlink()
                removed.append(name)
            record.unlink(missing_ok=True)
            record.with_suffix(".lock").unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not remove {path}: {e}")
    return removed


def _file_rows(siblings) -> list[dict]:
    """model_info siblings as model-info file rows."""
    return [
        {
            "name": s.rfilename,
            "size": s.size or 0,
            "size_formatted": _format_model_size(s.size) if s.size else "",
        }
        for s in siblings or []
    ]


def _describe_repo_files(
    files: list[dict],
    local_dir: Path | None,
    etags: dict[str, str] | None = None,
) -> str:
    """Add download hints to model-info file rows; return the repo layout.

    GGUFs can be at the root or split across a VARIANT/ folder. ``etags``
    are the repo's, to tell a changed local copy from a current one.
    """
    etags = etags or {}
    names = [row["name"] for row in files]
    layout = _repo_layout(names)
    split_groups = gguf.split_file_groups(names)
    projectors = _default_mmproj(names)
    checkpoint = (
        _default_safetensors_checkpoint(names) if layout == "safetensors" else None
    )

    def other_precision(name: str) -> bool:
        folder = _checkpoint_folder(name)
        return (
            checkpoint is not None
            and folder != checkpoint
            and _PRECISION_FOLDER_RE.match(folder) is not None
        )

    # A selection starts from what a whole-repo download fetches, minus
    # other precisions of the default checkpoint.
    preselected = (
        {
            name
            for name in filter_repo_objects(
                names, ignore_patterns=_SAFETENSORS_REPO_IGNORE
            )
            if not other_precision(name)
        }
        if layout == "safetensors"
        else set()
    )
    for row in files:
        name = row["name"]
        lower = name.lower()
        row["group"] = None
        row["mmproj"] = None
        if lower.endswith(".gguf") and ("/" not in name or name in split_groups):
            row["kind"] = gguf.file_kind(name)
            if row["kind"] == "gguf":
                row["group"] = split_groups.get(name)
                # Discovery pairs every GGUF with a root projector.
                row["mmproj"] = projectors.get("")
        elif lower.endswith(".safetensors"):
            row["kind"] = "weights"
        else:
            row["kind"] = "other"
        optional = _optional_for_safetensors(name)
        row["required"] = (
            layout == "safetensors" and not optional and not other_precision(name)
        )
        row["preselected"] = name in preselected
        state = (
            _local_state(local_dir, name, row["size"], etags.get(name))
            if local_dir is not None
            else None
        )
        row["local"] = state == "current"
        row["outdated"] = state == "outdated"
    return layout


def _gguf_params(model) -> int | None:
    gguf = getattr(model, "gguf", None)
    if not isinstance(gguf, dict):
        return None
    try:
        total = int(gguf.get("total") or 0)
    except (TypeError, ValueError):
        return None
    return total if total > 0 else None


def _gguf_architecture(model) -> str | None:
    gguf = getattr(model, "gguf", None)
    if not isinstance(gguf, dict):
        return None
    architecture = gguf.get("architecture")
    return architecture if isinstance(architecture, str) else None


def _fetch_safetensors_blob_bytes(api: HfApi, repo_id: str) -> int:
    """Look up *.safetensors blob bytes for one repo. 0 on failure."""
    try:
        info = api.model_info(
            repo_id, files_metadata=True, timeout=_HF_API_TIMEOUT
        )
    except HfHubHTTPError as e:
        if e.response is None or e.response.status_code != 401:
            logger.debug("Could not fetch blob sizes for %s: %s", repo_id, e)
            return 0
        try:
            info = api.model_info(
                repo_id, files_metadata=True, token=False, timeout=_HF_API_TIMEOUT
            )
        except Exception as retry_error:
            logger.debug(
                "Could not fetch blob sizes for %s: %s", repo_id, retry_error
            )
            return 0
    except Exception as e:
        logger.debug("Could not fetch blob sizes for %s: %s", repo_id, e)
        return 0
    return _sum_safetensors_blob_bytes(getattr(info, "siblings", None)) or 0


def _cached_blob_size(repo_id: str) -> int | None:
    """Return a still-fresh cached positive blob size, or None."""
    entry = _blob_size_cache.get(repo_id)
    if entry is None:
        return None
    size, stored_at = entry
    if time.monotonic() - stored_at > _BLOB_SIZE_CACHE_TTL:
        _blob_size_cache.pop(repo_id, None)
        return None
    return size


def _prune_blob_size_cache() -> None:
    """Drop expired entries, then the oldest if still over the cap."""
    now = time.monotonic()
    expired = [
        repo_id
        for repo_id, (_, stored_at) in _blob_size_cache.items()
        if now - stored_at > _BLOB_SIZE_CACHE_TTL
    ]
    for repo_id in expired:
        _blob_size_cache.pop(repo_id, None)
    overflow = len(_blob_size_cache) - _BLOB_SIZE_CACHE_MAX
    if overflow <= 0:
        return
    oldest = sorted(_blob_size_cache.items(), key=lambda item: item[1][1])
    for repo_id, _ in oldest[:overflow]:
        _blob_size_cache.pop(repo_id, None)


def _store_blob_size(repo_id: str, size: int) -> None:
    """Cache Hub blob sizes that actually resolved. Failures stay uncached."""
    if size > 0:
        _blob_size_cache[repo_id] = (size, time.monotonic())
        _prune_blob_size_cache()


async def _blob_bytes_for_repos(api: HfApi, repo_ids: list[str]) -> dict[str, int]:
    """Fetch blob sizes for U32-packed repos, concurrently, with a batch cap."""
    unique_ids = list(dict.fromkeys(repo_ids))
    if not unique_ids:
        return {}

    sizes: dict[str, int] = {}
    to_fetch: list[str] = []
    for repo_id in unique_ids:
        cached = _cached_blob_size(repo_id)
        if cached is not None:
            sizes[repo_id] = cached
        else:
            to_fetch.append(repo_id)
    if not to_fetch:
        return sizes

    semaphore = asyncio.Semaphore(_BLOB_FETCH_CONCURRENCY)

    async def _one(repo_id: str) -> tuple[str, int]:
        async with semaphore:
            try:
                size = await asyncio.to_thread(
                    _fetch_safetensors_blob_bytes, api, repo_id
                )
                return repo_id, size
            except Exception:
                return repo_id, 0

    tasks = [asyncio.create_task(_one(repo_id)) for repo_id in to_fetch]
    done, pending = await asyncio.wait(tasks, timeout=_BLOB_FETCH_BATCH_TIMEOUT)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
        logger.warning(
            "Timed out fetching safetensors blob sizes for %d U32-packed repo(s)",
            len(pending),
        )

    for repo_id in to_fetch:
        sizes.setdefault(repo_id, 0)
    for task in done:
        try:
            repo_id, size = task.result()
        except Exception:
            continue
        sizes[repo_id] = size
        _store_blob_size(repo_id, size)
    return sizes


def _needs_u32_blob_fetch(model) -> bool:
    """True when the listing has a U32 histogram but no sibling blob sizes."""
    if not _histogram_has_packed_u32(getattr(model, "safetensors", None)):
        return False
    return _sum_safetensors_blob_bytes(getattr(model, "siblings", None)) is None


def _list_disk_size(model, blob_sizes: dict[str, int]) -> int:
    """On-disk size for a list_models row: dtype formula, or U32 blob bytes."""
    safetensors = getattr(model, "safetensors", None)
    params = _safetensors_parameters(safetensors)
    if not params:
        return 0
    if "U32" in params:
        blob = _sum_safetensors_blob_bytes(getattr(model, "siblings", None))
        if blob is not None:
            return blob
        return int(blob_sizes.get(getattr(model, "id", ""), 0) or 0)
    return _calc_safetensors_disk_size({"parameters": params})


def _calc_safetensors_disk_size(safetensors: dict) -> int:
    """Estimate disk size from a dtype histogram.

    Accurate for BF16/F16/F32. Wrong for U32-packed MLX quants: HF reports
    logical parameter counts under U32, not packed word counts (#3401).

    Malformed counts (None, non-int) return 0 rather than raising, so one
    bad Hub row cannot take down Browse/Search/Recommended.
    """
    params = safetensors.get("parameters", {}) or {}
    if not params:
        return 0
    try:
        return sum(
            int(count) * _DTYPE_BYTES.get(dtype, 1)
            for dtype, count in params.items()
        )
    except (TypeError, ValueError):
        return 0


def _format_model_size(size_bytes: int) -> str:
    """Format model size in bytes to a human-readable string."""
    return format_bytes(size_bytes, decimals=1, min_unit="KB")


def _format_param_count(total_params: int) -> str:
    """Format parameter count to a human-readable string (e.g., 7.0B, 13.0B)."""
    if total_params >= 1e12:
        return f"{total_params / 1e12:.1f}T"
    if total_params >= 1e9:
        return f"{total_params / 1e9:.1f}B"
    if total_params >= 1e6:
        return f"{total_params / 1e6:.1f}M"
    return str(total_params)


def _get_param_count(safetensors: dict) -> int:
    """Get total parameter count from safetensors metadata."""
    params = safetensors.get("parameters", {}) or {}
    if not params:
        return 0
    try:
        return sum(int(count) for count in params.values())
    except (TypeError, ValueError):
        return 0


# HF API sort field mapping for search.
_SORT_MAP = {
    "trending": "trendingScore",
    "downloads": "downloads",
    "created": "createdAt",
    "updated": "lastModified",
    "most_params": "downloads",  # fetch by downloads, re-sort in Python
    "least_params": "downloads",  # fetch by downloads, re-sort in Python
    "largest": "downloads",  # fetch by downloads, re-sort by size in Python
    "smallest": "downloads",  # fetch by downloads, re-sort by size in Python
}


def _write_tasks_file(path: Path, tasks) -> None:
    """Atomically write task rows to an owner-only (0600) file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for task in sorted(tasks, key=lambda t: t.created_at):
            row = task.to_dict()
            # Only a row that can still resume keeps its token on disk.
            row["token"] = (
                task.token
                if task.status
                in (
                    DownloadStatus.PENDING,
                    DownloadStatus.DOWNLOADING,
                    DownloadStatus.PAUSED,
                )
                else ""
            )
            payload.append(row)
        tmp_path = path.with_name(path.name + ".tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        # O_CREAT's mode does not apply to an existing temp file.
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload))
        tmp_path.replace(path)
    except OSError as exc:
        logger.warning(
            "Could not persist download tasks to %s: %s", path, exc
        )


def _read_tasks_file(path: Path | None) -> list[dict]:
    """Read persisted task rows; a missing or corrupt file yields []."""
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Could not read persisted download tasks from %s: %s", path, exc
        )
        return []
    return data if isinstance(data, list) else []


def _scanned_paths(path: Path, only: list[str] | None):
    """Every path under ``path``, or the ``only`` repo paths plus Hub staging."""
    if only is None:
        yield from path.rglob("*")
        return
    for name in only:
        yield path / name
    staging_dir = path / ".cache" / "huggingface" / "download"
    if staging_dir.is_dir():
        yield from staging_dir.rglob("*")


class _BaseDownloader:
    """Shared task queue, persistence, and lifecycle for HF and MS downloaders."""

    _log_prefix: str = ""
    _cancel_error: str | None = None
    _mark_cancelled_on_shutdown: bool = False

    @staticmethod
    def _strip_yaml_front_matter(text: str) -> str:
        if text.startswith("---"):
            end = text.find("---", 3)
            if end != -1:
                return text[end + 3 :].strip()
        return text

    def __init__(
        self,
        model_dir: str,
        on_complete: Optional[Callable] = None,
        tasks_file: str | Path | None = None,
    ):
        self._model_dir = Path(model_dir)
        self._tasks: dict[str, DownloadTask] = {}
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._progress_tasks: dict[str, asyncio.Task] = {}
        self._on_complete = on_complete
        self._cancelled: set[str] = set()
        self._paused: set[str] = set()
        self._resumed: set[str] = set()
        self._peer_downloaders: list[_BaseDownloader] = []
        self._init_queue(tasks_file)
        self._download_sem = asyncio.Semaphore(1)

    def set_peer_downloaders(self, peers: list["_BaseDownloader"]) -> None:
        """Register sibling downloaders sharing the host for disk reservations."""
        self._peer_downloaders = [peer for peer in peers if peer is not self]

    def reserved_bytes(self, *, exclude_task_id: str | None = None) -> int:
        """Return remaining bytes reserved by active and pending tasks on this volume."""
        total = 0
        for dl in (self, *self._peer_downloaders):
            if dl is not self and not same_volume(self._model_dir, dl._model_dir):
                continue
            for task in dl._tasks.values():
                if dl is self and task.task_id == exclude_task_id:
                    continue
                if task.status not in (
                    DownloadStatus.PENDING,
                    DownloadStatus.DOWNLOADING,
                ):
                    continue
                if task.total_size <= 0:
                    continue
                total += max(0, task.total_size - max(0, task.downloaded_size))
        return total

    def _check_disk_preflight(self, task: DownloadTask, local_bytes: int) -> None:
        """Validate free space against remaining bytes plus 5% buffer and reservations."""
        if task.total_size <= 0:
            return
        remaining = max(0, task.total_size - max(0, local_bytes))
        reserved = self.reserved_bytes(exclude_task_id=task.task_id)
        check_disk_space(self._model_dir, remaining, reserved_bytes=reserved)

    def _resolve_task_target_dir(self, task: DownloadTask) -> Path:
        return resolve_confined_model_path(
            self._model_dir / task.repo_id,
            [self._model_dir],
            label="Download target path",
        )

    def _has_active_download_for_path(
        self, resolved_target: Path, *, exclude_task_id: str | None = None
    ) -> bool:
        for dl in (self, *self._peer_downloaders):
            for other in dl._tasks.values():
                if dl is self and other.task_id == exclude_task_id:
                    continue
                if other.status not in (
                    DownloadStatus.PENDING,
                    DownloadStatus.DOWNLOADING,
                ):
                    continue
                try:
                    other_dir = (dl._model_dir / other.repo_id).resolve()
                except (OSError, RuntimeError):
                    continue
                if other_dir == resolved_target:
                    return True
        return False

    def _has_completed_task_for_path(self, resolved_target: Path) -> bool:
        for dl in (self, *self._peer_downloaders):
            for other in dl._tasks.values():
                if other.status != DownloadStatus.COMPLETED:
                    continue
                try:
                    other_dir = (dl._model_dir / other.repo_id).resolve()
                except (OSError, RuntimeError):
                    continue
                if other_dir == resolved_target:
                    return True
        return False

    def _compute_partial_bytes(self, task: DownloadTask) -> int:
        if task.status not in (
            DownloadStatus.FAILED,
            DownloadStatus.CANCELLED,
            DownloadStatus.PAUSED,
        ):
            return 0
        try:
            resolved = self._resolve_task_target_dir(task)
        except ValueError:
            return 0
        if not resolved.exists():
            return 0
        if self._has_active_download_for_path(resolved, exclude_task_id=task.task_id):
            return 0
        if self._has_completed_task_for_path(resolved):
            return 0
        return self._get_dir_size(resolved, task.files)

    def _delete_partial_files(
        self,
        task: DownloadTask,
        *,
        completed_model_paths: set[Path] | None = None,
    ) -> int:
        if task.status not in (
            DownloadStatus.FAILED,
            DownloadStatus.CANCELLED,
            DownloadStatus.PAUSED,
        ):
            raise ValueError("Cannot delete files for a completed or active task")
        resolved = self._resolve_task_target_dir(task)
        if self._has_active_download_for_path(resolved, exclude_task_id=task.task_id):
            raise ValueError(
                f"Cannot delete files for '{task.repo_id}' while an active download targets it"
            )
        if self._has_completed_task_for_path(resolved):
            raise ValueError(
                f"Cannot delete files for '{task.repo_id}' because a completed model exists at that path"
            )
        if completed_model_paths and resolved in completed_model_paths:
            raise ValueError(
                f"Cannot delete files for '{task.repo_id}' because a completed model exists at that path"
            )
        if not resolved.exists():
            return 0
        if task.files is None and discover_models(resolved):
            raise ValueError(
                f"Cannot delete files for '{task.repo_id}' because a completed model exists at that path"
            )
        deleted_bytes = self._get_dir_size(resolved, task.files)
        if task.files is not None:
            for name in task.files:
                file_path = resolve_confined_model_path(
                    resolved / name,
                    [resolved],
                    label="Download file path",
                )
                if file_path.is_file() or file_path.is_symlink():
                    file_path.unlink(missing_ok=True)
            if resolved.is_dir() and not any(resolved.iterdir()):
                resolved.rmdir()
        else:
            shutil.rmtree(resolved)
        model_root = self._model_dir.resolve()
        parent = resolved.parent
        if (
            parent != model_root
            and parent.is_relative_to(model_root)
            and parent.is_dir()
            and not any(parent.iterdir())
        ):
            try:
                parent.rmdir()
            except OSError as exc:
                logger.debug("Could not remove empty owner folder %s: %s", parent, exc)
        return deleted_bytes

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    def update_model_dir(self, new_dir: str) -> None:
        """Update the model directory path."""
        self._model_dir = Path(new_dir)

    def _on_cancel_active(self) -> None:
        pass

    async def _on_cancel_paused(self, task: DownloadTask) -> None:
        pass

    def _on_shutdown(self) -> None:
        pass

    def _stop_progress_task(self, task_id: str) -> None:
        progress_task = self._progress_tasks.pop(task_id, None)
        if progress_task and not progress_task.done():
            progress_task.cancel()

    async def _complete_download(
        self, task: DownloadTask, target_dir: Path, downloaded_size: int
    ) -> None:
        task.status = DownloadStatus.COMPLETED
        task.progress = 100.0
        task.speed_bps = 0.0
        task.downloaded_size = downloaded_size
        task.completed_at = time.time()
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(
            f"{prefix}Download completed: {task.repo_id} -> {target_dir} "
            f"({time.time() - task.started_at:.1f}s)"
        )
        if self._on_complete:
            try:
                await self._on_complete()
            except Exception as e:
                logger.error(f"Error in download completion callback: {e}")

    @staticmethod
    def _update_task_progress(
        task: DownloadTask,
        reported: int,
        speed_bps: float,
        eta_started_at: float | None,
        eta_meter: _WireSpeedMeter,
        eta_warmup: float | None = None,
    ) -> float | None:
        if task.total_size > 0:
            task.progress = min((reported / task.total_size) * 100, 99.0)
        task.downloaded_size = reported
        task.speed_bps = speed_bps
        if eta_started_at is None and task.speed_bps > 0:
            eta_started_at = time.monotonic()
        if eta_started_at is not None:
            eta_bps = eta_meter.add(task.downloaded_size)
            warmup = _ETA_WARMUP if eta_warmup is None else eta_warmup
            if time.monotonic() - eta_started_at >= warmup:
                task.eta_speed_bps = eta_bps
        return eta_started_at

    def _finish_run_finally(self, task_id: str) -> None:
        self._stop_progress_task(task_id)
        if self._active_tasks.get(task_id) is asyncio.current_task():
            self._active_tasks.pop(task_id, None)
        self._persist()

    async def _run_download(self, task_id: str, token: str) -> None:
        raise NotImplementedError

    def _spawn_download_task(self, task_id: str, token: str) -> None:
        active_task = asyncio.create_task(self._run_download(task_id, token))

        def _cleanup_active(done_task: asyncio.Task) -> None:
            if self._active_tasks.get(task_id) is done_task:
                self._active_tasks.pop(task_id, None)

        active_task.add_done_callback(_cleanup_active)
        self._active_tasks[task_id] = active_task

    def _enqueue_download(
        self,
        repo_id: str,
        token: str,
        *,
        files: list[str] | None = None,
        case_insensitive: bool = False,
    ) -> DownloadTask:
        target_key = repo_id.lower() if case_insensitive else repo_id
        for task in self._tasks.values():
            existing_key = task.repo_id.lower() if case_insensitive else task.repo_id
            if existing_key == target_key and task.status in (
                DownloadStatus.PENDING,
                DownloadStatus.DOWNLOADING,
                DownloadStatus.PAUSED,
            ):
                if task.status == DownloadStatus.PAUSED:
                    raise ValueError(f"Download for '{repo_id}' is already paused")
                raise ValueError(
                    f"Download for '{repo_id}' is already in progress"
                )
        task_id = str(uuid.uuid4())
        task = DownloadTask(task_id=task_id, repo_id=repo_id, files=files)
        task.token = token or ""
        self._tasks[task_id] = task
        self._spawn_download_task(task_id, token)
        self._persist()
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(f"{prefix}Download queued: {repo_id} (task_id={task_id})")
        return task

    async def pause_download(self, task_id: str) -> bool:
        """Pause an active or queued download while preserving partial files."""
        task = self._tasks.get(task_id)
        if task is None or task.status not in (
            DownloadStatus.PENDING,
            DownloadStatus.DOWNLOADING,
        ):
            return False
        was_downloading = task.status == DownloadStatus.DOWNLOADING
        self._paused.add(task_id)
        task.status = DownloadStatus.PAUSED
        task.speed_bps = 0.0
        task.eta_speed_bps = 0.0
        task.partial_bytes_on_disk = None
        self._persist()
        if was_downloading:
            self._on_cancel_active()
        self._stop_progress_task(task_id)
        # The task stays in _active_tasks until its worker stops writing.
        active_task = self._active_tasks.get(task_id)
        if active_task and not active_task.done():
            active_task.cancel()
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(f"{prefix}Download paused: {task.repo_id} (task_id={task_id})")
        return True

    async def resume_download(self, task_id: str, token: str = "") -> DownloadTask:
        """Resume a paused download in place using saved bytes on disk."""
        task = self._tasks.get(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")
        if task.status != DownloadStatus.PAUSED:
            raise ValueError(
                f"Task {task_id} is not paused (status: {task.status.value})"
            )
        active_task = self._active_tasks.get(task_id)
        if active_task and not active_task.done():
            await asyncio.gather(active_task, return_exceptions=True)
        self._paused.discard(task_id)
        self._cancelled.discard(task_id)
        self._resumed.add(task_id)
        if token:
            task.token = token
        task.status = DownloadStatus.PENDING
        task.error = ""
        task.speed_bps = 0.0
        task.eta_speed_bps = 0.0
        task.partial_bytes_on_disk = None
        self._spawn_download_task(task_id, task.token)
        self._persist()
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(f"{prefix}Download resumed: {task.repo_id} (task_id={task_id})")
        return task

    async def cancel_download(self, task_id: str) -> bool:
        """Cancel an active, queued, or paused download."""
        task = self._tasks.get(task_id)
        if task is None or task.status not in (
            DownloadStatus.PENDING,
            DownloadStatus.DOWNLOADING,
            DownloadStatus.PAUSED,
        ):
            return False
        was_downloading = task.status == DownloadStatus.DOWNLOADING
        was_paused = task.status == DownloadStatus.PAUSED
        self._paused.discard(task_id)
        self._resumed.discard(task_id)
        self._cancelled.add(task_id)
        task.status = DownloadStatus.CANCELLED
        task.speed_bps = 0.0
        task.eta_speed_bps = 0.0
        task.partial_bytes_on_disk = None
        if self._cancel_error is not None:
            task.error = self._cancel_error
        self._persist()
        if was_downloading:
            self._on_cancel_active()
        self._stop_progress_task(task_id)
        # The task stays in _active_tasks until its worker stops writing.
        active_task = self._active_tasks.get(task_id)
        if active_task and not active_task.done():
            active_task.cancel()
        elif was_paused:
            await self._on_cancel_paused(task)
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(f"{prefix}Download cancelled: {task.repo_id} (task_id={task_id})")
        return True

    def remove_task(
        self,
        task_id: str,
        *,
        delete_files: bool = False,
        completed_model_paths: set[Path] | None = None,
    ) -> bool:
        """Remove a completed, failed, cancelled, or paused task from the list."""
        task = self._tasks.get(task_id)
        if task is None or task.status in (
            DownloadStatus.PENDING,
            DownloadStatus.DOWNLOADING,
        ):
            return False
        active_task = self._active_tasks.get(task_id)
        if active_task and not active_task.done():
            if delete_files:
                raise ValueError(
                    f"Cannot delete files for '{task.repo_id}' while download worker is stopping"
                )
            return False
        if delete_files:
            self._delete_partial_files(
                task, completed_model_paths=completed_model_paths
            )
        del self._tasks[task_id]
        self._cancelled.discard(task_id)
        self._paused.discard(task_id)
        self._resumed.discard(task_id)
        self._persist()
        return True

    async def _retry_task(
        self, task_id: str, token: str = "", *, pass_files: bool = False
    ) -> DownloadTask:
        old_task = self._tasks.get(task_id)
        if old_task is None:
            raise ValueError(f"Task not found: {task_id}")
        if old_task.status not in (DownloadStatus.FAILED, DownloadStatus.CANCELLED):
            raise ValueError(
                f"Task {task_id} is not retryable (status: {old_task.status.value})"
            )
        old_retry_count = old_task.retry_count
        kwargs = {"files": old_task.files} if pass_files else {}
        new_task = await self.start_download(
            old_task.repo_id, token or old_task.token, **kwargs
        )
        del self._tasks[task_id]
        self._cancelled.discard(task_id)
        new_task.retry_count = old_retry_count + 1
        self._persist()
        return new_task

    def get_tasks(self) -> list[dict]:
        """Return all tasks as serializable dicts, ordered by creation time."""
        result = []
        for task in sorted(self._tasks.values(), key=lambda t: t.created_at):
            if task.status in (
                DownloadStatus.FAILED,
                DownloadStatus.CANCELLED,
                DownloadStatus.PAUSED,
            ):
                if task.partial_bytes_on_disk is None:
                    task.partial_bytes_on_disk = self._compute_partial_bytes(task)
            else:
                task.partial_bytes_on_disk = 0
            result.append(task.to_dict())
        return result

    async def shutdown(self) -> None:
        """Cancel all active downloads and clean up."""
        self._shutting_down = True
        for progress_task in list(self._progress_tasks.values()):
            if not progress_task.done():
                progress_task.cancel()
        self._progress_tasks.clear()
        for task_id, active_task in list(self._active_tasks.items()):
            if self._mark_cancelled_on_shutdown:
                self._cancelled.add(task_id)
            if not active_task.done():
                active_task.cancel()
                task = self._tasks.get(task_id)
                if task and task.status == DownloadStatus.DOWNLOADING:
                    task.status = DownloadStatus.CANCELLED
        self._active_tasks.clear()
        self._on_shutdown()
        prefix = f"{self._log_prefix} " if self._log_prefix else ""
        logger.info(f"{prefix}Downloader shut down")

    @staticmethod
    def _get_dir_size(path: Path, only: list[str] | None = None) -> int:
        """Total size of the files in a directory, or of its ``only`` paths."""
        if not path.exists():
            return 0
        if only is not None:
            files = (path / name for name in only)
            return sum(f.stat().st_size for f in files if f.is_file())
        total = 0
        try:
            for f in path.rglob("*"):
                if f.is_file():
                    try:
                        total += f.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    @staticmethod
    def _get_download_activity(
        path: Path, only: list[str] | None = None
    ) -> _DownloadActivity:
        """Return size, allocation, and mtime signals including Hub temp files.

        ``only`` limits the scan to those repo paths and Hub's staging files,
        so files already in the folder do not count as progress.
        """
        if not path.exists():
            return _DownloadActivity()
        file_count = 0
        logical_size = 0
        allocated_size = 0
        latest_mtime_ns = 0
        files: dict[str, int] = {}
        try:
            for file_path in _scanned_paths(path, only):
                if not file_path.is_file():
                    continue
                try:
                    stat = file_path.stat()
                except OSError:
                    continue
                file_count += 1
                logical_size += stat.st_size
                blocks = getattr(stat, "st_blocks", 0) * 512
                allocated_size += blocks
                files[str(file_path)] = blocks
                latest_mtime_ns = max(latest_mtime_ns, stat.st_mtime_ns)
        except OSError:
            pass
        return _DownloadActivity(
            file_count=file_count,
            logical_size=logical_size,
            allocated_size=allocated_size,
            latest_mtime_ns=latest_mtime_ns,
            files=files,
        )

    def _init_queue(self, tasks_file: str | Path | None) -> None:
        # None disables persistence.
        self._tasks_file = Path(tasks_file) if tasks_file else None
        self._shutting_down = False
        self._restoring = False

    def _persist(self) -> None:
        # Skipped during restore (the file is still being read) and shutdown
        # (interrupted rows must stay resumable on disk).
        if self._tasks_file is None or self._restoring or self._shutting_down:
            return
        _write_tasks_file(self._tasks_file, self._tasks.values())

    async def restore_tasks(self) -> None:
        """Resume interrupted rows and restore failed/cancelled rows.

        Completed rows are dropped. A row that cannot be read or started is
        logged and skipped.
        """
        entries = _read_tasks_file(self._tasks_file)
        if not entries:
            return
        self._restoring = True
        try:
            for entry in entries:
                try:
                    status = DownloadStatus(entry["status"])
                    if status in (
                        DownloadStatus.PENDING,
                        DownloadStatus.DOWNLOADING,
                    ):
                        # Only HF rows carry a file selection.
                        selection = (
                            {"files": entry["files"]} if entry.get("files") else {}
                        )
                        task = await self.start_download(
                            entry["repo_id"], entry.get("token", ""), **selection
                        )
                        task.created_at = float(
                            entry.get("created_at", task.created_at)
                        )
                        task.retry_count = int(entry.get("retry_count", 0))
                        logger.info(
                            "Resumed interrupted download: %s", task.repo_id
                        )
                    elif status in (
                        DownloadStatus.FAILED,
                        DownloadStatus.CANCELLED,
                        DownloadStatus.PAUSED,
                    ):
                        task = DownloadTask.from_dict(entry)
                        task.speed_bps = 0.0
                        task.eta_speed_bps = 0.0
                        if status == DownloadStatus.PAUSED:
                            self._paused.add(task.task_id)
                        self._tasks.setdefault(task.task_id, task)
                except Exception as exc:
                    logger.warning("Skipping persisted download row: %s", exc)
        finally:
            self._restoring = False
        self._persist()


class HFDownloader(_BaseDownloader):
    """Manages HuggingFace model downloads with progress tracking.

    Uses huggingface_hub.snapshot_download() for actual downloads and polls
    the target directory size to estimate progress.

    Args:
        model_dir: Directory where downloaded models are stored.
        on_complete: Async callback invoked when a download completes successfully.
    """

    _log_prefix: str = "HF"
    _mark_cancelled_on_shutdown: bool = True

    @staticmethod
    async def get_recommended_models(
        max_memory_bytes: int,
        limit: int = 60,
        result_limit: int = 50,
        model_format: str = "mlx",
    ) -> dict:
        """Fetch trending and popular models that fit in memory.

        Queries HuggingFace Hub for models: mlx-community's for "mlx", GGUF
        repos for "gguf", any for "all". Safetensors models are filtered by
        system memory; a GGUF repo's size depends on the files picked.

        Args:
            max_memory_bytes: Maximum model size in bytes (typically system memory).
            limit: Number of models to fetch per category from HF API.
            result_limit: Maximum number of models to return per category.
            model_format: One of MODEL_FORMATS.

        Returns:
            Dict with 'trending' and 'popular' lists, plus 'hf_token_invalid'
            set when the stored HF token was rejected and the listing was
            fetched anonymously instead.
        """
        api, _endpoint = _get_hf_api()

        _curated_mlx_authors = frozenset({"arnavprabhu"})

        async def _list(sort: str, author: str | None = None) -> tuple[list, bool]:
            kwargs: dict[str, object] = {
                "sort": sort,
                "limit": limit,
                "expand": [
                    "safetensors",
                    "gguf",
                    "downloads",
                    "likes",
                    "trendingScore",
                    "pipeline_tag",
                    "tags",
                ],
            }
            if author is not None:
                kwargs["author"] = author
            elif model_format == "mlx":
                kwargs["author"] = "mlx-community"
            elif model_format == "gguf":
                kwargs["filter"] = "gguf"
            # list_models returns a lazy generator; drain it inside the worker
            # thread so the paginated HTTP calls never block the event loop.
            return await asyncio.wait_for(
                asyncio.to_thread(_list_models_stale_token_fallback, api, kwargs),
                timeout=_HF_API_TIMEOUT,
            )

        if model_format == "mlx":
            (
                (trending_models, trending_rejected),
                (popular_models, popular_rejected),
                curated_result,
            ) = await asyncio.gather(
                _list("trendingScore"),
                _list("downloads"),
                asyncio.gather(
                    *(_list("downloads", author=a) for a in sorted(_curated_mlx_authors)),
                    return_exceptions=True,
                ),
            )
            curated_models: list = []
            curated_rejected = False
            for author_result in curated_result:
                if isinstance(author_result, BaseException):
                    logger.warning(
                        "Could not list curated MLX checkpoints: %s", author_result
                    )
                    continue
                curated_models.extend(author_result[0])
                curated_rejected = curated_rejected or author_result[1]

            def _merge_unique(primary: list, secondary: list) -> list:
                seen: set[str] = set()
                merged = []
                for m in primary + secondary:
                    if m.id not in seen:
                        seen.add(m.id)
                        merged.append(m)
                return merged

            trending_models = _merge_unique(curated_models, trending_models)
            popular_models = _merge_unique(curated_models, popular_models)
        else:
            (trending_models, trending_rejected), (popular_models, popular_rejected) = (
                await asyncio.gather(
                    _list("trendingScore"),
                    _list("downloads"),
                )
            )
            curated_rejected = False

        def _eligible(model) -> bool:
            is_curated = model.id.split("/", 1)[0] in _curated_mlx_authors
            if not is_curated and (model.downloads or 0) < _MIN_DOWNLOADS:
                return False
            has_safetensors = bool(
                _safetensors_parameters(getattr(model, "safetensors", None))
            )
            has_gguf = _gguf_params(model) is not None
            if model_format == "mlx":
                return has_safetensors
            if model_format == "gguf":
                return has_gguf
            return has_safetensors or has_gguf

        need_blob: list[str] = []
        seen_blob: set[str] = set()
        for models in (trending_models, popular_models):
            for model in models:
                if (
                    model.id not in seen_blob
                    and _eligible(model)
                    and _needs_u32_blob_fetch(model)
                ):
                    seen_blob.add(model.id)
                    need_blob.append(model.id)
        blob_sizes = await _blob_bytes_for_repos(api, need_blob)

        def _build(models) -> list[dict]:
            results = []
            for model in models:
                if not _eligible(model):
                    continue
                size = _list_disk_size(model, blob_sizes)
                if size > max_memory_bytes:
                    continue
                params = _get_param_count(
                    {"parameters": _safetensors_parameters(model.safetensors)}
                )
                if size <= 0:
                    params = _gguf_params(model)
                    if params is None:
                        continue
                results.append(
                    _format_model_entry(
                        model,
                        model.id.split("/")[-1],
                        size,
                        params if params else None,
                    )
                )
            return results

        return {
            "trending": _build(trending_models)[:result_limit],
            "popular": _build(popular_models)[:result_limit],
            "hf_token_invalid": trending_rejected or popular_rejected or curated_rejected,
        }

    @staticmethod
    async def search_models(
        query: str,
        sort: str = "trending",
        limit: int = 100,
        model_format: str = "mlx",
        # Filtering options
        min_params: Optional[int] = None,
        max_params: Optional[int] = None,
        min_size: Optional[int] = None,
        max_size: Optional[int] = None,
        capabilities: list[str] | str | None = None,
        # Sorting options
        sort_by_size: bool = False,
        sort_ascending: bool = False,
    ) -> dict:
        """Search HuggingFace models by query string with filtering and sorting.

        "mlx" and "gguf" restrict results to that library, as
        https://huggingface.co/models?library=mlx does; "all" does not.

        Args:
            query: Search query string.
            sort: Sort order (trending/downloads/created/updated/most_params/least_params/largest/smallest).
            limit: Maximum number of results to return.
            model_format: One of MODEL_FORMATS.
            min_params: Minimum parameter count filter.
            max_params: Maximum parameter count filter.
            min_size: Minimum model size in bytes filter.
            max_size: Maximum model size in bytes filter.
            capabilities: Optional list or comma-separated capability filter
                (vision, tools, reasoning, embedding). Models must match all.
            sort_by_size: Sort results by size instead of default sort.
            sort_ascending: Sort in ascending order (for size/params sorting).

        Returns:
            Dict with 'models' list and 'total' count, plus 'hf_token_invalid'
            set when the stored HF token was rejected and the listing was
            fetched anonymously instead.
        """
        requested_caps = parse_capabilities_param(capabilities)
        api, _endpoint = _get_hf_api()

        # Determine base sort - for Python-side sorting, we fetch by downloads
        # which tends to return more results, then sort in Python
        if sort in ("most_params", "least_params", "largest", "smallest"):
            base_sort = "downloads"
        else:
            base_sort = _SORT_MAP.get(sort, "trendingScore")

        kwargs: dict[str, object] = {
            "search": query,
            "sort": base_sort,
            "limit": limit,
            "expand": [
                "safetensors",
                "gguf",
                "downloads",
                "likes",
                "trendingScore",
                "pipeline_tag",
                "tags",
            ],
        }
        if model_format in ("mlx", "gguf"):
            kwargs["filter"] = model_format
        if (
            len(requested_caps) == 1
            and requested_caps[0] in _PIPELINE_TAG_FOR_CAPABILITY
        ):
            kwargs["pipeline_tag"] = _PIPELINE_TAG_FOR_CAPABILITY[requested_caps[0]]

        # list_models returns a lazy generator; drain it inside the worker
        # thread so the paginated HTTP calls never block the event loop.
        models, token_rejected = await asyncio.wait_for(
            asyncio.to_thread(_list_models_stale_token_fallback, api, kwargs),
            timeout=_HF_API_TIMEOUT,
        )

        pending: list[tuple[object, int | None, dict]] = []
        for m in models:
            if requested_caps:
                model_caps = extract_model_capabilities(
                    pipeline_tag=getattr(m, "pipeline_tag", None),
                    tags=getattr(m, "tags", None),
                    architecture=_gguf_architecture(m),
                )
                if not all(cap in model_caps for cap in requested_caps):
                    continue
            params = None
            st_params = _safetensors_parameters(getattr(m, "safetensors", None))
            if st_params:
                params = _get_param_count({"parameters": st_params}) or None
            else:
                params = _gguf_params(m)
            if min_params is not None and (params is None or params < min_params):
                continue
            if max_params is not None and (params is None or params > max_params):
                continue
            pending.append((m, params, st_params))

        need_blob = [m.id for m, _, _ in pending if _needs_u32_blob_fetch(m)]
        blob_sizes = await _blob_bytes_for_repos(api, need_blob)

        results = []
        for m, params, st_params in pending:
            size = _list_disk_size(m, blob_sizes) if st_params else 0

            if min_size is not None and size < min_size:
                continue
            if max_size is not None and size > max_size:
                continue

            results.append(
                _format_model_entry(m, m.id, size, params)
            )

        # Apply Python-side sorting
        if sort == "most_params":
            results.sort(key=lambda x: x["params"] or 0, reverse=True)
        elif sort == "least_params":
            results.sort(key=lambda x: x["params"] or 0)
        elif sort in ("largest", "smallest") or sort_by_size:
            # Sort by size, putting unknown-size entries at the end
            results.sort(
                key=lambda x: x["size"] if x["size"] > 0 else -1,
                reverse=(sort == "largest" or (sort_by_size and not sort_ascending)),
            )
        # Otherwise, keep original HF API ordering (trending, downloads, created, updated)

        return {
            "models": results[:limit],
            "total": len(results),
            "hf_token_invalid": token_rejected,
        }

    @staticmethod
    async def get_model_info(
        repo_id: str, local_dir: Path | None = None, token: str | None = None
    ) -> dict:
        """Fetch detailed model information from HuggingFace.

        Args:
            repo_id: HuggingFace repository ID (e.g., "mlx-community/Llama-3-8B-4bit").
            local_dir: The folder the repo downloads into, to mark files
                already there.
            token: HF token for a gated or private repo; None uses the stored one.

        Returns:
            Dict with model details including description, files, tags, etc.
        """
        api, endpoint = _get_hf_api()
        info = await asyncio.wait_for(
            asyncio.to_thread(
                api.model_info,
                repo_id,
                files_metadata=True,
                token=token,
            ),
            timeout=_HF_API_TIMEOUT,
        )

        files = _file_rows(info.siblings)
        layout = await asyncio.to_thread(
            _describe_repo_files, files, local_dir, _remote_etags(info.siblings)
        )
        update_files = await asyncio.to_thread(_update_files, files, local_dir)

        # Detect LoRA/adapter repos (adapter_config.json is peft standard)
        is_adapter = any(f["name"] == "adapter_config.json" for f in files)

        # Params from the dtype histogram (logical count). Size from current
        # revision blob bytes — U32 packed quants are not 4 bytes/param (#3401).
        params = None
        params_formatted = None
        size = _sum_safetensors_blob_bytes(info.siblings) or 0
        safetensors = getattr(info, "safetensors", None)
        st_params = _safetensors_parameters(safetensors)
        if st_params:
            params = _get_param_count({"parameters": st_params})
            params_formatted = _format_param_count(params) if params > 0 else None
            if size == 0 and "U32" not in st_params:
                size = _calc_safetensors_disk_size({"parameters": st_params})
        # What "download all" still fetches: a whole-repo download minus local files.
        download_all_size = sum(
            row["size"]
            for row in filter_repo_objects(
                files,
                ignore_patterns=_SAFETENSORS_REPO_IGNORE if st_params else None,
                key=lambda row: row["name"],
            )
            if not row["local"]
        )

        # Fetch model card (README.md) content
        model_card = ""
        try:
            card_path = await asyncio.wait_for(
                asyncio.to_thread(
                    hf_hub_download,
                    repo_id=repo_id,
                    filename="README.md",
                    endpoint=endpoint,
                    token=token,
                ),
                timeout=_HF_API_TIMEOUT,
            )
            if card_path:
                model_card = HFDownloader._strip_yaml_front_matter(
                    Path(card_path).read_text(encoding="utf-8")
                )
        except Exception:
            pass  # README not available

        return {
            "repo_id": info.id,
            "name": info.id,
            "model_card": model_card,
            "description": "",  # kept for backward compat
            "files": files,
            "layout": layout,
            "update_files": update_files,
            "download_all_size": download_all_size or 0,
            "unsupported_reason": _unsupported_repo_reason(info),
            "tags": list(info.tags) if info.tags else [],
            "pipeline_tag": info.pipeline_tag or "",
            "params": params,
            "params_formatted": params_formatted,
            "size": size,
            "size_formatted": _format_model_size(size) if size > 0 else "",
            "downloads": info.downloads or 0,
            "likes": info.likes or 0,
            "created_at": info.created_at.isoformat() if info.created_at else "",
            "updated_at": (
                info.last_modified.isoformat() if info.last_modified else ""
            ),
            "is_adapter": is_adapter,
        }

    def __init__(
        self,
        model_dir: str,
        on_complete: Optional[Callable] = None,
        tasks_file: str | Path | None = None,
    ):
        super().__init__(model_dir, on_complete=on_complete, tasks_file=tasks_file)
        self._stalled: dict[str, _DownloadStalledError] = {}
        self._fallback_processes: dict[str, asyncio.subprocess.Process] = {}

    def _on_cancel_active(self) -> None:
        abort_xet_session()

    async def _on_cancel_paused(self, task: DownloadTask) -> None:
        try:
            await asyncio.to_thread(self._cleanup_partial, task)
        except Exception as e:
            logger.error(f"Failed to clean up cancelled download {task.repo_id}: {e}")

    def _on_shutdown(self) -> None:
        abort_xet_session()

    def has_unfinished_download(self, repo_id: str) -> bool:
        """True when the latest download of ``repo_id`` has not completed."""
        wanted = repo_id.lower()
        tasks = [t for t in self._tasks.values() if t.repo_id.lower() == wanted]
        if not tasks:
            return False
        latest = max(tasks, key=lambda t: t.created_at)
        return latest.status != DownloadStatus.COMPLETED

    async def check_updates(self, repo_ids: list[str], token: str = "") -> dict:
        """Find downloaded repos whose files changed on the Hub.

        Looks up the folders this downloader finished writing, as
        get_model_info describes them.

        Returns:
            Dict with 'updates' (repo_id -> file count and bytes to fetch),
            'checked' (repos looked up) and 'failed' (repo IDs the Hub lookup
            failed for).
        """
        api, _endpoint = _get_hf_api()
        semaphore = asyncio.Semaphore(_BLOB_FETCH_CONCURRENCY)
        local_repos = [
            repo_id
            for repo_id in dict.fromkeys(repo_ids)
            if _is_repo_id(repo_id)
            and not self.has_unfinished_download(repo_id)
            and _has_download_records(self._model_dir / repo_id)
        ]

        def _check(repo_id: str) -> dict | None:
            info = api.model_info(
                repo_id,
                files_metadata=True,
                token=token or None,
                timeout=_HF_API_TIMEOUT,
            )
            local_dir = self._model_dir / repo_id
            files = _file_rows(info.siblings)
            _describe_repo_files(files, local_dir, _remote_etags(info.siblings))
            names = set(_update_files(files, local_dir))
            if not names:
                return None
            size = sum(row["size"] for row in files if row["name"] in names)
            return {"files": len(names), "size": size}

        async def _one(repo_id: str):
            async with semaphore:
                return await asyncio.to_thread(_check, repo_id)

        results = await asyncio.gather(
            *(_one(repo_id) for repo_id in local_repos), return_exceptions=True
        )
        updates: dict[str, dict] = {}
        failed: list[str] = []
        for repo_id, result in zip(local_repos, results):
            if isinstance(result, BaseException):
                logger.debug("Update check failed for %s: %s", repo_id, result)
                failed.append(repo_id)
            elif result is not None:
                updates[repo_id] = result
        return {"updates": updates, "checked": len(local_repos), "failed": failed}

    async def start_download(
        self,
        repo_id: str,
        hf_token: str = "",
        files: list[str] | None = None,
    ) -> DownloadTask:
        """Start downloading a model from HuggingFace.

        Args:
            repo_id: HuggingFace repository ID (e.g., "mlx-community/Llama-3-8B-4bit").
            hf_token: Optional HuggingFace token for gated models.
            files: Repo paths to fetch; None fetches the whole repo.

        Returns:
            The created DownloadTask.

        Raises:
            ValueError: If repo_id or a file path is invalid, or the repo
                already has a download queued.
        """
        repo_id = repo_id.strip()
        if not _is_repo_id(repo_id):
            raise ValueError(
                f"Invalid repository ID: '{repo_id}'. "
                "Expected format: 'owner/model' (e.g., 'mlx-community/Llama-3-8B-4bit')"
            )
        files = _normalize_files(files)
        return self._enqueue_download(
            repo_id, hf_token, files=files, case_insensitive=True
        )

    async def cancel_download_for_dir(
        self, target_dir: Path, files: list[str] | None = None
    ) -> None:
        """Cancel the download writing into ``target_dir`` and wait for it.

        With ``files``, only a download that fetches one of them is cancelled.
        """
        resolved = Path(target_dir).resolve()
        for task_id, active in list(self._active_tasks.items()):
            task = self._tasks.get(task_id)
            if task is None or (self._model_dir / task.repo_id).resolve() != resolved:
                continue
            if files is not None and task.files is not None:
                if not set(task.files) & set(files):
                    continue
            await self.cancel_download(task_id)
            await asyncio.gather(active, return_exceptions=True)

    async def retry_download(
        self, task_id: str, hf_token: str = ""
    ) -> DownloadTask:
        """Retry a failed or cancelled download, resuming from existing files."""
        return await self._retry_task(task_id, hf_token, pass_files=True)

    async def _reap_payload(self, payload: asyncio.Future) -> None:
        """Abort xet until the cancelled download call returns.

        One abort misses the next file, which hub starts on a fresh session.
        """
        while not payload.done():
            await asyncio.sleep(_REAP_INTERVAL)
            abort_xet_session()
        await asyncio.gather(payload, return_exceptions=True)

    async def _run_download(self, task_id: str, hf_token: str) -> None:
        """Execute a download task.

        Waits for the download semaphore (only one download runs at a time),
        then fetches repo info for total size and runs snapshot_download in a
        thread while polling the target directory for progress updates.
        """
        task = self._tasks[task_id]

        try:
            async with self._download_sem:
                # Check if cancelled or paused while waiting in queue
                if task_id in self._cancelled or task_id in self._paused:
                    return

                resuming = task_id in self._resumed
                self._resumed.discard(task_id)
                task.status = DownloadStatus.DOWNLOADING
                task.started_at = time.time()

                # Preserve {owner}/{model} layout to match other tools
                # (LMStudio, huggingface-cli) and avoid duplicate downloads
                # when sharing a model directory.
                target_dir = self._model_dir / task.repo_id

                # Hub never resumes leftover temp files; they only inflate progress.
                # Keep them when resuming a paused download so HTTP Range can continue.
                if not resuming:
                    try:
                        await asyncio.to_thread(
                            self._cleanup_partial, task, orphans_only=True
                        )
                    except Exception as e:
                        logger.warning(
                            f"Could not clean up partial files for {task.repo_id}: {e}"
                        )

                api, endpoint = _get_hf_api()

                # Skip pytorch format when safetensors exist to
                # avoid downloading redundant weight files.
                ignore_patterns = None
                allow_patterns = _file_patterns(task.files) if task.files else None
                size_estimate = 0
                # A checkpoint's repo paths, to drop local files it no longer has.
                remote_names: list[str] | None = None
                revision: str | None = None
                try:
                    model_info = await asyncio.wait_for(
                        asyncio.to_thread(
                            api.model_info,
                            task.repo_id,
                            token=hf_token or None,
                            files_metadata=True,
                        ),
                        timeout=_HF_API_TIMEOUT,
                    )
                    st_params = _safetensors_parameters(
                        getattr(model_info, "safetensors", None)
                    )
                    _check_selected_files(task, model_info)
                    sha = getattr(model_info, "sha", None)
                    if isinstance(sha, str):
                        revision = sha
                    siblings = getattr(model_info, "siblings", None)
                    if isinstance(siblings, (list, tuple)):
                        names = [sibling.rfilename for sibling in siblings]
                        if _repo_layout(names) == "safetensors":
                            remote_names = names
                    unsupported = _unsupported_repo_reason(model_info)
                    if unsupported:
                        raise _UnsupportedRepoError(unsupported)
                    if st_params and allow_patterns is None:
                        ignore_patterns = _SAFETENSORS_REPO_IGNORE
                    # Blob sizes of every file the snapshot fetches.
                    snapshot_bytes = _sum_snapshot_bytes(
                        getattr(model_info, "siblings", None),
                        ignore_patterns,
                        allow_patterns,
                    )
                    if snapshot_bytes is not None:
                        size_estimate = snapshot_bytes
                    elif st_params and "U32" not in st_params:
                        # Weights-only fallback; U32 counts are not disk bytes (#3401).
                        size_estimate = _calc_safetensors_disk_size(
                            {"parameters": st_params}
                        )
                except (_MissingFilesError, _UnsupportedRepoError):
                    raise
                except Exception as e:
                    logger.warning(f"Could not fetch repo info for {task.repo_id}: {e}")

                dl_kwargs: dict = {
                    "repo_id": task.repo_id,
                    "local_dir": str(target_dir),
                    "token": hf_token or None,
                    "endpoint": endpoint,
                    "etag_timeout": 30,
                }
                if ignore_patterns:
                    dl_kwargs["ignore_patterns"] = ignore_patterns
                if revision:
                    # The payload, the HTTP fallback and remote_names share one commit.
                    dl_kwargs["revision"] = revision
                if allow_patterns:
                    dl_kwargs["allow_patterns"] = allow_patterns

                # Get accurate total size via dry run so the progress
                # denominator matches what will actually be downloaded.
                size_estimated = False
                stale: dict[str, tuple[int, int]] = {}
                try:
                    dry_result = await asyncio.wait_for(
                        asyncio.to_thread(
                            snapshot_download,
                            **dl_kwargs,
                            dry_run=True,
                        ),
                        timeout=30,
                    )
                    task.total_size = sum(f.file_size for f in dry_result)
                    try:
                        stale = await asyncio.to_thread(
                            _stale_local_files, target_dir, dry_result
                        )
                    except Exception as e:  # noqa: BLE001 - progress only
                        logger.debug(
                            "Could not find outdated files for %s: %s",
                            task.repo_id,
                            e,
                        )
                except Exception as e:
                    if size_estimate:
                        task.total_size = size_estimate
                        size_estimated = True
                        detail = "Estimated total size from Hub metadata."
                    else:
                        detail = "Progress estimation will be unavailable."
                    logger.warning(f"Dry run failed for {task.repo_id}: {e}. {detail}")

                stale_bytes = sum(size for size, _ in stale.values())
                local_bytes = max(
                    0,
                    await asyncio.to_thread(self._get_dir_size, target_dir, task.files)
                    - stale_bytes,
                )
                await asyncio.to_thread(self._check_disk_preflight, task, local_bytes)

                wire_counter = _WireCounter()
                self._progress_tasks[task_id] = asyncio.create_task(
                    self._poll_progress(task_id, target_dir, wire_counter, stale)
                )

                resume_via_http = resuming and await asyncio.to_thread(
                    self._has_partial_incomplete, target_dir
                )
                xet_error: Exception | None = None
                if resume_via_http:
                    logger.info(
                        "Resuming partial files for %s over HTTP range requests.",
                        task.repo_id,
                    )
                    await self._run_http_fallback(task_id, dl_kwargs)
                else:
                    payload = asyncio.get_running_loop().run_in_executor(
                        None,
                        functools.partial(
                            snapshot_download,
                            **dl_kwargs,
                            tqdm_class=_make_cancellable_tqdm(
                                lambda: (
                                    task_id in self._cancelled
                                    or task_id in self._paused
                                ),
                                on_wire_bytes=wire_counter.add,
                            ),
                        ),
                    )
                    try:
                        # The HTTP fallback must not overlap this writer.
                        # A cancel holds the semaphore until the writer stops.
                        await asyncio.shield(payload)
                    except asyncio.CancelledError:
                        await self._reap_payload(payload)
                        raise
                    except Exception as error:
                        stalled = self._stalled.pop(task_id, None)
                        if stalled is not None:
                            xet_error = stalled
                        elif _is_xet_transport_error(error):
                            xet_error = error
                        else:
                            raise
                    else:
                        xet_error = self._stalled.pop(task_id, None)

                if xet_error is not None:
                    if task_id in self._cancelled or task_id in self._paused:
                        raise _DownloadCancelled()
                    logger.warning(
                        "Xet download failed for %s: %s. "
                        "Retrying once over HTTP.",
                        task.repo_id,
                        xet_error,
                    )
                    progress_task = self._progress_tasks.pop(task_id, None)
                    if progress_task and not progress_task.done():
                        progress_task.cancel()
                    # The HTTP worker refetches the payload, so xet's wire
                    # bytes do not carry over.
                    self._progress_tasks[task_id] = asyncio.create_task(
                        self._poll_progress(task_id, target_dir, _WireCounter(), stale)
                    )
                    try:
                        await self._run_http_fallback(task_id, dl_kwargs)
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        fallback_error = self._stalled.pop(task_id, None) or error
                        raise _NonXetDownloadError(
                            "Xet download failed "
                            f"({xet_error}); HTTP fallback also failed "
                            f"({fallback_error})"
                        ) from error

                # Check if cancelled or paused while downloading
                if task_id in self._cancelled or task_id in self._paused:
                    return

                if remote_names is not None:
                    try:
                        removed = await asyncio.to_thread(
                            _remove_deleted_files, target_dir, remote_names
                        )
                        if removed:
                            logger.info(
                                f"Removed {len(removed)} file(s) no longer in "
                                f"{task.repo_id}: {', '.join(removed)}"
                            )
                    except Exception as e:  # noqa: BLE001 - the download succeeded
                        logger.warning(
                            f"Could not remove old files for {task.repo_id}: {e}"
                        )

                downloaded = (
                    await asyncio.to_thread(self._get_dir_size, target_dir, task.files)
                    if size_estimated or not task.total_size
                    else task.total_size
                )
                await self._complete_download(task, target_dir, downloaded)

        except (_DownloadCancelled, asyncio.CancelledError):
            if task_id in self._paused or task.status == DownloadStatus.PAUSED:
                task.status = DownloadStatus.PAUSED
                task.speed_bps = 0.0
                task.eta_speed_bps = 0.0
                task.partial_bytes_on_disk = None
            else:
                if task.status not in (
                    DownloadStatus.CANCELLED,
                    DownloadStatus.FAILED,
                ):
                    task.status = DownloadStatus.CANCELLED
                try:
                    await asyncio.to_thread(self._cleanup_partial, task)
                except Exception as e:
                    logger.error(
                        f"Failed to clean up cancelled download {task.repo_id}: {e}"
                    )
        # GatedRepoError subclasses RepositoryNotFoundError.
        except GatedRepoError:
            task.status = DownloadStatus.FAILED
            task.error = (
                f"Repository '{task.repo_id}' is gated. "
                "Please provide a valid HF token with access."
            )
            logger.error(f"Gated repo access denied: {task.repo_id}")
        except RepositoryNotFoundError:
            task.status = DownloadStatus.FAILED
            task.error = (
                f"Repository not found: {task.repo_id}. "
                "This may be a gated model that requires HuggingFace authentication."
            )
            logger.error(f"Repository not found: {task.repo_id}")
        except InsufficientDiskSpaceError as e:
            if (
                task_id not in self._cancelled
                and task_id not in self._paused
                and task.status != DownloadStatus.FAILED
            ):
                task.status = DownloadStatus.FAILED
                task.error = str(e)
                logger.warning("Disk preflight failed for %s: %s", task.repo_id, e)
        except Exception as e:
            # Do not clobber an earlier terminal error or a user cancellation/pause.
            if (
                task_id not in self._cancelled
                and task_id not in self._paused
                and task.status != DownloadStatus.FAILED
            ):
                task.status = DownloadStatus.FAILED
                task.error = str(e)
                logger.error(f"Download failed for {task.repo_id}: {e}")
                # A killed HTTP fallback child skips hub's own temp file cleanup.
                try:
                    await asyncio.to_thread(
                        self._cleanup_partial, task, orphans_only=True
                    )
                except Exception as cleanup_error:
                    logger.error(
                        f"Failed to clean up failed download {task.repo_id}: "
                        f"{cleanup_error}"
                    )
        finally:
            self._stalled.pop(task_id, None)
            self._finish_run_finally(task_id)

    async def _run_http_fallback(
        self,
        task_id: str,
        dl_kwargs: dict,
    ) -> None:
        env = os.environ.copy()
        env["HF_HUB_DISABLE_XET"] = "1"
        payload = json.dumps({"kwargs": dl_kwargs}).encode()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            _NON_XET_WORKER_MODULE,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._fallback_processes[task_id] = process

        try:
            stdout, _ = await process.communicate(input=payload)
            try:
                response = json.loads(stdout.decode())
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise _NonXetDownloadError(
                    f"HTTP fallback process exited with code {process.returncode}"
                ) from error
            if process.returncode != 0 or not response.get("ok"):
                error_type = response.get("error_type", "DownloadError")
                message = response.get("message", "unknown error")
                raise _NonXetDownloadError(f"{error_type}: {message}")
        except asyncio.CancelledError:
            await self._stop_subprocess(process)
            raise
        finally:
            self._fallback_processes.pop(task_id, None)

    @staticmethod
    async def _stop_subprocess(process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        try:
            process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=_SUBPROCESS_TERMINATE_TIMEOUT,
            )
            return
        except TimeoutError:
            try:
                process.terminate()
            except ProcessLookupError:
                return
        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=_SUBPROCESS_TERMINATE_TIMEOUT,
            )
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                return
            await process.wait()

    async def _poll_progress(
        self,
        task_id: str,
        target_dir: Path,
        wire: _WireCounter | None = None,
        stale: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        """Poll the target directory to estimate download progress.

        Uses both directory size and file modification times to detect
        activity. huggingface_hub pre-allocates large files and fills them
        in, so size alone may not change for extended periods. File mtimes
        are updated on each write syscall and serve as a more reliable
        liveness signal.

        The wire counter covers xet's fetch phase, where bytes arrive on the
        network long before they reach disk: it feeds progress, speed, and
        stall liveness.

        ``stale`` files are left out of the disk reading. Hub deletes them
        before refetching, which would otherwise hide disk growth.
        """
        wire = wire or _WireCounter()
        # Own copy: _stale_bytes forgets replaced files as they go.
        stale = dict(stale or {})
        task = self._tasks.get(task_id)
        if task is None:
            return

        try:
            last_activity = await asyncio.to_thread(
                self._get_download_activity, target_dir, task.files
            )
            if task.status != DownloadStatus.DOWNLOADING:
                return
            last_activity_at = time.monotonic()
            observed_activity = False
            # Prime both meters before the first sleep.
            speed_meter = _SpeedMeter()
            speed_meter.add(last_activity.files, now=last_activity_at)
            wire_meter = _WireSpeedMeter()
            wire_meter.add(wire.value, now=last_activity_at)
            # Allocated blocks can jump ahead of the bytes written, so the readout
            # never exceeds how fast the reported bytes move.
            reported_meter = _WireSpeedMeter()
            # Rate of the reported bytes, so a disk flush of fetched bytes does not
            # count twice. Fed from the first moving tick to skip startup idle time.
            eta_meter = _WireSpeedMeter(window=_ETA_WINDOW)
            eta_started_at: float | None = None
            last_wire = wire.value
            # A resume fetches only missing bytes, so wire bytes add to this.
            initial_stale = (
                await asyncio.to_thread(_stale_bytes, stale, last_activity.files)
                if stale
                else 0
            )
            if task.status != DownloadStatus.DOWNLOADING:
                return
            base_logical = last_activity.logical_size - initial_stale

            while task.status == DownloadStatus.DOWNLOADING:
                await asyncio.sleep(_PROGRESS_POLL_INTERVAL)

                if task.status != DownloadStatus.DOWNLOADING:
                    break

                activity = await asyncio.to_thread(
                    self._get_download_activity, target_dir, task.files
                )
                if task.status != DownloadStatus.DOWNLOADING:
                    break

                wire_now = wire.value
                stale_size = (
                    await asyncio.to_thread(_stale_bytes, stale, activity.files)
                    if stale
                    else 0
                )
                if task.status != DownloadStatus.DOWNLOADING:
                    break
                logical = activity.logical_size - stale_size

                # Add wire bytes the disk has not caught up with yet.
                disk_growth = max(0, logical - base_logical)
                reported = logical + max(0, wire_now - disk_growth)
                if task.total_size > 0:
                    reported = min(reported, task.total_size)

                disk_bps = speed_meter.add(activity.files)
                wire_bps = wire_meter.add(wire_now)
                reported_bps = reported_meter.add(reported)
                # Both meters see the same payload, so never sum them.
                eta_started_at = self._update_task_progress(
                    task,
                    reported,
                    min(max(disk_bps, wire_bps), reported_bps),
                    eta_started_at,
                    eta_meter,
                )

                wire_moved = wire_now > last_wire
                last_wire = wire_now

                if activity != last_activity:
                    # A zero-byte temp file or metadata touch is not payload
                    # progress. APFS allocated blocks increase when bytes are
                    # actually written, including into sparse/preallocated files.
                    if activity.allocated_size > last_activity.allocated_size:
                        observed_activity = True
                    last_activity = activity
                    last_activity_at = time.monotonic()
                    continue

                if wire_moved:
                    # Wire bytes mean the token/CAS handshake is done.
                    observed_activity = True
                    last_activity_at = time.monotonic()
                    continue

                timeout = (
                    _STALL_TIMEOUT
                    if observed_activity
                    else _STARTUP_STALL_TIMEOUT
                )
                if time.monotonic() - last_activity_at > timeout:
                    phase = "active" if observed_activity else "startup"
                    process = self._fallback_processes.get(task_id)
                    transport = "HTTP fallback" if process else "Xet"
                    stalled = _DownloadStalledError(
                        transport=transport,
                        phase=phase,
                        timeout=timeout,
                    )
                    self._stalled[task_id] = stalled
                    logger.warning(
                        "%s for %s (task_id=%s)",
                        stalled,
                        task.repo_id,
                        task_id,
                    )
                    if process is not None:
                        await self._stop_subprocess(process)
                    else:
                        abort_xet_session()
                    break
        except asyncio.CancelledError:
            pass
        finally:
            task.speed_bps = 0.0
            task.eta_speed_bps = 0.0

    @staticmethod
    def _has_partial_incomplete(target_dir: Path) -> bool:
        staging_dir = target_dir / ".cache" / "huggingface" / "download"
        if not staging_dir.is_dir():
            return False
        return any(staging_dir.rglob("*.incomplete"))

    def _cleanup_partial(
        self, task: DownloadTask, *, orphans_only: bool = False
    ) -> None:
        """Remove hub's partial files and keep finished files for resume.

        ``.metadata`` files stay so a retry can skip files it already verified.
        With ``orphans_only``, files stay while any hub lock here is held.
        """
        staging_dir = (
            self._model_dir / task.repo_id / ".cache" / "huggingface" / "download"
        )
        if not staging_dir.is_dir():
            return
        # List first: a live writer already holds the lock of any file seen now.
        partials = list(staging_dir.rglob("*.incomplete"))
        if orphans_only and partials and _hub_lock_held(staging_dir):
            logger.info(
                f"Kept {len(partials)} in-progress file(s), a hub lock is held "
                f"or could not be checked: {staging_dir}"
            )
            return
        for partial in partials:
            try:
                # A writer that finished after the listing renamed its file.
                partial.unlink(missing_ok=True)
            except OSError as e:
                logger.error(f"Failed to clean up {partial}: {e}")
        if partials:
            logger.info(
                f"Cleaned up {len(partials)} in-progress file(s): "
                f"{staging_dir}"
            )
