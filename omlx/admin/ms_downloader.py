# SPDX-License-Identifier: Apache-2.0
"""ModelScope model downloader for oMLX admin panel.

Downloads models from ModelScope Hub using the modelscope SDK's snapshot_download
with directory-size-based progress polling.
"""

import asyncio
import contextlib
import functools
import logging
import os
import shutil
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests

from ._disk_preflight import InsufficientDiskSpaceError
from ._path_confinement import resolve_confined_model_path
from .hf_downloader import (
    _ETA_WARMUP,
    _ETA_WINDOW,
    DownloadStatus,
    DownloadTask,
    _BaseDownloader,
    _describe_repo_files,
    _format_model_size,
    _format_param_count,
    _SpeedMeter,
    _WireSpeedMeter,
    extract_model_capabilities,
    parse_capabilities_param,
)

logger = logging.getLogger(__name__)

# Check if modelscope SDK is available
MS_SDK_AVAILABLE = False
try:
    from modelscope import snapshot_download as ms_snapshot_download
    from modelscope.hub.api import HubApi as MSHubApi

    MS_SDK_AVAILABLE = True
except ImportError:
    ms_snapshot_download = None  # type: ignore[assignment]
    MSHubApi = None  # type: ignore[assignment, misc]

# Timeout for ModelScope API calls (seconds).
_MS_API_TIMEOUT = 15

# Seconds with no download progress before considering the download stalled.
_STALL_TIMEOUT = 300

_PROGRESS_POLL_INTERVAL = 0.5

# Default ModelScope API base URL.
_DEFAULT_MS_ENDPOINT = "https://modelscope.cn"

# Minimum downloads to be included in recommendations.
_MIN_DOWNLOADS = 50


def _get_ms_endpoint() -> str:
    """Get the configured ModelScope endpoint URL."""
    # Check environment variable first (set by CLI/settings)
    endpoint = os.environ.get("MODELSCOPE_DOMAIN", "")
    if endpoint:
        return endpoint.rstrip("/")

    try:
        from ..settings import get_settings

        endpoint = get_settings().modelscope.endpoint
        if endpoint:
            return endpoint.rstrip("/")
    except (RuntimeError, AttributeError):
        pass

    return _DEFAULT_MS_ENDPOINT


def _get_ms_api():
    """Create ModelScope HubApi instance.

    Returns:
        HubApi instance or None if SDK not available.
    """
    if not MS_SDK_AVAILABLE:
        return None
    return MSHubApi()


def _extract_model_size_from_files(file_list: list) -> int:
    """Calculate total file size from a list of file metadata dicts."""
    total = 0
    for f in file_list:
        size = f.get("Size") or f.get("size") or 0
        if isinstance(size, (int, float)):
            total += int(size)
    return total


# ---------------------------------------------------------------------------
# Per-model enrichment (size + param count)
#
# ModelScope's list_models endpoint returns Path/Name/Downloads/Likes/Stars
# but rarely populates StorageSize, and never returns a parameter count.
# To match HuggingFace's recommended-models card data, we enrich each entry
# with a config.json fetch (for params) and — when StorageSize was missing —
# a model-detail fetch (for size).
#
# Cached in-process for 24 hours since config.json content for a model
# doesn't change in practice; this keeps subsequent page loads of the
# Downloads tab essentially free.

_ENRICH_CACHE: dict[str, tuple[float, dict]] = {}
_ENRICH_CACHE_TTL = 24 * 3600  # 24h — config.json is effectively immutable
_ENRICH_CACHE_MAX = 1024       # bound memory under aggressive search/list use
_ENRICH_CONCURRENCY = 8        # parallel fetches per recommended/search call


def _enrich_cache_get(model_id: str) -> Optional[dict]:
    entry = _ENRICH_CACHE.get(model_id)
    if entry is None:
        return None
    ts, data = entry
    if time.time() - ts > _ENRICH_CACHE_TTL:
        _ENRICH_CACHE.pop(model_id, None)
        return None
    return data


def _enrich_cache_put(model_id: str, data: dict) -> None:
    if len(_ENRICH_CACHE) >= _ENRICH_CACHE_MAX:
        # Drop the oldest entry. O(N) on eviction but N is bounded at MAX
        # and evictions are rare in practice (24h TTL >> page-load rate).
        oldest = min(_ENRICH_CACHE, key=lambda k: _ENRICH_CACHE[k][0])
        _ENRICH_CACHE.pop(oldest, None)
    _ENRICH_CACHE[model_id] = (time.time(), data)


def _estimate_params_from_config(config: Optional[dict]) -> int:
    """Estimate decoder-transformer parameter count from a HF-style config.

    Handles dense Llama/Qwen/Mistral families and MoE variants
    (num_local_experts / num_experts). Returns 0 when required fields are
    missing — caller should render a blank rather than display a wrong
    number. The estimate is intentionally a rough headline figure (≈±5%);
    the goal is to surface "~7B" vs "~14B", not to match the checkpoint
    byte-for-byte.
    """
    if not isinstance(config, dict):
        return 0
    try:
        vocab_size = int(config.get("vocab_size", 0))
        hidden_size = int(config.get("hidden_size", 0))
        num_layers = int(config.get("num_hidden_layers", 0))
    except (TypeError, ValueError):
        return 0

    if not (vocab_size and hidden_size and num_layers):
        return 0

    try:
        intermediate_size = int(config.get("intermediate_size", 0))
        num_heads = int(config.get("num_attention_heads", 0))
        num_kv = int(config.get("num_key_value_heads", num_heads))
        head_dim = int(config.get("head_dim", 0)) or (
            hidden_size // num_heads if num_heads else 0
        )
        num_experts = int(
            config.get("num_local_experts")
            or config.get("num_experts")
            or 1
        )
        tie_embeddings = bool(config.get("tie_word_embeddings", True))
    except (TypeError, ValueError):
        return 0

    embeddings = vocab_size * hidden_size

    # Attention: Q + O are full hidden_size; K + V are reduced for GQA.
    if num_heads and head_dim:
        attn = (
            2 * hidden_size * (num_heads * head_dim)
            + 2 * hidden_size * (num_kv * head_dim)
        )
    else:
        attn = 4 * hidden_size * hidden_size

    # Gated MLP (Llama/Qwen style): gate + up + down projections.
    # MoE multiplies the FFN by the number of experts.
    if intermediate_size:
        ffn = num_experts * 3 * hidden_size * intermediate_size
    else:
        ffn = 8 * hidden_size * hidden_size

    layer_norms = 2 * hidden_size
    per_layer = attn + ffn + layer_norms

    total = embeddings + num_layers * per_layer + hidden_size
    if not tie_embeddings:
        total += vocab_size * hidden_size  # untied LM head

    return total


def _apply_ms_api_token(api: object, token: str | None) -> None:
    """Attach a per-request Bearer token to a HubApi instance without mutating globals."""
    if not token:
        return
    existing = getattr(api, "headers", None)
    headers = dict(existing) if isinstance(existing, dict) else {}
    headers["Authorization"] = f"Bearer {token}"
    api_obj: Any = api
    api_obj.headers = headers


def _detect_ms_model_format(entry: dict, repo_id: str) -> str | None:
    """Detect explicit model format ('gguf' or 'mlx') from metadata or repo naming."""
    tokens: set[str] = set()
    for field in ("Tags", "Libraries", "Frameworks"):
        raw = entry.get(field)
        if isinstance(raw, str):
            tokens.update(t.strip().lower() for t in raw.split(",") if t.strip())
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    tokens.add(item.strip().lower())
    repo_lower = repo_id.lower()
    if "gguf" in tokens or "gguf" in repo_lower:
        return "gguf"
    if "mlx" in tokens or "mlx" in repo_lower:
        return "mlx"
    return None


def _timestamp_sort_key(value: object) -> float | None:
    """Parse a ModelScope timestamp (epoch s/ms or ISO string) into epoch seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        return ts / 1000.0 if ts > 1e12 else ts
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            ts = float(raw)
            return ts / 1000.0 if ts > 1e12 else ts
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


async def _fetch_model_config(model_id: str, token: str | None = None) -> dict | None:
    """Fetch and parse a model's config.json from ModelScope.

    Returns None on any error (network, non-200, non-JSON) so callers can
    treat the field as absent without raising.
    """
    if not model_id:
        return None
    import json

    endpoint = _get_ms_endpoint()
    url = (
        f"{endpoint}/api/v1/models/{model_id}/repo"
        f"?FilePath=config.json&Revision=master"
    )
    req_kwargs: dict[str, Any] = {"timeout": _MS_API_TIMEOUT}
    if token:
        req_kwargs["headers"] = {"Authorization": f"Bearer {token}"}
    try:
        resp = await asyncio.wait_for(
            asyncio.to_thread(requests.get, url, **req_kwargs),
            timeout=_MS_API_TIMEOUT + 5,
        )
        if resp.status_code != 200:
            return None
        return json.loads(resp.text)
    except Exception as e:
        logger.debug(f"config.json fetch failed for {model_id}: {e}")
        return None


async def _fetch_model_detail_size(model_id: str) -> int:
    """Fetch a model's storage size via the detail endpoint.

    Used as a fallback when list_models didn't populate StorageSize.
    ModelInfos.safetensor.model_size is an element count, not bytes, so
    only the repository StorageSize is used. Returns 0 on any error.
    """
    if not model_id:
        return 0
    endpoint = _get_ms_endpoint()
    url = f"{endpoint}/api/v1/models/{model_id}"
    try:
        resp = await asyncio.wait_for(
            asyncio.to_thread(requests.get, url, timeout=_MS_API_TIMEOUT),
            timeout=_MS_API_TIMEOUT + 5,
        )
        if resp.status_code != 200:
            return 0
        data = resp.json().get("Data") or {}
        size = data.get("StorageSize") or 0
        return int(size) if isinstance(size, (int, float, str)) else 0
    except (TypeError, ValueError):
        return 0
    except Exception as e:
        logger.debug(f"model detail fetch failed for {model_id}: {e}")
        return 0


async def _enrich_ms_entry(entry: dict, sem: asyncio.Semaphore) -> dict:
    """Add size + params to a parsed model entry.

    Concurrent fetches are gated by `sem`; per-model results are cached
    in-process for 24h so subsequent page loads don't re-issue requests.
    Mutates and returns the same dict for ergonomic gather() pipelines.
    """
    model_id = entry.get("repo_id") or ""
    if not model_id:
        return entry

    cached = _enrich_cache_get(model_id)
    if cached is not None:
        c_size = cached.get("size") or 0
        c_params = cached.get("params") or 0
        if c_size and not entry.get("size"):
            entry["size"] = c_size
            entry["size_formatted"] = _format_model_size(c_size)
        if c_params:
            entry["params"] = c_params
            entry["params_formatted"] = _format_param_count(c_params)
        return entry

    async with sem:
        config_task = asyncio.create_task(_fetch_model_config(model_id))
        need_size = (entry.get("size") or 0) <= 0
        detail_task = (
            asyncio.create_task(_fetch_model_detail_size(model_id))
            if need_size else None
        )

        config = await config_task
        params = _estimate_params_from_config(config)

        size = entry.get("size") or 0
        if detail_task is not None:
            size = await detail_task

    _enrich_cache_put(model_id, {"size": size, "params": params})

    if size and not entry.get("size"):
        entry["size"] = size
        entry["size_formatted"] = _format_model_size(size)
    if params:
        entry["params"] = params
        entry["params_formatted"] = _format_param_count(params)
    return entry


def _extract_ms_raw_metadata(entry: dict) -> tuple[str | None, list[str]]:
    """Collect pipeline_tag and tag strings from a raw ModelScope entry."""
    pipeline_tag = entry.get("PipelineTag") or entry.get("pipeline_tag")
    if not isinstance(pipeline_tag, str):
        pipeline_tag = None

    raw_tags: list[str] = []
    for field in ("Tags", "tags", "Tasks", "tasks"):
        items = entry.get(field)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, str) and item.strip():
                raw_tags.append(item)
            elif isinstance(item, dict):
                name = item.get("Name") or item.get("name") or item.get("Task")
                if isinstance(name, str) and name.strip():
                    raw_tags.append(name)

    for field in ("Task", "task", "Domain", "domain"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            raw_tags.append(val)
        elif isinstance(val, dict):
            name = val.get("Name") or val.get("name")
            if isinstance(name, str) and name.strip():
                raw_tags.append(name)

    return pipeline_tag, raw_tags


def _parse_ms_model_entry(entry: dict) -> dict:
    """Parse a ModelScope API model entry into a normalized dict.

    Args:
        entry: Raw model dict from ModelScope API.

    Returns:
        Normalized model dict matching the HF format.
    """
    # Path (REST) or Owner (SDK) is the organization, Name is the model
    path = entry.get("Path") or entry.get("Owner") or ""
    name = entry.get("Name") or ""
    if path and name:
        model_id = f"{path}/{name}"
    elif name:
        model_id = name
    else:
        model_id = path

    downloads = entry.get("Downloads") or 0
    likes = entry.get("Likes") or entry.get("Stars") or 0
    # StorageSize is the total size in bytes
    size = entry.get("StorageSize") or 0
    created_at = (
        entry.get("CreatedTime")
        or entry.get("GmtCreate")
        or entry.get("created_at")
        or ""
    )
    updated_at = (
        entry.get("LastUpdatedTime")
        or entry.get("GmtModified")
        or entry.get("UpdatedTime")
        or entry.get("updated_at")
        or ""
    )
    pipeline_tag, raw_tags = _extract_ms_raw_metadata(entry)
    capabilities = extract_model_capabilities(
        pipeline_tag=pipeline_tag,
        tags=raw_tags,
    )

    return {
        "repo_id": model_id,
        "name": name or model_id.split("/")[-1],
        "capabilities": capabilities,
        "downloads": downloads,
        "likes": likes,
        "trending_score": 0,
        "size": size,
        "size_formatted": _format_model_size(size) if size > 0 else "",
        "params": None,
        "params_formatted": None,
        "model_format": _detect_ms_model_format(entry, model_id),
        "created_at": created_at,
        "updated_at": updated_at,
    }


async def _fetch_ms_models_rest(
    query: str = "",
    page_size: int = 200,
) -> list[dict]:
    """Fetch models from ModelScope REST API without org restriction.

    Used when mlx_only is disabled to search across all organizations.

    Args:
        query: Optional search query to filter by model name.
        page_size: Number of models to fetch.

    Returns:
        List of raw model entry dicts from the API response.
    """
    endpoint = _get_ms_endpoint()
    url = f"{endpoint}/api/v1/models/"
    payload: dict = {"PageSize": page_size}
    if query:
        payload["Name"] = query
    try:
        resp = await asyncio.wait_for(
            asyncio.to_thread(
                requests.put, url, json=payload, timeout=_MS_API_TIMEOUT
            ),
            timeout=_MS_API_TIMEOUT + 5,
        )
        if resp.status_code == 200:
            data = resp.json().get("Data", {})
            return data.get("Models", data.get("models", []))
    except Exception as e:
        logger.warning(f"ModelScope REST API fetch failed: {e}")
    return []


class _DownloadAborted(BaseException):
    """Stops a cancelled transfer. The SDK retries on any Exception."""


class _AbortCallback:
    """ModelScope progress callback that stops a cancelled transfer.

    The SDK creates one per file and calls ``update()`` per chunk.
    """

    def __init__(self, should_abort: Callable[[], bool], filename: str, file_size: int):
        self._should_abort = should_abort
        if should_abort():
            raise _DownloadAborted()

    def update(self, size: int) -> None:
        if self._should_abort():
            raise _DownloadAborted()

    def end(self) -> None:
        pass


class MSDownloader(_BaseDownloader):
    """Manages ModelScope model downloads with progress tracking.

    Uses modelscope.snapshot_download() for actual downloads and polls
    the target directory size to estimate progress.

    Args:
        model_dir: Directory where downloaded models are stored.
        on_complete: Async callback invoked when a download completes successfully.
    """

    _log_prefix: str = "MS"
    _cancel_error: str | None = "Cancellation requested. Download will stop shortly."

    @staticmethod
    async def _list_raw_models(
        *,
        mlx_only: bool,
        page_size: int,
        query: str | None = None,
        warn: bool = False,
    ) -> list[dict] | None:
        if not mlx_only:
            return await _fetch_ms_models_rest(query=query, page_size=page_size)
        api = _get_ms_api()
        if api is None:
            logger.warning("ModelScope SDK not available")
            return None
        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(api.list_models, "mlx-community", page_size=page_size),
                timeout=_MS_API_TIMEOUT + 5,
            )
        except Exception as e:
            (logger.warning if warn else logger.error)(f"ModelScope request failed: {e}")
            return None
        return data.get("Models") or data.get("models") or []

    @staticmethod
    async def get_recommended_models(
        max_memory_bytes: int,
        limit: int = 60,
        result_limit: int = 50,
        mlx_only: bool = True,
    ) -> dict:
        """Fetch trending and popular models from ModelScope.

        When mlx_only is True, uses SDK to list models from mlx-community
        organization. When False, uses REST API to search all organizations.

        Args:
            max_memory_bytes: Maximum model size in bytes (typically system memory).
            limit: Number of models to fetch per category.
            result_limit: Maximum number of models to return per category.
            mlx_only: If True, restrict to mlx-community organization.

        Returns:
            Dict with 'trending' and 'popular' lists.
        """

        async def _fetch() -> list[dict]:
            models_data = await MSDownloader._list_raw_models(
                mlx_only=mlx_only, page_size=limit, warn=True
            )
            if models_data is None:
                return []

            results = []
            for entry in models_data:
                m = _parse_ms_model_entry(entry)
                downloads = m.get("downloads", 0)
                size = m.get("size", 0)
                # Filter by minimum downloads
                if downloads < _MIN_DOWNLOADS:
                    continue
                # Filter by memory size (only when list_models already had
                # a size — enrichment may reveal more below).
                if size > 0 and size > max_memory_bytes:
                    continue
                results.append(m)
                if len(results) >= result_limit * 2:
                    break

            return results

        models = await _fetch()

        # Enrich with size + params from per-model config.json / detail
        # fetches. Bounded concurrency keeps the call to ~1–2s for a full
        # page; results are cached in-process so subsequent loads are free.
        if models:
            sem = asyncio.Semaphore(_ENRICH_CONCURRENCY)
            enriched = await asyncio.gather(
                *(_enrich_ms_entry(m, sem) for m in models),
                return_exceptions=True,
            )
            models = [m for m in enriched if isinstance(m, dict)]

            # Re-apply the memory filter now that enrichment may have
            # supplied a real size for entries that list_models reported
            # as 0. Entries that still have no size are kept (better to
            # show with a blank size than hide a candidate the user has
            # enough RAM for).
            models = [
                m for m in models
                if (m.get("size", 0) == 0) or (m["size"] <= max_memory_bytes)
            ]

        # Sort by downloads for popular, keep original order for trending
        trending = models[:result_limit]
        popular = sorted(models, key=lambda x: x.get("downloads", 0), reverse=True)[:result_limit]

        return {
            "trending": trending,
            "popular": popular,
        }

    @staticmethod
    async def search_models(
        query: str,
        sort: str = "trending",
        limit: int = 100,
        mlx_only: bool = True,
        model_format: str | None = None,
        capabilities: list[str] | str | None = None,
    ) -> dict:
        """Search models on ModelScope.

        When resolved format is ``mlx``, uses SDK to list models from
        mlx-community and filters by query string. When ``gguf`` or ``all``,
        uses REST API to search across all organizations and filters GGUF
        candidates when ``model_format == "gguf"``.

        Args:
            query: Search query string.
            sort: Sort order (trending/downloads/created/updated/most_params/
                least_params/largest/smallest).
            limit: Maximum number of results to return.
            mlx_only: Legacy flag; if model_format is None, True means 'mlx'
                and False means 'all'.
            model_format: Optional format filter ('mlx', 'gguf', 'all').
            capabilities: Optional list or comma-separated capability filter
                (vision, tools, reasoning, embedding). Models must match all.

        Returns:
            Dict with 'models' list and 'total' count.
        """
        resolved_format = (
            model_format if model_format is not None else ("mlx" if mlx_only else "all")
        )
        requested_caps = parse_capabilities_param(capabilities)
        models_data = await MSDownloader._list_raw_models(
            mlx_only=(resolved_format == "mlx"), page_size=200, query=query
        )
        if models_data is None:
            return {"models": [], "total": 0}

        # Filter by query string (case-insensitive) and requested model format
        query_lower = query.lower()
        filtered = []
        for entry in models_data:
            name = entry.get("Name", "")
            if query_lower not in name.lower():
                continue
            m = _parse_ms_model_entry(entry)
            if resolved_format == "gguf" and m.get("model_format") != "gguf":
                continue
            if requested_caps and not all(
                cap in m["capabilities"] for cap in requested_caps
            ):
                continue
            filtered.append(m)

        # Enrich size/params with bounded concurrency when sorting by them
        if sort in ("most_params", "least_params", "largest", "smallest") and filtered:
            sem = asyncio.Semaphore(_ENRICH_CONCURRENCY)
            enriched = await asyncio.gather(
                *(_enrich_ms_entry(m, sem) for m in filtered),
                return_exceptions=True,
            )
            filtered = [m for m in enriched if isinstance(m, dict)]

        # Sort results across all 8 CLI sort modes
        if sort == "downloads":
            filtered.sort(key=lambda x: x.get("downloads") or 0, reverse=True)
        elif sort == "created":
            filtered.sort(
                key=lambda x: (
                    (1, ts)
                    if (ts := _timestamp_sort_key(x.get("created_at"))) is not None
                    else (0, 0.0)
                ),
                reverse=True,
            )
        elif sort == "updated":
            filtered.sort(
                key=lambda x: (
                    (1, ts)
                    if (ts := _timestamp_sort_key(x.get("updated_at"))) is not None
                    else (0, 0.0)
                ),
                reverse=True,
            )
        elif sort == "most_params":
            filtered.sort(
                key=lambda x: (
                    (1, x["params"]) if (x.get("params") or 0) > 0 else (0, 0)
                ),
                reverse=True,
            )
        elif sort == "least_params":
            filtered.sort(
                key=lambda x: (
                    (0, x["params"]) if (x.get("params") or 0) > 0 else (1, 0)
                )
            )
        elif sort == "largest":
            filtered.sort(
                key=lambda x: ((1, x["size"]) if (x.get("size") or 0) > 0 else (0, 0)),
                reverse=True,
            )
        elif sort == "smallest":
            filtered.sort(
                key=lambda x: ((0, x["size"]) if (x.get("size") or 0) > 0 else (1, 0))
            )
        # 'trending' preserves original API ordering

        # Limit results
        results = filtered[:limit]

        return {
            "models": results,
            "total": len(filtered),
        }

    @staticmethod
    async def get_model_info(
        model_id: str,
        local_dir: Path | None = None,
        token: str | None = None,
    ) -> dict:
        """Fetch detailed model information from ModelScope.

        Args:
            model_id: ModelScope model ID (e.g., "qwen/Qwen2.5-7B-Instruct-MLX").
            local_dir: Optional local folder to mark files already downloaded.
            token: Optional per-request ModelScope token for private repos.

        Returns:
            Dict with model details including description, files, tags, etc.
        """
        api = _get_ms_api()
        if api is None:
            raise RuntimeError("ModelScope SDK not available")
        _apply_ms_api_token(api, token)

        # Get model metadata
        model_data = await asyncio.wait_for(
            asyncio.to_thread(api.get_model, model_id),
            timeout=_MS_API_TIMEOUT,
        )

        # get_model may return a string or dict depending on SDK version
        if isinstance(model_data, str):
            import json

            try:
                model_data = json.loads(model_data)
            except (json.JSONDecodeError, TypeError):
                model_data = {}

        if not isinstance(model_data, dict):
            model_data = {}

        # Get file list
        files = []
        total_file_size = 0
        try:
            file_list = await asyncio.wait_for(
                asyncio.to_thread(api.get_model_files, model_id),
                timeout=_MS_API_TIMEOUT,
            )
            for f in file_list or []:
                fname = f.get("Path") or f.get("Name", "")
                fsize = f.get("Size") or 0
                if isinstance(fsize, str):
                    try:
                        fsize = int(fsize)
                    except ValueError:
                        fsize = 0
                total_file_size += fsize
                files.append(
                    {
                        "name": fname,
                        "size": fsize,
                        "size_formatted": (
                            _format_model_size(fsize) if fsize > 0 else ""
                        ),
                    }
                )
        except Exception as e:
            logger.warning(f"Could not fetch file list for {model_id}: {e}")

        layout = await asyncio.to_thread(_describe_repo_files, files, local_dir)

        # Estimate parameter count from config.json (without touching _ENRICH_CACHE)
        config = await _fetch_model_config(model_id, token=token)
        estimated_params = _estimate_params_from_config(config)
        params = estimated_params if estimated_params > 0 else None
        params_formatted = _format_param_count(params) if params else None

        # Fetch model card (README.md) content
        model_card = ""
        try:
            endpoint = _get_ms_endpoint()
            readme_url = f"{endpoint}/api/v1/models/{model_id}/repo?FilePath=README.md&Revision=master"
            req_kwargs: dict[str, Any] = {"timeout": _MS_API_TIMEOUT}
            if token:
                req_kwargs["headers"] = {"Authorization": f"Bearer {token}"}
            resp = await asyncio.wait_for(
                asyncio.to_thread(
                    requests.get,
                    readme_url,
                    **req_kwargs,
                ),
                timeout=_MS_API_TIMEOUT + 5,
            )
            if resp.status_code == 200:
                model_card = _BaseDownloader._strip_yaml_front_matter(resp.text)
        except Exception:
            pass  # README not available

        # Extract metadata
        name = model_data.get("Name") or model_id
        downloads = model_data.get("Downloads") or 0
        likes = model_data.get("Likes") or model_data.get("Stars") or 0
        tags = model_data.get("Tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]

        return {
            "repo_id": model_id,
            "name": name,
            "model_card": model_card,
            "description": model_data.get("Description", ""),
            "files": files,
            "layout": layout,
            "tags": tags,
            "pipeline_tag": model_data.get("Task", ""),
            "params": params,
            "params_formatted": params_formatted,
            "size": total_file_size,
            "size_formatted": (
                _format_model_size(total_file_size) if total_file_size > 0 else ""
            ),
            "downloads": downloads,
            "likes": likes,
            "created_at": model_data.get("CreatedTime", ""),
            "updated_at": model_data.get("LastUpdatedTime", ""),
        }

    async def start_download(
        self, model_id: str, ms_token: str = ""
    ) -> DownloadTask:
        """Start downloading a model from ModelScope."""
        if not MS_SDK_AVAILABLE:
            raise RuntimeError(
                "ModelScope SDK not installed. "
                "Install with: pip install \"omlx[modelscope]\""
            )

        model_id = model_id.strip()
        parts = model_id.split("/")
        if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
            raise ValueError(
                f"Invalid model ID: '{model_id}'. "
                "Expected format: 'owner/model' (e.g., 'qwen/Qwen2.5-7B-Instruct-MLX')"
            )
        return self._enqueue_download(model_id, ms_token)

    async def retry_download(
        self, task_id: str, ms_token: str = ""
    ) -> DownloadTask:
        """Retry a failed or cancelled download, resuming from existing files."""
        return await self._retry_task(task_id, ms_token)

    async def resume_download(self, task_id: str, ms_token: str = "") -> DownloadTask:
        """Resume a paused ModelScope download from existing files on disk."""
        if not MS_SDK_AVAILABLE:
            raise RuntimeError(
                "ModelScope SDK not installed. "
                'Install with: pip install "omlx[modelscope]"'
            )
        return await super().resume_download(task_id, ms_token)

    async def _on_cancel_paused(self, task: DownloadTask) -> None:
        await asyncio.to_thread(
            self._cleanup_cancelled_target,
            self._model_dir / task.repo_id,
            task.repo_id,
        )

    def _cleanup_cancelled_target(self, target_dir: Path, repo_id: str) -> None:
        """Delete partial files and empty org folder after a cancelled MS download."""
        try:
            resolved = resolve_confined_model_path(
                target_dir, [self._model_dir], label="MS download target path"
            )
        except ValueError as exc:
            logger.warning("Skipping unsafe MS cleanup for %s: %s", repo_id, exc)
            return
        if resolved.exists():
            try:
                shutil.rmtree(resolved)
                logger.info("Cleaned up cancelled download: %s", resolved)
            except Exception as cleanup_err:
                logger.warning("Failed to clean up %s: %s", resolved, cleanup_err)
        model_root = self._model_dir.resolve()
        parent = resolved.parent
        if (
            parent != model_root
            and parent.is_relative_to(model_root)
            and parent.exists()
            and not any(parent.iterdir())
        ):
            try:
                parent.rmdir()
            except OSError as cleanup_err:
                logger.debug(
                    "Could not remove empty org folder %s: %s", parent, cleanup_err
                )

    async def _run_download(self, task_id: str, ms_token: str) -> None:
        """Execute a download task.

        Waits for the download semaphore (only one download runs at a time),
        then fetches file info for total size and runs snapshot_download in a
        thread while polling the target directory for progress updates.
        """
        task = self._tasks[task_id]

        try:
            async with self._download_sem:
                # Check if cancelled or paused while waiting in queue
                if task_id in self._cancelled or task_id in self._paused:
                    return

                self._resumed.discard(task_id)
                task.status = DownloadStatus.DOWNLOADING
                task.started_at = time.time()

                # Preserve {owner}/{model} layout to match other tools
                # (LMStudio, huggingface-cli) and avoid duplicate downloads
                # when sharing a model directory.
                target_dir = self._model_dir / task.repo_id

                # Get total file size for progress estimation and disk preflight
                try:
                    api = _get_ms_api()
                    if api:
                        file_list = await asyncio.wait_for(
                            asyncio.to_thread(api.get_model_files, task.repo_id),
                            timeout=_MS_API_TIMEOUT,
                        )
                        if file_list:
                            task.total_size = _extract_model_size_from_files(file_list)
                except Exception as e:
                    logger.warning(
                        f"Could not fetch file info for {task.repo_id}: {e}. "
                        "Progress estimation will be unavailable."
                    )

                local_bytes = await asyncio.to_thread(self._get_dir_size, target_dir)
                await asyncio.to_thread(self._check_disk_preflight, task, local_bytes)

                # Start progress polling
                self._progress_tasks[task_id] = asyncio.create_task(
                    self._poll_progress(task_id, target_dir)
                )

                # Build download kwargs
                dl_kwargs = {
                    "model_id": task.repo_id,
                    "local_dir": str(target_dir),
                }
                if ms_token:
                    dl_kwargs["token"] = ms_token

                # Cancel, stall and shutdown all move the task out of DOWNLOADING.
                abort = functools.partial(
                    _AbortCallback,
                    lambda: task.status != DownloadStatus.DOWNLOADING,
                )
                payload = asyncio.get_running_loop().run_in_executor(
                    None,
                    functools.partial(
                        ms_snapshot_download,
                        **dl_kwargs,
                        progress_callbacks=[abort],
                    ),
                )
                try:
                    await asyncio.shield(payload)
                except asyncio.CancelledError:
                    # A retry must not overlap this writer. Hold the semaphore
                    # until the SDK thread stops, even if cancelled again.
                    while not payload.done():
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait({payload})
                    payload.exception()  # Retrieved, so asyncio does not log it.
                    if task_id in self._cancelled and task_id not in self._paused:
                        await asyncio.to_thread(
                            self._cleanup_cancelled_target, target_dir, task.repo_id
                        )
                    raise

                if task_id in self._paused:
                    return

                # Check if cancelled while downloading - clean up downloaded files
                if task_id in self._cancelled:
                    logger.info(
                        "MS Download was cancelled during execution: %s. "
                        "Cleaning up downloaded files...",
                        task.repo_id,
                    )
                    await asyncio.to_thread(
                        self._cleanup_cancelled_target, target_dir, task.repo_id
                    )
                    return

                downloaded = task.total_size or await asyncio.to_thread(
                    self._get_dir_size, target_dir
                )
                await self._complete_download(
                    task,
                    target_dir,
                    downloaded,
                )

        except asyncio.CancelledError:
            if task_id in self._paused or task.status == DownloadStatus.PAUSED:
                task.status = DownloadStatus.PAUSED
                task.speed_bps = 0.0
                task.eta_speed_bps = 0.0
                task.partial_bytes_on_disk = None
            elif task.status not in (
                DownloadStatus.CANCELLED,
                DownloadStatus.FAILED,
            ):
                task.status = DownloadStatus.CANCELLED
        except InsufficientDiskSpaceError as e:
            if (
                task_id not in self._cancelled
                and task_id not in self._paused
                and task.status != DownloadStatus.FAILED
            ):
                task.status = DownloadStatus.FAILED
                task.error = str(e)
                logger.warning("MS disk preflight failed for %s: %s", task.repo_id, e)
        except Exception as e:
            if task_id not in self._cancelled and task_id not in self._paused:
                task.status = DownloadStatus.FAILED
                # Provide user-friendly error messages
                err_msg = str(e)
                if "NotExistError" in type(e).__name__ or "404" in err_msg:
                    task.error = (
                        f"Model not found: {task.repo_id}. "
                        "Please check the model ID and try again."
                    )
                elif "401" in err_msg or "403" in err_msg:
                    task.error = (
                        f"Access denied for '{task.repo_id}'. "
                        "Please provide a valid ModelScope token."
                    )
                else:
                    task.error = err_msg
                logger.error(f"MS Download failed for {task.repo_id}: {e}")
        finally:
            self._finish_run_finally(task_id)

    async def _poll_progress(self, task_id: str, target_dir: Path) -> None:
        """Poll the target directory to estimate download progress.

        Uses both directory size and file modification times to detect
        activity.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return

        last_size = 0
        last_activity_at = time.time()
        speed_meter = _SpeedMeter()
        # Rate of the reported bytes, fed from the first moving tick to skip
        # startup idle time.
        eta_meter = _WireSpeedMeter(window=_ETA_WINDOW)
        eta_started_at: float | None = None

        try:
            activity = await asyncio.to_thread(self._get_download_activity, target_dir)
            if task.status != DownloadStatus.DOWNLOADING:
                return
            speed_meter.add(activity.files)

            while task.status == DownloadStatus.DOWNLOADING:
                await asyncio.sleep(_PROGRESS_POLL_INTERVAL)

                if task.status != DownloadStatus.DOWNLOADING:
                    break

                activity = await asyncio.to_thread(
                    self._get_download_activity, target_dir
                )
                if task.status != DownloadStatus.DOWNLOADING:
                    break
                current_size = activity.logical_size
                latest_mtime = activity.latest_mtime_ns / 1e9
                eta_started_at = self._update_task_progress(
                    task,
                    current_size,
                    speed_meter.add(activity.files),
                    eta_started_at,
                    eta_meter,
                    eta_warmup=_ETA_WARMUP,
                )

                # Activity detection: size change OR file mtime change
                if current_size != last_size:
                    last_size = current_size
                    last_activity_at = time.time()
                elif latest_mtime > last_activity_at:
                    last_activity_at = latest_mtime

                # Stall detection
                if (
                    current_size > 0
                    and (time.time() - last_activity_at) > _STALL_TIMEOUT
                ):
                    task.status = DownloadStatus.FAILED
                    task.error = (
                        f"Download stalled: no progress for {_STALL_TIMEOUT}s. "
                        "Try retrying the download."
                    )
                    logger.warning(
                        f"MS Download stalled for {task.repo_id} "
                        f"(task_id={task_id})"
                    )
                    # Cancel the snapshot_download thread
                    active_task = self._active_tasks.get(task_id)
                    if active_task and not active_task.done():
                        active_task.cancel()
                    break
        except asyncio.CancelledError:
            pass
        finally:
            task.speed_bps = 0.0
            task.eta_speed_bps = 0.0
