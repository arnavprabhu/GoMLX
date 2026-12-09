# SPDX-License-Identifier: Apache-2.0
"""Shared run-registry, SSE event, and upload helpers for admin benchmarks."""

import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._version import __version__
from ..model_discovery import model_display_name
from ..prefill_helper.manager import PrefillHelperManager
from ..utils.hardware import (
    compute_owner_hash,
    get_chip_name,
    get_gpu_core_count,
    get_io_platform_uuid,
    get_os_version,
    get_total_memory_gb,
    parse_chip_info,
)

logger = logging.getLogger(__name__)

# The leaderboard accepts model_name up to 150 characters.
_MAX_MODEL_NAME_LEN = 150


def get_active_run_from(runs: dict):
    """Return the first active benchmark run from a registry dict."""
    for run in runs.values():
        if run.status == "running":
            return run
    return None


def cleanup_old_runs_from(
    runs: dict,
    *,
    max_runs: int | None = 10,
    max_age_seconds: float | None = None,
) -> None:
    """Evict finished runs by age and/or beyond max_runs from a registry dict."""
    if max_age_seconds is not None:
        cutoff = time.time() - max_age_seconds
        for bid, run in list(runs.items()):
            if (
                run.status in ("completed", "cancelled", "error")
                and getattr(run, "created_at", float("inf")) < cutoff
            ):
                del runs[bid]
    if max_runs is None:
        return
    completed = [
        bid
        for bid, run in runs.items()
        if run.status in ("completed", "cancelled", "error")
    ]
    overflow = len(completed) - max_runs
    if overflow > 0:
        for bid in completed[:overflow]:
            del runs[bid]


async def emit_run_event(run, event: dict, terminal_types) -> None:
    """Append an event to a run log and wake waiting SSE subscribers."""
    async with run.cond:
        run.events.append(event)
        if event.get("type") in terminal_types:
            run.terminal = True
        run.cond.notify_all()


def detect_quantization(model_path: str) -> str:
    """Detect model quantization from config.json or directory name."""
    config_path = Path(model_path) / "config.json"
    if config_path.exists():
        try:
            with open(config_path) as f:
                config = json.load(f)
            qconfig = config.get("quantization_config", {})
            bits = qconfig.get("bits")
            if bits is not None:
                return f"{bits}bit"
        except Exception:
            pass

    dirname = Path(model_path).name
    match = re.search(
        r"(2bit|3bit|4bit|6bit|8bit|fp16|bf16|MXFP4|NVFP4)", dirname, re.IGNORECASE
    )
    if match:
        return match.group(1).lower()

    return "unknown"


def upload_model_name(model_id: str) -> str:
    """Return the leaderboard model name from a model id or org/repo string."""
    name = model_id.rstrip("/").split("/")[-1]
    return name[:_MAX_MODEL_NAME_LEN]


def upload_model_repo(
    model_id: str, entry: Any = None, model_dirs: Any = None
) -> str | None:
    """Return the org-qualified repo id for upload, or None for flat layouts."""
    if entry is None:
        return None
    try:
        derived = model_display_name(
            model_id,
            getattr(entry, "model_path", None),
            list(model_dirs or []),
            source_repo_id=getattr(entry, "source_repo_id", None),
            source_path=getattr(entry, "source_path", None),
        )
    except Exception as e:
        logger.debug(f"Benchmark: repo derivation failed: {e}")
        return None
    if not isinstance(derived, str) or derived == model_id or "/" not in derived:
        return None
    return derived[:_MAX_MODEL_NAME_LEN]


def sanitize_upload_error(resp: Any) -> str:
    """Extract a user-presentable error string from a failed upload response."""
    headers = getattr(resp, "headers", {}) or {}
    cf_mitigated = str(headers.get("cf-mitigated", "")).lower()
    body = getattr(resp, "text", "") or ""
    status = getattr(resp, "status_code", "?")

    body_head = body[:512].lower()
    if (
        cf_mitigated == "challenge"
        or "just a moment" in body_head
        or "cf-chl" in body_head
    ):
        ray = headers.get("cf-ray")
        ray_note = f", Ray ID {ray}" if ray else ""
        return (
            f"Cloudflare challenged this request to omlx.ai "
            f"(HTTP {status}{ray_note}). The block applies to your network, "
            f"so retrying will not help. Report it to the maintainer."
        )

    try:
        data = resp.json()
        msg = data.get("error") or data.get("detail") or data.get("message")
        if msg:
            return str(msg)[:300]
    except Exception:
        pass

    text = body.strip()
    if "<" in text and ">" in text:
        return f"HTTP {status} — unexpected non-JSON response ({len(body)} bytes)"
    return text[:300] or f"HTTP {status}"


def parse_upload_response(resp: Any) -> tuple[bool, dict[str, Any]]:
    """Parse an omlx.ai upload POST response into (ok, result_dict)."""
    if resp.status_code == 201:
        data = resp.json()
        return True, {"id": data.get("id"), "url": data.get("url")}
    if resp.status_code == 409:
        data = resp.json()
        return True, {
            "id": data.get("existing_id"),
            "url": data.get("existing_url"),
            "duplicate": True,
        }
    return False, {"error": sanitize_upload_error(resp)}


def prefill_helper_details(engine: Any) -> dict | None:
    """Return active Prefill Accelerator hardware details for an engine, if any."""
    manager = getattr(engine, "prefill_helper", None)
    if not isinstance(manager, PrefillHelperManager):
        return None
    status = manager.status()
    if status.get("state") not in ("ready", "working"):
        return None
    memory = status.get("memory")
    return {
        "helper": status.get("device"),
        "helper_memory_gb": round(memory / 2**30) if memory else None,
        "layers": status.get("held"),
        "split": "auto" if manager.fixed_layers is None else "fixed",
        "link": status.get("link"),
        "a8": manager.a8_min_tokens is not None,
    }


def normalize_model_type(entry: Any) -> str:
    """Normalize an entry's config_model_type for upload filtering."""
    return (
        str(getattr(entry, "config_model_type", "") or "").replace("-", "_").lower()
    )


def attach_prefill_accelerator(
    feature_flags: list[dict],
    model_settings: dict | None,
    helper: dict | None,
) -> None:
    """Attach Prefill Accelerator feature flag and sanitized helper metadata."""
    if helper is None or model_settings is None:
        return
    feature_flags.append(
        {"key": "prefill_accelerator", "label": "Prefill Accelerator"}
    )
    model_settings["prefill_accelerator"] = {
        key: value for key, value in helper.items() if key != "a8"
    }


def collect_upload_metadata(model_id: str, engine_pool: Any) -> dict[str, Any]:
    """Collect hardware, owner hash, and model metadata for leaderboard uploads."""
    chip_string = get_chip_name()
    chip_name, chip_variant = parse_chip_info(chip_string)
    memory_gb = round(get_total_memory_gb())
    gpu_cores = get_gpu_core_count()

    owner_hash_full = None
    owner_hash_display = None
    io_uuid = get_io_platform_uuid()
    if io_uuid:
        owner_hash_full = compute_owner_hash(io_uuid, chip_name, gpu_cores, memory_gb)
        owner_hash_display = owner_hash_full[:-1]

    entry = engine_pool.get_entry(model_id)
    model_path = entry.model_path if entry else ""
    model_repo = upload_model_repo(
        model_id,
        entry=entry,
        model_dirs=getattr(engine_pool, "_model_dirs", None),
    )
    return {
        "chip_name": chip_name,
        "chip_variant": chip_variant,
        "memory_gb": memory_gb,
        "gpu_cores": gpu_cores,
        "omlx_version": __version__,
        "os_version": get_os_version(),
        "model_name": upload_model_name(model_repo if model_repo else model_id),
        "model_repo": model_repo,
        "quantization": detect_quantization(model_path),
        "submission_group": str(uuid.uuid4()),
        "owner_hash_full": owner_hash_full,
        "owner_hash_display": owner_hash_display,
    }


def read_upload_settings_snapshot(
    engine_pool: Any,
    model_id: str,
    entry: Any,
    *,
    derive_feature_flags: Callable[[Any], list[dict]],
    filter_uploaded_settings: Callable[[Any, str | None], dict | None],
    setting_feature_flags: Callable[..., list[dict]] | None = None,
    include_entry_helper: bool = False,
    log_prefix: str = "Benchmark",
) -> tuple[Any, str, list[dict], dict | None]:
    """Read and project model settings and feature flags for upload snapshots."""
    model_type = normalize_model_type(entry)
    sm = getattr(engine_pool, "_settings_manager", None)
    if sm is None:
        return None, model_type, [], None
    try:
        ms = sm.get_settings(model_id)
        helper = (
            prefill_helper_details(getattr(entry, "engine", None))
            if include_entry_helper
            else None
        )
        feature_flags = list(derive_feature_flags(ms))
        if setting_feature_flags is not None:
            feature_flags.extend(
                setting_feature_flags(
                    ms,
                    model_type,
                    helper_a8=bool(helper and helper["a8"]),
                )
            )
        model_settings = filter_uploaded_settings(ms, model_type)
        attach_prefill_accelerator(feature_flags, model_settings, helper)
        return ms, model_type, feature_flags, model_settings
    except Exception as e:
        logger.warning(f"{log_prefix}: failed to read settings for {model_id}: {e}")
        return None, model_type, [], None

