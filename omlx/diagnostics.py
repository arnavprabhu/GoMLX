# SPDX-License-Identifier: Apache-2.0
"""Redacted diagnostic bundle builder shared by CLI, admin API, and macOS app."""

from __future__ import annotations

import copy
import importlib.metadata
import io
import json
import os
import platform
import re
import subprocess
import sys
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from ._version import __version__ as _omlx_version

REDACTED = "[REDACTED]"
DEFAULT_LOG_LINES = 2000
MAX_LOG_LINES = 10000
DEFAULT_MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_LOG_FILES = 5
_TAIL_CHUNK_SIZE = 64 * 1024
_LINE_COUNT_CACHE_MAX_ENTRIES = 64

_line_count_cache_lock = threading.Lock()
# Maps (resolved_path, st_dev, st_ino) -> (byte_offset, newline_count, ended_with_newline)
_line_count_cache: OrderedDict[tuple[str, int, int], tuple[int, int, bool]] = (
    OrderedDict()
)

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "secret_key",
        "web_search_brave_api_key",
        "password",
        "passwd",
        "private_key",
        "access_token",
        "refresh_token",
        "auth_token",
        "bearer_token",
        "hf_token",
    }
)

_SENSITIVE_CONTEXT_KEYS: dict[str, frozenset[str]] = {
    "huggingface": frozenset({"token"}),
    "sub_keys": frozenset({"key"}),
}

_SENSITIVE_ENV_VARS = (
    "OMLX_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "BRAVE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

_PACKAGE_VERSIONS = (
    "mlx",
    "mlx-lm",
    "mlx-vlm",
    "mlx-audio",
    "mlx-embeddings",
    "fastapi",
    "uvicorn",
    "transformers",
    "tokenizers",
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)([^\s\"',;}\]]+)"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{4,})")
_X_API_KEY_RE = re.compile(r"(?i)(x-api-key\s*[:=]\s*)([^\s\"',;}\]]+)")
_KV_SECRET_RE = re.compile(
    r"(?i)(\b(?:OMLX_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|BRAVE_API_KEY"
    r"|web_search_brave_api_key|api_key|secret_key|access_token|refresh_token"
    r"|auth_token|bearer_token)\b\s*[:=]\s*)([\"']?)([^\"'\s,;}\]]+)(\2)"
)
_URL_CREDENTIALS_RE = re.compile(r"(https?://)([^:@/\s]+:[^@/\s]+)(@)")
_KNOWN_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|BSA[A-Za-z0-9_-]{12,})\b"
)


def clamp_log_lines(lines: int) -> int:
    """Clamp requested log line count to [1, MAX_LOG_LINES]."""
    return min(max(1, int(lines)), MAX_LOG_LINES)


def validate_log_filename(filename: str, log_dir: Path | None = None) -> str:
    """Validate a log filename against path traversal and control characters."""
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
    ):
        raise ValueError("Invalid file name")
    if log_dir is not None:
        resolved_dir = log_dir.resolve()
        candidate = (log_dir / filename).resolve()
        if candidate.parent != resolved_dir:
            raise ValueError("Invalid file name")
    return filename


def _update_line_count_cache(
    cache_key: tuple[str, int, int],
    offset: int,
    newline_count: int,
    ended_with_newline: bool,
) -> None:
    """Insert or update an entry in the bounded LRU line-count cache."""
    with _line_count_cache_lock:
        _line_count_cache[cache_key] = (offset, newline_count, ended_with_newline)
        _line_count_cache.move_to_end(cache_key)
        while len(_line_count_cache) > _LINE_COUNT_CACHE_MAX_ENTRIES:
            _line_count_cache.popitem(last=False)


def _count_total_lines_cached(
    f: BinaryIO,
    cache_key: tuple[str, int, int],
    file_size: int,
    ended_with_newline: bool,
) -> int:
    """Count total lines up to file_size using an incremental offset cache."""
    if file_size == 0:
        _update_line_count_cache(cache_key, 0, 0, False)
        return 0

    with _line_count_cache_lock:
        entry = _line_count_cache.get(cache_key)
        if entry is not None:
            _line_count_cache.move_to_end(cache_key)

    if entry is not None and entry[0] == file_size:
        _, newline_count, cached_ended = entry
        return newline_count + (0 if cached_ended else 1)

    if entry is not None and entry[0] < file_size:
        start_pos, newline_count, _ = entry
    else:
        start_pos = 0
        newline_count = 0

    f.seek(start_pos)
    remaining = file_size - start_pos
    actual_offset = start_pos
    while remaining > 0:
        chunk = f.read(min(_TAIL_CHUNK_SIZE, remaining))
        if not chunk:
            break
        newline_count += chunk.count(b"\n")
        actual_offset += len(chunk)
        remaining -= len(chunk)

    if actual_offset == file_size:
        _update_line_count_cache(
            cache_key, file_size, newline_count, ended_with_newline
        )
    return newline_count + (0 if ended_with_newline else 1)


def tail_log_file(
    file_path: Path,
    num_lines: int,
    *,
    count_total: bool = True,
) -> tuple[str, int]:
    """Read the last N lines of a file and return (content, total_line_count).

    Uses reverse-seek binary chunk reads from EOF so tail latency is O(tail_bytes)
    and maintains an incremental thread-safe line-count cache for total_lines.
    When ``count_total`` is False, skips total-line counting and returns 0.
    """
    capped = clamp_log_lines(num_lines)
    try:
        resolved_path = str(file_path.resolve())
        with open(file_path, "rb") as f:
            st = os.fstat(f.fileno())
            file_size = st.st_size
            cache_key = (resolved_path, st.st_dev, st.st_ino)

            if file_size == 0:
                if count_total:
                    _update_line_count_cache(cache_key, 0, 0, False)
                return "", 0

            pos = file_size
            chunks: list[bytes] = []
            needed_newlines: int | None = None
            ended_with_newline = False
            newlines_found = 0
            reached_bof = True

            while pos > 0:
                read_start = max(0, pos - _TAIL_CHUNK_SIZE)
                read_len = pos - read_start
                f.seek(read_start)
                chunk = f.read(read_len)
                if not chunk:
                    break
                if needed_newlines is None:
                    ended_with_newline = chunk.endswith(b"\n")
                    needed_newlines = capped + 1 if ended_with_newline else capped

                chunk_newlines = chunk.count(b"\n")
                if newlines_found + chunk_newlines >= needed_newlines:
                    remaining = needed_newlines - newlines_found
                    idx = len(chunk)
                    for _ in range(remaining):
                        idx = chunk.rfind(b"\n", 0, idx)
                    chunks.append(chunk[idx + 1 :])
                    reached_bof = False
                    break

                chunks.append(chunk)
                newlines_found += chunk_newlines
                pos = read_start

            tail_bytes = b"".join(reversed(chunks))
            content = tail_bytes.decode("utf-8", errors="replace")

            if not count_total:
                return content, 0

            if reached_bof:
                _update_line_count_cache(
                    cache_key, file_size, newlines_found, ended_with_newline
                )
                total_lines = newlines_found + (0 if ended_with_newline else 1)
                return content, total_lines

            total_lines = _count_total_lines_cached(
                f, cache_key, file_size, ended_with_newline
            )
            return content, total_lines
    except FileNotFoundError:
        return "", 0


def list_log_files(log_dir: Path) -> list[str]:
    """Return available server log file names sorted newest first."""
    if not log_dir.exists():
        return []
    files: list[str] = []
    for entry in log_dir.iterdir():
        if (
            entry.is_file()
            and entry.name.startswith("server")
            and (entry.suffix == ".log" or ".log." in entry.name)
        ):
            files.append(entry.name)
    files.sort(key=lambda name: (log_dir / name).stat().st_mtime, reverse=True)
    return files


def filter_log_lines(content: str, query: str | None) -> str:
    """Filter log text by case-insensitive substring query."""
    if not query or not content:
        return content
    needle = query.lower()
    had_trailing_newline = content.endswith("\n")
    matched = [line for line in content.splitlines() if needle in line.lower()]
    if not matched:
        return ""
    return "\n".join(matched) + ("\n" if had_trailing_newline else "")


def collect_known_secrets(
    settings: Any | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Collect non-empty configured secret values for literal redaction."""
    found: set[str] = set()
    if settings is not None:
        auth = getattr(settings, "auth", None)
        if auth is not None:
            for attr in ("api_key", "secret_key"):
                val = getattr(auth, attr, None)
                if isinstance(val, str) and val:
                    found.add(val)
            for sub in getattr(auth, "sub_keys", None) or ():
                key = getattr(sub, "key", None)
                if isinstance(key, str) and key:
                    found.add(key)
        hf = getattr(settings, "huggingface", None)
        if hf is not None:
            token = getattr(hf, "token", None)
            if isinstance(token, str) and token:
                found.add(token)
        integrations = getattr(settings, "integrations", None)
        if integrations is not None:
            brave = getattr(integrations, "web_search_brave_api_key", None)
            if isinstance(brave, str) and brave:
                found.add(brave)

    env = os.environ if environ is None else environ
    for var in _SENSITIVE_ENV_VARS:
        val = env.get(var)
        if val:
            found.add(val)

    return sorted(found, key=len, reverse=True)


def _redact_home_prefix(text: str) -> str:
    home = str(Path("~").expanduser()).rstrip("/")
    if not home or home in {"~", "/"}:
        return text
    # Only a real path boundary counts, so /Users/alice is not rewritten
    # inside /Users/alice2.
    pattern = re.compile(re.escape(home) + r"(?=$|[/\\\s\"':,;)\]])")
    return pattern.sub("~", text)


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact known secrets, auth headers, bearer tokens, and URL credentials."""
    if not text:
        return text

    result = text
    secrets = sorted(
        {s for s in extra_secrets if isinstance(s, str) and s and s != REDACTED},
        key=len,
        reverse=True,
    )
    for secret in secrets:
        if secret in result:
            result = result.replace(secret, REDACTED)

    result = _AUTH_HEADER_RE.sub(rf"\1{REDACTED}", result)
    result = _BEARER_TOKEN_RE.sub(rf"\1{REDACTED}", result)
    result = _X_API_KEY_RE.sub(rf"\1{REDACTED}", result)
    result = _KV_SECRET_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(3) == REDACTED
            else f"{m.group(1)}{m.group(2)}{REDACTED}{m.group(4)}"
        ),
        result,
    )
    result = _URL_CREDENTIALS_RE.sub(rf"\1{REDACTED}\3", result)
    result = _KNOWN_TOKEN_PREFIX_RE.sub(REDACTED, result)
    return _redact_home_prefix(result)


def _redact_mapping(mapping: Mapping[str, Any], parent_key: str = "") -> dict[str, Any]:
    context_keys = _SENSITIVE_CONTEXT_KEYS.get(parent_key.lower(), frozenset())
    redacted: dict[str, Any] = {}
    for k, v in mapping.items():
        key_lower = str(k).lower()
        if (
            (key_lower in _SENSITIVE_KEY_NAMES or key_lower in context_keys)
            and isinstance(v, str)
            and v
        ):
            redacted[k] = REDACTED
        else:
            redacted[k] = _redact_node(v, parent_key=key_lower)
    return redacted


def _redact_node(node: Any, parent_key: str = "") -> Any:
    if isinstance(node, dict):
        return _redact_mapping(node, parent_key=parent_key)
    if isinstance(node, list):
        return [_redact_node(item, parent_key=parent_key) for item in node]
    if isinstance(node, str):
        return _URL_CREDENTIALS_RE.sub(rf"\1{REDACTED}\3", node)
    return node


def redact_settings_dict(settings_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied settings dictionary with sensitive fields redacted."""
    return _redact_mapping(copy.deepcopy(settings_dict))


def probe_metal_toolchain() -> dict[str, object]:
    """Probe whether the Metal compiler is runnable via `xcrun metal --version`."""
    try:
        proc = subprocess.run(
            ["xcrun", "metal", "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except FileNotFoundError:
        return {
            "available": False,
            "path": None,
            "version": None,
            "error": "xcrun not found (Xcode / macOS Metal toolchain unavailable)",
        }
    except subprocess.TimeoutExpired:
        return {
            "available": False,
            "path": None,
            "version": None,
            "error": "xcrun metal --version timed out",
        }
    except OSError as exc:
        return {
            "available": False,
            "path": None,
            "version": None,
            "error": str(exc),
        }

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    combined = "\n".join(part for part in (stdout, stderr) if part)
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    version = lines[0] if lines else None
    installed_dir = None
    for line in lines:
        if line.startswith("InstalledDir:"):
            installed_dir = line.split(":", 1)[1].strip() or None
            break

    if proc.returncode == 0 and version:
        return {
            "available": True,
            "path": installed_dir,
            "version": version,
            "error": None,
        }
    return {
        "available": False,
        "path": None,
        "version": None,
        "error": (
            stderr
            or stdout
            or f"xcrun metal --version exited with code {proc.returncode}"
        ),
    }


def _collect_memory_bytes() -> int | None:
    if sys.platform == "darwin":
        from .utils.hardware import get_total_memory_bytes

        return get_total_memory_bytes()
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
        except OSError:
            return None
    return None


def collect_system_info() -> dict[str, Any]:
    """Collect OS, hardware, Python, and package version metadata."""
    packages: dict[str, str | None] = {}
    for pkg in _PACKAGE_VERSIONS:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None

    mac_ver = platform.mac_ver()[0] if sys.platform == "darwin" else None
    return {
        "omlx_version": _omlx_version,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "macos_version": mac_ver or None,
        },
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "memory_bytes": _collect_memory_bytes(),
        },
        "packages": packages,
    }


def collect_kernel_diagnostics() -> dict[str, Any]:
    """Collect native Metal kernel health and Metal toolchain status."""
    try:
        from .custom_kernels import native_kernel_health

        health = native_kernel_health()
    except Exception as exc:
        health = {
            "status": "unavailable",
            "all_available": False,
            "error": str(exc),
        }
    return {
        **health,
        "metal_toolchain": probe_metal_toolchain(),
    }


def default_bundle_filename(now: datetime | None = None) -> str:
    """Return a timestamped default filename for a diagnostic bundle."""
    ts = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    return f"omlx-diagnostics-{ts}.zip"


def build_diagnostic_bundle(
    output: Path | str | BinaryIO | None = None,
    *,
    settings: Any | None = None,
    log_dir: Path | None = None,
    lines: int = DEFAULT_LOG_LINES,
    include_logs: bool = True,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
) -> tuple[bytes | None, dict[str, Any]]:
    """Build a redacted diagnostic .zip bundle and return (zip_bytes_or_None, manifest).

    When ``output`` is a file path, writes directly to disk and returns ``(None, manifest)``.
    When ``output`` is a file-like binary stream, writes to it and returns ``(None, manifest)``.
    When ``output`` is ``None``, writes to an in-memory buffer and returns ``(bytes, manifest)``.
    """
    capped_lines = clamp_log_lines(lines)
    size_cap = max(64 * 1024, int(max_archive_bytes))

    settings_error: str | None = None
    if settings is None:
        try:
            from .settings import GlobalSettings

            settings = GlobalSettings.load()
        except Exception as exc:
            settings_error = str(exc)

    extra_secrets = collect_known_secrets(settings, os.environ)

    if settings is not None:
        redacted_settings = redact_settings_dict(settings.to_dict())
    else:
        redacted_settings = {"error": settings_error or "Settings unavailable"}

    resolved_log_dir = log_dir
    if resolved_log_dir is None and settings is not None:
        resolved_log_dir = settings.logging.get_log_dir(settings.base_path)

    system_payload = redact_text(
        json.dumps(collect_system_info(), indent=2, sort_keys=True) + "\n",
        extra_secrets,
    ).encode("utf-8")
    kernels_payload = redact_text(
        json.dumps(collect_kernel_diagnostics(), indent=2, sort_keys=True) + "\n",
        extra_secrets,
    ).encode("utf-8")
    settings_payload = redact_text(
        json.dumps(redacted_settings, indent=2, sort_keys=True) + "\n",
        extra_secrets,
    ).encode("utf-8")

    entries: list[tuple[str, bytes, int | None]] = [
        ("system.json", system_payload, None),
        ("kernels.json", kernels_payload, None),
        ("settings.redacted.json", settings_payload, None),
    ]

    used_bytes = sum(len(data) for _, data, _ in entries)
    truncated = False

    if include_logs and resolved_log_dir is not None and resolved_log_dir.exists():
        log_files = list_log_files(resolved_log_dir)[:MAX_LOG_FILES]
        for fname in log_files:
            try:
                validate_log_filename(fname, resolved_log_dir)
            except ValueError:
                continue
            remaining = size_cap - used_bytes
            if remaining <= 0:
                truncated = True
                break
            file_path = resolved_log_dir / fname
            raw_content, _ = tail_log_file(file_path, capped_lines, count_total=False)
            redacted_log = redact_text(raw_content, extra_secrets)
            log_bytes = redacted_log.encode("utf-8")
            if len(log_bytes) > remaining:
                truncated = True
                notice = b"[TRUNCATED: diagnostic bundle size cap reached]\n"
                keep = max(0, remaining - len(notice))
                if keep == 0:
                    break
                log_bytes = notice + log_bytes[-keep:]
                log_bytes = log_bytes.decode("utf-8", errors="ignore").encode("utf-8")
            line_count = log_bytes.count(b"\n") + (
                1 if log_bytes and not log_bytes.endswith(b"\n") else 0
            )
            entries.append((f"logs/{fname}", log_bytes, line_count))
            used_bytes += len(log_bytes)

    manifest_files: list[dict[str, Any]] = []
    for arcname, data, entry_lines in entries:
        item: dict[str, Any] = {"path": arcname, "bytes": len(data)}
        if entry_lines is not None:
            item["lines"] = entry_lines
        manifest_files.append(item)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "omlx_version": _omlx_version,
        "redacted": True,
        "include_logs": include_logs,
        "lines_per_log_file": capped_lines if include_logs else 0,
        "max_archive_bytes": size_cap,
        "truncated": truncated,
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )

    def _write_zip(target: Path | BinaryIO) -> None:
        with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest_bytes)
            for arcname, data, _ in entries:
                zf.writestr(arcname, data)

    if output is None:
        buf = io.BytesIO()
        _write_zip(buf)
        return buf.getvalue(), manifest

    if isinstance(output, (str, Path)):
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_zip(out_path)
        return None, manifest

    _write_zip(output)
    return None, manifest
