# SPDX-License-Identifier: Apache-2.0
"""CLI model management commands backed by the running oMLX server API."""

import base64
import contextlib
import ipaddress
import json
import math
import os
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import TextIO, TypeGuard
from urllib.parse import quote, urlparse

import requests
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from tabulate import tabulate

from .integrations.base import bracket_host
from .residency import parse_keep_alive
from .settings import GlobalSettings
from .utils.formatting import format_bytes

readline: ModuleType | None
try:
    import readline as _readline_mod

    readline = _readline_mod
except ImportError:
    readline = None

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8000
_HEALTH_TIMEOUT = 3
_REQUEST_TIMEOUT = 30
_LOAD_TIMEOUT = 600
_CHAT_TIMEOUT = (10, 600)
_ANSI_DIM = "\x1b[2m"
_ANSI_RESET = "\x1b[0m"
_THINKING_STATUS = "Thinking..."


class CLIError(Exception):
    """User-facing CLI error mapped to a non-zero exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


def print_empty_state(
    message: str,
    *,
    hint: str | None = None,
    file: TextIO | None = None,
) -> None:
    """Print an empty-state status line with an optional next-step hint."""
    stream = sys.stdout if file is None else file
    print(message, file=stream)
    if hint:
        print(f"Hint: {hint}", file=stream)


def confirm_action(
    prompt: str,
    *,
    non_tty_message: str,
    yes: bool = False,
) -> tuple[bool, int]:
    """Prompt for yes/no confirmation on a TTY, or exit 1 with guidance when non-interactive."""
    if yes:
        return True, 0
    if not sys.stdin.isatty():
        print(non_tty_message, file=sys.stderr)
        return False, 1
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        return False, 0
    if answer not in ("y", "yes"):
        print("Aborted.")
        return False, 0
    return True, 0


def _format_usage_stats(usage: dict, elapsed: float) -> str:
    lines: list[str] = []
    total_time = usage.get("total_time")
    if not isinstance(total_time, (int, float)):
        total_time = elapsed
    lines.append(f"total time:        {total_time:.2f}s")

    load_dur = usage.get("model_load_duration")
    if isinstance(load_dur, (int, float)) and load_dur > 0:
        lines.append(f"load duration:     {load_dur:.2f}s")

    prompt_tokens = usage.get("prompt_tokens")
    if isinstance(prompt_tokens, int):
        prompt_tps = usage.get("prompt_tokens_per_second")
        if isinstance(prompt_tps, (int, float)):
            lines.append(
                f"prompt tokens:     {prompt_tokens} ({prompt_tps:.2f} tokens/s)"
            )
        else:
            lines.append(f"prompt tokens:     {prompt_tokens}")

    completion_tokens = usage.get("completion_tokens")
    if isinstance(completion_tokens, int):
        gen_tps = usage.get("generation_tokens_per_second")
        if not isinstance(gen_tps, (int, float)):
            gen_dur = usage.get("generation_duration")
            if isinstance(gen_dur, (int, float)) and gen_dur > 0:
                gen_tps = completion_tokens / gen_dur
            elif elapsed > 0 and completion_tokens > 0:
                gen_tps = completion_tokens / elapsed
        details = usage.get("completion_tokens_details")
        reasoning_tokens = (
            details.get("reasoning_tokens") if isinstance(details, dict) else None
        )
        parts: list[str] = []
        if isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
            parts.append(f"{reasoning_tokens} reasoning")
        if isinstance(gen_tps, (int, float)):
            parts.append(f"{gen_tps:.2f} tokens/s")
        suffix = f" ({', '.join(parts)})" if parts else ""
        lines.append(f"completion tokens: {completion_tokens}{suffix}")

    return "\n".join(lines)


def _parse_env_port() -> int | None:
    raw = os.environ.get("OMLX_PORT")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def resolve_connection(
    args, *, settings: GlobalSettings | None = None
) -> tuple[str, str]:
    """Resolve (base_url, api_key) from CLI flags, env vars, and GlobalSettings."""
    if settings is None:
        settings = GlobalSettings.load()

    cli_host = getattr(args, "host", None)
    env_host = os.environ.get("OMLX_HOST")
    explicit_host = cli_host or env_host
    raw_host = explicit_host or settings.server.host or _DEFAULT_HOST

    cli_port = getattr(args, "port", None)
    env_port = _parse_env_port()
    port = cli_port or env_port or settings.server.port or _DEFAULT_PORT

    api_key = (
        getattr(args, "api_key", None)
        or os.environ.get("OMLX_API_KEY")
        or settings.auth.api_key
        or ""
    )

    first_bind = [h.strip() for h in raw_host.split(",") if h.strip()][0] if raw_host else ""
    if first_bind.startswith(("http://", "https://")):
        base_url = first_bind.rstrip("/")
        return base_url, api_key

    # Mirror launch_command: when TLS is enabled locally, plain HTTP binds on 127.0.0.1.
    tls_enabled = bool(getattr(getattr(settings, "tls", None), "enabled", False))
    if (tls_enabled and not explicit_host) or first_bind in ("", "0.0.0.0", "::"):
        connect_host = _DEFAULT_HOST
    else:
        connect_host = first_bind

    base_url = f"http://{bracket_host(connect_host)}:{port}"
    return base_url, api_key


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        payload = resp.json()
    except ValueError:
        text = resp.text.strip()
        return text[:300] if text else resp.reason or f"HTTP {resp.status_code}"

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail:
            return detail
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and first.get("msg"):
                loc = first.get("loc")
                if isinstance(loc, list) and loc:
                    loc_str = ".".join(str(part) for part in loc if part != "body")
                    if loc_str:
                        return f"{loc_str}: {first['msg']}"
                return str(first["msg"])
            return str(first)
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        msg = payload.get("message")
        if isinstance(msg, str) and msg:
            return msg
    return resp.reason or f"HTTP {resp.status_code}"


def _raise_for_http_error(
    resp: requests.Response, *, has_api_key: bool = False
) -> None:
    code = resp.status_code
    if code < 400:
        return
    detail = _extract_error_detail(resp)
    if code == 401:
        detail_lower = detail.lower()
        if "no server api key" in detail_lower:
            hint = (
                "Remove --api-key / unset OMLX_API_KEY for local unconfigured "
                "servers, or configure an API key on the server."
            )
        elif "no api key" in detail_lower or "direct loopback" in detail_lower:
            hint = (
                "Configure an API key on the server (via --api-key, OMLX_API_KEY, "
                "or /admin/login), or connect directly over loopback."
            )
        elif "invalid api key" in detail_lower:
            hint = (
                "Check the value passed to --api-key or OMLX_API_KEY "
                "(or omit it if the server has no API key configured)."
            )
        elif has_api_key:
            hint = "Check the value passed to --api-key or OMLX_API_KEY."
        else:
            hint = "Pass --api-key or set OMLX_API_KEY."
        raise CLIError(f"Authentication failed (HTTP 401): {detail}. {hint}")
    if code == 400:
        raise CLIError(f"Bad request (HTTP 400): {detail}")
    if code == 404:
        raise CLIError(f"Not found (HTTP 404): {detail}")
    if code == 409:
        raise CLIError(f"Conflict (HTTP 409): {detail}")
    if code == 422:
        raise CLIError(f"Validation error (HTTP 422): {detail}")
    if code == 507:
        raise CLIError(f"Insufficient memory (HTTP 507): {detail}")
    raise CLIError(f"Server error (HTTP {code}): {detail}")


def _is_non_negative_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
    )


def _format_sse_error(err: object) -> str:
    if isinstance(err, str):
        return err.strip() or "Stream error"
    if not isinstance(err, dict):
        return str(err)

    raw_message = err.get("message")
    message = str(raw_message).strip() if raw_message else ""
    base = message or str(err.get("type") or "Stream error")

    raw_code = err.get("omlx_code") or err.get("code")
    code = str(raw_code).strip() if raw_code else ""

    mem_parts: list[str] = []
    estimated_bytes = err.get("estimated_bytes")
    if _is_non_negative_number(estimated_bytes):
        mem_parts.append(
            f"estimated {format_bytes(estimated_bytes, max_unit='PB', space=False, unit_decimals={'B': 2})}"
        )
    limit_bytes = err.get("limit_bytes")
    if _is_non_negative_number(limit_bytes):
        mem_parts.append(
            f"limit {format_bytes(limit_bytes, max_unit='PB', space=False, unit_decimals={'B': 2})}"
        )

    details: list[str] = []
    if code and code not in base:
        details.append(code)
    if mem_parts:
        details.append(", ".join(mem_parts))

    if details:
        return f"{base} ({'; '.join(details)})"
    return base


class CLIModelClient:
    """Thin HTTP client for oMLX CLI model management commands."""

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key

    def __repr__(self) -> str:
        return f"CLIModelClient(base_url={self.base_url!r})"

    @classmethod
    def from_args(cls, args) -> "CLIModelClient":
        """Build a client from parsed CLI arguments."""
        base_url, api_key = resolve_connection(args)
        return cls(base_url, api_key=api_key)

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _connection_error(self) -> CLIError:
        return CLIError(
            f"Cannot connect to oMLX server at {self.base_url}.\n"
            "Start the server with `omlx start` or `omlx serve` and try again."
        )

    def check_health(self) -> dict:
        """Verify that the oMLX server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=_HEALTH_TIMEOUT)
        except requests.RequestException as exc:
            raise self._connection_error() from exc
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if resp.status_code == 503 and data.get("status") == "loading":
            return data
        try:
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise self._connection_error() from exc
        return data

    def request_json_with_headers(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
        extra_headers: dict[str, str] | None = None,
        json_body: dict | None = None,
        timeout: float | tuple[float, float] = _REQUEST_TIMEOUT,
    ) -> tuple[int, dict, Mapping[str, str]]:
        """Send an authenticated JSON request and return (status_code, payload, headers)."""
        url = f"{self.base_url}{path}"
        headers = self._headers()
        if extra_headers:
            headers.update(extra_headers)
        try:
            resp = requests.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise self._connection_error() from exc

        _raise_for_http_error(resp, has_api_key=bool(self._api_key))
        try:
            data = resp.json()
        except ValueError:
            data = {}
        return resp.status_code, data if isinstance(data, dict) else {}, resp.headers

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
        extra_headers: dict[str, str] | None = None,
        json_body: dict | None = None,
        timeout: float | tuple[float, float] = _REQUEST_TIMEOUT,
    ) -> tuple[int, dict]:
        """Send an authenticated JSON request and return (status_code, payload)."""
        status_code, data, _ = self.request_json_with_headers(
            method,
            path,
            params=params,
            extra_headers=extra_headers,
            json_body=json_body,
            timeout=timeout,
        )
        return status_code, data

    def stream_chat(
        self,
        model_id: str,
        messages: list[dict[str, object]],
        *,
        thinking: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        keep_alive: str | int | float | None = None,
        verbose: bool = False,
        response_format: dict[str, object] | None = None,
        show_loading: bool = False,
    ) -> str:
        """Stream a chat completion from /v1/chat/completions and write tokens to stdout."""
        url = f"{self.base_url}/v1/chat/completions"
        payload: dict[str, object] = {
            "model": model_id,
            "messages": messages,
            "stream": True,
        }
        if thinking == "off":
            payload["enable_thinking"] = False
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = list(stop)
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if verbose:
            payload["stream_options"] = {"include_usage": True}
        if response_format is not None:
            payload["response_format"] = response_format

        stderr_is_tty = sys.stderr.isatty()
        stream_reasoning = thinking == "show" or (thinking == "auto" and stderr_is_tty)
        dim_reasoning = stderr_is_tty and not os.environ.get("NO_COLOR")

        loading_status = f"Loading {model_id}..."
        loading_status_shown = False

        def _clear_loading_status() -> None:
            nonlocal loading_status_shown
            if not loading_status_shown:
                return
            if stderr_is_tty:
                sys.stderr.write("\r" + (" " * len(loading_status)) + "\r")
                sys.stderr.flush()
            loading_status_shown = False

        if show_loading:
            if stderr_is_tty:
                if dim_reasoning:
                    sys.stderr.write(f"{_ANSI_DIM}{loading_status}{_ANSI_RESET}")
                else:
                    sys.stderr.write(loading_status)
            else:
                sys.stderr.write(f"{loading_status}\n")
            sys.stderr.flush()
            loading_status_shown = True

        start_time = time.monotonic()
        try:
            resp = requests.post(
                url,
                headers=self._headers(),
                json=payload,
                stream=True,
                timeout=_CHAT_TIMEOUT,
            )
        except requests.RequestException as exc:
            _clear_loading_status()
            raise self._connection_error() from exc
        except KeyboardInterrupt:
            _clear_loading_status()
            raise

        chunks: list[str] = []
        usage_data: dict | None = None
        reasoning_active = False
        reasoning_ended_newline = True
        thinking_status_shown = False

        def _finish_reasoning() -> None:
            nonlocal reasoning_active, reasoning_ended_newline, thinking_status_shown
            _clear_loading_status()
            if thinking_status_shown:
                sys.stderr.write("\r" + (" " * len(_THINKING_STATUS)) + "\r")
                sys.stderr.flush()
                thinking_status_shown = False
            if reasoning_active:
                if dim_reasoning:
                    sys.stderr.write(_ANSI_RESET)
                if not reasoning_ended_newline:
                    sys.stderr.write("\n")
                    reasoning_ended_newline = True
                sys.stderr.flush()
                reasoning_active = False

        def _finish_partial_output() -> None:
            _finish_reasoning()
            if chunks and not chunks[-1].endswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()

        with resp:
            if resp.status_code >= 400:
                _clear_loading_status()
            _raise_for_http_error(resp, has_api_key=bool(self._api_key))
            try:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    if raw_line.startswith(":"):
                        continue
                    if not raw_line.startswith("data:"):
                        continue
                    data_str = raw_line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    event_usage = event.get("usage")
                    if isinstance(event_usage, dict):
                        usage_data = event_usage
                    err = event.get("error")
                    if err:
                        _finish_partial_output()
                        raise CLIError(_format_sse_error(err))
                    choices = event.get("choices")
                    if not choices or not isinstance(choices, list):
                        continue
                    first_choice = choices[0]
                    if not isinstance(first_choice, dict):
                        continue
                    delta = first_choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    reasoning = delta.get("reasoning_content")
                    if reasoning:
                        _clear_loading_status()
                        if stream_reasoning:
                            if not reasoning_active:
                                if dim_reasoning:
                                    sys.stderr.write(_ANSI_DIM)
                                reasoning_active = True
                            sys.stderr.write(reasoning)
                            sys.stderr.flush()
                            reasoning_ended_newline = reasoning.endswith("\n")
                        elif (
                            thinking == "hide"
                            and stderr_is_tty
                            and not thinking_status_shown
                            and not chunks
                        ):
                            sys.stderr.write(_THINKING_STATUS)
                            sys.stderr.flush()
                            thinking_status_shown = True
                    content = delta.get("content")
                    if content:
                        _finish_reasoning()
                        sys.stdout.write(content)
                        sys.stdout.flush()
                        chunks.append(content)
            except requests.RequestException as exc:
                _finish_partial_output()
                raise CLIError(f"Stream interrupted: {exc}") from exc
            except KeyboardInterrupt:
                _finish_reasoning()
                raise

        _finish_reasoning()
        full_text = "".join(chunks)
        if full_text and not full_text.endswith("\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()

        if verbose and usage_data is not None:
            elapsed = time.monotonic() - start_time
            print(_format_usage_stats(usage_data, elapsed), file=sys.stderr)

        return full_text


def _run_with_error_handling(fn, args) -> int:
    try:
        return fn(args)
    except CLIError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return exc.exit_code


def _model_state_label(model: dict) -> str:
    if model.get("is_loading"):
        return "loading"
    if model.get("loaded"):
        return "loaded (pinned)" if model.get("pinned") else "loaded"
    return "unloaded"


def _model_size_label(model: dict) -> str:
    actual_fmt = model.get("actual_size_formatted")
    if actual_fmt:
        return str(actual_fmt)
    est_fmt = model.get("estimated_size_formatted")
    if est_fmt:
        return str(est_fmt)
    est = model.get("estimated_size")
    if isinstance(est, (int, float)) and est > 0:
        return format_bytes(est, max_unit="PB", space=False, unit_decimals={"B": 2})
    return "-"


def _is_repo_id(repo_id: str) -> bool:
    parts = repo_id.strip().split("/")
    return len(parts) == 2 and not any(part in ("", ".", "..") for part in parts)


def _split_repo_quant(raw: str) -> tuple[str, str | None]:
    stripped = raw.strip()
    if ":" not in stripped:
        return stripped, None
    repo_part, _, quant_part = stripped.partition(":")
    if not _is_repo_id(repo_part):
        return stripped, None
    quant = quant_part.strip()
    if not quant or ":" in quant or "/" in quant:
        raise CLIError(
            f"Invalid quantization tag in '{stripped}'. Expected 'owner/model:QUANT'."
        )
    return repo_part, quant


def _format_size_bytes(size: object) -> str:
    if _is_non_negative_number(size) and size > 0:
        return format_bytes(size, max_unit="PB", space=False, unit_decimals={"B": 2})
    return "-"


@dataclass(frozen=True)
class _GGUFEntry:
    label: str
    files: tuple[str, ...]
    size: int
    shards: int
    mmproj: str | None
    mmproj_size: int
    model_id: str


def _build_gguf_entries(info: dict) -> list[_GGUFEntry]:
    raw_files = info.get("files")
    if not isinstance(raw_files, list):
        return []

    file_rows = [
        row
        for row in raw_files
        if isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"]
    ]
    file_sizes: dict[str, int] = {
        row["name"]: int(row["size"]) if _is_non_negative_number(row.get("size")) else 0
        for row in file_rows
    }

    order: list[tuple[str, str | dict]] = []
    grouped: dict[str, list[dict]] = {}
    for row in file_rows:
        if row.get("kind") != "gguf":
            continue
        group = row.get("group")
        if isinstance(group, str) and group:
            if group not in grouped:
                grouped[group] = []
                order.append(("group", group))
            grouped[group].append(row)
        else:
            order.append(("single", row))

    entries: list[_GGUFEntry] = []
    for entry_type, item in order:
        if entry_type == "group":
            assert isinstance(item, str)
            members = grouped[item]
            names = tuple(str(r["name"]) for r in members)
            total_size = sum(file_sizes[n] for n in names)
            mmproj = next(
                (
                    str(r["mmproj"])
                    for r in members
                    if isinstance(r.get("mmproj"), str) and r["mmproj"]
                ),
                None,
            )
            entries.append(
                _GGUFEntry(
                    label=item,
                    files=names,
                    size=total_size,
                    shards=len(names),
                    mmproj=mmproj,
                    mmproj_size=file_sizes.get(mmproj, 0) if mmproj else 0,
                    model_id=item.rsplit("/", 1)[-1],
                )
            )
        else:
            assert isinstance(item, dict)
            name = str(item["name"])
            mmproj = (
                str(item["mmproj"])
                if isinstance(item.get("mmproj"), str) and item["mmproj"]
                else None
            )
            base = name.rsplit("/", 1)[-1]
            stem = base[:-5] if base.lower().endswith(".gguf") else base
            entries.append(
                _GGUFEntry(
                    label=name,
                    files=(name,),
                    size=file_sizes[name],
                    shards=1,
                    mmproj=mmproj,
                    mmproj_size=file_sizes.get(mmproj, 0) if mmproj else 0,
                    model_id=stem,
                )
            )
    return entries


def _match_gguf_entries(entries: list[_GGUFEntry], quant: str) -> list[_GGUFEntry]:
    needle = quant.strip().lower()
    if not needle:
        return []

    exact: list[_GGUFEntry] = []
    for entry in entries:
        candidates = {entry.label.lower(), entry.model_id.lower()}
        candidates.update(f.lower() for f in entry.files)
        if "/" in entry.label:
            candidates.add(entry.label.split("/", 1)[0].lower())
        if needle in candidates:
            exact.append(entry)
    if exact:
        return exact

    boundary = re.compile(rf"(?:^|[-_./]){re.escape(needle)}(?:[-_./]|$)")
    token_matches = [
        entry
        for entry in entries
        if boundary.search(entry.label.lower())
        or boundary.search(entry.model_id.lower())
    ]
    if token_matches:
        return token_matches

    return [
        entry
        for entry in entries
        if needle in entry.label.lower()
        or any(needle in f.lower() for f in entry.files)
    ]


def _gguf_entry_files(entry: _GGUFEntry, *, no_mmproj: bool) -> list[str]:
    selected = list(entry.files)
    if not no_mmproj and entry.mmproj and entry.mmproj not in selected:
        selected.append(entry.mmproj)
    return selected


def _validate_pull_selectors(
    *,
    source: str,
    repo_quant: str | None,
    flag_quant: str | None,
    requested_files: list[str] | None,
    all_files: bool,
    file_flag: str = "--file",
) -> tuple[str | None, list[str] | None]:
    cleaned_flag_quant: str | None = None
    if flag_quant is not None:
        cleaned_flag_quant = flag_quant.strip()
        if not cleaned_flag_quant:
            raise CLIError("--quant cannot be empty.")

    cleaned_files: list[str] | None = None
    if requested_files:
        deduped: list[str] = []
        for raw_path in requested_files:
            path = raw_path.strip()
            if not path:
                raise CLIError(f"{file_flag} path cannot be empty.")
            if path not in deduped:
                deduped.append(path)
        cleaned_files = deduped

    if repo_quant is not None and cleaned_flag_quant is not None:
        raise CLIError(
            "Specify quantization either as 'owner/model:QUANT' or via --quant, not both."
        )

    quant = repo_quant if repo_quant is not None else cleaned_flag_quant

    if source == "ms" and (quant is not None or cleaned_files):
        raise CLIError(
            f"--quant, ':QUANT', and {file_flag} are only supported for HuggingFace (--source hf) downloads."
        )
    if cleaned_files and quant is not None:
        raise CLIError(f"Cannot combine {file_flag} with --quant or ':QUANT'.")
    if all_files and (quant is not None or cleaned_files):
        raise CLIError(
            f"Cannot combine --all-files with --quant, ':QUANT', or {file_flag}."
        )

    return quant, cleaned_files


def _pick_gguf_entry(
    client: CLIModelClient,
    repo_id: str,
    entries: list[_GGUFEntry],
    *,
    quant: str | None = None,
    no_mmproj: bool = False,
) -> tuple[_GGUFEntry | None, int]:
    ceiling = _fetch_memory_ceiling(client)
    rows = []
    for idx, entry in enumerate(entries, start=1):
        total_size = entry.size + (0 if no_mmproj else entry.mmproj_size)
        mmproj_label = entry.mmproj if (entry.mmproj and not no_mmproj) else "-"
        rows.append(
            [
                idx,
                entry.label,
                _format_size_bytes(total_size),
                entry.shards,
                mmproj_label,
                _memory_fit_label(total_size, ceiling),
            ]
        )

    headers = ["#", "QUANT", "SIZE", "SHARDS", "MMPROJ", "FIT"]
    if not sys.stdin.isatty():
        if quant is not None:
            print(
                f"Multiple GGUF quantizations in '{repo_id}' match '{quant}':",
                file=sys.stderr,
            )
        else:
            print(
                f"Repository '{repo_id}' contains multiple GGUF quantizations:",
                file=sys.stderr,
            )
        print(tabulate(rows, headers=headers, tablefmt="plain"), file=sys.stderr)
        print(
            f"Re-run with a quantization selector, e.g.: omlx pull {repo_id}:{entries[0].model_id}",
            file=sys.stderr,
        )
        return None, 1

    print(tabulate(rows, headers=headers, tablefmt="plain"))
    try:
        choice = input(
            f"Select a quantization to pull [1-{len(entries)}] (or q to cancel): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        return None, 0

    if not choice or choice.lower() in ("q", "quit"):
        print("Aborted.")
        return None, 0

    try:
        index = int(choice)
    except ValueError as exc:
        raise CLIError(
            f"Invalid selection '{choice}'. Expected a number between 1 and {len(entries)}."
        ) from exc

    if not 1 <= index <= len(entries):
        raise CLIError(
            f"Selection out of range: {index}. Expected a number between 1 and {len(entries)}."
        )

    return entries[index - 1], 0


@dataclass(frozen=True)
class _PullSelection:
    proceed: bool
    files: list[str] | None = None
    model_id: str | None = None
    rc: int = 0


def _resolve_hf_pull_files(
    client: CLIModelClient,
    repo_id: str,
    *,
    source: str,
    token: str,
    quant: str | None,
    requested_files: list[str] | None,
    all_files: bool,
    no_mmproj: bool,
) -> _PullSelection:
    if source != "hf" or all_files:
        return _PullSelection(proceed=True)

    explicit_selector = quant is not None or bool(requested_files)
    extra_headers = {"x-hf-token": token} if token else None
    try:
        _, info = client.request_json(
            "GET",
            "/admin/api/hf/model-info",
            params={"repo_id": repo_id},
            extra_headers=extra_headers,
        )
    except CLIError as exc:
        if not explicit_selector and "HTTP 404" in exc.message:
            return _PullSelection(proceed=True)
        raise

    if requested_files:
        raw_files_obj = info.get("files")
        raw_files = raw_files_obj if isinstance(raw_files_obj, list) else []
        known_names = {
            str(r["name"])
            for r in raw_files
            if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"]
        }
        for path in requested_files:
            if path not in known_names:
                raise CLIError(
                    f"File '{path}' not found in '{repo_id}'. "
                    f"Run `omlx show {repo_id}` to list available files."
                )
        expected_id: str | None = None
        for path in requested_files:
            base = path.rsplit("/", 1)[-1]
            if base.lower().endswith(".gguf") and "mmproj" not in base.lower():
                expected_id = base[:-5]
                break
        return _PullSelection(
            proceed=True, files=list(requested_files), model_id=expected_id
        )

    entries = _build_gguf_entries(info)
    if quant is not None:
        if not entries:
            raise CLIError(
                f"Repository '{repo_id}' does not contain selectable GGUF quantizations."
            )
        matches = _match_gguf_entries(entries, quant)
        if not matches:
            available = ", ".join(e.label for e in entries)
            raise CLIError(
                f"No GGUF quantization matching '{quant}' in '{repo_id}'. "
                f"Available: {available}"
            )
        if len(matches) == 1:
            entry = matches[0]
            return _PullSelection(
                proceed=True,
                files=_gguf_entry_files(entry, no_mmproj=no_mmproj),
                model_id=entry.model_id,
            )
        picked, rc = _pick_gguf_entry(
            client, repo_id, matches, quant=quant, no_mmproj=no_mmproj
        )
        if picked is None:
            return _PullSelection(proceed=False, rc=rc)
        return _PullSelection(
            proceed=True,
            files=_gguf_entry_files(picked, no_mmproj=no_mmproj),
            model_id=picked.model_id,
        )

    if info.get("layout") != "gguf" or not entries:
        return _PullSelection(proceed=True)
    if len(entries) == 1:
        entry = entries[0]
        return _PullSelection(
            proceed=True,
            files=_gguf_entry_files(entry, no_mmproj=no_mmproj),
            model_id=entry.model_id,
        )

    picked, rc = _pick_gguf_entry(client, repo_id, entries, no_mmproj=no_mmproj)
    if picked is None:
        return _PullSelection(proceed=False, rc=rc)
    return _PullSelection(
        proceed=True,
        files=_gguf_entry_files(picked, no_mmproj=no_mmproj),
        model_id=picked.model_id,
    )


def _format_params(params: object) -> str:
    if not isinstance(params, (int, float)) or isinstance(params, bool) or params <= 0:
        return "-"
    value = float(params)
    if value >= 1e9:
        scaled = value / 1e9
        return (
            f"{scaled:.0f}B" if scaled >= 100 else f"{scaled:.1f}B".replace(".0B", "B")
        )
    if value >= 1e6:
        scaled = value / 1e6
        return (
            f"{scaled:.0f}M" if scaled >= 100 else f"{scaled:.1f}M".replace(".0M", "M")
        )
    return f"{int(value)}"


def _format_context_length(ctx: object) -> str:
    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
        return str(ctx)
    return "-"


def _memory_fit_label(size_bytes: object, ceiling_bytes: int) -> str:
    if (
        ceiling_bytes <= 0
        or not isinstance(size_bytes, (int, float))
        or isinstance(size_bytes, bool)
        or size_bytes <= 0
    ):
        return "unknown"
    if size_bytes <= ceiling_bytes * 0.75:
        return "fits"
    if size_bytes <= ceiling_bytes:
        return "tight"
    return "too large"


def _fetch_memory_ceiling(client: CLIModelClient) -> int:
    try:
        _, activity = client.request_json("GET", "/admin/api/activity")
        active = activity.get("active_models", activity)
        if isinstance(active, dict):
            mem_max = active.get("model_memory_max")
            if (
                isinstance(mem_max, (int, float))
                and not isinstance(mem_max, bool)
                and mem_max > 0
            ):
                return int(mem_max)
    except CLIError:
        pass

    try:
        _, rec = client.request_json("GET", "/admin/api/hf/recommendations")
        memory = rec.get("memory")
        if isinstance(memory, dict):
            scenarios = memory.get("scenarios")
            if isinstance(scenarios, dict):
                now = scenarios.get("now")
                if isinstance(now, dict):
                    usable = now.get("usable_bytes") or now.get("ceiling_bytes")
                    if (
                        isinstance(usable, (int, float))
                        and not isinstance(usable, bool)
                        and usable > 0
                    ):
                        return int(usable)
            static = memory.get("static_ceiling_bytes")
            if (
                isinstance(static, (int, float))
                and not isinstance(static, bool)
                and static > 0
            ):
                return int(static)
    except CLIError:
        pass

    return 0


def _infer_search_format(model: dict, requested_format: str) -> str:
    explicit = model.get("model_format") or model.get("format")
    if isinstance(explicit, str) and explicit:
        return explicit
    repo_lower = str(model.get("repo_id") or model.get("name") or "").lower()
    if "gguf" in repo_lower:
        return "gguf"
    if "mlx" in repo_lower:
        return "mlx"
    return "-"


def _search_hub(
    client: CLIModelClient,
    query: str,
    *,
    source: str = "hf",
    model_format: str = "mlx",
    sort: str = "trending",
    limit: int = 20,
) -> dict:
    if source == "ms":
        _, data = client.request_json(
            "GET",
            "/admin/api/ms/search",
            params={
                "q": query,
                "sort": sort,
                "limit": limit,
                "model_format": model_format,
            },
        )
        return data
    _, data = client.request_json(
        "GET",
        "/admin/api/hf/search",
        params={
            "q": query,
            "sort": sort,
            "limit": limit,
            "model_format": model_format,
        },
    )
    return data


def _ls_impl(args) -> int:
    client = CLIModelClient.from_args(args)
    client.check_health()
    _, data = client.request_json("GET", "/admin/api/models")

    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0

    models = data.get("models", [])
    if not models:
        print_empty_state(
            "No models found.",
            hint="Browse models with `omlx recommended` or download one with `omlx pull <repo_id>`.",
        )
        return 0

    if getattr(args, "detailed", False):
        rows = [
            [
                m.get("id", ""),
                m.get("model_format") or m.get("model_type") or "-",
                m.get("config_model_type") or "-",
                _format_context_length(m.get("model_context_length")),
                _model_size_label(m),
                _model_state_label(m),
                m.get("source_repo_id") or m.get("source_type") or "-",
            ]
            for m in models
        ]
        print(
            tabulate(
                rows,
                headers=[
                    "ID",
                    "FORMAT",
                    "ARCHITECTURE",
                    "CONTEXT",
                    "SIZE",
                    "STATE",
                    "SOURCE",
                ],
                tablefmt="plain",
            )
        )
        return 0

    rows = [
        [
            m.get("id", ""),
            m.get("model_format") or m.get("model_type") or "-",
            _model_size_label(m),
            _model_state_label(m),
        ]
        for m in models
    ]
    print(tabulate(rows, headers=["ID", "FORMAT", "SIZE", "STATE"], tablefmt="plain"))
    return 0


def ls_command(args) -> int:
    """List discovered models from the running oMLX server."""
    return _run_with_error_handling(_ls_impl, args)


def _format_ttl(ttl_remaining_seconds: float | int | None, pinned: bool = False) -> str:
    if pinned or ttl_remaining_seconds is None:
        return "-"
    total = max(0, int(round(ttl_remaining_seconds)))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        mins, secs = divmod(total, 60)
        return f"{mins}m {secs}s" if secs else f"{mins}m"
    hours, rem = divmod(total, 3600)
    mins = rem // 60
    return f"{hours}h {mins}m" if mins else f"{hours}h"


def _format_pin(model: dict) -> str:
    return "yes" if model.get("pinned") else "-"


def _format_speed(model: dict) -> str:
    gen_tps = 0.0
    for item in model.get("generating") or ():
        rate = item.get("tokens_per_second") if isinstance(item, dict) else None
        if isinstance(rate, (int, float)) and rate > 0:
            gen_tps += float(rate)
    if gen_tps > 0:
        return f"{gen_tps:.1f} tok/s"

    prefill_tps = 0.0
    for item in model.get("prefilling") or ():
        if not isinstance(item, dict):
            continue
        rate = item.get("speed")
        if rate is None:
            rate = item.get("tokens_per_second")
        if isinstance(rate, (int, float)) and rate > 0:
            prefill_tps += float(rate)
    if prefill_tps > 0:
        return f"{prefill_tps:.1f} tok/s"
    return "-"


def _ps_impl(args) -> int:
    client = CLIModelClient.from_args(args)
    client.check_health()
    _, data = client.request_json("GET", "/admin/api/activity")

    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0

    active = data.get("active_models", data)
    models = active.get("models", [])
    if not models:
        print_empty_state(
            "No models currently loaded.",
            hint="List local models with `omlx ls` or start one with `omlx run <model_id>`.",
        )
    else:
        rows = [
            [
                m.get("id", ""),
                "loading" if m.get("is_loading") else "loaded",
                _model_size_label(m),
                m.get("active_requests", 0),
                m.get("waiting_requests", 0),
                _format_ttl(
                    m.get("ttl_remaining_seconds"),
                    pinned=bool(m.get("pinned")),
                ),
                _format_pin(m),
                _format_speed(m),
            ]
            for m in models
        ]
        print(
            tabulate(
                rows,
                headers=[
                    "ID",
                    "STATE",
                    "MEMORY",
                    "ACTIVE",
                    "WAITING",
                    "TTL",
                    "PIN",
                    "SPEED",
                ],
                tablefmt="plain",
            )
        )

    mem_used = active.get("model_memory_used", 0) or 0
    mem_max = active.get("model_memory_max", 0) or 0
    total_active = active.get("total_active_requests", 0) or 0
    total_waiting = active.get("total_waiting_requests", 0) or 0
    if mem_used or mem_max or total_active or total_waiting:
        mem_used_fmt = format_bytes(
            mem_used, max_unit="PB", space=False, unit_decimals={"B": 2}
        )
        mem_part = (
            f"{mem_used_fmt} / "
            f"{format_bytes(mem_max, max_unit='PB', space=False, unit_decimals={'B': 2})}"
            if mem_max
            else mem_used_fmt
        )
        print(
            f"\nMemory: {mem_part} | Active requests: {total_active} | Waiting: {total_waiting}"
        )
    return 0


def ps_command(args) -> int:
    """Show loaded and loading models with memory and active request counts."""
    return _run_with_error_handling(_ps_impl, args)


def _pull_model(
    client: CLIModelClient,
    repo_id: str,
    *,
    source: str = "hf",
    token: str = "",
    files: list[str] | None = None,
    poll_interval: float = 0.5,
    status_to_stderr: bool = False,
) -> int:
    prefix = "ms" if source == "ms" else "hf"
    body: dict[str, object]
    if prefix == "ms":
        body = {"model_id": repo_id}
        if token:
            body["ms_token"] = token
    else:
        body = {"repo_id": repo_id}
        if token:
            body["hf_token"] = token
        if files is not None:
            body["files"] = files

    _, start_data = client.request_json(
        "POST", f"/admin/api/{prefix}/download", json_body=body
    )
    task = start_data.get("task", start_data)
    task_id = task.get("task_id")
    if not task_id:
        raise CLIError("Server did not return a download task ID.")

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=Console(stderr=True),
    )

    try:
        with progress:
            total_size = int(task.get("total_size") or 0)
            bar_id = progress.add_task(
                f"Pulling {repo_id}",
                total=total_size if total_size > 0 else None,
                completed=int(task.get("downloaded_size") or 0),
            )

            current = task
            while True:
                status = current.get("status", "")
                total_size = int(current.get("total_size") or 0)
                downloaded = int(current.get("downloaded_size") or 0)
                if total_size > 0:
                    progress.update(bar_id, total=total_size, completed=downloaded)
                elif current.get("progress"):
                    progress.update(
                        bar_id, total=100, completed=float(current["progress"])
                    )

                if status == "completed":
                    if total_size > 0:
                        progress.update(bar_id, total=total_size, completed=total_size)
                    break
                if status == "failed":
                    err = current.get("error") or "unknown error"
                    raise CLIError(f"Download failed: {err}")
                if status == "cancelled":
                    print("Download cancelled.", file=sys.stderr)
                    return 130

                time.sleep(poll_interval)
                _, tasks_data = client.request_json("GET", f"/admin/api/{prefix}/tasks")
                tasks = tasks_data.get("tasks", [])
                matched = next((t for t in tasks if t.get("task_id") == task_id), None)
                if matched is None:
                    raise CLIError(f"Download task '{task_id}' disappeared from server.")
                current = matched
    except KeyboardInterrupt:
        encoded_id = quote(str(task_id), safe="")
        with contextlib.suppress(CLIError):
            client.request_json("POST", f"/admin/api/{prefix}/cancel/{encoded_id}")
        print("\nDownload cancelled.", file=sys.stderr)
        return 130

    out_stream = sys.stderr if status_to_stderr else sys.stdout
    print(f"Successfully pulled {repo_id}", file=out_stream)
    return 0


def _pull_impl(args, *, poll_interval: float = 0.5) -> int:
    raw_query = (args.repo_id or "").strip()
    if not raw_query:
        raise CLIError("Specify a repository ID or search query.")

    source = getattr(args, "source", "hf") or "hf"
    token = getattr(args, "token", "") or ""
    flag_quant = getattr(args, "quant", None)
    requested_files = getattr(args, "files", None)
    all_files = bool(getattr(args, "all_files", False))
    no_mmproj = bool(getattr(args, "no_mmproj", False))

    parsed_repo, repo_quant = _split_repo_quant(raw_query)
    quant, cleaned_files = _validate_pull_selectors(
        source=source,
        repo_quant=repo_quant,
        flag_quant=flag_quant,
        requested_files=requested_files,
        all_files=all_files,
    )

    client = CLIModelClient.from_args(args)
    client.check_health()

    if _is_repo_id(parsed_repo):
        selection = _resolve_hf_pull_files(
            client,
            parsed_repo,
            source=source,
            token=token,
            quant=quant,
            requested_files=cleaned_files,
            all_files=all_files,
            no_mmproj=no_mmproj,
        )
        if not selection.proceed:
            return selection.rc
        return _pull_model(
            client,
            parsed_repo,
            source=source,
            token=token,
            files=selection.files,
            poll_interval=poll_interval,
        )

    search_data = _search_hub(client, raw_query, source=source, limit=10)
    raw_models = search_data.get("models", [])
    candidates = [
        m
        for m in raw_models
        if isinstance(m, dict) and _is_repo_id(str(m.get("repo_id") or ""))
    ]
    if not candidates:
        raise CLIError(f"No models found matching '{raw_query}'.")

    ceiling = _fetch_memory_ceiling(client)
    rows = [
        [
            idx,
            str(m["repo_id"]),
            m.get("params_formatted") or _format_params(m.get("params")),
            m.get("size_formatted")
            or (
                format_bytes(
                    m["size"], max_unit="PB", space=False, unit_decimals={"B": 2}
                )
                if _is_non_negative_number(m.get("size")) and m["size"] > 0
                else "-"
            ),
            _memory_fit_label(m.get("size"), ceiling),
        ]
        for idx, m in enumerate(candidates, start=1)
    ]

    if not sys.stdin.isatty():
        print(
            f"'{raw_query}' is not a full 'owner/model' repository ID. Matching candidates:",
            file=sys.stderr,
        )
        print(
            tabulate(
                rows, headers=["#", "ID", "PARAMS", "SIZE", "FIT"], tablefmt="plain"
            ),
            file=sys.stderr,
        )
        print(
            f"Re-run with a full repository ID, e.g.: omlx pull {candidates[0]['repo_id']}",
            file=sys.stderr,
        )
        return 1

    print(
        tabulate(rows, headers=["#", "ID", "PARAMS", "SIZE", "FIT"], tablefmt="plain")
    )
    try:
        choice = input(
            f"Select a model to pull [1-{len(candidates)}] (or q to cancel): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        return 0

    if not choice or choice.lower() in ("q", "quit"):
        print("Aborted.")
        return 0

    try:
        index = int(choice)
    except ValueError as exc:
        raise CLIError(
            f"Invalid selection '{choice}'. Expected a number between 1 and {len(candidates)}."
        ) from exc

    if not 1 <= index <= len(candidates):
        raise CLIError(
            f"Selection out of range: {index}. Expected a number between 1 and {len(candidates)}."
        )

    chosen_repo_id = str(candidates[index - 1]["repo_id"])
    selection = _resolve_hf_pull_files(
        client,
        chosen_repo_id,
        source=source,
        token=token,
        quant=quant,
        requested_files=cleaned_files,
        all_files=all_files,
        no_mmproj=no_mmproj,
    )
    if not selection.proceed:
        return selection.rc
    return _pull_model(
        client,
        chosen_repo_id,
        source=source,
        token=token,
        files=selection.files,
        poll_interval=poll_interval,
    )


def pull_command(args, *, poll_interval: float = 0.5) -> int:
    """Download a model from HuggingFace or ModelScope via the running server."""
    return _run_with_error_handling(
        lambda a: _pull_impl(a, poll_interval=poll_interval), args
    )


def _is_loopback_server_url(base_url: str) -> bool:
    """Return True if base_url targets the local machine (loopback host)."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _import_impl(args) -> int:
    client = CLIModelClient.from_args(args)
    if not _is_loopback_server_url(client.base_url):
        raise CLIError(
            f"Cannot import local files to remote server '{client.base_url}'. "
            "Local model import requires a server running on the same machine "
            "(localhost / 127.0.0.1 / ::1); uploading model weights over HTTP is not supported."
        )

    raw_path = str(getattr(args, "path", "") or "").strip()
    if not raw_path:
        raise CLIError("Source path is required.", exit_code=2)
    abs_path = os.path.abspath(os.path.expanduser(raw_path))

    mode = getattr(args, "mode", None) or "symbolic-link"
    user_repo = getattr(args, "user_repo", None)
    dry_run = bool(getattr(args, "dry_run", False))
    overwrite = bool(getattr(args, "overwrite", False))
    as_json = bool(getattr(args, "json", False))

    client.check_health()
    payload: dict[str, object] = {
        "path": abs_path,
        "mode": mode,
        "dry_run": dry_run,
        "overwrite": overwrite,
    }
    if user_repo is not None:
        payload["user_repo"] = user_repo

    _, data = client.request_json(
        "POST",
        "/admin/api/models/import",
        json_body=payload,
        timeout=_LOAD_TIMEOUT,
    )

    if as_json:
        print(json.dumps(data, indent=2))
        return 0

    model_id = data.get("model_id", "")
    model_ids = data.get("model_ids") or ([model_id] if model_id else [])
    fmt = data.get("format", "unknown")
    resolved_mode = data.get("mode", mode)
    dest_path = data.get("destination_path", "")
    source_files = data.get("source_files") or []

    if dry_run:
        print("Dry run (no changes made):")
        print(f"  Model ID:    {', '.join(str(m) for m in model_ids)}")
        print(f"  Format:      {fmt}")
        print(f"  Mode:        {resolved_mode}")
        print(
            f"  Source:      {data.get('source_path', abs_path)} ({len(source_files)} file(s))"
        )
        print(f"  Destination: {dest_path}")
        return 0

    print(f"Imported {', '.join(str(m) for m in model_ids)} ({fmt}, {resolved_mode})")
    if dest_path:
        print(f"  Destination: {dest_path}")
    return 0


def import_command(args) -> int:
    """Import a local GGUF file or MLX model directory via the running server."""
    return _run_with_error_handling(_import_impl, args)


def _load_impl(args) -> int:
    profile = getattr(args, "profile", None)
    template = getattr(args, "template", None)
    alias_raw = getattr(args, "alias", None)
    as_json = bool(getattr(args, "json", False))

    if profile is not None and template is not None:
        raise CLIError(
            "--profile and --template cannot be combined in the same load command.",
            exit_code=2,
        )
    if profile is not None or template is not None:
        from .model_profiles import InvalidProfileNameError, validate_profile_name

        target_name = profile if profile is not None else template
        assert target_name is not None
        try:
            validate_profile_name(target_name)
        except InvalidProfileNameError as exc:
            raise CLIError(str(exc), exit_code=2) from exc

    alias: str | None = None
    if alias_raw is not None:
        alias = alias_raw.strip()
        if not alias:
            raise CLIError("--alias cannot be empty.", exit_code=2)

    body: dict[str, object] = {}
    context_length = getattr(args, "context_length", None)
    if context_length is not None:
        if context_length <= 0:
            raise CLIError("--context-length must be a positive integer.")
        body["max_context_window"] = context_length
    ttl = getattr(args, "ttl", None)
    if ttl is not None:
        if ttl < 0:
            raise CLIError("--ttl must be a non-negative integer.")
        body["ttl_seconds"] = ttl
    kv_bits = getattr(args, "kv_bits", None)
    if kv_bits is not None:
        if not math.isfinite(kv_bits):
            raise CLIError("--kv-bits must be a finite number.")
        body["turboquant_kv_bits"] = (
            int(kv_bits) if kv_bits == int(kv_bits) else kv_bits
        )
    pin = getattr(args, "pin", None)
    if pin is not None:
        body["is_pinned"] = pin

    client = CLIModelClient.from_args(args)
    client.check_health()
    encoded = quote(args.model_id, safe="")

    if profile is not None:
        encoded_profile = quote(profile, safe="")
        client.request_json(
            "POST",
            f"/admin/api/models/{encoded}/profiles/{encoded_profile}/apply",
        )
    elif template is not None:
        encoded_template = quote(template, safe="")
        client.request_json(
            "POST",
            f"/admin/api/models/{encoded}/profile-templates/{encoded_template}/apply",
        )

    if alias is not None:
        client.request_json(
            "PUT",
            f"/admin/api/models/{encoded}/settings",
            json_body={"model_alias": alias},
        )

    _, data = client.request_json(
        "POST",
        f"/admin/api/models/{encoded}/load",
        json_body=body or None,
        timeout=_LOAD_TIMEOUT,
    )
    if as_json:
        output = dict(data)
        if profile is not None:
            output["profile"] = profile
        if template is not None:
            output["template"] = template
        if alias is not None:
            output["alias"] = alias
        print(json.dumps(output, indent=2))
        return 0

    message = data.get("message") or f"Loaded {args.model_id}"
    if alias is not None:
        print(f"{message} (alias: {alias})")
    else:
        print(message)
    return 0


def load_command(args) -> int:
    """Load a model into server memory."""
    return _run_with_error_handling(_load_impl, args)


def _unload_impl(args) -> int:
    unload_all = bool(getattr(args, "unload_all", False) or getattr(args, "all", False))
    model_id = getattr(args, "model_id", None)
    if unload_all and model_id:
        raise CLIError("Cannot specify both a model_id and --all.", exit_code=2)
    if not unload_all and not model_id:
        raise CLIError(
            "Specify a model_id or pass --all to unload all models.",
            exit_code=2,
        )

    client = CLIModelClient.from_args(args)
    client.check_health()
    if unload_all:
        _, data = client.request_json("POST", "/admin/api/models/unload-all")
        unloaded = data.get("unloaded") or []
        queued = data.get("queued") or []
        skipped = data.get("skipped") or []
        if not unloaded and not queued and not skipped:
            print(data.get("message") or "No models currently loaded.")
            return 0
        if unloaded:
            print(f"Unloaded ({len(unloaded)}): {', '.join(unloaded)}")
        if queued:
            print(f"Queued ({len(queued)}): {', '.join(queued)}")
        if skipped:
            print(f"Skipped ({len(skipped)}): {', '.join(skipped)}")
        return 0

    encoded = quote(str(model_id), safe="")
    status_code, data = client.request_json(
        "POST", f"/admin/api/models/{encoded}/unload"
    )
    if status_code == 202:
        print(data.get("message") or f"Queued unload for {model_id}")
        return 0
    print(data.get("message") or f"Unloaded {model_id}")
    return 0


def unload_command(args) -> int:
    """Unload a model from server memory."""
    return _run_with_error_handling(_unload_impl, args)


def _rm_impl(args) -> int:
    client = CLIModelClient.from_args(args)
    client.check_health()

    quoted_id = shlex.quote(args.model_id)
    confirmed, rc = confirm_action(
        f"Remove model '{args.model_id}'? [y/N]: ",
        non_tty_message=(
            f"Refusing to remove model '{args.model_id}' without confirmation in a non-interactive shell.\n"
            f"Re-run with: omlx rm {quoted_id} --yes"
        ),
        yes=bool(getattr(args, "yes", False)),
    )
    if not confirmed:
        return rc

    encoded = quote(args.model_id, safe="")
    _, data = client.request_json("DELETE", f"/admin/api/hf/models/{encoded}")
    print(data.get("message") or f"Removed {args.model_id}")
    return 0


def rm_command(args) -> int:
    """Delete a model from disk via the running server."""
    return _run_with_error_handling(_rm_impl, args)


_REPL_HELP_TEXT = """Available commands:
  /show                         Show current model and session settings
  /model [model_id]             Switch active model (or open picker in a TTY)
  /save [name|path]             Save current chat session as JSON
  /load <name|path>             Load a saved chat session from JSON
  /sessions                     List saved sessions in ~/.omlx/sessions/
  /attach <path>                Attach an image or document to the next message
  /attach list                  List pending attachments
  /attach clear                 Clear pending attachments
  /set system <prompt>          Set or clear the system prompt
  /set temperature <float>      Set sampling temperature (or 'default')
  /set max_tokens <int>         Set max tokens to generate (or 'default')
  /set top_p <float>            Set nucleus sampling top_p (0 < p <= 1, or 'default')
  /set top_k <int>              Set top_k sampling limit (>= 0, or 'default')
  /set min_p <float>            Set minimum probability min_p (0 <= p <= 1, or 'default')
  /set repetition_penalty <f>   Set repetition penalty (> 0, or 'default')
  /set presence_penalty <f>     Set presence penalty (-2 to 2, or 'default')
  /set frequency_penalty <f>    Set frequency penalty (-2 to 2, or 'default')
  /set seed <int>               Set random seed (or 'default')
  /set stop <seq...>            Set stop sequence(s) or JSON array (or 'default')
  /set thinking <mode>          Set thinking mode (auto, show, hide, off)
  /set format <mode>            Set output format (text, json, or schema path)
  /set keep_alive <dur>         Set model keep-alive duration (e.g. 5m, 0, -1, default)
  /set verbose [on|off]         Toggle token usage and speed stats
  /clear                        Reset conversation history
  /help                         Show this help message
  /bye, /exit, /quit            Exit interactive chat
  //<text>                      Send a message starting with a literal '/'"""

_THINKING_MODES = ("auto", "show", "hide", "off")
_MAX_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_FILE_BYTES = 25 * 1024 * 1024
_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
_PPTX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
)
_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".pptx"})
_SPREADSHEET_EXTENSIONS: frozenset[str] = frozenset({".xls", ".xlsx"})
_DOCUMENT_MIME_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": _DOCX_MIME_TYPE,
    ".pptx": _PPTX_MIME_TYPE,
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
    ".csv": "text/csv",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
}
_SUPPORTED_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".txt",
        ".md",
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".csv",
        ".tsv",
        ".log",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".rs",
        ".go",
        ".rb",
        ".java",
        ".kt",
        ".kts",
        ".swift",
        ".c",
        ".h",
        ".cpp",
        ".cc",
        ".cxx",
        ".hpp",
        ".hh",
        ".cs",
        ".php",
        ".sql",
        ".html",
        ".htm",
        ".xml",
        ".svg",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".diff",
        ".patch",
        ".proto",
        ".graphql",
        ".gql",
        ".tf",
        ".hcl",
        ".lua",
        ".zig",
        ".pl",
        ".ex",
        ".exs",
        ".erl",
        ".hs",
        ".ml",
        ".scala",
        ".dart",
        ".vue",
        ".svelte",
        ".ps1",
        ".bat",
        ".cmd",
        ".r",
        ".m",
        ".mm",
        ".cmake",
        ".nix",
        ".prisma",
        ".dockerfile",
    }
)
_SUPPORTED_TEXT_FILENAMES: frozenset[str] = frozenset(
    {
        "dockerfile",
        "containerfile",
        "makefile",
        "gnumakefile",
        "justfile",
        "gemfile",
        "rakefile",
        "podfile",
        "fastfile",
        "vagrantfile",
        "jenkinsfile",
        "brewfile",
        ".bashrc",
        ".zshrc",
        ".bash_profile",
        ".profile",
        ".env",
    }
)
_UTF8_MAX_CONTROL_BYTE_RATIO = 0.05
_DISALLOWED_CONTROL_BYTES = bytes(
    b for b in range(0x20) if b not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D)
) + bytes([0x7F])
_INLINE_TOKEN_RE = re.compile(
    r"(?<!\S)(?:'([^'\r\n]+)'|\"([^\"\r\n]+)\"|((?:\\ |[^\s])+))(?!\S)"
)


@dataclass(frozen=True)
class _Attachment:
    kind: str
    display_name: str
    part: dict[str, object]


def _unquote_cli_path(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    if "\\ " in value and not os.path.exists(os.path.expanduser(value)):
        return value.replace("\\ ", " ")
    return value


def _validate_local_file(raw_path: str, *, max_bytes: int, label: str) -> Path:
    path = Path(os.path.expanduser(raw_path))
    if not path.exists():
        raise CLIError(f"{label} not found: {raw_path}")
    if path.is_dir():
        raise CLIError(f"{label} path is a directory, not a file: {raw_path}")
    if not os.access(path, os.R_OK):
        raise CLIError(f"{label} is not readable: {raw_path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CLIError(f"Cannot read {label.lower()} '{raw_path}': {exc}") from exc
    if size > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise CLIError(
            f"{label} '{raw_path}' exceeds the {limit_mb} MB limit "
            f"({format_bytes(size)})."
        )
    return path


def _load_image_attachment(raw_path: str) -> _Attachment:
    suffix = Path(os.path.expanduser(raw_path)).suffix.lower()
    mime_type = _IMAGE_MIME_TYPES.get(suffix)
    if mime_type is None:
        supported = ", ".join(sorted(_IMAGE_MIME_TYPES))
        raise CLIError(
            f"Unsupported image format '{suffix or '(none)'}' for '{raw_path}'. "
            f"Supported image formats: {supported}."
        )
    path = _validate_local_file(raw_path, max_bytes=_MAX_IMAGE_BYTES, label="Image")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CLIError(f"Cannot read image '{raw_path}': {exc}") from exc
    encoded = base64.b64encode(data).decode("ascii")
    return _Attachment(
        kind="image",
        display_name=path.name,
        part={
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
        },
    )


def _load_file_attachment(raw_path: str) -> _Attachment:
    expanded = Path(os.path.expanduser(raw_path))
    suffix = expanded.suffix.lower()
    basename = expanded.name.lower()
    if suffix in _IMAGE_MIME_TYPES:
        raise CLIError(
            f"Image file '{raw_path}' should be attached with --image instead of --file."
        )
    if suffix in _SPREADSHEET_EXTENSIONS:
        raise CLIError(
            f"Spreadsheet attachments ('{suffix}') are not supported for '{raw_path}'. "
            "Supported formats: .pdf, .docx, .pptx, .txt, .md, and UTF-8 source files."
        )
    if (
        suffix not in _SUPPORTED_FILE_EXTENSIONS
        and basename not in _SUPPORTED_TEXT_FILENAMES
    ):
        raise CLIError(
            f"Unsupported file format '{suffix or '(none)'}' for '{raw_path}'. "
            "Supported formats: .pdf, .docx, .pptx, .txt, .md, and UTF-8 source files."
        )

    path = _validate_local_file(raw_path, max_bytes=_MAX_FILE_BYTES, label="File")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CLIError(f"Cannot read file '{raw_path}': {exc}") from exc

    if suffix not in _DOCUMENT_EXTENSIONS:
        if b"\x00" in data:
            raise CLIError(
                f"Binary attachment is not supported (contains NUL bytes): {path.name}"
            )
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CLIError(f"Attachment is not valid UTF-8 text: {path.name}") from exc
        if data:
            control_bytes = len(data) - len(
                data.translate(None, _DISALLOWED_CONTROL_BYTES)
            )
            if control_bytes / len(data) > _UTF8_MAX_CONTROL_BYTE_RATIO:
                raise CLIError(
                    "Binary attachment is not supported "
                    f"(excessive non-printable control bytes): {path.name}"
                )

    mime_type = _DOCUMENT_MIME_TYPES.get(suffix, "text/plain")
    encoded = base64.b64encode(data).decode("ascii")
    return _Attachment(
        kind="file",
        display_name=path.name,
        part={
            "type": "file",
            "file": {
                "filename": path.name,
                "mime_type": mime_type,
                "file_data": f"data:{mime_type};base64,{encoded}",
            },
        },
    )


def _load_any_attachment(raw_path: str) -> _Attachment:
    cleaned = _unquote_cli_path(raw_path)
    suffix = Path(os.path.expanduser(cleaned)).suffix.lower()
    if suffix in _IMAGE_MIME_TYPES:
        return _load_image_attachment(cleaned)
    return _load_file_attachment(cleaned)


def _parse_schema_spec(spec: str) -> tuple[dict[str, object], str]:
    raw = spec.strip()
    if not raw:
        raise CLIError("JSON schema cannot be empty.")

    schema_name = "response"
    label = "inline"
    parsed: object
    if raw.startswith(("{", "[")):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CLIError(f"Invalid JSON schema: {exc}") from exc
    else:
        path_str = _unquote_cli_path(raw)
        path = Path(os.path.expanduser(path_str))
        if path.is_dir():
            raise CLIError(f"Schema path is a directory, not a file: {spec}")
        if path.exists():
            if not os.access(path, os.R_OK):
                raise CLIError(f"Schema file is not readable: {spec}")
            try:
                content = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise CLIError(f"Cannot read schema file '{spec}': {exc}") from exc
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise CLIError(f"Invalid JSON in schema file '{spec}': {exc}") from exc
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")
            if stem:
                schema_name = stem
            label = path.name
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise CLIError(
                    f"Schema file not found and input is not valid JSON: {spec}"
                ) from exc

    if not isinstance(parsed, dict):
        raise CLIError("JSON schema must be a JSON object.")

    wrapper_keys = {"name", "description", "schema", "strict"}
    if isinstance(parsed.get("schema"), dict) and set(parsed.keys()) <= wrapper_keys:
        json_schema_obj = dict(parsed)
        json_schema_obj.setdefault("name", schema_name)
    else:
        json_schema_obj = {
            "name": schema_name,
            "schema": parsed,
        }

    return (
        {
            "type": "json_schema",
            "json_schema": json_schema_obj,
        },
        f"json_schema ({label})",
    )


def _resolve_response_format(
    fmt: str | None, schema: str | None
) -> tuple[dict[str, object] | None, str]:
    if fmt == "text" and schema is not None:
        raise CLIError("--format text cannot be combined with --schema.")
    if schema is not None:
        return _parse_schema_spec(schema)
    if fmt == "json":
        return {"type": "json_object"}, "json"
    return None, "text"


def _extract_inline_image_paths(text: str) -> tuple[str, list[str]]:
    if not text:
        return text, []

    matched_spans: list[tuple[int, int]] = []
    matched_paths: list[str] = []

    for match in _INLINE_TOKEN_RE.finditer(text):
        single_q, double_q, unquoted = match.groups()
        if single_q is not None:
            candidates = [single_q]
        elif double_q is not None:
            candidates = [double_q]
        else:
            candidates = [unquoted]
            if "\\ " in unquoted:
                candidates.append(unquoted.replace("\\ ", " "))

        found_path: str | None = None
        for candidate in candidates:
            if not candidate or "://" in candidate or candidate.startswith("data:"):
                continue
            if Path(candidate).suffix.lower() not in _IMAGE_MIME_TYPES:
                continue
            expanded = os.path.expanduser(candidate)
            if os.path.isfile(expanded):
                found_path = expanded
                break

        if found_path is not None:
            matched_spans.append(match.span())
            matched_paths.append(found_path)

    if not matched_spans:
        return text, []

    parts: list[str] = []
    cursor = 0
    for start, end in matched_spans:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    remaining = "".join(parts)

    cleaned_lines: list[str] = []
    for line in remaining.splitlines():
        normalized = re.sub(r"[ \t]{2,}", " ", line).strip()
        if normalized:
            cleaned_lines.append(normalized)
    return "\n".join(cleaned_lines), matched_paths


def _build_user_message(text: str, attachments: list[_Attachment]) -> dict[str, object]:
    if not attachments:
        return {"role": "user", "content": text}
    parts: list[dict[str, object]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for attachment in attachments:
        parts.append(attachment.part)
    return {"role": "user", "content": parts}


def _confirm_attachment(attachment: _Attachment) -> None:
    print(f"Attached {attachment.kind}: {attachment.display_name}", file=sys.stderr)


def _match_local_model(
    model_id: str,
    models: list[dict],
    *,
    preferred_id: str | None = None,
) -> dict | None:
    if not model_id and not preferred_id:
        return None
    valid_models = [
        m
        for m in models
        if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]
    ]
    if preferred_id:
        for m in valid_models:
            if m["id"] == preferred_id:
                return m
    if not model_id:
        return None
    for m in valid_models:
        if m["id"] == model_id:
            return m
    for m in valid_models:
        settings = m.get("settings")
        if isinstance(settings, dict) and settings.get("model_alias") == model_id:
            return m
    for m in valid_models:
        source_repo_id = m.get("source_repo_id")
        if isinstance(source_repo_id, str) and source_repo_id == model_id:
            return m
    if "/" in model_id:
        leaf = model_id.rsplit("/", 1)[-1]
        if leaf:
            for m in valid_models:
                if m["id"] == leaf:
                    return m
    return None


def _match_local_repo_quant(repo_id: str, quant: str, models: list[dict]) -> dict | None:
    repo_lower = repo_id.lower()
    needle = quant.strip().lower()
    if not needle:
        return None
    boundary = re.compile(rf"(?:^|[-_./]){re.escape(needle)}(?:[-_./]|$)")
    matches: list[dict] = []
    for m in models:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str):
            continue
        src = m.get("source_repo_id")
        if not isinstance(src, str) or src.lower() != repo_lower:
            continue
        mid = m["id"]
        if mid.lower() == needle or boundary.search(mid.lower()):
            matches.append(m)
    return matches[0] if len(matches) == 1 else None


def _ensure_model_available(
    client: CLIModelClient,
    model_id: str,
    *,
    source: str,
    token: str,
    no_pull: bool,
    poll_interval: float,
    flag_quant: str | None = None,
    requested_files: list[str] | None = None,
    no_mmproj: bool = False,
) -> tuple[dict | None, int]:
    parsed_repo, repo_quant = _split_repo_quant(model_id)
    quant, cleaned_files = _validate_pull_selectors(
        source=source,
        repo_quant=repo_quant,
        flag_quant=flag_quant,
        requested_files=requested_files,
        all_files=False,
        file_flag="--pull-file",
    )

    _, data = client.request_json("GET", "/admin/api/models")
    models = data.get("models", [])
    model_list = models if isinstance(models, list) else []
    if quant is None and not cleaned_files:
        matched = _match_local_model(model_id, model_list)
        if matched is not None:
            return matched, 0
    else:
        matched = _match_local_model(model_id, model_list)
        if matched is not None:
            return matched, 0
        if quant is not None and _is_repo_id(parsed_repo):
            matched = _match_local_repo_quant(parsed_repo, quant, model_list)
            if matched is not None:
                return matched, 0

    if not _is_repo_id(parsed_repo):
        raise CLIError(
            f"Model '{model_id}' not found locally. "
            "Run `omlx ls` to see available models or pass a repository ID (e.g. org/model) to pull it."
        )

    if no_pull:
        raise CLIError(
            f"Model '{model_id}' not found locally and --no-pull was specified."
        )

    selection = _resolve_hf_pull_files(
        client,
        parsed_repo,
        source=source,
        token=token,
        quant=quant,
        requested_files=cleaned_files,
        all_files=False,
        no_mmproj=no_mmproj,
    )
    if not selection.proceed:
        return None, selection.rc

    pull_rc = _pull_model(
        client,
        parsed_repo,
        source=source,
        token=token,
        files=selection.files,
        poll_interval=poll_interval,
        status_to_stderr=True,
    )
    if pull_rc != 0:
        return None, pull_rc

    _, refreshed = client.request_json("GET", "/admin/api/models")
    refreshed_models = refreshed.get("models", [])
    matched = _match_local_model(
        parsed_repo,
        refreshed_models if isinstance(refreshed_models, list) else [],
        preferred_id=selection.model_id,
    )
    if matched is None:
        raise CLIError(
            f"Model '{model_id}' was pulled but could not be found in server models."
        )
    return matched, 0


@contextlib.contextmanager
def _repl_history() -> Iterator[None]:
    if readline is None:
        yield
        return

    history_path = os.path.expanduser("~/.omlx/run_history")
    with contextlib.suppress(OSError):
        readline.set_history_length(1000)
        if os.path.exists(history_path):
            readline.read_history_file(history_path)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(history_path), exist_ok=True)
            readline.write_history_file(history_path)


def _read_repl_input() -> str:
    raw = input(">>> ")
    stripped = raw.strip()
    if not stripped.startswith('"""'):
        return stripped

    after_open = stripped[3:]
    if '"""' in after_open:
        return after_open.split('"""', 1)[0].strip()

    lines: list[str] = []
    if after_open:
        lines.append(after_open)
    while True:
        try:
            cont = input("... ")
        except KeyboardInterrupt:
            print()
            return ""
        if '"""' in cont:
            before_close = cont.split('"""', 1)[0]
            if before_close:
                lines.append(before_close)
            break
        lines.append(cont)
    return "\n".join(lines).strip()


_SESSION_SCHEMA_VERSION = 1
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NON_CHAT_MODEL_TYPES = frozenset(
    {"embedding", "rerank", "audio", "tts", "stt", "whisper", "ocr"}
)


@dataclass
class _SamplingSettings:
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    stop: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "seed": self.seed,
            "stop": list(self.stop) if self.stop is not None else None,
        }


@dataclass
class _LoadedSession:
    path: Path
    model_id: str
    system_prompt: str | None
    sampling: _SamplingSettings
    thinking: str
    format_label: str
    response_format: dict[str, object] | None
    keep_alive: str | None
    messages: list[dict[str, object]]


def _parse_finite_float(raw: object, field_name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {field_name}: {raw}.")
    if isinstance(raw, (int, float, str)):
        parsed = float(raw)
    else:
        raise ValueError(f"Invalid {field_name}: {raw}.")
    if not math.isfinite(parsed):
        raise ValueError(f"Invalid {field_name}: {raw}.")
    return parsed


def _parse_strict_int(raw: object, field_name: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {field_name}: {raw}.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw)
    raise ValueError(f"Invalid {field_name}: {raw}.")


def _validate_temperature(raw: object) -> float:
    val = _parse_finite_float(raw, "temperature")
    if val < 0.0:
        raise ValueError("Provide a non-negative number or 'default'.")
    return val


def _validate_max_tokens(raw: object) -> int:
    val = _parse_strict_int(raw, "max_tokens")
    if val <= 0:
        raise ValueError("Provide a positive integer or 'default'.")
    return val


def _validate_top_p(raw: object) -> float:
    val = _parse_finite_float(raw, "top_p")
    if val <= 0.0 or val > 1.0:
        raise ValueError("Provide a number in (0, 1] or 'default'.")
    return val


def _validate_top_k(raw: object) -> int:
    val = _parse_strict_int(raw, "top_k")
    if val < 0:
        raise ValueError("Provide a non-negative integer or 'default'.")
    return val


def _validate_min_p(raw: object) -> float:
    val = _parse_finite_float(raw, "min_p")
    if val < 0.0 or val > 1.0:
        raise ValueError("Provide a number in [0, 1] or 'default'.")
    return val


def _validate_repetition_penalty(raw: object) -> float:
    val = _parse_finite_float(raw, "repetition_penalty")
    if val <= 0.0:
        raise ValueError("Provide a positive number or 'default'.")
    return val


def _validate_penalty(raw: object, field_name: str) -> float:
    val = _parse_finite_float(raw, field_name)
    if val < -2.0 or val > 2.0:
        raise ValueError("Provide a number in [-2, 2] or 'default'.")
    return val


def _validate_seed(raw: object) -> int:
    return _parse_strict_int(raw, "seed")


def _validate_stop_list(raw: object) -> list[str]:
    if isinstance(raw, str):
        if not raw:
            raise ValueError("Stop sequences cannot be empty.")
        return [raw]
    if not isinstance(raw, list) or not raw:
        raise ValueError("Provide one or more non-empty stop sequences or 'default'.")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError("Each stop sequence must be a non-empty string.")
        cleaned.append(item)
    return cleaned


def _parse_stop_input(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Provide one or more stop sequences or 'default'.")
    if stripped.startswith("["):
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON array for stop: {exc.msg}.") from exc
        return _validate_stop_list(decoded)
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = [stripped]
    return _validate_stop_list(tokens)


def _sessions_dir() -> Path:
    return Path(os.path.expanduser("~/.omlx/sessions"))


def _is_explicit_session_path(spec: str) -> bool:
    return (
        "/" in spec
        or "\\" in spec
        or spec.startswith("~")
        or spec.lower().endswith(".json")
    )


def _resolve_session_path(spec: str) -> Path:
    cleaned = spec.strip()
    if not cleaned:
        raise CLIError("Session name or path cannot be empty.")
    if _is_explicit_session_path(cleaned):
        path = Path(os.path.expanduser(cleaned))
        if path.exists() and path.is_dir():
            raise CLIError(f"Session path is a directory: {path}")
        return path
    if (
        cleaned in (".", "..")
        or ".." in cleaned
        or not _SESSION_NAME_RE.fullmatch(cleaned)
    ):
        raise CLIError(
            f"Invalid session name: '{cleaned}'. "
            "Use letters, digits, '.', '_', or '-', or pass an explicit file path."
        )
    base_dir = _sessions_dir()
    candidate = base_dir / f"{cleaned}.json"
    if candidate.resolve().parent != base_dir.resolve():
        raise CLIError(f"Session name escapes sessions directory: '{cleaned}'.")
    return candidate


def _save_session_file(
    path: Path,
    *,
    model_id: str,
    system_prompt: str | None,
    sampling: _SamplingSettings,
    thinking: str,
    format_label: str,
    response_format: dict[str, object] | None,
    keep_alive: str | None,
    messages: list[dict[str, object]],
) -> Path:
    payload: dict[str, object] = {
        "version": _SESSION_SCHEMA_VERSION,
        "saved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": model_id,
        "system_prompt": system_prompt,
        "sampling": sampling.to_dict(),
        "thinking": thinking,
        "format": {
            "label": format_label,
            "response_format": response_format,
        },
        "keep_alive": keep_alive,
        "messages": messages,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CLIError(
            f"Failed to create session directory '{path.parent}': {exc}"
        ) from exc

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        raise CLIError(f"Failed to save session to '{path}': {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
    return path


def _load_session_file(spec: str) -> _LoadedSession:
    path = _resolve_session_path(spec)
    if not path.exists():
        raise CLIError(f"Session file not found: {path}")
    if not path.is_file():
        raise CLIError(f"Session path is not a file: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CLIError(f"Failed to read session '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise CLIError(f"Invalid session file '{path}': expected a JSON object.")

    version = data.get("version")
    if version != _SESSION_SCHEMA_VERSION:
        raise CLIError(
            f"Unsupported session version {version!r} in '{path}' "
            f"(expected {_SESSION_SCHEMA_VERSION})."
        )

    raw_model_id = data.get("model_id")
    if not isinstance(raw_model_id, str) or not raw_model_id.strip():
        raise CLIError(f"Invalid session file '{path}': missing 'model_id'.")
    model_id = raw_model_id.strip()

    raw_system = data.get("system_prompt")
    if raw_system is not None and not isinstance(raw_system, str):
        raise CLIError(
            f"Invalid session file '{path}': 'system_prompt' must be a string or null."
        )
    system_prompt = raw_system if raw_system else None

    raw_thinking = data.get("thinking", "auto")
    if not isinstance(raw_thinking, str) or raw_thinking not in _THINKING_MODES:
        raise CLIError(
            f"Invalid session file '{path}': unsupported 'thinking' mode {raw_thinking!r}."
        )
    thinking = raw_thinking

    raw_keep_alive = data.get("keep_alive")
    keep_alive: str | None = None
    if raw_keep_alive is not None:
        try:
            parse_keep_alive(raw_keep_alive, field_name="keep_alive")
        except ValueError as exc:
            raise CLIError(f"Invalid session file '{path}': {exc}") from exc
        keep_alive = (
            raw_keep_alive.strip()
            if isinstance(raw_keep_alive, str)
            else str(raw_keep_alive)
        )

    raw_format = data.get("format")
    format_label = "text"
    response_format: dict[str, object] | None = None
    if isinstance(raw_format, dict):
        lbl = raw_format.get("label")
        rf = raw_format.get("response_format")
        if isinstance(lbl, str) and lbl:
            format_label = lbl
        if rf is not None:
            if not isinstance(rf, dict):
                raise CLIError(
                    f"Invalid session file '{path}': invalid 'format.response_format'."
                )
            response_format = dict(rf)
    elif isinstance(raw_format, str):
        if raw_format == "json":
            format_label = "json"
            response_format = {"type": "json_object"}
        elif raw_format == "text":
            format_label = "text"
            response_format = None
        else:
            raise CLIError(
                f"Invalid session file '{path}': unsupported format {raw_format!r}."
            )
    elif raw_format is not None:
        raise CLIError(f"Invalid session file '{path}': invalid 'format' metadata.")

    raw_sampling = data.get("sampling")
    if raw_sampling is None:
        raw_sampling = {}
    if not isinstance(raw_sampling, dict):
        raise CLIError(f"Invalid session file '{path}': 'sampling' must be an object.")

    sampling = _SamplingSettings()
    try:
        if raw_sampling.get("temperature") is not None:
            sampling.temperature = _validate_temperature(raw_sampling["temperature"])
        if raw_sampling.get("max_tokens") is not None:
            sampling.max_tokens = _validate_max_tokens(raw_sampling["max_tokens"])
        if raw_sampling.get("top_p") is not None:
            sampling.top_p = _validate_top_p(raw_sampling["top_p"])
        if raw_sampling.get("top_k") is not None:
            sampling.top_k = _validate_top_k(raw_sampling["top_k"])
        if raw_sampling.get("min_p") is not None:
            sampling.min_p = _validate_min_p(raw_sampling["min_p"])
        if raw_sampling.get("repetition_penalty") is not None:
            sampling.repetition_penalty = _validate_repetition_penalty(
                raw_sampling["repetition_penalty"]
            )
        if raw_sampling.get("presence_penalty") is not None:
            sampling.presence_penalty = _validate_penalty(
                raw_sampling["presence_penalty"], "presence_penalty"
            )
        if raw_sampling.get("frequency_penalty") is not None:
            sampling.frequency_penalty = _validate_penalty(
                raw_sampling["frequency_penalty"], "frequency_penalty"
            )
        if raw_sampling.get("seed") is not None:
            sampling.seed = _validate_seed(raw_sampling["seed"])
        if raw_sampling.get("stop") is not None:
            sampling.stop = _validate_stop_list(raw_sampling["stop"])
    except ValueError as exc:
        raise CLIError(f"Invalid session file '{path}': {exc}") from exc

    raw_messages = data.get("messages")
    if not isinstance(raw_messages, list):
        raise CLIError(f"Invalid session file '{path}': 'messages' must be a list.")
    messages: list[dict[str, object]] = []
    for idx, msg in enumerate(raw_messages):
        if (
            not isinstance(msg, dict)
            or not isinstance(msg.get("role"), str)
            or "content" not in msg
        ):
            raise CLIError(
                f"Invalid session file '{path}': message #{idx + 1} must have 'role' and 'content'."
            )
        messages.append(dict(msg))

    if system_prompt is not None:
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = system_prompt
        else:
            messages.insert(0, {"role": "system", "content": system_prompt})
    elif messages and messages[0].get("role") == "system":
        first_content = messages[0].get("content")
        if isinstance(first_content, str) and first_content:
            system_prompt = first_content

    return _LoadedSession(
        path=path,
        model_id=model_id,
        system_prompt=system_prompt,
        sampling=sampling,
        thinking=thinking,
        format_label=format_label,
        response_format=response_format,
        keep_alive=keep_alive,
        messages=messages,
    )


def _list_sessions() -> list[dict[str, object]]:
    base_dir = _sessions_dir()
    if not base_dir.is_dir():
        return []
    files = sorted(
        (p for p in base_dir.glob("*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    entries: list[dict[str, object]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            entries.append(
                {
                    "name": path.stem,
                    "model_id": "(invalid)",
                    "messages": 0,
                    "saved_at": "",
                }
            )
            continue
        if not isinstance(data, dict):
            entries.append(
                {
                    "name": path.stem,
                    "model_id": "(invalid)",
                    "messages": 0,
                    "saved_at": "",
                }
            )
            continue
        raw_msgs = data.get("messages")
        msg_count = (
            sum(
                1 for m in raw_msgs if isinstance(m, dict) and m.get("role") != "system"
            )
            if isinstance(raw_msgs, list)
            else 0
        )
        entries.append(
            {
                "name": path.stem,
                "model_id": str(data.get("model_id") or "(unknown)"),
                "messages": msg_count,
                "saved_at": str(data.get("saved_at") or ""),
            }
        )
    return entries


def _fetch_chat_models(client: CLIModelClient) -> list[dict]:
    _, data = client.request_json("GET", "/admin/api/models")
    models = data.get("models", [])
    if not isinstance(models, list):
        return []
    result: list[dict] = []
    for m in models:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"]:
            continue
        model_type = m.get("model_type")
        if isinstance(model_type, str) and model_type.lower() in _NON_CHAT_MODEL_TYPES:
            continue
        result.append(m)
    return result


def _select_run_model_curses(
    ordered: list[dict], *, title: str, current_model_id: str | None = None
) -> dict | None:
    import curses
    import locale

    locale.setlocale(locale.LC_ALL, "")
    initial_idx = 0
    if current_model_id:
        for i, m in enumerate(ordered):
            if m.get("id") == current_model_id:
                initial_idx = i
                break

    chosen: list[dict] = []

    def _picker(stdscr) -> None:
        curses.curs_set(0)
        stdscr.keypad(True)
        idx = initial_idx
        scroll = 0
        hint = "↑↓ navigate   PgUp/PgDn page   Enter select   q cancel"
        while True:
            max_y, max_x = stdscr.getmaxyx()
            items_top = 2
            items_bottom = max(items_top + 1, max_y - 1)
            visible_count = items_bottom - items_top

            if idx < scroll:
                scroll = idx
            elif idx >= scroll + visible_count:
                scroll = idx - visible_count + 1
            max_scroll = max(0, len(ordered) - visible_count)
            scroll = max(0, min(scroll, max_scroll))
            visible_end = min(len(ordered), scroll + visible_count)

            stdscr.erase()
            try:
                stdscr.addstr(0, 1, title[: max(0, max_x - 2)], curses.A_BOLD)
                for row_offset, i in enumerate(range(scroll, visible_end)):
                    m = ordered[i]
                    bullet = "●" if m.get("loaded", False) else "○"
                    ctx = m.get("max_context_window") or m.get("model_context_length")
                    ctx_str = (
                        f"  {ctx // 1000}k" if isinstance(ctx, int) and ctx else ""
                    )
                    cur_str = (
                        "  (current)"
                        if current_model_id and m["id"] == current_model_id
                        else ""
                    )
                    line = f"  {bullet}  {m['id']}{ctx_str}{cur_str}"[
                        : max(0, max_x - 4)
                    ]
                    attr = curses.A_REVERSE if i == idx else curses.A_NORMAL
                    stdscr.addstr(items_top + row_offset, 1, line, attr)
                if scroll > 0:
                    stdscr.addstr(items_top, max_x - 2, "▲", curses.A_DIM)
                if visible_end < len(ordered):
                    stdscr.addstr(items_bottom - 1, max_x - 2, "▼", curses.A_DIM)
                stdscr.addstr(max_y - 1, 1, hint[: max(0, max_x - 2)], curses.A_DIM)
            except curses.error:
                pass
            stdscr.refresh()

            key = stdscr.getch()
            if key in (curses.KEY_UP, ord("k")):
                idx = (idx - 1) % len(ordered)
            elif key in (curses.KEY_DOWN, ord("j")):
                idx = (idx + 1) % len(ordered)
            elif key == curses.KEY_PPAGE:
                idx = max(0, idx - max(1, visible_count - 1))
            elif key == curses.KEY_NPAGE:
                idx = min(len(ordered) - 1, idx + max(1, visible_count - 1))
            elif key == curses.KEY_HOME:
                idx = 0
            elif key == curses.KEY_END:
                idx = len(ordered) - 1
            elif key in (curses.KEY_ENTER, 10, 13):
                chosen.append(ordered[idx])
                return
            elif key in (ord("q"), 27):
                return
            elif key == curses.KEY_RESIZE:
                continue

    curses.wrapper(_picker)
    return chosen[0] if chosen else None


def _select_model_interactive(
    models: list[dict],
    *,
    title: str = "oMLX > Run",
    current_model_id: str | None = None,
) -> dict | None:
    if not models:
        return None
    loaded = [m for m in models if m.get("loaded", False)]
    unloaded = [m for m in models if not m.get("loaded", False)]
    ordered = loaded + unloaded

    if sys.stdout.isatty() and sys.stdin.isatty():
        try:
            return _select_run_model_curses(
                ordered, title=title, current_model_id=current_model_id
            )
        except Exception:
            pass

    print("Available models:")
    for i, m in enumerate(ordered, 1):
        bullet = "●" if m.get("loaded", False) else "○"
        ctx = m.get("max_context_window") or m.get("model_context_length")
        ctx_str = f"  [{ctx:,} ctx]" if isinstance(ctx, int) and ctx else ""
        cur_str = (
            "  (current)" if current_model_id and m["id"] == current_model_id else ""
        )
        print(f"  {i}. {bullet} {m['id']}{ctx_str}{cur_str}")
    while True:
        try:
            choice = input("Select model number (or 'q' to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice.lower() in ("q", "quit"):
            return None
        try:
            idx = int(choice) - 1
        except ValueError:
            print(f"Please enter 1-{len(ordered)} or 'q'")
            continue
        if 0 <= idx < len(ordered):
            return ordered[idx]
        print(f"Please enter 1-{len(ordered)} or 'q'")


def _run_impl(args, *, poll_interval: float = 0.5) -> int:
    cli_sampling = _SamplingSettings()
    try:
        raw_temperature = getattr(args, "temperature", None)
        if raw_temperature is not None:
            cli_sampling.temperature = _validate_temperature(raw_temperature)
    except ValueError as exc:
        raise CLIError(f"--temperature: {exc}") from exc

    raw_max_tokens = getattr(args, "max_tokens", None)
    if raw_max_tokens is not None:
        try:
            cli_sampling.max_tokens = _validate_max_tokens(raw_max_tokens)
        except ValueError as exc:
            raise CLIError("--max-tokens must be a positive integer.") from exc

    for attr, flag, validator in (
        ("top_p", "--top-p", _validate_top_p),
        ("top_k", "--top-k", _validate_top_k),
        ("min_p", "--min-p", _validate_min_p),
        ("repetition_penalty", "--repetition-penalty", _validate_repetition_penalty),
        ("seed", "--seed", _validate_seed),
    ):
        raw_val = getattr(args, attr, None)
        if raw_val is not None:
            try:
                setattr(cli_sampling, attr, validator(raw_val))
            except ValueError as exc:
                raise CLIError(f"{flag}: {exc}") from exc

    for attr, flag in (
        ("presence_penalty", "--presence-penalty"),
        ("frequency_penalty", "--frequency-penalty"),
    ):
        raw_val = getattr(args, attr, None)
        if raw_val is not None:
            try:
                setattr(cli_sampling, attr, _validate_penalty(raw_val, attr))
            except ValueError as exc:
                raise CLIError(f"{flag}: {exc}") from exc

    raw_stop = getattr(args, "stop", None)
    if raw_stop is not None:
        try:
            cli_sampling.stop = _validate_stop_list(raw_stop)
        except ValueError as exc:
            raise CLIError(f"--stop: {exc}") from exc

    format_arg = getattr(args, "format", None)
    schema_arg = getattr(args, "schema", None)
    response_format, format_label = _resolve_response_format(format_arg, schema_arg)

    cli_attachments: list[_Attachment] = []
    for image_path in getattr(args, "image", None) or []:
        cli_attachments.append(_load_image_attachment(image_path))
    for file_path in getattr(args, "file", None) or []:
        cli_attachments.append(_load_file_attachment(file_path))

    prompt_arg = getattr(args, "prompt", None)
    inline_one_shot_attachments: list[_Attachment] = []
    cleaned_prompt_arg = prompt_arg
    if prompt_arg is not None:
        cleaned_prompt_arg, detected_paths = _extract_inline_image_paths(prompt_arg)
        for detected_path in detected_paths:
            inline_one_shot_attachments.append(_load_image_attachment(detected_path))

    raw_keep_alive = getattr(args, "keep_alive", None)
    keep_alive: str | None = None
    if raw_keep_alive is not None:
        try:
            parse_keep_alive(raw_keep_alive, field_name="--keep-alive")
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
        keep_alive = (
            raw_keep_alive.strip()
            if isinstance(raw_keep_alive, str)
            else str(raw_keep_alive)
        )

    resume_spec = getattr(args, "resume", None)
    resumed_session: _LoadedSession | None = None
    if resume_spec:
        resumed_session = _load_session_file(resume_spec)

    requested_model_id: str | None = getattr(args, "model_id", None)
    if not requested_model_id and resumed_session is not None:
        requested_model_id = resumed_session.model_id

    if not requested_model_id and (
        prompt_arg is not None or not sys.stdin.isatty() or not sys.stdout.isatty()
    ):
        raise CLIError(
            "Model ID is required in non-interactive mode. "
            "Usage: omlx run <model_id> [prompt]"
        )

    client = CLIModelClient.from_args(args)
    client.check_health()

    source = getattr(args, "source", "hf") or "hf"
    token = getattr(args, "token", "") or ""
    no_pull = bool(getattr(args, "no_pull", False))
    flag_quant = getattr(args, "quant", None)
    requested_files = getattr(args, "files", None)
    no_mmproj = bool(getattr(args, "no_mmproj", False))

    if requested_model_id:
        matched_model, rc = _ensure_model_available(
            client,
            requested_model_id,
            source=source,
            token=token,
            no_pull=no_pull,
            poll_interval=poll_interval,
            flag_quant=flag_quant,
            requested_files=requested_files,
            no_mmproj=no_mmproj,
        )
        if rc != 0 or matched_model is None:
            return rc
    else:
        available_models = _fetch_chat_models(client)
        if not available_models:
            raise CLIError(
                "No local models available. Pull a model first with `omlx pull <repo_id>`."
            )
        selected_model = _select_model_interactive(available_models, title="oMLX > Run")
        if selected_model is None:
            print("No model selected.")
            return 130
        matched_model = selected_model

    model_id = str(matched_model["id"])
    show_loading = bool(matched_model.get("is_loading")) or not bool(
        matched_model.get("loaded", False)
    )
    system_prompt = getattr(args, "system", None)
    thinking = getattr(args, "thinking", "auto") or "auto"
    verbose = bool(getattr(args, "verbose", False))
    sampling = _SamplingSettings(
        temperature=cli_sampling.temperature,
        max_tokens=cli_sampling.max_tokens,
        top_p=cli_sampling.top_p,
        top_k=cli_sampling.top_k,
        min_p=cli_sampling.min_p,
        repetition_penalty=cli_sampling.repetition_penalty,
        presence_penalty=cli_sampling.presence_penalty,
        frequency_penalty=cli_sampling.frequency_penalty,
        seed=cli_sampling.seed,
        stop=list(cli_sampling.stop) if cli_sampling.stop is not None else None,
    )

    current_session_path: Path | None = None
    initial_messages: list[dict[str, object]] | None = None
    if resumed_session is not None:
        current_session_path = resumed_session.path
        initial_messages = [dict(m) for m in resumed_session.messages]
        if system_prompt is None:
            system_prompt = resumed_session.system_prompt
        else:
            if initial_messages and initial_messages[0].get("role") == "system":
                initial_messages[0]["content"] = system_prompt
            else:
                initial_messages.insert(0, {"role": "system", "content": system_prompt})
        if thinking == "auto" and resumed_session.thinking != "auto":
            thinking = resumed_session.thinking
        if keep_alive is None:
            keep_alive = resumed_session.keep_alive
        if format_arg is None and schema_arg is None:
            format_label = resumed_session.format_label
            response_format = (
                dict(resumed_session.response_format)
                if resumed_session.response_format is not None
                else None
            )
        for field_name in (
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ):
            if getattr(sampling, field_name) is None:
                setattr(
                    sampling, field_name, getattr(resumed_session.sampling, field_name)
                )
        if sampling.stop is None and resumed_session.sampling.stop is not None:
            sampling.stop = list(resumed_session.sampling.stop)

    def _stream_turn(turn_messages: list[dict[str, object]]) -> str:
        return client.stream_chat(
            model_id,
            turn_messages,
            thinking=thinking,
            temperature=sampling.temperature,
            max_tokens=sampling.max_tokens,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            repetition_penalty=sampling.repetition_penalty,
            presence_penalty=sampling.presence_penalty,
            frequency_penalty=sampling.frequency_penalty,
            seed=sampling.seed,
            stop=sampling.stop,
            keep_alive=keep_alive,
            verbose=verbose,
            response_format=response_format,
            show_loading=show_loading,
        )

    stdin_text = ""
    if not sys.stdin.isatty():
        stdin_text = sys.stdin.read().strip()

    if prompt_arg is not None or stdin_text:
        for attachment in inline_one_shot_attachments:
            _confirm_attachment(attachment)
        if cleaned_prompt_arg and stdin_text:
            user_content = f"{cleaned_prompt_arg}\n\n{stdin_text}"
        elif cleaned_prompt_arg is not None and cleaned_prompt_arg != "":
            user_content = cleaned_prompt_arg
        else:
            user_content = stdin_text
        one_shot_attachments = [*cli_attachments, *inline_one_shot_attachments]
        messages: list[dict[str, object]] = (
            list(initial_messages)
            if initial_messages is not None
            else (
                [{"role": "system", "content": system_prompt}] if system_prompt else []
            )
        )
        messages.append(_build_user_message(user_content, one_shot_attachments))
        _stream_turn(messages)
        return 0

    def _base_messages() -> list[dict[str, object]]:
        return [{"role": "system", "content": system_prompt}] if system_prompt else []

    messages = (
        list(initial_messages) if initial_messages is not None else _base_messages()
    )
    pending_attachments: list[_Attachment] = list(cli_attachments)
    for attachment in pending_attachments:
        _confirm_attachment(attachment)
    if resumed_session is not None:
        non_sys_count = sum(1 for m in messages if m.get("role") != "system")
        print(
            f"Resumed session from {resumed_session.path} "
            f"({non_sys_count} messages, model: {model_id})."
        )
    print(f"Interactive chat with {model_id}. Type /help for commands, /exit to quit.")

    with _repl_history():
        while True:
            try:
                user_input = _read_repl_input()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0

            if not user_input:
                continue
            if user_input.startswith("//"):
                user_input = user_input[1:]
            else:
                if user_input in ("/exit", "/quit", "/bye"):
                    return 0
                if user_input == "/clear":
                    messages = _base_messages()
                    print("Conversation cleared.")
                    continue
                if user_input == "/help":
                    print(_REPL_HELP_TEXT)
                    continue
                if user_input == "/show":
                    print(f"model:       {model_id}")
                    print(f"system:      {system_prompt or '(none)'}")
                    print(
                        f"temperature: {sampling.temperature if sampling.temperature is not None else '(default)'}"
                    )
                    print(f"thinking:    {thinking}")
                    print(
                        f"keep_alive:  {keep_alive if keep_alive is not None else '(default)'}"
                    )
                    print(
                        f"max_tokens:  {sampling.max_tokens if sampling.max_tokens is not None else '(default)'}"
                    )
                    print(
                        f"top_p:       {sampling.top_p if sampling.top_p is not None else '(default)'}"
                    )
                    print(
                        f"top_k:       {sampling.top_k if sampling.top_k is not None else '(default)'}"
                    )
                    print(
                        f"min_p:       {sampling.min_p if sampling.min_p is not None else '(default)'}"
                    )
                    print(
                        "repetition_penalty: "
                        f"{sampling.repetition_penalty if sampling.repetition_penalty is not None else '(default)'}"
                    )
                    print(
                        "presence_penalty:   "
                        f"{sampling.presence_penalty if sampling.presence_penalty is not None else '(default)'}"
                    )
                    print(
                        "frequency_penalty:  "
                        f"{sampling.frequency_penalty if sampling.frequency_penalty is not None else '(default)'}"
                    )
                    print(
                        f"seed:        {sampling.seed if sampling.seed is not None else '(default)'}"
                    )
                    stop_label = (
                        json.dumps(sampling.stop) if sampling.stop else "(default)"
                    )
                    print(f"stop:        {stop_label}")
                    print(f"format:      {format_label}")
                    attachments_label = (
                        ", ".join(a.display_name for a in pending_attachments)
                        if pending_attachments
                        else "(none)"
                    )
                    print(f"attachments: {attachments_label}")
                    print(f"verbose:     {'on' if verbose else 'off'}")
                    continue
                if user_input == "/sessions":
                    sessions = _list_sessions()
                    if not sessions:
                        print("No saved sessions.")
                    else:
                        print("Saved sessions:")
                        for entry in sessions:
                            saved_suffix = (
                                f"  [{entry['saved_at']}]" if entry["saved_at"] else ""
                            )
                            print(
                                f"  {entry['name']}  ({entry['model_id']}, "
                                f"{entry['messages']} msgs){saved_suffix}"
                            )
                    continue
                if user_input == "/save" or user_input.startswith("/save "):
                    save_arg = user_input[5:].strip()
                    try:
                        if save_arg:
                            target_path = _resolve_session_path(save_arg)
                        elif current_session_path is not None:
                            target_path = current_session_path
                        else:
                            default_name = datetime.now(UTC).strftime(
                                "session-%Y%m%d-%H%M%S"
                            )
                            target_path = _resolve_session_path(default_name)
                        saved_path = _save_session_file(
                            target_path,
                            model_id=model_id,
                            system_prompt=system_prompt,
                            sampling=sampling,
                            thinking=thinking,
                            format_label=format_label,
                            response_format=response_format,
                            keep_alive=keep_alive,
                            messages=messages,
                        )
                    except CLIError as exc:
                        print(f"Error: {exc.message}", file=sys.stderr)
                        continue
                    current_session_path = saved_path
                    print(f"Session saved to {saved_path}")
                    continue
                if user_input == "/load" or user_input.startswith("/load "):
                    load_arg = user_input[5:].strip()
                    if not load_arg:
                        print("Usage: /load <name|path>")
                        continue
                    try:
                        loaded_session = _load_session_file(load_arg)
                        target_model, load_rc = _ensure_model_available(
                            client,
                            loaded_session.model_id,
                            source=source,
                            token=token,
                            no_pull=no_pull,
                            poll_interval=poll_interval,
                            flag_quant=flag_quant,
                            requested_files=requested_files,
                            no_mmproj=no_mmproj,
                        )
                    except CLIError as exc:
                        print(f"Error: {exc.message}", file=sys.stderr)
                        continue
                    if load_rc != 0 or target_model is None:
                        continue
                    model_id = str(target_model["id"])
                    show_loading = bool(target_model.get("is_loading")) or not bool(
                        target_model.get("loaded", False)
                    )
                    system_prompt = loaded_session.system_prompt
                    sampling = loaded_session.sampling
                    thinking = loaded_session.thinking
                    format_label = loaded_session.format_label
                    response_format = loaded_session.response_format
                    keep_alive = loaded_session.keep_alive
                    messages = [dict(m) for m in loaded_session.messages]
                    pending_attachments.clear()
                    current_session_path = loaded_session.path
                    non_sys_count = sum(
                        1 for m in messages if m.get("role") != "system"
                    )
                    print(
                        f"Loaded session from {loaded_session.path} "
                        f"({non_sys_count} messages, model: {model_id})."
                    )
                    continue
                if user_input == "/model" or user_input.startswith("/model "):
                    model_arg = user_input[6:].strip()
                    if model_arg:
                        try:
                            target_model, switch_rc = _ensure_model_available(
                                client,
                                model_arg,
                                source=source,
                                token=token,
                                no_pull=no_pull,
                                poll_interval=poll_interval,
                                flag_quant=flag_quant,
                                requested_files=requested_files,
                                no_mmproj=no_mmproj,
                            )
                        except CLIError as exc:
                            print(f"Error: {exc.message}", file=sys.stderr)
                            continue
                        if switch_rc != 0 or target_model is None:
                            continue
                    else:
                        if not sys.stdin.isatty() or not sys.stdout.isatty():
                            print("Usage: /model <model_id>")
                            continue
                        try:
                            available_models = _fetch_chat_models(client)
                        except CLIError as exc:
                            print(f"Error: {exc.message}", file=sys.stderr)
                            continue
                        if not available_models:
                            print("No local models available.", file=sys.stderr)
                            continue
                        target_model = _select_model_interactive(
                            available_models,
                            title="oMLX > Switch Model",
                            current_model_id=model_id,
                        )
                        if target_model is None:
                            print("Model switch cancelled.")
                            continue
                    model_id = str(target_model["id"])
                    show_loading = bool(target_model.get("is_loading")) or not bool(
                        target_model.get("loaded", False)
                    )
                    print(f"Switched model to {model_id}.")
                    continue
                if user_input == "/attach" or user_input.startswith("/attach "):
                    attach_arg = user_input[7:].strip()
                    if not attach_arg:
                        print("Usage: /attach <path> | /attach list | /attach clear")
                        continue
                    if attach_arg.lower() == "list":
                        if not pending_attachments:
                            print("No pending attachments.")
                        else:
                            for idx, item in enumerate(pending_attachments, start=1):
                                print(f"{idx}. {item.display_name} ({item.kind})")
                        continue
                    if attach_arg.lower() == "clear":
                        pending_attachments.clear()
                        print("Pending attachments cleared.")
                        continue
                    try:
                        attached = _load_any_attachment(attach_arg)
                    except CLIError as exc:
                        print(f"Error: {exc.message}", file=sys.stderr)
                        continue
                    pending_attachments.append(attached)
                    _confirm_attachment(attached)
                    continue
                if user_input == "/set" or user_input.startswith("/set "):
                    rest = user_input[4:].strip()
                    option, _, value = rest.partition(" ")
                    option = option.lower().replace("-", "_")
                    value = value.strip()
                    if option == "verbose":
                        val_parts = value.split()
                        if len(val_parts) == 0:
                            verbose = not verbose
                        elif len(val_parts) == 1 and val_parts[0].lower() in (
                            "on",
                            "true",
                            "1",
                        ):
                            verbose = True
                        elif len(val_parts) == 1 and val_parts[0].lower() in (
                            "off",
                            "false",
                            "0",
                        ):
                            verbose = False
                        else:
                            print(
                                f"Unknown /set option: {user_input}. Type /help for available commands."
                            )
                            continue
                        print(
                            "Verbose stats enabled."
                            if verbose
                            else "Verbose stats disabled."
                        )
                    elif option == "system":
                        if not value:
                            system_prompt = None
                            if messages and messages[0].get("role") == "system":
                                messages.pop(0)
                            print("System prompt cleared.")
                        else:
                            system_prompt = value
                            if messages and messages[0].get("role") == "system":
                                messages[0]["content"] = system_prompt
                            else:
                                messages.insert(
                                    0, {"role": "system", "content": system_prompt}
                                )
                            print("System prompt updated.")
                    elif option == "temperature":
                        if not value:
                            print("Usage: /set temperature <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.temperature = None
                            print("Temperature reset to default.")
                        else:
                            try:
                                sampling.temperature = _validate_temperature(value)
                            except ValueError:
                                print(
                                    f"Invalid temperature: {value}. Provide a non-negative number or 'default'."
                                )
                                continue
                            print(f"Temperature set to {sampling.temperature}.")
                    elif option == "max_tokens":
                        if not value:
                            print("Usage: /set max_tokens <int|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.max_tokens = None
                            print("Max tokens reset to default.")
                        else:
                            try:
                                sampling.max_tokens = _validate_max_tokens(value)
                            except ValueError:
                                print(
                                    f"Invalid max_tokens: {value}. Provide a positive integer or 'default'."
                                )
                                continue
                            print(f"Max tokens set to {sampling.max_tokens}.")
                    elif option == "top_p":
                        if not value:
                            print("Usage: /set top_p <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.top_p = None
                            print("top_p reset to default.")
                        else:
                            try:
                                sampling.top_p = _validate_top_p(value)
                            except ValueError as exc:
                                print(f"Invalid top_p: {value}. {exc}")
                                continue
                            print(f"top_p set to {sampling.top_p}.")
                    elif option == "top_k":
                        if not value:
                            print("Usage: /set top_k <int|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.top_k = None
                            print("top_k reset to default.")
                        else:
                            try:
                                sampling.top_k = _validate_top_k(value)
                            except ValueError as exc:
                                print(f"Invalid top_k: {value}. {exc}")
                                continue
                            print(f"top_k set to {sampling.top_k}.")
                    elif option == "min_p":
                        if not value:
                            print("Usage: /set min_p <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.min_p = None
                            print("min_p reset to default.")
                        else:
                            try:
                                sampling.min_p = _validate_min_p(value)
                            except ValueError as exc:
                                print(f"Invalid min_p: {value}. {exc}")
                                continue
                            print(f"min_p set to {sampling.min_p}.")
                    elif option == "repetition_penalty":
                        if not value:
                            print("Usage: /set repetition_penalty <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.repetition_penalty = None
                            print("repetition_penalty reset to default.")
                        else:
                            try:
                                sampling.repetition_penalty = (
                                    _validate_repetition_penalty(value)
                                )
                            except ValueError as exc:
                                print(f"Invalid repetition_penalty: {value}. {exc}")
                                continue
                            print(
                                f"repetition_penalty set to {sampling.repetition_penalty}."
                            )
                    elif option == "presence_penalty":
                        if not value:
                            print("Usage: /set presence_penalty <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.presence_penalty = None
                            print("presence_penalty reset to default.")
                        else:
                            try:
                                sampling.presence_penalty = _validate_penalty(
                                    value, "presence_penalty"
                                )
                            except ValueError as exc:
                                print(f"Invalid presence_penalty: {value}. {exc}")
                                continue
                            print(
                                f"presence_penalty set to {sampling.presence_penalty}."
                            )
                    elif option == "frequency_penalty":
                        if not value:
                            print("Usage: /set frequency_penalty <float|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.frequency_penalty = None
                            print("frequency_penalty reset to default.")
                        else:
                            try:
                                sampling.frequency_penalty = _validate_penalty(
                                    value, "frequency_penalty"
                                )
                            except ValueError as exc:
                                print(f"Invalid frequency_penalty: {value}. {exc}")
                                continue
                            print(
                                f"frequency_penalty set to {sampling.frequency_penalty}."
                            )
                    elif option == "seed":
                        if not value:
                            print("Usage: /set seed <int|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.seed = None
                            print("seed reset to default.")
                        else:
                            try:
                                sampling.seed = _validate_seed(value)
                            except ValueError:
                                print(
                                    f"Invalid seed: {value}. Provide an integer or 'default'."
                                )
                                continue
                            print(f"seed set to {sampling.seed}.")
                    elif option == "stop":
                        if not value:
                            print("Usage: /set stop <seq...|default>")
                        elif value.lower() in ("default", "none"):
                            sampling.stop = None
                            print("stop reset to default.")
                        else:
                            try:
                                sampling.stop = _parse_stop_input(value)
                            except ValueError as exc:
                                print(f"Invalid stop: {exc}")
                                continue
                            print(f"stop set to {json.dumps(sampling.stop)}.")
                    elif option == "thinking":
                        mode = value.lower()
                        if mode in _THINKING_MODES:
                            thinking = mode
                            print(f"Thinking mode set to {thinking}.")
                        else:
                            print(
                                f"Invalid thinking mode: {value or '(missing)'}. "
                                f"Choose from: {', '.join(_THINKING_MODES)}."
                            )
                    elif option in ("keep_alive", "keepalive"):
                        if not value:
                            print("Usage: /set keep_alive <duration|default>")
                        elif value.lower() in ("default", "none"):
                            keep_alive = None
                            print("Keep-alive reset to default.")
                        else:
                            try:
                                parse_keep_alive(value, field_name="keep_alive")
                            except ValueError as exc:
                                print(f"Invalid keep_alive: {exc}")
                                continue
                            keep_alive = value
                            print(f"Keep-alive set to {keep_alive}.")
                    elif option == "format":
                        if not value:
                            print("Usage: /set format <text|json|schema-path>")
                        elif value.lower() == "text":
                            response_format = None
                            format_label = "text"
                            print("Output format set to text.")
                        elif value.lower() == "json":
                            response_format = {"type": "json_object"}
                            format_label = "json"
                            print("Output format set to json.")
                        else:
                            try:
                                response_format, format_label = _parse_schema_spec(
                                    value
                                )
                            except CLIError as exc:
                                print(f"Error: {exc.message}", file=sys.stderr)
                                continue
                            print(f"Output format set to {format_label}.")
                    else:
                        print(
                            f"Unknown /set option: {user_input}. Type /help for available commands."
                        )
                    continue
                if user_input.startswith("/"):
                    cmd = user_input.split(None, 1)[0]
                    print(
                        f"Unknown command: {cmd}. Type /help for available commands, "
                        "or prefix with // to send a literal slash."
                    )
                    continue

            cleaned_input, detected_paths = _extract_inline_image_paths(user_input)
            inline_attachments: list[_Attachment] = []
            try:
                for detected_path in detected_paths:
                    inline_attachments.append(_load_image_attachment(detected_path))
            except CLIError as exc:
                print(f"Error: {exc.message}", file=sys.stderr)
                continue
            for attachment in inline_attachments:
                _confirm_attachment(attachment)

            turn_attachments = [*pending_attachments, *inline_attachments]
            saved_pending = list(pending_attachments)
            pending_attachments.clear()
            messages.append(_build_user_message(cleaned_input, turn_attachments))
            try:
                assistant_reply = _stream_turn(messages)
            except KeyboardInterrupt:
                print()
                messages.pop()
                pending_attachments = saved_pending
                continue
            except CLIError as exc:
                print(f"Error: {exc.message}", file=sys.stderr)
                messages.pop()
                pending_attachments = saved_pending
                continue

            show_loading = False
            messages.append({"role": "assistant", "content": assistant_reply})


def run_command(args, *, poll_interval: float = 0.5) -> int:
    """Run one-shot or interactive streaming chat against a model."""
    return _run_with_error_handling(
        lambda a: _run_impl(a, poll_interval=poll_interval), args
    )


def _search_impl(args) -> int:
    query = (args.query or "").strip()
    if not query:
        raise CLIError("Search query cannot be empty.")
    limit = getattr(args, "limit", 20)
    if not isinstance(limit, int) or limit <= 0:
        raise CLIError("--limit must be a positive integer.")

    source = getattr(args, "source", "hf") or "hf"
    model_format = getattr(args, "format", "mlx") or "mlx"
    sort = getattr(args, "sort", "trending") or "trending"

    client = CLIModelClient.from_args(args)
    client.check_health()
    data = _search_hub(
        client,
        query,
        source=source,
        model_format=model_format,
        sort=sort,
        limit=limit,
    )
    ceiling = _fetch_memory_ceiling(client)

    raw_models = data.get("models", [])
    annotated: list[dict] = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        entry["memory_fit"] = _memory_fit_label(entry.get("size"), ceiling)
        annotated.append(entry)

    if getattr(args, "json", False):
        payload = dict(data)
        payload["models"] = annotated
        payload["memory_ceiling_bytes"] = ceiling
        print(json.dumps(payload, indent=2))
        return 0

    if not annotated:
        print(f"No models found matching '{query}'.")
        return 0

    rows = [
        [
            str(m.get("repo_id") or m.get("name") or ""),
            _infer_search_format(m, model_format),
            m.get("params_formatted") or _format_params(m.get("params")),
            m.get("size_formatted")
            or (
                format_bytes(
                    m["size"], max_unit="PB", space=False, unit_decimals={"B": 2}
                )
                if _is_non_negative_number(m.get("size")) and m["size"] > 0
                else "-"
            ),
            m["memory_fit"],
        ]
        for m in annotated
    ]
    print(
        tabulate(
            rows,
            headers=["ID", "FORMAT", "PARAMS", "SIZE", "FIT"],
            tablefmt="plain",
        )
    )
    return 0


def search_command(args) -> int:
    """Search models on HuggingFace or ModelScope with memory-fit previews."""
    return _run_with_error_handling(_search_impl, args)


_HF_RECOMMENDED_SECTIONS = (
    ("best", "Best fit"),
    ("bigger", "Bigger"),
    ("precise", "Higher precision"),
    ("faster", "Faster"),
    ("unlock", "Unlock with higher memory limit"),
)


def _recommended_impl(args) -> int:
    source = getattr(args, "source", "hf") or "hf"
    client = CLIModelClient.from_args(args)
    client.check_health()

    if source == "ms":
        _, data = client.request_json("GET", "/admin/api/ms/recommended")
    else:
        _, data = client.request_json("GET", "/admin/api/hf/recommendations")

    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0

    disk = data.get("disk")
    if isinstance(disk, dict) and _is_non_negative_number(disk.get("free_bytes")):
        model_dir = disk.get("model_dir")
        disk_suffix = f" ({model_dir})" if model_dir else ""
        free_disk_fmt = format_bytes(
            disk["free_bytes"], max_unit="PB", space=False, unit_decimals={"B": 2}
        )
        print(f"Free disk: {free_disk_fmt}{disk_suffix}")

    if source == "ms":
        ceiling = _fetch_memory_ceiling(client)
        printed_any = False
        for key, title in (("trending", "Trending"), ("popular", "Popular")):
            items = data.get(key) or []
            if not items:
                continue
            if printed_any or isinstance(disk, dict):
                print()
            printed_any = True
            print(f"{title}:")
            rows = [
                [
                    str(m.get("repo_id") or m.get("name") or ""),
                    m.get("params_formatted") or _format_params(m.get("params")),
                    m.get("size_formatted")
                    or (
                        format_bytes(
                            m["size"],
                            max_unit="PB",
                            space=False,
                            unit_decimals={"B": 2},
                        )
                        if _is_non_negative_number(m.get("size")) and m["size"] > 0
                        else "-"
                    ),
                    _memory_fit_label(m.get("size"), ceiling),
                    m.get("downloads", 0),
                ]
                for m in items
                if isinstance(m, dict)
            ]
            print(
                tabulate(
                    rows,
                    headers=["ID", "PARAMS", "SIZE", "FIT", "DOWNLOADS"],
                    tablefmt="plain",
                )
            )
        if not printed_any:
            print("No recommended models found.")
        return 0

    sections = data.get("sections")
    if not isinstance(sections, dict):
        print("No recommended models found.")
        return 0

    printed_any = False
    for key, title in _HF_RECOMMENDED_SECTIONS:
        items = sections.get(key) or []
        if not items:
            continue
        if printed_any or isinstance(disk, dict):
            print()
        printed_any = True
        print(f"{title}:")
        rows = []
        for m in items:
            if not isinstance(m, dict):
                continue
            dl_bytes = m.get("download_bytes")
            size_label = (
                format_bytes(
                    dl_bytes, max_unit="PB", space=False, unit_decimals={"B": 2}
                )
                if _is_non_negative_number(dl_bytes) and dl_bytes > 0
                else "-"
            )
            tps = m.get("tokens_per_second")
            speed_label = (
                f"{float(tps):.1f} tok/s"
                if isinstance(tps, (int, float))
                and not isinstance(tps, bool)
                and tps > 0
                else "-"
            )
            rows.append(
                [
                    str(m.get("repo_id") or m.get("name") or ""),
                    str(m.get("quant_label") or "-"),
                    size_label,
                    speed_label,
                    _format_context_length(m.get("max_context")),
                ]
            )
        print(
            tabulate(
                rows,
                headers=["ID", "QUANT", "SIZE", "SPEED", "CONTEXT"],
                tablefmt="plain",
            )
        )

    if not printed_any:
        print("No recommended models found.")
    return 0


def recommended_command(args) -> int:
    """List hardware-fit recommended models from the running server."""
    return _run_with_error_handling(_recommended_impl, args)


def _show_impl(args) -> int:
    model_id = (args.model_id or "").strip()
    if not model_id:
        raise CLIError("Specify a model ID or remote 'owner/model' repository ID.")

    source = getattr(args, "source", "hf") or "hf"
    token = getattr(args, "token", "") or ""
    as_json = bool(getattr(args, "json", False))

    client = CLIModelClient.from_args(args)
    client.check_health()

    _, models_data = client.request_json("GET", "/admin/api/models")
    local_models = models_data.get("models", [])
    local_match = next(
        (m for m in local_models if isinstance(m, dict) and m.get("id") == model_id),
        None,
    )

    if local_match is not None:
        if as_json:
            print(json.dumps(local_match, indent=2))
            return 0
        fields = [
            ("ID", str(local_match.get("id") or model_id)),
            (
                "Format",
                str(
                    local_match.get("model_format")
                    or local_match.get("model_type")
                    or "-"
                ),
            ),
            ("Architecture", str(local_match.get("config_model_type") or "-")),
            (
                "Context",
                _format_context_length(local_match.get("model_context_length")),
            ),
            ("Size", _model_size_label(local_match)),
            ("State", _model_state_label(local_match)),
            (
                "Source",
                str(
                    local_match.get("source_repo_id")
                    or local_match.get("source_type")
                    or "-"
                ),
            ),
        ]
        if local_match.get("model_path"):
            fields.append(("Path", str(local_match["model_path"])))
        print(tabulate(fields, tablefmt="plain"))
        return 0

    if not _is_repo_id(model_id):
        raise CLIError(
            f"Model '{model_id}' not found locally. "
            "Pass a remote 'owner/model' repository ID to inspect hub metadata."
        )

    if source == "ms":
        extra_headers = {"x-ms-token": token} if token else None
        _, info = client.request_json(
            "GET",
            "/admin/api/ms/model-info",
            params={"model_id": model_id},
            extra_headers=extra_headers,
        )
    else:
        extra_headers = {"x-hf-token": token} if token else None
        _, info = client.request_json(
            "GET",
            "/admin/api/hf/model-info",
            params={"repo_id": model_id},
            extra_headers=extra_headers,
        )

    if as_json:
        print(json.dumps(info, indent=2))
        return 0

    params_label = info.get("params_formatted") or _format_params(info.get("params"))
    size_val = info.get("size")
    size_label = info.get("size_formatted") or (
        format_bytes(size_val, max_unit="PB", space=False, unit_decimals={"B": 2})
        if _is_non_negative_number(size_val) and size_val > 0
        else "-"
    )
    dl_all = info.get("download_all_size")
    if _is_non_negative_number(dl_all):
        download_label = format_bytes(
            dl_all, max_unit="PB", space=False, unit_decimals={"B": 2}
        )
    else:
        download_label = size_label
    disk_free = info.get("disk_free")
    disk_label = (
        format_bytes(disk_free, max_unit="PB", space=False, unit_decimals={"B": 2})
        if _is_non_negative_number(disk_free)
        else "-"
    )
    raw_tags = info.get("tags") or []
    tags_label = ", ".join(str(t) for t in raw_tags) if raw_tags else "-"

    fields = [
        ("Repository", str(info.get("repo_id") or model_id)),
        ("Source", "ModelScope" if source == "ms" else "HuggingFace"),
        ("Parameters", str(params_label)),
        ("Size", str(size_label)),
        ("Download size", str(download_label)),
        ("Free disk", str(disk_label)),
        ("Tags", tags_label),
    ]
    if info.get("pipeline_tag"):
        fields.insert(2, ("Pipeline", str(info["pipeline_tag"])))
    print(tabulate(fields, tablefmt="plain"))

    gguf_entries = _build_gguf_entries(info)
    if gguf_entries:
        print("\nGGUF quantizations:")
        gguf_rows = [
            [
                entry.label,
                _format_size_bytes(entry.size),
                entry.shards,
                entry.mmproj or "-",
            ]
            for entry in gguf_entries
        ]
        print(
            tabulate(
                gguf_rows,
                headers=["QUANT", "SIZE", "SHARDS", "MMPROJ"],
                tablefmt="plain",
            )
        )
    return 0


def show_command(args) -> int:
    """Show detailed metadata for a local model or remote repository."""
    return _run_with_error_handling(_show_impl, args)


_MAX_LOG_LINES = 10000


def _format_duration(seconds: object) -> str:
    if not _is_non_negative_number(seconds):
        return "-"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        mins, secs = divmod(total, 60)
        return f"{mins}m {secs}s" if secs else f"{mins}m"
    hours, rem = divmod(total, 3600)
    mins = rem // 60
    if hours < 24:
        return f"{hours}h {mins}m" if mins else f"{hours}h"
    days, rem_hours = divmod(hours, 24)
    return f"{days}d {rem_hours}h" if rem_hours else f"{days}d"


def _format_memory_summary(memory: dict | None) -> str:
    if not isinstance(memory, dict):
        return "-"
    used_fmt = memory.get("used_formatted")
    if not used_fmt:
        used_bytes = memory.get("used_bytes")
        used_fmt = (
            format_bytes(used_bytes, max_unit="PB", space=False, unit_decimals={"B": 2})
            if _is_non_negative_number(used_bytes) and used_bytes > 0
            else "0B"
        )
    max_fmt = memory.get("max_formatted")
    if not max_fmt:
        max_bytes = memory.get("max_bytes")
        max_fmt = (
            format_bytes(max_bytes, max_unit="PB", space=False, unit_decimals={"B": 2})
            if _is_non_negative_number(max_bytes) and max_bytes > 0
            else "unlimited"
        )
    return f"{used_fmt} / {max_fmt}"


def _build_status_payload(
    *,
    running: bool,
    status: str,
    url: str,
    health_data: dict | None = None,
    status_data: dict | None = None,
    auth_error: str | None = None,
) -> dict[str, object]:
    if not running:
        return {
            "running": False,
            "status": "stopped",
            "url": url,
            "pid": None,
            "version": None,
            "uptime_seconds": None,
            "loaded_models": [],
            "memory": None,
            "requests": None,
        }

    health = health_data or {}
    pool = health.get("engine_pool")
    pool_dict = pool if isinstance(pool, dict) else {}

    memory: dict[str, object] | None = None
    requests_info: dict[str, object] | None = None
    loaded_models: list[object] = []

    if status_data is not None:
        raw_loaded = status_data.get("loaded_models")
        if isinstance(raw_loaded, list):
            loaded_models = list(raw_loaded)
        memory = {
            "used_bytes": status_data.get("model_memory_used", 0),
            "max_bytes": status_data.get("model_memory_max"),
            "used_formatted": status_data.get("model_memory_used_formatted"),
            "max_formatted": status_data.get("model_memory_max_formatted"),
        }
        requests_info = {
            "active": status_data.get("active_requests", 0),
            "waiting": status_data.get("waiting_requests", 0),
            "total": status_data.get("total_requests", 0),
        }
    elif pool_dict:
        used = pool_dict.get("current_model_memory", 0) or 0
        ceiling = pool_dict.get("final_ceiling") or None
        memory = {
            "used_bytes": used,
            "max_bytes": ceiling,
            "used_formatted": (
                format_bytes(used, max_unit="PB", space=False, unit_decimals={"B": 2})
                if _is_non_negative_number(used) and used > 0
                else "0B"
            ),
            "max_formatted": (
                format_bytes(
                    ceiling, max_unit="PB", space=False, unit_decimals={"B": 2}
                )
                if _is_non_negative_number(ceiling) and ceiling > 0
                else "unlimited"
            ),
        }

    payload: dict[str, object] = {
        "running": True,
        "status": status,
        "url": url,
        "pid": health.get("pid"),
        "version": status_data.get("version") if status_data is not None else None,
        "uptime_seconds": (
            status_data.get("uptime_seconds") if status_data is not None else None
        ),
        "loaded_models": loaded_models,
        "memory": memory,
        "requests": requests_info,
    }
    if status_data is not None:
        if "models_discovered" in status_data:
            payload["models_discovered"] = status_data["models_discovered"]
        if "models_loaded" in status_data:
            payload["models_loaded"] = status_data["models_loaded"]
        if "models_loading" in status_data:
            payload["models_loading"] = status_data["models_loading"]
    elif pool_dict:
        if "model_count" in pool_dict:
            payload["models_discovered"] = pool_dict["model_count"]
        if "loaded_count" in pool_dict:
            payload["models_loaded"] = pool_dict["loaded_count"]
    if auth_error:
        payload["auth_error"] = auth_error
    return payload


def _status_impl(args) -> int:
    as_json = bool(getattr(args, "json", False))
    quiet = bool(getattr(args, "quiet", False))
    client = CLIModelClient.from_args(args)

    try:
        health_data = client.check_health()
    except CLIError:
        if quiet:
            return 1
        if as_json:
            payload = _build_status_payload(
                running=False, status="stopped", url=client.base_url
            )
            print(json.dumps(payload, indent=2))
            return 1
        print(f"oMLX server is stopped ({client.base_url}).")
        return 1

    health_state = "loading" if health_data.get("status") == "loading" else "healthy"
    if quiet:
        return 0

    status_data: dict | None = None
    auth_error: str | None = None
    try:
        _, status_data = client.request_json("GET", "/api/status")
    except CLIError as exc:
        if exc.message.startswith("Authentication failed (HTTP 401):"):
            auth_error = exc.message
        else:
            raise

    payload = _build_status_payload(
        running=True,
        status=health_state,
        url=client.base_url,
        health_data=health_data,
        status_data=status_data,
        auth_error=auth_error,
    )

    if as_json:
        print(json.dumps(payload, indent=2))
        if auth_error:
            print(f"Warning: {auth_error}", file=sys.stderr)
        return 0

    fields: list[tuple[str, str]] = [
        ("Status", health_state),
        ("URL", client.base_url),
    ]
    pid = payload.get("pid")
    if pid is not None:
        fields.append(("PID", str(pid)))
    version = payload.get("version")
    if version:
        fields.append(("Version", str(version)))
    uptime = payload.get("uptime_seconds")
    if _is_non_negative_number(uptime):
        fields.append(("Uptime", _format_duration(uptime)))

    loaded_models = payload.get("loaded_models")
    discovered = payload.get("models_discovered")
    loading_count = payload.get("models_loading")
    if status_data is not None:
        if isinstance(loaded_models, list) and loaded_models:
            models_label = ", ".join(str(m) for m in loaded_models)
        else:
            models_label = "none"
        meta_parts: list[str] = []
        if isinstance(discovered, int):
            meta_parts.append(
                f"{len(loaded_models) if isinstance(loaded_models, list) else 0}/{discovered} discovered"
            )
        if isinstance(loading_count, int) and loading_count > 0:
            meta_parts.append(f"{loading_count} loading")
        if meta_parts:
            models_label = f"{models_label} ({', '.join(meta_parts)})"
        fields.append(("Loaded models", models_label))
    elif isinstance(payload.get("models_loaded"), int):
        loaded_count = payload["models_loaded"]
        if isinstance(discovered, int):
            fields.append(("Loaded models", f"{loaded_count}/{discovered} discovered"))
        else:
            fields.append(("Loaded models", str(loaded_count)))

    memory = payload.get("memory")
    if isinstance(memory, dict):
        fields.append(("Memory", _format_memory_summary(memory)))

    req_info = payload.get("requests")
    if isinstance(req_info, dict):
        fields.append(
            (
                "Requests",
                f"{req_info.get('active', 0)} active, "
                f"{req_info.get('waiting', 0)} waiting, "
                f"{req_info.get('total', 0)} total",
            )
        )

    print(tabulate(fields, tablefmt="plain"))
    if auth_error:
        print(f"Warning: {auth_error}", file=sys.stderr)
    return 0


def status_command(args) -> int:
    """Check running oMLX server health, loaded models, memory, and requests."""
    return _run_with_error_handling(_status_impl, args)


def _diff_log_lines(
    prev_lines: list[str],
    new_lines: list[str],
    prev_total_lines: int,
    new_total_lines: int,
    *,
    filtered: bool,
) -> list[str]:
    if not new_lines:
        return []
    if new_total_lines < prev_total_lines:
        return new_lines
    if not filtered and new_total_lines > prev_total_lines:
        delta = new_total_lines - prev_total_lines
        if delta >= len(new_lines):
            return new_lines
        prefix_len = len(new_lines) - delta
        if not prev_lines or prev_lines[-prefix_len:] == new_lines[:prefix_len]:
            return new_lines[-delta:]

    max_overlap = min(len(prev_lines), len(new_lines))
    for overlap in range(max_overlap, 0, -1):
        if prev_lines[-overlap:] == new_lines[:overlap]:
            return new_lines[overlap:]
    return new_lines


def _write_log_text(content: str, *, flush: bool = False) -> None:
    if not content:
        return
    sys.stdout.write(content)
    if not content.endswith("\n"):
        sys.stdout.write("\n")
    if flush:
        sys.stdout.flush()


def _logs_impl(args) -> int:
    raw_lines = getattr(args, "lines", 100)
    if isinstance(raw_lines, bool) or not isinstance(raw_lines, int) or raw_lines <= 0:
        raise CLIError("--lines must be an integer greater than 0")
    lines = min(raw_lines, _MAX_LOG_LINES)

    interval = getattr(args, "interval", 1.0)
    if (
        isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or not math.isfinite(interval)
        or interval <= 0
    ):
        raise CLIError("--interval must be a finite number greater than 0")

    log_file = getattr(args, "file", None)
    list_files = bool(getattr(args, "list_files", False))
    filter_query = getattr(args, "filter", None)
    as_json = bool(getattr(args, "json", False))
    follow = bool(getattr(args, "follow", False))

    if follow and list_files:
        raise CLIError("--follow cannot be combined with --list-files")
    if follow and log_file and log_file != "server.log":
        raise CLIError("--follow cannot be combined with --file on a rotated log file")

    client = CLIModelClient.from_args(args)

    if list_files:
        _, data, _ = client.request_json_with_headers(
            "GET", "/admin/api/logs", params={"lines": 1}
        )
        available = data.get("available_files", [])
        if as_json:
            print(json.dumps({"available_files": available}, indent=2))
            return 0
        if not available:
            print_empty_state(
                "No log files found.",
                hint="Enable file logging or start the server with `omlx serve` to generate logs.",
                file=sys.stderr,
            )
            return 0
        for name in available:
            print(name)
        return 0

    params: dict[str, str | int] = {"lines": lines}
    if log_file:
        params["file"] = log_file
    if filter_query:
        params["q"] = filter_query

    _, data, headers = client.request_json_with_headers(
        "GET", "/admin/api/logs", params=params
    )

    if not follow:
        if as_json:
            print(json.dumps(data, indent=2))
            return 0
        content = str(data.get("logs") or "")
        if not content:
            raw_total = data.get("total_lines", 0)
            total_lines = raw_total if isinstance(raw_total, int) else 0
            available = data.get("available_files") or []
            log_name = str(data.get("log_file") or log_file or "server.log")
            if filter_query and total_lines > 0:
                print_empty_state(
                    f"No log lines matching '{filter_query}' in {log_name}.",
                    hint="Try a broader `-q` filter or run `omlx logs` without `-q`.",
                    file=sys.stderr,
                )
            elif total_lines == 0:
                if not available:
                    print_empty_state(
                        "No log files found.",
                        hint="Enable file logging or start the server with `omlx serve` to generate logs.",
                        file=sys.stderr,
                    )
                else:
                    print_empty_state(
                        f"Log file '{log_name}' is empty.",
                        hint="Run `omlx logs --list-files` to inspect available log files or `omlx logs --follow` to wait for new entries.",
                        file=sys.stderr,
                    )
            else:
                print_empty_state(
                    f"No log lines returned from '{log_name}'.",
                    hint="Run `omlx logs --list-files` to inspect available log files.",
                    file=sys.stderr,
                )
            return 0
        _write_log_text(content)
        return 0

    etag = headers.get("ETag")
    content = str(data.get("logs") or "")
    prev_lines = content.splitlines()
    raw_total = data.get("total_lines", 0)
    prev_total_lines = raw_total if isinstance(raw_total, int) else 0

    if as_json:
        print(json.dumps(data), flush=True)
    else:
        _write_log_text(content, flush=True)

    try:
        while True:
            time.sleep(interval)
            extra_headers = {"If-None-Match": etag} if etag else None
            status_code, poll_data, poll_headers = client.request_json_with_headers(
                "GET",
                "/admin/api/logs",
                params=params,
                extra_headers=extra_headers,
            )
            etag = poll_headers.get("ETag") or etag
            if status_code == 304:
                continue

            new_content = str(poll_data.get("logs") or "")
            new_lines = new_content.splitlines()
            raw_new_total = poll_data.get("total_lines", 0)
            new_total_lines = raw_new_total if isinstance(raw_new_total, int) else 0

            added = _diff_log_lines(
                prev_lines,
                new_lines,
                prev_total_lines,
                new_total_lines,
                filtered=bool(filter_query),
            )
            prev_lines = new_lines
            prev_total_lines = new_total_lines

            if not added:
                continue

            added_text = "\n".join(added) + "\n"
            if as_json:
                print(json.dumps({**poll_data, "logs": added_text}), flush=True)
            else:
                _write_log_text(added_text, flush=True)
    except KeyboardInterrupt:
        return 0


def logs_command(args) -> int:
    """Inspect, filter, or follow server logs from the running oMLX server."""
    return _run_with_error_handling(_logs_impl, args)
