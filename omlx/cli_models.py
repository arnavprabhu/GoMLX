# SPDX-License-Identifier: Apache-2.0
"""CLI model management commands backed by the running oMLX server API."""

import base64
import contextlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TypeGuard
from urllib.parse import quote

import requests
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
            return str(detail[0])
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
    if code == 404:
        raise CLIError(f"Not found (HTTP 404): {detail}")
    if code == 409:
        raise CLIError(f"Conflict (HTTP 409): {detail}")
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
        return resp.status_code, data if isinstance(data, dict) else {}

    def stream_chat(
        self,
        model_id: str,
        messages: list[dict[str, object]],
        *,
        thinking: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        verbose: bool = False,
        response_format: dict[str, object] | None = None,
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
        if verbose:
            payload["stream_options"] = {"include_usage": True}
        if response_format is not None:
            payload["response_format"] = response_format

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
            raise self._connection_error() from exc

        stderr_is_tty = sys.stderr.isatty()
        stream_reasoning = thinking == "show" or (thinking == "auto" and stderr_is_tty)
        dim_reasoning = stderr_is_tty and not os.environ.get("NO_COLOR")

        chunks: list[str] = []
        usage_data: dict | None = None
        reasoning_active = False
        reasoning_ended_newline = True
        thinking_status_shown = False

        def _finish_reasoning() -> None:
            nonlocal reasoning_active, reasoning_ended_newline, thinking_status_shown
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
    if requested_format in ("mlx", "gguf"):
        return requested_format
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
                "mlx_only": "true" if model_format == "mlx" else "false",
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
        print("No models found.")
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
        print("No models currently loaded.")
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
    poll_interval: float = 0.5,
) -> int:
    prefix = "ms" if source == "ms" else "hf"
    if prefix == "ms":
        body = {"model_id": repo_id}
        if token:
            body["ms_token"] = token
    else:
        body = {"repo_id": repo_id}
        if token:
            body["hf_token"] = token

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

    out_stream = sys.stdout
    print(f"Successfully pulled {repo_id}", file=out_stream)
    return 0


def _pull_impl(args, *, poll_interval: float = 0.5) -> int:
    raw_query = (args.repo_id or "").strip()
    if not raw_query:
        raise CLIError("Specify a repository ID or search query.")

    client = CLIModelClient.from_args(args)
    client.check_health()

    source = getattr(args, "source", "hf") or "hf"
    token = getattr(args, "token", "") or ""
    if _is_repo_id(raw_query):
        return _pull_model(
            client,
            raw_query,
            source=source,
            token=token,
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
    return _pull_model(
        client,
        chosen_repo_id,
        source=source,
        token=token,
        poll_interval=poll_interval,
    )


def pull_command(args, *, poll_interval: float = 0.5) -> int:
    """Download a model from HuggingFace or ModelScope via the running server."""
    return _run_with_error_handling(
        lambda a: _pull_impl(a, poll_interval=poll_interval), args
    )


def _load_impl(args) -> int:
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
    _, data = client.request_json(
        "POST",
        f"/admin/api/models/{encoded}/load",
        json_body=body or None,
        timeout=_LOAD_TIMEOUT,
    )
    print(data.get("message") or f"Loaded {args.model_id}")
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

    if not getattr(args, "yes", False):
        try:
            answer = input(f"Remove model '{args.model_id}'? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return 0
        if answer not in ("y", "yes"):
            print("Aborted.")
            return 0

    encoded = quote(args.model_id, safe="")
    _, data = client.request_json("DELETE", f"/admin/api/hf/models/{encoded}")
    print(data.get("message") or f"Removed {args.model_id}")
    return 0


def rm_command(args) -> int:
    """Delete a model from disk via the running server."""
    return _run_with_error_handling(_rm_impl, args)


_REPL_HELP_TEXT = """Available commands:
  /show                     Show current model and session settings
  /attach <path>            Attach an image or document to the next message
  /attach list              List pending attachments
  /attach clear             Clear pending attachments
  /set system <prompt>      Set or clear the system prompt
  /set temperature <float>  Set sampling temperature (or 'default')
  /set thinking <mode>      Set thinking mode (auto, show, hide, off)
  /set format <mode>        Set output format (text, json, or schema path)
  /set verbose [on|off]     Toggle token usage and speed stats
  /clear                    Reset conversation history
  /help                     Show this help message
  /bye, /exit, /quit        Exit interactive chat"""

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


def _match_local_model(model_id: str, models: list[dict]) -> str | None:
    local_ids = [
        str(m["id"])
        for m in models
        if isinstance(m, dict) and isinstance(m.get("id"), str)
    ]
    if model_id in local_ids:
        return model_id
    if "/" in model_id:
        leaf = model_id.rsplit("/", 1)[-1]
        if leaf and leaf in local_ids:
            return leaf
    return None


def _ensure_model_available(
    client: CLIModelClient,
    model_id: str,
    *,
    source: str,
    token: str,
    no_pull: bool,
    poll_interval: float,
) -> tuple[str | None, int]:
    _, data = client.request_json("GET", "/admin/api/models")
    models = data.get("models", [])
    matched = _match_local_model(model_id, models if isinstance(models, list) else [])
    if matched is not None:
        return matched, 0

    if not _is_repo_id(model_id):
        raise CLIError(
            f"Model '{model_id}' not found locally. "
            "Run `omlx ls` to see available models or pass a repository ID (e.g. org/model) to pull it."
        )

    if no_pull:
        raise CLIError(
            f"Model '{model_id}' not found locally and --no-pull was specified."
        )

    pull_rc = _pull_model(
        client,
        model_id,
        source=source,
        token=token,
        poll_interval=poll_interval,
    )
    if pull_rc != 0:
        return None, pull_rc

    _, refreshed = client.request_json("GET", "/admin/api/models")
    refreshed_models = refreshed.get("models", [])
    matched = _match_local_model(
        model_id, refreshed_models if isinstance(refreshed_models, list) else []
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


def _run_impl(args, *, poll_interval: float = 0.5) -> int:
    max_tokens = getattr(args, "max_tokens", None)
    if max_tokens is not None and max_tokens <= 0:
        raise CLIError("--max-tokens must be a positive integer.")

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

    client = CLIModelClient.from_args(args)
    client.check_health()

    source = getattr(args, "source", "hf") or "hf"
    token = getattr(args, "token", "") or ""
    no_pull = bool(getattr(args, "no_pull", False))
    resolved_model_id, rc = _ensure_model_available(
        client,
        args.model_id,
        source=source,
        token=token,
        no_pull=no_pull,
        poll_interval=poll_interval,
    )
    if rc != 0 or resolved_model_id is None:
        return rc

    model_id = resolved_model_id
    system_prompt = getattr(args, "system", None)
    thinking = getattr(args, "thinking", "auto") or "auto"
    temperature = getattr(args, "temperature", None)
    verbose = bool(getattr(args, "verbose", False))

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
        messages: list[dict[str, object]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(_build_user_message(user_content, one_shot_attachments))
        client.stream_chat(
            model_id,
            messages,
            thinking=thinking,
            temperature=temperature,
            max_tokens=max_tokens,
            verbose=verbose,
            response_format=response_format,
        )
        return 0

    def _base_messages() -> list[dict[str, object]]:
        return (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )

    messages = _base_messages()
    pending_attachments: list[_Attachment] = list(cli_attachments)
    for attachment in pending_attachments:
        _confirm_attachment(attachment)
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
                    f"temperature: {temperature if temperature is not None else '(default)'}"
                )
                print(f"thinking:    {thinking}")
                if max_tokens is not None:
                    print(f"max_tokens:  {max_tokens}")
                print(f"format:      {format_label}")
                attachments_label = (
                    ", ".join(a.display_name for a in pending_attachments)
                    if pending_attachments
                    else "(none)"
                )
                print(f"attachments: {attachments_label}")
                print(f"verbose:     {'on' if verbose else 'off'}")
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
                option = option.lower()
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
                        temperature = None
                        print("Temperature reset to default.")
                    else:
                        try:
                            parsed_temp = float(value)
                        except ValueError:
                            print(
                                f"Invalid temperature: {value}. Provide a non-negative number or 'default'."
                            )
                            continue
                        if not math.isfinite(parsed_temp) or parsed_temp < 0.0:
                            print(
                                f"Invalid temperature: {value}. Provide a non-negative number or 'default'."
                            )
                            continue
                        temperature = parsed_temp
                        print(f"Temperature set to {temperature}.")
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
                            response_format, format_label = _parse_schema_spec(value)
                        except CLIError as exc:
                            print(f"Error: {exc.message}", file=sys.stderr)
                            continue
                        print(f"Output format set to {format_label}.")
                else:
                    print(
                        f"Unknown /set option: {user_input}. Type /help for available commands."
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
                assistant_reply = client.stream_chat(
                    model_id,
                    messages,
                    thinking=thinking,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    verbose=verbose,
                    response_format=response_format,
                )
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
                    m.get("downloads", 0),
                ]
                for m in items
                if isinstance(m, dict)
            ]
            print(
                tabulate(
                    rows,
                    headers=["ID", "PARAMS", "SIZE", "DOWNLOADS"],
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
        _, info = client.request_json(
            "GET",
            "/admin/api/ms/model-info",
            params={"model_id": model_id},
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
    return 0


def show_command(args) -> int:
    """Show detailed metadata for a local model or remote repository."""
    return _run_with_error_handling(_show_impl, args)
