# SPDX-License-Identifier: Apache-2.0
"""Standard-library TCP, carrier, HTTP, and IP helpers shared across cluster modules."""

from __future__ import annotations

import ipaddress
import json
import os
import selectors
import socket
import urllib.request
from collections.abc import Mapping, Sequence
from contextlib import suppress
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any, Protocol

SYSTEM_PYTHON = "/usr/bin/python3"


class _HelperProcess(Protocol):
    @property
    def stderr(self) -> IO[bytes] | None: ...

    def poll(self) -> int | None: ...


def recv_exact(
    stream: socket.socket,
    size: int,
    *,
    error_cls: type[Exception] = ConnectionError,
    message: str = "peer closed its socket",
) -> bytes:
    """Read exactly ``size`` bytes from ``stream`` or raise ``error_cls(message)``."""
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.recv(size - len(chunks))
        if not part:
            raise error_cls(message)
        chunks.extend(part)
    return bytes(chunks)


def accept_one(
    listeners: Sequence[socket.socket],
    timeout: float,
) -> tuple[socket.socket, Any] | None:
    """Wait up to ``timeout`` seconds to accept one connection across ``listeners``."""
    with selectors.DefaultSelector() as selector:
        for index, listener in enumerate(listeners):
            selector.register(listener, selectors.EVENT_READ, data=index)
        for key, _events in selector.select(timeout):
            listener = listeners[int(key.data)]
            with suppress(BlockingIOError):
                return listener.accept()
    return None


def bind_tcp_listeners(
    hosts: Sequence[str],
    port: int,
    *,
    backlog: int,
    listeners: list[socket.socket] | None = None,
) -> list[socket.socket]:
    """Bind non-blocking SO_REUSEADDR IPv4 TCP listeners for each host in ``hosts``.

    Each socket is appended to ``listeners`` before ``bind`` and ``listen`` so
    caller cleanup blocks close partially opened sockets if a later host fails.
    """
    target = listeners if listeners is not None else []
    for host in hosts:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        target.append(listener)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(backlog)
        listener.setblocking(False)
    return target


def find_system_python(path: str = SYSTEM_PYTHON) -> str | None:
    """Return ``path`` when it points to an existing executable file."""
    candidate = Path(path)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def format_helper_error(
    process: _HelperProcess,
    label: str,
    *,
    max_tail: int = 1000,
) -> str:
    """Format a stopped subprocess status with a bounded UTF-8 stderr tail."""
    status = process.poll()
    detail = b""
    if status is not None and process.stderr is not None:
        detail = process.stderr.read()
    text = detail.decode("utf-8", "replace").strip()
    suffix = f": {text[-max_tail:]}" if text and max_tail > 0 else ""
    return f"{label} stopped (status={status}){suffix}"


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so cluster requests stay pinned to the target host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def build_no_redirect_opener() -> urllib.request.OpenerDirector:
    """Build a urllib opener that refuses HTTP redirects."""
    return urllib.request.build_opener(NoRedirectHandler())


def request_json_no_redirect(
    url: str,
    *,
    timeout: float,
    method: str = "GET",
    payload: object | None = None,
    headers: Mapping[str, str] | None = None,
    max_bytes: int | None = None,
) -> Any:
    """Send an HTTP request without following redirects and decode its JSON body."""
    req_headers = dict(headers) if headers else {}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(
        url,
        data=data,
        headers=req_headers,
        method=method,
    )
    opener = build_no_redirect_opener()
    with opener.open(request, timeout=timeout) as response:
        raw = response.read() if max_bytes is None else response.read(max_bytes)
        return json.loads(raw.decode("utf-8"))


def strip_ip_scope(address: str) -> str:
    """Strip any IPv6 ``%scope`` suffix from an address string."""
    return address.split("%", 1)[0]


def parse_ip_address(
    raw: object,
    *,
    strip_whitespace: bool = False,
    unwrap_ipv4_mapped: bool = False,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP literal (stripping any ``%scope`` suffix); ``None`` if invalid."""
    if not isinstance(raw, str):
        return None
    text = raw.strip() if strip_whitespace else raw
    try:
        parsed = ipaddress.ip_address(strip_ip_scope(text))
    except ValueError:
        return None
    if (
        unwrap_ipv4_mapped
        and isinstance(parsed, ipaddress.IPv6Address)
        and parsed.ipv4_mapped is not None
    ):
        return parsed.ipv4_mapped
    return parsed
