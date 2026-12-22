# SPDX-License-Identifier: Apache-2.0
"""Unit tests for shared standard-library cluster networking helpers."""

from __future__ import annotations

import ast
import io
import ipaddress
import json
import selectors
import socket
import stat
import sys
import threading
import urllib.error
import urllib.request
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omlx.cluster import _net_helpers
from omlx.cluster._net_helpers import (
    SYSTEM_PYTHON,
    NoRedirectHandler,
    accept_one,
    bind_tcp_listeners,
    build_no_redirect_opener,
    find_system_python,
    format_helper_error,
    parse_ip_address,
    recv_exact,
    request_json_no_redirect,
    strip_ip_scope,
)


class _LoopbackHTTPServer(HTTPServer):
    def server_bind(self) -> None:
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name = host if isinstance(host, str) else host.decode("ascii")
        self.server_port = int(port)


def test_net_helpers_imports_only_standard_library() -> None:
    source = Path(_net_helpers.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are disallowed in _net_helpers"
            if node.module:
                imported.add(node.module.split(".", 1)[0])
    assert imported <= set(sys.stdlib_module_names)


def test_recv_exact_assembles_partial_reads_and_handles_zero_size() -> None:
    left, right = socket.socketpair()
    try:
        assert recv_exact(left, 0) == b""
        right.sendall(b"ab")
        right.sendall(b"cdef")
        assert recv_exact(left, 6) == b"abcdef"
    finally:
        left.close()
        right.close()


def test_recv_exact_raises_configured_error_on_eof() -> None:
    left, right = socket.socketpair()
    try:
        right.sendall(b"hi")
        right.close()
        with pytest.raises(RuntimeError, match="custom disconnect"):
            recv_exact(
                left,
                4,
                error_cls=RuntimeError,
                message="custom disconnect",
            )
    finally:
        left.close()


def test_accept_one_returns_connection_and_times_out_when_idle() -> None:
    listeners = bind_tcp_listeners(["127.0.0.1"], 0, backlog=2)
    try:
        assert accept_one(listeners, 0.01) is None
        port = int(listeners[0].getsockname()[1])
        client = socket.create_connection(("127.0.0.1", port), timeout=1.0)
        try:
            accepted = accept_one(listeners, 1.0)
            assert accepted is not None
            peer, _addr = accepted
            try:
                assert peer.fileno() >= 0
            finally:
                peer.close()
        finally:
            client.close()
    finally:
        for listener in listeners:
            listener.close()


def test_accept_one_ignores_blocking_io_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SpuriousListener:
        def accept(self) -> tuple[socket.socket, object]:
            raise BlockingIOError

    class _FakeSelector:
        def __init__(self) -> None:
            self._entries: list[tuple[object, object]] = []

        def __enter__(self) -> _FakeSelector:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def register(self, fileobj: object, _events: int, data: object = None) -> None:
            self._entries.append((fileobj, data))

        def select(self, _timeout: float) -> list[tuple[SimpleNamespace, int]]:
            return [
                (SimpleNamespace(fileobj=fileobj, data=data), selectors.EVENT_READ)
                for fileobj, data in self._entries
            ]

    monkeypatch.setattr(selectors, "DefaultSelector", _FakeSelector)
    listeners: list[Any] = [_SpuriousListener()]
    assert accept_one(listeners, 0.01) is None


def test_bind_tcp_listeners_tracks_partial_sockets_on_bind_failure() -> None:
    listeners: list[socket.socket] = []
    try:
        with pytest.raises(OSError):
            bind_tcp_listeners(
                ["127.0.0.1", "invalid.host.for.bind"],
                0,
                backlog=4,
                listeners=listeners,
            )
        assert len(listeners) == 2
        assert listeners[0].gettimeout() == 0.0
        assert listeners[0].getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) != 0
    finally:
        for listener in listeners:
            listener.close()


def test_find_system_python_checks_file_and_executable_bit(tmp_path: Path) -> None:
    assert SYSTEM_PYTHON == "/usr/bin/python3"
    missing = tmp_path / "missing-python"
    assert find_system_python(str(missing)) is None

    non_exec = tmp_path / "non-exec-python"
    non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert find_system_python(str(non_exec)) is None

    executable = tmp_path / "exec-python"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    assert find_system_python(str(executable)) == str(executable)


def test_format_helper_error_handles_running_and_truncated_stderr() -> None:
    class _FakeProcess:
        def __init__(self, status: int | None, stderr_bytes: bytes) -> None:
            self._status = status
            self.stderr = io.BytesIO(stderr_bytes)

        def poll(self) -> int | None:
            return self._status

    running = _FakeProcess(None, b"should not read")
    assert format_helper_error(running, "test helper") == (
        "test helper stopped (status=None)"
    )

    empty = _FakeProcess(1, b"   \n")
    assert format_helper_error(empty, "test helper") == (
        "test helper stopped (status=1)"
    )

    noisy_stderr = b"A" * 500 + b"\xff" + b"B" * 1200 + b"\n"
    stopped = _FakeProcess(2, noisy_stderr)
    formatted = format_helper_error(stopped, "test helper")
    assert formatted == f"test helper stopped (status=2): {'B' * 1000}"

    invalid_utf8 = _FakeProcess(3, b"err:\xff:end")
    assert format_helper_error(invalid_utf8, "test helper") == (
        "test helper stopped (status=3): err:\ufffd:end"
    )


def test_no_redirect_handler_and_request_json_no_redirect() -> None:
    received: list[tuple[str, str | None, bytes]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.end_headers()
                return
            received.append(("GET", self.headers.get("X-Test"), b""))
            body = json.dumps({"ok": True, "padding": "x" * 64}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append(("POST", self.headers.get("Content-Type"), raw))
            body = json.dumps({"echo": json.loads(raw.decode("utf-8"))}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return None

    server = _LoopbackHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with pytest.raises(urllib.error.HTTPError) as opener_exc:
            build_no_redirect_opener().open(f"{base}/redirect", timeout=2.0)
        assert opener_exc.value.code == 302
        assert isinstance(opener_exc.value.headers, HTTPMessage)
        assert (
            NoRedirectHandler().redirect_request(
                urllib.request.Request(f"{base}/redirect"),
                io.BytesIO(),
                302,
                "Found",
                opener_exc.value.headers,
                f"{base}/ok",
            )
            is None
        )
        assert request_json_no_redirect(
            f"{base}/ok",
            timeout=2.0,
            headers={"X-Test": "token"},
        ) == {"ok": True, "padding": "x" * 64}
        assert received[-1] == ("GET", "token", b"")

        assert request_json_no_redirect(
            f"{base}/post",
            timeout=2.0,
            method="POST",
            payload={"hello": "world"},
        ) == {"echo": {"hello": "world"}}
        assert received[-1] == (
            "POST",
            "application/json",
            b'{"hello": "world"}',
        )

        with pytest.raises(json.JSONDecodeError):
            request_json_no_redirect(f"{base}/ok", timeout=2.0, max_bytes=10)

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            request_json_no_redirect(f"{base}/redirect", timeout=2.0)
        assert exc_info.value.code == 302
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_strip_ip_scope_and_parse_ip_address() -> None:
    assert strip_ip_scope("fe80::1%en0") == "fe80::1"
    assert strip_ip_scope("10.0.0.1") == "10.0.0.1"

    assert parse_ip_address(None) is None
    assert parse_ip_address(123) is None
    assert parse_ip_address("not-an-ip") is None
    assert parse_ip_address(" 10.0.0.1 ") is None
    assert parse_ip_address(
        " 10.0.0.1 ", strip_whitespace=True
    ) == ipaddress.IPv4Address("10.0.0.1")
    assert parse_ip_address("fe80::1%en0") == ipaddress.IPv6Address("fe80::1")

    mapped = "::ffff:192.168.1.5"
    assert parse_ip_address(mapped) == ipaddress.IPv6Address(mapped)
    assert parse_ip_address(mapped, unwrap_ipv4_mapped=True) == ipaddress.IPv4Address(
        "192.168.1.5"
    )
    assert parse_ip_address(
        " ::ffff:10.0.0.2%en0 ",
        strip_whitespace=True,
        unwrap_ipv4_mapped=True,
    ) == ipaddress.IPv4Address("10.0.0.2")
