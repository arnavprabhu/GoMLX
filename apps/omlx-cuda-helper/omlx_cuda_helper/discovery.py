# SPDX-License-Identifier: Apache-2.0
"""Be found by oMLX: the mDNS announcement and the two HTTP endpoints.

oMLX lists a device once ``GET /api/cluster/node_id`` at an announced address
answers with the announced id. Its Pair button then posts an invite here.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import __version__
from .state import State

logger = logging.getLogger("omlx_cuda_helper.discovery")

SERVICE_TYPE = "_omlx._tcp.local."
_MAX_BODY = 4096
_MAX_NODE_ID_LENGTH = 255
_INVITE_RATE_PER_SECOND = 0.5
_INVITE_BURST = 4
_INVITE_MAX_IPS = 4096
_INVITE_IDLE_SECONDS = 600.0

Invite = Callable[[str, str, int | None], None]


class _InviteRateLimiter:
    """Thread-safe per-source-IP token bucket with a bounded key table."""

    def __init__(
        self,
        rate_per_second: float = _INVITE_RATE_PER_SECOND,
        burst: int = _INVITE_BURST,
        max_keys: int = _INVITE_MAX_IPS,
    ) -> None:
        self._rate = float(rate_per_second)
        self._burst = int(burst)
        self._max_keys = int(max_keys)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            entry = self._buckets.pop(key, None)
            if entry is None:
                if len(self._buckets) >= self._max_keys:
                    self._buckets = {
                        k: v
                        for k, v in self._buckets.items()
                        if now - v[1] < _INVITE_IDLE_SECONDS
                    }
                while len(self._buckets) >= self._max_keys:
                    self._buckets.pop(next(iter(self._buckets)))
                tokens, updated = float(self._burst), now
            else:
                tokens, updated = entry
            elapsed = max(0.0, now - updated)
            tokens = min(float(self._burst), tokens + elapsed * self._rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True


class Discovery:

    def __init__(
        self,
        state: State,
        *,
        caps: Callable[[], dict[str, Any]],
        addresses: Callable[[], list[str]],
        control_port: Callable[[], int],
        on_invite: Invite | None = None,
        allow_invites: bool | Callable[[], bool] = False,
        cluster_name: str = "omlx",
        bind: str = "",
        http_port: int = 0,
    ):
        self.state, self.caps, self.addresses = state, caps, addresses
        self.control_port, self.on_invite = control_port, on_invite
        self._allow_invites = allow_invites
        self.cluster_name = cluster_name
        self._invite_limiter = _InviteRateLimiter()
        self._invite_lock = threading.Lock()
        self._server = ThreadingHTTPServer((bind, http_port), self._handler())
        self._server.daemon_threads = True
        self.http_port: int = self._server.server_address[1]
        self._zeroconf: Any = None

    def _invites_allowed(self) -> bool:
        if self.on_invite is None:
            return False
        if callable(self._allow_invites):
            return bool(self._allow_invites())
        return bool(self._allow_invites)

    def identity(self) -> dict[str, Any]:
        return {
            "node_id": self.state.node_id,
            "version": __version__,
            "cluster_name": self.cluster_name,
            "friendly_name": self.state.name,
            "caps": self.caps(),
            "control_port": self.control_port(),
        }

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        discovery = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(
                self,
                status: int,
                body: dict[str, Any],
                headers: dict[str, str] | None = None,
            ) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if headers:
                    for key, value in headers.items():
                        self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                if self.path == "/api/cluster/node_id":
                    self._reply(200, discovery.identity())
                else:
                    self._reply(404, {"detail": "not found"})

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                if self.path != "/api/cluster/pair/invited":
                    self._reply(404, {"detail": "not found"})
                    return
                source = self.client_address[0] or "unknown"
                if not discovery._invites_allowed():
                    if discovery._invite_limiter.allow(source):
                        logger.warning(
                            "PAIRING invite from %s rejected (pairing mode is closed; "
                            "start with --allow-pair or --pair HOST:PORT)",
                            source,
                        )
                    self._reply(
                        403,
                        {
                            "detail": (
                                "pairing invites are disabled; start the helper "
                                "with --allow-pair or --pair HOST:PORT"
                            )
                        },
                    )
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if not 0 < length <= _MAX_BODY:
                        raise ValueError("bad length")
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError("body must be an object")
                    node_id = body["node_id"]
                    if (
                        not isinstance(node_id, str)
                        or not node_id.strip()
                        or len(node_id) > _MAX_NODE_ID_LENGTH
                    ):
                        raise ValueError("bad node_id")
                    port = body.get("http_port")
                    if port is not None and (
                        isinstance(port, bool)
                        or not isinstance(port, int)
                        or not 1 <= port <= 65535
                    ):
                        raise ValueError("bad http_port")
                except (KeyError, TypeError, ValueError):
                    self._reply(422, {"detail": "malformed invite"})
                    return
                if not discovery._invite_limiter.allow(source):
                    self._reply(
                        429,
                        {"detail": "pair invite rate limit exceeded"},
                        headers={"Retry-After": "1"},
                    )
                    return
                if not discovery._invite_lock.acquire(blocking=False):
                    self._reply(409, {"detail": "invite already in progress"})
                    return

                callback = discovery.on_invite
                if callback is None:
                    discovery._invite_lock.release()
                    self._reply(403, {"detail": "pairing invites are disabled"})
                    return

                def run_invite() -> None:
                    try:
                        callback(node_id, source, port)
                    finally:
                        discovery._invite_lock.release()

                try:
                    threading.Thread(
                        target=run_invite,
                        name="omlx-helper-invite",
                        daemon=True,
                    ).start()
                except BaseException:
                    discovery._invite_lock.release()
                    raise
                self._reply(202, {"ok": True})

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("http %s", format % args)

        return Handler

    def start(self, *, mdns: bool = True) -> None:
        threading.Thread(
            target=self._server.serve_forever, name="omlx-helper-http", daemon=True
        ).start()
        if mdns:
            self._announce()

    def _announce(self) -> None:
        try:
            import zeroconf
        except ImportError:
            logger.warning("zeroconf is not installed; add this helper by address")
            return
        packed = [socket.inet_aton(ip) for ip in self.addresses()][:8]
        if not packed:
            logger.warning("no LAN address to announce; add this helper by address")
            return
        info = zeroconf.ServiceInfo(
            SERVICE_TYPE,
            f"{self.state.name}.{SERVICE_TYPE}"[:255],
            addresses=packed,
            port=self.http_port,
            properties={
                "id": self.state.node_id,
                "name": self.state.name,
                "ver": __version__,
                "cl": self.cluster_name,
                "caps": json.dumps(self.caps(), separators=(",", ":")),
                "port": str(self.http_port),
            },
        )
        try:
            self._zeroconf = zeroconf.Zeroconf()
            self._zeroconf.register_service(info)
        except OSError as error:
            # Docker without host networking cannot send multicast.
            logger.warning(
                "mDNS is not available (%s); add this helper by address", error
            )
            self._zeroconf = None

    def stop(self) -> None:
        if self._zeroconf is not None:
            self._zeroconf.close()
        self._server.shutdown()
        self._server.server_close()
