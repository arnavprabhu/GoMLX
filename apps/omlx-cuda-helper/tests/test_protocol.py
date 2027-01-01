# SPDX-License-Identifier: Apache-2.0
"""The helper daemon against the oMLX side of each protocol it speaks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omlx_cuda_helper import cli, families, gpus, wire
from omlx_cuda_helper.control import ControlServer
from omlx_cuda_helper.discovery import Discovery, _InviteRateLimiter
from omlx_cuda_helper.files import ModelStore
from omlx_cuda_helper.pairing import (
    PBKDF2_ITERATIONS,
    Joiner,
    PairingError,
    _http,
    unwrap_cluster_key,
)
from omlx_cuda_helper.state import State
from omlx_cuda_helper.supervisor import RESERVE_BYTES, Supervisor
from omlx_cuda_helper.worker import Upstream

CAPS = {"chip": "2x NVIDIA RTX A6000", "ram_gb": 96.0, "control": "agent"}


def _wait(done, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def host(tmp_path):
    """A real oMLX pairing manager behind its HTTP routes."""
    pytest.importorskip("omlx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from omlx.cluster import pairing_routes
    from omlx.cluster.pairing import PairingManager

    calls = []
    manager = PairingManager(
        None,
        base_path=tmp_path / "host",
        identity={
            "node_id": "host-node",
            "friendly_name": "Studio",
            "created_at": 1.0,
            "schema_version": 1,
        },
        caps_provider=lambda: {"chip": "M3 Ultra", "ram_gb": 512.0},
        address_provider=lambda: ["192.0.2.1"],
        ssh_key_provider=lambda: calls.append("key"),
        ssh_host_key_provider=lambda: calls.append("host key"),
        enrollment_driver=lambda peer: calls.append("enroll"),
        revocation_driver=lambda material: calls.append("revoke"),
    )
    pairing_routes.set_pairing_manager_getter(lambda: manager)
    app = FastAPI()
    app.include_router(pairing_routes.pair_router)

    @app.get("/api/cluster/node_id")
    def node_id():
        return {"node_id": "host-node"}

    client = TestClient(app)

    def http(url, body=None, timeout=5.0, headers=None):
        path = url.split("/", 3)[3]
        response = (
            client.get(f"/{path}", headers=headers)
            if body is None
            else client.post(f"/{path}", json=body, headers=headers)
        )
        if response.status_code >= 400:
            raise OSError(f"HTTP {response.status_code}: {response.text}")
        return response.json()

    yield manager, http, calls, client
    pairing_routes.set_pairing_manager_getter(None)


def test_helper_pairs_with_the_code_from_its_log(tmp_path, host, caplog):
    manager, http, ssh_calls, client = host
    state = State(tmp_path / "helper", name="nvidia1")
    joiner = Joiner(state, lambda: CAPS, 8765, http=http, poll_seconds=0.01)

    with caplog.at_level(logging.INFO, logger="omlx_cuda_helper.pairing"):
        joiner.join("192.0.2.1", 8000, node_id="host-node")
    status_token = joiner._attempt["status_token"]
    code = caplog.messages[-1].split("PAIRING CODE ")[1][:6]
    pending = manager.pending_requests()[0]
    assert (pending["friendly_name"], pending["caps"]["control"]) == (
        "nvidia1",
        "agent",
    )

    # Unauthenticated and wrong-token status polls return 403.
    assert client.get(f"/api/cluster/pair/status/{state.node_id}").status_code == 403
    assert (
        client.get(
            f"/api/cluster/pair/status/{state.node_id}",
            headers={"X-Pair-Status-Token": "0" * 64},
        ).status_code
        == 403
    )

    with pytest.raises(Exception, match="code does not match"):
        manager.approve(state.node_id, "000000" if code != "000000" else "111111")
    manager.approve(state.node_id, code)
    _wait(lambda: "host-node" in state.hosts())

    # Both ends hold the same key and nothing touched SSH on the host.
    assert state.cluster_key("host-node") == manager.control_key(state.node_id)
    assert state.hosts()["host-node"]["name"] == "Studio"
    assert ssh_calls == []
    assert (state.root / "pairing-keys.json").stat().st_mode & 0o777 == 0o600

    # The package stays available to the helper's token until the TTL.
    repoll = client.get(
        f"/api/cluster/pair/status/{state.node_id}",
        headers={"X-Pair-Status-Token": status_token},
    )
    assert repoll.status_code == 200
    assert repoll.json()["state"] == "approved"
    assert "cluster_key_package" in repoll.json()


def test_helper_refuses_another_host_than_the_one_that_invited(tmp_path, host):
    _, http, _, _ = host
    joiner = Joiner(State(tmp_path / "helper"), lambda: CAPS, 8765, http=http)
    with pytest.raises(PairingError, match="not the oMLX that sent the invite"):
        joiner.join("192.0.2.1", 8000, node_id="someone-else")


def test_the_helper_advertises_its_reachable_addresses_when_it_asks_to_pair(tmp_path):
    sent: list[dict] = []

    def http(url, body=None, timeout=5.0):
        if url.endswith("/api/cluster/node_id"):
            return {"node_id": "host-node"}
        if url.endswith("/api/cluster/pair/request"):
            sent.append(body)
        return {}

    joiner = Joiner(
        State(tmp_path / "helper"),
        lambda: CAPS,
        8765,
        addresses=lambda: ["192.168.0.111"],
        http=http,
        poll_seconds=3600,
    )
    joiner.join("192.0.2.1", 8000)
    try:
        assert sent[0]["addrs"] == ["192.168.0.111"]
        assert sent[0]["http_port"] == 8765
    finally:
        joiner.cancel()


def test_the_helper_reports_its_wired_links(monkeypatch):
    addresses = [
        {"ifname": "lo", "flags": ["LOOPBACK", "UP", "LOWER_UP"], "addr_info": []},
        {
            "ifname": "enp5s0",
            "flags": ["UP", "LOWER_UP"],
            "addr_info": [
                {
                    "family": "inet",
                    "local": "192.168.1.230",
                    "prefixlen": 24,
                    "scope": "global",
                },
                {
                    "family": "inet6",
                    "local": "fe80::1",
                    "prefixlen": 64,
                    "scope": "link",
                },
            ],
        },
        {
            "ifname": "enp6s0",
            "flags": ["UP", "LOWER_UP"],
            "addr_info": [
                {
                    "family": "inet6",
                    "local": "fe80::2",
                    "prefixlen": 64,
                    "scope": "link",
                }
            ],
        },
        {"ifname": "enp7s0", "flags": ["UP", "NO-CARRIER"], "addr_info": []},
        {"ifname": "docker0", "flags": ["UP", "LOWER_UP"], "addr_info": []},
    ]
    monkeypatch.setattr(gpus, "_run", lambda *command: json.dumps(addresses))
    monkeypatch.setattr(gpus, "_speed", {"enp5s0": 1000, "enp6s0": 2500}.get)
    assert gpus.links() == [
        {
            "interface": "enp5s0",
            "ipv4": ["192.168.1.230/24"],
            "link_local": "fe80::1",
            "mbps": 1000,
        },
        {"interface": "enp6s0", "ipv4": [], "link_local": "fe80::2", "mbps": 2500},
    ]
    # A control connection over the cable names its address with the port.
    assert gpus.link_mbps("fe80::2%enp6s0") == 2500


def test_an_integrated_gpu_holds_its_layers_in_system_ram(monkeypatch):
    # nvidia-smi on a DGX Spark reports no memory for its GPU.
    rows = (
        "0, NVIDIA GB10, [N/A], [N/A], 1, 1\n"
        "1, NVIDIA RTX A6000, 49140, 48600, 4, 16\n"
    )
    monkeypatch.setattr(gpus, "_run", lambda *command: rows)
    monkeypatch.setattr(gpus, "memory", lambda: (128 << 30, 100 << 30))
    spark, card = gpus.gpus()
    # Its free memory leaves the OS 16 GiB, as the host's budget does.
    assert (spark["total"], spark["free"], spark["integrated"]) == (
        128 << 30,
        84 << 30,
        True,
    )
    assert (card["free"], card["integrated"]) == (48600 << 20, False)
    assert card["link_bps"] == pytest.approx(25.6e9)
    # A prompt goes back to the host before the OS loses its share.
    assert gpus.memory_limit(spark) == spark["free"]
    small = {"total": 10 << 30, "free": 9 << 30}
    assert gpus.memory_limit(small) == 7 << 30


def test_omlx_drives_the_helper_over_its_control_channel(monkeypatch):
    pytest.importorskip("omlx")
    from omlx.prefill_helper import agent, launcher

    # Short paths: the stages talk over Unix sockets.
    root = Path(tempfile.mkdtemp(prefix="och-", dir="/tmp"))
    key = bytes(range(32))
    state = State(root / "state", name="nvidia1")
    state.save_host("studio", {"cluster_key": key.hex(), "name": "Studio"})
    gpu = {"name": "NVIDIA RTX A6000", "total": 48 << 30, "free": 48 << 30}
    monkeypatch.setattr(
        gpus, "gpus", lambda only=None: [{"index": 0, **gpu}, {"index": 1, **gpu}]
    )
    cable = {"interface": "enp6s0", "ipv4": [], "link_local": "fe80::2", "mbps": 2500}
    monkeypatch.setattr(gpus, "links", lambda: [cable])
    monkeypatch.setitem(
        families.FAMILIES, "fake", families.Family(contract=7, module="fake_family")
    )
    worker = [sys.executable, str(Path(__file__).parent / "fake_worker.py")]
    supervisor = Supervisor(None, root / "run", worker=worker)
    # Every address: IPv4, and IPv6 for a cable that only has link-local.
    control = ControlServer(
        state, ModelStore(root / "models"), supervisor, {"fake": 7}, bind=""
    )
    control.start()
    me = SimpleNamespace(node_id="studio")
    monkeypatch.setattr(agent, "get_node_identity", lambda: me)
    monkeypatch.setattr(agent, "adapter_for", lambda t: SimpleNamespace(contract=7))
    target = agent.AgentTarget(
        state.node_id, "nvidia1", "127.0.0.1", "ethernet", control.port, key
    )
    try:
        info = agent.remote_info(target)
        assert info["budgets"] == [48 << 30, 48 << 30]
        assert info["reserve"] == RESERVE_BYTES
        assert info["contracts"] == {"fake": 7} and info["lending"] is None
        assert info["device"] == "2x NVIDIA RTX A6000"
        assert info["links"] == [cable]

        # Files cross in chunks and appear only when complete.
        model = root / "Model"
        model.mkdir()
        (model / "w.safetensors").write_bytes(os.urandom(70_000))
        (model / "config.json").write_bytes(b"{}")
        sizes = {"w.safetensors": 70_000, "config.json": 2}
        monkeypatch.setattr(agent, "_CHUNK_BYTES", 16_000)
        where = agent.locate_files(target, "Model", sizes)
        assert where["found"] is None and sorted(where["missing"]) == sorted(sizes)
        agent.copy_files(target, model, where["copy"], list(sizes))
        where = agent.locate_files(target, "Model", sizes)
        copied = Path(where["found"])
        assert (copied / "w.safetensors").read_bytes() == (
            model / "w.safetensors"
        ).read_bytes()
        with pytest.raises(launcher.LaunchError, match="unsafe name"):
            agent.locate_files(target, "../escape", {})
        # A file sits where the model folder should be: the helper says what
        # failed and keeps the connection.
        (root / "models" / "Blocked").write_bytes(b"")
        with pytest.raises(launcher.LaunchError, match="File exists"):
            agent.copy_files(target, model, "Blocked", ["config.json"])

        # The session starts on two GPU stages and answers on the data port,
        # which listens where the control connection came in, here over IPv6.
        target = replace(target, address="::1")
        process = agent.launch(
            target, str(copied), "fake", 6, host_name="Studio", warm_tokens=8
        )
        assert process.hello["layers"] == 6
        info = agent.remote_info(target)
        assert info["lending"] == {"host": "Studio", "model": "Model"}
        # What the session holds counts as free, up to each GPU's size.
        assert info["budgets"] == [48 << 30, 48 << 30]
        host = Upstream(
            socket.create_connection(("::1", process.port), timeout=10),
            process.token,
        )
        tokens = np.arange(3, 11, dtype=np.int32)
        host.submit(
            {"op": "job", "job_id": "j", "chunks": [8]},
            {"tokens": (tokens.reshape(1, -1), "int32")},
        )
        _, arrays = host.take("j", 0)
        assert arrays["b:h"][0].shape == (1, 8, 4) and "s:5.rows" in arrays
        # The copy a session runs from is never offered for deletion, and
        # neither is a folder the operator put there: only copies are.
        mine = root / "models" / "Mine"
        mine.mkdir()
        assert agent.list_copies(target)["copies"] == []
        agent.delete_copies(target, ["Model"])
        assert copied.is_dir()

        # The helper answers a stop once the workers are gone, so their GPU
        # memory is free for what the host asks next.
        procs = list(supervisor._session.procs)
        process.stop()
        assert supervisor.status() is None
        assert all(proc.poll() is not None for proc in procs)
        copies = agent.list_copies(target)["copies"]
        assert [copy["name"] for copy in copies] == ["Model"]
        agent.delete_copies(target, ["Model", "Mine"])
        assert not copied.exists() and mine.is_dir()

        # A lost GPU reaches the host with what nvidia-smi says.
        smi = "Failed to initialize NVML: Unknown Error"
        monkeypatch.setattr(gpus, "gpus", lambda only=None: [])
        monkeypatch.setattr(gpus, "_run", lambda *command: smi + "\n")
        info = agent.remote_info(target)
        assert (info["budgets"], info["gpu_error"]) == ([], smi)

        stranger = agent.AgentTarget(
            state.node_id, "nvidia1", "127.0.0.1", "ethernet", control.port, bytes(32)
        )
        with pytest.raises(launcher.LaunchError, match="Pair it again"):
            agent.remote_info(stranger)
    finally:
        supervisor.stop()
        control.stop()
        shutil.rmtree(root, ignore_errors=True)


def test_a_just_paired_helper_gets_time_to_take_its_key(monkeypatch):
    pytest.importorskip("omlx")
    from omlx.prefill_helper import agent, launcher

    root = Path(tempfile.mkdtemp(prefix="och-", dir="/tmp"))
    key = bytes(range(32))
    state = State(root / "state", name="nvidia1")
    supervisor = Supervisor(None, root / "run")
    control = ControlServer(state, ModelStore(root / "models"), supervisor, {})
    control.start()
    me = SimpleNamespace(node_id="studio")
    monkeypatch.setattr(agent, "get_node_identity", lambda: me)
    target = agent.AgentTarget(
        state.node_id,
        "nvidia1",
        "127.0.0.1",
        "ethernet",
        control.port,
        key,
        paired_at=time.time(),
    )
    # The helper polls for its key and saves it a moment after the approval.
    host = {"cluster_key": key.hex(), "name": "Studio"}
    threading.Timer(1.0, state.save_host, ("studio", host)).start()
    try:
        agent._connect(target).close()
        # Long after the pairing, a refusal is final.
        stale = replace(target, key=bytes(32), paired_at=0.0)
        with pytest.raises(launcher.LaunchError, match="did not accept"):
            agent._connect(stale)
    finally:
        control.stop()
        shutil.rmtree(root, ignore_errors=True)


def _post_json(url: str, payload: dict) -> tuple[int, dict[str, str]]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5.0) as response:
            response.read()
            return response.status, dict(response.headers.items())
    except urllib.error.HTTPError as error:
        error.read()
        return error.code, dict(error.headers.items())


def test_invite_endpoint_rate_limits_validates_and_protects_active_session(tmp_path):
    state = State(tmp_path / "helper", name="nvidia1")
    cancelled: list[str] = []
    pair_requests: list[str] = []

    def fake_http(url: str, body=None, timeout: float = 5.0, headers=None):
        if url.endswith("/node_id"):
            if ":18001/" in url:
                return {"node_id": "legit-host"}
            return {"node_id": "probe-peer"}
        if url.endswith("/pair/request"):
            pair_requests.append(url)
            return {"ok": True}
        if url.endswith("/pair/request/cancel"):
            cancelled.append(url)
            return {"ok": True}
        if "/pair/status/" in url:
            return {"state": "awaiting_approval"}
        raise AssertionError(f"unexpected url: {url}")

    joiner = Joiner(state, lambda: CAPS, 8765, http=fake_http, poll_seconds=0.05)

    def on_invite(node_id: str, address: str, port: int | None) -> None:
        if port is None:
            return
        with suppress(PairingError):
            joiner.join(address, port, node_id)

    discovery = Discovery(
        state,
        caps=lambda: CAPS,
        addresses=lambda: ["127.0.0.1"],
        control_port=lambda: 8851,
        on_invite=on_invite,
        allow_invites=True,
        bind="127.0.0.1",
        http_port=0,
    )
    discovery.start(mdns=False)
    try:
        # Discovery identity probe continues working normally.
        with urllib.request.urlopen(
            f"http://127.0.0.1:{discovery.http_port}/api/cluster/node_id", timeout=5.0
        ) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["node_id"] == state.node_id

        joiner.join("127.0.0.1", 18001, node_id="legit-host")
        legit_attempt = joiner._attempt
        assert legit_attempt is not None

        invite_url = f"http://127.0.0.1:{discovery.http_port}/api/cluster/pair/invited"
        results = [
            _post_json(invite_url, {"node_id": "probe-peer", "http_port": 18002})
            for _ in range(12)
        ]
        statuses = [status for status, _ in results]
        throttled = [(status, hdrs) for status, hdrs in results if status == 429]
        assert len(throttled) == 8
        assert statuses[4:] == [429] * 8
        assert all(hdrs.get("Retry-After") == "1" for _, hdrs in throttled)

        # Out-of-range ports and malformed fields always return HTTP 422.
        for bad_payload in (
            {"node_id": "probe-bad-port", "http_port": 99999},
            {"node_id": "probe-bad-port", "http_port": 0},
            {"node_id": "probe-bad-port", "http_port": -1},
            {"node_id": "probe-bad-port", "http_port": True},
            {"node_id": "probe-bad-port", "http_port": "8000"},
            {"node_id": "", "http_port": 8000},
            {"node_id": "   ", "http_port": 8000},
            {"node_id": "x" * 256, "http_port": 8000},
            {"node_id": 123, "http_port": 8000},
        ):
            status, _ = _post_json(invite_url, bad_payload)
            assert status == 422

        # Wait for any accepted invite thread to release its lock.
        _wait(lambda: not discovery._invite_lock.locked())
        assert cancelled == []
        assert pair_requests == ["http://127.0.0.1:18001/api/cluster/pair/request"]
        assert joiner._attempt is legit_attempt
        assert not legit_attempt["stop"].is_set()
    finally:
        joiner.cancel()
        discovery.stop()


def test_invite_endpoint_serializes_concurrent_invites(tmp_path):
    state = State(tmp_path / "helper", name="nvidia1")
    entered = threading.Event()
    release = threading.Event()
    calls: list[tuple[str, str, int | None]] = []

    def on_invite(node_id: str, address: str, port: int | None) -> None:
        calls.append((node_id, address, port))
        entered.set()
        release.wait(timeout=5.0)

    discovery = Discovery(
        state,
        caps=lambda: CAPS,
        addresses=lambda: ["127.0.0.1"],
        control_port=lambda: 8851,
        on_invite=on_invite,
        allow_invites=True,
        bind="127.0.0.1",
        http_port=0,
    )
    discovery.start(mdns=False)
    try:
        invite_url = f"http://127.0.0.1:{discovery.http_port}/api/cluster/pair/invited"
        status1, _ = _post_json(invite_url, {"node_id": "host-1", "http_port": 8000})
        assert status1 == 202
        assert entered.wait(timeout=5.0)

        status2, _ = _post_json(invite_url, {"node_id": "host-2", "http_port": 8001})
        assert status2 == 409
        assert len(calls) == 1

        release.set()
        _wait(lambda: not discovery._invite_lock.locked())

        status3, _ = _post_json(invite_url, {"node_id": "host-3", "http_port": 8002})
        assert status3 == 202
        _wait(lambda: len(calls) == 2 and not discovery._invite_lock.locked())
        assert calls == [("host-1", "127.0.0.1", 8000), ("host-3", "127.0.0.1", 8002)]
    finally:
        release.set()
        discovery.stop()


def test_invite_endpoint_rejects_unauthenticated_invites_by_default(tmp_path):
    state = State(tmp_path / "helper", name="nvidia1")
    invoked: list[tuple[str, str, int | None]] = []

    discovery = Discovery(
        state,
        caps=lambda: CAPS,
        addresses=lambda: ["127.0.0.1"],
        control_port=lambda: 8851,
        on_invite=lambda node_id, addr, port: invoked.append((node_id, addr, port)),
        bind="127.0.0.1",
        http_port=0,
    )
    discovery.start(mdns=False)
    try:
        invite_url = f"http://127.0.0.1:{discovery.http_port}/api/cluster/pair/invited"
        status, _ = _post_json(
            invite_url, {"node_id": "unauth-peer-marker", "http_port": 18002}
        )
        assert status == 403
        assert invoked == []
    finally:
        discovery.stop()


def test_invite_endpoint_closes_when_pairing_window_expires(tmp_path):
    state = State(tmp_path / "helper", name="nvidia1")
    window_open = True
    invoked: list[str] = []

    discovery = Discovery(
        state,
        caps=lambda: CAPS,
        addresses=lambda: ["127.0.0.1"],
        control_port=lambda: 8851,
        on_invite=lambda node_id, _addr, _port: invoked.append(node_id),
        allow_invites=lambda: window_open,
        bind="127.0.0.1",
        http_port=0,
    )
    discovery.start(mdns=False)
    try:
        invite_url = f"http://127.0.0.1:{discovery.http_port}/api/cluster/pair/invited"
        status_open, _ = _post_json(
            invite_url, {"node_id": "host-1", "http_port": 8000}
        )
        assert status_open == 202
        _wait(lambda: invoked == ["host-1"] and not discovery._invite_lock.locked())

        window_open = False
        status_closed, _ = _post_json(
            invite_url, {"node_id": "host-2", "http_port": 8001}
        )
        assert status_closed == 403
        assert invoked == ["host-1"]
    finally:
        discovery.stop()


def test_unwrap_cluster_key_enforces_pbkdf2_iteration_floor():
    key = bytes(range(32))
    code = "123456"
    salt = b"0123456789abcdef"

    def make_package(iterations: int) -> dict[str, object]:
        wrap_key = hashlib.pbkdf2_hmac(
            "sha256", code.encode(), salt, iterations, dklen=32
        )
        ciphertext = bytes(a ^ b for a, b in zip(key, wrap_key))
        tag = hmac.new(
            wrap_key, b"omlx-cluster-key-v1" + ciphertext, hashlib.sha256
        ).digest()
        return {
            "kdf": "PBKDF2-HMAC-SHA256",
            "iterations": iterations,
            "salt": base64.b64encode(salt).decode(),
            "ciphertext": base64.b64encode(ciphertext).decode(),
            "tag": base64.b64encode(tag).decode(),
        }

    assert unwrap_cluster_key(make_package(PBKDF2_ITERATIONS), code) == key
    for low_iterations in (1, 1000, PBKDF2_ITERATIONS - 1):
        with pytest.raises(PairingError, match="unsupported cluster-key wrap"):
            unwrap_cluster_key(make_package(low_iterations), code)


def test_cli_allow_pair_flag_defaults_closed_and_validates_window(monkeypatch):
    seen: list[int | None] = []

    def fake_serve(args):
        seen.append(args.allow_pair)
        return 0

    monkeypatch.setattr(cli, "serve", fake_serve)
    assert cli.main(["serve"]) == 0
    assert cli.main(["serve", "--allow-pair"]) == 0
    assert cli.main(["serve", "--allow-pair", "120"]) == 0
    assert seen == [None, cli.DEFAULT_PAIR_WINDOW_SECONDS, 120]

    for bad in ("0", "-10"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve", "--allow-pair", bad])
        assert exc.value.code == 2


def test_invite_rate_limiter_bounds_ip_table():
    limiter = _InviteRateLimiter(rate_per_second=0.5, burst=4, max_keys=8)
    for i in range(50):
        assert limiter.allow(f"192.0.2.{i}", now=100.0 + i * 0.01)
        assert len(limiter._buckets) <= 8


def test_joiner_protects_active_attempt_and_allows_refresh_or_expiry(tmp_path):
    state = State(tmp_path / "helper", name="nvidia1")
    cancelled: list[str] = []
    requests_sent: list[str] = []

    def fake_http(url: str, body=None, timeout: float = 5.0, headers=None):
        if url.endswith("/node_id"):
            if "192.0.2.1:8000" in url:
                return {"node_id": "host-a"}
            if "192.0.2.2:8000" in url:
                return {"node_id": "host-a"}
            return {"node_id": "host-b"}
        if url.endswith("/pair/request"):
            requests_sent.append(url)
            return {"ok": True}
        if url.endswith("/pair/request/cancel"):
            cancelled.append(url)
            return {"ok": True}
        if "/pair/status/" in url:
            return {"state": "awaiting_approval"}
        raise AssertionError(f"unexpected url: {url}")

    joiner = Joiner(state, lambda: CAPS, 8765, http=fake_http, poll_seconds=0.05)
    try:
        joiner.join("192.0.2.1", 8000, node_id="host-a")
        first = joiner._attempt
        assert first is not None

        # Different address (even with same node_id) cannot cancel active attempt.
        with pytest.raises(PairingError, match="already in progress"):
            joiner.join("192.0.2.2", 8000, node_id="host-a")
        # Same address with different node_id cannot cancel active attempt.
        with pytest.raises(PairingError, match="already in progress"):
            joiner.join("192.0.2.1", 8001, node_id="host-b")
        assert joiner._attempt is first
        assert cancelled == []

        # Same coordinator (same address and host_node_id) can refresh its code.
        joiner.join("192.0.2.1", 8000, node_id="host-a")
        second = joiner._attempt
        assert second is not None and second is not first
        assert first["stop"].is_set()
        assert len(cancelled) == 1

        # Once expired, a new host can start pairing.
        second["expires"] = time.monotonic() - 1.0
        joiner.join("192.0.2.3", 8002, node_id="host-b")
        third = joiner._attempt
        assert third is not None and third["host_node_id"] == "host-b"
        assert second["stop"].is_set()
        assert len(cancelled) == 2
        assert requests_sent == [
            "http://192.0.2.1:8000/api/cluster/pair/request",
            "http://192.0.2.1:8000/api/cluster/pair/request",
            "http://192.0.2.3:8002/api/cluster/pair/request",
        ]
    finally:
        joiner.cancel()


def test_pairing_invite_does_not_follow_redirects_to_internal_targets(tmp_path):
    target_hit = threading.Event()
    target_paths: list[str] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            target_paths.append(self.path)
            target_hit.set()
            body = json.dumps({"node_id": "marker-123"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    target_server = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = target_server.server_address[1]
    peer_hit = threading.Event()

    class RedirectPeerHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            peer_hit.set()
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/marker-123")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args) -> None:
            pass

    peer_server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectPeerHandler)
    peer_port = peer_server.server_address[1]

    state = State(tmp_path / "helper", name="nvidia1")
    joiner = Joiner(state, lambda: CAPS, 8765, poll_seconds=0.05)
    invite_errors: list[PairingError] = []

    def on_invite(node_id: str, address: str, port: int | None) -> None:
        if port is None:
            return
        try:
            joiner.join(address, port, node_id)
        except PairingError as error:
            invite_errors.append(error)

    discovery = Discovery(
        state,
        caps=lambda: CAPS,
        addresses=lambda: ["127.0.0.1"],
        control_port=lambda: 8851,
        on_invite=on_invite,
        allow_invites=True,
        bind="127.0.0.1",
        http_port=0,
    )

    for server in (target_server, peer_server):
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
    discovery.start(mdns=False)
    try:
        invite_url = f"http://127.0.0.1:{discovery.http_port}/api/cluster/pair/invited"
        status, _ = _post_json(
            invite_url, {"node_id": "marker-123", "http_port": peer_port}
        )
        assert status == 202
        assert peer_hit.wait(timeout=5.0)
        _wait(lambda: len(invite_errors) == 1 and not discovery._invite_lock.locked())
        assert not target_hit.is_set()
        assert target_paths == []

        with pytest.raises(PairingError, match="no oMLX answers"):
            joiner.join("127.0.0.1", peer_port, node_id="marker-123")
        assert not target_hit.is_set()
        assert target_paths == []
    finally:
        joiner.cancel()
        discovery.stop()
        peer_server.shutdown()
        peer_server.server_close()
        target_server.shutdown()
        target_server.server_close()


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("body", [None, {"node_id": "helper"}])
def test_pairing_http_blocks_all_redirect_statuses(status_code, body):
    target_hits: list[str] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            target_hits.append(f"GET {self.path}")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self) -> None:
            target_hits.append(f"POST {self.path}")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args) -> None:
            pass

    target_server = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = target_server.server_address[1]

    class RedirectHandler(BaseHTTPRequestHandler):
        def _redirect(self) -> None:
            self.send_response(status_code)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/secret")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self._redirect()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self._redirect()

        def log_message(self, format: str, *args) -> None:
            pass

    redirect_server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    redirect_port = redirect_server.server_address[1]

    for server in (target_server, redirect_server):
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http(
                f"http://127.0.0.1:{redirect_port}/api/cluster/node_id",
                body=body,
                timeout=5.0,
            )
        assert exc_info.value.code == status_code
        assert target_hits == []
    finally:
        redirect_server.shutdown()
        redirect_server.server_close()
        target_server.shutdown()
        target_server.server_close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://127.0.0.1:8000/api/cluster/node_id",
        "file:///etc/passwd",
        "ftp://127.0.0.1/api/cluster/node_id",
        "gopher://127.0.0.1:8000/_test",
        "http:///api/cluster/node_id",
        "/api/cluster/node_id",
        "",
    ],
)
def test_pairing_http_rejects_non_http_schemes(bad_url):
    with pytest.raises(ValueError, match="unsupported pairing URL"):
        _http(bad_url)


def test_pairing_http_allows_direct_http_200_json():
    class OkHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps({"node_id": "studio"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), OkHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = _http(
            f"http://127.0.0.1:{server.server_address[1]}/api/cluster/node_id"
        )
        assert result == {"node_id": "studio"}
    finally:
        server.shutdown()
        server.server_close()


def _send_framed_header(sock: socket.socket, payload: dict) -> None:
    header = json.dumps(payload).encode()
    sock.sendall(struct.pack("<I", len(header)) + header)


@pytest.mark.parametrize(
    "arrays",
    [
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [-1]}],
        [
            {"name": "a", "dtype": "u8", "np": "u1", "shape": [65536]},
            {"name": "b", "dtype": "u8", "np": "u1", "shape": [-65536]},
        ],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [True]}],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [False]}],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [1.0]}],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [1.5]}],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": 4}],
        {"not": "a list"},
    ],
)
def test_wire_recv_rejects_malformed_shapes(arrays):
    client, server = socket.socketpair()
    try:
        _send_framed_header(
            client, {"meta": {"op": "control", "v": 1}, "arrays": arrays}
        )
        with pytest.raises(wire.ProtocolError, match="malformed frame header"):
            wire.recv(server, max_bytes=0)
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize(
    "shape",
    [
        [1 << 32, 1 << 32],
        [],
    ],
)
def test_wire_recv_enforces_max_bytes_for_overflow_and_scalar_shapes(shape):
    client, server = socket.socketpair()
    try:
        _send_framed_header(
            client,
            {
                "meta": {"op": "control", "v": 1},
                "arrays": [{"name": "a", "dtype": "u8", "np": "u1", "shape": shape}],
            },
        )
        with pytest.raises(wire.ProtocolError, match="frame payload too large"):
            wire.recv(server, max_bytes=0)
    finally:
        client.close()
        server.close()


def test_wire_recv_accepts_valid_empty_zero_scalar_and_positive_shapes():
    client, server = socket.socketpair()
    try:
        wire.send(client, {"op": "empty"}, {})
        meta, arrays = wire.recv(server, max_bytes=0)
        assert meta == {"op": "empty"} and arrays == {}

        zero = np.empty((0,), dtype=np.uint8)
        wire.send(client, {"op": "zero"}, {"z": (zero, "uint8")})
        meta, arrays = wire.recv(server, max_bytes=0)
        assert meta == {"op": "zero"} and arrays["z"][0].shape == (0,)

        _send_framed_header(
            client,
            {
                "meta": {"op": "scalar"},
                "arrays": [{"name": "s", "dtype": "uint8", "np": "|u1", "shape": []}],
            },
        )
        client.sendall(b"\x07")
        meta, arrays = wire.recv(server, max_bytes=1)
        assert meta == {"op": "scalar"}
        assert arrays["s"][0].shape == () and int(arrays["s"][0]) == 7

        positive = np.arange(6, dtype=np.int32).reshape(2, 3)
        wire.send(client, {"op": "pos"}, {"p": (positive, "int32")})
        meta, arrays = wire.recv(server, max_bytes=positive.nbytes)
        assert meta == {"op": "pos"}
        np.testing.assert_array_equal(arrays["p"][0], positive)
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize(
    "arrays",
    [
        [
            {"name": "a", "dtype": "u8", "np": "u1", "shape": [65536]},
            {"name": "b", "dtype": "u8", "np": "u1", "shape": [-65536]},
        ],
        [{"name": "a", "dtype": "u8", "np": "u1", "shape": [1 << 32, 1 << 32]}],
    ],
)
def test_control_server_rejects_unauthenticated_invalid_shapes_immediately(
    tmp_path, arrays
):
    state = State(tmp_path / "state", name="nvidia1")
    supervisor = Supervisor(None, tmp_path / "run")
    control = ControlServer(
        state, ModelStore(tmp_path / "models"), supervisor, {}, bind="127.0.0.1"
    )
    control.start()
    try:
        with socket.create_connection(("127.0.0.1", control.port), timeout=5.0) as sock:
            _send_framed_header(
                sock, {"meta": {"op": "control", "v": 1}, "arrays": arrays}
            )
            sock.settimeout(0.8)
            assert sock.recv(1) == b""
    finally:
        control.stop()
