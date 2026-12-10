# SPDX-License-Identifier: Apache-2.0
"""GPU-free cross-package contract tests between omlx and omlx-cuda-helper."""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

CUDA_HELPER_ROOT = Path(__file__).resolve().parents[1] / "apps" / "omlx-cuda-helper"
if not CUDA_HELPER_ROOT.is_dir():
    pytest.skip("apps/omlx-cuda-helper not present", allow_module_level=True)

if str(CUDA_HELPER_ROOT) not in sys.path:
    sys.path.insert(0, str(CUDA_HELPER_ROOT))

from omlx.patches.deepseek_v41.config import ModelConfig as HostDSV41Config  # noqa: E402
from omlx.prefill_helper import wire as host_wire  # noqa: E402
from omlx_cuda_helper import wire as helper_wire  # noqa: E402
from omlx_cuda_helper.families.deepseek_v41 import (  # noqa: E402
    config as helper_dsv41_config,
)


def _tcp_pair() -> tuple[socket.socket, socket.socket]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    server, _ = listener.accept()
    listener.close()
    client.settimeout(5.0)
    server.settimeout(5.0)
    return client, server


def _send_raw_header(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


@pytest.mark.parametrize(
    ("cluster_key", "session"),
    [
        (b"\x00" * 32, b"\x01" * 16),
        (b"shared-pairing-key", b"session-id-42"),
        (bytes(range(32)), bytes(range(16, 32))),
    ],
)
def test_control_key_and_data_token_match(cluster_key: bytes, session: bytes) -> None:
    assert host_wire.control_key(cluster_key) == helper_wire.control_key(cluster_key)
    assert host_wire.data_token(cluster_key, session) == helper_wire.data_token(
        cluster_key, session
    )


@pytest.mark.parametrize(
    ("sender", "receiver"),
    [
        (host_wire, helper_wire),
        (helper_wire, host_wire),
    ],
)
def test_cross_implementation_framing_roundtrip(sender: Any, receiver: Any) -> None:
    a, b = socket.socketpair()
    try:
        meta = {"op": "chunk", "job_id": "j1", "index": 3, "nested": {"ok": True}}
        # Include non-contiguous slice, bfloat16-as-uint16, int64, and zero-length array.
        base = np.arange(12, dtype=np.float32).reshape(3, 4)
        arrays = {
            "h": (base[:, ::2], "float32"),
            "bf16": (np.array([[0x3F80, 0x4000]], dtype=np.uint16), "bfloat16"),
            "ids": (np.array([1, 2, 3], dtype=np.int64), "int64"),
            "empty": (np.empty((1, 0, 4), dtype=np.float16), "float16"),
        }
        error: list[BaseException] = []

        def run_send() -> None:
            try:
                sender.send(a, meta, arrays)
            except BaseException as exc:  # pragma: no cover - surfaced below
                error.append(exc)

        thread = threading.Thread(target=run_send, daemon=True)
        thread.start()
        got_meta, got_arrays = receiver.recv(b)
        thread.join(timeout=5.0)
        assert not error
        assert got_meta == meta
        assert set(got_arrays) == set(arrays)
        for name, (expected_data, expected_dtype) in arrays.items():
            got_data, got_dtype = got_arrays[name]
            assert got_dtype == expected_dtype
            assert got_data.shape == expected_data.shape
            assert got_data.dtype == expected_data.dtype
            assert np.array_equal(got_data, expected_data)
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize(
    ("client_mod", "server_mod"),
    [
        (host_wire, helper_wire),
        (helper_wire, host_wire),
    ],
)
def test_cross_implementation_authenticate(client_mod: Any, server_mod: Any) -> None:
    key = host_wire.control_key(b"test-cluster-key")
    a, b = socket.socketpair()
    try:
        server_error: list[BaseException] = []

        def run_server() -> None:
            try:
                server_mod.authenticate(b, key, server=True)
            except BaseException as exc:
                server_error.append(exc)

        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        client_mod.authenticate(a, key, server=False)
        thread.join(timeout=5.0)
        assert not server_error
    finally:
        a.close()
        b.close()

    # Mismatched keys must fail on both ends with ProtocolError.
    a, b = socket.socketpair()
    try:
        server_error = []

        def run_server_bad() -> None:
            try:
                server_mod.authenticate(b, key, server=True)
            except BaseException as exc:
                server_error.append(exc)

        thread = threading.Thread(target=run_server_bad, daemon=True)
        thread.start()
        with pytest.raises(client_mod.ProtocolError):
            client_mod.authenticate(a, b"wrong-key", server=False)
        thread.join(timeout=5.0)
        assert len(server_error) == 1
        assert isinstance(server_error[0], server_mod.ProtocolError)
    finally:
        a.close()
        b.close()

    # Reflected nonce/answer must fail because roles ("host" vs "helper") are bound.
    a, b = socket.socketpair()
    try:
        def echo_peer() -> None:
            try:
                nonce = b.recv(32)
                b.sendall(nonce)
                answer = b.recv(32)
                b.sendall(answer)
            except OSError:
                pass

        thread = threading.Thread(target=echo_peer, daemon=True)
        thread.start()
        with pytest.raises(client_mod.ProtocolError):
            client_mod.authenticate(a, key, server=False)
        thread.join(timeout=5.0)
    finally:
        a.close()
        b.close()


def test_tune_sets_matching_socket_options() -> None:
    client, server = _tcp_pair()
    try:
        host_wire.tune(client)
        helper_wire.tune(server)

        assert client.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        assert server.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        assert client.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        assert server.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        assert client.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) == (
            server.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        )
        assert client.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF) == (
            server.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        )

        idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(
            socket, "TCP_KEEPALIVE", None
        )
        for option, expected in (
            (idle, 10),
            (getattr(socket, "TCP_KEEPINTVL", None), 5),
            (getattr(socket, "TCP_KEEPCNT", None), 3),
        ):
            if option is not None:
                assert client.getsockopt(socket.IPPROTO_TCP, option) == expected
                assert server.getsockopt(socket.IPPROTO_TCP, option) == expected
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize("wire_mod", [host_wire, helper_wire])
def test_max_bytes_and_max_header_rejection(wire_mod: Any) -> None:
    # Payload at exact limit succeeds; payload above limit raises ProtocolError.
    a, b = socket.socketpair()
    try:
        payload = {"x": (np.zeros(4, dtype=np.float32), "float32")}  # 16 bytes
        wire_mod.send(a, {"op": "ok"}, payload)
        meta, arrays = wire_mod.recv(b, max_bytes=16)
        assert meta == {"op": "ok"}
        assert arrays["x"][0].nbytes == 16

        wire_mod.send(a, {"op": "big"}, payload)
        with pytest.raises(wire_mod.ProtocolError, match="payload too large"):
            wire_mod.recv(b, max_bytes=15)
    finally:
        a.close()
        b.close()

    # Header above max_header raises ProtocolError.
    a, b = socket.socketpair()
    try:
        _send_raw_header(a, b"{}" * 20)
        with pytest.raises(wire_mod.ProtocolError, match="header too large"):
            wire_mod.recv(b, max_header=16)
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("wire_mod", [host_wire, helper_wire])
@pytest.mark.parametrize(
    "raw_header",
    [
        b"not-json",
        b"[1, 2, 3]",
        json.dumps({"arrays": []}).encode(),
        json.dumps({"meta": {}}).encode(),
        json.dumps({"meta": "not-a-dict", "arrays": []}).encode(),
        json.dumps({"meta": {}, "arrays": [{"name": "x"}]}).encode(),
        json.dumps(
            {
                "meta": {},
                "arrays": [{"name": "x", "dtype": "f32", "np": "bogus", "shape": [1]}],
            }
        ).encode(),
    ],
)
def test_malformed_header_rejected(wire_mod: Any, raw_header: bytes) -> None:
    a, b = socket.socketpair()
    try:
        _send_raw_header(a, raw_header)
        with pytest.raises(wire_mod.ProtocolError, match="malformed frame header"):
            wire_mod.recv(b)
    finally:
        a.close()
        b.close()


def _base_dsv41_raw(**text_overrides: Any) -> dict[str, Any]:
    text: dict[str, Any] = {
        "vocab_size": 129280,
        "hidden_size": 1024,
        "moe_intermediate_size": 1024,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "head_dim": 128,
        "qk_rope_head_dim": 32,
        "o_groups": 8,
        "index_head_dim": 64,
        "compress_ratios": [0, 2, 2, 1, 1, 0],
        "kv_source_layer_ids": [1, 3],
        "index_source_layer_ids": [1, 3],
    }
    text.update(text_overrides)
    return {
        "model_type": "deepseek_v41",
        "omlx_deepseek_v41": {"version": 1},
        "text_config": text,
    }


def test_deepseek_v41_shared_field_defaults_match() -> None:
    host_defaults = HostDSV41Config()
    helper_defaults = helper_dsv41_config.Config()
    host_names = {f.name for f in fields(HostDSV41Config)}
    helper_names = {f.name for f in fields(helper_dsv41_config.Config)}
    shared = sorted(host_names & helper_names)
    assert len(shared) >= 40
    for name in shared:
        assert getattr(helper_defaults, name) == getattr(host_defaults, name), name


def test_deepseek_v41_alias_keys_match() -> None:
    aliased_overrides = {
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_experts_per_tok": 3,
        "scoring_func": "sigmoid",
        "routed_scaling_factor": 2.5,
        "qk_rope_head_dim": 16,
        "rms_norm_eps": 1e-6,
        "sliding_window": 64,
        "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1],
        "candidate_source_layer_id": 1,
        "engram_pad_token_id": 7,
        "compress_ratios": [0, 2, 2, 0],
        "rope_scaling": {
            "original_max_position_embeddings": 8192,
            "factor": 16,
            "beta_fast": 64,
            "beta_slow": 2,
        },
    }
    assert set(helper_dsv41_config._ALIASES).issubset(aliased_overrides)
    raw = _base_dsv41_raw(**aliased_overrides)
    host_cfg = HostDSV41Config.from_dict(raw)
    helper_cfg = helper_dsv41_config.parse_config(raw)

    shared = sorted(
        {f.name for f in fields(HostDSV41Config)}
        & {f.name for f in fields(helper_dsv41_config.Config)}
    )
    for name in shared:
        host_val = getattr(host_cfg, name)
        helper_val = getattr(helper_cfg, name)
        if isinstance(host_val, list):
            host_val = tuple(host_val)
        assert helper_val == host_val, name


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_experts_per_tok": 0},
        {"num_experts_per_tok": 9, "n_routed_experts": 8},
        {"compress_ratios": [0, 2, 2]},
        {"num_attention_heads": 10, "o_groups": 8},
        {"head_dim": 48},
        {"index_head_dim": 48},
        {"n_shared_experts": 2},
        {"qk_rope_head_dim": 31},
        {"qk_rope_head_dim": 96, "index_head_dim": 64},
        {"compress_ratios": [0, 2, 1, 1, 1, 0], "kv_source_layer_ids": [1]},
        {"engram_layer_ids": [1, 2], "engram_num_embeddings": [100]},
    ],
)
def test_deepseek_v41_validation_rules_match(overrides: dict[str, Any]) -> None:
    raw = _base_dsv41_raw(**overrides)
    with pytest.raises(ValueError):
        HostDSV41Config.from_dict(raw)
    with pytest.raises(ValueError):
        helper_dsv41_config.parse_config(raw)
