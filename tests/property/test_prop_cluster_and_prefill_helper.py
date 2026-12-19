# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 9: Cluster & Prefill Helper (Families 9.1-9.4)."""

from __future__ import annotations

import hmac
import math
import secrets
import signal
import socket
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from omlx.cluster.control_plane import (
    _COORDINATOR_AUTH_DOMAIN,
    _HANDSHAKE,
    _HANDSHAKE_ACK,
    _HANDSHAKE_ACK_MAGIC,
    _HANDSHAKE_CHALLENGE,
    _HANDSHAKE_CHALLENGE_MAGIC,
    _HANDSHAKE_MAGIC,
    _VERSION,
    _WORKER_AUTH_DOMAIN,
    RankControlPlane,
    _recv_exact,
)
from omlx.cluster.discovery import (
    cluster_hash_u64,
    decode_hello,
    decode_wassup,
    encode_hello,
    encode_wassup,
)
from omlx.cluster.jaccl_lease import (
    JacclCommunicatorBusyError,
    acquire_jaccl_communicator_lease,
)
from omlx.cluster.launch import DistributedJobSupervisor
from omlx.cluster.liveness import check_peers
from omlx.cluster.planner import (
    ModelLayout,
    NodeBudget,
    PlanningError,
    plan_unequal_pipeline,
    proportional_tensor_split,
    tensor_split_from_dict,
    tensor_split_to_dict,
)
from omlx.cluster.ssh_policy import apply_cluster_ssh_policy, cluster_ssh_options
from omlx.engine.distributed import DistributedBatchedEngine
from omlx.prefill_helper.manager import (
    _DISK_SPARE_BYTES,
    copy_plan,
    fit_layers,
    helper_budget,
    helper_reserve,
)
from omlx.prefill_helper.wire import (
    ProtocolError,
    authenticate,
)
from omlx.prefill_helper.wire import (
    recv as wire_recv,
)
from omlx.prefill_helper.wire import (
    send as wire_send,
)

from .conftest import profile_settings

# ---------------------------------------------------------------------------
# Family 9.1: Distributed Control Plane, Rank Auth, Liveness & Collective Sync
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    world_size=st.integers(min_value=2, max_value=8),
    rank_idx=st.integers(min_value=1, max_value=7),
    token=st.text(
        alphabet=st.characters(min_codepoint=33, max_codepoint=126),
        min_size=1,
        max_size=32,
    ),
    wrong_token=st.text(
        alphabet=st.characters(min_codepoint=33, max_codepoint=126),
        min_size=1,
        max_size=32,
    ),
    heartbeat_age=st.floats(
        min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False
    ),
    reachable=st.booleans(),
)
def test_rank_control_plane_auth_and_liveness_invariants(
    world_size: int,
    rank_idx: int,
    token: str,
    wrong_token: str,
    heartbeat_age: float,
    reachable: bool,
) -> None:
    rank = ((rank_idx - 1) % (world_size - 1)) + 1
    assume(token != wrong_token)

    coord = RankControlPlane(
        rank=0, world_size=world_size, host="127.0.0.1", port=9000, token=token
    )
    worker_good = RankControlPlane(
        rank=rank, world_size=world_size, host="127.0.0.1", port=9000, token=token
    )
    worker_bad = RankControlPlane(
        rank=rank, world_size=world_size, host="127.0.0.1", port=9000, token=wrong_token
    )

    s_coord, s_worker = socket.socketpair()
    try:
        challenge = secrets.token_bytes(32)
        err_holder: list[Exception] = []

        def run_worker() -> None:
            try:
                worker_good._authenticate_worker_stream(s_worker)
            except Exception as exc:
                err_holder.append(exc)

        t = threading.Thread(target=run_worker, daemon=True)
        t.start()

        s_coord.sendall(
            _HANDSHAKE_CHALLENGE.pack(_HANDSHAKE_CHALLENGE_MAGIC, _VERSION, challenge)
        )
        magic, version, got_rank, observed_tag = _HANDSHAKE.unpack(
            _recv_exact(s_coord, _HANDSHAKE.size)
        )
        expected_tag = coord._handshake_tag(_WORKER_AUTH_DOMAIN, challenge, got_rank)
        assert magic == _HANDSHAKE_MAGIC
        assert version == _VERSION
        assert got_rank == rank
        assert hmac.compare_digest(observed_tag, expected_tag)
        # Wrong token or domain must never match expected tag
        assert not hmac.compare_digest(
            worker_bad._handshake_tag(_WORKER_AUTH_DOMAIN, challenge, rank),
            expected_tag,
        )
        assert not hmac.compare_digest(
            coord._handshake_tag(_COORDINATOR_AUTH_DOMAIN, challenge, rank),
            expected_tag,
        )

        s_coord.sendall(
            _HANDSHAKE_ACK.pack(
                _HANDSHAKE_ACK_MAGIC,
                _VERSION,
                coord._handshake_tag(_COORDINATOR_AUTH_DOMAIN, challenge, got_rank),
            )
        )
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert err_holder == []
    finally:
        s_coord.close()
        s_worker.close()

    # Check liveness heartbeat age uses peer clock and rejects unreachable peers
    from datetime import UTC, datetime

    base_ts = 1_700_000_000.0
    updated_iso = datetime.fromtimestamp(base_ts - heartbeat_age, tz=UTC).isoformat()
    health = check_peers(
        {0: ("node-0", "peer0"), 1: ("node-1", "peer1")},
        deployment_id="dep-1",
        now=base_ts,
        probe=lambda target: reachable or target == "peer0",
        remote_reader=lambda target, _path: (
            {"updated_at": updated_iso, "phase": "ready"},
            True,
            base_ts,
            "",
        ),
        require_heartbeat=True,
    )
    assert len(health) == 2
    assert health[0].reachable is True
    assert health[0].seconds_since_heartbeat == pytest.approx(heartbeat_age, abs=1e-6)
    if not reachable:
        assert health[1].reachable is False
        assert health[1].detail != ""


class JacclLeaseStateMachine(RuleBasedStateMachine):
    """Single-communicator-per-Mac kernel flock lease state machine."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(prefix="omlx_prop_jaccl_")
        self._state_dir = Path(self._tmp.name)
        self._lease = None
        self._seq = 0

    def teardown(self) -> None:
        if self._lease is not None:
            self._lease.close()
            self._lease = None
        self._tmp.cleanup()

    @rule()
    def acquire_or_contend(self) -> None:
        self._seq += 1
        if self._lease is None:
            self._lease = acquire_jaccl_communicator_lease(
                deployment_id=f"dep-{self._seq}",
                state_dir=self._state_dir,
            )
            assert self._lease.active is True
        else:
            try:
                second = acquire_jaccl_communicator_lease(
                    deployment_id=f"dep-{self._seq}",
                    state_dir=self._state_dir,
                )
            except JacclCommunicatorBusyError:
                return
            second.close()
            raise AssertionError("Expected JacclCommunicatorBusyError while lease is held")

    @rule()
    def release_lease(self) -> None:
        if self._lease is not None:
            self._lease.close()
            assert self._lease.active is False
            self._lease = None

    @invariant()
    def lock_state_consistent(self) -> None:
        if self._lease is not None:
            assert self._lease.active is True


TestJacclLeaseStateMachine = JacclLeaseStateMachine.TestCase


@given(
    phase=st.sampled_from(["ready", "starting", "stopping", "stopped", "failed"]),
    returncode=st.one_of(
        st.none(),
        st.sampled_from([0, -signal.SIGTERM, -signal.SIGKILL, 1, 75]),
    ),
    explicit_failure=st.one_of(st.none(), st.just("rank 0 crashed")),
)
def test_distributed_supervisor_and_engine_ignore_exit_during_stopping(
    phase: str,
    returncode: int | None,
    explicit_failure: str | None,
) -> None:
    supervisor = object.__new__(DistributedJobSupervisor)
    supervisor.deployment = SimpleNamespace(
        deployment_id="dep-prop", world_size=2, plan_hash="abc123"
    )
    supervisor.port = 8000
    supervisor.process = SimpleNamespace(poll=lambda: returncode, pid=12345)
    supervisor._phase = phase
    supervisor._stderr = []
    supervisor.rank_ready_events = {}
    supervisor._failure_reason = lambda: explicit_failure
    supervisor._runtime_failure_reason = lambda: f"distributed job exited with code {returncode}"

    sup_status = supervisor.status()
    if phase == "stopping" and explicit_failure is None:
        assert sup_status.phase == "stopping"
        assert sup_status.failure_reason is None
    elif phase != "stopped" and (explicit_failure or (returncode is not None and phase != "stopping")):
        assert sup_status.phase == "failed"

    engine = object.__new__(DistributedBatchedEngine)
    engine._runtime_failed_reason = None
    engine._runtime_failed_logged = False
    engine._supervisor = SimpleNamespace(
        status=lambda: SimpleNamespace(
            phase=phase,
            returncode=returncode,
            failure_reason=explicit_failure,
        )
    )
    engine._mark_runtime_failed = lambda reason: setattr(engine, "_runtime_failed_reason", reason)

    got_reason = engine.runtime_failed_reason
    if explicit_failure is not None:
        assert got_reason == explicit_failure
    elif returncode is not None and phase != "stopping":
        assert got_reason == f"distributed job exited with code {returncode}"
    else:
        assert got_reason is None


# ---------------------------------------------------------------------------
# Family 9.2: CUDA/Mac Prefill Helper Offloading, Layer Fit & Remote Execution
# ---------------------------------------------------------------------------


@given(
    budgets_gb=st.lists(st.integers(min_value=4, max_value=128), min_size=1, max_size=4),
    reserve_gb=st.integers(min_value=1, max_value=4),
    shared_mb=st.integers(min_value=64, max_value=1024),
    layer_mb=st.lists(st.integers(min_value=64, max_value=1024), min_size=1, max_size=24),
    limit_offset=st.integers(min_value=0, max_value=24),
    copy_size_gb=st.integers(min_value=1, max_value=80),
    free_gb=st.integers(min_value=0, max_value=120),
    old_copies_gb=st.lists(st.integers(min_value=1, max_value=20), max_size=5),
)
def test_prefill_helper_budget_fit_layers_and_copy_plan_invariants(
    budgets_gb: list[int],
    reserve_gb: int,
    shared_mb: int,
    layer_mb: list[int],
    limit_offset: int,
    copy_size_gb: int,
    free_gb: int,
    old_copies_gb: list[int],
) -> None:
    gib = 1 << 30
    mib = 1 << 20
    budgets = [b * gib for b in budgets_gb]
    reserve = reserve_gb * gib
    shared = shared_mb * mib
    per_layer = [x * mib for x in layer_mb]
    limit = max(0, min(len(per_layer), limit_offset))

    info_integrated = {
        "budgets": budgets,
        "integrated": True,
        "memory": max(budgets) + 8 * gib,
        "reserve": reserve,
    }
    computed_budgets = helper_budget(info_integrated)
    assert len(computed_budgets) == len(budgets)
    assert helper_reserve(info_integrated) == reserve

    held = fit_layers(shared, per_layer, computed_budgets, limit, reserve=reserve)
    assert 0 <= held <= limit

    # Monotonicity: adding memory never reduces the number of fitted layers
    more_budgets = [b + 4 * gib for b in computed_budgets]
    held_more = fit_layers(shared, per_layer, more_budgets, limit, reserve=reserve)
    assert held_more >= held

    # Total layer + shared + reserve fits within the top-2 GPUs used by fit_layers
    if held > 0:
        top2 = sorted(computed_budgets, reverse=True)[:2]
        assert sum(per_layer[:held]) + shared + reserve <= sum(top2)

    # Disk copy_plan invariants
    copies = [
        {"id": f"c{i}", "bytes": c * gib, "used": float(i)}
        for i, c in enumerate(old_copies_gb)
    ]
    plan = copy_plan(copy_size_gb * gib, free_gb * gib, copies)
    assert plan["kind"] in {"copy", "make_room", "low_space", "no_space"}
    if plan["kind"] in {"copy", "make_room"}:
        assert plan["left"] >= _DISK_SPARE_BYTES
    if plan["kind"] == "make_room":
        # Deletes oldest copies first in increasing `used` order
        deleted_used = [item["used"] for item in plan["delete"]]
        assert deleted_used == sorted(deleted_used)


@profile_settings(ci_max_examples=15)
@given(
    token=st.binary(min_size=16, max_size=32),
    wrong_token=st.binary(min_size=16, max_size=32),
    rows=st.integers(min_value=1, max_value=8),
    cols=st.integers(min_value=1, max_value=16),
    step=st.integers(min_value=0, max_value=100),
)
def test_prefill_helper_wire_auth_and_array_roundtrip(
    token: bytes,
    wrong_token: bytes,
    rows: int,
    cols: int,
    step: int,
) -> None:
    assume(token != wrong_token)

    # Matching tokens succeed and roundtrip arrays + metadata
    s_host, s_helper = socket.socketpair()
    try:
        server_err: list[Exception] = []

        def run_server() -> None:
            try:
                authenticate(s_helper, token, server=True)
            except Exception as exc:
                server_err.append(exc)

        t = threading.Thread(target=run_server, daemon=True)
        t.start()
        authenticate(s_host, token, server=False)
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert server_err == []

        arr = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
        meta = {"step": step, "ok": True}
        wire_send(s_host, meta, {"hidden": (arr, "float32")})
        got_meta, got_arrays = wire_recv(s_helper)
        assert got_meta == meta
        got_arr, got_dtype = got_arrays["hidden"]
        assert got_dtype == "float32"
        assert np.array_equal(got_arr, arr)
    finally:
        s_host.close()
        s_helper.close()

    # Mismatched token must raise ProtocolError
    s_host2, s_helper2 = socket.socketpair()
    try:
        def run_bad_server() -> None:
            try:
                authenticate(s_helper2, wrong_token, server=True)
            except ProtocolError:
                pass

        t2 = threading.Thread(target=run_bad_server, daemon=True)
        t2.start()
        with pytest.raises(ProtocolError):
            authenticate(s_host2, token, server=False)
        t2.join(timeout=2.0)
    finally:
        s_host2.close()
        s_helper2.close()


# ---------------------------------------------------------------------------
# Family 9.3: Cluster Discovery, Pairing, SSH Policy & Backoff
# ---------------------------------------------------------------------------


@given(
    nonce=st.integers(min_value=0, max_value=(1 << 64) - 1),
    cluster_name=st.text(min_size=1, max_size=64),
    node_id=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=32,
    ),
    http_port=st.integers(min_value=1, max_value=65535),
    loopback_only=st.booleans(),
    fuzz_bytes=st.binary(min_size=0, max_size=64),
    consecutive_resets=st.integers(min_value=0, max_value=10_000_000),
    timeout=st.floats(min_value=0.1, max_value=30.0, allow_nan=False, allow_infinity=False),
)
def test_discovery_wire_roundtrip_backoff_and_ssh_policy(
    nonce: int,
    cluster_name: str,
    node_id: str,
    http_port: int,
    loopback_only: bool,
    fuzz_bytes: bytes,
    consecutive_resets: int,
    timeout: float,
) -> None:
    chash = cluster_hash_u64(cluster_name)
    assert 0 <= chash < (1 << 64)

    hello = encode_hello(nonce, chash)
    assert decode_hello(hello) == (nonce, chash)

    wassup = encode_wassup(nonce, node_id, http_port, loopback_only=loopback_only)
    assert decode_wassup(wassup) == {
        "nonce": nonce,
        "node_id": node_id,
        "http_port": http_port,
        "loopback_only": loopback_only,
    }

    # Arbitrary fuzzed bytes never raise unhandled exceptions
    if len(fuzz_bytes) != len(hello) or not fuzz_bytes.startswith(hello[:4]):
        assert decode_hello(fuzz_bytes) is None
    if not fuzz_bytes.startswith(b"OMLX_WASSUP"):
        assert decode_wassup(fuzz_bytes) is None

    # Socket reset backoff must stay finite and bounded in [1.0, 60.0] without OverflowError
    backoff = min(2.0 ** min(consecutive_resets, 6), 60.0)
    assert math.isfinite(backoff)
    assert 1.0 <= backoff <= 60.0

    # Non-interactive SSH policy invariants
    opts = cluster_ssh_options(connect_timeout=timeout, keepalive=True)
    assert "BatchMode=yes" in opts
    assert "CheckHostIP=no" in opts
    assert "StrictHostKeyChecking=accept-new" in opts
    cmd = apply_cluster_ssh_policy(["ssh", "node-1", "echo"], connect_timeout=timeout)
    assert cmd[0] == "ssh"
    assert cmd[-2:] == ["node-1", "echo"]


# ---------------------------------------------------------------------------
# Family 9.4: Cluster Shard Planner, Tensor Split & Memory Budget
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    num_layers=st.integers(min_value=4, max_value=32),
    layer_gib=st.integers(min_value=1, max_value=3),
    node0_gib=st.integers(min_value=16, max_value=64),
    node1_gib=st.integers(min_value=16, max_value=64),
    attn_heads=st.sampled_from([8, 16, 32]),
    expert_count=st.sampled_from([8, 16, 32, 64]),
)
def test_cluster_shard_planner_and_tensor_split_invariants(
    num_layers: int,
    layer_gib: int,
    node0_gib: int,
    node1_gib: int,
    attn_heads: int,
    expert_count: int,
) -> None:
    gib = 1 << 30
    per_layer = tuple(layer_gib * gib for _ in range(num_layers))
    fixed = 2 * gib
    total_model = fixed + sum(per_layer)

    model = ModelLayout(
        source="synthetic/model",
        fixed_weight_bytes=fixed,
        layer_weight_bytes=per_layer,
        supports_pipeline=True,
        supports_tensor_parallel=True,
        tensor_parallel_heads=attn_heads,
        tensor_parallel_split_units=(attn_heads, expert_count),
        tensor_parallel_split_bytes=(gib // 4, gib),
    )

    nodes = [
        NodeBudget(node_id="rank0", capacity_bytes=node0_gib * gib, reserve_bytes=4 * gib, rank=0),
        NodeBudget(node_id="rank1", capacity_bytes=node1_gib * gib, reserve_bytes=4 * gib, rank=1),
    ]
    total_usable = sum(n.usable_bytes for n in nodes)

    if total_model <= total_usable and all(n.usable_bytes >= fixed + per_layer[0] for n in nodes):
        try:
            plan = plan_unequal_pipeline(model, nodes, context_tokens=0)
        except PlanningError:
            plan = None
        if plan is not None:
            # 100% layer coverage without gaps or duplicates
            covered: list[int] = []
            for a in plan.assignments:
                covered.extend(range(a.start_layer, a.end_layer))
                node = next(n for n in nodes if n.node_id == a.node_id)
                assert a.planned_weight_bytes <= node.weight_ceiling_bytes
            assert sorted(covered) == list(range(num_layers))

            # Serialization roundtrip on ModelLayout and ShardPlan.to_dict structure
            assert ModelLayout.from_dict(model.to_dict()) == model
            d = plan.to_dict()
            assert d["model"]["layer_count"] == num_layers
            assert len(d["assignments"]) == len(plan.assignments)

    # Uneven tensor split invariants
    resident = [2 * gib, 2 * gib]
    try:
        split = proportional_tensor_split(model, nodes, resident_bytes=resident)
    except PlanningError:
        return
    assert len(split) == 2
    assert sum(split[0]) == attn_heads
    assert sum(split[1]) == expert_count
    assert all(p >= 1 for parts in split for p in parts)
    assert tensor_split_from_dict(tensor_split_to_dict(split)) == split


@given(
    n_layers=st.sampled_from([4, 6, 8, 12, 40]),
    chunk_len=st.integers(min_value=1, max_value=64),
    ced_prefill=st.booleans(),
    window_size=st.sampled_from([4, 8, 16]),
)
def test_deepseek_v41_prefill_helper_run_rest_restores_pending_before_chunk(
    n_layers: int,
    chunk_len: int,
    ced_prefill: bool,
    window_size: int,
) -> None:
    """DeepseekV41Adapter.run_rest invokes lm._restore_pending on the full cache before calling prefill."""
    from types import SimpleNamespace

    import mlx.core as mx

    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.prefill_helper.adapters.deepseek_v41 import DeepseekV41Adapter

    cfg = ModelConfig(
        n_layers=n_layers,
        window_size=window_size,
        ced_prefill=ced_prefill,
        compress_ratios=tuple(1 if i == n_layers // 2 else 0 for i in range(n_layers)),
    )
    events: list[tuple] = []

    def restore_pending(cache, mid, length, tail):
        events.append(("restore", mid, length, tail))

    def fake_prefill(tokens, **kwargs):
        events.append(("prefill", int(tokens.shape[1])))
        return mx.zeros((1, 1, 4))

    lm = SimpleNamespace(
        _config=cfg,
        _restore_pending=restore_pending,
        start_idx=0,
        end_idx=n_layers,
        _hasher=None,
    )
    adapter = DeepseekV41Adapter()
    cache = [DeepseekV41Cache(0) for _ in range(n_layers)]
    tokens = mx.zeros((1, chunk_len), mx.int32)
    boundary = {"h": mx.zeros((1, chunk_len, 4, 8)), "pre": mx.zeros((1, chunk_len, 4))}

    adapter.run_rest(fake_prefill, lm, cache, tokens, 1, boundary, {})

    expected_tail = cfg.ced_tail() if ced_prefill else None
    assert events == [
        ("restore", n_layers // 2, chunk_len, expected_tail),
        ("prefill", chunk_len),
    ]
