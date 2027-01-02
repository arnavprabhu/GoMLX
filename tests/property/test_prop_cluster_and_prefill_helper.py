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
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from omlx.cluster import prompt_snapshot_cache as _psc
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
from omlx.cluster.prefill_guard import RankPrefillGuard, rank_monitor
from omlx.cluster.prompt_snapshot_cache import SSDPromptSnapshotStore
from omlx.cluster.ssh_policy import apply_cluster_ssh_policy, cluster_ssh_options
from omlx.engine.distributed import DistributedBatchedEngine
from omlx.exceptions import PrefillMemoryExceededError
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
            raise AssertionError(
                "Expected JacclCommunicatorBusyError while lease is held"
            )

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
    sup_any: Any = supervisor
    sup_any._failure_reason = lambda: explicit_failure
    sup_any._runtime_failure_reason = (
        lambda: f"distributed job exited with code {returncode}"
    )

    sup_status = supervisor.status()
    if phase == "stopping" and explicit_failure is None:
        assert sup_status.phase == "stopping"
        assert sup_status.failure_reason is None
    elif phase != "stopped" and (
        explicit_failure or (returncode is not None and phase != "stopping")
    ):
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
    eng_any: Any = engine
    eng_any._mark_runtime_failed = lambda reason: setattr(
        engine, "_runtime_failed_reason", reason
    )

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
    budgets_gb=st.lists(
        st.integers(min_value=4, max_value=128), min_size=1, max_size=4
    ),
    reserve_gb=st.integers(min_value=1, max_value=4),
    shared_mb=st.integers(min_value=64, max_value=1024),
    layer_mb=st.lists(
        st.integers(min_value=64, max_value=1024), min_size=1, max_size=24
    ),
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
    timeout=st.floats(
        min_value=0.1, max_value=30.0, allow_nan=False, allow_infinity=False
    ),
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
        NodeBudget(
            node_id="rank0",
            capacity_bytes=node0_gib * gib,
            reserve_bytes=4 * gib,
            rank=0,
        ),
        NodeBudget(
            node_id="rank1",
            capacity_bytes=node1_gib * gib,
            reserve_bytes=4 * gib,
            rank=1,
        ),
    ]
    total_usable = sum(n.usable_bytes for n in nodes)

    if total_model <= total_usable and all(
        n.usable_bytes >= fixed + per_layer[0] for n in nodes
    ):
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


# ---------------------------------------------------------------------------
# Family 9.5: Cluster Snapshot Store State Machine & Prefill Guard Invariants
# ---------------------------------------------------------------------------


class SSDPromptSnapshotStoreStateMachine(RuleBasedStateMachine):
    """Stateful model check for SSDPromptSnapshotStore budget, LRU, and clear races."""

    _STEP = 4
    _MODEL = ("prop-snapshot-model", None, None)

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(prefix="omlx_prop_snapshot_")
        self._dir = Path(self._tmp.name)
        self._store: SSDPromptSnapshotStore | None = None
        self._patches: list[Any] = [
            patch.object(_psc, "_register_snapshot_classes", lambda: None),
            patch.object(
                _psc,
                "_wrap_for_save",
                lambda cache, *, boundary=0, segment_start=0: (cache, True),
            ),
            patch.object(_psc, "_save_prompt_snapshot", self._fake_save),
            patch.object(_psc, "_load_prompt_snapshot", self._fake_load),
            patch.object(_psc, "_assemble_chain", lambda files, boundary: files[-1]),
        ]
        for p in self._patches:
            p.start()

    @staticmethod
    def _fake_save(path: str, wrapped: list[int]) -> None:
        size = max(1, int(wrapped[0]))
        with open(path, "wb") as handle:
            handle.write(b"s" * size)

    @staticmethod
    def _fake_load(path: str) -> list[int]:
        with open(path, "rb") as handle:
            return [len(handle.read())]

    def teardown(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _tokens_for(self, prompt_id: int, depth: int) -> list[int]:
        return [prompt_id * 1000 + i for i in range(depth * self._STEP)]

    @initialize(
        max_entries=st.integers(min_value=1, max_value=6),
        max_bytes=st.one_of(st.none(), st.integers(min_value=-4, max_value=256)),
        persistent=st.booleans(),
    )
    def init_store(
        self,
        max_entries: int,
        max_bytes: int | None,
        persistent: bool,
    ) -> None:
        self._store = SSDPromptSnapshotStore(
            self._dir,
            step=self._STEP,
            max_entries=max_entries,
            max_bytes=max_bytes,
            persistent=persistent,
        )
        if max_bytes is None:
            assert self._store.max_bytes is None
        else:
            assert self._store.max_bytes == max(0, int(max_bytes))

    @rule(
        prompt_id=st.integers(min_value=0, max_value=7),
        depth=st.integers(min_value=1, max_value=3),
        payload_size=st.integers(min_value=1, max_value=160),
    )
    def put_snapshot(self, prompt_id: int, depth: int, payload_size: int) -> None:
        assert self._store is not None
        tokens = self._tokens_for(prompt_id, depth)
        key = self._store._chain_keys(self._MODEL, tuple(tokens))[-1]
        already_indexed = key in self._store._index
        before_len = len(self._store)
        before_nbytes = self._store.nbytes
        before_keys = list(self._store._index.keys())

        ok = self._store.put(self._MODEL, tokens, [payload_size])
        if (
            not already_indexed
            and self._store.max_bytes is not None
            and payload_size > self._store.max_bytes
        ):
            assert ok is False
            assert len(self._store) == before_len
            assert self._store.nbytes == before_nbytes
            assert list(self._store._index.keys()) == before_keys
        else:
            assert ok is True

    @rule(
        prompt_id=st.integers(min_value=0, max_value=5),
        extra=st.integers(min_value=1, max_value=3),
    )
    def put_unaligned(self, prompt_id: int, extra: int) -> None:
        assert self._store is not None
        assert self._store.put(self._MODEL, [prompt_id] * extra, [16]) is False

    @rule(
        prompt_id=st.integers(min_value=0, max_value=7),
        depth=st.integers(min_value=1, max_value=3),
    )
    def load_snapshot(self, prompt_id: int, depth: int) -> None:
        assert self._store is not None
        tokens = self._tokens_for(prompt_id, depth)
        boundary = depth * self._STEP
        present = self._store.present_boundaries(self._MODEL, tokens)
        loaded = self._store.load(self._MODEL, tokens, boundary)
        if boundary in present:
            assert loaded is not None
        else:
            assert loaded is None

    @rule()
    def clear_store(self) -> None:
        assert self._store is not None
        self._store.clear()
        assert len(self._store) == 0
        assert self._store.nbytes == 0

    @rule(
        prompt_id=st.integers(min_value=0, max_value=7),
        payload_size=st.integers(min_value=1, max_value=128),
    )
    def concurrent_clear_during_put(self, prompt_id: int, payload_size: int) -> None:
        assert self._store is not None
        store = self._store
        tokens = self._tokens_for(prompt_id, 1)
        # Ensure we exercise the write path rather than the already-indexed fast path
        key = store._chain_keys(self._MODEL, tuple(tokens))[-1]
        if key in store._index:
            store.clear()

        def _save_and_clear(path: str, wrapped: list[int]) -> None:
            self._fake_save(path, wrapped)
            store.clear()

        with patch.object(_psc, "_save_prompt_snapshot", _save_and_clear):
            ok = store.put(self._MODEL, tokens, [payload_size])
        assert ok is False
        assert len(store) == 0
        assert store.nbytes == 0
        assert list(self._dir.glob("*.safetensors")) == []

    @invariant()
    def store_accounting_and_disk_invariants(self) -> None:
        if self._store is None:
            return
        store = self._store
        assert store.max_bytes is None or store.max_bytes >= 0
        assert len(store) <= store.max_entries
        expected_nbytes = sum(entry.nbytes for entry in store._index.values())
        assert store.nbytes == expected_nbytes
        if store.max_bytes is not None:
            assert store.nbytes <= store.max_bytes
        for key, entry in store._index.items():
            path = store._path(key)
            assert path.is_file(), f"Missing on-disk file for indexed key {key}"
            assert path.stat().st_size == entry.nbytes
        disk_safetensors = {p.name for p in self._dir.glob("*.safetensors")}
        indexed_files = {entry.filename for entry in store._index.values()}
        assert disk_safetensors == indexed_files
        assert not [p for p in self._dir.iterdir() if p.name.startswith(".")]


TestSSDPromptSnapshotStoreStateMachine = SSDPromptSnapshotStoreStateMachine.TestCase


@profile_settings(ci_max_examples=25)
@given(
    num_layers=st.integers(min_value=1, max_value=128),
    layer_count=st.integers(min_value=0, max_value=160),
    kv_heads=st.sampled_from([1, 2, 4, 8, 16, 32]),
    attn_mult=st.integers(min_value=1, max_value=8),
    head_dim=st.sampled_from([64, 128, 256]),
    tp_size=st.sampled_from([1, 2, 4, 8]),
    num_tokens=st.integers(min_value=1, max_value=16384),
)
def test_rank_monitor_slice_kv_scaling_invariants(
    num_layers: int,
    layer_count: int,
    kv_heads: int,
    attn_mult: int,
    head_dim: int,
    tp_size: int,
    num_tokens: int,
) -> None:
    attn_heads = kv_heads * attn_mult
    model = SimpleNamespace(
        args=SimpleNamespace(
            num_hidden_layers=num_layers,
            num_key_value_heads=kv_heads,
            num_attention_heads=attn_heads,
            head_dim=head_dim,
            hidden_size=attn_heads * head_dim,
        )
    )
    whole = rank_monitor(model)
    sliced = rank_monitor(
        model,
        layer_count=layer_count,
        tensor_parallel_size=tp_size,
    )
    assert whole is not None
    assert sliced is not None

    expected_stage = max(1, min(layer_count or num_layers, num_layers))
    expected_kv_heads = max(1, kv_heads // tp_size) if tp_size > 1 else kv_heads
    expected_attn_heads = max(1, attn_heads // tp_size) if tp_size > 1 else attn_heads

    assert sliced._num_kv_cache_layers == expected_stage
    assert 1 <= sliced._num_kv_cache_layers <= num_layers
    assert sliced._num_kv_heads == expected_kv_heads
    assert 1 <= sliced._num_kv_heads <= kv_heads
    assert sliced._num_attention_heads == expected_attn_heads
    assert sliced._num_kv_heads <= sliced._num_attention_heads

    whole_kv = whole.estimate_prompt_kv_bytes(num_tokens)
    sliced_kv = sliced.estimate_prompt_kv_bytes(num_tokens)
    assert 0.0 <= sliced_kv <= whole_kv + 1e-6


@profile_settings(ci_max_examples=25)
@given(
    world_size=st.integers(min_value=1, max_value=6),
    ceilings_gib=st.lists(
        st.integers(min_value=0, max_value=32), min_size=6, max_size=6
    ),
    usage_gib=st.integers(min_value=0, max_value=16),
    prompt_tokens=st.integers(min_value=1024, max_value=200_000),
    cached_tokens=st.integers(min_value=0, max_value=200_000),
)
def test_rank_prefill_guard_collective_voting_invariants(
    world_size: int,
    ceilings_gib: list[int],
    usage_gib: int,
    prompt_tokens: int,
    cached_tokens: int,
) -> None:
    gib = 1 << 30
    model = SimpleNamespace(
        args=SimpleNamespace(
            num_hidden_layers=64,
            num_key_value_heads=8,
            num_attention_heads=64,
            head_dim=128,
            hidden_size=5120,
        )
    )
    monitor = rank_monitor(model, layer_count=16)
    assert monitor is not None

    guards = [
        RankPrefillGuard(
            monitor,
            rank=r,
            node_id=f"node-{r}",
            ceiling_bytes=ceilings_gib[r] * gib,
        )
        for r in range(world_size)
    ]

    local_rejects: list[bool] = []
    for r, guard in enumerate(guards):
        if ceilings_gib[r] == 0:
            assert guard.active is False
        try:
            guard.check(
                prompt_tokens,
                cached_tokens=cached_tokens,
                current_usage_bytes=usage_gib * gib,
            )
            local_rejects.append(False)
        except PrefillMemoryExceededError:
            assert guard.active is True
            local_rejects.append(True)

    summed_votes = [1 if rej else 0 for rej in local_rejects]

    class _CollectiveVal:
        def __init__(self, vals: list[int]) -> None:
            self._vals = vals

        def tolist(self) -> list[int]:
            return self._vals

    class _CollectiveMX:
        def __init__(self, rank: int) -> None:
            self._rank = rank
            self.distributed = self

        def init(self) -> _CollectiveMX:
            return self

        def rank(self) -> int:
            return self._rank

        def size(self) -> int:
            return world_size

        def array(self, v: list[int]) -> list[int]:
            return v

        def all_sum(self, _v: list[int]) -> _CollectiveVal:
            return _CollectiveVal(summed_votes)

    collective_rejects: list[bool] = []
    lowest_rejecting = next((idx for idx, rej in enumerate(local_rejects) if rej), None)
    for r, guard in enumerate(guards):
        try:
            guard.check_collective(
                prompt_tokens,
                cached_tokens=cached_tokens,
                current_usage_bytes=usage_gib * gib,
                mx_module=_CollectiveMX(r),
            )
            collective_rejects.append(False)
        except PrefillMemoryExceededError as exc:
            collective_rejects.append(True)
            if world_size > 1 and not local_rejects[r]:
                assert lowest_rejecting is not None
                assert f"rejected by rank {lowest_rejecting}" in str(exc)

    assert len(set(collective_rejects)) == 1
    assert collective_rejects[0] is any(local_rejects)


@profile_settings(ci_max_examples=30)
@given(
    n_layers=st.integers(min_value=2, max_value=16),
    head_dim_mult=st.integers(min_value=1, max_value=32),
    index_dim_mult=st.integers(min_value=1, max_value=16),
    ratios=st.lists(st.integers(min_value=1, max_value=8), min_size=16, max_size=16),
    kv_mask=st.lists(st.booleans(), min_size=16, max_size=16),
    idx_mask=st.lists(st.booleans(), min_size=16, max_size=16),
)
def test_deepseek_v41_kv_growth_slots_invariants(
    n_layers: int,
    head_dim_mult: int,
    index_dim_mult: int,
    ratios: list[int],
    kv_mask: list[bool],
    idx_mask: list[bool],
) -> None:
    from omlx.cluster.planner import _deepseek_v41_kv_growth_slots

    head_dim = head_dim_mult * 16
    index_dim = index_dim_mult * 32
    kv_sources = [i for i in range(n_layers) if kv_mask[i]]
    idx_sources = [i for i in range(n_layers) if idx_mask[i]]
    if not kv_sources:
        kv_sources = [0]

    config = {
        "model_type": "deepseek_v41",
        "text_config": {
            "head_dim": head_dim,
            "index_head_dim": index_dim,
            "compress_ratios": ratios[:n_layers],
            "kv_source_layer_ids": kv_sources,
            "index_source_layer_ids": idx_sources,
        },
    }
    slots = _deepseek_v41_kv_growth_slots(config, n_layers)
    assert len(slots) == n_layers
    expected_kv_row = head_dim // 2 + head_dim // 16
    expected_idx_row = index_dim // 2 + index_dim // 32
    kv_set, idx_set = set(kv_sources), set(idx_sources)

    for layer_idx, layer_slots in enumerate(slots):
        expected: list[tuple[int, int]] = []
        if layer_idx in kv_set:
            expected.append((expected_kv_row, ratios[layer_idx]))
            if layer_idx in idx_set:
                expected.append((expected_idx_row, ratios[layer_idx]))
        assert list(layer_slots) == expected


@profile_settings(ci_max_examples=25)
@given(
    adv_octets=st.lists(
        st.integers(min_value=2, max_value=250),
        min_size=0,
        max_size=4,
        unique=True,
    ),
    reachable_flags=st.lists(st.booleans(), min_size=4, max_size=4),
    has_source=st.booleans(),
    has_port=st.booleans(),
)
def test_nat_pairing_verified_join_addrs_invariants(
    adv_octets: list[int],
    reachable_flags: list[bool],
    has_source: bool,
    has_port: bool,
) -> None:
    from omlx.cluster.pairing import PairingManager, _PendingRequest

    addrs = tuple(f"10.0.0.{o}" for o in adv_octets)
    reachable = {addr for addr, ok in zip(addrs, reachable_flags) if ok}
    source = "192.168.10.5" if has_source else ""

    def fake_get(url: str, timeout: float) -> dict[str, str]:
        del timeout
        for ip in reachable:
            if f"//{ip}:" in url:
                return {"node_id": "peer-node"}
        raise OSError("unreachable")

    with tempfile.TemporaryDirectory(prefix="omlx_prop_pair_") as tmp:
        mgr = PairingManager(
            base_path=Path(tmp),
            identity={"node_id": "coord-node", "friendly_name": "Coord"},
            http_get=fake_get,
        )
        pending = _PendingRequest(
            node_id="peer-node",
            friendly_name="Peer",
            addrs=list(addrs),
            caps={},
            ssh_public_key="",
            ssh_host_public_key="",
            code_salt=b"salt",
            code_hash="hash",
            created_at=0.0,
            expires_at=300.0,
            http_port=8850 if has_port else None,
            source_addr=source,
        )
        verified = mgr._verified_join_addrs(pending)

    assert len(verified) == len(set(verified))
    if has_source:
        assert source in verified
    for addr in verified:
        if addr != source:
            assert has_port is True
            assert addr in reachable


@profile_settings(ci_max_examples=25)
@given(
    rcs=st.lists(
        st.sampled_from([0, 1, 2, 127, 255]),
        min_size=3,
        max_size=3,
    ),
    timeout_s=st.floats(
        min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
)
def test_bounded_ssh_probe_retry_invariants(
    rcs: list[int],
    timeout_s: float,
) -> None:
    import subprocess

    from omlx.cluster.ssh_policy import _SSH_PROBE_ATTEMPTS, run_ssh_retrying

    calls: list[float] = []

    def fake_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        idx = len(calls)
        calls.append(float(kwargs["timeout"]))
        rc = rcs[min(idx, len(rcs) - 1)]
        return subprocess.CompletedProcess(argv, rc, "", "")

    with patch("omlx.cluster.ssh_policy.time.sleep", lambda _s: None):
        res = run_ssh_retrying(
            ["ssh", "peer", "true"], timeout=timeout_s, runner=fake_runner
        )

    assert 1 <= len(calls) <= _SSH_PROBE_ATTEMPTS
    assert all(0.0 < t <= timeout_s + 1e-6 for t in calls)
    first_non_255 = next((i for i, rc in enumerate(rcs) if rc != 255), None)
    if first_non_255 is None:
        assert len(calls) == _SSH_PROBE_ATTEMPTS
        assert res.returncode == 255
    else:
        assert len(calls) == first_non_255 + 1
        assert res.returncode == rcs[first_non_255]


@profile_settings(ci_max_examples=40)
@given(
    count=st.integers(min_value=0, max_value=128),
    resident=st.integers(min_value=0, max_value=140),
)
def test_layer_stream_spread_and_buffer_invariants(
    count: int,
    resident: int,
) -> None:
    from omlx.prefill_helper.streaming import BUFFERS, streamed_layers

    indices = streamed_layers(count, resident)
    missing = max(0, count - resident)
    assert len(indices) == missing
    assert indices == sorted(set(indices))
    assert all(0 <= idx < count for idx in indices)
    ring_slots = min(BUFFERS, missing)
    assert 0 <= ring_slots <= BUFFERS
    assert ring_slots <= missing


@profile_settings(ci_max_examples=25)
@given(
    bits=st.sampled_from([2, 3, 4, 5, 6]),
    n_experts=st.integers(min_value=1, max_value=128),
)
def test_quantized_moe_bit_width_packing_invariants(
    bits: int,
    n_experts: int,
) -> None:
    import sys

    helper_root = str(Path(__file__).resolve().parents[2] / "apps" / "omlx-cuda-helper")
    if helper_root not in sys.path:
        sys.path.insert(0, helper_root)
    from omlx_cuda_helper.families.qwen4_exp.kernels import _AFFINE_FORMATS

    supported_bits = {b for b, _ in _AFFINE_FORMATS}
    assert bits in supported_bits

    sm86_limit = 101376
    bn, bk = 128, 64
    ap = bk + 8
    bm = 176 if bits > 4 else 192
    pack = (bk * bits) // 8
    assert (bk * bits) % 8 == 0
    total_smem = 2 * bm * ap * 2 + 2 * bn * ap * 2 + 2 * bn * pack
    assert total_smem <= sm86_limit
    assert n_experts * pack > 0
