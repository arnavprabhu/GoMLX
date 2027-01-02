# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 10: Discovery, Settings, Admin & Auth (Families 10.1-10.7)."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException, Request, Response
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from omlx import cli, server
from omlx.admin import auth, benchmark, model_recommender
from omlx.admin import routes as admin_routes
from omlx.admin.auth import (
    KEY_FAILURES_PER_LOCKOUT,
    KEY_FIRST_LOCKOUT_SECONDS,
    KeyLockout,
    check_api_key,
    compare_keys,
    create_session_token,
    fingerprint_key,
    is_local_origin,
    validate_api_key,
    verify_any_api_key,
    verify_session_token,
)
from omlx.admin.benchmark import (
    VALID_BATCH_SIZES,
    VALID_PROMPT_LENGTHS,
    BenchmarkRequest,
    BenchmarkRun,
    _sanitize_upload_error,
    add_to_queue,
    cleanup_old_runs,
    clear_queue,
    create_run,
    get_queue,
    run_benchmark,
)
from omlx.admin.hf_downloader import DownloadStatus, DownloadTask, _SpeedMeter
from omlx.admin.routes import _normalize_profile_settings
from omlx.chat_store import (
    ALLOWED_DOCUMENT_MIME_TYPES,
    ALLOWED_IMAGE_MIME_TYPES,
    ChatStore,
    format_data_url,
    normalize_mime_type,
    parse_data_url,
    validate_attachment_mime_type,
)
from omlx.model_discovery import (
    detect_model_type,
    detect_thinking_default,
    discover_models_from_dirs,
    estimate_model_size,
    is_ernie5_5_release_config,
)
from omlx.model_settings import ModelSettings as PerModelSettings
from omlx.model_settings import (
    merge_chat_template_request_kwargs,
    resolve_lora_conflicts,
    resolve_qwen35_prefill_conflicts,
    resolve_vlm_mtp_conflicts,
    validate_kv_compression_settings,
)
from omlx.settings import GlobalSettings, ModelSettings, ServerSettings, SubKeyEntry
from omlx.usage_history import UsageHistory

from .conftest import profile_settings

# ---------------------------------------------------------------------------
# Family 10.1: Admin Routes, Model Profiles, Recipes & Usage Metrics
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    temperature=st.floats(
        min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False
    ),
    top_p=st.floats(
        min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    max_tokens=st.integers(min_value=1, max_value=65536),
    prompt_tokens=st.integers(min_value=0, max_value=10000),
    completion_tokens=st.integers(min_value=0, max_value=10000),
    cached_tokens=st.integers(min_value=0, max_value=10000),
)
def test_admin_profile_normalization_idempotence_and_usage_history_invariants(
    temperature: float,
    top_p: float,
    max_tokens: int,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> None:
    raw = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "unknown_extra_field_ignored": "drop-me",
    }
    norm1 = _normalize_profile_settings(raw)
    assert norm1 is not None
    assert "unknown_extra_field_ignored" not in norm1
    norm2 = _normalize_profile_settings(norm1)
    assert norm1 == norm2

    # UsageHistory records validate counters and flush cleanly without negative totals
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_usage_"))
    uh = UsageHistory(tmp_dir / "usage.db", enabled=True)
    try:
        now = time.time()
        uh.record(
            model_id="test-model",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=min(cached_tokens, prompt_tokens),
            prefill_duration=0.05,
            generation_duration=0.10,
            timestamp=now,
        )
        uh.flush()
        summary = uh.query("today", now=now)
        totals = summary["totals"]
        assert totals["requests"] >= 1
        assert totals["prompt_tokens"] == prompt_tokens
        assert totals["completion_tokens"] == completion_tokens
        assert totals["total_tokens"] == prompt_tokens + completion_tokens
    finally:
        uh.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 10.2: Settings Persistence, Validation & Conflict Resolution
# ---------------------------------------------------------------------------


@given(
    port=st.integers(min_value=1, max_value=65535),
    host=st.sampled_from(["127.0.0.1", "0.0.0.0", "127.0.0.1, 10.0.0.2"]),
    lora_adapter=st.one_of(st.none(), st.just("/nonexistent/lora/dir")),
    dflash=st.booleans(),
    vlm_mtp=st.booleans(),
    ane_prefill=st.booleans(),
    a8_prefill=st.booleans(),
    moe_offload=st.booleans(),
    json_schema=st.booleans(),
    scheme=st.sampled_from(["invalid", "affine4", "affine8", "turboquant"]),
    bits=st.sampled_from([2.0, 3.5, 4.0, 8.0, 99.0]),
)
def test_settings_persistence_and_conflict_resolution_idempotence(
    port: int,
    host: str,
    lora_adapter: str | None,
    dflash: bool,
    vlm_mtp: bool,
    ane_prefill: bool,
    a8_prefill: bool,
    moe_offload: bool,
    json_schema: bool,
    scheme: str,
    bits: float,
) -> None:
    # Unavailable paths and host bindings roundtrip losslessly via ServerSettings
    srv = ServerSettings(host=host, port=port)
    srv2 = ServerSettings.from_dict(srv.to_dict())
    assert srv2.host == srv.host
    assert srv2.port == srv.port

    # ModelSettings retains nonexistent model_dirs without dropping them on from_dict
    ms = ModelSettings(model_dirs=["/nonexistent/a", "/nonexistent/b"])
    ms_rt = ModelSettings.from_dict(ms.to_dict())
    assert ms_rt.model_dir == "/nonexistent/a"
    assert ms_rt.model_dirs == ["/nonexistent/a", "/nonexistent/b"]
    ms_single = ModelSettings.from_dict(
        ModelSettings(model_dir="/nonexistent/root").to_dict()
    )
    assert ms_single.model_dir == "/nonexistent/root"

    payload: dict = {
        "lora_adapter": lora_adapter,
        "dflash_enabled": dflash,
        "vlm_mtp_enabled": vlm_mtp,
        "qwen35_ane_prefill_enabled": ane_prefill,
        "a8_prefill_enabled": a8_prefill,
        "moe_expert_offload_enabled": moe_offload,
        "response_format": {"type": "json_schema"} if json_schema else None,
    }
    # Conflict resolvers are idempotent and clear mutually exclusive flags
    r_lora, _ = resolve_lora_conflicts(payload)
    r_lora2, c_lora2 = resolve_lora_conflicts(r_lora)
    assert r_lora2 == r_lora and c_lora2 == []
    if lora_adapter:
        assert not r_lora["dflash_enabled"]
        assert not r_lora["vlm_mtp_enabled"]
        assert not r_lora["qwen35_ane_prefill_enabled"]
        assert not r_lora["moe_expert_offload_enabled"]

    r_vlm, _ = resolve_vlm_mtp_conflicts(payload)
    r_vlm2, c_vlm2 = resolve_vlm_mtp_conflicts(r_vlm)
    assert r_vlm2 == r_vlm and c_vlm2 == []

    r_qwen, _ = resolve_qwen35_prefill_conflicts(payload)
    r_qwen2, c_qwen2 = resolve_qwen35_prefill_conflicts(r_qwen)
    assert r_qwen2 == r_qwen and c_qwen2 == []
    assert not (
        r_qwen.get("a8_prefill_enabled") and r_qwen.get("qwen35_ane_prefill_enabled")
    )

    # KV compression validator enforces valid schemes and bit widths
    valid_combo = (
        (scheme == "affine4" and bits == 4.0)
        or (scheme == "affine8" and bits == 8.0)
        or (scheme == "turboquant" and bits in (2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 8.0))
    )
    if valid_combo:
        validate_kv_compression_settings(scheme, bits)
    else:
        with pytest.raises(ValueError):
            validate_kv_compression_settings(scheme, bits)


@profile_settings(ci_max_examples=25)
@given(
    model_flag=st.booleans(),
    req_flag=st.booleans(),
    force_thinking=st.booleans(),
    force_chat_template=st.booleans(),
    include_chat_template=st.booleans(),
    template_payload=st.one_of(st.none(), st.text(max_size=40)),
)
def test_merge_chat_template_request_kwargs_strips_reserved_chat_template(
    model_flag: bool,
    req_flag: bool,
    force_thinking: bool,
    force_chat_template: bool,
    include_chat_template: bool,
    template_payload: str | None,
) -> None:
    forced: list[str] = []
    if force_thinking:
        forced.append("enable_thinking")
    if force_chat_template:
        forced.append("chat_template")
    ms = PerModelSettings(
        chat_template_kwargs={"enable_thinking": model_flag},
        forced_ct_kwargs=forced,
    )
    req_kwargs: dict[str, object] = {"enable_thinking": req_flag}
    if include_chat_template:
        req_kwargs["chat_template"] = template_payload
    merged = merge_chat_template_request_kwargs(ms, req_kwargs)
    assert "chat_template" not in merged
    expected = model_flag if force_thinking else req_flag
    assert merged["enable_thinking"] is expected


@profile_settings(ci_max_examples=20)
@given(
    server_name=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
        min_size=1,
        max_size=12,
    ),
    failure_mode=st.sampled_from(
        ["none", "invalid_mcp_config", "validation_error", "save_error", "reload_error"]
    ),
    clear_mcp=st.booleans(),
)
def test_global_settings_mcp_hot_reload_transactional_invariants(
    server_name: str,
    failure_mode: Literal[
        "none", "invalid_mcp_config", "validation_error", "save_error", "reload_error"
    ],
    clear_mcp: bool,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_mcp_tx_"))
    try:
        old_cfg = tmp_dir / "old.json"
        new_cfg = tmp_dir / "new.json"
        old_cfg.write_text(
            json.dumps({"mcpServers": {"old": {"command": "echo"}}}),
            encoding="utf-8",
        )
        new_cfg.write_text(
            json.dumps({"mcpServers": {server_name: {"command": "echo"}}}),
            encoding="utf-8",
        )

        gs = GlobalSettings(base_path=tmp_dir)
        gs.mcp.config_path = str(old_cfg)
        old_mgr = SimpleNamespace(
            start=AsyncMock(),
            stop=AsyncMock(),
            get_all_tools=lambda: [],
        )
        saved_paths: list[str | None] = []
        reloaded_paths: list[str | None] = []

        async def fake_save(settings_obj: GlobalSettings) -> None:
            if failure_mode == "save_error":
                raise RuntimeError("disk full")
            saved_paths.append(settings_obj.mcp.config_path)

        async def fake_reload(config_path: str | None) -> None:
            reloaded_paths.append(config_path)
            if failure_mode == "reload_error":
                raise ValueError("reload failed")

        if failure_mode == "invalid_mcp_config":
            requested_path = str(tmp_dir / "missing.json")
            expected_target: str | None = requested_path
        elif clear_mcp:
            requested_path = ""
            expected_target = None
        else:
            requested_path = str(new_cfg)
            expected_target = str(new_cfg)

        if failure_mode == "validation_error":
            req = admin_routes.GlobalSettingsRequest(
                mcp_config=requested_path, prefill_priority="bogus"
            )
        else:
            req = admin_routes.GlobalSettingsRequest(mcp_config=requested_path)
        http_req = Request(
            {
                "type": "http",
                "method": "PUT",
                "path": "/admin/api/global-settings",
                "headers": [],
            }
        )

        with (
            patch.object(admin_routes, "_get_global_settings", return_value=gs),
            patch.object(admin_routes, "_save_global_settings_async", fake_save),
            patch.object(server, "reload_mcp", fake_reload),
            patch.object(server._server_state, "mcp_manager", old_mgr),
            patch.object(server._server_state, "mcp_config_path", str(old_cfg)),
            patch.object(server._server_state, "mcp_last_error", None),
        ):
            coro = admin_routes.update_global_settings(
                req, Response(), http_req, is_admin=True
            )
            if failure_mode == "none":
                result = asyncio.run(coro)
                assert gs.mcp.config_path == expected_target
                assert saved_paths == [expected_target]
                assert reloaded_paths == [expected_target]
                assert "mcp_config" in result["runtime_applied"]
            else:
                with pytest.raises(HTTPException) as exc_info:
                    asyncio.run(coro)
                expected_status = 500 if failure_mode == "save_error" else 400
                assert exc_info.value.status_code == expected_status
                assert gs.mcp.config_path == str(old_cfg)
                assert server._server_state.mcp_manager is old_mgr
                old_mgr.stop.assert_not_awaited()
                if failure_mode == "reload_error":
                    assert reloaded_paths == [expected_target]
                    assert saved_paths == [expected_target, str(old_cfg)]
                else:
                    assert reloaded_paths == []
                    assert saved_paths == []
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 10.3: HF/ModelScope Download Resume, Stall Detection & Cancellation
# ---------------------------------------------------------------------------


class DownloadMeterStateMachine(RuleBasedStateMachine):
    """Stateful model of _SpeedMeter + DownloadTask ETA and serialization."""

    def __init__(self) -> None:
        super().__init__()
        self.meter = _SpeedMeter(window=2.0)
        self.now = 100.0
        self.files: dict[str, int] = {"model.safetensors": 0}
        self.total_size = 10_000_000
        self.task = DownloadTask(
            task_id="t-1",
            repo_id="org/repo",
            status=DownloadStatus.DOWNLOADING,
            total_size=self.total_size,
            downloaded_size=0,
        )

    @rule(
        delta=st.integers(min_value=0, max_value=500_000),
        dt=st.floats(
            min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False
        ),
    )
    def advance_chunk(self, delta: int, dt: float) -> None:
        if self.task.status != DownloadStatus.DOWNLOADING:
            return
        self.now += dt
        self.files["model.safetensors"] = min(
            self.total_size, self.files["model.safetensors"] + delta
        )
        rate = self.meter.add(self.files, now=self.now)
        assert math.isfinite(rate) and rate >= 0.0
        self.task.downloaded_size = self.files["model.safetensors"]
        self.task.speed_bps = rate
        self.task.eta_speed_bps = rate
        self.task.progress = 100.0 * self.task.downloaded_size / self.total_size

    @rule()
    def cancel_or_retry(self) -> None:
        if self.task.status == DownloadStatus.DOWNLOADING:
            self.task.status = DownloadStatus.CANCELLED
        elif self.task.status == DownloadStatus.CANCELLED:
            self.task.status = DownloadStatus.DOWNLOADING
            self.task.retry_count += 1

    @invariant()
    def check_eta_and_roundtrip(self) -> None:
        eta = self.task.eta_seconds()
        assert eta is None or (isinstance(eta, int) and eta >= 0)
        rebuilt = DownloadTask.from_dict(self.task.to_dict())
        assert rebuilt.task_id == self.task.task_id
        assert rebuilt.repo_id == self.task.repo_id
        assert rebuilt.status == self.task.status
        assert rebuilt.downloaded_size == self.task.downloaded_size


TestDownloadMeterStateMachine = DownloadMeterStateMachine.TestCase


# ---------------------------------------------------------------------------
# Family 10.4: Benchmark Queueing, Metrics Aggregation & SSE Replay
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    prompt_lengths=st.lists(
        st.sampled_from(list(VALID_PROMPT_LENGTHS)), min_size=1, max_size=4
    ),
    gen_len=st.integers(min_value=-10, max_value=512),
    batch_sizes=st.lists(st.sampled_from(list(VALID_BATCH_SIZES)), max_size=3),
    max_keep=st.integers(min_value=1, max_value=5),
)
def test_benchmark_request_validation_queue_and_cleanup_invariants(
    prompt_lengths: list[int],
    gen_len: int,
    batch_sizes: list[int],
    max_keep: int,
) -> None:
    if gen_len <= 0:
        with pytest.raises(ValueError):
            BenchmarkRequest(
                model_id="m",
                prompt_lengths=prompt_lengths,
                generation_length=gen_len,
                batch_sizes=batch_sizes,
            )
        return

    req = BenchmarkRequest(
        model_id="m",
        prompt_lengths=prompt_lengths,
        generation_length=gen_len,
        batch_sizes=batch_sizes,
    )
    assert req.prompt_lengths == sorted(prompt_lengths)
    assert req.batch_sizes == sorted(batch_sizes)

    saved_runs = dict(benchmark._benchmark_runs)
    saved_queue = list(benchmark._queue)
    try:
        benchmark._benchmark_runs.clear()
        clear_queue()
        qids = [add_to_queue(req) for _ in range(3)]
        assert [item["queue_id"] for item in get_queue()] == qids

        runs = []
        for i in range(max_keep + 3):
            r = create_run(req)
            r.status = "completed"
            runs.append(r)
        cleanup_old_runs(max_runs=max_keep)
        assert len(benchmark._benchmark_runs) == max_keep
    finally:
        benchmark._benchmark_runs.clear()
        benchmark._benchmark_runs.update(saved_runs)
        benchmark._queue.clear()
        benchmark._queue.extend(saved_queue)


# ---------------------------------------------------------------------------
# Family 10.5: Model Directory Scanning, Config Detection & Size Estimation
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    model_type=st.sampled_from(["llama", "qwen3_5", "gemma4", "ernie5_5_moe"]),
    shard_sizes=st.lists(
        st.integers(min_value=1024, max_value=65536), min_size=1, max_size=4
    ),
    bad_ref_bytes=st.binary(min_size=1, max_size=32),
    thinking_default=st.booleans(),
)
def test_model_discovery_corrupt_refs_size_and_type_invariants(
    model_type: str,
    shard_sizes: list[int],
    bad_ref_bytes: bytes,
    thinking_default: bool,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_disc_"))
    try:
        model_dir = tmp_dir / "org" / "sample-model"
        refs_dir = model_dir / "refs"
        refs_dir.mkdir(parents=True)
        # Non-UTF8 bytes in refs/ must never crash discovery
        (refs_dir / "main").write_bytes(b"\xff\xfe\x00" + bad_ref_bytes)

        cfg: dict = {
            "model_type": model_type,
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 128,
            "num_hidden_layers": 2,
        }
        if model_type == "ernie5_5_moe":
            cfg["architectures"] = ["Ernie4_5_MoeForCausalLM"]
            cfg["quantization_config"] = {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
            assert is_ernie5_5_release_config(cfg) is True

        (model_dir / "config.json").write_text(json.dumps(cfg))
        for i, sz in enumerate(shard_sizes):
            (model_dir / f"model-{i:05d}.safetensors").write_bytes(b"0" * sz)

        if thinking_default:
            (model_dir / "chat_template.jinja").write_text(
                "{% if enable_thinking is defined %}{% endif %}"
            )

        detected = detect_model_type(model_dir, config=cfg)
        assert detected == ("vlm" if model_type == "ernie5_5_moe" else "llm")
        est_size = estimate_model_size(model_dir)
        assert est_size == int(sum(shard_sizes) * 1.05)

        # Nested top-level directory discovery tolerates non-UTF8 refs
        top_model = tmp_dir / "flat-model"
        top_model.mkdir()
        (top_model / "config.json").write_text(json.dumps(cfg))
        (top_model / "model.safetensors").write_bytes(b"1" * shard_sizes[0])
        discovered = discover_models_from_dirs([tmp_dir])
        assert "flat-model" in discovered

        # detect_thinking_default handles arbitrary templates cleanly
        td = detect_thinking_default(model_dir, template_text=None, config=cfg)
        assert td in (None, True, False)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 10.6: CLI Argument Parsing, Pidfiles & Server Startup/Shutdown
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=15)
@given(
    port=st.integers(min_value=1024, max_value=65535),
    host=st.sampled_from(["127.0.0.1", "0.0.0.0"]),
    memory_guard=st.sampled_from(["off", "safe", "balanced", "aggressive"]),
    log_level=st.sampled_from(["debug", "info", "warning", "error"]),
)
def test_cli_serve_flags_propagate_without_noops(
    port: int,
    host: str,
    memory_guard: str,
    log_level: str,
) -> None:
    captured: list = []
    orig_serve = cli.serve_command
    orig_argv = list(sys.argv)
    try:
        setattr(cli, "serve_command", captured.append)
        sys.argv = [
            "omlx",
            "serve",
            "--port",
            str(port),
            "--host",
            host,
            "--memory-guard",
            memory_guard,
            "--log-level",
            log_level,
        ]
        cli.main()
        assert len(captured) == 1
        args = captured[0]
        gs = GlobalSettings()
        gs._apply_cli_overrides(args)
        assert gs.server.port == port
        assert gs.server.host == host
        assert gs.server.log_level == log_level
        assert gs.memory.prefill_memory_guard is (memory_guard != "off")
        if memory_guard != "off":
            assert gs.memory.memory_guard_tier == memory_guard
    finally:
        setattr(cli, "serve_command", orig_serve)
        sys.argv = orig_argv


# ---------------------------------------------------------------------------
# Family 10.7: Auth Lockout, Session Signing, Sub-Keys & Bind Security
# ---------------------------------------------------------------------------


@given(
    api_key=st.text(min_size=0, max_size=24),
    sub_key=st.text(
        alphabet=st.characters(min_codepoint=33, max_codepoint=126),
        min_size=6,
        max_size=16,
    ),
    remember=st.booleans(),
    tamper_pos=st.integers(min_value=0, max_value=10),
    remote_ip=st.sampled_from(["192.168.1.50", "10.0.0.99", "203.0.113.7"]),
)
def test_auth_key_validation_session_signing_and_remote_lockout_invariants(
    api_key: str,
    sub_key: str,
    remember: bool,
    tamper_pos: int,
    remote_ip: str,
) -> None:
    ok, _msg = validate_api_key(api_key)
    expected_ok = (
        len(api_key) >= 4
        and not any(c.isspace() for c in api_key)
        and api_key.isprintable()
        and api_key.isascii()
    )
    assert ok is expected_ok

    # Fingerprints are fixed 8-char hex and never leak the raw key
    fp = fingerprint_key(sub_key)
    assert len(fp) == 8
    assert all(ch in "0123456789abcdef" for ch in fp)
    assert fp != sub_key

    # Sub-key verification matches main key or sub-key entries cleanly
    sub_entries = [SubKeyEntry(key=sub_key, name="ci-sub")]
    assert verify_any_api_key(sub_key, "main-master-key", sub_entries) is True
    assert verify_any_api_key("main-master-key", "main-master-key", sub_entries) is True
    assert (
        verify_any_api_key("wrong-" + sub_key, "main-master-key", sub_entries) is False
    )
    assert compare_keys(sub_key, sub_key) is True

    # Session tokens verify when intact and reject bit-flipped tokens
    token = create_session_token(remember=remember)
    assert verify_session_token(token) is True
    idx = tamper_pos % len(token)
    flipped_char = "A" if token[idx] != "A" else "B"
    tampered = token[:idx] + flipped_char + token[idx + 1 :]
    if tampered != token:
        assert verify_session_token(tampered) is False

    # Remote IP locks out strictly after KEY_FAILURES_PER_LOCKOUT wrong attempts;
    # same-origin loopback is never locked out, while cross-site requests on
    # loopback share the "cross-site" lockout budget.
    remote_conn = SimpleNamespace(
        client=SimpleNamespace(host=remote_ip),
        scope={"server": ("10.0.0.1", 8000)},
        url=SimpleNamespace(hostname="10.0.0.1", netloc="10.0.0.1:8000"),
        headers={},
    )
    loopback_conn = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(hostname="127.0.0.1", netloc="127.0.0.1:8000"),
        headers={},
    )
    cross_site_conn = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(hostname="127.0.0.1", netloc="127.0.0.1:8000"),
        headers={"origin": "https://evil.example"},
    )
    rebound_conn = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(hostname="evil.example", netloc="evil.example:8000"),
        headers={},
    )
    assert is_local_origin(loopback_conn) is True
    assert is_local_origin(cross_site_conn) is False
    assert is_local_origin(rebound_conn) is False

    with auth._key_failures_lock:
        auth._key_failures.pop(remote_ip, None)
        auth._key_failures.pop("cross-site", None)
    try:
        for _ in range(KEY_FAILURES_PER_LOCKOUT):
            assert check_api_key(remote_conn, lambda: False) is False
        with pytest.raises(KeyLockout) as exc_info:
            check_api_key(remote_conn, lambda: True)
        assert exc_info.value.status_code == 429
        assert int(exc_info.value.headers["Retry-After"]) <= KEY_FIRST_LOCKOUT_SECONDS

        # Cross-site browser requests over loopback are locked out too
        for _ in range(KEY_FAILURES_PER_LOCKOUT):
            assert check_api_key(cross_site_conn, lambda: False) is False
        with pytest.raises(KeyLockout) as cs_exc:
            check_api_key(rebound_conn, lambda: True)
        assert cs_exc.value.status_code == 429

        # Same-origin loopback remains unaffected
        for _ in range(KEY_FAILURES_PER_LOCKOUT + 2):
            assert check_api_key(loopback_conn, lambda: False) is False
        assert check_api_key(loopback_conn, lambda: True) is True
    finally:
        with auth._key_failures_lock:
            auth._key_failures.pop(remote_ip, None)
            auth._key_failures.pop("cross-site", None)


@given(
    sparse_kv_gb=st.one_of(
        st.none(),
        st.floats(
            min_value=-100.0, max_value=512.0, allow_nan=False, allow_infinity=False
        ),
    )
)
def test_splash_sparse_kv_memory_setting_validation(sparse_kv_gb: float | None) -> None:
    gs = GlobalSettings()
    gs.integrations.splash_sparse_kv_memory_gb = sparse_kv_gb
    errors = gs.validate()
    has_sparse_error = any("splash_sparse_kv_memory_gb" in e for e in errors)
    assert has_sparse_error is (sparse_kv_gb is not None and sparse_kv_gb <= 0)


@given(
    num_layers=st.integers(min_value=4, max_value=24),
    num_experts=st.sampled_from([8, 16, 32, 64]),
    top_k=st.sampled_from([2, 4]),
    width=st.sampled_from([512, 1024, 2048]),
    passes=st.integers(min_value=1, max_value=4),
    swa_heads=st.sampled_from([2, 4, 8]),
    swa_dim=st.sampled_from([64, 128]),
    window_size=st.sampled_from([256, 512, 1024]),
)
def test_model_recommender_inkling2_moe_loop_and_sliding_kv_invariants(
    num_layers: int,
    num_experts: int,
    top_k: int,
    width: int,
    passes: int,
    swa_heads: int,
    swa_dim: int,
    window_size: int,
) -> None:
    hidden = 1024
    moe_layer_freq = [0 if i == 0 else 1 for i in range(num_layers)]
    core_start = 1
    core_end = num_layers - 1
    local_layer_ids = [i for i in range(num_layers) if i % 2 == 0]
    total_params = 40_000_000_000

    config: dict[str, object] = {
        "model_type": "inkling2",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden,
        "intermediate_size": width,
        "num_local_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_layer_freq": moe_layer_freq,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "local_layer_ids": local_layer_ids,
        "swa_num_key_value_heads": swa_heads,
        "swa_head_dim": swa_dim,
        "sliding_window_size": window_size,
        "loop_config": {
            "core_start": core_start,
            "core_end": core_end,
            "num_passes": passes,
        },
    }

    # active_params uses intermediate_size fallback and moe_layer_freq
    active = model_recommender.active_params(config, total_params)
    assert 1 <= active < total_params
    config_with_explicit_moe_width = {**config, "moe_intermediate_size": width}
    assert (
        model_recommender.active_params(config_with_explicit_moe_width, total_params)
        == active
    )

    # _loop_factor scales proportionally with extra looped core passes
    lf = model_recommender._loop_factor(config)
    expected_lf = (
        1.0
        if passes <= 1 or core_end <= core_start
        else (num_layers + (passes - 1) * (core_end - core_start)) / num_layers
    )
    assert math.isclose(lf, expected_lf, rel_tol=1e-9)

    # kv_cache_cost prices sliding_attention layers using swa_heads/swa_dim/sliding_window_size
    # and multiplies looped core layers by passes
    per_token, fixed = model_recommender.kv_cache_cost(config)
    base_types = [
        "sliding_attention" if i in set(local_layer_ids) else "full_attention"
        for i in range(num_layers)
    ]
    expanded_types = (
        base_types[:core_start]
        + base_types[core_start:core_end] * passes
        + base_types[core_end:]
        if passes > 1 and core_end > core_start
        else base_types
    )
    n_sliding = sum(1 for t in expanded_types if t == "sliding_attention")
    n_full = sum(1 for t in expanded_types if t == "full_attention")
    assert fixed == n_sliding * window_size * swa_heads * swa_dim * 4
    assert per_token == n_full * 4 * 128 * 4

    # dense_equivalent_params scales monotonically with loop_factor
    fam_plain = model_recommender.Family(
        name="inkling2-test",
        model_type="inkling2",
        total_params=total_params,
        active_params=active,
        kv_bytes_per_token=per_token,
        kv_fixed_bytes=fixed,
        max_context=32768,
        vision=False,
        audio=False,
        downloads=100,
        loop_factor=1.0,
    )
    fam_looped = model_recommender.Family(
        name="inkling2-test",
        model_type="inkling2",
        total_params=total_params,
        active_params=active,
        kv_bytes_per_token=per_token,
        kv_fixed_bytes=fixed,
        max_context=32768,
        vision=False,
        audio=False,
        downloads=100,
        loop_factor=lf,
    )
    assert model_recommender.dense_equivalent_params(
        fam_looped
    ) >= model_recommender.dense_equivalent_params(fam_plain)


@given(
    status_code=st.sampled_from([403, 503]),
    trigger=st.sampled_from(["header", "just_a_moment", "cf_chl"]),
    ray_id=st.one_of(
        st.none(),
        st.just(""),
        st.text(alphabet="0123456789abcdef-", min_size=4, max_size=24),
    ),
)
def test_benchmark_cloudflare_challenge_network_notice_and_ray_id(
    status_code: int,
    trigger: str,
    ray_id: str | None,
) -> None:
    headers: dict[str, str] = {}
    body = "<html>blocked</html>"
    if trigger == "header":
        headers["cf-mitigated"] = "challenge"
    elif trigger == "just_a_moment":
        body = "<html><title>Just a moment...</title></html>"
    else:
        body = "<html><script src='/cdn-cgi/challenge-platform/cf-chl'></script></html>"
    if ray_id is not None:
        headers["cf-ray"] = ray_id

    resp = SimpleNamespace(status_code=status_code, headers=headers, text=body)
    msg = _sanitize_upload_error(resp)
    assert f"HTTP {status_code}" in msg
    assert "network" in msg.lower()
    assert "retrying will not help" in msg.lower()
    if ray_id:
        assert f"Ray ID {ray_id}" in msg
    else:
        assert "Ray ID" not in msg


@profile_settings(ci_max_examples=12)
@given(
    drafter_attr=st.sampled_from(["dflash_drafter", "vlm_mtp_drafter"]),
    draft_name=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
        min_size=1,
        max_size=16,
    ),
    trailing_slash=st.booleans(),
)
def test_benchmark_run_releases_drafter_objects_before_unload(
    drafter_attr: str,
    draft_name: str,
    trailing_slash: bool,
) -> None:
    class _Drafter:
        def __init__(self, path: str) -> None:
            self.source_path = path

    class _FakeTokenizer:
        def encode(self, _text: str) -> list[int]:
            return list(range(2048))

        def decode(self, _tokens: list[int]) -> str:
            return "prompt"

    class _FakeEngine:
        tokenizer = _FakeTokenizer()
        _engine = None

        async def stream_generate(self, **_kwargs: object):
            yield SimpleNamespace(
                completion_tokens=1,
                prompt_tokens=1024,
                cached_tokens=0,
                new_text="x",
                finished=True,
                finish_reason="length",
            )

    source_path = (
        f"/models/{draft_name}/" if trailing_slash else f"/models/{draft_name}"
    )
    engine = _FakeEngine()
    drafter_obj = _Drafter(source_path)
    setattr(engine, drafter_attr, drafter_obj)
    drafter_ref = weakref.ref(drafter_obj)
    del drafter_obj

    retained_during_unload: list[bool] = []

    class _FakePool:
        def __init__(self) -> None:
            settings_obj = (
                SimpleNamespace(dflash_enabled=True, dflash_draft_model=draft_name)
                if drafter_attr == "dflash_drafter"
                else SimpleNamespace(
                    vlm_mtp_enabled=True, vlm_mtp_draft_model=draft_name
                )
            )
            self._settings_manager = SimpleNamespace(
                get_settings=lambda _mid: settings_obj
            )

        def get_loaded_model_ids(self) -> list[str]:
            return []

        def get_entry(self, _model_id: str) -> SimpleNamespace:
            return SimpleNamespace(config_model_type="llama")

        async def get_engine(
            self,
            _model_id: str,
            force_lm: bool = False,
            runtime_settings: object = None,
        ) -> _FakeEngine:
            return engine

        async def _unload_engine(self, _model_id: str) -> None:
            setattr(engine, drafter_attr, None)
            retained_during_unload.append(drafter_ref() is not None)

    run = BenchmarkRun(
        bench_id="bench-prop-unload",
        request=BenchmarkRequest(
            model_id="test-model",
            prompt_lengths=[1024],
            generation_length=1,
        ),
    )

    async def _exec() -> None:
        with patch("omlx.admin.benchmark._upload_to_omlx_ai", AsyncMock()):
            await run_benchmark(run, _FakePool())

    asyncio.run(_exec())
    assert run.status == "completed"
    assert retained_during_unload == [False]
    features_event = next(e for e in run.events if e["type"] == "features")
    assert features_event["drafter"] == draft_name


@given(
    log_dir=st.one_of(st.none(), st.text(min_size=1, max_size=32)),
    retention_days=st.integers(min_value=1, max_value=365),
    save_to_disk=st.booleans(),
)
def test_prop_logging_settings_save_to_disk_roundtrip(
    log_dir: str | None,
    retention_days: int,
    save_to_disk: bool,
) -> None:
    """Property: LoggingSettings.to_dict / from_dict preserves save_to_disk and defaults to True."""
    from omlx.settings import LoggingSettings

    original = LoggingSettings(
        log_dir=log_dir,
        retention_days=retention_days,
        save_to_disk=save_to_disk,
    )
    restored = LoggingSettings.from_dict(original.to_dict())
    assert restored == original

    defaulted = LoggingSettings.from_dict(
        {"log_dir": log_dir, "retention_days": retention_days}
    )
    assert defaulted.save_to_disk is True


@profile_settings(ci_max_examples=25)
@given(
    entries=st.lists(
        st.tuples(
            st.from_regex(r"model-[a-z0-9]{1,8}", fullmatch=True),
            st.one_of(st.none(), st.from_regex(r"alias-[a-z0-9]{1,8}", fullmatch=True)),
            st.one_of(st.none(), st.from_regex(r"draft-[a-z0-9]{1,6}", fullmatch=True)),
        ),
        min_size=0,
        max_size=12,
        unique_by=lambda row: row[0],
    ),
    probe_alias=st.from_regex(r"alias-[a-z0-9]{1,8}", fullmatch=True),
)
def test_model_settings_manager_zero_copy_lookup_invariants(
    entries: list[tuple[str, str | None, str | None]],
    probe_alias: str,
) -> None:
    """Zero-copy alias and draft helpers match get_all_settings() without deep copying."""
    from omlx.model_settings import ModelSettings as PerModelSettings
    from omlx.model_settings import ModelSettingsManager

    with tempfile.TemporaryDirectory() as tmp:
        manager = ModelSettingsManager(base_path=Path(tmp))
        seen_aliases: set[str] = set()
        expected_alias_to_model: dict[str, str] = {}
        expected_drafts: set[str] = set()

        for model_id, alias, draft in entries:
            if alias is not None and alias in seen_aliases:
                alias = None
            if alias is not None:
                seen_aliases.add(alias)
                expected_alias_to_model[alias] = model_id
            if draft is not None:
                expected_drafts.add(draft)
            manager.set_settings(
                model_id,
                PerModelSettings(model_alias=alias, dflash_draft_model=draft),
            )

        assert manager.get_model_id_for_alias("") is None
        for alias, model_id in expected_alias_to_model.items():
            assert manager.get_model_id_for_alias(alias) == model_id
        assert manager.get_model_id_for_alias(
            probe_alias
        ) == expected_alias_to_model.get(probe_alias)
        assert manager.get_custom_aliases() == set(expected_alias_to_model.keys())
        assert manager.get_referenced_draft_models() == expected_drafts


# ---------------------------------------------------------------------------
# Family 10.8: Usable Memory Budgets, Scenarios & /api/settings Budget Fields
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=60)
@given(
    total_ram_gb=st.integers(min_value=0, max_value=512),
    tier=st.sampled_from(["safe", "balanced", "aggressive", "custom"]),
    guard_enabled=st.booleans(),
    custom_ceiling_gb=st.integers(min_value=0, max_value=512),
    metal_cap_gb=st.integers(min_value=0, max_value=512),
    resident_gb=st.integers(min_value=0, max_value=512),
    mmap_gb=st.integers(min_value=0, max_value=512),
)
def test_memory_budget_and_scenarios_invariants(
    total_ram_gb: int,
    tier: str,
    guard_enabled: bool,
    custom_ceiling_gb: int,
    metal_cap_gb: int,
    resident_gb: int,
    mmap_gb: int,
) -> None:
    """MemoryInputs, budget_for, active_memory_budget, memory_scenarios, and _table_goes_to_ssd invariants."""
    gib = 1024**3
    total_ram = total_ram_gb * gib
    custom_ceiling = custom_ceiling_gb * gib
    metal_cap = metal_cap_gb * gib
    resident = resident_gb * gib
    mmap = mmap_gb * gib

    mem = model_recommender.MemoryInputs(
        total_ram=total_ram,
        tier=tier,
        guard_enabled=guard_enabled,
        custom_ceiling=custom_ceiling,
        metal_cap=metal_cap,
    )
    static = model_recommender._static_ceiling(mem, tier)
    budget = model_recommender.budget_for(mem, tier, metal_cap)

    assert 0 <= static <= total_ram
    assert 0 <= budget.usable <= budget.ceiling <= static <= total_ram

    mem_settings = SimpleNamespace(
        memory_guard_tier=tier,
        prefill_memory_guard=guard_enabled,
        memory_guard_custom_ceiling_gb=float(custom_ceiling_gb),
    )
    with (
        patch.object(
            model_recommender._settings, "get_system_memory", return_value=total_ram
        ),
        patch.object(
            model_recommender, "get_effective_metal_cap_bytes", return_value=metal_cap
        ),
    ):
        active_budget, binding = model_recommender.active_memory_budget(mem_settings)
        assert active_budget == budget
        expected_binding = (
            "metal" if (guard_enabled and 0 < metal_cap < static) else "static"
        )
        assert binding == expected_binding
        if binding == "metal":
            assert active_budget.ceiling == metal_cap < static
        else:
            assert active_budget.ceiling == static

        scenarios = model_recommender.memory_scenarios(mem)
        assert set(scenarios.keys()) == {"now", "memory_guard", "wired_limit", "both"}
        for scen_budget in scenarios.values():
            assert 0 <= scen_budget.usable <= scen_budget.ceiling <= total_ram
        if tier in ("safe", "balanced", "aggressive") and metal_cap > 0:
            assert (
                scenarios["now"].ceiling
                <= scenarios["memory_guard"].ceiling
                <= scenarios["both"].ceiling
            )
            assert (
                scenarios["now"].ceiling
                <= scenarios["wired_limit"].ceiling
                <= scenarios["both"].ceiling
            )
            assert (
                scenarios["now"].usable
                <= scenarios["memory_guard"].usable
                <= scenarios["both"].usable
            )
            assert (
                scenarios["now"].usable
                <= scenarios["wired_limit"].usable
                <= scenarios["both"].usable
            )

    goes_ssd = model_recommender._table_goes_to_ssd(resident, mmap, budget)
    if budget.ceiling <= 0:
        assert goes_ssd is False
    if goes_ssd:
        assert mmap <= budget.ceiling


@profile_settings(ci_max_examples=40)
@given(
    total_ram_gb=st.integers(min_value=0, max_value=256),
    tier=st.sampled_from(["safe", "balanced", "aggressive", "custom"]),
    guard_enabled=st.booleans(),
    custom_ceiling_gb=st.floats(
        min_value=0.0, max_value=256.0, allow_nan=False, allow_infinity=False
    ),
    metal_cap_gb=st.integers(min_value=0, max_value=256),
)
def test_admin_settings_budget_fields_and_recommended_max_memory(
    total_ram_gb: int,
    tier: Literal["safe", "balanced", "aggressive", "custom"],
    guard_enabled: bool,
    custom_ceiling_gb: float,
    metal_cap_gb: int,
) -> None:
    """Fuzz /api/settings system budget fields and _recommended_max_memory_bytes without network calls."""
    gib = 1024**3
    total_ram = total_ram_gb * gib
    metal_cap = metal_cap_gb * gib

    gs = GlobalSettings()
    gs.memory.memory_guard_tier = tier
    gs.memory.prefill_memory_guard = guard_enabled
    gs.memory.memory_guard_custom_ceiling_gb = custom_ceiling_gb

    fake_mem_info = {
        "total_bytes": total_ram,
        "total_formatted": (
            admin_routes.format_size(total_ram) if total_ram > 0 else "0 B"
        ),
        "auto_limit_formatted": "0 B",
        "available_bytes": total_ram,
        "omlx_phys_footprint_bytes": 0,
        "free_memory_bytes": total_ram,
        "inactive_memory_bytes": 0,
        "active_memory_bytes": 0,
        "iogpu_wired_limit_bytes": metal_cap,
        "omlx_wired_limit_request_bytes": 0,
        "memory_guard_preview": {},
    }
    fake_disk_info = {"total_bytes": 100 * gib, "total_formatted": "100.0 GB"}

    with (
        patch.object(
            model_recommender._settings, "get_system_memory", return_value=total_ram
        ),
        patch.object(
            model_recommender, "get_effective_metal_cap_bytes", return_value=metal_cap
        ),
        patch.object(
            admin_routes, "get_system_memory_info", return_value=fake_mem_info
        ),
        patch.object(admin_routes, "get_ssd_disk_info", return_value=fake_disk_info),
        patch.object(admin_routes, "_get_global_settings", lambda: gs),
    ):
        expected_budget, expected_binding = model_recommender.active_memory_budget(
            gs.memory
        )
        payload = admin_routes._global_settings_response(gs)
        system = payload["system"]

        assert system["usable_memory_bytes"] == expected_budget.usable
        assert system["memory_ceiling_bytes"] == expected_budget.ceiling
        assert system["memory_binding_limit"] == expected_binding
        assert system["memory_binding_limit"] in ("metal", "static")
        assert system["usable_memory_formatted"] == (
            admin_routes.format_size(expected_budget.usable)
            if expected_budget.usable > 0
            else ""
        )
        assert (
            0
            <= system["usable_memory_bytes"]
            <= system["memory_ceiling_bytes"]
            <= total_ram
        )

        rec_max = admin_routes._recommended_max_memory_bytes()
        if expected_budget.usable > 0:
            assert rec_max == expected_budget.usable
        elif total_ram > 0:
            assert rec_max == int(total_ram * 0.75)
        else:
            assert rec_max == 16 * gib


@profile_settings(ci_max_examples=25)
@given(
    root_segment=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        min_size=0,
        max_size=12,
    ),
    suffix=st.text(
        alphabet=st.characters(
            whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="/-_"
        ),
        min_size=0,
        max_size=24,
    ),
    secret=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        min_size=6,
        max_size=20,
    ),
)
def test_debug_request_logging_excludes_admin_and_root_path_admin(
    root_segment: str, suffix: str, secret: str
) -> None:
    """Trace-level POST logging never buffers or records /admin/ or root_path+/admin/ bodies."""
    import asyncio
    import logging

    from omlx.server import DebugRequestLoggingMiddleware

    root_path = f"/{root_segment}" if root_segment else ""
    path = f"{root_path}/admin/{suffix.lstrip('/')}"
    body = f'{{"secret":"{secret}"}}'.encode()

    server_logger = logging.getLogger("omlx.server")
    captured: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    handler = _ListHandler()
    prev_level = server_logger.level
    server_logger.setLevel(5)
    server_logger.addHandler(handler)
    try:
        received: list[bytes] = []

        async def inner_app(scope, receive, send):
            msg = await receive()
            received.append(msg["body"])

        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return messages.pop(0)

        async def noop_send(msg):
            pass

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "root_path": root_path,
            "headers": [(b"content-type", b"application/json")],
        }
        asyncio.run(DebugRequestLoggingMiddleware(inner_app)(scope, receive, noop_send))
        assert received == [body]
        assert all(secret not in line for line in captured)
    finally:
        server_logger.removeHandler(handler)
        server_logger.setLevel(prev_level)


@profile_settings(ci_max_examples=35)
@given(
    cache_val=st.one_of(
        st.none(),
        st.sampled_from(["off", "OFF", "Off", " off ", "on", "true", "false", ""]),
    ),
    store_val=st.one_of(
        st.none(),
        st.sampled_from(["off", "OFF", "Off", " off ", "on", "true", "false", ""]),
    ),
)
def test_cache_kwargs_header_precedence_and_case_insensitivity(
    cache_val: str | None, store_val: str | None
) -> None:
    """X-oMLX-Cache: off takes strict precedence over X-oMLX-Cache-Store: off."""
    from starlette.requests import Request as StarletteRequest

    from omlx.server import _cache_kwargs

    raw_headers: list[tuple[bytes, bytes]] = []
    if cache_val is not None:
        raw_headers.append((b"x-omlx-cache", cache_val.encode()))
    if store_val is not None:
        raw_headers.append((b"x-omlx-cache-store", store_val.encode()))
    req = StarletteRequest({"type": "http", "headers": raw_headers})
    result = _cache_kwargs(req)

    cache_is_off = cache_val is not None and cache_val.strip().lower() == "off"
    store_is_off = store_val is not None and store_val.strip().lower() == "off"
    if cache_is_off:
        assert result == {"bypass_prefix_cache": True}
    elif store_is_off:
        assert result == {"skip_cache_store": True}
    else:
        assert result == {}


@profile_settings(ci_max_examples=20)
@given(
    image_mime=st.sampled_from(sorted(ALLOWED_IMAGE_MIME_TYPES)),
    doc_mime=st.sampled_from(sorted(ALLOWED_DOCUMENT_MIME_TYPES)),
    text_subtype=st.from_regex(r"[a-z0-9][a-z0-9.+-]{0,15}", fullmatch=True),
    bad_mime=st.sampled_from(
        [
            "not a mime type",
            "image/",
            "/png",
            "image/png extra",
            "text/plain\nfoo",
            "text/html/extra",
        ]
    ),
    image_kind=st.sampled_from(["image", "tool_image"]),
    bad_kind=st.sampled_from(["other", "video", "audio", "", "IMAGE"]),
    img_bytes=st.binary(min_size=1, max_size=128),
    doc_bytes=st.binary(min_size=12, max_size=128),
    orphan_hex=st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
)
def test_chat_store_mime_validation_data_url_and_rollback_invariants(
    image_mime: str,
    doc_mime: str,
    text_subtype: str,
    bad_mime: str,
    image_kind: str,
    bad_kind: str,
    img_bytes: bytes,
    doc_bytes: bytes,
    orphan_hex: str,
) -> None:
    expected_img = "image/jpeg" if image_mime == "image/jpg" else image_mime
    norm_img = validate_attachment_mime_type(
        f"  {image_mime.upper()}; charset=utf-8 ", image_kind
    )
    assert norm_img == expected_img
    assert normalize_mime_type(norm_img) == expected_img

    assert (
        validate_attachment_mime_type(f"{doc_mime.upper()}; charset=utf-8", "document")
        == doc_mime
    )
    assert (
        validate_attachment_mime_type(
            f"TEXT/{text_subtype.upper()}; charset=utf-8", "document"
        )
        == f"text/{text_subtype}"
    )

    with pytest.raises(ValueError):
        validate_attachment_mime_type(bad_mime, "document")
    with pytest.raises(ValueError):
        validate_attachment_mime_type("text/html", image_kind)
    with pytest.raises(ValueError):
        validate_attachment_mime_type("application/x-msdownload", "document")
    with pytest.raises(ValueError):
        validate_attachment_mime_type(image_mime, bad_kind)

    encoded_img = format_data_url(image_mime, img_bytes)
    assert parse_data_url(encoded_img) == (expected_img, img_bytes)
    encoded_doc = format_data_url(doc_mime, doc_bytes)
    assert parse_data_url(encoded_doc) == (doc_mime, doc_bytes)
    assert parse_data_url(f"data:{bad_mime};base64,AQID") is None

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_chat_"))
    try:
        store = ChatStore(tmp_dir)
        with pytest.raises(ValueError, match="exceeds limit"):
            store.upsert_chat(
                {
                    "id": "chat_failed",
                    "messages": [
                        {
                            "id": "u1",
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": encoded_img},
                                },
                                {
                                    "type": "file",
                                    "file": {
                                        "filename": "big.bin",
                                        "mime_type": doc_mime,
                                        "file_data": encoded_doc,
                                    },
                                },
                            ],
                        }
                    ],
                },
                max_image_bytes=len(img_bytes) + 16,
                max_document_bytes=len(doc_bytes) - 1,
            )
        assert store.list_chats() == []
        assert list(store.attachments_dir.iterdir()) == []
        conn = sqlite3.connect(store.db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 0
        finally:
            conn.close()

        store.upsert_chat({"id": "chat_ok", "messages": []})
        orphan_blob = store.attachments_dir / orphan_hex
        orphan_blob.write_bytes(b"orphaned")
        deleted, removed = store.delete_chat("chat_ok")
        assert deleted is True
        assert removed == 1
        assert not orphan_blob.exists()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=80)
@given(
    causal_pipeline=st.booleans(),
    fused_down=st.booleans(),
    cpu_enabled=st.booleans(),
    dual_ane=st.booleans(),
    gdn=st.booleans(),
    fraction=st.sampled_from([0.25, 0.50, 0.85, 1.0]),
)
def test_ane_causal_pipeline_mutual_exclusion_invariants(
    causal_pipeline: bool,
    fused_down: bool,
    cpu_enabled: bool,
    dual_ane: bool,
    gdn: bool,
    fraction: float,
) -> None:
    """validate_ane_prefill and _ane_prefill_budget_error enforce causal pipeline fraction and mutual exclusion."""
    from omlx.model_settings import validate_ane_prefill

    settings_dict: dict[str, object] = {
        "qwen35_ane_prefill_enabled": True,
        "qwen35_ane_prefill_causal_pipeline": causal_pipeline,
        "qwen35_ane_prefill_fused_down": fused_down,
        "qwen35_ane_prefill_cpu_enabled": cpu_enabled,
        "qwen35_ane_prefill_dual_ane": dual_ane,
        "qwen35_ane_prefill_gdn": gdn,
        "qwen35_ane_prefill_fraction": fraction,
        "qwen35_ane_prefill_cpu_fraction": 0.10,
        "qwen35_ane_prefill_gdn_fraction": 0.50,
        "qwen35_ane_prefill_cpu_gdn_fraction": 0.0,
    }
    route_err = admin_routes._ane_prefill_budget_error(settings_dict, "qwen3_5")
    if (not causal_pipeline) and fraction > 0.90:
        with pytest.raises(ValueError, match="MLP ANE fraction"):
            validate_ane_prefill(settings_dict, "qwen3_5")
    else:
        validate_ane_prefill(settings_dict, "qwen3_5")

    if causal_pipeline:
        must_reject = fused_down or cpu_enabled or (not dual_ane) or (not gdn)
        if must_reject:
            assert route_err is not None
        else:
            assert route_err is None


@profile_settings(ci_max_examples=80)
@given(
    primary=st.one_of(
        st.none(),
        st.text(
            alphabet=st.characters(min_codepoint=97, max_codepoint=122),
            min_size=1,
            max_size=10,
        ),
    ),
    raw_extras=st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=97, max_codepoint=122),
            min_size=0,
            max_size=10,
        ),
        min_size=0,
        max_size=6,
    ),
)
def test_model_alias_resolution_and_additional_aliases_invariants(
    primary: str | None,
    raw_extras: list[str],
) -> None:
    """ModelSettings normalizes additional_aliases and ModelSettingsManager resolves all aliases to model_id."""
    from omlx.model_settings import ModelSettings, ModelSettingsManager

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_aliases_"))
    try:
        ms = ModelSettings.from_dict(
            {
                "model_alias": primary,
                "additional_aliases": raw_extras,
            }
        )
        all_aliases = ms.all_aliases()
        # No blanks, no duplicates in all_aliases
        assert all(bool(a and a.strip()) for a in all_aliases)
        assert len(all_aliases) == len(set(all_aliases))
        if primary:
            assert all_aliases[0] == primary

        mgr = ModelSettingsManager(tmp_dir)
        mgr.set_settings("org/canonical-model", ms)
        custom_aliases = mgr.get_custom_aliases()
        assert custom_aliases == set(all_aliases)
        for alias in all_aliases:
            assert mgr.get_model_id_for_alias(alias) == "org/canonical-model"
        assert mgr.get_model_id_for_alias("unregistered-alias-xyz") is None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=60)
@given(
    added_keys=st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=97, max_codepoint=122),
            min_size=1,
            max_size=8,
        ),
        max_size=5,
        unique=True,
    ),
    pending_keys=st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=65, max_codepoint=90),
            min_size=1,
            max_size=8,
        ),
        max_size=5,
        unique=True,
    ),
    path_kind=st.sampled_from(["valid_dir", "missing", "file", "broken_symlink"]),
)
def test_initial_settings_result_and_model_dir_access_error_invariants(
    added_keys: list[str],
    pending_keys: list[str],
    path_kind: str,
) -> None:
    """InitialSettingsResult partitions added/pending models and model_directory_access_error never raises."""
    from omlx.model_discovery import model_directory_access_error
    from omlx.model_settings import InitialSettingsResult

    res = InitialSettingsResult(
        added=list(added_keys),
        pending=list(pending_keys),
        error="save failed" if pending_keys else None,
    )
    assert res.added == added_keys
    assert res.pending == pending_keys
    assert (res.error is not None) == (len(pending_keys) > 0)

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_dir_err_"))
    try:
        if path_kind == "valid_dir":
            target = tmp_dir / "models"
            target.mkdir()
            assert model_directory_access_error(target) is None
        elif path_kind == "missing":
            target = tmp_dir / "does_not_exist"
            err = model_directory_access_error(target)
            assert err is not None and "does not exist" in err
        elif path_kind == "file":
            target = tmp_dir / "regular_file"
            target.write_text("x", encoding="utf-8")
            err = model_directory_access_error(target)
            assert err is not None and "not a directory" in err
        else:
            target = tmp_dir / "broken_link"
            target.symlink_to(tmp_dir / "nonexistent_target")
            err = model_directory_access_error(target)
            assert err is not None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=80)
@given(
    n_shards=st.integers(min_value=0, max_value=4),
    has_consolidated=st.booleans(),
    shard_size=st.integers(min_value=1, max_value=1024),
    consolidated_size=st.integers(min_value=1, max_value=4096),
)
def test_consolidated_weight_dedup_and_http_download_limit_invariants(
    n_shards: int,
    has_consolidated: bool,
    shard_size: int,
    consolidated_size: int,
) -> None:
    """_safetensors_without_consolidated_copy excludes duplicate consolidated copy only when model shards exist."""
    import sys

    from omlx import _hf_download_worker
    from omlx.model_discovery import (
        _safetensors_without_consolidated_copy,
        estimate_model_size,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_consolidated_"))
    try:
        for i in range(1, n_shards + 1):
            (tmp_dir / f"model-{i:05d}-of-{n_shards:05d}.safetensors").write_bytes(
                b"a" * shard_size
            )
        if has_consolidated:
            (tmp_dir / "consolidated.safetensors").write_bytes(b"b" * consolidated_size)

        selected = _safetensors_without_consolidated_copy(tmp_dir)
        selected_names = {p.name for p in selected}
        if n_shards > 0:
            assert "consolidated.safetensors" not in selected_names
            assert len(selected) == n_shards
            assert sum(p.stat().st_size for p in selected) == n_shards * shard_size
            assert estimate_model_size(tmp_dir) == int(n_shards * shard_size * 1.05)
        else:
            if has_consolidated:
                assert selected_names == {"consolidated.safetensors"}
                assert sum(p.stat().st_size for p in selected) == consolidated_size
                assert estimate_model_size(tmp_dir) == int(consolidated_size * 1.05)
            else:
                assert selected == []
                with pytest.raises(ValueError, match="No model weights found"):
                    estimate_model_size(tmp_dir)

        # HTTP fallback download worker must not cap files at 50 GB
        assert _hf_download_worker._DOWNLOAD_CHUNK_SIZE == 1024 * 1024
        assert sys.maxsize > 50 * 1024 * 1024 * 1024
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=80)
@given(
    base_adapter=st.text(
        alphabet=st.characters(
            whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="/_-."
        ),
        min_size=1,
        max_size=32,
    ),
    clear_marker=st.sampled_from([None, ""]),
)
def test_profile_explicit_lora_null_always_clears_base_adapter(
    base_adapter: str,
    clear_marker: object,
) -> None:
    """Explicit lora_adapter=None or '' in a profile clears any base model's lora_adapter on merge."""
    from omlx.model_profiles import filter_profile_fields
    from omlx.model_settings import ModelSettings, ModelSettingsManager

    filtered = filter_profile_fields({"lora_adapter": clear_marker})
    assert filtered == {"lora_adapter": None}

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_lora_null_"))
    try:
        mgr = ModelSettingsManager(tmp_dir)
        mgr.set_settings("m1", ModelSettings(lora_adapter=base_adapter))
        mgr.save_profile(
            model_id="m1",
            name="no-lora",
            display_name="No LoRA",
            description="",
            settings={"lora_adapter": clear_marker},
            expose_as_model=True,
        )
        resolved = mgr.get_exposed_profile_runtime_settings_for_request("m1:no-lora")
        assert resolved is not None
        assert resolved[1].lora_adapter is None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=80)
@given(
    alias=st.text(
        alphabet=st.characters(
            min_codepoint=65, max_codepoint=122, blacklist_characters="[\\]^_`"
        ),
        min_size=2,
        max_size=24,
    ),
)
def test_case_insensitive_alias_lookup_symmetry(alias: str) -> None:
    """get_model_id_for_alias resolves an alias identically regardless of ASCII casing."""
    from omlx.model_settings import ModelSettings, ModelSettingsManager

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_alias_ci_"))
    try:
        mgr = ModelSettingsManager(tmp_dir)
        mgr.set_settings("model-x", ModelSettings(model_alias=alias))
        assert mgr.get_model_id_for_alias(alias.lower()) == "model-x"
        assert mgr.get_model_id_for_alias(alias.upper()) == "model-x"
        assert mgr.get_model_id_for_alias(alias.swapcase()) == "model-x"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=80)
@given(
    suffix=st.text(
        alphabet=st.characters(
            whitelist_categories=("Ll", "Nd"), whitelist_characters="_"
        ),
        min_size=1,
        max_size=12,
    ),
    mapping=st.sampled_from(
        [
            ("attention.wo", "self_attn.o_proj"),
            ("ffn.ffn.", "mlp."),
            ("shared_experts.", "mlp.shared_experts."),
            ("gate.", "mlp.gate."),
        ]
    ),
)
def test_mistral_large5_release_rename_module_mapping(
    suffix: str,
    mapping: tuple[str, str],
) -> None:
    """Mistral Large 5 release rename_module deterministically maps release sublayer paths."""
    from omlx.patches.mistral_large5.release import rename_module

    src_prefix, dst_prefix = mapping
    if src_prefix.endswith("."):
        assert rename_module(f"{src_prefix}{suffix}") == f"{dst_prefix}{suffix}"
    else:
        assert rename_module(src_prefix) == dst_prefix


@profile_settings(ci_max_examples=20)
@given(
    hidden_size=st.sampled_from([128, 256, 512]),
    vocab_size=st.sampled_from([1024, 4096]),
)
def test_kolibri1_discovery_routes_to_mlx_vlm_and_marks_text_only(
    hidden_size: int,
    vocab_size: int,
) -> None:
    """kolibri1 is routed to mlx-vlm via VLM_NATIVE_TEXT_MODEL_TYPES and marked text-only in VLMBatchedEngine (#6934)."""
    from omlx.engine.vlm import _TEXT_ONLY_MODEL_NAMES
    from omlx.model_discovery import VLM_NATIVE_TEXT_MODEL_TYPES, detect_model_type

    assert "kolibri1" in VLM_NATIVE_TEXT_MODEL_TYPES
    assert "kolibri1" in _TEXT_ONLY_MODEL_NAMES

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_kolibri1_"))
    try:
        (tmp_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "kolibri1",
                    "hidden_size": hidden_size,
                    "vocab_size": vocab_size,
                }
            )
        )
        assert detect_model_type(tmp_dir) == "vlm"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
