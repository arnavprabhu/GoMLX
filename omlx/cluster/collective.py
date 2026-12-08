# SPDX-License-Identifier: Apache-2.0
"""Safe localhost proof of the MLX distributed collective path."""

from __future__ import annotations

import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import Any


class CollectiveSmokeError(RuntimeError):
    """Raised when the local MLX collective diagnostic does not complete."""


LauncherRunner = Callable[..., subprocess.CompletedProcess[str]]


def _find_loopback_port_span(count: int = 2) -> int:
    """Find a currently free consecutive TCP port span on loopback."""

    if count < 1:
        raise ValueError("count must be positive")
    for _ in range(64):
        sockets: list[socket.socket] = []
        try:
            first = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(first)
            first.bind(("127.0.0.1", 0))
            starting_port = first.getsockname()[1]
            if starting_port + count - 1 > 65535:
                continue
            for offset in range(1, count):
                candidate = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sockets.append(candidate)
                candidate.bind(("127.0.0.1", starting_port + offset))
            return starting_port
        except OSError:
            continue
        finally:
            for candidate in sockets:
                candidate.close()
    raise CollectiveSmokeError("could not reserve a loopback port span")


def run_process_group_command(
    argv: Sequence[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    stdin: int | None = None,
    error_cls: type[Exception] = CollectiveSmokeError,
    timeout_label: str = "MLX collective did not finish within",
    tail_chars: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command in its own process group with a hard deadline."""

    process = subprocess.Popen(
        list(argv),
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env if env is not None else os.environ.copy() | {"PYTHONUNBUFFERED": "1"},
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        detail = stderr.strip() or stdout.strip()
        if tail_chars and detail:
            detail = detail[-tail_chars:]
        suffix = f": {detail}" if detail else ""
        raise error_cls(f"{timeout_label} {timeout:.2f}s{suffix}") from exc
    return subprocess.CompletedProcess(
        args=list(argv),
        returncode=process.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _run_launcher(
    argv: Sequence[str],
    *,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run MLX's launcher in its own process group with a hard deadline."""

    return run_process_group_command(argv, timeout=timeout)


def _run_local_smoke_worker(
    worker_module: str,
    record_type: str,
    *,
    timeout: float,
    runner: LauncherRunner,
    starting_port: int | None,
    launch_label: str,
    exit_label: str,
    missing_label: str,
    validate_record: Callable[[int, dict[str, Any]], str | None],
) -> tuple[int, float, dict[int, dict[str, Any]]]:
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    if starting_port is None:
        starting_port = _find_loopback_port_span(2)
    if not 1 <= starting_port <= 65534:
        raise ValueError("starting_port must leave room for two ranks")

    launcher = (
        "from mlx._distributed_utils.launch import main; raise SystemExit(main() or 0)"
    )
    argv = [
        sys.executable,
        "-c",
        launcher,
        "--backend",
        "ring",
        "--hosts",
        "127.0.0.1",
        "--repeat-hosts",
        "2",
        "--starting-port",
        str(starting_port),
        "--",
        sys.executable,
        "-m",
        worker_module,
    ]
    started_at = time.monotonic()
    try:
        completed = runner(argv, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CollectiveSmokeError(f"could not launch {launch_label}: {exc}") from exc

    records: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("type") == record_type:
            records.append(payload)

    detail = completed.stderr.strip()
    if completed.returncode != 0:
        suffix = f": {detail}" if detail else ""
        raise CollectiveSmokeError(
            f"{exit_label} exited with code {completed.returncode}{suffix}"
        )

    by_rank = {
        record["rank"]: record
        for record in records
        if isinstance(record.get("rank"), int)
    }
    if len(records) != 2 or set(by_rank) != {0, 1}:
        suffix = f": {detail}" if detail else ""
        raise CollectiveSmokeError(
            f"{missing_label} did not return one result from each rank{suffix}"
        )
    for rank, record in by_rank.items():
        if error := validate_record(rank, record):
            raise CollectiveSmokeError(error)
    return starting_port, time.monotonic() - started_at, by_rank


def run_local_collective_smoke(
    *,
    timeout: float = 20.0,
    runner: LauncherRunner = _run_launcher,
    starting_port: int | None = None,
) -> dict[str, Any]:
    """Run two local MLX ranks and verify a ring all-sum of ``1 + 2``."""

    def _validate(rank: int, record: dict[str, Any]) -> str | None:
        if record.get("size") != 2 or record.get("sum") != 3:
            return f"rank {rank} returned an invalid collective result: {record}"
        return None

    port, elapsed, by_rank = _run_local_smoke_worker(
        "omlx.cluster.collective_worker",
        "collective_result",
        timeout=timeout,
        runner=runner,
        starting_port=starting_port,
        launch_label="MLX collective",
        exit_label="MLX launcher",
        missing_label="MLX collective",
        validate_record=_validate,
    )
    try:
        mlx_version = importlib.metadata.version("mlx")
    except importlib.metadata.PackageNotFoundError:
        mlx_version = "unknown"
    return {
        "ok": True,
        "backend": "ring",
        "loopback_only": True,
        "rank_count": 2,
        "starting_port": port,
        "mlx_version": mlx_version,
        "expected_sum": 3,
        "elapsed_seconds": elapsed,
        "ranks": [by_rank[rank] for rank in (0, 1)],
    }


def run_local_pipeline_smoke(
    *,
    timeout: float = 30.0,
    runner: LauncherRunner = _run_launcher,
    starting_port: int | None = None,
) -> dict[str, Any]:
    """Execute a tiny sharded Nemotron-H forward pass across two local ranks."""

    def _validate(rank: int, record: dict[str, Any]) -> str | None:
        if (
            record.get("size") != 2
            or record.get("model_type") != "nemotron_h"
            or record.get("local_layer_count") != 2
            or record.get("local_cache_count") != 1
            or record.get("output_shape") != [1, 3, 32]
        ):
            return f"rank {rank} returned an invalid pipeline result: {record}"
        return None

    port, elapsed, by_rank = _run_local_smoke_worker(
        "omlx.cluster.pipeline_smoke_worker",
        "pipeline_result",
        timeout=timeout,
        runner=runner,
        starting_port=starting_port,
        launch_label="pipeline smoke",
        exit_label="MLX pipeline smoke",
        missing_label="pipeline smoke",
        validate_record=_validate,
    )
    checksums = [float(by_rank[rank]["checksum"]) for rank in (0, 1)]
    if abs(checksums[0] - checksums[1]) > 1e-4:
        raise CollectiveSmokeError(f"pipeline rank checksums differ: {checksums}")
    return {
        "ok": True,
        "backend": "ring",
        "loopback_only": True,
        "model_type": "nemotron_h",
        "rank_count": 2,
        "starting_port": port,
        "elapsed_seconds": elapsed,
        "ranks": [by_rank[rank] for rank in (0, 1)],
    }


def _run_local_minimax_decode_smoke(
    *,
    timeout: float = 45.0,
    runner: LauncherRunner = _run_launcher,
    starting_port: int | None = None,
) -> dict[str, Any]:
    """Run three tiny MiniMax decode steps through two real MLX ranks."""

    def _validate(rank: int, record: dict[str, Any]) -> str | None:
        expected_skip = rank != 0
        if (
            record.get("size") != 2
            or record.get("model_type") != "minimax_m3_vl"
            or record.get("steps") != 3
            or record.get("skip_logits") is not expected_skip
            or record.get("local_layer_count") != 2
            or record.get("local_cache_count") != 2
            or record.get("logprobs_width") != 128
        ):
            return f"rank {rank} returned an invalid MiniMax decode result: {record}"
        return None

    port, elapsed, by_rank = _run_local_smoke_worker(
        "omlx.cluster.minimax_decode_smoke_worker",
        "minimax_decode_result",
        timeout=timeout,
        runner=runner,
        starting_port=starting_port,
        launch_label="MiniMax decode smoke",
        exit_label="MLX MiniMax decode smoke",
        missing_label="MiniMax decode smoke",
        validate_record=_validate,
    )
    tokens = [int(by_rank[rank]["next_token"]) for rank in (0, 1)]
    if tokens[0] != tokens[1]:
        raise CollectiveSmokeError(f"MiniMax pipeline rank tokens differ: {tokens}")
    return {
        "ok": True,
        "backend": "ring",
        "loopback_only": True,
        "model_type": "minimax_m3_vl",
        "rank_count": 2,
        "steps": 3,
        "starting_port": port,
        "elapsed_seconds": elapsed,
        "ranks": [by_rank[rank] for rank in (0, 1)],
    }
