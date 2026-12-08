# SPDX-License-Identifier: Apache-2.0
"""Shared run-registry and SSE event helpers for admin benchmarks."""


def get_active_run_from(runs: dict):
    """Return the first active benchmark run from a registry dict."""
    for run in runs.values():
        if run.status == "running":
            return run
    return None


def cleanup_old_runs_from(runs: dict, *, max_runs: int = 10) -> None:
    """Evict oldest finished runs beyond max_runs from a registry dict."""
    completed = [
        bid
        for bid, run in runs.items()
        if run.status in ("completed", "cancelled", "error")
    ]
    overflow = len(completed) - max_runs
    if overflow > 0:
        for bid in completed[:overflow]:
            del runs[bid]


async def emit_run_event(run, event: dict, terminal_types) -> None:
    """Append an event to a run log and wake waiting SSE subscribers."""
    async with run.cond:
        run.events.append(event)
        if event.get("type") in terminal_types:
            run.terminal = True
        run.cond.notify_all()
