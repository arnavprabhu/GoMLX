# SPDX-License-Identifier: Apache-2.0
"""Verify windows whose live row count is chosen on the GPU.

A verify forward is built for a fixed number of rows before the host knows how
many of them are worth computing. Inside ``window`` the kernels made by
``kernel`` take the lazy count as one more input and leave the rows at or past
it unwritten, so the count never has to reach the host before the forward is
queued. A live row's values do not depend on the count.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import mlx.core as mx

from ._shared_metal import get_or_compile_kernel

_COUNT_INPUT = "live_row_count"

_STATE = threading.local()
_KERNELS: dict[str, object] = {}


def cache_key(name: str, *parts: str | None) -> str:
    """Cache key for a kernel built from ``parts`` (source, header, row, ...)."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update((part or "").encode())
        digest.update(b"\0")
    return f"{name}:{digest.hexdigest()}"


def _current() -> tuple[mx.array, int] | None:
    return getattr(_STATE, "window", None)


@contextmanager
def window(count: mx.array, rows: int) -> Iterator[None]:
    """Run the block with ``count`` (lazy, shape (1,)) live rows of ``rows``."""
    previous = _current()
    _STATE.window = (count.astype(mx.uint32), int(rows))
    try:
        yield
    finally:
        _STATE.window = previous


def active(rows: int) -> bool:
    """Whether a launch of ``rows`` rows runs inside a live window of that size."""
    current = _current()
    return current is not None and current[1] == rows


def settle(rows: int | None) -> None:
    """Record the live row count of the window the host just read, or clear it."""
    _STATE.settled = None if rows is None else int(rows)


def settled() -> int | None:
    """Live row count of the last window the host read."""
    return getattr(_STATE, "settled", None)


@contextmanager
def paused() -> Iterator[None]:
    """Run the block outside any live window, for a kernel's own self-check."""
    previous = _current()
    _STATE.window = None
    try:
        yield
    finally:
        _STATE.window = previous


def grid_rows(axis: int) -> Callable[[dict[str, object]], int]:
    """``rows`` for a kernel whose grid axis ``axis`` counts rows."""

    def rows(launch: dict[str, object]) -> int:
        grid = launch["grid"]
        assert isinstance(grid, tuple)
        return int(grid[axis])

    return rows


def template_rows(key: str) -> Callable[[dict[str, object]], int | None]:
    """``rows`` for a kernel whose template value ``key`` is the row count."""

    def rows(launch: dict[str, object]) -> int | None:
        template = launch["template"]
        assert isinstance(template, list)
        for name, value in template:
            if name == key:
                return int(value)
        return None

    return rows


class _LiveKernel:
    __slots__ = ("_plain", "_live", "_rows", "_make")

    def __init__(
        self,
        plain: Callable[..., list[mx.array]],
        make: Callable[[], Callable[..., list[mx.array]]],
        rows: Callable[[dict[str, object]], int | None],
    ):
        self._plain = plain
        self._make = make
        self._live: Callable[..., list[mx.array]] | None = None
        self._rows = rows

    def __call__(self, *args: object, **launch: object) -> list[mx.array]:
        current = _current()
        if current is None or args or self._rows(launch) != current[1]:
            return self._plain(*args, **launch)
        if self._live is None:
            self._live = self._make()
        inputs = launch["inputs"]
        assert isinstance(inputs, list)
        launch["inputs"] = [*inputs, current[0]]
        return self._live(**launch)


def kernel(
    *,
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    rows: Callable[[dict[str, object]], int | None],
    row: str | None = None,
    live_source: str | None = None,
    header: str = "",
    ensure_row_contiguous: bool = True,
    cache: dict[str, object] | None = None,
) -> _LiveKernel:
    """Metal kernel via ``_shared_metal.get_or_compile_kernel`` that skips tail rows inside ``window``.

    ``rows(launch)`` gives the row count of a launch from its keyword
    arguments. ``row`` is a Metal expression for the first row a threadgroup
    computes: threadgroups whose first row is not live return at once.
    ``live_source`` replaces that with a whole source that reads
    ``live_row_count[0]`` itself.
    """
    target_cache = _KERNELS if cache is None else cache
    if live_source is None:
        live_source = (
            f"\n    if (({row}) >= int({_COUNT_INPUT}[0])) {{ return; }}\n" + source
        )
    key = cache_key(name, source, live_source, header, row)
    plain = get_or_compile_kernel(
        target_cache,
        name,
        input_names,
        output_names,
        source,
        header,
        ensure_row_contiguous=ensure_row_contiguous,
        key=key,
    )

    def make() -> Callable[..., list[mx.array]]:
        compiled: Callable[..., list[mx.array]] = get_or_compile_kernel(
            target_cache,
            name + "_live",
            [*input_names, _COUNT_INPUT],
            output_names,
            live_source,
            header,
            ensure_row_contiguous=ensure_row_contiguous,
            key=key + ":live",
        )
        return compiled

    return _LiveKernel(plain, make, rows)
