# SPDX-License-Identifier: Apache-2.0
"""Shared LRU slot cache and expert-major offload helpers."""

from __future__ import annotations

import logging
from concurrent.futures import wait
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..scheduler import _sync_and_clear_cache
from .moe_expert_offload import (
    _DTYPES,
    CheckpointExpertStore,
    _GLUStoreView,
    _io_batch,
    _io_pool,
    _is_mtp_path,
    _minimum_experts,
    _resolve_model_dir,
)

INFLIGHT_BYTES = 512 * 1024 * 1024


def _fields(lin) -> tuple[str, ...]:
    return ("weight", "scales") + (("biases",) if lin.get("biases") is not None else ())


def is_quantized_switch_linear(lin) -> bool:
    return type(lin).__name__ == "QuantizedSwitchLinear" and all(
        hasattr(lin, a) for a in ("group_size", "bits", "mode")
    )


def resolve_switch_glu_view(
    glu,
    store: CheckpointExpertStore,
    path: str,
    layout: list[tuple[str, tuple[str, ...]]],
    *,
    allow_per_expert: bool = False,
):
    """Validate checkpoint tensors against a SwitchGLU-like module layout."""
    for lin_name, _ in layout:
        lin = glu.get(lin_name)
        if lin is None or not is_quantized_switch_linear(lin):
            return None, f"{lin_name} is not a QuantizedSwitchLinear"
        if "bias" in lin:
            return None, f"{lin_name} has per-expert bias (unsupported)"
    n_experts = glu[layout[0][0]]["weight"].shape[0]
    stacked = _GLUStoreView(store, path)
    if allow_per_expert:
        parent = path.rsplit(".", 1)[0] if "." in path else ""
        view = (
            stacked
            if stacked.has("gate_proj", "weight")
            else _GLUStoreView(store, parent, per_expert=True)
        )
    else:
        view = stacked
    for lin_name, sources in layout:
        lin = glu[lin_name]
        for field in _fields(lin):
            module_shape = tuple(lin[field].shape)
            if module_shape[1] % len(sources):
                return None, f"{lin_name}.{field} rows do not split into {sources}"
            want = (
                module_shape[0],
                module_shape[1] // len(sources),
                *module_shape[2:],
            )
            for src in sources:
                if view is stacked:
                    checks = [(view._name(src, field, 0), want)]
                else:
                    checks = [
                        (view._name(src, field, e), want[1:]) for e in range(n_experts)
                    ]
                for name, want_shape in checks:
                    if not store.has(name):
                        return None, f"checkpoint has no tensor {name!r}"
                    shape, dtype = store.spec(name)
                    if shape != want_shape:
                        return None, f"{name!r} shape {shape} != expected {want_shape}"
                    if dtype not in _DTYPES:
                        return None, f"{name!r} has unsupported dtype {dtype!r}"
    return view, None


class SlotCache:
    """LRU slots living inside the module's own projection tensors."""

    moe_offload_cache = True

    def __init__(self, glu, capacity: int, view: _GLUStoreView, projs=(), layout=None):
        self.glu = glu
        self.view = view
        self.layout = (
            list(layout) if layout is not None else [(p, (p,)) for p in projs]
        )
        self.n_experts = glu[self.layout[0][0]]["weight"].shape[0]
        self.capacity = min(capacity, self.n_experts)
        self.resident: dict[str, list] = {}
        self.global_scales: dict[str, mx.array] = {}
        for lin_name, _ in self.layout:
            lin = glu[lin_name]
            arrays = []
            for field in _fields(lin):
                src = lin[field]
                slots = mx.zeros((self.capacity, *src.shape[1:]), dtype=src.dtype)
                setattr(lin, field, slots)
                arrays.append(slots)
            if "global_scale" in lin:
                self.global_scales[lin_name] = lin["global_scale"]
                lin.global_scale = mx.ones((self.capacity,), dtype=mx.float32)
                arrays += [self.global_scales[lin_name], lin["global_scale"]]
            self.resident[lin_name] = arrays
        self.slot_of: dict[int, int] = {}
        self.slot_expert = [0] * self.capacity
        self.free = list(range(self.capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        self.warm = False
        self._writes: list[tuple[str, str, int, int, str]] = []
        for lin_name, sources in self.layout:
            lin = glu[lin_name]
            rows = lin["weight"].shape[1] // len(sources)
            for field in _fields(lin):
                for j, src in enumerate(sources):
                    self._writes.append((lin_name, field, j * rows, rows, src))
        self.expert_bytes = sum(
            view.plan(src, field, 0).nbytes for _, field, _, _, src in self._writes
        )

    def ensure(self, idx: mx.array) -> None:
        if self.warm:
            return
        self.ensure_ids(idx.reshape(-1).tolist())

    def ensure_ids(self, ids) -> None:
        """Load missing experts through the shared reader and protect current hits."""
        needed = list(dict.fromkeys(int(e) for e in ids))
        misses = []
        for e in needed:
            if e in self.slot_of:
                self.slot_of[e] = self.slot_of.pop(e)
                self.hits += 1
            else:
                misses.append(e)
        if not misses:
            return
        protected = set(needed)
        pending: dict[int, list] = {}
        pool = _io_pool()
        window = 0
        if pool is not None:
            window = max(
                1, min(_io_batch(), INFLIGHT_BYTES // max(1, self.expert_bytes))
            )
        submitted = 0

        def plans(e):
            return [
                (write, self.view.plan(write[4], write[1], e)) for write in self._writes
            ]

        def submit(limit):
            nonlocal submitted
            if pool is None:
                return
            while submitted < min(limit, len(misses)):
                e = misses[submitted]
                submitted += 1
                pending[e] = [
                    (write, plan, pool.submit(CheckpointExpertStore.read, plan))
                    for write, plan in plans(e)
                ]

        try:
            submit(window)
            for done, e in enumerate(misses):
                submit(done + window)
                if e in pending:
                    raws = [(write, plan, f.result()) for write, plan, f in pending[e]]
                else:
                    raws = [
                        (write, plan, CheckpointExpertStore.read(plan))
                        for write, plan in plans(e)
                    ]
                if self.free:
                    slot = self.free.pop()
                else:
                    victim = next(v for v in self.slot_of if v not in protected)
                    slot = self.slot_of.pop(victim)
                    self.map[victim] = -1
                for (lin_name, field, row0, rows, _), plan, raw in raws:
                    target = self.glu[lin_name][field]
                    array = CheckpointExpertStore.to_mx(plan, raw)
                    if row0 == 0 and rows == target.shape[1]:
                        target[slot] = array
                    else:
                        target[slot, row0 : row0 + rows] = array
                self.slot_expert[slot] = e
                if self.global_scales:
                    rows = mx.array(self.slot_expert)
                    for proj, scale in self.global_scales.items():
                        self.glu[proj]["global_scale"][:] = scale[rows]
                self.slot_of[e] = slot
                self.map[e] = slot
                self.misses += 1
                self.fetched_bytes += sum(plan.nbytes for _, plan, _ in raws)
                pending.pop(e, None)
                del raws
        finally:
            futures = [f for group in pending.values() for _, _, f in group]
            for future in futures:
                future.cancel()
            if futures:
                wait(futures)
        self.warm = len(self.slot_of) == self.n_experts


def run_slot_routed(
    cache: SlotCache,
    flat_x: mx.array,
    indices: mx.array,
    run_fits,
    run_major,
    *,
    resident_first: bool = False,
):
    """Run routed MoE computation inside ``SlotCache`` or via expert-major chunks."""
    flat_i = indices.reshape(-1, indices.shape[-1])
    n_tok, k = flat_i.shape
    if k > cache.capacity:
        raise ValueError("Expert cache capacity is smaller than routing top-k")
    fits = n_tok * k <= cache.capacity or n_tok == 1
    ids = None
    if not fits:
        ids = flat_i.reshape(-1).tolist()
        fits = len(set(ids)) <= cache.capacity
    if fits:
        cache.ensure(indices)
        return run_fits(mx.take(cache.map, indices)), True
    return (
        forward_expert_major(
            cache, flat_x, ids, k, run_major, resident_first=resident_first
        ),
        False,
    )


def forward_expert_major(
    cache: SlotCache,
    flat_x: mx.array,
    ids: list[int],
    k: int,
    run_chunk,
    *,
    resident_first: bool = False,
) -> mx.array:
    """Sort routes by expert, run in chunks of cache.capacity, and unsort."""
    ids_np = np.asarray(ids, dtype=np.int64)
    if resident_first:
        resident = np.zeros(cache.n_experts, dtype=bool)
        resident[list(cache.slot_of)] = True
        order = np.argsort(ids_np + cache.n_experts * ~resident[ids_np], kind="stable")
    else:
        order = np.argsort(ids_np, kind="stable")
    sorted_ids = ids_np[order]
    run_starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_ids)) + 1))
    cuts = run_starts[:: cache.capacity].tolist() + [len(ids)]
    outs = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        chunk_ids = sorted_ids[start:end]
        cache.ensure_ids(np.unique(chunk_ids).tolist())
        slots = mx.take(cache.map, mx.array(chunk_ids, dtype=mx.int32))
        t_idx = mx.array(order[start:end] // k, dtype=mx.int32)
        xe = mx.take(flat_x, t_idx, axis=0)
        o = run_chunk(xe, slots)
        mx.eval(o)
        outs.append(o)
    out = mx.concatenate(outs, axis=0)
    inverse = mx.array(np.argsort(order, kind="stable"), dtype=mx.int32)
    return mx.take(out, inverse, axis=0)


def iter_matching_modules(model, predicate):
    seen = set()

    def walk(parent, key, obj, path):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if predicate(obj):
            yield (parent, key, obj, path)
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(obj, k, v, f"{path}.{k}" if path else k)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from walk(obj, i, v, f"{path}.{i}")

    yield from walk(None, None, model, "")


def apply_slot_offload(
    model,
    model_path: str | Path,
    resident_fraction: float,
    *,
    label: str,
    logger: logging.Logger,
    predicate,
    resolve_fn,
    layout_fn,
    wrapper_cls,
    mtp_resident: bool = False,
) -> int:
    targets = list(iter_matching_modules(model, predicate))
    if not targets:
        return 0
    model_dir = _resolve_model_dir(model_path)
    if model_dir is None:
        return 0
    minimum = _minimum_experts(model_dir)
    store = CheckpointExpertStore(model_dir)
    if not store:
        logger.warning("%s: no safetensors under %s", label, model_dir)
        return 0
    wrapped = 0
    total_bytes = resident_bytes = 0
    for parent, key, glu, path in targets:
        if mtp_resident and _is_mtp_path(path):
            continue
        view, reason = resolve_fn(glu, store, path)
        if view is None:
            logger.info("%s: skipping %s (%s)", label, path, reason)
            continue
        layout = layout_fn(glu)
        n_experts = glu[layout[0][0]]["weight"].shape[0]
        capacity = min(n_experts, max(minimum, round(n_experts * resident_fraction)))
        layer_bytes = sum(
            int(np.prod(lin[f].shape)) * lin[f].dtype.size
            for lin_name, _ in layout
            for lin in (glu[lin_name],)
            for f in _fields(lin)
        )
        total_bytes += layer_bytes
        resident_bytes += layer_bytes * capacity // n_experts
        new = wrapper_cls(glu, capacity, view)
        if isinstance(parent, nn.Module):
            setattr(parent, key, new)
        else:
            parent[key] = new
        wrapped += 1
        _sync_and_clear_cache()
    if wrapped:
        logger.info(
            "%s: wrapped %d layers at %.1f%% residency "
            "(expert tables: %.2f GB total, %.2f GB resident)%s",
            label,
            wrapped,
            100 * resident_fraction,
            total_bytes / 1e9,
            resident_bytes / 1e9,
            ", draft head resident" if mtp_resident else "",
        )
    return wrapped


class SlotOffloadedSwitchGLU(nn.Module):
    """Base SwitchGLU wrapper backed by a :class:`SlotCache`."""

    def __init__(self, glu, capacity: int, view: _GLUStoreView, *, projs=(), layout=None):
        super().__init__()
        self.cache = SlotCache(glu, capacity, view, projs=projs, layout=layout)

    def _run_routed(self, x: mx.array, indices: mx.array, scores, weighted_sum: bool):
        c = self.cache
        y, fits = run_slot_routed(
            c,
            x.reshape(-1, x.shape[-1]),
            indices,
            lambda slots: c.glu(x, slots, scores=scores, weighted_sum=weighted_sum),
            lambda xe, slots: c.glu(xe, slots.reshape(-1, 1))[:, 0, :],
        )
        if fits:
            return y, True
        return y.reshape(indices.shape + (x.shape[-1],)), False
