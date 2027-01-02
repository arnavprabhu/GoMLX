# SPDX-License-Identifier: Apache-2.0
"""TurboQuant KV cache — thin wrapper around mlx_vlm.turboquant.

Core implementation (codecs, Metal kernels, TurboQuantKVCache) lives in
mlx-vlm.  This module re-exports the public API and adds
BatchTurboQuantKVCache (inherits TurboQuantKVCache) for omlx's
continuous-batching scheduler.
"""

from __future__ import annotations

import logging
import math
import threading
import weakref
from typing import TYPE_CHECKING

import mlx.core as mx

from .patches.vlm_batch_kv_capacity import _EARLY_GROWTH_MIN_BYTES
from .utils.metal_sync import _sync_and_clear_cache

if TYPE_CHECKING:
    from typing import List, Optional

logger = logging.getLogger(__name__)

_LEFT_PADDING_MASK_ENTRY = tuple[weakref.ReferenceType, tuple[int, ...]]
_LEFT_PADDING_DECODE_MASKS: dict[int, _LEFT_PADDING_MASK_ENTRY] = {}


def _tag_left_padding_decode_mask(mask: mx.array, pads: list[int]) -> None:
    key = id(mask)
    padded = tuple(int(p) for p in pads)

    def _drop(reference, key=key):
        entry = _LEFT_PADDING_DECODE_MASKS.get(key)
        if entry is not None and entry[0] is reference:
            _LEFT_PADDING_DECODE_MASKS.pop(key, None)

    _LEFT_PADDING_DECODE_MASKS[key] = (weakref.ref(mask, _drop), padded)


def _left_padding_decode_mask_pads(
    mask: mx.array,
) -> tuple[int, ...] | None:
    entry = _LEFT_PADDING_DECODE_MASKS.get(id(mask))
    if entry is None or entry[0]() is not mask:
        return None
    return entry[1]


_DEPS_LOADED = False
_LAZY_EXPORTS = frozenset(
    {
        "TurboQuantKVCache",
        "BatchTurboQuantKVCache",
        "TurboQuantMSEState",
        "TurboQuantProdState",
        "TurboQuantPolarState",
        "TurboQuantPolarProdState",
        "TurboQuantSplitState",
        "_build_codec",
        "_concat_state",
        "_QuantizedStateProxy",
        "_reserve_state_capacity",
        "_slice_state",
        "_slice_state_range",
        "_state_length",
        "_state_nbytes",
        "_validate_bits",
        "_write_state",
        "KVCache",
        "_BaseCache",
        "create_attention_mask",
        "create_causal_mask",
        "dynamic_roll",
    }
)


def turboquant_enabled(bits: Optional[float], scheme: Optional[str] = None) -> bool:
    if bits is None:
        return False
    if scheme == "turboquant":
        return True
    bits = float(bits)
    return not math.isclose(bits, round(bits), abs_tol=1e-6)


@classmethod
def _from_cache(cls, cache, bits, seed=0):
    result = cls(bits=bits, seed=seed)
    if callable(getattr(cache, "keys_and_values", None)):
        keys, values = (
            cache.keys_and_values() if cache.keys is not None else (None, None)
        )
    else:
        keys, values = cache.state
    if keys is not None:
        result._head_dim = int(keys.shape[-1])
        result.update_and_fetch(keys, values)
    return result


__all__ = [
    "TurboQuantKVCache",
    "BatchTurboQuantKVCache",
    "turboquant_enabled",
]


def quantized_cache_class(scheme: str = "turboquant"):
    """Resolve the packed cache format without loading native kernels."""
    if scheme == "turboquant":
        return __getattr__("TurboQuantKVCache")
    if scheme in ("affine4", "affine8"):
        from .affine4 import Affine4KVCache, Affine8KVCache

        return Affine8KVCache if scheme == "affine8" else Affine4KVCache
    raise ValueError(f"Unknown KV cache quantization scheme: {scheme}")


def _quantization_config(cache):
    return (getattr(cache, "quantization_scheme", "turboquant"), cache.bits, cache.seed)


# ---------------------------------------------------------------------------
# Codec rebuild for SSD cache reconstruction
# ---------------------------------------------------------------------------


def _infer_packed_head_dim(packed_width: int, bits: int) -> int:
    if packed_width <= 0 or bits <= 0:
        raise ValueError(
            f"Invalid TurboQuant packed shape: packed_width={packed_width}, bits={bits}"
        )
    lo = ((packed_width - 1) * 32) // bits + 1
    hi = (packed_width * 32) // bits
    first = ((lo + 7) // 8) * 8
    candidates = list(range(first, hi + 1, 8))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and lo == hi:
        return lo
    raise ValueError(
        f"Ambiguous TurboQuant head_dim for packed_width={packed_width}, "
        f"bits={bits}: candidates={candidates}; explicit head_dim required"
    )


def _infer_head_dim(state, bits: int | float, head_dim: int | None = None) -> int:
    """Infer head_dim from a TQ quantized state, or return explicit head_dim."""
    if head_dim is not None and int(head_dim) > 0:
        return int(head_dim)
    _ensure_deps()
    if isinstance(state, TurboQuantPolarState):
        return int(state.radii.shape[-1]) * (1 << len(state.level_indices))
    if isinstance(state, TurboQuantPolarProdState):
        return _infer_head_dim(state.polar_state, bits)
    if isinstance(state, TurboQuantSplitState):
        low_bits = math.floor(bits)
        high_bits = math.ceil(bits)
        return _infer_head_dim(state.low, low_bits) + _infer_head_dim(
            state.high, high_bits
        )
    if isinstance(state, TurboQuantMSEState):
        return _infer_packed_head_dim(int(state.indices.shape[-1]), int(bits))
    if isinstance(state, TurboQuantProdState):
        mse_bits = max(int(bits) - 1, 0)
        if mse_bits == 0 or int(state.mse_indices.shape[-1]) == 0:
            return _infer_packed_head_dim(int(state.qjl_signs.shape[-1]), 1)
        return _infer_packed_head_dim(int(state.mse_indices.shape[-1]), mse_bits)
    raise TypeError(f"Cannot infer head_dim from state type: {type(state).__name__}")


def _rebuild_codecs(tq_cache, key_state, value_state) -> None:
    """Rebuild TQ codecs deterministically from (head_dim, bits, seed).

    TQ codecs (rotation matrices, codebooks) are fully determined by
    (head_dim, bits, seed) for integer bit-widths — no data dependency.
    This allows rebuilding codecs without the original fp16 tensors,
    which is needed when reconstructing from SSD cache.
    """
    _ensure_deps()
    bits = tq_cache.bits
    seed = tq_cache.seed
    fractional = not math.isclose(bits, round(bits), abs_tol=1e-6)
    key_bits = int(math.floor(bits) if fractional else bits)
    val_bits = int(math.ceil(bits) if fractional else bits)

    explicit_dim = getattr(tq_cache, "_head_dim", 0) or (
        tq_cache.key_codec.dim if tq_cache.key_codec is not None else 0
    )
    try:
        head_dim = _infer_head_dim(key_state, key_bits, head_dim=explicit_dim or None)
    except ValueError:
        if value_state is not None and val_bits != key_bits and not explicit_dim:
            head_dim = _infer_head_dim(value_state, val_bits)
        else:
            raise
    tq_cache._head_dim = head_dim

    dummy = mx.zeros((1, 1, 1, head_dim))
    tq_cache.key_codec = _build_codec(dummy, key_bits, mode="mse", seed=seed)
    tq_cache.value_codec = _build_codec(dummy, val_bits, mode="mse", seed=seed + 1)


def _concat_state_token_axis(states):
    """Concatenate TurboQuant states along token axis with a low-churn fast path."""
    _ensure_deps()
    if not states:
        return None
    if len(states) == 1:
        state = states[0]
        return state._state if isinstance(state, _QuantizedStateProxy) else state

    unwrapped = [
        state._state if isinstance(state, _QuantizedStateProxy) else state
        for state in states
    ]
    first = unwrapped[0]
    if isinstance(first, TurboQuantMSEState) and all(
        isinstance(state, TurboQuantMSEState) for state in unwrapped
    ):
        return TurboQuantMSEState(
            mx.concatenate([state.norms for state in unwrapped], axis=2),
            mx.concatenate([state.indices for state in unwrapped], axis=2),
        )

    result = first
    for state in unwrapped[1:]:
        result = _concat_state(result, state)
    return result


# ---------------------------------------------------------------------------
# Batch-level state helpers (axis-0 operations)
# ---------------------------------------------------------------------------


def _filter_state(state, indices):
    """Index-select along batch dimension (axis 0)."""
    _ensure_deps()
    if state is None:
        return None
    if isinstance(state, TurboQuantMSEState):
        return TurboQuantMSEState(state.norms[indices], state.indices[indices])
    if isinstance(state, TurboQuantProdState):
        return TurboQuantProdState(
            state.norms[indices],
            state.mse_indices[indices],
            state.residual_norms[indices],
            state.qjl_signs[indices],
        )
    if isinstance(state, TurboQuantPolarState):
        return TurboQuantPolarState(
            state.radii[indices],
            tuple(level[indices] for level in state.level_indices),
        )
    if isinstance(state, TurboQuantPolarProdState):
        return TurboQuantPolarProdState(
            state.norms[indices],
            _filter_state(state.polar_state, indices),
            state.residual_norms[indices],
            state.qjl_signs[indices],
        )
    if isinstance(state, TurboQuantSplitState):
        return TurboQuantSplitState(
            _filter_state(state.low, indices),
            _filter_state(state.high, indices),
        )
    raise TypeError(f"Unsupported state type: {type(state)!r}")


def _concat_state_batch(states):
    """Concatenate a list of states along batch dimension (axis 0)."""
    _ensure_deps()
    if not states:
        return None
    first = states[0]
    if isinstance(first, TurboQuantMSEState):
        return TurboQuantMSEState(
            mx.concatenate([s.norms for s in states], axis=0),
            mx.concatenate([s.indices for s in states], axis=0),
        )
    if isinstance(first, TurboQuantProdState):
        return TurboQuantProdState(
            mx.concatenate([s.norms for s in states], axis=0),
            mx.concatenate([s.mse_indices for s in states], axis=0),
            mx.concatenate([s.residual_norms for s in states], axis=0),
            mx.concatenate([s.qjl_signs for s in states], axis=0),
        )
    if isinstance(first, TurboQuantPolarState):
        return TurboQuantPolarState(
            mx.concatenate([s.radii for s in states], axis=0),
            tuple(
                mx.concatenate(
                    [states[j].level_indices[i] for j in range(len(states))], axis=0
                )
                for i in range(len(first.level_indices))
            ),
        )
    if isinstance(first, TurboQuantPolarProdState):
        return TurboQuantPolarProdState(
            mx.concatenate([s.norms for s in states], axis=0),
            _concat_state_batch([s.polar_state for s in states]),
            mx.concatenate([s.residual_norms for s in states], axis=0),
            mx.concatenate([s.qjl_signs for s in states], axis=0),
        )
    if isinstance(first, TurboQuantSplitState):
        return TurboQuantSplitState(
            _concat_state_batch([s.low for s in states]),
            _concat_state_batch([s.high for s in states]),
        )
    raise TypeError(f"Unsupported state type: {type(first)!r}")


# Each growth copies the whole packed state, so long caches grow by 1/64 of
# their length instead of the stock 256 tokens.
_MIN_GROWTH_STEP = 256


def _growth_step(tokens: int) -> int:
    """Capacity step of a quantized cache that holds ``tokens``."""
    return max(_MIN_GROWTH_STEP, (tokens >> 6) // _MIN_GROWTH_STEP * _MIN_GROWTH_STEP)


# Room for a decode step or a verify block without a growth copy.
_MIN_SPARE_TOKENS = 64


def _spare_capacity(tokens: int) -> int:
    """Next growth-step boundary past ``tokens + _MIN_SPARE_TOKENS``."""
    step = _growth_step(tokens)
    return (tokens + _MIN_SPARE_TOKENS + step - 1) // step * step


def _state_rows(state) -> int:
    """Batch rows of a packed state."""
    first = state[0]
    return int(first.shape[0]) if isinstance(first, mx.array) else _state_rows(first)


def _allocate_state_rows(state, rows: int, capacity: int):
    """Zero state shaped like ``state`` with ``rows`` rows and ``capacity`` tokens."""
    fields = [
        (
            mx.zeros((rows, a.shape[1], capacity, *a.shape[3:]), dtype=a.dtype)
            if isinstance(a, mx.array)
            else _allocate_state_rows(a, rows, capacity)
        )
        for a in state
    ]
    return type(state)(*fields) if hasattr(state, "_fields") else tuple(fields)


def _write_state_block(dst, src, row: int, start: int) -> None:
    """Write ``src`` into ``dst`` at batch row ``row`` and token column ``start``."""
    for dst_field, src_field in zip(dst, src):
        if isinstance(dst_field, mx.array):
            rows, length = src_field.shape[0], src_field.shape[2]
            dst_field[row : row + rows, :, start : start + length] = src_field
        else:
            _write_state_block(dst_field, src_field, row, start)


def _place_states(reference, placements, rows: int, capacity: int):
    """Write ``(state, row, start)`` placements into one zero buffer."""
    out = _allocate_state_rows(reference, rows, capacity)
    for state, row, start in placements:
        if state is not None:
            _write_state_block(out, state, row, start)
    return out


def _join_state_token_axis(states, capacity: int):
    """Concatenate states along the token axis into a buffer of ``capacity``."""
    placements = []
    start = 0
    for state in states:
        placements.append((state, 0, start))
        start += _state_length(state)
    return _place_states(states[0], placements, _state_rows(states[0]), capacity)


def _write_state_rows(dst, src, starts):
    """Write row ``b`` of ``src`` at token column ``starts[b]`` of ``dst``."""
    length = _state_length(src)
    for dst_field, src_field in zip(dst, src):
        if isinstance(dst_field, mx.array):
            for row, start in enumerate(starts):
                dst_field[row : row + 1, :, start : start + length] = src_field[
                    row : row + 1
                ]
        else:
            _write_state_rows(dst_field, src_field, starts)


def _shift_state_rows(state, moves, end: int):
    """Shift each ``(row, start, shift)`` row's live tokens right to end at ``end``."""
    for field in state:
        if isinstance(field, mx.array):
            for row, start, shift in moves:
                # A real copy of the source window: it overlaps the target.
                window = mx.array(field[row : row + 1, :, start : end - shift]) + 0
                field[row : row + 1, :, start + shift : end] = window
        else:
            _shift_state_rows(field, moves, end)


def _roll_state(state, shifts, axis: int = 2):
    """Roll a quantized state along its token axis by per-row ``shifts``.

    Mirrors dynamic_roll's per-batch-row dynamic shift (same axis/shifts
    convention as _slice_state/_concat_state above), applied directly to the
    packed representation instead of dequantize -> roll -> requantize: roll
    is pure reindexing along the token axis, so applying it independently to
    every field that shares that axis (norms, packed indices, radii, ...)
    preserves their per-token pairing exactly, with no fp16 materialization
    and no re-rounding through the codec on the way back in.
    """
    _ensure_deps()
    if state is None:
        return None
    if isinstance(state, TurboQuantMSEState):
        return TurboQuantMSEState(
            dynamic_roll(state.norms, shifts, axis=axis),
            dynamic_roll(state.indices, shifts, axis=axis),
        )
    if isinstance(state, TurboQuantProdState):
        return TurboQuantProdState(
            dynamic_roll(state.norms, shifts, axis=axis),
            dynamic_roll(state.mse_indices, shifts, axis=axis),
            dynamic_roll(state.residual_norms, shifts, axis=axis),
            dynamic_roll(state.qjl_signs, shifts, axis=axis),
        )
    if isinstance(state, TurboQuantPolarState):
        roll_fn = globals()["dynamic_roll"]
        return TurboQuantPolarState(
            roll_fn(state.radii, shifts, axis=axis),
            tuple(roll_fn(level, shifts, axis=axis) for level in state.level_indices),
        )
    if isinstance(state, TurboQuantPolarProdState):
        return TurboQuantPolarProdState(
            dynamic_roll(state.norms, shifts, axis=axis),
            _roll_state(state.polar_state, shifts, axis=axis),
            dynamic_roll(state.residual_norms, shifts, axis=axis),
            dynamic_roll(state.qjl_signs, shifts, axis=axis),
        )
    if isinstance(state, TurboQuantSplitState):
        return TurboQuantSplitState(
            _roll_state(state.low, shifts, axis=axis),
            _roll_state(state.high, shifts, axis=axis),
        )
    raise TypeError(f"Unsupported TurboQuant state type: {type(state)!r}")


def quantize_kv(cache, keys: mx.array, values: mx.array) -> tuple:
    """The packed states of ``keys`` and ``values`` with the codecs of ``cache``."""
    cache._ensure_codecs(keys, values)
    new_keys, new_values = cache._try_fused_kv_quantize(keys, values)
    if new_keys is None:
        new_keys = cache.key_codec.quantize(keys)
        new_values = cache.value_codec.quantize(values)
    return new_keys, new_values


# ---------------------------------------------------------------------------
# BatchTurboQuantKVCache — inherits TurboQuantKVCache
# ---------------------------------------------------------------------------


_decode_mask = threading.local()


def _build_batch_class(tq_base):
    class BatchTurboQuantKVCache(tq_base):
        """TurboQuantKVCache with batch operations for continuous batching.

        Inherits update_and_fetch, decode_attention, _ensure_codecs, state,
        and all decode logic from TurboQuantKVCache with ZERO overhead.
        Only adds batch-specific methods (merge/extract/extend/filter) and
        overrides make_mask for per-request left_padding support.
        """

        _left_padded: bool | None = None
        _left_padding_host: list[int] | None = None
        _offset_host: list[int] | None = None
        _head_dim: int = 0

        # Reassign, never mutate in place: the setter clears the cached flag.
        @property
        def left_padding(self):
            return self._left_padding

        @left_padding.setter
        def left_padding(self, value):
            self._left_padding = value
            self._left_padded = None
            self._left_padding_host = None

        def _set_left_padding(
            self,
            value,
            host_list: list[int] | None,
            left_padded: bool | None = None,
        ) -> None:
            self._left_padding = value
            self._left_padding_host = host_list
            self._left_padded = left_padded

        @property
        def offset(self):
            return self._offset

        @offset.setter
        def offset(self, value):
            self._offset = value
            self._offset_host = [int(value)] if isinstance(value, int) else None

        def _set_offset(self, value, host_list: list[int] | None) -> None:
            self._offset = value
            self._offset_host = host_list

        def _has_left_padding(self) -> bool:
            # Cached because a device read waits for all queued GPU work.
            if self._left_padded is None:
                self._left_padded = bool(mx.any(self._left_padding).item())
            return self._left_padded

        def __init__(self, left_padding: List[int], bits: float = 4.0, seed: int = 0):
            self._offset = 0
            self._offset_host = None
            self._left_padding = None
            self._left_padding_host = None
            self._head_dim = 0
            super().__init__(bits=bits, seed=seed)
            self.group_size = 0
            lp_host = [int(l) for l in left_padding]
            self._set_left_padding(mx.array(lp_host), lp_host, left_padded=any(lp_host))
            self._batch_size = len(lp_host)
            if self._batch_size > 1:
                self._set_offset(mx.array([-l for l in lp_host]), [-l for l in lp_host])
            else:
                self._set_offset(-lp_host[0], [-lp_host[0]])
            self._right_padding = None
            self._right_padding_host: list[int] | None = None
            self._phys_end = 0
            self._row_ends: list[int] | None = None

        @property
        def _idx(self):
            # mlx-vlm uses this cursor for rollback and padded attention masks.
            if isinstance(self._offset, int) and not self._has_left_padding():
                return self._offset
            return self._phys_end

        @property
        def cache_step(self):
            state_len = globals()["_state_length"]
            return _growth_step(state_len(self.keys) if self.keys is not None else 0)

        @tq_base.meta_state.getter
        def meta_state(self):
            base = tuple(
                map(
                    str,
                    (
                        self._idx,
                        self.bits,
                        self.seed,
                        self.key_bits,
                        self.value_bits,
                    ),
                )
            )
            dim = self._head_dim or (
                self.key_codec.dim if self.key_codec is not None else 0
            )
            return (*base, str(dim)) if dim > 0 else base

        @meta_state.setter
        def meta_state(self, value):
            tq_base.meta_state.fset(self, value)
            if len(value) > 5:
                self._head_dim = int(value[5])

        def _left_padding_list(self) -> list[int]:
            if self._left_padding_host is None:
                mx.eval(self._left_padding)
                self._left_padding_host = [int(p) for p in self._left_padding.tolist()]
            return self._left_padding_host

        def trim(self, n):
            if self._row_ends is not None:
                return self.trim_rows([n] * len(self._row_ends))
            position = self._idx
            if isinstance(self._offset, int):
                min_logical = self._offset
            elif self._offset_host is not None:
                min_logical = min(self._offset_host) if self._offset_host else 0
            else:
                min_logical = (
                    int(self._offset.min().item()) if self._offset.size > 0 else 0
                )
            n = max(0, min(int(n), position, min_logical))
            if isinstance(self._offset, int):
                self._set_offset(self._offset - n, [self._offset - n])
            else:
                new_host = (
                    [o - n for o in self._offset_host]
                    if self._offset_host is not None
                    else None
                )
                self._set_offset(self._offset - n, new_host)
            self._phys_end = position - n
            self._cached_state = None
            self._cached_state_offset = -1
            return n

        # Rows drop different counts in place; the mask hides columns past each end.
        _omlx_ragged_trim = True

        def _ends(self) -> list[int]:
            if self._row_ends is not None:
                return list(self._row_ends)
            if isinstance(self._offset, int):
                lp0 = (
                    self._left_padding_host[0]
                    if self._left_padding_host is not None
                    else int(self._left_padding[0].item())
                )
                return [self._offset + lp0]
            return [self._phys_end] * int(self._offset.shape[0])

        def _set_ends(self, ends: list[int]) -> None:
            self._phys_end = max(ends) if ends else 0
            self._row_ends = None if len(set(ends)) <= 1 else list(ends)
            self._cached_state = None
            self._cached_state_offset = -1

        def trim_rows(self, counts) -> int:
            """Drop the newest ``counts[b]`` written tokens of each row ``b``."""
            ends = self._ends()
            if not ends:
                return 0
            lp_list = self._left_padding_list()
            counts = [
                min(max(0, int(n)), max(0, end - lp))
                for n, end, lp in zip(counts, ends, lp_list)
            ]
            if not counts:
                return 0
            if isinstance(self._offset, int) or (
                self._row_ends is None and len(set(counts)) == 1
            ):
                return self.trim(counts[0])
            new_host = (
                [o - n for o, n in zip(self._offset_host, counts)]
                if self._offset_host is not None
                else None
            )
            self._set_offset(
                self._offset - mx.array(counts, dtype=self._offset.dtype), new_host
            )
            self._set_ends([end - n for end, n in zip(ends, counts)])
            return max(counts)

        def _reserve_columns(self, needed: int) -> None:
            """Ensure packed state banks have room for ``needed`` columns."""
            keys = getattr(self, "keys", None)
            values = getattr(self, "values", None)
            if keys is None or values is None:
                return
            used = self._phys_end
            reserve = globals()["_reserve_state_capacity"]
            self.keys = reserve(keys, used, needed, self.cache_step)
            self.values = reserve(values, used, needed, self.cache_step)

        def _update_rows(self, keys: mx.array, values: mx.array):
            """Append ``keys``/``values`` row by row at each row's own end."""
            self._head_dim = int(keys.shape[-1])
            new_keys, new_values = quantize_kv(self, keys, values)
            ends = self._ends()
            n_new = keys.shape[2]
            needed = max(ends) + n_new
            self._reserve_columns(needed)
            _write_state_rows(self.keys, new_keys, ends)
            _write_state_rows(self.values, new_values, ends)
            new_host = (
                [o + n_new for o in self._offset_host]
                if self._offset_host is not None
                else None
            )
            self._set_offset(self._offset + n_new, new_host)
            self._set_ends([end + n_new for end in ends])
            if n_new > 16:
                mx.async_eval(self.keys, self.values)
            ks, vs = self.state
            return (
                _QuantizedStateProxy(ks, self._phys_end, keys.shape[1]),
                _QuantizedStateProxy(vs, self._phys_end, keys.shape[1]),
            )

        def _align_row_ends(self) -> None:
            """Shift short rows right so every row ends at ``_phys_end`` again."""
            if self._row_ends is None:
                return
            end = self._phys_end
            shifts = [end - row_end for row_end in self._row_ends]
            if self._left_padding_host is None:
                mx.eval(self._left_padding)
                self._left_padding_host = [int(p) for p in self._left_padding.tolist()]
            starts = self._left_padding_host
            if self.keys is not None:
                moves = [
                    (row, start, shift)
                    for row, (start, shift) in enumerate(zip(starts, shifts))
                    if shift > 0
                ]
                _shift_state_rows(self.keys, moves, end)
                _shift_state_rows(self.values, moves, end)
                mx.async_eval(self.keys, self.values)
            new_lp_host = [s + sh for s, sh in zip(starts, shifts)]
            self._set_left_padding(
                self._left_padding + mx.array(shifts),
                new_lp_host,
                left_padded=any(new_lp_host),
            )
            self._row_ends = None
            self._cached_state = None
            self._cached_state_offset = -1

        def _reserve_columns(self, needed: int) -> None:
            state_length = globals()["_state_length"]
            keys = getattr(self, "keys", None)
            if keys is None or state_length(keys) >= needed:
                return
            reserve = globals()["_reserve_state_capacity"]
            used, step = self._phys_end, self.cache_step
            self.keys = reserve(keys, used, needed, step)
            self.values = reserve(getattr(self, "values", None), used, needed, step)
            self._cached_state = None
            self._cached_state_offset = -1
            mx.eval(self.keys, self.values)
            mx.synchronize()
            if mx.get_cache_memory() >= _EARLY_GROWTH_MIN_BYTES:
                _sync_and_clear_cache()

        # ---- update_and_fetch override for B>1 only ------------------------

        def update_and_fetch(self, keys: mx.array, values: mx.array):
            self._head_dim = int(keys.shape[-1])
            if isinstance(self._offset, int) and not self._has_left_padding():
                result = super().update_and_fetch(keys, values)
                self._phys_end = self._offset
                return result
            # mlx: an offset that no layer reads keeps one buffer per step until it is evaluated.
            if isinstance(self._offset, mx.array):
                keys = mx.depends(keys, self._offset)
            self._reserve_columns(self._phys_end + keys.shape[2])
            if self._row_ends is not None:
                return self._update_rows(keys, values)
            T_new = keys.shape[2]
            int_offset = self._phys_end
            new_host = (
                [o + T_new for o in self._offset_host]
                if self._offset_host is not None
                else None
            )
            saved_offset = self._offset + T_new
            self._offset = int_offset
            self._phys_end = int_offset + T_new
            result = super().update_and_fetch(keys, values)
            self._set_offset(saved_offset, new_host)
            return result

        # ---- state override for B>1 (offset is mx.array) -------------------

        @property
        def state(self):
            if isinstance(self._offset, int) and not self._has_left_padding():
                return super().state
            if self.keys is None:
                return None, None
            length = self._phys_end
            return _slice_state(self.keys, length), _slice_state(self.values, length)

        @state.setter
        def state(self, value):
            tq_base.state.fset(self, value)
            self._row_ends = None
            self._phys_end = 0

        # ---- make_mask override (batch-aware) ------------------------------

        def make_mask(
            self,
            N: int,
            return_array: bool = False,
            window_size: Optional[int] = None,
        ):
            offset = self._offset
            if isinstance(offset, int):
                if not self._has_left_padding():
                    return globals()["create_attention_mask"](
                        N, offset, return_array, window_size
                    )
                lp0 = (
                    self._left_padding_host[0]
                    if self._left_padding_host is not None
                    else int(self._left_padding[0].item())
                )
                return globals()["create_causal_mask"](
                    N,
                    offset=offset + lp0,
                    window_size=window_size,
                    left_padding=self._left_padding,
                )
            if self._row_ends is not None:
                ends = mx.array(self._row_ends)[:, None, None]
                queries = ends + mx.arange(N)[None, :, None]
                columns = mx.arange(max(self._row_ends) + N)[None, None, :]
                mask = (columns <= queries) & (
                    columns >= self._left_padding[:, None, None]
                )
                if window_size is not None:
                    mask = mask & (columns > queries - window_size)
                return mask[:, None]
            if (
                isinstance(offset, mx.array)
                and offset.size == 1
                and not self._has_left_padding()
            ):
                off_val = (
                    self._offset_host[0]
                    if self._offset_host is not None
                    else offset.item()
                )
                return create_attention_mask(N, off_val, return_array, window_size)
            phys = self._phys_end
            mask = globals()["create_causal_mask"](
                N, offset=phys, window_size=window_size, left_padding=self._left_padding
            )
            if N == 1 and window_size is None:
                _decode_mask.mask = weakref.ref(mask)
                _decode_mask.padding = weakref.ref(self._left_padding)
                if (
                    self._left_padding_host is not None
                    and isinstance(mask, mx.array)
                    and mask.dtype == mx.bool_
                ):
                    _tag_left_padding_decode_mask(mask, self._left_padding_host)
            return mask

        @staticmethod
        def decode_padding(mask):
            """Row starts of ``mask`` if this thread's last ``make_mask(1)`` built it."""
            ref = getattr(_decode_mask, "mask", None)
            if mask is not None and ref is not None and ref() is mask:
                return _decode_mask.padding()
            return None

        # ---- batch operations ----------------------------------------------

        def _ensure_array_offset(self):
            if isinstance(self._offset, int):
                if self._left_padding_host is not None:
                    lp0 = self._left_padding_host[0]
                elif self._left_padding is not None:
                    lp0 = int(self._left_padding[0].item())
                else:
                    lp0 = 0
                off_val = int(self._offset)
                self._phys_end = max(self._phys_end, off_val + lp0)
                self._set_offset(mx.array([off_val]), [off_val])

        def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
            if left_padding is not None:
                if self.keys is not None:
                    raise ValueError(
                        "Left padding can only be added to an empty BatchTurboQuantKVCache"
                    )
                lp_list = [int(x) for x in left_padding]
                lp_arr = mx.array(lp_list)
                new_lp_host = (
                    [a + b for a, b in zip(self._left_padding_host, lp_list)]
                    if self._left_padding_host is not None
                    else None
                )
                self._set_left_padding(
                    self._left_padding + lp_arr,
                    new_lp_host,
                    left_padded=any(new_lp_host) if new_lp_host is not None else None,
                )
                if isinstance(self._offset, mx.array):
                    new_off_host = (
                        [a - b for a, b in zip(self._offset_host, lp_list)]
                        if self._offset_host is not None
                        else None
                    )
                    self._set_offset(self._offset - lp_arr, new_off_host)
                else:
                    new_off = self._offset - lp_list[0]
                    self._set_offset(new_off, [new_off])
            if right_padding is not None and max(right_padding) > 0:
                rp_list = [int(x) for x in right_padding]
                self._right_padding = mx.array(rp_list)
                self._right_padding_host = rp_list

        def finalize(self):
            if self._right_padding is None:
                return
            self._align_row_ends()
            padding = self._right_padding
            rp_host = self._right_padding_host
            if self.keys is not None:
                shifts = padding[:, None]
                self.keys = _roll_state(self.keys, shifts, axis=2)
                self.values = _roll_state(self.values, shifts, axis=2)
                mx.async_eval(self.keys, self.values)
            if isinstance(self._offset, mx.array):
                new_off_host = (
                    [a - b for a, b in zip(self._offset_host, rp_host)]
                    if self._offset_host is not None and rp_host is not None
                    else None
                )
                self._set_offset(self._offset - padding, new_off_host)
            else:
                rp0 = rp_host[0] if rp_host is not None else padding[0].item()
                new_off = self._offset - rp0
                self._set_offset(new_off, [new_off])
            new_lp_host = (
                [a + b for a, b in zip(self._left_padding_host, rp_host)]
                if self._left_padding_host is not None and rp_host is not None
                else None
            )
            self._set_left_padding(
                self._left_padding + padding,
                new_lp_host,
                left_padded=any(new_lp_host) if new_lp_host is not None else None,
            )
            self._right_padding = None
            self._right_padding_host = None

        def filter(self, batch_indices):
            self._ensure_array_offset()
            if isinstance(batch_indices, slice):
                if self._row_ends is not None:
                    n = len(self._row_ends)
                elif self._left_padding_host is not None:
                    n = len(self._left_padding_host)
                elif self._offset_host is not None:
                    n = len(self._offset_host)
                else:
                    n = int(self._offset.shape[0])
                idx_list = list(range(*batch_indices.indices(n)))
            elif isinstance(batch_indices, mx.array):
                idx_list = [int(i) for i in batch_indices.tolist()]
            else:
                idx_list = [int(i) for i in batch_indices]
            ends = None
            if self._row_ends is not None:
                ends = [self._row_ends[i] for i in idx_list]

            new_off_host = (
                [self._offset_host[i] for i in idx_list]
                if self._offset_host is not None
                else None
            )
            self._set_offset(self._offset[batch_indices], new_off_host)

            new_lp_host = (
                [self._left_padding_host[i] for i in idx_list]
                if self._left_padding_host is not None
                else None
            )
            new_lp_arr = self._left_padding[batch_indices]
            if new_lp_host is not None:
                min_left_pad = min(new_lp_host) if new_lp_host else 0
            else:
                min_left_pad = int(new_lp_arr.min().item())
            if self.keys is not None:
                if min_left_pad > 0:
                    capacity = _state_length(self.keys)
                    self.keys = _slice_state_range(self.keys, min_left_pad, capacity)
                    self.values = _slice_state_range(
                        self.values, min_left_pad, capacity
                    )
                self.keys = _filter_state(self.keys, batch_indices)
                self.values = _filter_state(self.values, batch_indices)
            if min_left_pad > 0:
                if self.keys is not None:
                    self._phys_end = max(0, self._phys_end - min_left_pad)
                else:
                    adj_off_host = (
                        [o + min_left_pad for o in self._offset_host]
                        if self._offset_host is not None
                        else None
                    )
                    self._set_offset(self._offset + min_left_pad, adj_off_host)
                new_lp_arr = new_lp_arr - min_left_pad
                if new_lp_host is not None:
                    new_lp_host = [p - min_left_pad for p in new_lp_host]
            self._set_left_padding(
                new_lp_arr,
                new_lp_host,
                left_padded=any(new_lp_host) if new_lp_host is not None else None,
            )
            if ends is not None:
                self._set_ends([end - min_left_pad for end in ends])
            self._cached_state = None
            self._cached_state_offset = -1

        def extend(self, other: "BatchTurboQuantKVCache"):
            if not isinstance(other, BatchTurboQuantKVCache):
                raise TypeError(
                    "BatchTurboQuantKVCache.extend expected BatchTurboQuantKVCache, "
                    f"got {type(other).__name__}"
                )
            if _quantization_config(self) != _quantization_config(other):
                raise ValueError("Cannot extend caches with mixed quantization configs")
            self._ensure_array_offset()
            other._ensure_array_offset()
            self._align_row_ends()
            other._align_row_ends()
            s_idx = self._phys_end if self.keys is not None else 0
            o_idx = other._phys_end if other.keys is not None else 0
            max_idx = max(s_idx, o_idx)
            ref_keys = self.keys if self.keys is not None else other.keys
            ref_values = self.values if self.values is not None else other.values

            def _trim(c, idx):
                if c.keys is None:
                    return None, None
                return _slice_state(c.keys, idx), _slice_state(c.values, idx)

            s_rows = int(self._offset.shape[0])
            o_rows = int(other._offset.shape[0])
            s_off, s_lp = self._offset, self._left_padding + (max_idx - s_idx)
            o_off, o_lp = other._offset, other._left_padding + (max_idx - o_idx)
            s_ks, s_vs = _trim(self, s_idx)
            o_ks, o_vs = _trim(other, o_idx)

            if max_idx > 0 and ref_keys is not None:
                capacity = _spare_capacity(max_idx)
                rows = s_rows + o_rows
                self.keys = _place_states(
                    ref_keys,
                    [(s_ks, 0, max_idx - s_idx), (o_ks, s_rows, max_idx - o_idx)],
                    rows,
                    capacity,
                )
                self.values = _place_states(
                    ref_values,
                    [(s_vs, 0, max_idx - s_idx), (o_vs, s_rows, max_idx - o_idx)],
                    rows,
                    capacity,
                )
            elif s_ks is not None and o_ks is not None:
                self.keys = _concat_state_batch([s_ks, o_ks])
                self.values = _concat_state_batch([s_vs, o_vs])
            elif o_ks is not None:
                self.keys = o_ks
                self.values = o_vs

            new_off_host = (
                self._offset_host + other._offset_host
                if self._offset_host is not None and other._offset_host is not None
                else None
            )
            new_lp_host = (
                [p + (max_idx - s_idx) for p in self._left_padding_host]
                + [p + (max_idx - o_idx) for p in other._left_padding_host]
                if self._left_padding_host is not None
                and other._left_padding_host is not None
                else None
            )
            self._set_offset(mx.concatenate([s_off, o_off]), new_off_host)
            self._set_left_padding(
                mx.concatenate([s_lp, o_lp]),
                new_lp_host,
                left_padded=any(new_lp_host) if new_lp_host is not None else None,
            )
            self._phys_end = max_idx
            self._cached_state = None
            self._cached_state_offset = -1

            if self.key_codec is None:
                self.key_codec = other.key_codec
                self.value_codec = other.value_codec
            if not self._head_dim:
                self._head_dim = other._head_dim

        def _new_single_cache(self):
            return TurboQuantKVCache(bits=self.bits, seed=self.seed)

        def extract(self, idx: int) -> TurboQuantKVCache:
            padding = (
                self._left_padding_host[idx]
                if self._left_padding_host is not None
                else self._left_padding[idx].item()
            )
            if isinstance(self._offset, mx.array):
                total = (
                    self._offset_host[idx]
                    if self._offset_host is not None
                    else self._offset[idx].item()
                )
            else:
                total = self._offset
            end = padding + total

            tq = self._new_single_cache()
            if self.keys is not None:
                ks = _slice_state_range(self.keys, padding, end)
                vs = _slice_state_range(self.values, padding, end)
                tq.keys = _filter_state(ks, slice(idx, idx + 1))
                tq.values = _filter_state(vs, slice(idx, idx + 1))
                tq.offset = total
            tq.key_codec = self.key_codec
            tq.value_codec = self.value_codec
            tq._head_dim = self._head_dim or (
                self.key_codec.dim if self.key_codec is not None else 0
            )
            return tq

        @classmethod
        def merge(cls, caches: List[TurboQuantKVCache]) -> "BatchTurboQuantKVCache":
            for cache in caches:
                if not isinstance(cache, TurboQuantKVCache):
                    raise TypeError(
                        "BatchTurboQuantKVCache.merge expected TurboQuantKVCache "
                        f"entries, got {type(cache).__name__}"
                    )
            bits = caches[0].bits
            seed = caches[0].seed
            configs = {_quantization_config(c) for c in caches}
            if len(configs) > 1 or _quantization_config(caches[0])[0] != getattr(
                cls, "quantization_scheme", "turboquant"
            ):
                raise ValueError(
                    "Cannot batch TurboQuant caches with mixed quantization "
                    f"configs (bits, seed): {sorted(configs)}. A request restored "
                    "from cache blocks written at another turboquant_kv_bits "
                    "depth cannot share a batch with fresh requests; clear the "
                    "paged SSD cache for this model if this persists."
                )
            lengths = [c.offset for c in caches]
            max_length = max(lengths)
            padding = [max_length - l for l in lengths]

            batch = cls(padding, bits=bits, seed=seed)

            for c in caches:
                if c.key_codec is not None:
                    batch.key_codec = c.key_codec
                    batch.value_codec = c.value_codec
                    batch._head_dim = c.key_codec.dim
                    break
                dim = getattr(c, "_head_dim", 0)
                if dim:
                    batch._head_dim = dim

            key_states = []
            value_states = []
            reference_key_state = None
            reference_value_state = None
            for c in caches:
                ks, vs = c.state
                if ks is not None:
                    reference_key_state = (
                        ks._state if isinstance(ks, _QuantizedStateProxy) else ks
                    )
                    reference_value_state = (
                        vs._state if isinstance(vs, _QuantizedStateProxy) else vs
                    )
                    break

            rows = 0
            for p, c in zip(padding, caches):
                ks, vs = c.state
                if ks is None:
                    if max_length > 0 and reference_key_state is not None:
                        rows += 1
                    continue
                ks = ks._state if isinstance(ks, _QuantizedStateProxy) else ks
                vs = vs._state if isinstance(vs, _QuantizedStateProxy) else vs
                key_states.append((ks, rows, p))
                value_states.append((vs, rows, p))
                rows += _state_rows(ks)

            if len(caches) == 1 and rows == 1:
                source = caches[0]
                slice_state = globals()["_slice_state"]
                state_length = globals()["_state_length"]
                batch.keys = slice_state(source.keys, state_length(source.keys))
                batch.values = slice_state(source.values, state_length(source.values))
            elif rows:
                capacity = _spare_capacity(max_length)
                batch.keys = _place_states(
                    reference_key_state, key_states, rows, capacity
                )
                batch.values = _place_states(
                    reference_value_state, value_states, rows, capacity
                )
                mx.async_eval(batch.keys, batch.values)

            if isinstance(batch._offset, mx.array):
                batch._set_offset(
                    batch._offset + max_length,
                    (
                        [o + max_length for o in batch._offset_host]
                        if batch._offset_host is not None
                        else None
                    ),
                )
            else:
                new_off = batch._offset + max_length
                batch._set_offset(new_off, [new_off])
            batch._phys_end = max_length
            return batch

    BatchTurboQuantKVCache.__name__ = "BatchTurboQuantKVCache"
    BatchTurboQuantKVCache.__qualname__ = "BatchTurboQuantKVCache"
    return BatchTurboQuantKVCache


def _ensure_deps() -> None:
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    from mlx_lm.models.cache import (
        KVCache,
        _BaseCache,
        create_attention_mask,
        create_causal_mask,
        dynamic_roll,
    )
    from mlx_vlm.turboquant import (
        TurboQuantKVCache,
        TurboQuantMSEState,
        TurboQuantPolarProdState,
        TurboQuantPolarState,
        TurboQuantProdState,
        TurboQuantSplitState,
        _build_codec,
        _concat_state,
        _QuantizedStateProxy,
        _reserve_state_capacity,
        _slice_state,
        _slice_state_range,
        _state_length,
        _state_nbytes,
        _validate_bits,
        _write_state,
    )

    TurboQuantKVCache.from_cache = _from_cache
    if not getattr(TurboQuantKVCache, "_omlx_head_dim_meta_state", False):
        _orig_meta_state = TurboQuantKVCache.meta_state

        def _tq_meta_state_get(self):
            base = _orig_meta_state.fget(self)
            dim = getattr(self, "_head_dim", 0) or (
                self.key_codec.dim if self.key_codec is not None else 0
            )
            return (*base, str(dim)) if dim > 0 else base

        def _tq_meta_state_set(self, value):
            _orig_meta_state.fset(self, value)
            if len(value) > 5:
                dim = int(value[5])
                if dim > 0:
                    self._head_dim = dim

        type.__setattr__(
            TurboQuantKVCache,
            "meta_state",
            property(_tq_meta_state_get, _tq_meta_state_set),
        )
        type.__setattr__(TurboQuantKVCache, "_omlx_head_dim_meta_state", True)
    g = globals()
    g.update(
        {
            "KVCache": KVCache,
            "_BaseCache": _BaseCache,
            "create_attention_mask": create_attention_mask,
            "create_causal_mask": create_causal_mask,
            "dynamic_roll": dynamic_roll,
            "TurboQuantKVCache": TurboQuantKVCache,
            "TurboQuantMSEState": TurboQuantMSEState,
            "TurboQuantPolarProdState": TurboQuantPolarProdState,
            "TurboQuantPolarState": TurboQuantPolarState,
            "TurboQuantProdState": TurboQuantProdState,
            "TurboQuantSplitState": TurboQuantSplitState,
            "_build_codec": _build_codec,
            "_concat_state": _concat_state,
            "_QuantizedStateProxy": _QuantizedStateProxy,
            "_reserve_state_capacity": _reserve_state_capacity,
            "_slice_state": _slice_state,
            "_slice_state_range": _slice_state_range,
            "_state_length": _state_length,
            "_state_nbytes": _state_nbytes,
            "_validate_bits": _validate_bits,
            "_write_state": _write_state,
        }
    )
    g["BatchTurboQuantKVCache"] = _build_batch_class(TurboQuantKVCache)
    _DEPS_LOADED = True


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        _ensure_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS)
