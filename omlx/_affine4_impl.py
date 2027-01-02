from __future__ import annotations

import logging
from typing import Any, cast

import mlx.core as mx
from mlx_vlm.turboquant import (
    TurboQuantKVCache,
    TurboQuantMSEState,
    _pack_lowbit,
    _QuantizedStateProxy,
    _reserve_state_capacity,
    _rht_forward,
    _rht_inverse,
    _rht_sign_vector,
    _rotation_matrix,
    _slice_state,
    _state_length,
    _state_nbytes,
    _unpack_lowbit,
)

from . import affine4 as _affine4
from .affine4 import (
    _BITS,
    _MAX_LAZY_UNPACKED_BYTES,
    _MAX_NATIVE_QUERY_LENGTH,
    _MAX_NATIVE_QUERY_LENGTH_SMALL_DIM,
    _MAX_PADDED_ROWS,
    _MIN_NATIVE_TOKENS,
    _ROWS_SIMDGROUPS,
    AFFINE4_SCHEME,
    AFFINE8_SCHEME,
    _attention_blocks,
    _attention_warps,
    _float_bits,
    _padded_rows,
)
from .turboquant_kv import BatchTurboQuantKVCache, _growth_step, quantize_kv
from .utils.fatal import is_command_buffer_error

logger = logging.getLogger(__name__)

_PENDING_TRANSIENT_BYTES = 0
_MAX_PENDING_TRANSIENT_BYTES = 48 * 1024 * 1024
_MIN_ASYNC_TRANSIENT_BYTES = 4 * 1024 * 1024


def _retire_transient(output, nbytes: int, force_async: bool = False) -> None:
    global _PENDING_TRANSIENT_BYTES
    _PENDING_TRANSIENT_BYTES += nbytes
    if _PENDING_TRANSIENT_BYTES >= _MAX_PENDING_TRANSIENT_BYTES:
        mx.eval(output)
        _PENDING_TRANSIENT_BYTES = 0
    elif force_async or nbytes >= _MIN_ASYNC_TRANSIENT_BYTES:
        mx.async_eval(output)


class Affine4Codec:
    """Signed affine codec with deterministic orthonormal rotation."""

    bits = _BITS

    @property
    def values_per_word(self) -> int:
        return 32 // self.bits

    @property
    def minimum_code(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def maximum_code(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def __init__(self, dim: int, seed: int = 0):
        if int(dim) != dim or dim <= 0:
            raise ValueError(
                f"affine{self.bits} requires a positive head dimension, got {dim}"
            )
        self.dim = int(dim)
        self.seed = int(seed)
        dim = self.dim
        self.use_rht = (dim & (dim - 1)) == 0
        if self.use_rht:
            self.signs = _rht_sign_vector(dim, seed)
            self.rotation = None
            self.rotation_t = None
        else:
            self.signs = None
            self.rotation = _rotation_matrix(dim, seed)
            self.rotation_t = self.rotation.transpose()

    def _rotate_forward(self, x: mx.array) -> mx.array:
        x = x.astype(mx.float32)
        if self.use_rht:
            return _rht_forward(x, self.signs)
        return mx.matmul(x, self.rotation_t)

    def _rotate_inverse(self, x: mx.array) -> mx.array:
        if self.use_rht:
            return _rht_inverse(x, self.signs)
        return mx.matmul(x, self.rotation)

    def quantize(self, vectors: mx.array) -> TurboQuantMSEState:
        rotated = self._rotate_forward(vectors)
        scales = mx.maximum(
            mx.max(rotated, axis=-1) / self.maximum_code,
            -mx.min(rotated, axis=-1) / -self.minimum_code,
        )
        divisor = mx.where(scales > 0, scales, 1)[..., None]
        codes = mx.clip(
            mx.round(rotated / divisor), self.minimum_code, self.maximum_code
        ).astype(mx.int8)
        encoded = codes.astype(mx.uint32) & ((1 << self.bits) - 1)
        if mx.default_device() == mx.cpu:
            width = (self.dim + self.values_per_word - 1) // self.values_per_word
            encoded = mx.pad(
                encoded,
                [(0, 0)] * (encoded.ndim - 1)
                + [(0, width * self.values_per_word - self.dim)],
            )
            words = encoded.reshape(*encoded.shape[:-1], width, self.values_per_word)
            packed = mx.sum(
                words << (mx.arange(self.values_per_word, dtype=mx.uint32) * self.bits),
                axis=-1,
            )
        else:
            packed = _pack_lowbit(encoded, self.bits)
        return TurboQuantMSEState(scales, packed)

    def _codes(self, state: TurboQuantMSEState) -> mx.array:
        if mx.default_device() == mx.cpu:
            dimensions = mx.arange(self.dim, dtype=mx.uint32)
            words = mx.take(state.indices, dimensions // self.values_per_word, axis=-1)
            encoded = (
                (words >> ((dimensions % self.values_per_word) * self.bits))
                & ((1 << self.bits) - 1)
            ).astype(mx.int16)
        else:
            encoded = _unpack_lowbit(state.indices, self.bits, self.dim).astype(
                mx.int16
            )
        sign = 1 << (self.bits - 1)
        return ((encoded ^ sign) - sign).astype(mx.float32)

    def dequantize_rotated(
        self, state: TurboQuantMSEState, dtype=mx.float32
    ) -> mx.array:
        if state.norms.ndim == 0:
            expanded = TurboQuantMSEState(state.norms[None], state.indices[None])
            return self.dequantize_rotated(expanded, dtype)[0]
        signature = (
            (self.dim, state.norms.ndim, state.norms.dtype, dtype)
            if self.bits == 4
            else (self.dim, self.bits, state.norms.ndim, state.norms.dtype, dtype)
        )
        if (
            mx.default_device() == mx.gpu
            and _affine4._DEQUANTIZE_LAUNCHABLE.get(signature) is not False
            and state.norms.size
        ):
            try:
                kernel = (
                    _affine4._dequantize_rotated_kernel()
                    if self.bits == 4
                    else _affine4._dequantize_rotated_kernel(self.bits)
                )
                if kernel is not None:
                    output = kernel(
                        inputs=[state.indices, state.norms],
                        template=[
                            ("Dim", self.dim),
                            ("Rank", state.norms.ndim),
                            ("Output", dtype),
                        ],
                        output_shapes=[(*state.norms.shape, self.dim)],
                        output_dtypes=[dtype],
                        grid=(state.norms.size * self.dim, 1, 1),
                        threadgroup=(256, 1, 1),
                    )[0]
                    if signature not in _affine4._DEQUANTIZE_LAUNCHABLE:
                        mx.eval(output)
                        _affine4._DEQUANTIZE_LAUNCHABLE[signature] = True
                    return output
            except (RuntimeError, ValueError) as error:
                if is_command_buffer_error(error):
                    raise
                _affine4._DEQUANTIZE_LAUNCHABLE[signature] = False
        return (self._codes(state) * state.norms.astype(mx.float32)[..., None]).astype(
            dtype
        )

    def dequantize(self, state: TurboQuantMSEState) -> mx.array:
        return self._rotate_inverse(self.dequantize_rotated(state))

    def prepare_queries(self, queries: mx.array) -> mx.array:
        return self._rotate_forward(queries)


class Affine8Codec(Affine4Codec):
    """Signed int8 codec with deterministic orthonormal rotation."""

    bits = 8


def _takes_simd(cache) -> bool:
    codec = cache.key_codec
    return (
        isinstance(codec, Affine8Codec)
        and codec.dim == 128
        and _affine4._simd_lanes_as_assumed()
    )


def _unpacks_lazily(keys: int, dim: int) -> bool:
    return bool(2 * keys * dim * int(mx.float32.size) <= _MAX_LAZY_UNPACKED_BYTES)


def _native_attention(
    cache,
    queries: mx.array,
    keys_state: TurboQuantMSEState,
    values_state: TurboQuantMSEState,
    scale: float,
    mask,
    sinks: mx.array | None = None,
    rows_kernel: bool | None = None,
    spans: mx.array | None = None,
    *,
    simd: bool = False,
) -> mx.array | None:
    if (
        mx.default_device() != mx.gpu
        or (not simd and not _affine4._tensor_ops_available())
        or queries.ndim != 4
        or queries.dtype not in (mx.float16, mx.bfloat16)
    ):
        return None
    if (
        not isinstance(cache.key_codec, (Affine4Codec, Affine8Codec))
        or not isinstance(cache.value_codec, (Affine4Codec, Affine8Codec))
        or cache.key_codec.bits != cache.value_codec.bits
        or not isinstance(keys_state, TurboQuantMSEState)
        or not isinstance(values_state, TurboQuantMSEState)
        or keys_state.indices.ndim != 4
        or values_state.indices.ndim != 4
        or keys_state.norms.ndim != 3
        or values_state.norms.ndim != 3
    ):
        return None
    batch, query_heads, query_length, dim = queries.shape
    kv_heads = keys_state.norms.shape[1]
    if (
        dim != cache.key_codec.dim
        or dim != cache.value_codec.dim
        or kv_heads <= 0
        or (spans is None and keys_state.norms.shape[0] != batch)
        or keys_state.norms.shape[1] != kv_heads
        or values_state.norms.shape != keys_state.norms.shape
        or keys_state.indices.shape[:3] != keys_state.norms.shape
        or values_state.indices.shape != keys_state.indices.shape
        or keys_state.indices.shape[-1]
        != (dim + cache.key_codec.values_per_word - 1)
        // cache.key_codec.values_per_word
        or keys_state.indices.dtype != mx.uint32
        or values_state.indices.dtype != mx.uint32
        or keys_state.norms.dtype not in (mx.float16, mx.float32)
        or values_state.norms.dtype != keys_state.norms.dtype
        or dim % 32
        or dim > 512
        or query_heads % kv_heads
        or query_length < 1
        or (sinks is not None and sinks.size != query_heads)
    ):
        return None
    if simd and (
        not _takes_simd(cache)
        or (
            spans is None
            and query_length <= 4
            and _unpacks_lazily(keys_state.norms.size, dim)
        )
    ):
        return None
    repeats = query_heads // kv_heads
    total_rows = repeats * query_length
    tokens = _state_length(keys_state)
    if (
        tokens < _MIN_NATIVE_TOKENS
        or keys_state.indices.nbytes <= 4096
        or _state_length(values_state) != tokens
    ):
        return None
    use_rows = (
        False
        if simd
        else (
            _affine4._use_rows_kernel(dim, total_rows, query_length, tokens)
            if rows_kernel is None
            else bool(rows_kernel)
        )
    )
    warps = 1 if use_rows or simd else _attention_warps(dim)
    group = 16 if use_rows or simd else min(total_rows, _MAX_PADDED_ROWS)
    max_query_length = (
        _MAX_NATIVE_QUERY_LENGTH if dim > 128 else _MAX_NATIVE_QUERY_LENGTH_SMALL_DIM
    )
    if not group or dim % warps or query_length > max_query_length:
        return None
    chunks = (total_rows + group - 1) // group
    padded_rows = _padded_rows(group)

    is_batch = isinstance(cache, (BatchAffine4KVCache, BatchAffine8KVCache))
    valid_starts = (
        cache.left_padding.astype(mx.int32)
        if is_batch
        else mx.zeros((batch,), dtype=mx.int32)
    )
    causal = isinstance(mask, str) and mask == "causal"
    has_mask = isinstance(mask, mx.array)
    if isinstance(mask, mx.array):
        if mask.dtype != mx.bool_:
            return None
    elif mask is None or causal:
        mask = mx.array(True)
    else:
        return None
    # After trim_rows each row stops at its own end, also for a mask-less decode.
    row_ends = getattr(cache, "_row_ends", None) if is_batch else None
    if row_ends is not None and len(row_ends) == batch:
        valid_ends = mx.array([min(int(e), tokens) for e in row_ends], dtype=mx.int32)
    else:
        valid_ends = mx.full((batch,), tokens, dtype=mx.int32)
    banks = mx.arange(batch, dtype=mx.int32)
    hidden = mx.zeros((batch,), dtype=mx.int32)
    if spans is not None:
        valid_starts, valid_ends, banks, hidden = mx.contiguous(spans.T)

    if simd:
        blocks = 2 * max(1, min(tokens // 128, 512 // (batch * kv_heads * chunks)))
    elif use_rows:
        blocks = min(
            (tokens + 63) // 64,
            max(1, _ROWS_SIMDGROUPS // (batch * kv_heads * chunks)),
        )
    else:
        blocks = _attention_blocks(tokens, kv_heads, dim)
    partition_tiles = ((tokens + 63) // 64 + blocks - 1) // blocks
    # Normalized probabilities are <= 1. Keep FP16 partials only when the
    # signed-code bound leaves headroom below 65,504.
    max_code = -cache.value_codec.minimum_code
    accumulator = (
        mx.float16 if partition_tiles * 64 * max_code <= 49_152 else mx.float32
    )
    params = mx.array(
        [tokens, blocks, _float_bits(float(scale)), int(causal)], dtype=mx.uint32
    )
    grouped = queries.reshape(batch, kv_heads, repeats, query_length, dim)
    rotated = cache.key_codec.prepare_queries(grouped)
    has_sinks = sinks is not None
    row_sinks = (
        mx.broadcast_to(
            sinks.astype(mx.float32).reshape(1, kv_heads, repeats, 1),
            (batch, kv_heads, repeats, query_length),
        )
        if has_sinks
        else mx.zeros((1,), dtype=mx.float32)
    )
    # Output rows per KV head: every chunk's rows, padding included.
    head_rows = chunks * group
    rows = batch * kv_heads * head_rows
    geometry = (dim, repeats, query_length, group, chunks, padded_rows, warps, kv_heads)
    signature = (
        *geometry,
        cache.key_codec.bits,
        keys_state.norms.dtype,
        accumulator,
        has_mask,
        has_sinks,
        bool(use_rows),
        simd,
    )
    if _affine4._NATIVE_LAUNCHABLE.get(signature) is False:
        if use_rows and rows_kernel is None:
            return _native_attention(
                cache,
                queries,
                keys_state,
                values_state,
                scale,
                "causal" if causal else mask if has_mask else None,
                sinks,
                rows_kernel=False,
                spans=spans,
            )
        return None

    try:
        pass1 = (
            _affine4._mpp_attention_kernel(*geometry, cache.key_codec.bits, simd=True)
            if simd
            else _affine4._mpp_attention_kernel(
                *geometry, cache.key_codec.bits, bool(use_rows)
            )
        )
        # One launch: threadgroup x = kv_head * chunks + chunk, chunk fastest,
        # so the chunks of a KV head stream the same K/V tiles together.
        pass1_inputs = [
            rotated.reshape(batch, query_heads, query_length, dim),
            keys_state.indices,
            keys_state.norms,
            values_state.indices,
            values_state.norms,
            valid_starts,
            valid_ends,
            mx.broadcast_to(mask, (batch, query_heads, query_length, tokens)),
            params,
        ]
        if simd:
            pass1_inputs = [
                rotated.reshape(batch, query_heads, query_length, dim),
                keys_state.indices,
                keys_state.norms,
                values_state.indices,
                values_state.norms,
                valid_starts,
                valid_ends,
                banks,
                hidden,
                mx.broadcast_to(mask, (batch, query_heads, query_length, tokens)),
                params,
            ]
        partials, sums, maxs = pass1(
            inputs=pass1_inputs,
            template=[
                ("Dim", dim),
                ("Repeats", repeats),
                ("QueryLength", query_length),
                ("ChunkRows", group),
                ("Chunks", chunks),
                ("PaddedRows", padded_rows),
                ("Warps", warps),
                ("NumKvHeads", kv_heads if simd else kv_heads * chunks),
                ("Bits", cache.key_codec.bits),
                ("ValuesPerWord", cache.key_codec.values_per_word),
                ("Accumulator", accumulator),
                ("HasMask", has_mask),
                ("LaneLayout", False),
            ],
            output_shapes=[
                (rows, blocks, dim),
                (rows, blocks),
                (rows, blocks),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(
                (kv_heads * chunks * 64, batch, blocks // 2)
                if simd
                else (kv_heads * chunks * 32, batch * warps, blocks)
            ),
            threadgroup=(64, 1, 1) if simd else (32, warps, 1),
        )
        if has_sinks:
            if head_rows > total_rows:
                row_sinks = mx.concatenate(
                    [
                        row_sinks.reshape(batch, kv_heads, total_rows),
                        mx.zeros(
                            (batch, kv_heads, head_rows - total_rows), dtype=mx.float32
                        ),
                    ],
                    axis=-1,
                )
            row_sinks = mx.contiguous(row_sinks).reshape(-1)
        rotated_output = _affine4._mpp_reduce_kernel(dim)(
            inputs=[partials, sums, maxs, row_sinks, params],
            template=[("Dim", dim), ("HasSinks", has_sinks)],
            output_shapes=[(batch, kv_heads, head_rows, dim)],
            output_dtypes=[mx.float32],
            grid=(rows * dim, 1, 1),
            threadgroup=(dim, 1, 1),
        )[0]
        if head_rows > total_rows:
            rotated_output = rotated_output[:, :, :total_rows]
        rotated_output = rotated_output.reshape(
            batch, kv_heads, repeats, query_length, dim
        )
        output = cache.value_codec._rotate_inverse(rotated_output)
        output = output.reshape(batch, query_heads, query_length, dim).astype(
            queries.dtype
        )
        if signature not in _affine4._NATIVE_LAUNCHABLE:
            mx.eval(output)
            _affine4._NATIVE_LAUNCHABLE[signature] = True
            logger.info(
                "Affine%d %s attention active (d=%d, repeats=%d, rows=%d)",
                cache.key_codec.bits,
                "simdgroup" if simd else "TensorOps",
                dim,
                repeats,
                query_length,
            )
        return output
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        _affine4._NATIVE_LAUNCHABLE[signature] = False
        if use_rows and rows_kernel is None:
            logger.warning(
                "Affine%d rows attention unavailable for d=%d r=%d l=%d; "
                "falling back to chunked kernel",
                cache.key_codec.bits,
                dim,
                repeats,
                query_length,
            )
            return _native_attention(
                cache,
                queries,
                keys_state,
                values_state,
                scale,
                "causal" if causal else mask if has_mask else None,
                sinks,
                rows_kernel=False,
                spans=spans,
            )
        logger.warning(
            "Affine%d %s attention unavailable for d=%d r=%d l=%d",
            cache.key_codec.bits,
            "simdgroup" if simd else "TensorOps",
            dim,
            repeats,
            query_length,
        )
        logger.debug("Packed attention launch failure", exc_info=True)
        return None


class Affine4KVCache(TurboQuantKVCache):
    """Rotated signed-affine cache using TurboQuant's packed-state lifecycle.

    Float32 scales preserve the range of BF16 and float32 activations. Native
    specializations are evaluated on first use so deferred compilation failures
    can select the portable path. Warm calls stay asynchronous; execution errors
    from those calls propagate at the caller's evaluation boundary.
    """

    bits = 4
    codec_class = Affine4Codec
    quantization_scheme = AFFINE4_SCHEME
    final_layer = False

    def __init__(self, bits: float | None = None, seed: int = 0):
        bits = self.bits if bits is None else bits
        if float(bits) != self.bits:
            raise ValueError(
                f"{self.quantization_scheme} requires exactly {self.bits} bits, "
                f"got {bits}"
            )
        super().__init__(bits=self.bits, seed=int(seed))
        self._key_dim = self._value_dim = 0

    @property
    def cache_step(self):
        return _growth_step(_state_length(self.keys) if self.keys is not None else 0)

    def _bytes_per_token(self) -> int:
        state_bytes = _state_nbytes(self.keys) + _state_nbytes(self.values)
        return state_bytes // max(1, _state_length(self.keys))

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        rows = int(tokens) - _state_length(self.keys)
        return max(0, rows) * self._bytes_per_token()

    def prefill_spare_bytes(self) -> int:
        """Bytes of packed capacity beyond the tokens written so far."""
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        return (_state_length(self.keys) - self.offset) * self._bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size the packed state for ``tokens`` in one allocation."""
        if not self.prefill_capacity_bytes(tokens):
            return []
        rows, step = int(tokens), self.cache_step
        self.keys = _reserve_state_capacity(self.keys, self.offset, rows, step)
        self.values = _reserve_state_capacity(self.values, self.offset, rows, step)
        self._cached_state = None
        self._cached_state_offset = -1
        return [*self.keys, *self.values]

    @classmethod
    def _contiguous_packed_state(cls, state):
        state = cls._unwrap(state)
        if state is None:
            return None
        return TurboQuantMSEState(state.norms, mx.contiguous(state.indices))

    @TurboQuantKVCache.state.setter
    def state(self, value):
        if value is not None:
            value = tuple(self._contiguous_packed_state(s) for s in value)
        TurboQuantKVCache.state.fset(self, value)

    @classmethod
    def from_state(cls, state, meta_state=None):
        if meta_state is None:
            raise ValueError(f"{cls.quantization_scheme} restoration requires metadata")
        result = cls()
        result.state = state
        result.meta_state = meta_state
        result.rebuild_codecs(*result.state)
        return result

    @classmethod
    def from_cache(cls, cache, bits: float | None = None, seed: int = 0):
        result = cls(bits=bits, seed=seed)
        if cache.empty():
            return result
        if callable(getattr(cache, "keys_and_values", None)):
            keys, values = (
                cache.keys_and_values() if cache.keys is not None else (None, None)
            )
        else:
            keys, values = cache.state
        if keys is None:
            return result
        if type(cache) is cls and cache.seed == result.seed:
            result.meta_state = cache.meta_state
            result.state = (cls._unwrap(keys), cls._unwrap(values))
            result.rebuild_codecs(*result.state)
        else:
            if isinstance(cache, TurboQuantKVCache):
                keys, values = cache.dequantize(keys, values)
            result.update_and_fetch(keys, values)
        return result

    @classmethod
    def merge(cls, caches):
        batch_class = (
            BatchAffine8KVCache if cls is Affine8KVCache else BatchAffine4KVCache
        )
        return batch_class.merge(caches)

    def _ensure_codecs(self, keys: mx.array, values: mx.array):
        if keys.ndim != 4 or values.ndim != 4 or keys.shape[:3] != values.shape[:3]:
            raise ValueError(
                f"{self.quantization_scheme} keys and values must have matching B,H,T axes"
            )
        for name, tensor, seed in (
            ("key", keys, self.seed),
            ("value", values, self.seed + 1),
        ):
            dim = tensor.shape[-1]
            codec = getattr(self, f"{name}_codec")
            if codec is None:
                stored_dim = getattr(self, f"_{name}_dim", 0)
                if stored_dim and stored_dim != dim:
                    raise ValueError(
                        f"{self.quantization_scheme} {name} dimension differs from metadata"
                    )
                setattr(self, f"{name}_codec", self.codec_class(dim, seed))
                setattr(self, f"_{name}_dim", dim)
            elif codec.dim != dim:
                raise ValueError(
                    f"{self.quantization_scheme} {name} head dimension changed"
                )

    @property
    def meta_state(self):
        offset = self._phys_end if isinstance(self.offset, mx.array) else self.offset
        key_dim = self.key_codec.dim if self.key_codec is not None else self._key_dim
        value_dim = (
            self.value_codec.dim if self.value_codec is not None else self._value_dim
        )
        return tuple(
            map(
                str,
                (
                    offset,
                    self.bits,
                    self.seed,
                    self.quantization_scheme,
                    key_dim,
                    value_dim,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, value):
        if len(value) != 6 or value[3] != self.quantization_scheme:
            raise ValueError(
                f"{self.quantization_scheme} metadata requires scheme and key/value dimensions"
            )
        offset, bits, seed = int(value[0]), float(value[1]), int(value[2])
        key_dim, value_dim = int(value[4]), int(value[5])
        if bits != self.bits or offset < 0 or min(key_dim, value_dim) < 0:
            raise ValueError(f"Invalid {self.quantization_scheme} cache metadata")
        if (offset > 0 and min(key_dim, value_dim) == 0) or bool(key_dim) != bool(
            value_dim
        ):
            raise ValueError(
                f"{self.quantization_scheme} nonempty metadata requires positive dimensions"
            )
        self.bits, self.seed = bits, seed
        self._key_dim, self._value_dim = key_dim, value_dim
        self.key_codec = self.codec_class(key_dim, seed) if key_dim else None
        self.value_codec = self.codec_class(value_dim, seed + 1) if value_dim else None
        if hasattr(self, "left_padding"):
            self._row_ends = None
            self._phys_end = offset
            self.offset = offset - self.left_padding
        else:
            self.offset = offset
        self._cached_state = None
        self._cached_state_offset = -1
        self._shadow_keys = self._shadow_values = None

    def rebuild_codecs(self, keys_state, values_state):
        """Validate packed states against explicit dimensions before SSD reuse."""
        keys_state, values_state = self._unwrap(keys_state), self._unwrap(values_state)
        if keys_state is None and values_state is None:
            return
        dimensions = (
            self.key_codec.dim if self.key_codec is not None else self._key_dim,
            self.value_codec.dim if self.value_codec is not None else self._value_dim,
        )
        for name, state, dim in zip(
            ("key", "value"), (keys_state, values_state), dimensions
        ):
            if dim <= 0:
                raise ValueError(
                    f"{self.quantization_scheme} {name} dimension is missing from metadata"
                )
            if not isinstance(state, TurboQuantMSEState):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state must contain scales "
                    f"and packed int{self.bits}"
                )
            values_per_word = 32 // self.bits
            packed_width = (dim + values_per_word - 1) // values_per_word
            if (
                state.norms.ndim != 3
                or state.indices.shape != (*state.norms.shape, packed_width)
                or state.indices.dtype != mx.uint32
                or state.norms.dtype not in (mx.float16, mx.float32)
            ):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state shape/dtype disagrees "
                    "with metadata"
                )
        if keys_state.norms.shape != values_state.norms.shape:
            raise ValueError(
                f"{self.quantization_scheme} key/value state axes disagree"
            )
        self._key_dim, self._value_dim = dimensions
        self.key_codec = self.codec_class(dimensions[0], self.seed)
        self.value_codec = self.codec_class(dimensions[1], self.seed + 1)

    def _try_fused_kv_quantize(self, keys, values):
        self._ensure_codecs(keys, values)
        if mx.default_device() != mx.gpu:
            return None, None
        dim = keys.shape[-1]
        signature = (
            (dim, keys.dtype, values.dtype)
            if self.bits == 4
            else (dim, self.bits, keys.dtype, values.dtype)
        )
        if _affine4._FUSED_QUANTIZE_LAUNCHABLE.get(signature) is False:
            return None, None
        if values.shape != keys.shape:
            return None, None
        try:
            kernel = (
                _affine4._fused_quantize_kernel(dim)
                if self.bits == 4
                else _affine4._fused_quantize_kernel(dim, self.key_codec.bits)
            )
        except (RuntimeError, ValueError):
            _affine4._FUSED_QUANTIZE_LAUNCHABLE[signature] = False
            return None, None
        if kernel is None:
            return None, None
        flat_keys = keys.reshape(-1, dim)
        flat_values = values.reshape(-1, dim)
        rows = flat_keys.shape[0]
        packed_width = (
            dim + self.key_codec.values_per_word - 1
        ) // self.key_codec.values_per_word
        try:
            outputs = kernel(
                inputs=[
                    flat_keys,
                    flat_values,
                    self.key_codec.signs,
                    self.value_codec.signs,
                ],
                template=[
                    ("Dim", dim),
                    ("SimdGroups", (dim + 31) // 32),
                    ("PackedWidth", packed_width),
                    ("Bits", self.key_codec.bits),
                ],
                output_shapes=[
                    (rows,),
                    (rows, packed_width),
                    (rows,),
                    (rows, packed_width),
                ],
                output_dtypes=[
                    mx.float32,
                    mx.uint32,
                    mx.float32,
                    mx.uint32,
                ],
                grid=(dim * rows, 2, 1),
                threadgroup=(dim, 1, 1),
            )
            key_scales, key_packed, value_scales, value_packed = outputs
            if signature not in _affine4._FUSED_QUANTIZE_LAUNCHABLE:
                mx.eval(*outputs)
                _affine4._FUSED_QUANTIZE_LAUNCHABLE[signature] = True
            shape = keys.shape[:-1]
            return (
                TurboQuantMSEState(
                    key_scales.reshape(shape),
                    key_packed.reshape(*shape, packed_width),
                ),
                TurboQuantMSEState(
                    value_scales.reshape(shape),
                    value_packed.reshape(*shape, packed_width),
                ),
            )
        except (RuntimeError, ValueError) as error:
            if is_command_buffer_error(error):
                raise
            _affine4._FUSED_QUANTIZE_LAUNCHABLE[signature] = False
            return None, None

    def _attention_mask(self, mask, query_length, tokens):
        if isinstance(mask, str) and mask != "causal":
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        return mask

    def _mlx_fused_attention_available(self, queries, keys_state, values_state) -> bool:
        query_length = queries.shape[-2]
        query_dim = queries.shape[-1]
        value_dim = self.value_codec.dim
        key_length = _state_length(keys_state)
        kv_heads = keys_state.norms.shape[-2]
        if (
            query_dim != self.key_codec.dim
            or key_length != _state_length(values_state)
            or query_length > key_length
            or kv_heads <= 0
            or queries.shape[-3] % kv_heads
        ):
            return False
        if query_length <= 8:
            return (
                query_dim == value_dim
                and query_dim in (64, 96, 128, 192, 256)
                and query_length * (queries.shape[-3] // kv_heads) <= 32
            )
        return query_dim == value_dim and query_dim in (64, 72, 80, 96, 128, 192, 256)

    def _portable_attention(self, queries, keys, values, scale, mask, sinks):
        batch, heads, query_length, _ = queries.shape
        tokens = keys.shape[-2]
        step = max(1, _affine4._MAX_SCORE_ELEMENTS // max(1, batch * heads * tokens))
        sinks = None if sinks is None else sinks.astype(queries.dtype)
        if query_length <= step:
            attention_mask = self._attention_mask(mask, query_length, tokens)
            if (
                isinstance(attention_mask, mx.array)
                and attention_mask.dtype != mx.bool_
                and attention_mask.dtype != queries.dtype
            ):
                attention_mask = attention_mask.astype(queries.dtype)
            return mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=attention_mask,
                sinks=sinks,
            )

        outputs = []
        for start in range(0, query_length, step):
            end = min(start + step, query_length)
            tile_mask = mask
            if isinstance(mask, str) and mask == "causal":
                positions = mx.arange(
                    tokens - query_length + start, tokens - query_length + end
                )
                tile_mask = positions[:, None] >= mx.arange(tokens)[None, :]
            elif isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] != 1:
                tile_mask = mask[..., start:end, :]
            attention_mask = self._attention_mask(tile_mask, end - start, tokens)
            if (
                isinstance(attention_mask, mx.array)
                and attention_mask.dtype != mx.bool_
                and attention_mask.dtype != queries.dtype
            ):
                attention_mask = attention_mask.astype(queries.dtype)
            output = mx.fast.scaled_dot_product_attention(
                queries[..., start:end, :],
                keys,
                values,
                scale=scale,
                mask=attention_mask,
                sinks=sinks,
            )
            # Retire each tile's score buffer before scheduling the next tile.
            _retire_transient(
                output,
                batch * heads * (end - start) * tokens * 4,
                force_async=True,
            )
            outputs.append(output)
        return mx.concatenate(outputs, axis=-2)

    def attention(
        self,
        queries,
        keys_state=None,
        values_state=None,
        scale=1,
        mask=None,
        sinks=None,
    ):
        if keys_state is None or values_state is None:
            keys_state, values_state = self.state
        else:
            if not isinstance(keys_state, _QuantizedStateProxy):
                keys_state = self._contiguous_packed_state(keys_state)
            if not isinstance(values_state, _QuantizedStateProxy):
                values_state = self._contiguous_packed_state(values_state)
        keys_state, values_state = self._unwrap(keys_state), self._unwrap(values_state)
        if keys_state is None or values_state is None:
            raise ValueError(
                f"Cannot attend to an empty {self.quantization_scheme} cache"
            )
        if self.key_codec is None or self.value_codec is None:
            self.rebuild_codecs(keys_state, values_state)
        output = _native_attention(
            self, queries, keys_state, values_state, scale, mask, sinks
        )
        if output is None:
            output = _native_attention(
                self, queries, keys_state, values_state, scale, mask, sinks, simd=True
            )
        if output is not None:
            return output
        effective_mask = self._attention_mask(
            mask, queries.shape[-2], _state_length(keys_state)
        )
        if (
            mx.default_device() == mx.gpu
            and queries.dtype in (mx.float16, mx.bfloat16)
            and _state_length(keys_state) >= _MIN_NATIVE_TOKENS
            and self.key_codec.dim == self.value_codec.dim
            and self.key_codec.dim in (64, 72, 80, 96, 128, 192, 256)
            and (
                effective_mask is None
                or isinstance(effective_mask, str)
                or (
                    isinstance(effective_mask, mx.array)
                    and effective_mask.dtype == mx.bool_
                )
            )
        ):
            # Attention sinks add one logit per head to the softmax denominator. They
            # do not depend on K/V, so the orthonormal rotation leaves them unchanged.
            query_dtype = queries.dtype
            fused_sinks = None if sinks is None else sinks.astype(query_dtype)
            rotated_queries = self.key_codec.prepare_queries(queries).astype(
                query_dtype
            )
            rotated_keys = self.key_codec.dequantize_rotated(keys_state, query_dtype)
            rotated_values = self.value_codec.dequantize_rotated(
                values_state, query_dtype
            )
            if self._mlx_fused_attention_available(queries, keys_state, values_state):
                rotated_output = mx.fast.scaled_dot_product_attention(
                    rotated_queries,
                    rotated_keys,
                    rotated_values,
                    scale=scale,
                    mask=effective_mask,
                    sinks=fused_sinks,
                    force_fused=True,
                )
            else:
                rotated_output = self._portable_attention(
                    rotated_queries,
                    rotated_keys,
                    rotated_values,
                    scale,
                    effective_mask,
                    fused_sinks,
                )
            output = self.value_codec._rotate_inverse(
                rotated_output.astype(mx.float32)
            ).astype(queries.dtype)
            if self.final_layer:
                return output
            unpacked_bytes = rotated_keys.nbytes + rotated_values.nbytes
            if unpacked_bytes <= _MAX_LAZY_UNPACKED_BYTES:
                return output
            # Bound unpacked KV workspaces retained by the lazy graph.
            _retire_transient(output, unpacked_bytes)
            return output
        fallback_dtype = (
            queries.dtype if queries.dtype in (mx.float16, mx.bfloat16) else mx.float32
        )
        rotated_keys = self.key_codec.dequantize_rotated(keys_state, fallback_dtype)
        rotated_values = self.value_codec.dequantize_rotated(
            values_state, fallback_dtype
        )
        rotated_output = self._portable_attention(
            self.key_codec.prepare_queries(queries).astype(fallback_dtype),
            rotated_keys,
            rotated_values,
            scale,
            mask,
            sinks,
        )
        output = self.value_codec._rotate_inverse(
            rotated_output.astype(mx.float32)
        ).astype(queries.dtype)
        if self.final_layer:
            return output
        unpacked_bytes = rotated_keys.nbytes + rotated_values.nbytes
        if unpacked_bytes <= _MAX_LAZY_UNPACKED_BYTES:
            return output
        _retire_transient(output, unpacked_bytes)
        return output

    @staticmethod
    def attends_rows() -> bool:
        """Whether the native kernels run here. Without them, rows cost more than a block."""
        return False not in _affine4._NATIVE_LAUNCHABLE.values()

    def _ends(self) -> list[int]:
        return [self.offset]

    def open_rows(self, rows: int) -> tuple:
        """Make room for ``rows`` tokens per request; return each one's columns."""
        self.reserve_prefill_capacity(self.offset + rows)
        self._cached_state, self._cached_state_offset = None, -1
        return (0,), (self.offset,)

    def append_rows(self, keys, values, layout) -> tuple:
        """Write a packed step's rows, each behind its own request's last token."""
        ends = tuple(self._ends())
        states = quantize_kv(self, keys[:, :, None], values[:, :, None])
        width = max(ends) + layout.cap
        keys_state: Any = self.keys
        values_state: Any = self.values
        proxies = []
        for bank, state in zip((keys_state, values_state), states):
            for field, rows in zip(bank, state):
                layout.write(field, rows[:, :, 0], ends)
            live = _slice_state(bank, width)
            proxies.append(_QuantizedStateProxy(live, width, keys.shape[1]))
        return tuple(proxies)

    def commit_rows(self, kept, path=None) -> None:
        """Keep the first ``kept[r]`` rows a packed step wrote for request ``r``.

        ``path`` (``packed_rows.KeptPath``) first puts the rows a lone request keeps there.
        """
        if path is not None:
            keys_state: Any = self.keys
            values_state: Any = self.values
            path.close_up(self.offset, *keys_state, *values_state)
        self.offset += kept[0]

    def attend_rows(self, queries, keys, values, scale, spans, layout) -> mx.array:
        """Attend ``(rows, heads, 1, width)`` queries of a packed step to their spans."""
        output = _native_attention(
            self,
            queries,
            self._unwrap(keys),
            self._unwrap(values),
            scale,
            None,
            spans=spans,
        )
        if output is not None:
            return output
        block = layout.spread(queries[:, :, 0]).transpose(0, 2, 1, 3)
        mask = layout.spread(layout.seen(spans, keys.shape[2]))[:, None]
        single = Affine8KVCache() if self.bits == 8 else Affine4KVCache()
        single.key_codec, single.value_codec = self.key_codec, self.value_codec
        output = single.attention(block, keys, values, scale, mask)
        return cast(mx.array, layout.pack(output.transpose(0, 2, 1, 3))[:, :, None])

    decode_attention = attention
    prefill_attention = attention
    quantized_attention = attention


class Affine8KVCache(Affine4KVCache):
    """Rotated signed-int8 cache with incremental prefill compression."""

    bits = 8
    codec_class = Affine8Codec
    quantization_scheme = AFFINE8_SCHEME


class BatchAffine4KVCache(BatchTurboQuantKVCache, Affine4KVCache):
    """Signed-affine cache with oMLX continuous-batching operations."""

    meta_state = Affine4KVCache.meta_state

    def __init__(self, left_padding, bits: float | None = None, seed: int = 0):
        if not left_padding:
            raise ValueError(
                f"{self.quantization_scheme} batch requires at least one row"
            )
        bits = self.bits if bits is None else bits
        super().__init__(left_padding, bits=bits, seed=seed)
        self._set_offset(
            -self.left_padding,
            (
                [-lp for lp in self._left_padding_host]
                if self._left_padding_host is not None
                else None
            ),
        )

    @BatchTurboQuantKVCache.state.setter
    def state(self, value):
        Affine4KVCache.state.fset(self, value)
        self._row_ends = None
        self._phys_end = self.offset
        self._set_offset(
            self._phys_end - self.left_padding,
            (
                [int(self._phys_end) - lp for lp in self._left_padding_host]
                if self._left_padding_host is not None
                else None
            ),
        )

    @classmethod
    def _validate_dimensions(cls, caches):
        dimensions = {
            c.meta_state[4:]
            for c in caches
            if getattr(c, "quantization_scheme", None) == cls.quantization_scheme
            and c.key_codec is not None
        }
        if len(dimensions) > 1:
            raise ValueError(
                f"Cannot batch {cls.quantization_scheme} caches with different "
                "key/value dimensions"
            )

    @classmethod
    def merge(cls, caches):
        cls._validate_dimensions(caches)
        return super().merge(caches)

    def extend(self, other):
        self._validate_dimensions((self, other))
        return super().extend(other)

    def _new_single_cache(self):
        cache_class = Affine8KVCache if self.bits == 8 else Affine4KVCache
        return cache_class(bits=self.bits, seed=self.seed)

    def open_rows(self, rows: int) -> tuple:
        self._reserve_columns(self._phys_end + rows)
        return tuple(self.left_padding.tolist()), tuple(self._ends())

    def commit_rows(self, kept, path=None) -> None:
        ends = self._ends()
        if path is not None:
            keys_state: Any = self.keys
            values_state: Any = self.values
            path.close_up(ends[0], *keys_state, *values_state)
        new_host = (
            [o + k for o, k in zip(self._offset_host, kept)]
            if self._offset_host is not None
            else None
        )
        if isinstance(self.offset, int):
            self._set_offset(self.offset + int(kept[0]), new_host)
        else:
            self._set_offset(
                self.offset + mx.array(kept, dtype=self.offset.dtype), new_host
            )
        self._set_ends([end + count for end, count in zip(ends, kept)])

    def _attention_mask(self, mask, query_length, tokens):
        causal = isinstance(mask, str) and mask == "causal"
        if isinstance(mask, str) and not causal:
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        # After trim_rows the routes below need each row's end in the mask.
        row_ends = getattr(self, "_row_ends", None)
        ends = None
        if row_ends is not None and len(row_ends) == self.left_padding.shape[0]:
            if min(int(e) for e in row_ends) < tokens:
                ends = mx.array([min(int(e), tokens) for e in row_ends])
        # Without left padding the plain mask is exact; keeping it a string lets the
        # bf16 prefill use the fused kernel instead of a (query x cache) mask array.
        if (mask is None or causal) and ends is None and not self._has_left_padding():
            return mask
        columns = mx.arange(tokens)
        allowed = columns[None, None, None, :] >= self.left_padding[:, None, None, None]
        if causal:
            if ends is None:
                last = mx.arange(tokens - query_length, tokens)[None, :]
            else:
                last = ends[:, None] - query_length + mx.arange(query_length)[None, :]
            allowed = allowed & (columns[None, None, None, :] <= last[:, None, :, None])
        elif ends is not None:
            allowed = allowed & (
                columns[None, None, None, :] < ends[:, None, None, None]
            )
        if mask is None or isinstance(mask, str):
            return allowed
        if mask.dtype == mx.bool_:
            return allowed & mask
        return mx.where(allowed, mask, -float("inf"))


class BatchAffine8KVCache(BatchAffine4KVCache, Affine8KVCache):
    """Affine8 cache with oMLX continuous-batching operations."""

    @BatchTurboQuantKVCache.state.setter
    def state(self, value):
        Affine8KVCache.state.fset(self, value)
        self._row_ends = None
        self._phys_end = self.offset
        self._set_offset(
            self._phys_end - self.left_padding,
            (
                [int(self._phys_end) - lp for lp in self._left_padding_host]
                if self._left_padding_host is not None
                else None
            ),
        )
