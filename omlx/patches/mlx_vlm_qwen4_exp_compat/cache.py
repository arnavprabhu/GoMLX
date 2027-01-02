import mlx.core as mx
from mlx.utils import tree_map
from mlx_vlm.models.cache import ArraysCache as _UpstreamArraysCache
from mlx_vlm.models.cache import BatchQuantizedKVCache as _UpstreamBatchQuantizedKVCache
from mlx_vlm.models.cache import KVCache as _UpstreamKVCache
from mlx_vlm.models.cache import QuantizedKVCache as _UpstreamQuantizedKVCache
from mlx_vlm.models.cache import _BaseCache, create_causal_mask, dynamic_roll


class ArraysCache(_UpstreamArraysCache):
    _omlx_mtp_batch_rollback_cache = True

    def to_batch(self, left_padding):
        if any(entry is not None for entry in self.cache):
            return self
        self.left_padding = mx.array(left_padding)
        return self


class QuantizedKVCache(_UpstreamQuantizedKVCache):
    geometric_growth = False

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__(group_size=group_size, bits=bits)
        self._geometric_capacity_managed = True

    def update_and_fetch(self, keys, values):
        if not self.geometric_growth:
            return super().update_and_fetch(keys, values)
        batch, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = self.offset

        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            el_per_int = 8 * mx.uint32.size // self.bits
            old_capacity = 0 if self.keys is None else self.keys[0].shape[-2]
            needed = prev + num_steps
            capacity = ((needed + self.step - 1) // self.step) * self.step
            if old_capacity and self._geometric_capacity_managed:
                capacity = max(capacity, 2 * old_capacity)
            shape = (batch, n_kv_heads, capacity)

            def init_quant(dim):
                return (
                    mx.zeros((*shape, dim // el_per_int), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            def expand_quant(x):
                new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
                new_x[..., :prev, :] = x[..., :prev, :]
                return new_x

            if self.keys is not None:
                self.keys, self.values = tree_map(
                    expand_quant, (self.keys, self.values)
                )
            else:
                self.keys, self.values = init_quant(k_head_dim), init_quant(v_head_dim)
            self._geometric_capacity_managed = True

        self.offset += num_steps

        keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        for i in range(len(self.keys)):
            self.keys[i][..., prev : self.offset, :] = keys[i]
            self.values[i][..., prev : self.offset, :] = values[i]

        return tree_map(lambda x: x[..., : self.offset, :], (self.keys, self.values))

    @_UpstreamQuantizedKVCache.state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else self.keys[0].shape[2]
        self._geometric_capacity_managed = False


class KVCache(_UpstreamKVCache):
    geometric_growth = False

    def __init__(self):
        super().__init__()
        self._geometric_capacity_managed = True

    def update_and_fetch(self, keys, values):
        if not self.geometric_growth:
            return super().update_and_fetch(keys, values)
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            batch, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            old_capacity = 0 if self.keys is None else self.keys.shape[2]
            needed = prev + keys.shape[2]
            capacity = ((needed + self.step - 1) // self.step) * self.step
            if old_capacity and self._geometric_capacity_managed:
                capacity = max(capacity, 2 * old_capacity)
            new_k = mx.zeros((batch, n_kv_heads, capacity, k_head_dim), keys.dtype)
            new_v = mx.zeros((batch, n_kv_heads, capacity, v_head_dim), values.dtype)
            if self.keys is not None:
                new_k[..., :prev, :] = self.keys[..., :prev, :]
                new_v[..., :prev, :] = self.values[..., :prev, :]
            self.keys, self.values = new_k, new_v
            self._geometric_capacity_managed = True

        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @_UpstreamKVCache.state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else self.keys.shape[2]
        self._geometric_capacity_managed = False

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        quant_cache = QuantizedKVCache(group_size=group_size, bits=bits)
        quant_cache.offset = self.offset
        if self.keys is not None:
            quant_cache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            quant_cache.values = mx.quantize(
                self.values, group_size=group_size, bits=bits
            )
        return quant_cache

    @classmethod
    def merge(cls, caches):
        return BatchKVCache.merge(caches)


class BatchKVCache(_BaseCache):
    step = 256

    def __init__(self, left_padding: list[int]):
        self.keys = None
        self.values = None
        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-pad for pad in left_padding])
        self._idx = 0
        self._right_padding = None

    def update_and_fetch(self, keys, values):
        prev = self._idx
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            batch, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (batch, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (batch, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        self._idx += keys.shape[2]
        self.keys[..., prev : self._idx, :] = keys
        self.values[..., prev : self._idx, :] = values
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset -= left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is not None:
            padding = self._right_padding
            self.keys = dynamic_roll(self.keys, padding[:, None], axis=2)
            self.values = dynamic_roll(self.values, padding[:, None], axis=2)
            self.offset -= padding
            self.left_padding += padding
            self._right_padding = None

    @property
    def state(self):
        k, v = self.keys, self.values
        if self._idx < k.shape[2]:
            k = k[..., : self._idx, :]
            v = v[..., : self._idx, :]
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.left_padding = v
        self._idx = self.keys.shape[2]

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self._idx, n)
        self._idx -= n
        self.offset -= n
        return n

    def make_mask(self, n: int, return_array: bool = False, **kwargs):
        return create_causal_mask(
            n, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        if self._right_padding is not None:
            self._right_padding = self._right_padding[batch_indices]

        min_left_pad = self.left_padding.min().item()
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad

    def extend(self, other):
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        len1 = len2 = 0
        if self.keys is not None:
            _batch, heads, len1, k_dim = self.keys.shape
            v_dim = self.values.shape[3]
        if other.keys is not None:
            _batch, heads, len2, k_dim = other.keys.shape
            v_dim = other.values.shape[3]
        max_size = max(len1, len2)

        def pad(c):
            k, v = c.keys, c.values
            if k is None:
                batch_c = c.offset.shape[0]
                k = mx.array([]).reshape(batch_c, heads, 0, k_dim)
                v = mx.array([]).reshape(batch_c, heads, 0, v_dim)
            left = max_idx - c._idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad_dims = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pad_dims)
                v = mx.pad(v, pad_dims)
            left_padding = c.left_padding + left
            return k, v, c.offset, left_padding

        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self._idx = max_idx

    def extract(self, idx):
        cache = KVCache()
        padding = self.left_padding[idx].item()
        cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, padding : self._idx])
        cache.values = mx.contiguous(self.values[idx : idx + 1, :, padding : self._idx])
        cache.offset = cache.keys.shape[2]
        return cache

    @classmethod
    def merge(cls, caches):
        lengths = [c.size() for c in caches]
        max_length = max(lengths)

        if max_length == 0:
            return BatchKVCache([0] * len(caches))

        padding = [max_length - length for length in lengths]
        batch = len(caches)
        heads = max(c.keys.shape[1] for c in caches if c.keys is not None)
        dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        dv = max(c.values.shape[3] for c in caches if c.values is not None)
        dt = next(iter(c.keys.dtype for c in caches if c.keys is not None))

        keys = mx.zeros((batch, heads, max_length, dk), dtype=dt)
        values = mx.zeros((batch, heads, max_length, dv), dtype=dt)
        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None:
                continue
            keys[i : i + 1, :, p : p + c.offset] = c.keys[..., : c.offset, :]
            values[i : i + 1, :, p : p + c.offset] = c.values[..., : c.offset, :]

        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        cache.offset += keys.shape[2]
        cache._idx = keys.shape[2]

        return cache

    def size(self):
        return self._idx

    def empty(self):
        return self.keys is None

    @property
    def batch_size(self):
        if self.keys is not None:
            return int(self.keys.shape[0])
        return int(self.left_padding.shape[0])

    def is_single_row(self):
        return self.batch_size == 1

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def own_row(row, bank_rows):
    return row if bank_rows == 1 else mx.contiguous(row)


class BatchQuantizedKVCache(_UpstreamBatchQuantizedKVCache):
    def extract(self, idx):
        cache = QuantizedKVCache(group_size=self.group_size, bits=self.bits)
        if self.keys is None or self._idx == 0:
            return cache
        padding = int(self.left_padding[idx].item())
        end = self._idx
        if padding >= end:
            return cache
        rows = self.keys[0].shape[0]
        cache.keys = tuple(
            own_row(k[idx : idx + 1, :, padding:end, :], rows) for k in self.keys
        )
        cache.values = tuple(
            own_row(v[idx : idx + 1, :, padding:end, :], rows) for v in self.values
        )
        cache.offset = int(cache.keys[0].shape[2])
        return cache

    def size(self):
        return self._idx

    def extend(self, other):
        if self.group_size != other.group_size or self.bits != other.bits:
            raise ValueError("Cannot extend quantized KV caches with different configs")
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return
        max_idx = max(self._idx, other._idx)
        self_len = 0 if self.keys is None else self.keys[0].shape[-2]
        other_len = 0 if other.keys is None else other.keys[0].shape[-2]
        min_size = ((max_idx + self.step) // self.step) * self.step
        max_size = max(min_size, self_len, other_len)
        ref_keys = self.keys if self.keys is not None else other.keys
        ref_values = self.values if self.values is not None else other.values

        def _empty_like(parts, batch_size: int):
            return tuple(
                mx.zeros(
                    (batch_size, *part.shape[1:-2], 0, part.shape[-1]), dtype=part.dtype
                )
                for part in parts
            )

        def _pad_quant(cache_obj):
            if cache_obj.keys is None:
                batch_size = int(cache_obj.offset.shape[0])
                keys = _empty_like(ref_keys, batch_size)
                values = _empty_like(ref_values, batch_size)
            else:
                keys, values = cache_obj.keys, cache_obj.values
            left = max_idx - cache_obj._idx
            right = max_size - keys[0].shape[-2] - left
            if right < 0:
                trimmed_keys = tuple(k[..., : max_size - left, :] for k in keys)
                trimmed_values = tuple(v[..., : max_size - left, :] for v in values)
                right = 0
            else:
                trimmed_keys, trimmed_values = keys, values
            if left != 0 or right != 0:
                pad_spec = [(0, 0)] * len(trimmed_keys[0].shape)
                pad_spec[-2] = (left, right)
                padded_keys = tuple(mx.pad(k, pad_spec) for k in trimmed_keys)
                padded_values = tuple(mx.pad(v, pad_spec) for v in trimmed_values)
            else:
                padded_keys, padded_values = trimmed_keys, trimmed_values
            return (
                padded_keys,
                padded_values,
                cache_obj.offset,
                cache_obj.left_padding + left,
            )

        sk, sv, so, slp = _pad_quant(self)
        ok, ov, oo, olp = _pad_quant(other)
        self.keys = tuple(mx.concatenate([a, b], axis=0) for a, b in zip(sk, ok))
        self.values = tuple(mx.concatenate([a, b], axis=0) for a, b in zip(sv, ov))
        self.offset = mx.concatenate([so, oo])
        self.left_padding = mx.concatenate([slp, olp])
        self._idx = max_idx

    @property
    def nbytes(self):
        total = self.offset.nbytes + self.left_padding.nbytes
        if self.keys is not None:
            total += sum(x.nbytes for x in self.keys)
            total += sum(x.nbytes for x in self.values)
        return total

    @classmethod
    def merge(cls, caches):
        if not caches:
            return cls([])
        group_size, bits = caches[0].group_size, caches[0].bits
        if any(c.group_size != group_size or c.bits != bits for c in caches[1:]):
            raise ValueError("Cannot merge quantized KV caches with different configs")
        lengths = [int(c.offset) for c in caches]
        max_len = max(lengths)
        left_padding = [max_len - length for length in lengths]
        out = cls(left_padding, group_size=group_size, bits=bits)
        sample = next((c for c in caches if c.keys is not None), None)
        if sample is None or max_len == 0:
            return out

        def _row(c, attr):
            src, ref = getattr(c, attr), getattr(sample, attr)
            if src is None:
                return tuple(
                    mx.zeros((1, p.shape[1], max_len, p.shape[3]), dtype=p.dtype)
                    for p in ref
                )
            pad = max_len - int(c.offset)
            parts = tuple(p[:, :, : int(c.offset), :] for p in src)
            return (
                tuple(mx.pad(p, [(0, 0), (0, 0), (pad, 0), (0, 0)]) for p in parts)
                if pad
                else parts
            )

        k_rows = [_row(c, "keys") for c in caches]
        v_rows = [_row(c, "values") for c in caches]
        out.keys = tuple(
            mx.concatenate([r[i] for r in k_rows], axis=0) for i in range(3)
        )
        out.values = tuple(
            mx.concatenate([r[i] for r in v_rows], axis=0) for i in range(3)
        )
        out.offset = mx.array(lengths, dtype=mx.int32)
        out.left_padding = mx.array(left_padding, dtype=mx.int32)
        out._idx = max_len
        return out


__all__ = [
    "ArraysCache",
    "BatchKVCache",
    "BatchQuantizedKVCache",
    "KVCache",
    "QuantizedKVCache",
    "dynamic_roll",
]
