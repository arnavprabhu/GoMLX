# SPDX-License-Identifier: Apache-2.0
"""Cache type handlers for PoolingCache and BatchPoolingCache.

DeepSeek V4 uses these caches for the compressed (sliding-window) attention
path. They are not sliceable on a per-token basis because the pool is
compressed in fixed ``ratio``-sized windows. Both handlers expose a full
state round-trip (extract → reconstruct) so SSD eviction and recovery work,
but ``supports_block_slicing = False`` keeps the prefix cache from trying
to dedup partial windows.
"""

from __future__ import annotations

import logging
from typing import Any

from omlx.cache.type_handlers import (
    CacheStateAxisInfo,
    CacheType,
    CacheTypeHandler,
)

logger = logging.getLogger(__name__)


class _BasePoolingCacheHandler(CacheTypeHandler):
    """Shared non-sliceable state handling for PoolingCache and BatchPoolingCache."""

    _CLS_NAME: str
    _STATE_KEYS: tuple[str, ...]
    _META_KEYS: tuple[str, ...]
    _EXTRA_EXTRACT: dict[str, Any] = {}

    @property
    def supports_block_slicing(self) -> bool:
        return False

    def extract_state(self, cache_obj: Any) -> dict[str, Any]:
        state = cache_obj.state
        if len(state) < len(self._STATE_KEYS):
            state = (*state, *((None,) * (len(self._STATE_KEYS) - len(state))))
        out = dict(zip(self._STATE_KEYS, state))
        out["cache_type"] = self.cache_type.value
        out.update(self._EXTRA_EXTRACT)
        return out

    def get_seq_len(self, state: dict[str, Any]) -> int:
        pooled = state.get("pooled")
        if pooled is not None and hasattr(pooled, "shape") and len(pooled.shape) >= 2:
            return int(pooled.shape[1])
        return 0

    def slice_state(self, state: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, Any] | None:
        return {**state, "is_full_state": True}

    def concatenate_states(self, states: list[dict[str, Any]]) -> dict[str, Any]:
        return states[-1] if states else {}

    def get_state_axis_info(self) -> tuple[CacheStateAxisInfo, ...]:
        return tuple(
            CacheStateAxisInfo(name=k, sequence_axis=1, sliceable=False)
            for k in self._STATE_KEYS
        )

    def _import_cache_cls(self):
        try:
            from mlx_lm.models import cache as cache_mod
            return getattr(cache_mod, self._CLS_NAME)
        except (ImportError, AttributeError):
            logger.error("mlx_lm.models.cache.%s unavailable for reconstruct", self._CLS_NAME)
            return None

    def deserialize_state(self, elements: tuple[Any, ...], meta_state: Any | None = None) -> Any:
        if not isinstance(elements, (list, tuple)):
            logger.error(
                "%s deserialize: expected tuple, got %s",
                self._CLS_NAME,
                type(elements).__name__,
            )
            return None
        valid_lens = (2, len(self._STATE_KEYS)) if len(self._STATE_KEYS) > 3 else (2, 3)
        if len(self._STATE_KEYS) == 5:
            valid_lens = (2, 3, 5)
        if len(elements) not in valid_lens:
            logger.error(
                "%s deserialize: expected %s elements, got %d",
                self._CLS_NAME,
                " or ".join(map(str, valid_lens)),
                len(elements),
            )
            return None
        padded = (*elements, *((None,) * (len(self._STATE_KEYS) - len(elements))))
        return self.reconstruct_cache(dict(zip(self._STATE_KEYS, padded)), meta_state)

    def _get_state_keys(self) -> tuple[str, ...]:
        return self._STATE_KEYS

    def _get_meta_state_keys(self) -> tuple[str, ...]:
        return self._META_KEYS


class PoolingCacheHandler(_BasePoolingCacheHandler):
    """Handler for ``mlx_lm.models.cache.PoolingCache`` (single-sequence)."""

    _CLS_NAME = "PoolingCache"
    _STATE_KEYS = ("buf_kv", "buf_gate", "pooled", "prev_win_kv", "prev_win_gate")
    _META_KEYS = ("ratio",)

    @property
    def cache_type(self) -> CacheType:
        return CacheType.POOLING_CACHE

    def serialize_meta_state(self, cache_obj: Any) -> int:
        return cache_obj.ratio

    def reconstruct_cache(self, state: dict[str, Any], meta_state: tuple | None = None) -> Any:
        cache_cls = self._import_cache_cls()
        if cache_cls is None:
            return None
        ratio = meta_state if isinstance(meta_state, int) else 1
        cache = cache_cls(ratio=ratio)
        cache.state = tuple(state.get(k) for k in self._STATE_KEYS)
        return cache


class BatchPoolingCacheHandler(_BasePoolingCacheHandler):
    """Handler for ``mlx_lm.models.cache.BatchPoolingCache``."""

    _CLS_NAME = "BatchPoolingCache"
    _STATE_KEYS = ("buf_kv", "buf_gate", "pooled")
    _META_KEYS = ("ratio", "remainder", "pool_lengths", "processed")
    _EXTRA_EXTRACT = {"is_full_state": True}

    @property
    def cache_type(self) -> CacheType:
        return CacheType.BATCH_POOLING_CACHE

    def reconstruct_cache(self, state: dict[str, Any], meta_state: tuple | None = None) -> Any:
        cache_cls = self._import_cache_cls()
        if cache_cls is None:
            return None
        if not isinstance(meta_state, tuple) or len(meta_state) != 4:
            logger.error(
                "BatchPoolingCache reconstruct expects 4-tuple meta_state "
                "(ratio, remainder, pool_lengths, processed); got %r",
                type(meta_state).__name__,
            )
            return None
        ratio, remainder, pool_lengths, processed = meta_state
        cache = cache_cls(ratio=ratio, left_padding=[0] * len(remainder))
        cache.state = tuple(state.get(k) for k in self._STATE_KEYS)
        cache.meta_state = (ratio, list(remainder), list(pool_lengths), list(processed))
        return cache
