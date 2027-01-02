# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 / M3.1 (minimax_m3_vl): split at any layer.

Only the hidden state [B, L, hidden] crosses the cut. Each layer's cache gains
the chunk's K/V rows (and indexer key rows on sparse-index layers), which the
helper sends as they are. Every layer derives its RoPE offset from its own
cache, so both Macs build the mask from their first layer.
"""

from __future__ import annotations

import importlib
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_vlm.models.base import create_attention_mask

from ...patches.mlx_vlm_minimax_m3_compat import a8 as minimax_a8
from ..adapter import (
    Arrays,
    Capture,
    HostArrays,
    StageAdapter,
    collect_prefix_state,
    load_vlm_first,
    resident_language_tensor,
)

# Calls this short keep explicit positions, as the language model does.
_EXPLICIT_POSITIONS_MAX = 16


def _run_layers(
    h: mx.array,
    layers: list,
    cache: list,
    first: int = 0,
    capture: Capture | None = None,
) -> Iterator[mx.array]:
    mask = create_attention_mask(h, cache[0])
    length = h.shape[1]
    positions = None
    if length <= _EXPLICIT_POSITIONS_MAX:
        offset = cache[0].offset
        positions = mx.arange(offset, offset + length, dtype=mx.int32)[None]
    for i, (layer, c) in enumerate(zip(layers, cache), first):
        h = layer(h, mask, c, position_ids=positions)
        if capture is not None:
            capture.take(i, h)
        yield h


def _cache_state(i: int, item: Any, since: int) -> Arrays:
    """K/V (and indexer key) rows a layer gained after ``since``."""
    kv = getattr(item, "kv_cache", item)
    out = {
        f"{i}.k": kv.keys[..., since : kv.offset, :],
        f"{i}.v": kv.values[..., since : kv.offset, :],
    }
    if getattr(item, "index_keys", None) is not None:
        out[f"{i}.ik"] = item.index_keys[..., since : item.index_offset, :]
    return out


class MiniMaxM3Adapter(StageAdapter):
    model_types = ("minimax_m3_vl",)
    contract = 1
    streams_layers = True
    captures_layers = True

    def resident(self, tensor: str) -> bool:
        # Vision and the draft head never load on the helper.
        return resident_language_tensor(tensor)

    def load_first(
        self, path: str, k: int, a8_min_tokens: int | None = None, stream: Any = None
    ) -> Any:
        # The server's MiniMax MoE sanitize wrapper, so packed and unpacked
        # shared experts load as they do there.
        return load_vlm_first(
            self,
            path,
            k,
            extra_contexts=(
                lambda: importlib.import_module(
                    "omlx.engine.vlm"
                )._force_minimax_m3_moe_sanitize_on_load(Path(path)),
            ),
            before_eval=(
                (lambda _model, lm: stream.attach(lm.model.layers))
                if stream is not None
                else None
            ),
            after_eval=(
                (lambda _model, lm: minimax_a8.tag(lm, a8_min_tokens))
                if a8_min_tokens is not None
                else None
            ),
        )

    def first_layers(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> Iterator[tuple[Arrays, Arrays]]:
        run = _run_layers(
            lm.model.embed_tokens(tokens), lm.model.layers, cache, capture=capture
        )
        for i, c in enumerate(cache):
            before = c.offset
            h = next(run)
            yield {"h": h}, _cache_state(i, c, before)

    def _run_rest(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        capture: Capture | None,
    ) -> Any:
        run = _run_layers(boundary["h"], lm.model.layers[k:], cache[k:], k, capture)
        (h,) = deque(run, maxlen=1)
        return h

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i in range(k):
            item, keys = cache[i], state[f"{i}.k"]
            if not keys.shape[2]:
                continue
            item.update_and_fetch(keys, state[f"{i}.v"])
            if f"{i}.ik" in state:
                item.update_index_and_fetch(state[f"{i}.ik"])

    def prefix_state(self, cache: list, k: int) -> Arrays:
        return collect_prefix_state(cache, k, lambda i, item: _cache_state(i, item, 0))
