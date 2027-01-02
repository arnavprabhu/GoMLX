# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 (glm5_next): split at any layer.

Only the hyper-connection streams ``h`` [B, L, hc_mult, D] cross the cut. Each
layer keeps its own state: a KDA layer a conv and a recurrent state (sent whole
each chunk), a sparse layer its latent KV rows and its pooled index keys (sent
as the rows the chunk added plus the unpooled tail). Masks come from the first
cache of each kind in the stage, so both Macs build them from their own layers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import Any

import mlx.core as mx
from mlx_vlm.models.base import create_attention_mask, create_ssm_mask

from ...patches.mlx_lm_mtp import prompt_priming
from ...patches.moe_gate_up_fusion import apply_moe_gate_up_fusion
from ...utils.layer_pipeline import LayerPipeline
from ..adapter import (
    Arrays,
    Capture,
    HostArrays,
    StageAdapter,
    capture_mtp_prompt_priming,
    collect_prefix_state,
    load_vlm_first,
    resident_language_tensor,
)


def _run_layers(
    h: mx.array,
    layers: list,
    cache: list,
    first: int = 0,
    capture: Capture | None = None,
) -> Iterator[mx.array]:
    """``layers`` (global ids from ``first``) on the 4-D streams, with the
    vendored forward's masks and prefill memory policy. A drafter reads a
    layer with its streams averaged."""
    masks: dict[bool, Any] = {}
    pipeline = (
        LayerPipeline(on_evaluated=mx.clear_cache, lazy_last=True)
        if h.shape[1] >= 256
        else None
    )
    for i, (layer, c) in enumerate(zip(layers, cache), first):
        if layer.is_linear not in masks:
            masks[layer.is_linear] = (
                create_ssm_mask(h, c)
                if layer.is_linear
                else create_attention_mask(h, c[0], return_array=True)
            )
        h = layer(h, mask=masks[layer.is_linear], cache=c)
        extra = []
        if capture is not None and i in capture.layers:
            capture.take(i, h.mean(axis=2))
            extra.append(capture.out[i])
        if pipeline is not None:
            pipeline.push(h, *extra)
            if layer is layers[-1]:
                pipeline.drain()
        yield h


def _sparse_rows(item: Any) -> tuple[int, int]:
    kv, pool = item[0], item[1]
    return kv.offset, pool.offset


def _sparse_state(i: int, item: Any, since: tuple[int, int]) -> Arrays:
    """Latent KV and pooled rows added after ``since``, plus the pool tail."""
    kv, pool = item[0], item[1]
    out = {}
    if kv.keys is not None:
        out[f"{i}.kv"] = kv.keys[..., since[0] : kv.offset, :]
    if pool.pooled is not None:
        out[f"{i}.pool"] = pool.pooled[:, since[1] :]
    if pool.remainder:
        out[f"{i}.tail_kv"] = pool.buf_kv[:, : pool.remainder]
        out[f"{i}.tail_gate"] = pool.buf_gate[:, : pool.remainder]
    return out


def _append_sparse(i: int, item: Any, state: Arrays) -> None:
    kv, pool = item[0], item[1]
    keys = state.get(f"{i}.kv")
    if keys is not None and keys.shape[2]:
        # The latent cache keeps zero-width values beside its keys.
        kv.update_and_fetch(keys, keys[..., :0])
    rows = state.get(f"{i}.pool")
    if rows is not None and rows.shape[1]:
        pool.update_and_fetch(rows)
    # The unpooled tail replaces the old one, as the state setter does.
    pool.remainder = 0
    pool.buf_kv = pool.buf_gate = None
    tail = state.get(f"{i}.tail_kv")
    if tail is not None:
        pool.accumulate_windows(tail, state[f"{i}.tail_gate"], 0)
    pool._undo = None
    pool._undo_chain = False


class Glm5NextAdapter(StageAdapter):
    model_types = ("glm5_next",)
    contract = 1
    streams_layers = True
    captures_layers = True

    def resident(self, tensor: str) -> bool:
        # Vision and the Lightning MTP head never load on the helper.
        return resident_language_tensor(tensor)

    def keep_first(self, lm: Any, k: int) -> None:
        super().keep_first(lm, k)
        # The MTP head never runs here and is attached even without its files.
        if "mtp" in lm:
            del lm["mtp"]

    def load_first(
        self, path: str, k: int, a8_min_tokens: int | None = None, stream: Any = None
    ) -> Any:
        # Layers past the cut have no weights here; they are dropped before
        # anything is evaluated.
        def before_eval(_model: Any, lm: Any) -> None:
            for part in stream.attach(lm.model.layers) if stream else [lm]:
                apply_moe_gate_up_fusion(part)

        return load_vlm_first(self, path, k, before_eval=before_eval)

    def first_layers(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> Iterator[tuple[Arrays, Arrays]]:
        h = lm.model.embed_tokens(tokens)
        h = mx.contiguous(
            mx.broadcast_to(
                h[:, :, None, :], (*h.shape[:2], lm.model.hc_mult, h.shape[-1])
            )
        )
        layers = lm.model.layers
        run = _run_layers(h, layers, cache, capture=capture)
        for i, (layer, c) in enumerate(zip(layers, cache)):
            before = (0, 0) if layer.is_linear else _sparse_rows(c)
            h = next(run)
            if layer.is_linear:
                yield {"h": h}, {f"{i}.conv": c[0], f"{i}.rec": c[1]}
            else:
                yield {"h": h}, _sparse_state(i, c, before)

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
        if not prompt_priming.capture_eligible(lm, cache):
            return None
        # Lightning MTP primes its head from the normed hidden of every chunk.
        return lm.model.norm(h.mean(axis=2))

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i in range(k):
            item = cache[i]
            if hasattr(item, "caches"):
                _append_sparse(i, item, state)
            else:
                item[0], item[1] = state[f"{i}.conv"], state[f"{i}.rec"]

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        capture_mtp_prompt_priming(lm, tokens, output, cache, ignore_errors=False)

    def prefix_state(self, cache: list, k: int) -> Arrays:
        return collect_prefix_state(
            cache,
            k,
            lambda i, item: (
                _sparse_state(i, item, (0, 0))
                if hasattr(item, "caches")
                else {f"{i}.conv": item[0], f"{i}.rec": item[1]}
            ),
        )
