# SPDX-License-Identifier: Apache-2.0
"""Per-family hooks that split one prefill chunk at layer ``k``.

The helper side keeps layers ``[0, k)`` and calls :meth:`StageAdapter.run_group`
for each group of chunks. This Mac calls :meth:`StageAdapter.run_rest` with what came
back and then :meth:`StageAdapter.apply_state`. Arrays cross the link as flat
``{name: mx.array}`` dicts so the wire format stays family independent.
"""

from __future__ import annotations

import json
import logging
import re
import struct
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..utils.layer_pipeline import LayerPipeline

logger = logging.getLogger(__name__)

Arrays = dict[str, mx.array]
# Host arrays as they cross the link: (data, dtype name).
HostArrays = dict[str, tuple[np.ndarray, str]]
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def language_tensor(tensor: str) -> bool:
    """Whether a checkpoint tensor belongs to the language model, in MLX
    (``language_model.``) or Hugging Face (``model.language_model.``) layout."""
    return tensor.removeprefix("model.").startswith("language_model.")


def resident_language_tensor(tensor: str) -> bool:
    """Whether a checkpoint tensor belongs to the language model and is not an
    MTP draft-head tensor."""
    return language_tensor(tensor) and ".mtp." not in tensor


@contextmanager
def expanded_vlm_load_config():
    """Patch ``mlx_vlm.utils.load_config`` to expand per-layer quant keys."""
    import mlx_vlm.utils as vlm_utils

    from ..utils.model_loading import expand_per_layer_quant_keys

    load_config = vlm_utils.load_config

    def expanded(model_path: Any, **kwargs: Any) -> dict:
        return expand_per_layer_quant_keys(load_config(model_path, **kwargs))

    vlm_utils.load_config = expanded
    try:
        yield vlm_utils
    finally:
        vlm_utils.load_config = load_config


def raise_for_missing_parameters(missing: Sequence[str]) -> None:
    """Raise ``ValueError`` when a non-strict helper load left parameters unloaded."""
    if missing:
        raise ValueError(
            f"{len(missing)} parameters of the helper's layers are not in "
            f"the checkpoint, such as {missing[0]}"
        )


def load_vlm_first(
    adapter: StageAdapter,
    path: str,
    k: int,
    *,
    extra_contexts: Iterable[
        AbstractContextManager[Any] | Callable[[], AbstractContextManager[Any]]
    ] = (),
    before_eval: Callable[[Any, Any], Any] | None = None,
    after_eval: Callable[[Any, Any], Any] | None = None,
) -> Any:
    """Load layers ``[0, k)`` of a VLM checkpoint with pre-load patches and
    expanded quant config, keeping ``mlx_vlm`` imports lazy."""
    from ..utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(path, None, for_vlm=True)
    with ExitStack() as stack:
        vlm_utils = stack.enter_context(expanded_vlm_load_config())
        for ctx in extra_contexts:
            stack.enter_context(
                ctx if isinstance(ctx, AbstractContextManager) else ctx()
            )
        model = vlm_utils.load_model(Path(path), lazy=True, strict=False)
    lm = model.language_model
    adapter.keep_first(lm, k)
    if before_eval is not None:
        before_eval(model, lm)
    mx.eval(lm.parameters())
    if after_eval is not None:
        after_eval(model, lm)
    return lm


def collect_prefix_state(
    items: Iterable[Any],
    k: int,
    layer_state: Callable[[int, Any], Arrays],
    *,
    drop_none: bool = False,
) -> Arrays:
    """Collect and evaluate per-layer prefix state for layers ``[0, k)``."""
    state: Arrays = {}
    for i, item in enumerate(islice(items, k)):
        held = layer_state(i, item)
        if drop_none:
            state.update({n: v for n, v in held.items() if v is not None})
        else:
            state.update(held)
    mx.eval(list(state.values()))
    return state


def capture_mtp_prompt_priming(
    lm: Any,
    tokens: mx.array,
    hidden: Any,
    cache: list,
    *,
    ignore_errors: bool = False,
) -> None:
    """Forward a chunk's output to Lightning MTP prompt priming."""
    if hidden is None:
        return
    from ..patches.mlx_lm_mtp import prompt_priming

    if not ignore_errors:
        prompt_priming.maybe_capture(lm, tokens, hidden, cache)
        return
    try:
        prompt_priming.maybe_capture(lm, tokens, hidden, cache)
    except Exception:
        # As in a local prefill: the head then starts unprimed.
        logger.debug("MTP prompt-priming capture failed", exc_info=True)


def _header(file: Path) -> dict[str, Any]:
    with open(file, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header: dict[str, Any] = json.loads(f.read(length))
        return header


def in_mlx_format(model_path: str | Path) -> bool:
    """Whether the checkpoint's files say they hold arrays as MLX saved them.

    It parses the files itself: loading a model replaces ``safetensors.safe_open``
    for a while, and this runs on another thread at the same time.
    """
    files = Path(model_path).expanduser().glob("*.safetensors")
    headers = (_header(file).get("__metadata__") or {} for file in files)
    return any(header.get("format") == "mlx" for header in headers)


def _tensors(model_path: Path) -> dict[str, tuple[str, int]]:
    """File and bytes of each tensor, from the safetensors headers only."""
    index = model_path / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    tensors: dict[str, tuple[str, int]] = {}
    for name in files:
        for key, spec in _header(model_path / name).items():
            if key != "__metadata__":
                start, end = spec["data_offsets"]
                tensors[key] = (name, end - start)
    return tensors


def layer_tensors(adapter: Any, names: Iterable[str]) -> dict[int, dict[str, str]]:
    """Of the checkpoint tensors ``names``, those the helper loads, by layer
    and by name inside it."""
    layers: dict[int, dict[str, str]] = {}
    for tensor in names:
        match = _LAYER.search(tensor)
        if match and adapter.resident(tensor):
            layers.setdefault(int(match.group(1)), {})[tensor[match.end() :]] = tensor
    return layers


@dataclass
class Capture:
    """Layer outputs a block drafter reads, from chunk row ``start`` on.

    The stage that runs a listed layer stores its output in ``out``, in the
    form the family's local prefill hands the drafter.
    """

    layers: list[int]
    start: int
    out: Arrays = field(default_factory=dict)

    def take(self, layer: int, value: mx.array) -> None:
        if layer in self.layers:
            self.out[layer] = value[:, self.start :]


class StageAdapter:
    """Split a model family's prefill forward between two Macs."""

    model_types: tuple[str, ...] = ()
    # Version of what crosses the link for this family: names, dtypes, shapes
    # and meaning of the boundary, state, prefix and host-fed arrays. A helper
    # built from other code connects only when its version is equal. Raise it
    # with any change to those arrays and record the contract fixture again.
    contract = 1
    # Whether run_first/run_rest fill a Capture (block drafters need it).
    captures_layers = False
    streams_layers = False

    def language_model(self, model: Any) -> Any:
        """The module that owns ``layers`` (the scheduler holds an adapter)."""
        return getattr(model, "_language_model", None) or getattr(
            model, "language_model", model
        )

    def serves(self, engine_type: str | None, model_path: str | Path | None) -> bool:
        """Whether a model of this family gets a helper, given the engine
        that serves it and its checkpoint folder."""
        return True

    def layer_count(self, lm: Any) -> int:
        return len(lm.model.layers)

    def split_limit(self, n_layers: int) -> int:
        """Largest ``k`` this family supports; the helper holds ``[0, k)``."""
        return n_layers - 1

    def keep_first(self, lm: Any, k: int) -> None:
        """Drop layers ``[k, n)`` before the helper loads weights."""
        lm.model.layers = lm.model.layers[:k]

    @contextmanager
    def use_first(self, lm: Any, k: int):
        """Helper: run only the first ``k`` of the layers it holds."""
        layers = lm.model.layers
        lm.model.layers = layers[:k]
        try:
            yield
        finally:
            lm.model.layers = layers

    def prefetch(
        self, lm: Any, cache: list, current: Any, following: Any, start: int = 0
    ) -> None:
        """Start reading what the *following* chunk looks up while *current*
        runs on layers from *start*. An empty *current* starts a prompt."""

    def layer_work(self, lm: Any) -> list[float]:
        """Relative prefill cost of each layer, used to balance the split."""
        return [1.0] * self.layer_count(lm)

    def resident(self, tensor: str) -> bool:
        """Whether the helper loads this tensor (into GPU memory)."""
        return True

    def needed_outside_layers(self, tensor: str) -> bool:
        """Non-layer tensors the helper loads; all of them unless excluded."""
        return True

    def memory_plan(self, model_path: str | Path) -> tuple[int, list[int]]:
        """(bytes outside the layers, bytes per layer) the helper holds."""
        shared, per_layer = 0, {}
        for tensor, (_, size) in _tensors(Path(model_path).expanduser()).items():
            if not self.resident(tensor):
                continue
            match = _LAYER.search(tensor)
            if match:
                layer = int(match.group(1))
                per_layer[layer] = per_layer.get(layer, 0) + size
            elif self.needed_outside_layers(tensor):
                shared += size
        count = max(per_layer) + 1 if per_layer else 0
        return shared, [per_layer.get(i, 0) for i in range(count)]

    def weight_files(self, model_path: str | Path, k: int) -> set[str]:
        """Weight files a helper holding layers ``[0, k)`` reads."""
        files = set()
        for tensor, (name, _) in _tensors(Path(model_path).expanduser()).items():
            if not self.resident(tensor):
                continue
            match = _LAYER.search(tensor)
            if int(match.group(1)) < k if match else self.needed_outside_layers(tensor):
                files.add(name)
        return files

    def load_first(
        self, path: str, k: int, a8_min_tokens: int | None = None, stream: Any = None
    ) -> Any:
        """Helper: load layers ``[0, k)`` of a checkpoint; returns the module
        ``run_first`` takes. ``a8_min_tokens`` is the host model's A8 prefill
        setting (None when off); families without A8 ignore it. Families with
        ``streams_layers`` hand their layers to ``stream``, a LayerStream."""
        raise NotImplementedError

    def job_feed(
        self, lm: Any, cache: list | None, tokens: np.ndarray, grid: list[int], k: int
    ) -> Callable[[int], HostArrays] | None:
        """This Mac: per-chunk inputs it reads for the helper's layers.

        The returned callable runs on a background thread, once per chunk in
        order, and must not use the GPU. None when the helper needs nothing.
        """
        return None

    def run_first(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> tuple[Arrays, Arrays]:
        """Helper: run ``[0, k)`` on one chunk with its ``job_feed`` inputs.

        Returns the tensors that cross the cut and the chunk's cache state
        for layers ``[0, k)``, both evaluated, and fills ``capture``.
        ``inputs`` is None only while warming the kernels.
        """
        return self.run_group(lm, cache, [(tokens, next_tokens, inputs, capture)])[0]

    def run_group(
        self, lm: Any, cache: list, chunks: list, stopped: Callable = lambda: False
    ) -> list[tuple[Arrays, Arrays]]:
        """Helper: run consecutive chunks, each layer on all of them before the
        next layer, so a layer on disk is read once.

        ``chunks`` holds what :meth:`run_first` takes after ``cache``. Returns
        what it returns for each chunk, incomplete once ``stopped`` is true.
        """
        if not self.streams_layers:
            return [self.run_first(lm, cache, *chunk) for chunk in chunks]
        runs = [self.first_layers(lm, cache, *chunk) for chunk in chunks]
        boundaries: list[Arrays] = [{} for _ in runs]
        states: list[Arrays] = [{} for _ in runs]
        pipeline = LayerPipeline() if len(runs) > 1 else None
        for n, run in cycle(enumerate(runs)):
            step = next(run, None)
            if step is None or stopped():
                break
            boundaries[n], rows = step
            if pipeline is not None:
                # mlx: a slice keeps the whole cache buffer it was cut from.
                rows = {name: mx.contiguous(value) for name, value in rows.items()}
                pipeline.push(*boundaries[n].values(), *rows.values())
            states[n].update(rows)
        captured = [capture.out for *_, capture in chunks if capture is not None]
        mx.eval(boundaries, states, captured)
        return list(zip(boundaries, states))

    def first_layers(
        self, lm: Any, cache: list, *chunk: Any
    ) -> Iterator[tuple[Arrays, Arrays]]:
        """Helper: :meth:`run_first` in steps, for ``streams_layers`` families.

        Yields where another chunk may run the layers this one has passed: the
        tensors that would cross a cut there and the chunk's cache state for the
        layers since the last yield.
        """
        raise NotImplementedError

    def run_rest(
        self,
        prefill: Callable[..., Any],
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        state: Arrays,
        capture: Capture | None = None,
        **kwargs: Any,
    ) -> Any:
        """This Mac: run ``[k, n)`` on the chunk the helper sent."""
        return self._run_rest(lm, cache, tokens, k, boundary, capture)

    def _run_rest(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        capture: Capture | None,
    ) -> Any:
        raise NotImplementedError

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        """This Mac: bring layers ``[0, k)`` to the end of the chunk."""
        raise NotImplementedError

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        """This Mac: after ``apply_state``, with what ``run_rest`` returned."""

    def prefix_state(self, cache: list, k: int) -> Arrays:
        """This Mac: full state of layers ``[0, k)`` for a cached prefix."""
        raise NotImplementedError

    def load_prefix(self, cache: list, state: Arrays) -> None:
        """Helper: start from the prefix this Mac restored."""
        self.apply_state(cache, len(cache), state)
