# SPDX-License-Identifier: Apache-2.0
"""Shared model-patch utilities for Native-MTP runtimes."""

from __future__ import annotations

import logging
import weakref
from typing import Any, Callable, Optional


def is_our_method(cls: Any, attr: str, marker: str) -> bool:
    """True iff ``cls.<attr>`` defined directly on ``cls`` carries ``marker``."""
    return bool(getattr(cls.__dict__.get(attr), marker, False))


def wrap_args_from_dict(
    args_cls: Any,
    extend_fn: Optional[Callable[[Any, dict], None]] = None,
    *,
    marker: str = "_omlx_mtp_args_patched",
    attr_name: Optional[str] = "num_nextn_predict_layers",
    preserve_existing: bool = False,
    pre_fn: Callable[[dict], None] | None = None,
) -> None:
    """Wrap ``ModelArgs.from_dict`` once to surface MTP config fields."""
    if marker in args_cls.__dict__ or getattr(args_cls, marker, False):
        return

    original_from_dict = args_cls.from_dict.__func__

    def patched_from_dict(cls, params):
        if pre_fn is not None:
            pre_fn(params if params is not None else {})
        args = original_from_dict(cls, params)
        if attr_name is not None and not (
            preserve_existing and hasattr(args, attr_name)
        ):
            try:
                val = int((params or {}).get(attr_name, 0) or 0)
            except (AttributeError, TypeError, ValueError):
                val = 0
            setattr(args, attr_name, val)
        if extend_fn is not None:
            extend_fn(args, params if params is not None else {})
        return args

    args_cls.from_dict = classmethod(patched_from_dict)
    setattr(args_cls, marker, True)


def configure_mtp_instance(
    model: Any,
    *,
    enabled: bool,
    chain: bool | None = None,
    depth: int | None = None,
    depth_fixed: bool | None = None,
    max_depth: int | None = None,
    head_clone: bool | None = None,
    batch_rollback: bool | None = None,
    marginal_ms: float | None = None,
    prime_host_target: Any = None,
    cap_log: logging.Logger | None = None,
    cap_label: str | None = None,
    cap_reason: str | None = None,
) -> int:
    """Configure per-instance Native-MTP flags and optional depth cap on ``model``."""
    decode_enabled = bool(enabled)
    model._omlx_mtp_decode_enabled = decode_enabled
    if not decode_enabled:
        return 0
    if chain is not None:
        model._omlx_mtp_chain = bool(chain)
    effective_depth = 0
    if depth is not None:
        requested_depth = int(depth)
        effective_depth = requested_depth
        if max_depth is not None:
            cap = int(max_depth)
            effective_depth = min(requested_depth, cap)
            if requested_depth > cap and cap_log is not None:
                label = cap_label or "MTP"
                if cap_reason:
                    cap_log.info(
                        "%s MTP chain depth capped at %d (requested %d): %s",
                        label,
                        cap,
                        requested_depth,
                        cap_reason,
                    )
                else:
                    cap_log.info(
                        "%s MTP chain depth capped at %d (requested %d)",
                        label,
                        cap,
                        requested_depth,
                    )
        model._omlx_mtp_depth = effective_depth
    if depth_fixed is not None:
        model._omlx_mtp_depth_fixed = bool(depth_fixed)
    if head_clone is not None:
        model._omlx_mtp_head_clone = bool(head_clone)
    if batch_rollback is not None:
        model._omlx_mtp_batch_rollback = bool(batch_rollback)
    if marginal_ms is not None:
        model._omlx_mtp_marginal_ms = float(marginal_ms)
    if prime_host_target is not None:
        prime_host_target._omlx_mtp_prime_host = weakref.ref(model)
    return effective_depth


def patch_inner_model_capture(
    cls: Any,
    *,
    predicate: Callable[[Any, tuple[Any, ...], dict[str, Any]], bool],
    capture_fn: Callable[[Any, Any, tuple[Any, ...], dict[str, Any]], None],
    log: logging.Logger,
    error_message: str = "MTP prompt-priming capture failed",
    marker: str = "_omlx_mtp_prime_capture_patched",
) -> bool:
    """Wrap ``cls.__call__`` once to dispatch prompt-priming capture."""
    if marker in cls.__dict__ or getattr(cls, marker, False):
        return False

    original_call = cls.__call__

    def patched_call(self, *args, **kwargs):
        out = original_call(self, *args, **kwargs)
        if predicate(self, args, kwargs):
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if callable(host_ref) else host_ref
            if host is not None:
                try:
                    capture_fn(host, out, args, kwargs)
                except Exception:
                    log.debug(error_message, exc_info=True)
        return out

    cls.__call__ = patched_call
    setattr(cls, marker, True)
    return True


def mtp_logits_tail(
    h: Any,
    head_fn: Callable[[Any], Any],
    *,
    logits_keep: int = 0,
    return_hidden: bool = False,
) -> Any:
    """Project the last ``logits_keep`` positions of ``h`` via ``head_fn``."""
    logits_source = h
    if logits_keep and logits_source.shape[1] > logits_keep:
        logits_source = logits_source[:, -logits_keep:]
    logits = head_fn(logits_source)
    if return_hidden:
        return logits, h
    return logits


def run_paired_cache_mtp_blocks(
    mtp_blocks: Any,
    h: Any,
    embed_tokens: Any,
    input_ids: Any,
    mask: Any,
    cache: Any,
) -> tuple[Any, Any]:
    """Run ``mtp_blocks`` sequentially with a 2-cache pair sliced per block."""
    if cache is None:
        cache = [None] * (2 * len(mtp_blocks))

    last_block = None
    for i, block in enumerate(mtp_blocks):
        pair = cache[2 * i : 2 * i + 2]
        if not pair or pair[0] is None:
            pair = None
        h = block(h, embed_tokens, input_ids, mask, pair)
        last_block = block
    return h, last_block


def cache_can_trim(c: Any, n: int) -> bool:
    """Non-mutating check that ``c.trim(n)`` will succeed."""
    subs = getattr(c, "caches", None)
    if isinstance(subs, (list, tuple)):
        return all(cache_can_trim(sub, n) for sub in subs)
    remainder = getattr(c, "remainder", None)
    if remainder is not None:
        rem_min = remainder if isinstance(remainder, int) else min(remainder)
        if n <= rem_min:
            return True
        can_undo = getattr(c, "_can_undo", None)
        return bool(can_undo and can_undo(n))
    is_trimmable = getattr(c, "is_trimmable", None)
    if callable(is_trimmable) and is_trimmable():
        return True
    undo = getattr(c, "_mtp_undo", None)
    if undo is not None:
        return undo[1].shape[2] >= n
    return False


def mtp_clamp_accept(
    cache: Any,
    accepted: int,
    num_drafts: int,
    *,
    skip_predicate: Optional[Callable[[Any], bool]] = None,
) -> int:
    """Return the largest ``m <= accepted`` whose rollback every layer supports."""
    for m in range(int(accepted), -1, -1):
        n = int(num_drafts) - m
        if n <= 0 or all(
            (skip_predicate is not None and skip_predicate(c)) or cache_can_trim(c, n)
            for c in cache
        ):
            return m
    return 0


def mtp_partial_rollback(
    cache: Any,
    accepted: int,
    num_drafts: int,
    label: str,
    log: logging.Logger,
    *,
    check_can_trim: bool = True,
) -> bool:
    """Trim the verify window back to ``accepted`` drafts on every layer."""
    n = num_drafts - accepted
    if n <= 0:
        return True
    if check_can_trim and not all(cache_can_trim(c, n) for c in cache):
        return False
    for c in cache:
        if c.trim(n) != n:
            log.warning("%s MTP rollback trim shortfall on %s", label, type(c).__name__)
            return False
    return True


def delegate_outer_mtp_wrapper(
    cls: Any,
    *,
    marker: str = "_omlx_mtp_call_marker",
    include_input_embeddings: bool = False,
    include_clamp: bool = False,
    include_decode_flag: bool = False,
) -> bool:
    """Install pass-through MTP methods on a VLM outer ``Model`` wrapper."""
    existing = cls.__dict__.get("__call__")
    if getattr(existing, marker, False):
        return False

    if include_input_embeddings:

        def __call__(
            self,
            inputs,
            cache=None,
            input_embeddings=None,
            return_hidden: bool = False,
            n_confirmed: int = 0,
            capture_layer_ids=None,
        ):
            return self.language_model(
                inputs,
                cache=cache,
                input_embeddings=input_embeddings,
                return_hidden=return_hidden,
                n_confirmed=n_confirmed,
                capture_layer_ids=capture_layer_ids,
            )

    else:

        def __call__(
            self,
            inputs,
            cache=None,
            return_hidden: bool = False,
            n_confirmed: int = 0,
        ):
            return self.language_model(
                inputs,
                cache,
                return_hidden=return_hidden,
                n_confirmed=n_confirmed,
            )

    def make_mtp_cache(self):
        return self.language_model.make_mtp_cache()

    def mtp_forward(
        self,
        h,
        input_ids,
        cache=None,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        return self.language_model.mtp_forward(
            h,
            input_ids,
            cache=cache,
            return_hidden=return_hidden,
            logits_keep=logits_keep,
        )

    def mtp_partial_rollback_method(self, cache, accepted: int, num_drafts: int) -> bool:
        return self.language_model.mtp_partial_rollback(cache, accepted, num_drafts)

    setattr(__call__, marker, True)
    cls.__call__ = __call__
    cls.make_mtp_cache = make_mtp_cache
    cls.mtp_forward = mtp_forward
    cls.mtp_partial_rollback = mtp_partial_rollback_method
    if include_clamp:

        def mtp_clamp_accept_method(self, cache, accepted: int, num_drafts: int) -> int:
            return self.language_model.mtp_clamp_accept(cache, accepted, num_drafts)

        cls.mtp_clamp_accept = mtp_clamp_accept_method
    if include_decode_flag:

        @property
        def _omlx_mtp_decode_enabled(self):
            return getattr(self.language_model, "_omlx_mtp_decode_enabled", False)

        cls._omlx_mtp_decode_enabled = _omlx_mtp_decode_enabled
    return True
