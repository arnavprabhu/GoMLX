# SPDX-License-Identifier: Apache-2.0
"""Shared model-patch utilities for Native-MTP runtimes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any


def wrap_args_from_dict(
    args_cls: Any,
    extend_fn: Callable[[Any, dict], None] | None = None,
    *,
    marker: str = "_omlx_mtp_args_patched",
    attr_name: str | None = "num_nextn_predict_layers",
    preserve_existing: bool = False,
) -> None:
    """Wrap ``ModelArgs.from_dict`` once to surface MTP config fields."""
    if marker in args_cls.__dict__ or getattr(args_cls, marker, False):
        return

    original_from_dict = args_cls.from_dict.__func__

    def patched_from_dict(cls, params):
        args = original_from_dict(cls, params)
        if attr_name is not None and not (preserve_existing and hasattr(args, attr_name)):
            try:
                val = int((params or {}).get(attr_name, 0) or 0)
            except (AttributeError, TypeError, ValueError):
                val = 0
            setattr(args, attr_name, val)
        if extend_fn is not None:
            extend_fn(args, params or {})
        return args

    args_cls.from_dict = classmethod(patched_from_dict)
    setattr(args_cls, marker, True)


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
    skip_predicate: Callable[[Any], bool] | None = None,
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
