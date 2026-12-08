# SPDX-License-Identifier: Apache-2.0
"""Monkey-patch for Blaizzy/mlx-lm#15 — DeepSeek-V4-Flash native MTP.

PR 15 is currently DRAFT. The shape mirrors PR 990 (Qwen3.5/3.6) but the
MTP head architecture is heavier: each ``MTPBlock`` wraps a full
``DeepseekV4Block`` plus per-block ``HyperHead`` and projection layers
(``e_proj``, ``h_proj``, ``enorm``, ``hnorm``, ``norm``).

oMLX already injects the DeepSeek-V4 base model itself via
``omlx/patches/deepseek_v4/`` (which lands the model class into
``sys.modules['mlx_lm.models.deepseek_v4']``); this patch sits on top and
adds the MTP head + ``mtp_forward`` / ``make_mtp_cache``. Apply order:
caller (``patches/mlx_lm_mtp/__init__.py``) runs ``apply()`` after the
base DeepSeek-V4 patch has registered the module.

The DeepSeek-V4 backbone has 4D hidden states (``B, S, hc_mult, hidden``)
because of the Hyper-head broadcasting. Both the patched ``__call__``
(with ``return_hidden=True``) and ``mtp_forward`` accept / produce 4D
tensors; the ``BatchGenerator`` MTP dispatch handles the dimension
difference via a small adapter (see ``batch_generator._slice_hidden``).
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict

from . import deepseek_v4_dspark, prompt_priming
from ._model_patch import (
    mtp_clamp_accept,
    mtp_partial_rollback,
    wrap_args_from_dict,
)

logger = logging.getLogger(__name__)


def _is_our_method(cls: Any, attr: str, marker: str) -> bool:
    """True iff ``cls.<attr>`` carries our marker. Mirror of the helper
    in qwen35_model — used for self-healing idempotency so a dflash
    overwrite of ``__call__`` in between two Native-MTP loads doesn't
    leave the class stuck on dflash's signature (issue #1388)."""
    existing = cls.__dict__.get(attr)
    return getattr(existing, marker, False)


def apply() -> bool:
    """Apply PR 15 model-side patches when the DeepSeek-V4 base patch is active.

    Self-healing: re-runs sub-patches when class state has drifted (see
    qwen35_model.apply for the same pattern).
    """
    dsv4 = sys.modules.get("mlx_lm.models.deepseek_v4")
    if dsv4 is None or not hasattr(dsv4, "Model"):
        # Base DeepSeek-V4 patch hasn't registered the module yet. This
        # branch only hits when MTP is enabled on a non-DeepSeek model —
        # log and skip cleanly.
        logger.debug(
            "DeepSeek-V4 module not registered; skipping MTP patch (this is "
            "expected for non-DeepSeek models)"
        )
        return False

    _patch_model_args(dsv4)
    _register_mtp_block(dsv4)
    deepseek_v4_dspark.register(dsv4)
    _patch_deepseek_v4_model_call(dsv4)
    _patch_model(dsv4)

    if not hasattr(dsv4.Model, "_omlx_mtp_patched"):
        dsv4.Model._omlx_mtp_patched = "patch"
        logger.info("DeepSeek-V4 MTP model patch applied (PR 15)")
    return True


# ---------------------------------------------------------------------------
# ModelArgs — extend compress_ratios to cover MTP layers.
# ---------------------------------------------------------------------------


def _patch_model_args(dsv4: Any) -> None:
    """Wrap ``ModelArgs.from_dict`` so MTP layers get a default compress_ratio."""
    def _extend_ratios(args, params):
        n_main = int(getattr(args, "num_hidden_layers", 0) or 0)
        is_dspark = deepseek_v4_dspark.is_dspark_config(args)
        n_mtp = (
            deepseek_v4_dspark.stage_count(args)
            if is_dspark
            else int(getattr(args, "num_nextn_predict_layers", 0) or 0)
        )
        if n_mtp > 0 and hasattr(args, "compress_ratios"):
            source_ratios = list(params.get("compress_ratios") or ())
            ratios = list(args.compress_ratios)
            if is_dspark and len(source_ratios) >= n_main + n_mtp:
                ratios = source_ratios[: n_main + n_mtp]
            if len(ratios) < n_main + n_mtp:
                ratios = ratios + [0] * (n_main + n_mtp - len(ratios))
            args.compress_ratios = ratios

    wrap_args_from_dict(dsv4.ModelArgs, _extend_ratios, attr_name=None)


# ---------------------------------------------------------------------------
# MTPBlock — register on the module.
# ---------------------------------------------------------------------------


def _register_mtp_block(dsv4: Any) -> None:
    """Define ``MTPBlock`` and attach it to the module."""
    if hasattr(dsv4, "MTPBlock"):
        return

    import mlx.core as mx
    import mlx.nn as nn

    DeepseekV4Block = dsv4.DeepseekV4Block
    HyperHead = dsv4.HyperHead

    class MTPBlock(nn.Module):
        """One MTP layer in DeepSeek-V4's stack.

        Fuses the previous-layer hidden ``h`` (4D, broadcast to
        ``hc_mult`` Hyper-head copies) with the embedding of the
        next-position token ``input_ids``, then runs a full
        ``DeepseekV4Block`` over the result. The block's own
        ``hc_head`` collapses Hyper-head copies back to ``hidden_size``
        before the shared lm_head produces logits.
        """

        def __init__(self, config, layer_idx: int):
            super().__init__()
            dim = config.hidden_size
            self.block = DeepseekV4Block(config, layer_idx)
            self.e_proj = nn.Linear(dim, dim, bias=False)
            self.h_proj = nn.Linear(dim, dim, bias=False)
            self.enorm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.hnorm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.norm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.hc_head = HyperHead(config)

        def __call__(
            self,
            h,
            embed_tokens,
            input_ids,
            mask,
            cache,
        ):
            e = embed_tokens(input_ids)
            e = self.enorm(e)
            h_norm = self.hnorm(h)
            x = self.e_proj(e)[:, :, None, :] + self.h_proj(h_norm)
            x = mx.contiguous(x)
            # MTP masks are created by the patched model from this cache/window.
            x = self.block(x, mask, cache, input_ids, _standard_mask=True)
            return x

    dsv4.MTPBlock = MTPBlock


# ---------------------------------------------------------------------------
# DeepseekV4Model — return_raw_hidden support.
# ---------------------------------------------------------------------------


def _patch_deepseek_v4_model_call(dsv4: Any) -> None:
    """Replace ``DeepseekV4Model.__call__`` to optionally return the raw 4D hidden."""
    cls = dsv4.DeepseekV4Model
    if _is_our_method(cls, "__call__", "_omlx_mtp_call_marker"):
        return

    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    CacheList = dsv4.CacheList
    _materialize_cache_arrays = dsv4._materialize_cache_arrays

    def __call__(
        self,
        inputs,
        cache=None,
        return_raw_hidden: bool = False,
        return_dspark_hidden: bool = False,
    ):
        h = self.embed_tokens(inputs)
        h = mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2]),
        )
        h = mx.contiguous(h)

        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size

        if cache is None:
            cache = [None] * len(self.pipeline_layers)

        first_cache = cache[0]
        mask_cache = (
            first_cache[0] if isinstance(first_cache, CacheList) else first_cache
        )
        mask = create_attention_mask(
            h[:, :, 0, :],
            mask_cache,
            window_size=self.args.sliding_window,
            return_array=True,
        )

        if pipeline_rank < pipeline_size - 1:
            h = mx.distributed.recv_like(h, (pipeline_rank + 1))

        target_ids = tuple(getattr(self.args, "dspark_target_layer_ids", ()) or ())
        target_id_set = set(target_ids)
        dspark_hidden = {}
        for layer_idx, (layer, layer_cache) in enumerate(
            zip(self.pipeline_layers, cache)
        ):
            h = layer(h, mask, layer_cache, inputs, _standard_mask=True)
            if return_dspark_hidden and layer_idx in target_id_set:
                dspark_hidden[layer_idx] = h.mean(axis=2)

        _materialize_cache_arrays(cache)

        if pipeline_rank != 0:
            h = mx.distributed.send(h, (pipeline_rank - 1) % pipeline_size)
            cache_item = cache[-1]
            if isinstance(cache_item, CacheList):
                cache_item = cache_item[0]
            if cache_item is not None:
                cache_item.keys = mx.depends(cache_item.keys, h)

        if pipeline_size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]

        out = self.norm(self.hc_head(h))
        if return_dspark_hidden:
            if len(dspark_hidden) != len(target_ids):
                raise RuntimeError(
                    "DeepSeek DSpark target tap mismatch: "
                    f"captured={len(dspark_hidden)}, expected={len(target_ids)}"
                )
            return out, mx.concatenate(
                [dspark_hidden[layer_idx] for layer_idx in target_ids],
                axis=-1,
            )
        if return_raw_hidden:
            return out, h
        return out

    __call__._omlx_mtp_call_marker = True
    cls.__call__ = __call__


# ---------------------------------------------------------------------------
# Model — wrap __init__, replace __call__, add mtp_forward / make_mtp_cache,
# replace sanitize with the PR 15 body that handles MTP weight remapping.
# ---------------------------------------------------------------------------


def _patch_model(dsv4: Any) -> None:
    cls = dsv4.Model
    init_wrapped = getattr(cls, "_omlx_mtp_init_wrapped", False)
    call_owned = _is_our_method(cls, "__call__", "_omlx_mtp_call_marker")
    if init_wrapped and call_owned:
        return

    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    # oMLX's DeepSeek-V4 fork uses a ``CacheList`` of (RotatingKVCache,
    # PoolingCache, [PoolingCache]) instead of upstream's
    # ``DeepseekV4Cache`` wrapper. The make_mtp_cache + mtp_forward bodies
    # below use the oMLX-side cache layout to stay compatible with the
    # already-patched DeepseekV4Model.__call__ above.
    CacheList = dsv4.CacheList
    PoolingCache = dsv4.PoolingCache
    RotatingKVCache = dsv4.RotatingKVCache
    SparseCompressedAttention = getattr(dsv4, "SparseCompressedAttention", None)
    materialize_cache_arrays = dsv4._materialize_cache_arrays

    original_init = cls.__init__

    def __init__(self, config):
        original_init(self, config)
        is_dspark = deepseek_v4_dspark.is_dspark_config(config)
        n_mtp = (
            deepseek_v4_dspark.stage_count(config)
            if is_dspark
            else int(getattr(config, "num_nextn_predict_layers", 0) or 0)
        )
        # See qwen35_model._patch_model: gated on the MTP active-flag so
        # mtp_enabled=False produces a model indistinguishable from stock.
        from . import is_mtp_active

        mtp_decode_enabled = bool(n_mtp > 0 and is_mtp_active())
        self._omlx_mtp_decode_enabled = mtp_decode_enabled
        self._omlx_dspark_decode_enabled = bool(mtp_decode_enabled and is_dspark)
        if mtp_decode_enabled:
            n_main = config.num_hidden_layers
            if is_dspark:
                self.mtp = [
                    dsv4.DSparkBlock(config, n_main + i, i, n_mtp) for i in range(n_mtp)
                ]
            else:
                self.mtp = [dsv4.MTPBlock(config, n_main + i) for i in range(n_mtp)]
            # Depth-k chained drafting is available: mtp_forward supports
            # return_hidden below, backbone rollback goes through
            # mtp_partial_rollback, and the head cache is a RotatingKVCache
            # (not exactly trimmable once rotated) so the chain runs its
            # speculative head steps on a per-cycle clone.
            from . import get_mtp_depth, is_mtp_depth_fixed

            self._omlx_mtp_chain = True
            depth = get_mtp_depth()
            if is_dspark:
                depth = min(depth, int(config.dspark_block_size))
                self._omlx_mtp_head_clone = False
                # DSpark context caches are singleton and committed-only. The
                # existing row-wise extract/merge path does not model them.
                self._omlx_mtp_rowwise_unsupported = True
                logger.info(
                    "DeepSeek speculative backend selected: embedded DSpark "
                    "(%d stages, draft width %d)",
                    n_mtp,
                    depth,
                )
            else:
                self._omlx_mtp_head_clone = True
            self._omlx_mtp_depth = depth
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    def __call__(
        self,
        inputs,
        cache=None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
        skip_lm_head: bool = False,
    ):
        # ``n_confirmed`` is part of the patched-backbone interface:
        # batch_generator._call_backbone passes n_confirmed=1 during MTP
        # verify cycles. DeepSeek-V4 keeps all decode state in cache objects
        # and rolls back via cache.trim in _restore_or_trim_caches.
        if return_hidden and not skip_lm_head:
            if getattr(self, "_omlx_dspark_decode_enabled", False):
                h, h_aux = self.model(inputs, cache, return_dspark_hidden=True)
                return self.lm_head(h), h_aux
            h, h_raw = self.model(inputs, cache, return_raw_hidden=True)
            return self.lm_head(h), h_raw
        if (
            getattr(self, "_omlx_dspark_decode_enabled", False)
            and not n_confirmed
            and cache is not None
        ):
            h, h_aux = self.model(inputs, cache, return_dspark_hidden=True)
            try:
                deepseek_v4_dspark.capture_prompt(self, inputs, h_aux, cache)
            except Exception:
                logger.debug("DeepSeek DSpark prompt capture failed", exc_info=True)
        elif not n_confirmed and prompt_priming.capture_eligible(self, cache):
            # Prompt-priming capture needs the raw 4D Hyper-stream activation.
            h, h_raw = self.model(inputs, cache, return_raw_hidden=True)
            try:
                prompt_priming.maybe_capture(self, inputs, h_raw, cache)
            except Exception:
                logger.debug("MTP prompt-priming capture failed", exc_info=True)
        else:
            h = self.model(inputs, cache)
        return None if skip_lm_head else self.lm_head(h)

    def make_mtp_cache(self):
        """Build per-MTP-block caches. Mirrors ``Model.make_cache`` but for the
        MTP stack. PR 15's MTP layers default to ``compress_ratio=0`` so the
        common case is a plain RotatingKVCache, but we honor the same
        SparseCompressedAttention / CacheList layout as the backbone for any
        config that ever assigns a non-zero compress_ratio to MTP layers.
        """
        if not hasattr(self, "mtp"):
            return None
        if getattr(self, "_omlx_dspark_decode_enabled", False):
            return [dsv4.DSparkContextCache(self.args.sliding_window) for _ in self.mtp]
        caches = []
        sw = self.args.sliding_window
        for mtp_block in self.mtp:
            attn = mtp_block.block.attn
            ratio = getattr(attn, "compress_ratio", 0)
            if ratio == 0:
                caches.append(RotatingKVCache(max_size=sw))
            elif SparseCompressedAttention is not None and isinstance(
                attn, SparseCompressedAttention
            ):
                caches.append(
                    CacheList(
                        RotatingKVCache(max_size=sw),
                        PoolingCache(ratio),
                        PoolingCache(ratio),
                    )
                )
            else:
                caches.append(
                    CacheList(
                        RotatingKVCache(max_size=sw),
                        PoolingCache(ratio),
                    )
                )
        return caches

    def dspark_append_context(
        self,
        main_hidden,
        cache,
        *,
        start_offset=None,
    ):
        """Project target taps once and append committed K/V to every stage."""
        if not getattr(self, "_omlx_dspark_decode_enabled", False):
            raise RuntimeError("DSpark context requested on a Lightning MTP model")
        first = self.mtp[0]
        main_x = first.main_norm(first.main_proj(main_hidden))
        for stage, stage_cache in zip(self.mtp, cache):
            stage.attn.append_context(
                main_x,
                stage_cache,
                start_offset=start_offset,
            )
        return main_x

    def dspark_forward(
        self,
        main_hidden,
        anchor_ids,
        cache=None,
        *,
        draft_length=None,
    ):
        """Run one parallel DSpark proposal block.

        ``main_hidden`` contains concatenated target taps for newly committed
        target inputs. ``anchor_ids`` is the newest target-confirmed token;
        remaining query positions use the checkpoint's noise token.
        """
        if not getattr(self, "_omlx_dspark_decode_enabled", False):
            raise RuntimeError("DSpark forward requested on a Lightning MTP model")
        if cache is None:
            cache = self.make_mtp_cache()
        self.dspark_append_context(main_hidden, cache)

        width = int(draft_length or self._omlx_mtp_depth)
        max_width = int(self.args.dspark_block_size)
        width = max(1, min(width, max_width))
        anchor_ids = anchor_ids.reshape(anchor_ids.shape[0], -1)[:, -1:]
        draft_ids = mx.full(
            (anchor_ids.shape[0], width),
            int(self.args.dspark_noise_token_id),
            dtype=anchor_ids.dtype,
        )
        draft_ids = mx.concatenate([anchor_ids, draft_ids[:, 1:]], axis=1)

        hidden = self.model.embed_tokens(draft_ids)
        hidden = mx.broadcast_to(
            hidden[:, :, None, :],
            (
                hidden.shape[0],
                hidden.shape[1],
                self.args.hc_mult,
                hidden.shape[-1],
            ),
        )
        hidden = mx.contiguous(hidden)
        for stage_idx, (stage, stage_cache) in enumerate(zip(self.mtp, cache)):
            hidden = stage(
                hidden,
                draft_ids,
                stage_cache,
                output_width=width if stage_idx + 1 == len(self.mtp) else None,
            )

        final = self.mtp[-1]
        head_hidden = final.hc_head(hidden)
        from omlx.patches.deepseek_v4.verify_qmv import dspark_head_gemv

        logits = dspark_head_gemv(self.lm_head, final.norm(head_hidden))
        return logits[:, :width], head_hidden[:, :width]

    def dspark_markov(self, token_ids):
        """Return DSpark's previous-token logit bias and rank-R embedding."""
        head = self.mtp[-1].markov_head
        embedding = head.markov_w1(token_ids)
        from omlx.patches.deepseek_v4.verify_qmv import dspark_head_gemv

        return dspark_head_gemv(head.markov_w2, embedding), embedding

    def dspark_calibration_forward(self, target_hiddens, input_ids):
        """Exercise all DSpark linears for oQe imatrix collection."""
        if not getattr(self, "_omlx_dspark_decode_enabled", False):
            return None
        width = min(int(self.args.dspark_block_size), max(1, input_ids.shape[1] - 1))
        context = target_hiddens[:, :-1]
        anchor = input_ids[:, -1:]
        logits, _ = self.dspark_forward(
            context,
            anchor,
            self.make_mtp_cache(),
            draft_length=width,
        )
        mx.eval(logits)
        return logits

    def mtp_take_primed(self, cache, main_token):
        if not getattr(self, "_omlx_dspark_decode_enabled", False):
            return None
        return deepseek_v4_dspark.take_primed(self, cache, main_token)

    def mtp_forward(
        self,
        h,
        input_ids,
        cache=None,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        """Run the chained MTP blocks + final hc_head/norm/lm_head on a 4D hidden.

        Mirrors PR 15: each MTP block fuses ``h`` with the embedded
        ``input_ids`` through its ``e_proj``/``h_proj`` projection and
        passes the result through a ``DeepseekV4Block``. The last block's
        ``hc_head`` collapses the Hyper-head dimension before ``norm`` and
        the shared ``lm_head`` produce logits.

        ``return_hidden`` additionally returns the last block's raw 4D
        output — the chain feeds it back as the next draft step's ``h``
        (the same contract the block sees when consuming trunk hidden).
        ``logits_keep`` limits the hc_head/norm/lm_head tail to the last N
        positions (0 = all); the chain's history+draft fold only needs the
        final position and the vocab is large enough that it matters.
        """
        if getattr(self, "_omlx_dspark_decode_enabled", False):
            logits, hidden = self.dspark_forward(
                h,
                input_ids,
                cache,
                draft_length=input_ids.shape[1],
            )
            if logits_keep and logits.shape[1] > logits_keep:
                logits = logits[:, -logits_keep:]
                hidden = hidden[:, -logits_keep:]
            if return_hidden:
                return logits, hidden
            return logits

        if cache is None:
            cache = [None] * len(self.mtp)

        first_cache = cache[0]
        mask_cache = (
            first_cache[0] if isinstance(first_cache, CacheList) else first_cache
        )
        mask_input = h[:, :, 0, :] if h.ndim == 4 else h
        mask = create_attention_mask(
            mask_input,
            mask_cache,
            window_size=self.args.sliding_window,
            return_array=True,
        )

        last_block = None
        for mtp_block, layer_cache in zip(self.mtp, cache):
            h = mtp_block(h, self.model.embed_tokens, input_ids, mask, layer_cache)
            last_block = mtp_block

        materialize_cache_arrays(cache)

        logits_source = h
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:]
        out = last_block.hc_head(logits_source)
        out = last_block.norm(out)
        logits = self.lm_head(out)
        if return_hidden:
            return logits, h
        return logits

    def _clamp_accept(self, cache, accepted: int, num_drafts: int) -> int:
        return mtp_clamp_accept(cache, accepted, num_drafts)

    def _partial_rollback(self, cache, accepted: int, num_drafts: int) -> bool:
        return mtp_partial_rollback(cache, accepted, num_drafts, "DeepSeek-V4", logger)

    def sanitize(self, weights: Dict[str, Any]) -> Dict[str, Any]:
        is_dspark = bool(getattr(self, "_omlx_dspark_decode_enabled", False))
        has_mtp = hasattr(self, "mtp")
        has_mtp_weights = any(k.startswith("mtp.") for k in weights)
        if has_mtp and not has_mtp_weights:
            try:
                del self.mtp
            except AttributeError:
                pass
            has_mtp = False
            self._omlx_mtp_decode_enabled = False
            self._omlx_dspark_decode_enabled = False
        mtp_count = (
            (
                deepseek_v4_dspark.stage_count(self.args)
                if is_dspark
                else self.args.num_nextn_predict_layers
            )
            if has_mtp
            else 0
        )
        return cls._sanitize_weights(
            weights,
            self.args,
            has_mtp=has_mtp,
            is_dspark=is_dspark,
            mtp_count=mtp_count,
        )

    if not init_wrapped:
        cls.__init__ = __init__
        cls._omlx_mtp_init_wrapped = True
    __call__._omlx_mtp_call_marker = True
    cls.__call__ = __call__
    cls.mtp_forward = mtp_forward
    cls.make_mtp_cache = make_mtp_cache
    cls.dspark_append_context = dspark_append_context
    cls.dspark_forward = dspark_forward
    cls.dspark_markov = dspark_markov
    cls.dspark_calibration_forward = dspark_calibration_forward
    cls.mtp_take_primed = mtp_take_primed
    cls.mtp_clamp_accept = _clamp_accept
    cls.mtp_partial_rollback = _partial_rollback
    cls.sanitize = sanitize
