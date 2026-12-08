# SPDX-License-Identifier: Apache-2.0
"""Runtime MTP head attachment for the mlx-vlm GLM-5.3-Flash (glm5_next) path.

Companion to ``omlx/patches/mlx_lm_mtp`` for an mlx-vlm-hosted architecture,
in the same shape as ``qwen35_moe_vlm_runtime`` and ``gemma4_vlm_runtime``.

``zai-org/GLM-5.3-Flash`` declares ``num_nextn_predict_layers: 1`` and stores
the MTP head DeepSeek-V3 style, as one extra decoder layer at
``model.language_model.layers.<num_hidden_layers>.*`` rather than ``mtp.*``.
Its fusion tensors are ``eh_proj`` / ``enorm`` / ``hnorm`` and its output norm
is ``shared_head.norm``, matching glm_moe_dsa.

The nextn layer carries no ``hc_attn_*`` / ``hc_ffn_*`` tensors while every
regular layer does, so the MTP block is a plain pre-norm decoder layer with
additive residuals. It does not use HyperConnection and runs on the ordinary
``(B, S, D)`` hidden state, not the backbone's ``(B, S, hc_mult, D)``.

Cache families, from ``LanguageModel.make_cache``:

* linear-attention layers use ``ArraysCache(size=2)`` holding conv state and
  gated-delta recurrent state. Neither is trimmable, so a verify forward
  records each layer's block inputs and entry state in ``gdn_sink`` and
  ``rollback_speculative_cache`` replays the accepted prefix through the same
  kernel the forward ran: the fused decode/verify kernel
  (``KdaStepCapture``) or the gated-delta kernel of the reference body.
* sparse-attention layers use ``CacheList(KVCache(), PoolingCache(...))``.
  Both members trim, the pooling half through the cross-boundary undo log in
  ``deepseek_v4/cache_extras.py``, so rollback only trims them.

Apply this before ``mlx_vlm.utils.load`` so the patched ``__init__`` runs.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..mlx_lm_mtp import prompt_priming
from .glm5_next_batch_rollback import rollback_rows

from ..mlx_lm_mtp._model_patch import cache_can_trim, mtp_clamp_accept as _shared_clamp_accept
from ._qwen35_vlm_shared import patch_vlm_model_adapter as _patch_vlm_model_adapter

logger = logging.getLogger(__name__)

_APPLIED = False

# A depth-k chain verifies k+1 rows and PoolingCache only stashes an undo
# log for updates of 8 rows or fewer.
_MAX_CHAIN_DEPTH = 7

# Source-side prefixes for the nextn MTP layer. glm5_next checkpoints use the
# VLM-nested form; the other two are accepted so a text-only re-export or a
# hand-rebased checkpoint still binds.
_NEXTN_PREFIXES = (
    "model.language_model.layers.{i}.",
    "language_model.model.layers.{i}.",
    "model.layers.{i}.",
)

# layers.45.<suffix> -> mtp.<n>.<renamed>. Anything not listed lands under
# ``block.`` (the decoder layer itself).
_MTP_FUSION_KEYS = {
    "eh_proj.weight": "eh_proj.weight",
    "eh_proj.scales": "eh_proj.scales",
    "eh_proj.biases": "eh_proj.biases",
    "enorm.weight": "enorm.weight",
    "hnorm.weight": "hnorm.weight",
    "shared_head.norm.weight": "norm.weight",
}

# Dropped outright: the MTP head reuses the trunk's embedding and lm_head.
_MTP_DROP_PREFIXES = ("shared_head.head.", "embed_tokens.")


def apply() -> bool:
    """Apply the glm5_next runtime MTP patches. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return True

    try:
        from omlx.patches.mlx_vlm_glm5_next_compat import (
            apply_mlx_vlm_glm5_next_compat_patch,
        )

        # Registers mlx_vlm.models.glm5_next from oMLX's vendor tree and,
        # importantly, installs oMLX's PoolingCache into mlx_lm.models.cache.
        apply_mlx_vlm_glm5_next_compat_patch()
        from mlx_vlm.models.glm5_next import config as g5_config
        from mlx_vlm.models.glm5_next import language as g5_lang
    except Exception as e:  # noqa: BLE001
        logger.debug(f"mlx_vlm.glm5_next not importable for MTP runtime: {e}")
        return False

    try:
        from ..mlx_lm_mtp import cache_rollback

        # PoolingCache's undo log reads cache_rollback's armed flag.
        cache_rollback.apply()
    except Exception:  # noqa: BLE001
        logger.debug("cache_rollback.apply() failed", exc_info=True)

    _patch_text_config(g5_config)
    _register_mtp_classes(g5_lang)
    _patch_linear_attention(g5_lang)
    _patch_decoder_layer(g5_lang)
    _patch_model_call(g5_lang)
    _patch_language_model(g5_lang)
    _patch_vlm_model_adapter()

    _APPLIED = True
    logger.info("mlx-vlm GLM-5.3 (glm5_next) runtime MTP patch applied")
    return True


# ---------------------------------------------------------------------------
# TextConfig: keep num_nextn_predict_layers through from_dict.
# ---------------------------------------------------------------------------


def _patch_text_config(g5_config: Any) -> None:
    """``BaseModelConfig.from_dict`` drops keys that aren't declared fields.

    ``num_nextn_predict_layers`` IS declared on glm5_next's TextConfig
    (config.py:63, default 0), so unlike the Qwen3.5 case this is only a
    belt-and-braces re-read for checkpoints that nest it oddly.
    """
    cls = g5_config.TextConfig
    if getattr(cls, "_omlx_mtp_from_dict_patched", False):
        return

    original_from_dict = cls.from_dict.__func__

    def patched_from_dict(cls_inner, params):
        instance = original_from_dict(cls_inner, params)
        if params:
            n = params.get("num_nextn_predict_layers")
            if n is None:
                n = (params.get("text_config") or {}).get(
                    "num_nextn_predict_layers", 0
                )
            instance.num_nextn_predict_layers = int(n or 0)
        return instance

    cls.from_dict = classmethod(patched_from_dict)
    cls._omlx_mtp_from_dict_patched = True


# ---------------------------------------------------------------------------
# MTP block classes.
# ---------------------------------------------------------------------------


def _register_mtp_classes(g5_lang: Any) -> None:
    if hasattr(g5_lang, "Glm5NextMTPBlock"):
        return

    Glm5NextSparseAttention = g5_lang.Glm5NextSparseAttention
    Glm5NextMoE = g5_lang.Glm5NextMoE
    Glm5NextMLP = g5_lang.Glm5NextMLP

    class _MTPDecoderLayer(nn.Module):
        """``Glm5NextDecoderLayer`` minus HyperConnection.

        The checkpoint's layer 45 has no ``hc_attn_*``/``hc_ffn_*`` tensors,
        so the block uses plain additive residuals and stays 3-D. Attention
        is always the sparse/indexer variant. Layer 45 ships q_a/q_b/kv_a/
        kv_b/indexer, never the linear-attention tensor set.
        """

        def __init__(self, config: Any):
            super().__init__()
            self.self_attn = Glm5NextSparseAttention(config)
            n_routed = getattr(config, "n_routed_experts", None)
            self.mlp = Glm5NextMoE(config) if n_routed else Glm5NextMLP(config)
            self.input_layernorm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        def __call__(self, x, mask=None, cache=None):
            x = x + self.self_attn(self.input_layernorm(x), mask, cache)
            return x + self.mlp(self.post_attention_layernorm(x))

    class Glm5NextMTPBlock(nn.Module):
        """enorm/hnorm fusion + one plain decoder layer + shared_head norm.

        ``norm`` holds the checkpoint's ``shared_head.norm``; ``mtp_forward``
        applies it and the shared ``lm_head`` so ``logits_keep`` can shrink
        the vocab matmul to the positions actually sampled.
        """

        def __init__(self, config: Any):
            super().__init__()
            dim = config.hidden_size
            self.enorm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.hnorm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.eh_proj = nn.Linear(2 * dim, dim, bias=False)
            self.norm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            self.block = _MTPDecoderLayer(config)

        def __call__(self, h, embed_tokens, input_ids, mask, cache):
            e = self.enorm(embed_tokens(input_ids))
            x = self.eh_proj(mx.concatenate([e, self.hnorm(h)], axis=-1))
            return self.block(x, mask, cache)

    g5_lang._MTPDecoderLayer = _MTPDecoderLayer
    g5_lang.Glm5NextMTPBlock = Glm5NextMTPBlock


# ---------------------------------------------------------------------------
# Linear attention: record verify-block inputs for rollback.
# ---------------------------------------------------------------------------


def _patch_linear_attention(g5_lang: Any) -> None:
    """Vendor ``Glm5NextLinearAttention.__call__`` natively supports ``gdn_sink``."""
    g5_lang.Glm5NextLinearAttention._omlx_mtp_capture_patched = True


def _patch_decoder_layer(g5_lang: Any) -> None:
    """Vendor ``Glm5NextDecoderLayer.__call__`` natively supports ``gdn_sink``."""
    g5_lang.Glm5NextDecoderLayer._omlx_mtp_sink_patched = True


def _patch_model_call(g5_lang: Any) -> None:
    """Vendor ``Glm5NextModel.__call__`` natively supports MTP capture & raw hidden."""
    g5_lang.Glm5NextModel._omlx_mtp_call_patched = True


# ---------------------------------------------------------------------------
# LanguageModel: attach head, return_hidden, mtp_forward, rollback, sanitize.
# ---------------------------------------------------------------------------


def _patch_language_model(g5_lang: Any) -> None:
    cls = g5_lang.LanguageModel
    if "_omlx_mtp_runtime_patched" in cls.__dict__:
        return

    from mlx_lm.models.cache import KVCache

    create_attention_mask = g5_lang.create_attention_mask

    original_init = cls.__init__
    original_sanitize = cls.sanitize

    def __init__(self, args, config=None):
        from . import is_mtp_attach_enabled
        from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed

        original_init(self, args, config)
        self._omlx_mtp_multi_request = True
        # Every speculative verify on this model, drafter blocks included,
        # fits the PoolingCache undo log.
        self._omlx_mtp_max_verify_rows = _MAX_CHAIN_DEPTH + 1

        n_mtp = int(getattr(args, "num_nextn_predict_layers", 0) or 0)
        attach_enabled = bool(is_mtp_attach_enabled())
        self._omlx_mtp_decode_enabled = bool(
            n_mtp > 0 and attach_enabled and is_mtp_active()
        )
        if n_mtp > 0 and attach_enabled:
            # A list (not a submodule attr) so weight paths are mtp.<i>.*,
            # matching how glm_moe_dsa binds its head.
            self.mtp = [g5_lang.Glm5NextMTPBlock(args) for _ in range(n_mtp)]
        if self._omlx_mtp_decode_enabled:
            self._omlx_mtp_chain = True
            # PoolingCache stashes its undo log only for updates of 8 rows or
            # fewer, and a depth-k chain verifies k+1 rows, so at the admin
            # setting's maximum of 8 the indexer pool holds no log at all and
            # a full rejection cannot be undone. Cap the chain one below it.
            requested_depth = get_mtp_depth()
            self._omlx_mtp_depth = min(_MAX_CHAIN_DEPTH, requested_depth)
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
            if requested_depth > _MAX_CHAIN_DEPTH:
                logger.info(
                    "glm5_next MTP chain depth capped at %d (requested %d): the "
                    "indexer PoolingCache cannot undo a %d-row verify block",
                    _MAX_CHAIN_DEPTH, requested_depth, requested_depth + 1,
                )
            # ``make_mtp_cache`` pairs each block with a PoolingCache, whose
            # ``offset`` is the pooled row count and not a token count. The
            # chain's ``_mtp_head_trim_to`` compares that offset against a
            # token history offset, so with head_clone False the paired
            # KVCache rewinds every cycle while the indexer pool keeps the
            # rejected draft rows; a pool trim could not undo them anyway,
            # since the undo log only ever covers one update and the chain
            # appends its drafts one token at a time. Keep the persistent
            # head cache committed-only and run the speculative steps on a
            # per-cycle clone, as DeepSeek-V4 does for its own head cache.
            self._omlx_mtp_head_clone = True
            self._omlx_mtp_batch_rollback = True
            # Same 8-of-N routing economics as GLM-5.2: each extra verify row
            # pulls a nearly disjoint expert set, so the adaptive depth
            # controller needs a high marginal-cost prior or it over-drafts.
            self._omlx_mtp_marginal_ms = 35.0

    def __call__(self, inputs=None, inputs_embeds=None, cache=None, mask=None,
                 **kwargs):
        """Backbone forward, optionally returning the raw hidden for MTP.

        Note the argument order: glm5_next is ``(inputs, inputs_embeds,
        cache, mask)``, NOT the ``(inputs, inputs_embeds, mask, cache)`` used
        by the Qwen VLM runtimes. Positional forwarding between the two is a
        silent-corruption trap.
        """
        from mlx_vlm.models.base import LanguageModelOutput

        return_hidden = kwargs.pop("return_hidden", False)
        # Post-hoc rollback: the split-at-n_confirmed contract is not used on
        # this path (see _patch_linear_attention). Accept and discard, as the
        # Qwen VLM runtime does.
        kwargs.pop("n_confirmed", None)
        # Block drafter layers, returned in the requested order.
        requested = kwargs.pop("capture_layer_ids", None)
        if inputs is None:
            inputs = kwargs.get("input_ids")

        if not return_hidden:
            drafter = getattr(self, "_omlx_drafter", None)
            scope = getattr(drafter, "scope_uids", None)
            # An ordinary decode step while a block drafter is attached keeps
            # the committed token in the drafter context.
            observe = (
                requested is None
                and scope
                and inputs is not None
                and inputs.ndim == 2
                and tuple(inputs.shape) == (len(scope), 1)
            )
            if observe:
                requested = list(drafter.target_layer_ids)
            captured = [] if requested else None
            out = self.model(
                inputs, cache=cache, inputs_embeds=inputs_embeds,
                capture_layer_ids=requested, capture_sink=captured,
            )
            if inputs_embeds is None and prompt_priming.capture_eligible(self, cache):
                prompt_priming.maybe_capture(self, inputs, out, cache)
            nlk = kwargs.get("num_logits_to_keep", 0)
            if nlk:
                out = out[:, -nlk:, :]
            if self.args.tie_word_embeddings:
                logits = self.model.embed_tokens.as_linear(out)
            else:
                logits = g5_lang.linear_forward(self.lm_head, out)
            if observe:
                drafter.observe(scope, captured)
                return LanguageModelOutput(logits=logits)
            return LanguageModelOutput(logits=logits, hidden_states=captured)

        # MTP verify forward. Returning gdn_states is what routes
        # batch_generator._call_backbone onto the mlx-vlm rollback path
        # (rollback_speculative_cache); without it the engine silently takes
        # the mlx-lm path and never rewinds the KDA recurrent state.
        gdn_sink: list = []
        hidden_sink: list = []
        captured: list = []
        out = self.model(
            inputs, cache=cache, inputs_embeds=inputs_embeds,
            gdn_sink=gdn_sink, hidden_sink=hidden_sink,
            capture_layer_ids=requested, capture_sink=captured,
        )
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        else:
            logits = g5_lang.linear_forward(self.lm_head, out)
        return LanguageModelOutput(
            logits=logits,
            hidden_states=captured + hidden_sink,
            gdn_states=gdn_sink,
            shared_kv_states={},
        )

    def rollback_speculative_cache(self, caches, gdn_states, accepted,
                                   block_size):
        """Rewind every cache after a speculative round. Ported from PR #2044.

        KDA layers hold recurrent state with no trim semantics, so the
        accepted prefix is replayed through the kernel the verify forward ran
        (the fused decode/verify kernel for a ``KdaStepCapture``, else the
        gated-delta kernel) from the stashed entry state, and their position
        is rewound through the inverse advance. A fused block kept whole
        already left its final states in the cache. Sparse layers just trim:
        oMLX's own PoolingCache carries a cross-boundary undo log, so unlike
        the upstream PR there is no need to hand-roll the indexer pool rewind
        here. Every sparse layer is checked, and every recurrent state
        rebuilt, before any layer is touched.
        """
        gated_delta_update = g5_lang.gated_delta_update
        fused_capture = g5_lang.KdaStepCapture

        if isinstance(accepted, int):
            acc = [int(accepted)]
        elif isinstance(accepted, mx.array):
            acc = [int(x) for x in accepted.reshape(-1).tolist()]
        else:
            acc = [int(x) for x in accepted]
        if len(acc) > 1:
            return rollback_rows(g5_lang, caches, gdn_states, acc, block_size)
        max_a = max(acc) if acc else 0
        n = max_a + 1
        trim = int(block_size) - n

        # Check the whole rollback before mutating anything. Trimming some
        # layers and then giving up leaves the cache at mixed lengths, and
        # the caller reports success either way, so both the missing-capture
        # case and an unrecoverable sparse layer have to be caught here.
        # Refusing raises, and the generator falls back to a standard step
        # with every cache still intact. Same contract as
        # mtp_partial_rollback on the mlx-lm path.
        n_recurrent = sum(
            1 for c in caches if c is not None and _is_recurrent(c)
        )
        if n_recurrent and len(gdn_states or ()) < n_recurrent:
            raise RuntimeError(
                f"glm5_next rollback: {len(gdn_states or ())} captured gdn "
                f"state(s) for {n_recurrent} recurrent layers"
            )
        if trim > 0:
            blocked = [
                type(c).__name__
                for c in caches
                if c is not None and not _is_recurrent(c) and not _can_trim(c, trim)
            ]
            if blocked:
                raise RuntimeError(
                    f"glm5_next rollback: {len(blocked)} sparse cache(s) cannot "
                    f"undo {trim} rejected rows (first: {blocked[0]})"
                )

        # (conv_state, recurrent_state) per recurrent layer, or None when the
        # cache already holds them.
        restored = []
        for entry in gdn_states[:n_recurrent] if n_recurrent else ():
            if isinstance(entry, fused_capture):
                if entry.width != int(block_size):
                    raise RuntimeError(
                        f"glm5_next rollback: {entry.width}-row KDA capture for a "
                        f"{block_size}-row verify block"
                    )
                restored.append(None if n == entry.width else entry.replay(n))
                continue
            # The gate mask joined the capture tuple later; older callers
            # can still hand over the 11-element form.
            (q_, k_, v_, a_, b_, A_log_, dt_bias_, init_state,
             conv_input, K, lb) = entry[:11]
            gate_mask = entry[11] if len(entry) > 11 else None
            _, state_n = gated_delta_update(
                q_[:, :n], k_[:, :n], v_[:, :n], a_[:, :n], b_[:, :n],
                A_log_, dt_bias_, state=init_state, lower_bound=lb,
                mask=gate_mask[:, :n] if gate_mask is not None else None,
            )
            restored.append((conv_input[:, n : n + K - 1], state_n))

        gdn_idx = 0
        for c in caches:
            if c is None:
                continue
            if _is_recurrent(c):
                states = restored[gdn_idx]
                gdn_idx += 1
                if states is not None:
                    c[0], c[1] = states
                # The verify forward ran cache.advance(S) over the whole
                # block. Restoring the state does not undo that, and unlike
                # the sparse caches there is no trim() here to do it. These
                # caches carry no offset: their position is lengths and
                # left_padding, which advance(N) decrements, so the inverse
                # advance is the rewind. Without it the recurrent layers sit
                # `trim` ahead of the KV layers on every partial accept.
                if trim > 0 and (
                    getattr(c, "lengths", None) is not None
                    or getattr(c, "left_padding", None) is not None
                ):
                    c.advance(-trim)
            elif trim > 0:
                trimmed = c.trim(trim)
                if trimmed != trim:
                    logger.warning(
                        "glm5_next rollback: %s trimmed %s of %s rows",
                        type(c).__name__, trimmed, trim,
                    )
        return max_a

    def mtp_clamp_accept(self, cache, accepted: int, num_drafts: int) -> int:
        return _shared_clamp_accept(
            cache,
            accepted,
            num_drafts,
            skip_predicate=lambda c: c is None or _is_recurrent(c),
        )

    def make_mtp_cache(self):
        """One ``[KVCache, PoolingCache]`` pair per MTP block.

        The head's attention is the sparse/indexer variant, so it needs the
        same cache shape ``make_cache`` builds for a sparse backbone layer:
        latent KV plus the indexer's pooling cache. A flat list (rather than
        a CacheList) keeps each cache's ``offset``/``trim`` directly visible
        to ``mtp_forward``, which re-slices pairs per block.

        Unlike glm_moe_dsa, which pairs two plain KVCaches, the second half
        here is a PoolingCache: its ``offset`` counts pooled rows, not
        tokens, so the chain's ``_mtp_head_trim_to`` cannot rewind it. That
        is why ``__init__`` sets ``_omlx_mtp_head_clone``.
        """
        if not hasattr(self, "mtp"):
            return None
        from mlx_lm.models.cache import PoolingCache

        caches = []
        for blk in self.mtp:
            caches.append(KVCache())
            caches.append(PoolingCache(blk.block.self_attn.indexer.index_kpool))
        return caches

    def mtp_forward(self, h, input_ids, cache=None, return_hidden: bool = False,
                    logits_keep: int = 0):
        """Run the MTP block(s), then shared_head norm + shared lm_head.

        ``h`` is the trunk's raw hidden for the first fold, or the head's own
        output for chained draft steps; ``hnorm`` normalises either.
        """
        if not hasattr(self, "mtp"):
            raise RuntimeError("mtp_forward called on a model with no MTP head")
        if cache is None:
            cache = [None] * (2 * len(self.mtp))

        mask = create_attention_mask(h, cache[0], return_array=True)

        last = None
        for i, blk in enumerate(self.mtp):
            pair = cache[2 * i : 2 * i + 2]
            if pair and pair[0] is None:
                pair = None
            h = blk(h, self.model.embed_tokens, input_ids, mask, pair)
            last = blk

        logits_source = h
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:]
        normed = last.norm(logits_source)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(normed)
        else:
            logits = g5_lang.linear_forward(self.lm_head, normed)
        if return_hidden:
            return logits, h
        return logits

    def sanitize(self, weights):
        """Preserve the nextn MTP layer and rebind it under ``mtp.<i>.*``.

        Stock ``glm5_next.LanguageModel.sanitize`` drops keys containing
        ``mtp.``, then calls ``DSV32Model.sanitize`` whose own MTP filter keys
        on ``parts[1] == "layers"`` and so never matches the VLM-nested
        ``model.language_model.layers.<n>.*``. Without this the head survives
        under a layer index the model does not build and strict
        ``load_weights`` rejects it.

        Lifts the nextn tensors out, rewrites them onto layer 0, runs them
        through the stock sanitize in isolation so they receive the same FP8
        dequant, expert stacking, indexer fusion and ``kv_b_proj`` absorption
        as the backbone, then rebinds them under ``mtp.<i>.*``.
        """
        n_mtp = int(getattr(self.args, "num_nextn_predict_layers", 0) or 0)
        n_main = int(getattr(self.args, "num_hidden_layers", 0) or 0)
        if n_mtp <= 0 or n_main <= 0:
            return original_sanitize(self, weights)

        # Three-way split. ``already`` is the case that only shows up on a
        # checkpoint this patch already converted: the head is stored as
        # ``mtp.*``, and stock ``glm5_next.LanguageModel.sanitize`` opens with
        #     weights = {k: v for k, v in weights.items() if "mtp." not in k}
        # so handing those tensors to it deletes the whole head and strict
        # load_weights then fails with "Missing N parameters: ...mtp.0...".
        # Raw HF checkpoints never hit this because their head is nextn-named.
        nextn, backbone, already = {}, {}, {}
        for k, v in weights.items():
            if _is_mtp_named(k):
                already[k] = v
                continue
            idx, rest = _match_nextn(k, n_main, n_mtp)
            if idx is None:
                backbone[k] = v
            elif not rest.startswith(_MTP_DROP_PREFIXES):
                nextn.setdefault(idx, {})[rest] = v

        out = original_sanitize(self, backbone)

        if already:
            # Re-merge untouched, but apply the same fp32 rule the stock pass
            # applies to the backbone so the head's router tensors match.
            for k, v in already.items():
                if (
                    (k.endswith("mlp.gate.weight")
                     or k.endswith("e_score_correction_bias"))
                    and hasattr(v, "dtype")
                    and mx.issubdtype(v.dtype, mx.floating)
                    and v.dtype != mx.float32
                ):
                    v = v.astype(mx.float32)
                out[k] = v
            logger.info(
                "glm5_next sanitize: preserved %d pre-converted mtp.* tensors",
                len(already),
            )
        if not nextn:
            logger.info("glm5_next sanitize: no nextn MTP layer in checkpoint")
            return out

        for idx, tensors in sorted(nextn.items()):
            fusion = {}
            block = {}
            for rest, v in tensors.items():
                if rest in _MTP_FUSION_KEYS:
                    fusion[_MTP_FUSION_KEYS[rest]] = v
                else:
                    block[f"model.layers.0.{rest}"] = v
            # Run the block through the stock pass as if it were layer 0.
            cooked = original_sanitize(self, block)
            for k, v in cooked.items():
                marker = ".layers.0."
                if marker not in k:
                    continue
                out[f"mtp.{idx}.block.{k.split(marker, 1)[1]}"] = v
            for k, v in fusion.items():
                out[f"mtp.{idx}.{k}"] = v

        logger.info(
            "glm5_next sanitize: bound %d nextn MTP layer(s) as mtp.*", len(nextn)
        )
        return out

    cls.__init__ = __init__
    cls.__call__ = __call__
    cls.mtp_forward = mtp_forward
    cls.make_mtp_cache = make_mtp_cache
    cls.mtp_clamp_accept = mtp_clamp_accept
    cls.rollback_speculative_cache = rollback_speculative_cache
    cls.sanitize = sanitize
    cls._omlx_mtp_runtime_patched = True


def _is_recurrent(cache: Any) -> bool:
    """True for a KDA layer's recurrent cache.

    Match the family, not one class. glm5_next's linear layers hold an
    ArraysCache or a SizedArraysCache depending on the batch path, and a
    SizedArraysCache falling through to the trim branch leaves its recurrent
    state holding rejected tokens: the KV caches rewind, the recurrent state
    does not, and the drift compounds every round. scheduler.py groups the
    same two names for this reason.
    """
    return type(cache).__name__ in ("ArraysCache", "SizedArraysCache")


def _can_trim(c: Any, n: int) -> bool:
    """Non-mutating check that ``c.trim(n)`` will succeed."""
    return cache_can_trim(c, n)


def _is_mtp_named(key: str) -> bool:
    """True for a head already stored under ``mtp.*``, i.e. a converted model."""
    return key.startswith("mtp.") or ".mtp." in key


def _match_nextn(key: str, n_main: int, n_mtp: int):
    """Return ``(mtp_index, suffix)`` if *key* is a nextn tensor, else (None, '')."""
    for i in range(n_mtp):
        for tmpl in _NEXTN_PREFIXES:
            prefix = tmpl.format(i=n_main + i)
            if key.startswith(prefix):
                return i, key[len(prefix) :]
    return None, ""
