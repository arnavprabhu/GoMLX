# SPDX-License-Identifier: Apache-2.0
"""Layer-by-layer streaming GoMLX V4 GPTAQ + YAQA KL-Fisher quantizer.

Streams large dense (e.g. Qwen3.8-27B) and MoE+PLE (e.g. Qwen4-35B-A3B) BF16
checkpoints one decoder layer at a time so full-model exact YAQA KL-Fisher
sensitivity profiling and 4-stage asymmetric GPTAQ + non-uniform Lloyd-Max GPU
coordinate descent run cleanly inside unified memory (< 8 GB peak RAM).
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from . import sym_block_int as sbi
from .custom_kernels.quant_matmul import fast

logger = logging.getLogger(__name__)

_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_PLE_SHARD_RE = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")


def _make_progress_emitter(
    progress_cb: Callable[..., None] | None,
) -> Callable[[str, float, str], None] | None:
    """Adapt either 3-arg (phase, pct, detail) or legacy 1-arg (msg) callbacks."""
    if progress_cb is None:
        return None
    accepts_tuple = True
    try:
        params = list(inspect.signature(progress_cb).parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        positional = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if not has_varargs and len(positional) == 1:
            accepts_tuple = False
    except (TypeError, ValueError):
        accepts_tuple = True

    if accepts_tuple:

        def _emit_tuple(phase: str, pct: float, detail: str) -> None:
            progress_cb(phase, pct, detail)

        return _emit_tuple

    def _emit_msg(_phase: str, _pct: float, detail: str) -> None:
        progress_cb(detail)

    return _emit_msg


def _build_model_shell(src_path: Path, is_vlm: bool | None = None) -> tuple[nn.Module, Any, bool]:
    """Instantiate an uninitialized model shell + tokenizer with minimal RAM."""
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    config = json.loads((src_path / "config.json").read_text())
    resolved_vlm = (
        bool(is_vlm)
        if is_vlm is not None
        else any(
            isinstance(config.get(k), dict)
            for k in ("vision_config", "vit_config", "mm_vision_tower")
        )
    )
    try:
        maybe_apply_pre_load_patches(str(src_path), for_vlm=resolved_vlm)
    except Exception:
        pass

    raw_config = dict(config)
    raw_config.pop("quantization_config", None)
    raw_config.pop("quantization", None)

    if resolved_vlm:
        from mlx_vlm.utils import (
            apply_generation_config_defaults,
            get_model_and_args,
            load_processor,
            update_module_configs,
        )

        raw_config.setdefault("text_config", raw_config.pop("llm_config", {}))
        raw_config.setdefault("vision_config", {})
        raw_config.setdefault("audio_config", {})
        model_class, _ = get_model_and_args(raw_config, model_path=src_path)
        model_cfg = model_class.ModelConfig.from_dict(raw_config)
        model_cfg = update_module_configs(
            model_cfg,
            model_class,
            raw_config,
            ["text", "vision", "perceiver", "projector", "audio"],
        )
        model_cfg = apply_generation_config_defaults(model_cfg, raw_config)
        if hasattr(model_cfg, "model_path"):
            model_cfg.model_path = str(src_path)
        model = model_class.Model(model_cfg)
        processor = load_processor(src_path, trust_remote_code=True)
    else:
        from mlx_lm.utils import _get_classes, load_tokenizer

        model_class, model_args_class = _get_classes(raw_config)
        model = model_class(model_args_class.from_dict(raw_config))
        processor = load_tokenizer(src_path)
    return model, processor, resolved_vlm


class _StreamingShardReader:
    """Lazy safetensors reader indexed by key, keeping at most a small shard LRU."""

    def __init__(self, src_path: Path, model: nn.Module) -> None:
        self.src_path = src_path
        self.model = model
        self.shards, self.headers = sbi._read_safetensors_headers(src_path)
        self._by_layer: dict[int, list[str]] = {}
        self._ple_shards: dict[int, str] = {}
        self._embed_keys: list[str] = []
        self._tail_keys: list[str] = []
        self._vision_keys: list[str] = []
        self._mtp_keys: list[str] = []
        self._other_keys: list[str] = []

        self._needs_q35_norm_shift = any(
            "conv1d.weight" in k and len(sh) == 3 and sh[-1] != 1
            for k, (_, _, sh) in self.headers.items()
        )
        for key in self.headers:
            if sbi._is_mtp_key(key):
                self._mtp_keys.append(key)
                continue
            if "visual" in key or "vision_tower" in key:
                self._vision_keys.append(key)
                continue
            m_ple = _PLE_SHARD_RE.search(key)
            if m_ple is not None:
                self._ple_shards[int(m_ple.group(1))] = key
                continue
            m_lyr = _LAYER_IDX_RE.search(key)
            if m_lyr is not None:
                self._by_layer.setdefault(int(m_lyr.group(1)), []).append(key)
                continue
            if "embed_tokens" in key:
                self._embed_keys.append(key)
            elif (
                key.endswith(("lm_head.weight", "lm_head.bias"))
                or ".norm." in key
                or "hyper_connection_mixer" in key
            ):
                self._tail_keys.append(key)
            else:
                self._other_keys.append(key)

    def _load_raw_keys(self, keys: list[str]) -> dict[str, mx.array]:
        by_shard: dict[Path, list[str]] = {}
        for k in keys:
            shard, _, _ = self.headers[k]
            by_shard.setdefault(shard, []).append(k)
        out: dict[str, mx.array] = {}
        for shard, skeys in by_shard.items():
            sdata = mx.load(str(shard))
            for k in skeys:
                out[k] = sdata[k]
            del sdata
        if out:
            mx.eval(*out.values())
        return out

    def _sanitize(self, raw: dict[str, mx.array], *, preserve_ple: bool = False) -> dict[str, mx.array]:
        if not raw:
            return {}
        if not hasattr(self.model, "sanitize"):
            return raw
        prev = getattr(self.model, "_omlx_preserve_qwen4_ple_for_quantization", False)
        if preserve_ple:
            self.model._omlx_preserve_qwen4_ple_for_quantization = True
        if self._needs_q35_norm_shift and not any("conv1d.weight" in k for k in raw):
            raw = dict(raw)
            raw["_sym_dummy_conv1d.weight"] = mx.zeros((1, 1, 4), dtype=mx.bfloat16)
        try:
            san = self.model.sanitize(raw)
        finally:
            if preserve_ple:
                self.model._omlx_preserve_qwen4_ple_for_quantization = prev
        san.pop("_sym_dummy_conv1d.weight", None)
        if san:
            mx.eval(*san.values())
        return san

    def load_embed(self) -> dict[str, mx.array]:
        return self._sanitize(self._load_raw_keys(self._embed_keys))

    def load_tail(self) -> dict[str, mx.array]:
        # Include one raw language_model key marker so qwen3_5 should_shift_norm_weights stays accurate.
        return self._sanitize(self._load_raw_keys(self._tail_keys))

    def load_layer(self, layer_idx: int) -> dict[str, mx.array]:
        keys = self._by_layer.get(layer_idx, [])
        return self._sanitize(self._load_raw_keys(keys))

    def load_ple_shard(self, shard_idx: int) -> mx.array:
        key = self._ple_shards[shard_idx]
        arr = self._load_raw_keys([key])[key]
        return arr

    def load_vision(self) -> dict[str, mx.array]:
        san = self._sanitize(self._load_raw_keys(self._vision_keys))
        for k, v in list(san.items()):
            if k.endswith("patch_embed.proj.weight") and v.ndim == 5 and v.shape[1] == 3 and v.shape[-1] != 3:
                san[k] = v.transpose(0, 2, 3, 4, 1)
                mx.eval(san[k])
        return san

    def load_mtp_raw(self) -> dict[str, mx.array]:
        return self._load_raw_keys(self._mtp_keys)

    @property
    def num_ple_shards(self) -> int:
        return len(self._ple_shards)


def _strip_prefix(weights: dict[str, mx.array], prefix: str) -> list[tuple[str, mx.array]]:
    pfx = prefix + "." if prefix else ""
    out: list[tuple[str, mx.array]] = []
    for k, v in weights.items():
        if k.startswith(pfx):
            out.append((k[len(pfx) :], v))
    return out


def _reset_module_to_empty(mod: nn.Module) -> None:
    """Release GPU buffers held by a module's parameter tensors."""
    zeros = [(k, mx.zeros((1,), dtype=v.dtype)) for k, v in tree_flatten(mod.parameters())]
    mod.update(tree_unflatten(zeros))
    mx.clear_cache()


def _detect_model_family(model: nn.Module) -> tuple[str, nn.Module, list[nn.Module], str]:
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = list(getattr(inner, "layers"))
    is_qwen4 = hasattr(inner, "hyper_connection_mixer")
    family = "qwen4_exp" if is_qwen4 else "qwen3_5"
    # Find prefix of layers in model.named_modules()
    layer0_id = id(layers[0])
    lyr_pfx = "language_model.model.layers"
    for path, m in model.named_modules():
        if id(m) == layer0_id:
            lyr_pfx = path.rsplit(".", 1)[0]
            break
    return family, lm, layers, lyr_pfx


def _compute_ple_embeddings_streaming(
    ple_mod: nn.Module,
    reader: _StreamingShardReader,
    input_batches: list[mx.array],
    *,
    quant_bits: int = 0,
    quant_gs: int = 64,
    emit_shard: Callable[[int, mx.array, mx.array | None, mx.array | None], None] | None = None,
) -> tuple[list[mx.array], list[mx.array] | None]:
    """Stream 128 PLE n-gram shards one-by-one (<0.5 GB RAM) for BF16 + optional quantized lookup."""
    ple_emb = ple_mod.ple_embedding
    if quant_bits == 0 and emit_shard is None and hasattr(ple_emb.ngram_embedding, "gather_host"):
        fast_outs = [ple_emb(ids, None).astype(mx.bfloat16) for ids in input_batches]
        mx.eval(*fast_outs)
        return fast_outs, None

    n_shards = reader.num_ple_shards
    head_dim = int(getattr(ple_emb, "head_dim", getattr(ple_emb.ngram_embedding, "dims", 128)))
    num_heads = int(getattr(ple_emb, "num_heads", getattr(ple_emb, "ngram_heads", 16)))

    # Precompute flat ngram_ids per batch once
    batch_ngram_ids: list[mx.array] = []
    bf16_outs: list[mx.array] = []
    q_outs: list[mx.array] | None = [] if quant_bits > 0 else None
    for ids in input_batches:
        ids64 = ids.astype(mx.int64)
        prev = ple_emb._previous_context(ids64, None)
        tok_hist = mx.concatenate([prev, ids64], axis=-1)
        ng = ple_emb._ngram_indices(tok_hist, int(ids.shape[1]))  # [B, T, num_heads]
        mx.eval(ng)
        batch_ngram_ids.append(ng)
        B, T = int(ids.shape[0]), int(ids.shape[1])
        bf16_outs.append(mx.zeros((B, T, num_heads, head_dim), dtype=mx.bfloat16))
        if q_outs is not None:
            q_outs.append(mx.zeros((B, T, num_heads, head_dim), dtype=mx.bfloat16))

    row_offset = 0
    for s in range(n_shards):
        w_s = reader.load_ple_shard(s)  # [shard_rows, 128] BF16
        lo = row_offset
        hi = lo + int(w_s.shape[0])
        row_offset = hi
        if quant_bits > 0:
            wq, sc, bi = mx.quantize(w_s, group_size=quant_gs, bits=quant_bits, mode="affine")
            mx.eval(wq, sc, bi)
            if emit_shard is not None:
                emit_shard(s, wq, sc, bi)
        else:
            wq = sc = bi = None
            if emit_shard is not None:
                emit_shard(s, w_s, None, None)

        for bi_idx, ng in enumerate(batch_ngram_ids):
            mask = (ng >= lo) & (ng < hi)
            if not bool(mx.any(mask).item()):
                continue
            local_idx = mx.where(mask, ng - lo, 0).astype(mx.int32)
            gathered = mx.take(w_s, local_idx, axis=0)
            bf16_outs[bi_idx] = mx.where(mask[..., None], gathered, bf16_outs[bi_idx])
            if q_outs is not None and wq is not None and sc is not None and bi is not None:
                # Dequantize only the tiny gathered rows!
                g_wq = mx.take(wq, local_idx, axis=0)
                g_sc = mx.take(sc, local_idx, axis=0)
                g_bi = mx.take(bi, local_idx, axis=0)
                g_dq = mx.dequantize(
                    g_wq, g_sc, g_bi, group_size=quant_gs, bits=quant_bits, mode="affine"
                ).astype(mx.bfloat16)
                q_outs[bi_idx] = mx.where(mask[..., None], g_dq, q_outs[bi_idx])
        for bi_idx in range(len(batch_ngram_ids)):
            mx.eval(bf16_outs[bi_idx])
            if q_outs is not None:
                mx.eval(q_outs[bi_idx])
        del w_s, wq, sc, bi
        mx.clear_cache()

    bf16_flat = [x.reshape(*x.shape[:-2], -1) for x in bf16_outs]
    q_flat = [x.reshape(*x.shape[:-2], -1) for x in q_outs] if q_outs is not None else None
    mx.eval(*bf16_flat)
    if q_flat is not None:
        mx.eval(*q_flat)
    return bf16_flat, q_flat


def _make_position_ids(h: mx.array) -> mx.array:
    B, L = int(h.shape[0]), int(h.shape[1])
    pos = mx.arange(L, dtype=mx.int32)[None, None, :]
    return mx.broadcast_to(pos, (3, B, L))


def _run_layer_forward(
    family: str,
    layer: nn.Module,
    h: mx.array,
    input_ids: mx.array,
    fa_mask: Any,
    ssm_mask: Any,
    *,
    ple_override: mx.array | None = None,
) -> mx.array:
    is_lin = bool(getattr(layer, "is_linear", False))
    mask = ssm_mask if is_lin else fa_mask
    pos_ids = None if is_lin else _make_position_ids(h)
    if family == "qwen4_exp":
        if "ple" in layer and ple_override is not None:
            ple_mod = layer["ple"]
            orig_emb = ple_mod.ple_embedding
            ple_mod.ple_embedding = lambda _ids, _cache=None: ple_override
            try:
                return layer(h, input_ids, mask=mask, cache=None, position_ids=pos_ids, defer_write=False)
            finally:
                ple_mod.ple_embedding = orig_emb
        return layer(h, input_ids, mask=mask, cache=None, position_ids=pos_ids, defer_write=False)
    return layer(h, mask=mask, cache=None, position_ids=pos_ids)


def _make_masks(family: str, lm_model: nn.Module, h: mx.array) -> tuple[Any, Any]:
    if family == "qwen4_exp":
        from mlx_vlm.models.qwen4_exp import language as q4l
        from mlx_vlm.models.qwen3_5 import language as q35l

        fa_mask = q4l._create_qwen3_5_attention_mask(h, None)
        ssm_mask = q35l._create_qwen3_5_ssm_mask(h, None)
        return fa_mask, ssm_mask
    from mlx_vlm.models.qwen3_5 import language as q35l

    fa_mask = q35l._create_qwen3_5_attention_mask(h, None)
    ssm_mask = q35l._create_qwen3_5_ssm_mask(h, None)
    return fa_mask, ssm_mask


def compute_streaming_teacher_and_fisher(
    src_dir: str | Path,
    eval_batches: list[mx.array],
    fisher_batches: list[mx.array],
    *,
    tiers: tuple[int, ...] = (22, 25, 23, 14, 5, 6, 8),
    hadamard: bool = True,
    scale_dtype: mx.Dtype = mx.float16,
    min_output_dims: int = 64,
    progress_cb: Callable[..., None] | None = None,
) -> tuple[list[mx.array], dict[str, tuple[dict[int, float], int]]]:
    """One forward + reverse streaming pass (<6 GB RAM) yielding exact BF16 teacher logits & YAQA KL-Fisher."""
    emit_progress = _make_progress_emitter(progress_cb)
    src_path = Path(src_dir)
    model, _, _ = _build_model_shell(src_path)
    family, lm, layers, lyr_pfx = _detect_model_family(model)
    lm_model = getattr(lm, "model", lm)
    reader = _StreamingShardReader(src_path, model)
    num_layers = len(layers)

    # 1. Embed inputs
    emb_w = reader.load_embed()
    emb_pfx = "language_model.model.embed_tokens" if hasattr(model, "language_model") else "model.embed_tokens"
    lm_model.embed_tokens.load_weights(_strip_prefix(emb_w, emb_pfx), strict=True)
    mx.eval(lm_model.embed_tokens.parameters())

    H_eval: list[mx.array] = []
    for ids in eval_batches:
        h = lm_model.embed_tokens(ids)
        if family == "qwen4_exp":
            h = mx.tile(h, (1, 1, lm_model.args.hc_count))
        mx.eval(h)
        H_eval.append(h)

    H_f: list[mx.array] = []
    for ids in fisher_batches:
        h = lm_model.embed_tokens(ids)
        if family == "qwen4_exp":
            h = mx.tile(h, (1, 1, lm_model.args.hc_count))
        mx.eval(h)
        H_f.append(h)

    _reset_module_to_empty(lm_model.embed_tokens)
    del emb_w
    mx.clear_cache()

    # Precompute PLE embeddings once if Qwen4
    ple_eval_by_layer: dict[int, list[mx.array]] = {}
    ple_f_by_layer: dict[int, list[mx.array]] = {}
    if family == "qwen4_exp" and reader.num_ple_shards > 0:
        for l_idx in getattr(lm_model, "_ple_layer_ids", ()):
            if emit_progress:
                emit_progress(
                    "calibrating",
                    8.0,
                    f"Streaming {reader.num_ple_shards} BF16 PLE shards for layer {l_idx}...",
                )
            # Load layer_multipliers & weight_scale needed by _ngram_indices
            w_ple_meta = reader.load_layer(l_idx)
            layers[l_idx].load_weights(
                _strip_prefix(w_ple_meta, f"{lyr_pfx}.{l_idx}"), strict=False
            )
            mx.eval(layers[l_idx]["ple"].ple_embedding.parameters())
            all_ids = eval_batches + fisher_batches
            all_ple, _ = _compute_ple_embeddings_streaming(
                layers[l_idx]["ple"], reader, all_ids, quant_bits=0
            )
            ple_eval_by_layer[l_idx] = all_ple[: len(eval_batches)]
            ple_f_by_layer[l_idx] = all_ple[len(eval_batches) :]
            _reset_module_to_empty(layers[l_idx])
            del w_ple_meta
            mx.clear_cache()

    # 2. Forward pass saving fisher checkpoints H_f_ckpts[l]
    H_f_ckpts: list[list[mx.array]] = []
    for l_idx in range(num_layers):
        t0 = time.perf_counter()
        lyr = layers[l_idx]
        w_l = reader.load_layer(l_idx)
        pfx = f"{lyr_pfx}.{l_idx}"
        lyr.load_weights(_strip_prefix(w_l, pfx), strict=False)
        mx.eval(lyr.parameters())

        H_f_ckpts.append(list(H_f))
        next_eval: list[mx.array] = []
        for bi, (h, ids) in enumerate(zip(H_eval, eval_batches)):
            fa_m, ssm_m = _make_masks(family, lm_model, h)
            ple_o = ple_eval_by_layer[l_idx][bi] if l_idx in ple_eval_by_layer else None
            ho = _run_layer_forward(family, lyr, h, ids, fa_m, ssm_m, ple_override=ple_o)
            mx.eval(ho)
            next_eval.append(ho)
        H_eval = next_eval

        next_f: list[mx.array] = []
        for bi, (h, ids) in enumerate(zip(H_f, fisher_batches)):
            fa_m, ssm_m = _make_masks(family, lm_model, h)
            ple_o = ple_f_by_layer[l_idx][bi] if l_idx in ple_f_by_layer else None
            ho = _run_layer_forward(family, lyr, h, ids, fa_m, ssm_m, ple_override=ple_o)
            mx.eval(ho)
            next_f.append(ho)
        H_f = next_f

        _reset_module_to_empty(lyr)
        del w_l
        mx.clear_cache()
        if emit_progress and (
            l_idx == 0 or (l_idx + 1) % 8 == 0 or l_idx == num_layers - 1
        ):
            pct = 8.0 + 10.0 * ((l_idx + 1) / max(1, num_layers))
            emit_progress(
                "calibrating",
                pct,
                f"Forward BF16 layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.2f}s)",
            )

    # 3. Tail: norm / hyper_connection_mixer + lm_head -> exact teacher logits & dL/dH_L
    tail_w = reader.load_tail()
    if family == "qwen4_exp":
        hc_pfx = "language_model.model.hyper_connection_mixer"
        lm_model.hyper_connection_mixer.load_weights(_strip_prefix(tail_w, hc_pfx), strict=True)
        mx.eval(lm_model.hyper_connection_mixer.parameters())
    else:
        norm_pfx = "language_model.model.norm" if hasattr(model, "language_model") else "model.norm"
        lm_model.norm.load_weights(_strip_prefix(tail_w, norm_pfx), strict=True)
        mx.eval(lm_model.norm.parameters())
    head_pfx = "language_model.lm_head" if "language_model.lm_head.weight" in tail_w else "lm_head"
    lm.lm_head.load_weights(_strip_prefix(tail_w, head_pfx), strict=True)
    mx.eval(lm.lm_head.parameters())

    def _tail_logits(h_in: mx.array) -> mx.array:
        if family == "qwen4_exp":
            mixed = lm_model.hyper_connection_mixer(h_in)
            return lm.lm_head(mixed)
        return lm.lm_head(lm_model.norm(h_in))

    teacher_logits: list[mx.array] = []
    for h in H_eval:
        lg = _tail_logits(h).astype(mx.bfloat16)
        mx.eval(lg)
        teacher_logits.append(lg)

    mx.random.seed(42)
    hc_fused_mod = None
    hc_prev_disabled = False
    if family == "qwen4_exp":
        try:
            from mlx_vlm.models.qwen4_exp import hc_fused as hc_fused_mod

            hc_prev_disabled = bool(getattr(hc_fused_mod, "_DISABLED", False))
            hc_fused_mod._DISABLED = True
        except Exception:
            hc_fused_mod = None

    grad_H_f: list[mx.array] = []
    try:
        for h in H_f:
            lg = _tail_logits(h).astype(mx.float32)
            y_samp = mx.stop_gradient(mx.random.categorical(lg))
            mx.eval(y_samp)

            def _tail_loss(hx: mx.array) -> mx.array:
                lgt = _tail_logits(hx).astype(mx.float32)
                logp = lgt - mx.logsumexp(lgt, axis=-1, keepdims=True)
                nll = -mx.take_along_axis(logp, y_samp[..., None], axis=-1)[..., 0]
                return mx.mean(nll)

            g_h = mx.grad(_tail_loss)(h)
            mx.eval(g_h)
            grad_H_f.append(g_h)

        if family == "qwen4_exp":
            _reset_module_to_empty(lm_model.hyper_connection_mixer)
        else:
            _reset_module_to_empty(lm_model.norm)
        _reset_module_to_empty(lm.lm_head)
        del tail_w, H_eval, H_f
        mx.clear_cache()

        # 4. Reverse streaming pass: exact BF16 YAQA KL-Fisher for every linear & switch_mlp!
        sens: dict[str, tuple[dict[int, float], int]] = {}
        n_fb = float(max(1, len(fisher_batches)))

        for l_idx in range(num_layers - 1, -1, -1):
            t0 = time.perf_counter()
            lyr = layers[l_idx]
            w_l = reader.load_layer(l_idx)
            pfx = f"{lyr_pfx}.{l_idx}"
            lyr.load_weights(_strip_prefix(w_l, pfx), strict=False)
            lyr.train()
            mx.eval(lyr.parameters())

            # Identify target weights in this layer
            target_specs: list[tuple[str, str, bool]] = []
            for sp, mod in lyr.named_modules():
                if not sp:
                    continue
                if isinstance(mod, nn.Linear):
                    out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                    if in_d % sbi.SYM_GROUP_SIZE == 0 and out_d >= min_output_dims:
                        if (
                            not any(m in sp for m in ("hyper_connection", "shared_expert_gate"))
                            and not (sp.endswith(".gate") or sp == "mlp.gate")
                        ):
                            target_specs.append((sp, f"{pfx}.{sp}", False))
                elif sbi._is_switch_linear_module(mod) and hasattr(mod, "weight") and mod.weight.ndim == 3:
                    _, out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1]), int(mod.weight.shape[2])
                    if in_d % sbi.SYM_GROUP_SIZE == 0 and out_d >= min_output_dims:
                        target_specs.append((sp, f"{pfx}.{sp}", True))

            # Backprop through layer l_idx across fisher_batches using mx.grad
            orig_short_conv = None
            if family == "qwen4_exp" and "ple" in lyr and hasattr(lyr["ple"], "_short_conv"):
                ple_m = lyr["ple"]
                orig_short_conv = ple_m._short_conv

                def _diff_short_conv(x: mx.array, cache: Any = None, _pm: Any = ple_m) -> tuple[mx.array, mx.array]:
                    st = mx.zeros((x.shape[0], _pm.short_conv_state_len, x.shape[-1]), dtype=x.dtype)
                    ci = mx.concatenate([st, x], axis=1)
                    return nn.silu(_pm.conv1d(ci)), st

                ple_m._short_conv = _diff_short_conv

            params_l = lyr.trainable_parameters()
            fisher_acc: dict[str, mx.array] = {}
            new_grad_H_f: list[mx.array] = []
            try:
                for bi, (h_in, g_out, ids) in enumerate(zip(H_f_ckpts[l_idx], grad_H_f, fisher_batches)):
                    fa_m, ssm_m = _make_masks(family, lm_model, h_in)
                    ple_o = ple_f_by_layer[l_idx][bi] if l_idx in ple_f_by_layer else None

                    def _vjp_scalar(hx: mx.array, p_tree: Any) -> mx.array:
                        lyr.update(p_tree)
                        y = _run_layer_forward(family, lyr, hx, ids, fa_m, ssm_m, ple_override=ple_o)
                        return mx.sum(y.astype(mx.float32) * g_out.astype(mx.float32))

                    g_hx, g_params = mx.grad(_vjp_scalar, argnums=(0, 1))(h_in, params_l)
                    g_hx = g_hx.astype(h_in.dtype)
                    mx.eval(g_hx)
                    new_grad_H_f.append(g_hx)
                    for k, gv in tree_flatten(g_params):
                        if k.endswith(".weight"):
                            sp_k = k[: -len(".weight")]
                            g2 = gv.astype(mx.float32) ** 2
                            fisher_acc[sp_k] = g2 if sp_k not in fisher_acc else (fisher_acc[sp_k] + g2)
                    if fisher_acc:
                        mx.eval(*fisher_acc.values())
                    del g_params
                    mx.clear_cache()
            finally:
                if orig_short_conv is not None:
                    lyr["ple"]._short_conv = orig_short_conv

            lyr.eval()
            grad_H_f = new_grad_H_f
            H_f_ckpts[l_idx] = []  # free checkpoint immediately

            # Evaluate exact Fisher-weighted quantization error for each tier
            mods_map = dict(lyr.named_modules())
            for sp, full_path, is_switch in target_specs:
                if sp not in fisher_acc:
                    continue
                f_mat = fisher_acc[sp] / n_fb
                w = mods_map[sp].weight
                w_f = w.astype(mx.float32)
                errs: dict[int, float] = {}
                if is_switch:
                    E, N, K = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
                    G = K // sbi.SYM_GROUP_SIZE
                    for b in tiers:
                        e_sum = 0.0
                        for e0 in range(0, E, 32):
                            e1 = min(E, e0 + 32)
                            wc = w[e0:e1].reshape((e1 - e0) * N, K)
                            pw, sc = sbi.pack_sym_weights(
                                wc, b, hadamard=hadamard, mse_clip=False, scale_dtype=scale_dtype
                            )
                            wq_rot = fast.sym_dequant(pw, sc, b).astype(mx.float32)
                            if hadamard:
                                wq = mx.hadamard_transform(
                                    wq_rot.reshape((e1 - e0) * N, G, sbi.SYM_GROUP_SIZE)
                                ).reshape(e1 - e0, N, K)
                            else:
                                wq = wq_rot.reshape(e1 - e0, N, K)
                            e_sum += float(mx.sum(f_mat[e0:e1] * ((w_f[e0:e1] - wq) ** 2)).item())
                        errs[b] = e_sum
                    sens[full_path] = (errs, E * N * K)
                else:
                    N, K = int(w.shape[0]), int(w.shape[1])
                    G = K // sbi.SYM_GROUP_SIZE
                    for b in tiers:
                        pw, sc = sbi.pack_sym_weights(
                            w, b, hadamard=hadamard, mse_clip=False, scale_dtype=scale_dtype
                        )
                        wq_rot = fast.sym_dequant(pw, sc, b).astype(mx.float32)
                        if hadamard:
                            wq = mx.hadamard_transform(
                                wq_rot.reshape(N, G, sbi.SYM_GROUP_SIZE)
                            ).reshape(N, K)
                        else:
                            wq = wq_rot
                        errs[b] = float(mx.sum(f_mat * ((w_f - wq) ** 2)).item())
                    sens[full_path] = (errs, N * K)

            _reset_module_to_empty(lyr)
            del w_l, fisher_acc, params_l
            mx.clear_cache()
            if emit_progress and (l_idx == num_layers - 1 or l_idx % 8 == 0):
                done = num_layers - l_idx
                pct = 18.0 + 12.0 * (done / max(1, num_layers))
                emit_progress(
                    "calibrating",
                    pct,
                    f"Backward YAQA Fisher layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.2f}s)",
                )
    finally:
        if hc_fused_mod is not None:
            hc_fused_mod._DISABLED = hc_prev_disabled

    del model, reader
    gc.collect()
    mx.clear_cache()
    return teacher_logits, sens


def _pack_batched_experts_v4(
    w_all: mx.array,
    bits: int,
    h_qq_list: list[mx.array],
    h_qb_list: list[mx.array],
    counts_list: list[int],
    h_shared: mx.array,
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
    alpha: float = 0.5,
    shrink: float = 1.0,
    scale_dtype: mx.Dtype = mx.float16,
    batch_experts: int = 16,
) -> tuple[mx.array, mx.array]:
    """Pack [E, N, K] routed MoE experts with blended per-expert GPTAQ + batched GPU CD."""
    E, N, K = int(w_all.shape[0]), int(w_all.shape[1]), int(w_all.shape[2])
    G = K // sbi.SYM_GROUP_SIZE
    h_sh = h_shared.astype(mx.float32)
    prior_n = 64.0

    # Prepare per-expert blended damped Hessians [E, K, K] and optional asym_rhs [E, N, K]
    pw_chunks: list[mx.array] = []
    sc_chunks: list[mx.array] = []
    if bits in sbi.SYM_VQ_BITS:
        from . import _sym_vq

        cb, cb_norm2, vdim = _sym_vq.get_vq_codebook(bits)
        n_code = int(cb.shape[0])
        cb_rms = float(mx.sqrt(mx.mean(cb * cb)).item())
        n_vecs_per_blk = sbi.SYM_GROUP_SIZE // vdim
        vq_kernel = _sym_vq._vq_cd_kernel()
        gs_cd = 64
        nvec_cd = gs_cd // vdim
        n_cd_groups = K // gs_cd
        n_rounds = 1 if bits in (22, 23) else 2
        n_sweeps = 1
        passes_k = 1 if bits in (22, 23) else 2
        for e0 in range(0, E, batch_experts):
            e1 = min(E, e0 + batch_experts)
            B_e = e1 - e0
            w_sub = w_all[e0:e1].astype(mx.float32)
            wf = w_sub.reshape(B_e * N, G, sbi.SYM_GROUP_SIZE)
            if hadamard:
                wf = mx.hadamard_transform(wf)
            wf_b = wf.reshape(B_e, N, G, sbi.SYM_GROUP_SIZE)

            H_list: list[mx.array] = []
            rhs_list: list[mx.array] = []
            for idx_local, e in enumerate(range(e0, e1)):
                ne = float(counts_list[e])
                if ne > 0.0:
                    raw_qq = (h_qq_list[e] + prior_n * h_sh) / (ne + prior_n)
                    raw_qb = (h_qb_list[e] + prior_n * h_sh) / (ne + prior_n)
                else:
                    raw_qq = h_sh
                    raw_qb = h_sh
                H_list.append(sbi._shrink_sym_gram(raw_qq, shrink)[0])
                if alpha > 0.0 and ne > 0.0:
                    diff_bq = raw_qb.astype(mx.float32).T - raw_qq.astype(mx.float32)
                    rhs_list.append(alpha * (wf_b[idx_local].reshape(N, K) @ diff_bq))
                else:
                    rhs_list.append(mx.zeros((N, K), dtype=mx.float32))
            H_b = mx.stack(H_list, axis=0)
            rhs_b = mx.stack(rhs_list, axis=0) if alpha > 0.0 else None
            h_diag = mx.maximum(mx.diagonal(H_b, axis1=-2, axis2=-1), 1e-12).reshape(
                B_e, 1, G, sbi.SYM_GROUP_SIZE
            )

            rms = mx.sqrt(mx.mean(wf_b * wf_b, axis=-1))
            base_s = rms / cb_rms
            best_s = mx.maximum(base_s, 0.0).astype(scale_dtype).astype(mx.float32)
            if mse_clip:
                best_err = mx.full((B_e, N, G), float("inf"), dtype=mx.float32)
                for f in (0.78, 0.90, 1.00, 1.12, 1.26):
                    s_c = mx.maximum(base_s * f, 0.0).astype(scale_dtype).astype(mx.float32)
                    inv_c = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
                    _, _, qv = _sym_vq._assign_vq_nearest(
                        (wf_b * inv_c[..., None]).reshape(B_e, N, G, n_vecs_per_blk, vdim),
                        cb,
                        cb_norm2,
                        vdim,
                    )
                    err = mx.sum(
                        ((wf_b - qv.reshape(B_e, N, G, sbi.SYM_GROUP_SIZE) * s_c[..., None]) ** 2)
                        * h_diag,
                        axis=-1,
                    )
                    take = err < best_err
                    best_err = mx.where(take, err, best_err)
                    best_s = mx.where(take, s_c, best_s)
            inv = mx.where(best_s > 0, 1.0 / mx.maximum(best_s, 1e-30), 0.0)
            idx_v, sgn_v, q_v = _sym_vq._assign_vq_nearest(
                (wf_b * inv[..., None]).reshape(B_e, N, G * n_vecs_per_blk, vdim),
                cb,
                cb_norm2,
                vdim,
            )
            cur_s = best_s
            w3 = wf_b.reshape(B_e, N, K)
            q3 = q_v.reshape(B_e, N, K)
            idx_f = idx_v.astype(mx.float32).reshape(B_e, N, K // vdim)
            sgn_f = sgn_v.astype(mx.float32).reshape(B_e, N, K // vdim)
            total_rows = B_e * N
            for _ in range(n_rounds):
                s64 = mx.repeat(cur_s, 2, axis=-1)
                s_full = mx.repeat(cur_s, sbi.SYM_GROUP_SIZE, axis=-1)
                err = s_full * q3 - w3
                r = mx.matmul(err, H_b)
                if rhs_b is not None:
                    r = r - rhs_b
                for _ in range(n_sweeps):
                    q_blks, i_blks, s_blks = [], [], []
                    for g in range(n_cd_groups):
                        c0, c1 = g * gs_cd, (g + 1) * gs_cd
                        v0, v1 = g * nvec_cd, (g + 1) * nvec_cd
                        nq, delta, ni, ns = vq_kernel(
                            inputs=[
                                q3[:, :, c0:c1].reshape(total_rows, gs_cd),
                                idx_f[:, :, v0:v1].reshape(total_rows, nvec_cd),
                                sgn_f[:, :, v0:v1].reshape(total_rows, nvec_cd),
                                s64[:, :, g].reshape(total_rows),
                                r[:, :, c0:c1].reshape(total_rows, gs_cd),
                                H_b[:, c0:c1, c0:c1],
                                cb,
                                cb_norm2,
                            ],
                            template=[
                                ("T", total_rows),
                                ("GS", gs_cd),
                                ("ROWS", N),
                                ("VDIM", vdim),
                                ("NCODE", n_code),
                                ("PASSES", passes_k),
                            ],
                            grid=(total_rows, 1, 1),
                            threadgroup=(min(256, total_rows), 1, 1),
                            output_shapes=[
                                (total_rows, gs_cd),
                                (total_rows, gs_cd),
                                (total_rows, nvec_cd),
                                (total_rows, nvec_cd),
                            ],
                            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                        )
                        r = r + mx.matmul(delta.reshape(B_e, N, gs_cd), H_b[:, c0:c1, :])
                        q_blks.append(nq.reshape(B_e, N, gs_cd))
                        i_blks.append(ni.reshape(B_e, N, nvec_cd))
                        s_blks.append(ns.reshape(B_e, N, nvec_cd))
                        if g % 8 == 7:
                            mx.eval(r, q_blks, i_blks, s_blks)
                    q3 = mx.concatenate(q_blks, axis=-1)
                    idx_f = mx.concatenate(i_blks, axis=-1)
                    sgn_f = mx.concatenate(s_blks, axis=-1)
                mx.eval(q3, idx_f, sgn_f)
                if mse_clip:
                    err2 = w3 - q3 * mx.repeat(cur_s, sbi.SYM_GROUP_SIZE, axis=-1)
                    grad = mx.matmul(err2, H_b)
                    if rhs_b is not None:
                        grad = grad + rhs_b
                    new_s_cols: list[mx.array] = []
                    for g in range(G):
                        c0, c1 = g * sbi.SYM_GROUP_SIZE, (g + 1) * sbi.SYM_GROUP_SIZE
                        qg = q3[:, :, c0:c1]
                        Hgg = H_b[:, c0:c1, c0:c1]
                        den = mx.sum(mx.matmul(qg, Hgg) * qg, axis=-1)
                        num = mx.sum(grad[:, :, c0:c1] * qg, axis=-1)
                        ds = mx.where(den > 1e-12, num / mx.maximum(den, 1e-12), 0.0)
                        sg = cur_s[:, :, g]
                        s_cand = mx.maximum(sg + ds, 0.0).astype(scale_dtype).astype(mx.float32)
                        eff_ds = s_cand - sg
                        d_obj = eff_ds * (eff_ds * den - 2.0 * num)
                        eff_ds = mx.where(d_obj < 0.0, eff_ds, 0.0)
                        new_s_cols.append(sg + eff_ds)
                        grad = grad - mx.matmul(eff_ds[:, :, None] * qg, H_b[:, c0:c1, :])
                    cur_s = mx.stack(new_s_cols, axis=-1)
                    mx.eval(cur_s)
            pw = _sym_vq.pack_vq_words(
                mx.round(idx_f).astype(mx.int32).reshape(B_e * N, K // vdim),
                mx.round(sgn_f).astype(mx.uint32).reshape(B_e * N, K // vdim),
                bits,
            ).reshape(B_e, N, sbi._sym_pack_words(K, bits))
            sc = cur_s.astype(scale_dtype)
            mx.eval(pw, sc)
            pw_chunks.append(pw)
            sc_chunks.append(sc)
            del H_b, rhs_b, wf, wf_b, w_sub, q3, idx_f, sgn_f, cur_s
            mx.clear_cache()
        return (
            mx.contiguous(mx.concatenate(pw_chunks, axis=0)),
            mx.contiguous(mx.concatenate(sc_chunks, axis=0)),
        )

    is_nu = bits in sbi.SYM_NONUNIFORM_BITS
    lut = sbi._sym_lut_array(bits) if is_nu else None
    n_lev = len(sbi.SYM_CODEBOOKS[bits]) if is_nu else (1 << bits)
    kernel = sbi._nu_code_refine_kernel() if is_nu else None
    if not is_nu:
        from . import oq

        kernel_u = oq._code_refine_kernel()
        qmin = float(-(1 << (bits - 1)))
        qmax = float((1 << (bits - 1)) - 1)
        qmax_u = (1 << bits) - 1
    else:
        kernel_u = None
        qmin = qmax = 0.0
        qmax_u = 0

    gs_cd = 64
    n_cd_groups = K // gs_cd
    n_rounds = 1 if bits >= 6 else 2
    n_sweeps = 1 if bits >= 6 else 2

    for e0 in range(0, E, batch_experts):
        e1 = min(E, e0 + batch_experts)
        B_e = e1 - e0
        w_sub = w_all[e0:e1].astype(mx.float32)  # [B_e, N, K]
        wf = w_sub.reshape(B_e * N, G, sbi.SYM_GROUP_SIZE)
        if hadamard:
            wf = mx.hadamard_transform(wf)
        wf_b = wf.reshape(B_e, N, G, sbi.SYM_GROUP_SIZE)

        H_list: list[mx.array] = []
        rhs_list: list[mx.array] = []
        for idx_local, e in enumerate(range(e0, e1)):
            ne = float(counts_list[e])
            if ne > 0.0:
                raw_qq = (h_qq_list[e] + prior_n * h_sh) / (ne + prior_n)
                raw_qb = (h_qb_list[e] + prior_n * h_sh) / (ne + prior_n)
            else:
                raw_qq = h_sh
                raw_qb = h_sh
            H_list.append(sbi._shrink_sym_gram(raw_qq, shrink)[0])
            if alpha > 0.0 and ne > 0.0:
                diff_bq = raw_qb.astype(mx.float32).T - raw_qq.astype(mx.float32)
                rhs_list.append(alpha * (wf_b[idx_local].reshape(N, K) @ diff_bq))
            else:
                rhs_list.append(mx.zeros((N, K), dtype=mx.float32))
        H_b = mx.stack(H_list, axis=0)  # [B_e, K, K]
        rhs_b = mx.stack(rhs_list, axis=0) if alpha > 0.0 else None  # [B_e, N, K]
        h_diag = mx.maximum(mx.diagonal(H_b, axis1=-2, axis2=-1), 1e-12).reshape(
            B_e, 1, G, sbi.SYM_GROUP_SIZE
        )

        # Initial scale + WLS per expert in one vectorized batch
        amax = mx.max(mx.abs(wf_b), axis=-1)
        rms = mx.sqrt(mx.mean(wf_b * wf_b, axis=-1))
        if is_nu and lut is not None:
            lut_rms = float(mx.sqrt(mx.mean(lut * lut)).item())
            lut_max = float(mx.max(mx.abs(lut)).item())
            base_s = rms / lut_rms
            mults = (
                (0.65, 0.72, 0.78, 0.84, 0.90, 0.96, 1.00, 1.05, 1.12, 1.20, 1.30, 1.42)
                if bits <= 3
                else (
                    0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45,
                    1.55, 1.65, 1.75, 1.88, 2.02,
                )
            )
            cands = [base_s * f for f in mults] + [
                amax * (a / lut_max) for a in (0.75, 0.85, 0.95, 1.00)
            ]
            best_err = mx.full((B_e, N, G), float("inf"), dtype=mx.float32)
            best_s = mx.maximum(base_s, 0.0).astype(scale_dtype).astype(mx.float32)
            for s_raw in cands:
                s_c = mx.maximum(s_raw, 0.0).astype(scale_dtype).astype(mx.float32)
                inv_c = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
                c_val = lut[sbi._nearest_lut_idx(wf_b * inv_c[..., None], lut)]
                err = mx.sum(((wf_b - c_val * s_c[..., None]) ** 2) * h_diag, axis=-1)
                take = err < best_err
                best_err = mx.where(take, err, best_err)
                best_s = mx.where(take, s_c, best_s)
            for _ in range(3):
                inv_c = mx.where(best_s > 0, 1.0 / mx.maximum(best_s, 1e-30), 0.0)
                c_val = lut[sbi._nearest_lut_idx(wf_b * inv_c[..., None], lut)]
                num = mx.sum((wf_b * c_val) * h_diag, axis=-1)
                den = mx.sum((c_val * c_val) * h_diag, axis=-1)
                s_c = mx.where(den > 0, mx.maximum(num / mx.maximum(den, 1e-30), 0.0), best_s).astype(scale_dtype).astype(mx.float32)
                inv_n = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
                c_n = lut[sbi._nearest_lut_idx(wf_b * inv_n[..., None], lut)]
                err_n = mx.sum(((wf_b - c_n * s_c[..., None]) ** 2) * h_diag, axis=-1)
                take = err_n < best_err
                best_err = mx.where(take, err_n, best_err)
                best_s = mx.where(take, s_c, best_s)
            inv = mx.where(best_s > 0, 1.0 / mx.maximum(best_s, 1e-30), 0.0)
            u_b = sbi._nearest_lut_idx(wf_b * inv[..., None], lut).astype(mx.float32).reshape(B_e, N, K)
        else:
            best_s = mx.where(amax > 0, amax / qmax, 0.0).astype(scale_dtype).astype(mx.float32)
            if mse_clip and bits < 8:
                rms_mults = (
                    (0.28, 0.34, 0.40, 0.46, 0.52)
                    if bits == 4
                    else (0.072, 0.085, 0.098, 0.112, 0.128)
                )
                cands = [rms * f for f in rms_mults] + [amax * (a / qmax) for a in (0.85, 0.95, 1.00)]
                best_err = mx.full((B_e, N, G), float("inf"), dtype=mx.float32)
                for s_raw in cands:
                    s_c = s_raw.astype(scale_dtype).astype(mx.float32)
                    inv_c = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
                    q_c = mx.clip(mx.round(wf_b * inv_c[..., None]), qmin, qmax)
                    err = mx.sum(((wf_b - q_c * s_c[..., None]) ** 2) * h_diag, axis=-1)
                    take = err < best_err
                    best_err = mx.where(take, err, best_err)
                    best_s = mx.where(take, s_c, best_s)
            elif mse_clip and bits == 8:
                best_err = mx.full((B_e, N, G), float("inf"), dtype=mx.float32)
                for a in (0.96, 0.98, 1.00, 1.005):
                    s_c = (amax * (a / qmax)).astype(scale_dtype).astype(mx.float32)
                    inv_c = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
                    q_c = mx.clip(mx.round(wf_b * inv_c[..., None]), qmin, qmax)
                    err = mx.sum(((wf_b - q_c * s_c[..., None]) ** 2) * h_diag, axis=-1)
                    take = err < best_err
                    best_err = mx.where(take, err, best_err)
                    best_s = mx.where(take, s_c, best_s)
            inv = mx.where(best_s > 0, 1.0 / mx.maximum(best_s, 1e-30), 0.0)
            q_init = mx.clip(mx.round(wf_b * inv[..., None]), qmin, qmax)
            u_b = (q_init - qmin).reshape(B_e, N, K)

        cur_s = best_s  # [B_e, N, G]
        w3 = wf_b.reshape(B_e, N, K)
        total_rows = B_e * N

        for _ in range(n_rounds):
            s64 = mx.repeat(cur_s, 2, axis=-1)  # [B_e, N, K//64]
            s_full = mx.repeat(cur_s, sbi.SYM_GROUP_SIZE, axis=-1)
            q_val = lut[u_b.astype(mx.int32)] if (is_nu and lut is not None) else (u_b + qmin)
            err = s_full * q_val - w3
            r = mx.matmul(err, H_b)
            if rhs_b is not None:
                r = r - rhs_b
            for _ in range(n_sweeps):
                blocks: list[mx.array] = []
                for g in range(n_cd_groups):
                    c0, c1 = g * gs_cd, (g + 1) * gs_cd
                    if is_nu and kernel is not None and lut is not None:
                        new_c, delta = kernel(
                            inputs=[
                                u_b[:, :, c0:c1].reshape(total_rows, gs_cd),
                                s64[:, :, g].reshape(total_rows),
                                r[:, :, c0:c1].reshape(total_rows, gs_cd),
                                H_b[:, c0:c1, c0:c1],
                                lut,
                            ],
                            template=[
                                ("T", total_rows),
                                ("GS", gs_cd),
                                ("ROWS", N),
                                ("NLEV", n_lev),
                                ("PASSES", 2),
                            ],
                            grid=(total_rows, 1, 1),
                            threadgroup=(min(256, total_rows), 1, 1),
                            output_shapes=[(total_rows, gs_cd)] * 2,
                            output_dtypes=[mx.float32, mx.float32],
                        )
                    else:
                        new_c, delta = kernel_u(
                            inputs=[
                                u_b[:, :, c0:c1].reshape(total_rows, gs_cd),
                                s64[:, :, g].reshape(total_rows),
                                r[:, :, c0:c1].reshape(total_rows, gs_cd),
                                H_b[:, c0:c1, c0:c1],
                            ],
                            template=[
                                ("T", total_rows),
                                ("GS", gs_cd),
                                ("ROWS", N),
                                ("QMAX", qmax_u),
                                ("PASSES", 2),
                            ],
                            grid=(total_rows, 1, 1),
                            threadgroup=(min(256, total_rows), 1, 1),
                            output_shapes=[(total_rows, gs_cd)] * 2,
                            output_dtypes=[mx.float32, mx.float32],
                        )
                    r = r + mx.matmul(delta.reshape(B_e, N, gs_cd), H_b[:, c0:c1, :])
                    blocks.append(new_c.reshape(B_e, N, gs_cd))
                    if g % 8 == 7:
                        mx.eval(r, blocks)
                u_b = mx.concatenate(blocks, axis=-1)
            mx.eval(u_b)

            if mse_clip:
                q_cur = lut[u_b.astype(mx.int32)] if (is_nu and lut is not None) else (u_b + qmin)
                err2 = w3 - q_cur * mx.repeat(cur_s, sbi.SYM_GROUP_SIZE, axis=-1)
                grad = mx.matmul(err2, H_b)
                if rhs_b is not None:
                    grad = grad + rhs_b
                new_s_cols: list[mx.array] = []
                for g in range(G):
                    c0, c1 = g * sbi.SYM_GROUP_SIZE, (g + 1) * sbi.SYM_GROUP_SIZE
                    qg = q_cur[:, :, c0:c1]
                    Hgg = H_b[:, c0:c1, c0:c1]
                    den = mx.sum(mx.matmul(qg, Hgg) * qg, axis=-1)
                    num = mx.sum(grad[:, :, c0:c1] * qg, axis=-1)
                    ds = mx.where(den > 1e-12, num / mx.maximum(den, 1e-12), 0.0)
                    sg = cur_s[:, :, g]
                    s_cand = mx.maximum(sg + ds, 0.0).astype(scale_dtype).astype(mx.float32)
                    eff_ds = s_cand - sg
                    d_obj = eff_ds * (eff_ds * den - 2.0 * num)
                    eff_ds = mx.where(d_obj < 0.0, eff_ds, 0.0)
                    new_s_cols.append(sg + eff_ds)
                    grad = grad - mx.matmul(eff_ds[:, :, None] * qg, H_b[:, c0:c1, :])
                cur_s = mx.stack(new_s_cols, axis=-1)
                mx.eval(cur_s)

        # Bit-pack chunk [B_e, N, K]
        if bits == 8:
            q_i8 = mx.round(u_b + qmin).astype(mx.int8).reshape(B_e, N, K)
            pw = q_i8.view(mx.uint32).reshape(B_e, N, K // 4)
        else:
            pw = sbi._pack_sym_uint_indices(
                mx.round(u_b).astype(mx.int32).reshape(B_e * N, K), bits
            ).reshape(B_e, N, sbi._sym_pack_words(K, bits))
        sc = cur_s.astype(scale_dtype)
        mx.eval(pw, sc)
        pw_chunks.append(pw)
        sc_chunks.append(sc)
        del H_b, rhs_b, wf, wf_b, w_sub, u_b, cur_s
        mx.clear_cache()

    return (
        mx.contiguous(mx.concatenate(pw_chunks, axis=0)),
        mx.contiguous(mx.concatenate(sc_chunks, axis=0)),
    )


def quantize_checkpoint_v4_streaming(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "v4_4bpw",
    bit_plan: dict[str, int] | None = None,
    calib_batches: list[mx.array] | None = None,
    hadamard: bool = True,
    mse_clip: bool = True,
    target_bpw: float | None = None,
    scale_dtype: mx.Dtype = mx.float16,
    embed_bits: int = 6,
    embed_gs: int = 64,
    lm_head_bits: int = 6,
    ple_bits: int = 4,
    ple_gs: int = 64,
    vision_bits: int = 6,
    mtp_bits: int = 4,
    preserve_mtp: bool = True,
    fold_norms_max_bits: int = 4,
    alpha_by_bits: dict[int, float] | None = None,
    shrink_by_bits: dict[int, float] | None = None,
    max_shard_bytes: int = 4_500_000_000,
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Stream-quantize large BF16 models (Qwen3.8-27B / Qwen4-35B-A3B) via GoMLX V4 GPTAQ."""
    emit_progress = _make_progress_emitter(progress_cb)
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    sbi._copy_non_weight_files(src_path, out_path)
    config = json.loads((src_path / "config.json").read_text())

    if emit_progress:
        emit_progress("loading", 5.0, "Initializing V4 streaming model shell...")
    model, processor, resolved_vlm = _build_model_shell(src_path)
    tok = getattr(processor, "tokenizer", processor)
    if calib_batches is None:
        calib_batches = sbi._load_sym_calibration_batches(
            tok, num_samples=64, seq_length=512, batch_size=4
        )
    resolved_bpw = (
        float(target_bpw)
        if target_bpw is not None
        else sbi._AUTO_BUDGET_BPW.get(preset)
    )
    if bit_plan is None and resolved_bpw is not None and calib_batches:
        tiers = sbi._v4_yaqa_tiers(resolved_bpw)
        if emit_progress:
            emit_progress(
                "calibrating",
                8.0,
                f"Profiling streaming YAQA Fisher sensitivity ({resolved_bpw:.2f} bpw)...",
            )
        probe_bs = [b[:4, :256] for b in calib_batches[:6]]
        _, sens = compute_streaming_teacher_and_fisher(
            src_path,
            eval_batches=probe_bs[:1],
            fisher_batches=probe_bs,
            tiers=tiers,
            hadamard=hadamard,
            scale_dtype=scale_dtype,
            progress_cb=emit_progress,
        )
        bit_plan = sbi._solve_bit_knapsack(sens, resolved_bpw, tiers=tiers)
    family, lm, layers, lyr_pfx = _detect_model_family(model)
    lm_model = getattr(lm, "model", lm)
    reader = _StreamingShardReader(src_path, model)
    num_layers = len(layers)
    dense_bits, mlp_bits = sbi.PRESETS[preset]
    a_map = alpha_by_bits if alpha_by_bits is not None else sbi._DEFAULT_GPTAQ_ALPHA
    s_map = shrink_by_bits if shrink_by_bits is not None else sbi._DEFAULT_GPTAQ_SHRINK

    # Output shard writer
    out_shards: list[str] = []
    cur_shard: dict[str, mx.array] = {}
    cur_bytes = 0
    weight_map: dict[str, str] = {}
    total_size = 0
    mlx_quant_meta: dict[str, Any] = {"group_size": 64, "bits": 6, "mode": "affine"}
    layer_specs: dict[str, dict[str, Any]] = {}
    switch_specs: dict[str, dict[str, Any]] = {}

    def _flush_shard(force_single: bool = False) -> None:
        nonlocal cur_shard, cur_bytes, total_size
        if not cur_shard:
            return
        idx = len(out_shards) + 1
        fname = (
            "model.safetensors"
            if (force_single and idx == 1)
            else f"model-{idx:05d}.tmp.safetensors"
        )
        mx.eval(*cur_shard.values())
        mx.save_safetensors(str(out_path / fname), cur_shard)
        out_shards.append(fname)
        for k, arr in cur_shard.items():
            weight_map[k] = fname
            total_size += arr.nbytes
        cur_shard = {}
        cur_bytes = 0
        mx.clear_cache()

    def _emit(key: str, arr: mx.array) -> None:
        nonlocal cur_bytes
        if cur_bytes > 0 and cur_bytes + arr.nbytes > max_shard_bytes:
            _flush_shard(force_single=False)
        cur_shard[key] = arr
        cur_bytes += arr.nbytes

    def _emit_mlx_q(pfx: str, w: mx.array, bits: int, gs: int) -> mx.array:
        wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
        mx.eval(wq, sc, bi)
        _emit(f"{pfx}.weight", wq)
        _emit(f"{pfx}.scales", sc)
        _emit(f"{pfx}.biases", bi)
        mlx_quant_meta[pfx] = {"bits": bits, "group_size": gs, "mode": "affine"}
        return mx.dequantize(wq, sc, bi, group_size=gs, bits=bits, mode="affine").astype(w.dtype)

    # 1. Embed tokens: load BF16, quantize to MLX embed_bits, produce H_bf16 & H_q
    emb_w = reader.load_embed()
    emb_pfx = "language_model.model.embed_tokens" if hasattr(model, "language_model") else "model.embed_tokens"
    w_emb_bf16 = emb_w[f"{emb_pfx}.weight"]
    if embed_bits > 0 and int(w_emb_bf16.shape[-1]) % embed_gs == 0:
        w_emb_q = _emit_mlx_q(emb_pfx, w_emb_bf16, embed_bits, embed_gs)
    else:
        _emit(f"{emb_pfx}.weight", w_emb_bf16)
        w_emb_q = w_emb_bf16

    H_bf16: list[mx.array] = []
    H_q: list[mx.array] = []
    for ids in calib_batches:
        hb = mx.take(w_emb_bf16, ids, axis=0)
        hq = mx.take(w_emb_q, ids, axis=0)
        if family == "qwen4_exp":
            hb = mx.tile(hb, (1, 1, lm_model.args.hc_count))
            hq = mx.tile(hq, (1, 1, lm_model.args.hc_count))
        mx.eval(hb, hq)
        H_bf16.append(hb)
        H_q.append(hq)
    del emb_w, w_emb_bf16, w_emb_q
    mx.clear_cache()

    # 2. Stream PLE shards (Qwen4) once: compute BF16 + quantized PLE embeddings & emit quantized shards!
    ple_bf16_by_layer: dict[int, list[mx.array]] = {}
    ple_q_by_layer: dict[int, list[mx.array]] = {}
    if family == "qwen4_exp" and reader.num_ple_shards > 0:
        for l_idx in getattr(lm_model, "_ple_layer_ids", ()):
            if emit_progress:
                emit_progress(
                    "quantizing",
                    32.0,
                    f"Streaming & quantizing {reader.num_ple_shards} PLE shards (Q{ple_bits} gs={ple_gs})...",
                )
            w_ple_meta = reader.load_layer(l_idx)
            layers[l_idx].load_weights(
                _strip_prefix(w_ple_meta, f"{lyr_pfx}.{l_idx}"), strict=False
            )
            mx.eval(layers[l_idx]["ple"].ple_embedding.parameters())
            ple_pfx = f"{lyr_pfx}.{l_idx}.ple.ple_embedding.ngram_embedding.shards"

            def _emit_ple_shard(
                s_idx: int, w_s: mx.array, sc_s: mx.array | None, bi_s: mx.array | None
            ) -> None:
                sp = f"{ple_pfx}.{s_idx}"
                _emit(f"{sp}.weight", w_s)
                if sc_s is not None and bi_s is not None:
                    _emit(f"{sp}.scales", sc_s)
                    _emit(f"{sp}.biases", bi_s)
                    mlx_quant_meta[sp] = {"bits": ple_bits, "group_size": ple_gs, "mode": "affine"}

            pb, pq = _compute_ple_embeddings_streaming(
                layers[l_idx]["ple"],
                reader,
                calib_batches,
                quant_bits=ple_bits,
                quant_gs=ple_gs,
                emit_shard=_emit_ple_shard,
            )
            ple_bf16_by_layer[l_idx] = pb
            ple_q_by_layer[l_idx] = pq if pq is not None else pb
            _flush_shard(force_single=False)
            _reset_module_to_empty(layers[l_idx])
            del w_ple_meta
            mx.clear_cache()

    # 3. Stream decoder layers 0..L-1 with 4-stage GPTAQ + W2N/W3N/W4N/W6S/W8S + fp16 scales!
    def _rot_flat(x: mx.array, k_dim: int) -> mx.array:
        x2 = x.reshape(-1, k_dim).astype(mx.float32)
        if hadamard:
            x2 = mx.hadamard_transform(
                x2.reshape(-1, k_dim // sbi.SYM_GROUP_SIZE, sbi.SYM_GROUP_SIZE)
            ).reshape(-1, k_dim)
        return x2

    folded_norms = 0
    for l_idx in range(num_layers):
        t0 = time.perf_counter()
        lyr = layers[l_idx]
        w_l = reader.load_layer(l_idx)
        pfx = f"{lyr_pfx}.{l_idx}"
        lyr.load_weights(_strip_prefix(w_l, pfx), strict=False)
        mx.eval(lyr.parameters())

        # Classify linears & switch_mlps in this layer
        lin_targets: list[tuple[str, str, int, int, int]] = []
        sw_targets: list[tuple[str, str, int, int, int, int]] = []
        bits_map: dict[str, int] = {}
        for sp, mod in lyr.named_modules():
            if not sp:
                continue
            full_path = f"{pfx}.{sp}"
            if isinstance(mod, nn.Linear):
                out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                if in_d % sbi.SYM_GROUP_SIZE != 0 or out_d < 64:
                    continue
                if any(m in sp for m in ("hyper_connection", "shared_expert_gate")):
                    continue
                if sp.endswith(".gate") or sp == "mlp.gate":
                    continue
                b = (
                    int(bit_plan[full_path])
                    if bit_plan is not None and full_path in bit_plan
                    else (
                        mlp_bits
                        if sbi._is_mlp_body_path(full_path, num_layers)
                        else dense_bits
                    )
                )
                lin_targets.append((sp, full_path, out_d, in_d, b))
                bits_map[sp] = b
            elif sbi._is_switch_linear_module(mod) and hasattr(mod, "weight") and mod.weight.ndim == 3:
                E, out_d, in_d = (
                    int(mod.weight.shape[0]),
                    int(mod.weight.shape[1]),
                    int(mod.weight.shape[2]),
                )
                if in_d % sbi.SYM_GROUP_SIZE != 0 or out_d < 64:
                    continue
                b = (
                    int(bit_plan[full_path])
                    if bit_plan is not None and full_path in bit_plan
                    else mlp_bits
                )
                sw_targets.append((sp, full_path, E, out_d, in_d, b))

        # Foldable RMSNorm scaling on dense <=4-bit norm groups (Qwen3.8)
        if family != "qwen4_exp" and fold_norms_max_bits > 0 and bits_map:
            fa_m0, ssm_m0 = _make_masks(family, lm_model, H_q[0])
            is_lin0 = bool(getattr(lyr, "is_linear", False))
            lmask0 = ssm_m0 if is_lin0 else fa_m0
            pos0 = None if is_lin0 else _make_position_ids(H_q[0])
            folded_norms += sbi._apply_foldable_rmsnorm_scaling(
                lyr,
                H_q,
                (lmask0, None),
                {"position_ids": pos0} if pos0 is not None else {},
                bits_map,
                hadamard=hadamard,
                max_bits=fold_norms_max_bits,
            )

        # Group dense linears by topological stage 0..3
        by_stage: dict[int, list[tuple[str, str, int, int, int]]] = {0: [], 1: [], 2: [], 3: []}
        for t in lin_targets:
            by_stage[sbi._gptaq_stage_index(t[0])].append(t)
        stages = [by_stage[k] for k in (0, 1, 2, 3) if by_stage[k]]

        mods_map = dict(lyr.named_modules())
        bf16_linears = {t[0]: mods_map[t[0]] for t in lin_targets}
        quantized_done: dict[str, nn.Module] = {}
        H_bf16_next: list[mx.array] = []

        # Helper to capture inputs on layer l_idx
        def _cap_batch(
            subpaths: list[str], h_in: mx.array, ids: mx.array, ple_o: mx.array | None
        ) -> tuple[mx.array, dict[str, mx.array]]:
            buf: dict[str, mx.array] = {}
            hooked: list[tuple[nn.Module, type]] = []
            cur_mods = dict(lyr.named_modules())
            for sp in subpaths:
                m = cur_mods.get(sp)
                if m is None:
                    continue
                base = type(m)
                hcls = sbi._CAP_IN_SUBCLASSES.get(base)
                if hcls is None:
                    hcls = type(f"SymCap{base.__name__}", (sbi._SymCaptureInputHook, base), {})
                    sbi._CAP_IN_SUBCLASSES[base] = hcls
                object.__setattr__(m, "_sym_cap_buf", buf)
                object.__setattr__(m, "_sym_cap_key", sp)
                m.__class__ = hcls
                hooked.append((m, base))
            fa_m, ssm_m = _make_masks(family, lm_model, h_in)
            try:
                out = _run_layer_forward(family, lyr, h_in, ids, fa_m, ssm_m, ple_override=ple_o)
            finally:
                for m, base in hooked:
                    m.__class__ = base
            return out, buf

        # 3a. Dense linear 4-stage GPTAQ (single BF16 pass caches all stage inputs!)
        need_asym = any(
            float(a_map.get(t[4], 0.0)) > 0.0 for t in lin_targets
        )
        all_lin_subpaths = [t[0] for t in lin_targets]
        bf16_stage_bufs: list[dict[str, mx.array]] = []
        if need_asym and all_lin_subpaths:
            for bi, ids in enumerate(calib_batches):
                ple_b = ple_bf16_by_layer[l_idx][bi] if l_idx in ple_bf16_by_layer else None
                hb_out, buf_b = _cap_batch(all_lin_subpaths, H_bf16[bi], ids, ple_b)
                mx.eval(hb_out, *buf_b.values())
                H_bf16_next.append(hb_out)
                bf16_stage_bufs.append(buf_b)

        for st_idx, st in enumerate(stages):
            st_subpaths = [t[0] for t in st]
            h_qq: dict[str, mx.array] = {}
            h_qb: dict[str, mx.array] = {}
            counts: dict[str, int] = {}
            for bi, ids in enumerate(calib_batches):
                ple_q = ple_q_by_layer[l_idx][bi] if l_idx in ple_q_by_layer else None
                _, buf_q = _cap_batch(st_subpaths, H_q[bi], ids, ple_q)
                buf_b = bf16_stage_bufs[bi] if bf16_stage_bufs else {}
                for sp, _, _, in_d, b_st in st:
                    if sp not in buf_q:
                        continue
                    xq = _rot_flat(buf_q[sp], in_d)
                    g_qq = xq.T @ xq
                    if sp in buf_b and float(a_map.get(b_st, 0.0)) > 0.0:
                        xb = _rot_flat(buf_b[sp], in_d)
                        g_qb = xq.T @ xb
                        mx.eval(g_qq, g_qb)
                    else:
                        g_qb = g_qq
                        mx.eval(g_qq)
                    if sp not in h_qq:
                        h_qq[sp] = g_qq
                        h_qb[sp] = g_qb
                        counts[sp] = int(xq.shape[0])
                    else:
                        h_qq[sp] = h_qq[sp] + g_qq
                        h_qb[sp] = h_qb[sp] + g_qb
                        counts[sp] += int(xq.shape[0])
                        mx.eval(h_qq[sp], h_qb[sp])
                del buf_q
            if bf16_stage_bufs:
                for sp in st_subpaths:
                    for bdict in bf16_stage_bufs:
                        bdict.pop(sp, None)

            for sp, full_path, out_d, in_d, bits in st:
                lin = bf16_linears[sp]
                dt_w = lin.weight.dtype if lin.weight.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
                w_typed = lin.weight.astype(dt_w)
                h_reg = asym_rhs = None
                if sp in h_qq:
                    cnt = float(max(1, counts[sp]))
                    raw_qq = h_qq[sp] / cnt
                    raw_qb = h_qb[sp] / cnt
                    base_shrink = float(s_map.get(bits, 1.0))
                    eff_shrink = max(base_shrink, 2.0) if in_d >= 8192 else base_shrink
                    h_reg = sbi._shrink_sym_gram(raw_qq, eff_shrink)
                    alpha = float(a_map.get(bits, 0.0))
                    if alpha > 0.0:
                        wf = w_typed.astype(mx.float32).reshape(
                            out_d, in_d // sbi.SYM_GROUP_SIZE, sbi.SYM_GROUP_SIZE
                        )
                        if hadamard:
                            wf = mx.hadamard_transform(wf)
                        diff_bq = raw_qb.astype(mx.float32).T - raw_qq.astype(mx.float32)
                        asym_rhs = alpha * (wf.reshape(out_d, in_d) @ diff_bq)
                packed, scales = sbi.pack_sym_weights(
                    w_typed,
                    bits,
                    hadamard=hadamard,
                    mse_clip=mse_clip,
                    hessian=h_reg,
                    asym_rhs=asym_rhs,
                    scale_dtype=scale_dtype,
                )
                has_bias = "bias" in lin and lin.bias is not None
                sc_dt = scales.dtype
                sym = sbi.SymBlockLinear(
                    in_d,
                    out_d,
                    bits=bits,
                    hadamard=hadamard,
                    bias=has_bias,
                    dtype=sc_dt,
                )
                sym.weight = packed
                sym.scales = scales
                if has_bias:
                    sym.bias = lin.bias.astype(dt_w)
                mx.eval(sym.weight, sym.scales)
                sbi._set_submodule(lyr, sp, sym)
                quantized_done[sp] = sym
                layer_specs[full_path] = {
                    "bits": bits,
                    "hadamard": hadamard,
                    "in_dims": in_d,
                    "out_dims": out_d,
                    "bias": has_bias,
                    "dtype": "float16" if sc_dt == mx.float16 else "bfloat16",
                }
            del h_qq, h_qb
            mx.clear_cache()

        # 3b. Routed MoE SwitchLinear GPTAQ (Qwen4-35B-A3B, 256 experts batched!)
        if sw_targets:
            mlp_mod = lyr["mlp"]
            sw_glu = mlp_mod.switch_mlp
            E_cnt = int(sw_glu.gate_proj.weight.shape[0])
            K_in = int(sw_glu.gate_proj.weight.shape[2])
            K_mid = int(sw_glu.down_proj.weight.shape[2])
            N_out = int(sw_glu.down_proj.weight.shape[1])

            # Capture MLP input (BF16 & Q) to compute router indices & per-expert Grams
            h_in_qq = [mx.zeros((K_in, K_in), dtype=mx.float32) for _ in range(E_cnt)]
            h_in_qb = [mx.zeros((K_in, K_in), dtype=mx.float32) for _ in range(E_cnt)]
            c_in = [0] * E_cnt
            h_in_shared = mx.zeros((K_in, K_in), dtype=mx.float32)
            c_in_tot = 0

            # Capture mlp inputs via mlp.gate hook
            mlp_bf16_ins: list[mx.array] = []
            mlp_q_ins: list[mx.array] = []
            capture_bf16_next = not H_bf16_next
            for bi, ids in enumerate(calib_batches):
                if quantized_done:
                    for sp0 in quantized_done:
                        sbi._set_submodule(lyr, sp0, bf16_linears[sp0])
                ple_b = ple_bf16_by_layer[l_idx][bi] if l_idx in ple_bf16_by_layer else None
                hb_out, buf_b = _cap_batch(["mlp.gate"], H_bf16[bi], ids, ple_b)
                if capture_bf16_next:
                    mx.eval(hb_out)
                    H_bf16_next.append(hb_out)
                mlp_bf16_ins.append(buf_b["mlp.gate"])
                if quantized_done:
                    for sp0, qm in quantized_done.items():
                        sbi._set_submodule(lyr, sp0, qm)
                ple_q = ple_q_by_layer[l_idx][bi] if l_idx in ple_q_by_layer else None
                _, buf_q = _cap_batch(["mlp.gate"], H_q[bi], ids, ple_q)
                mlp_q_ins.append(buf_q["mlp.gate"])

            # Accumulate per-expert (H_in_qq, H_in_qb) for gate_proj & up_proj
            for xb_raw, xq_raw in zip(mlp_bf16_ins, mlp_q_ins):
                gates_q = mx.softmax(mlp_mod.gate(xq_raw), axis=-1, precise=True)
                inds = mx.argpartition(gates_q, kth=-mlp_mod.top_k, axis=-1)[..., -mlp_mod.top_k :]
                xq_rot = _rot_flat(xq_raw, K_in)
                xb_rot = _rot_flat(xb_raw, K_in)
                h_in_shared = h_in_shared + (xq_rot.T @ xq_rot)
                c_in_tot += int(xq_rot.shape[0])
                mx.eval(h_in_shared, inds, xq_rot, xb_rot)
                inds_flat = inds.reshape(-1, mlp_mod.top_k)
                # Group tokens by expert via numpy argsort (fast CPU index partition!)
                import numpy as np

                idx_np = np.asarray(inds_flat)
                tok_ids, _ = np.nonzero(np.ones_like(idx_np))
                exp_ids = idx_np.reshape(-1)
                order = np.argsort(exp_ids, kind="stable")
                exp_sorted = exp_ids[order]
                tok_sorted = tok_ids[order]
                uniq_e, starts, cnts = np.unique(exp_sorted, return_index=True, return_counts=True)
                for ue, st_i, cn_i in zip(uniq_e.tolist(), starts.tolist(), cnts.tolist()):
                    t_idx = mx.array(tok_sorted[st_i : st_i + cn_i], dtype=mx.int32)
                    xe_q = mx.take(xq_rot, t_idx, axis=0)
                    xe_b = mx.take(xb_rot, t_idx, axis=0)
                    h_in_qq[ue] = h_in_qq[ue] + (xe_q.T @ xe_q)
                    h_in_qb[ue] = h_in_qb[ue] + (xe_q.T @ xe_b)
                    c_in[ue] += cn_i
                mx.eval(*h_in_qq, *h_in_qb)
            h_in_shared = h_in_shared / float(max(1, c_in_tot))
            mx.eval(h_in_shared)

            # Quantize switch_mlp.gate_proj and switch_mlp.up_proj
            sw_map = {t[0]: t for t in sw_targets}
            orig_gate_w = sw_glu.gate_proj.weight
            orig_up_w = sw_glu.up_proj.weight
            for sp_name, orig_w in (
                ("mlp.switch_mlp.gate_proj", orig_gate_w),
                ("mlp.switch_mlp.up_proj", orig_up_w),
            ):
                if sp_name not in sw_map:
                    continue
                _, full_path, E_c, out_d, in_d, bits = sw_map[sp_name]
                pw, sc = _pack_batched_experts_v4(
                    orig_w,
                    bits,
                    h_in_qq,
                    h_in_qb,
                    c_in,
                    h_in_shared,
                    hadamard=hadamard,
                    mse_clip=mse_clip,
                    alpha=float(a_map.get(bits, 0.5)),
                    shrink=float(s_map.get(bits, 1.0)),
                    scale_dtype=scale_dtype,
                )
                sw_mod = sbi.SymSwitchLinear(
                    in_d, out_d, E_c, bits=bits, hadamard=hadamard, dtype=sc.dtype
                )
                sw_mod.weight = pw
                sw_mod.scales = sc
                sbi._set_submodule(lyr, sp_name, sw_mod)
                switch_specs[full_path] = {
                    "bits": bits,
                    "hadamard": hadamard,
                    "in_dims": in_d,
                    "out_dims": out_d,
                    "num_experts": E_c,
                    "bias": False,
                    "dtype": "float16" if sc.dtype == mx.float16 else "bfloat16",
                }
            del h_in_qq, h_in_qb, h_in_shared
            mx.clear_cache()

            # Stage 3 for switch_mlp.down_proj: compute per-expert SwiGLU activations (BF16 vs Q)
            sp_down = "mlp.switch_mlp.down_proj"
            if sp_down in sw_map:
                _, full_path, E_c, out_d, in_d, bits = sw_map[sp_down]
                h_d_qq = [mx.zeros((K_mid, K_mid), dtype=mx.float32) for _ in range(E_cnt)]
                h_d_qb = [mx.zeros((K_mid, K_mid), dtype=mx.float32) for _ in range(E_cnt)]
                c_d = [0] * E_cnt
                h_d_shared = mx.zeros((K_mid, K_mid), dtype=mx.float32)
                c_d_tot = 0
                for xb_raw, xq_raw in zip(mlp_bf16_ins, mlp_q_ins):
                    gates_q = mx.softmax(mlp_mod.gate(xq_raw), axis=-1, precise=True)
                    inds = mx.argpartition(gates_q, kth=-mlp_mod.top_k, axis=-1)[..., -mlp_mod.top_k :]
                    # Quantized gate/up outputs
                    xq_exp = mx.expand_dims(xq_raw, (-2, -3))
                    q_up = sw_glu.up_proj(xq_exp, inds, sorted_indices=False).squeeze(-2)
                    q_gate = sw_glu.gate_proj(xq_exp, inds, sorted_indices=False).squeeze(-2)
                    act_q = sw_glu.activation(q_up, q_gate)
                    # BF16 gate/up outputs for exact asymmetric GPTAQ target
                    xb_exp = mx.expand_dims(xb_raw, (-2, -3))
                    b_up = mx.gather_mm(
                        xb_exp, orig_up_w.swapaxes(-1, -2), rhs_indices=inds, sorted_indices=False
                    ).squeeze(-2)
                    b_gate = mx.gather_mm(
                        xb_exp, orig_gate_w.swapaxes(-1, -2), rhs_indices=inds, sorted_indices=False
                    ).squeeze(-2)
                    act_b = sw_glu.activation(b_up, b_gate)

                    aq_rot = _rot_flat(act_q, K_mid)
                    ab_rot = _rot_flat(act_b, K_mid)
                    h_d_shared = h_d_shared + (aq_rot.T @ aq_rot)
                    c_d_tot += int(aq_rot.shape[0])
                    mx.eval(h_d_shared, inds, aq_rot, ab_rot)
                    import numpy as np

                    exp_ids = np.asarray(inds).reshape(-1)
                    order = np.argsort(exp_ids, kind="stable")
                    exp_sorted = exp_ids[order]
                    uniq_e, starts, cnts = np.unique(exp_sorted, return_index=True, return_counts=True)
                    for ue, st_i, cn_i in zip(uniq_e.tolist(), starts.tolist(), cnts.tolist()):
                        r_idx = mx.array(order[st_i : st_i + cn_i], dtype=mx.int32)
                        ae_q = mx.take(aq_rot, r_idx, axis=0)
                        ae_b = mx.take(ab_rot, r_idx, axis=0)
                        h_d_qq[ue] = h_d_qq[ue] + (ae_q.T @ ae_q)
                        h_d_qb[ue] = h_d_qb[ue] + (ae_q.T @ ae_b)
                        c_d[ue] += cn_i
                    mx.eval(*h_d_qq, *h_d_qb)
                h_d_shared = h_d_shared / float(max(1, c_d_tot))
                mx.eval(h_d_shared)

                pw, sc = _pack_batched_experts_v4(
                    sw_glu.down_proj.weight,
                    bits,
                    h_d_qq,
                    h_d_qb,
                    c_d,
                    h_d_shared,
                    hadamard=hadamard,
                    mse_clip=mse_clip,
                    alpha=float(a_map.get(bits, 0.5)),
                    shrink=float(s_map.get(bits, 1.0)),
                    scale_dtype=scale_dtype,
                )
                sw_down = sbi.SymSwitchLinear(
                    in_d, out_d, E_c, bits=bits, hadamard=hadamard, dtype=sc.dtype
                )
                sw_down.weight = pw
                sw_down.scales = sc
                sbi._set_submodule(lyr, sp_down, sw_down)
                switch_specs[full_path] = {
                    "bits": bits,
                    "hadamard": hadamard,
                    "in_dims": in_d,
                    "out_dims": out_d,
                    "num_experts": E_c,
                    "bias": False,
                    "dtype": "float16" if sc.dtype == mx.float16 else "bfloat16",
                }
                del h_d_qq, h_d_qb, h_d_shared
            del orig_gate_w, orig_up_w, mlp_bf16_ins, mlp_q_ins
            mx.clear_cache()

        # 3c. Advance H_q through the quantized layer l_idx
        H_q_next: list[mx.array] = []
        for bi, ids in enumerate(calib_batches):
            fa_m, ssm_m = _make_masks(family, lm_model, H_q[bi])
            ple_q = ple_q_by_layer[l_idx][bi] if l_idx in ple_q_by_layer else None
            hq_out = _run_layer_forward(family, lyr, H_q[bi], ids, fa_m, ssm_m, ple_override=ple_q)
            mx.eval(hq_out)
            H_q_next.append(hq_out)
        H_bf16 = H_bf16_next if H_bf16_next else H_q_next
        H_q = H_q_next

        # 3d. Emit all quantized & non-quantized tensors of layer l_idx to output shard!
        sym_subpaths = {k[len(pfx) + 1 :] for k in layer_specs if k.startswith(pfx + ".")} | {
            k[len(pfx) + 1 :] for k in switch_specs if k.startswith(pfx + ".")
        }
        for sp_k, arr in tree_flatten(lyr.parameters()):
            if "ngram_embedding.shards" in sp_k:
                continue  # already emitted during PLE streaming
            full_k = f"{pfx}.{sp_k}"
            mod_sp = sp_k.rsplit(".", 1)[0] if "." in sp_k else ""
            # Quantize Qwen4 hyper_connection weights to MLX 8-bit like oQ4e-mtp for compactness
            if (
                sp_k.endswith(".weight")
                and mod_sp not in sym_subpaths
                and "hyper_connection" in sp_k
                and arr.ndim == 2
                and int(arr.shape[-1]) % 64 == 0
            ):
                _emit_mlx_q(f"{pfx}.{mod_sp}", arr, 8, 64)
            else:
                _emit(full_k, arr)

        # Free layer l_idx RAM!
        _reset_module_to_empty(lyr)
        del w_l, bf16_linears, quantized_done
        mx.clear_cache()
        if emit_progress and (
            l_idx == 0 or (l_idx + 1) % 4 == 0 or l_idx == num_layers - 1
        ):
            base_pct = 35.0 if resolved_bpw is not None else 10.0
            pct = base_pct + (88.0 - base_pct) * ((l_idx + 1) / max(1, num_layers))
            emit_progress(
                "quantizing",
                pct,
                f"V4 GPTAQ layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.2f}s)",
            )

    # 4. Tail: norm / hyper_connection_mixer + lm_head (SymBlockLinear with real H_final GPTAQ!)
    tail_w = reader.load_tail()
    if family == "qwen4_exp":
        hc_pfx = "language_model.model.hyper_connection_mixer"
        lm_model.hyper_connection_mixer.load_weights(_strip_prefix(tail_w, hc_pfx), strict=True)
        mx.eval(lm_model.hyper_connection_mixer.parameters())
        for sp_k, arr in tree_flatten(lm_model.hyper_connection_mixer.parameters()):
            full_k = f"{hc_pfx}.{sp_k}"
            if sp_k.endswith(".weight") and arr.ndim == 2 and int(arr.shape[-1]) % 64 == 0:
                _emit_mlx_q(full_k[: -len(".weight")], arr, 8, 64)
            else:
                _emit(full_k, arr)
        H_final_b = [lm_model.hyper_connection_mixer(h) for h in H_bf16]
        H_final_q = [lm_model.hyper_connection_mixer(h) for h in H_q]
        _reset_module_to_empty(lm_model.hyper_connection_mixer)
    else:
        norm_pfx = "language_model.model.norm" if hasattr(model, "language_model") else "model.norm"
        lm_model.norm.load_weights(_strip_prefix(tail_w, norm_pfx), strict=True)
        mx.eval(lm_model.norm.parameters())
        for sp_k, arr in tree_flatten(lm_model.norm.parameters()):
            _emit(f"{norm_pfx}.{sp_k}", arr)
        H_final_b = [lm_model.norm(h) for h in H_bf16]
        H_final_q = [lm_model.norm(h) for h in H_q]
        _reset_module_to_empty(lm_model.norm)

    head_pfx = "language_model.lm_head" if "language_model.lm_head.weight" in tail_w else "lm_head"
    w_head = tail_w[f"{head_pfx}.weight"]
    out_d_h, in_d_h = int(w_head.shape[0]), int(w_head.shape[1])
    if lm_head_bits in sbi.SYM_SUPPORTED_BITS and in_d_h % sbi.SYM_GROUP_SIZE == 0 and out_d_h % 64 == 0:
        if emit_progress:
            emit_progress(
                "quantizing",
                90.0,
                f"Quantizing lm_head as SymBlockLinear W{lm_head_bits}S + full-H refit...",
            )
        h_qq = mx.zeros((in_d_h, in_d_h), dtype=mx.float32)
        h_qb = mx.zeros((in_d_h, in_d_h), dtype=mx.float32)
        cnt = 0
        for hb, hq in zip(H_final_b, H_final_q):
            xq = _rot_flat(hq, in_d_h)
            xb = _rot_flat(hb, in_d_h)
            h_qq = h_qq + (xq.T @ xq)
            h_qb = h_qb + (xq.T @ xb)
            cnt += int(xq.shape[0])
            mx.eval(h_qq, h_qb)
        raw_qq = h_qq / float(max(1, cnt))
        raw_qb = h_qb / float(max(1, cnt))
        h_reg = sbi._shrink_sym_gram(raw_qq, sbi._DEFAULT_GPTAQ_SHRINK.get(lm_head_bits, 3.0))
        alpha_h = float(sbi._DEFAULT_GPTAQ_ALPHA.get(lm_head_bits, 0.0))
        # Chunk lm_head along vocab rows (32768 rows at a time) so GPU CD uses <2 GB RAM!
        pw_parts: list[mx.array] = []
        sc_parts: list[mx.array] = []
        diff_bq = raw_qb.astype(mx.float32).T - raw_qq.astype(mx.float32) if alpha_h > 0.0 else None
        for r0 in range(0, out_d_h, 32768):
            r1 = min(out_d_h, r0 + 32768)
            wc = w_head[r0:r1]
            ar = None
            if diff_bq is not None:
                wf = wc.astype(mx.float32).reshape(r1 - r0, in_d_h // sbi.SYM_GROUP_SIZE, sbi.SYM_GROUP_SIZE)
                if hadamard:
                    wf = mx.hadamard_transform(wf)
                ar = alpha_h * (wf.reshape(r1 - r0, in_d_h) @ diff_bq)
            pw_c, sc_c = sbi.pack_sym_weights(
                wc,
                lm_head_bits,
                hadamard=hadamard,
                mse_clip=mse_clip,
                hessian=h_reg,
                asym_rhs=ar,
                scale_dtype=scale_dtype,
            )
            mx.eval(pw_c, sc_c)
            pw_parts.append(pw_c)
            sc_parts.append(sc_c)
        pw_h = mx.contiguous(mx.concatenate(pw_parts, axis=0))
        sc_h = mx.contiguous(mx.concatenate(sc_parts, axis=0))
        _emit(f"{head_pfx}.weight", pw_h)
        _emit(f"{head_pfx}.scales", sc_h)
        layer_specs[head_pfx] = {
            "bits": lm_head_bits,
            "hadamard": hadamard,
            "in_dims": in_d_h,
            "out_dims": out_d_h,
            "bias": False,
            "dtype": "float16" if sc_h.dtype == mx.float16 else "bfloat16",
        }
    elif lm_head_bits > 0:
        _emit_mlx_q(head_pfx, w_head, lm_head_bits, 64)
    else:
        _emit(f"{head_pfx}.weight", w_head)
    del tail_w, H_bf16, H_q, H_final_b, H_final_q
    mx.clear_cache()

    # 5. Vision tower (compact MLX quantized for VLM compatibility)
    vis_w = reader.load_vision()
    for k, arr in vis_w.items():
        if (
            vision_bits > 0
            and k.endswith(".weight")
            and arr.ndim == 2
            and int(arr.shape[-1]) % 64 == 0
            and int(arr.shape[0]) >= 64
        ):
            _emit_mlx_q(k[: -len(".weight")], arr, vision_bits, 64)
        else:
            _emit(k, arr)
    del vis_w
    mx.clear_cache()

    # 6. MTP draft head (if preserved)
    if preserve_mtp:
        mtp_w = reader.load_mtp_raw()
        for k, arr in mtp_w.items():
            if mtp_bits > 0 and k.endswith("experts.gate_up_proj") and arr.ndim == 3 and int(arr.shape[-1]) % 64 == 0:
                base_pfx = k[: -len("experts.gate_up_proj")] + "switch_mlp"
                gate_w, up_w = mx.split(arr, 2, axis=-2)
                _emit_mlx_q(f"{base_pfx}.gate_proj", gate_w, mtp_bits, 64)
                _emit_mlx_q(f"{base_pfx}.up_proj", up_w, mtp_bits, 64)
            elif mtp_bits > 0 and k.endswith("experts.down_proj") and arr.ndim == 3 and int(arr.shape[-1]) % 64 == 0:
                base_pfx = k[: -len("experts.down_proj")] + "switch_mlp"
                _emit_mlx_q(f"{base_pfx}.down_proj", arr, mtp_bits, 64)
            elif (
                mtp_bits > 0
                and k.endswith(".weight")
                and arr.ndim in (2, 3)
                and int(arr.shape[-1]) % 64 == 0
                and int(arr.shape[-2]) >= 64
            ):
                _emit_mlx_q(k[: -len(".weight")], arr, mtp_bits, 64)
            else:
                _emit(k, arr)
        del mtp_w
        mx.clear_cache()

    if emit_progress:
        emit_progress("saving", 95.0, "Finalizing checkpoint shards...")
    _flush_shard(force_single=(len(out_shards) == 0))
    if len(out_shards) > 1:
        final_map: dict[str, str] = {}
        rename_map: dict[str, str] = {}
        for idx, tmp_name in enumerate(out_shards, start=1):
            final_name = f"model-{idx:05d}-of-{len(out_shards):05d}.safetensors"
            (out_path / tmp_name).rename(out_path / final_name)
            rename_map[tmp_name] = final_name
        for k, tmp_name in weight_map.items():
            final_map[k] = rename_map[tmp_name]
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": final_map},
                indent=2,
            )
            + "\n"
        )

    has_mlx_q = len(mlx_quant_meta) > 3
    quant_config: dict[str, Any] = {
        "quant_method": sbi.SYM_QUANT_METHOD,
        "group_size": sbi.SYM_GROUP_SIZE,
        "preset": preset,
        "hadamard": hadamard,
        "mse_clip": mse_clip,
        "a8_min_tokens": sbi._DEFAULT_A8_MIN_TOKENS,
        "asymmetric_gptaq": True,
        "folded_norms": folded_norms,
        "is_vlm": resolved_vlm,
        "preserve_mlx_quantization": has_mlx_q,
        "preserve_mtp": bool(preserve_mtp),
        "layers": layer_specs,
    }
    if resolved_bpw is not None:
        quant_config["target_bpw"] = resolved_bpw
    if switch_specs:
        quant_config["switch_layers"] = switch_specs
    if has_mlx_q:
        config["quantization"] = mlx_quant_meta
    else:
        config.pop("quantization", None)
    if not preserve_mtp:
        sbi._strip_mtp_config_keys(config)
    config["quantization_config"] = quant_config
    (out_path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    del model, reader
    gc.collect()
    mx.clear_cache()
    return quant_config
