# Copyright © 2025 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace

from mlx_lm.models import deepseek_v32 as _up
from mlx_lm.models.rope_utils import initialize_rope
from .kernels import fast as glm_fast
from .sparse_mla import (
    fused_indexer_scores,
    fused_index_score_reduce,
)
from .switch_layers import SwitchGLU


def _use_load_fused_wk_weights_proj(args) -> bool:
    if getattr(args, "model_type", None) != "glm_moe_dsa":
        return False
    quantization = getattr(args, "quantization", None)
    if not isinstance(quantization, dict):
        return False

    def resolved_spec(name):
        spec = quantization.get(name, quantization)
        return spec if isinstance(spec, dict) else {}

    def is_indexer_q8(name):
        spec = resolved_spec(name)
        return (
            spec.get("bits") == 8
            and spec.get("group_size") == 64
            and spec.get("mode", "affine") == "affine"
        )

    prefixes = []
    indexer_types = getattr(args, "indexer_types", None) or []
    num_hidden_layers = int(getattr(args, "num_hidden_layers", 0) or 0)
    for layer_idx, indexer_type in enumerate(indexer_types[:num_hidden_layers]):
        if indexer_type == "full":
            prefixes.append(f"model.layers.{layer_idx}.self_attn.indexer")

    # Preserved MTP checkpoints use runtime mtp.* paths. Include explicit MTP
    # specs when present, but do not treat their absence as the global default:
    # third-party dynamic checkpoints can omit nextn overrides and recover them
    # from tensor shapes later in sanitize (issue #2326).
    for key in quantization:
        if key.startswith("mtp.") and ".block.self_attn.indexer." in key:
            prefix, projection = key.rsplit(".", 1)
            if projection in ("wq_b", "wk", "weights_proj"):
                prefixes.append(prefix)

    prefixes = sorted(set(prefixes))
    if not prefixes:
        return False

    paths = [
        f"{prefix}.{projection}"
        for prefix in prefixes
        for projection in ("wq_b", "wk", "weights_proj")
    ]
    q8_paths = [path for path in paths if is_indexer_q8(path)]
    if not q8_paths:
        return False
    if len(q8_paths) != len(paths):
        offenders = [
            (
                path,
                resolved_spec(path).get("bits"),
                resolved_spec(path).get("group_size"),
                resolved_spec(path).get("mode", "affine"),
            )
            for path in paths
            if not is_indexer_q8(path)
        ]
        detail = ", ".join(
            f"{path}={bits}-bit/gs{group_size}/{mode}"
            for path, bits, group_size, mode in offenders[:4]
        )
        raise ValueError(
            "Invalid GLM DSA indexer quantization: Q8 fusion requires every "
            "full-indexer projection to use 8-bit affine quantization with "
            f"group_size=64; found {detail}"
        )
    return True


def _dequant_mla_proj_mode(args) -> str:
    return "0"


def _use_glm_moe_fused_gate_up(args) -> bool:
    return getattr(args, "model_type", None) == "glm_moe_dsa"


def _use_glm_shared_fused_gate_up(args) -> bool:
    return False


def _use_glm_moe_weighted_sum(args) -> bool:
    return getattr(args, "model_type", None) == "glm_moe_dsa"


def _use_glm_moe_inverse_scatter(args) -> bool:
    return getattr(args, "model_type", None) == "glm_moe_dsa"


ModelArgs = _up.ModelArgs
group_expert_select = _up.group_expert_select
MoEGate = _up.MoEGate


def _fuse_proj_pair(weights: dict, prefix: str, a_name: str, b_name: str, out_name: str, *, axis: int) -> None:
    for suffix in ("weight", "scales", "biases"):
        a_key = f"{prefix}.{a_name}.{suffix}"
        b_key = f"{prefix}.{b_name}.{suffix}"
        if a_key in weights and b_key in weights:
            weights[f"{prefix}.{out_name}.{suffix}"] = mx.concatenate(
                [weights.pop(a_key), weights.pop(b_key)], axis=axis
            )


# Decode-shaped multi-row forwards (MTP draft verify, L = depth clamp 8 + 1
# rows at most) must not enter the prefill-shaped fused scores kernel: its
# grid is sized for many query rows, runs ~5x slower than the plain matmul +
# fused reduce at tiny L, and the gap grows with context length (~3 ms per
# indexer layer at 128k). Below this floor the s > 1 scoring falls through to
# the q @ k.T + fused_index_score_reduce path, whose causal fill uses the
# same decode offsets. 16 mirrors the sdpa256/fa256 prefill-routing floors.
_FUSED_SCORES_MIN_S = 16


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.hidden_size
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.qk_rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.wq_b = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.load_fused_wk_weights_proj = _use_load_fused_wk_weights_proj(args)
        if self.load_fused_wk_weights_proj:
            self.wk = None
            self.weights_proj = None
            self.wk_weights_proj = nn.QuantizedLinear(
                self.dim,
                self.head_dim + self.n_heads,
                bias=False,
                group_size=64,
                bits=8,
                mode="affine",
            )
        else:
            self.wk = nn.Linear(self.dim, self.head_dim, bias=False)
            self.weights_proj = nn.Linear(self.dim, self.n_heads, bias=False)
            self.wk_weights_proj = None
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.softmax_scale = self.head_dim**-0.5
        self.weight_scale = self.n_heads**-0.5 * self.softmax_scale
        self._wk_weights_proj_cache = None
        self.default_block_sparse_sdpa = args.model_type == "glm_moe_dsa"
        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=args.indexer_rope_interleave,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def _fused_wk_weights_proj(self, x: mx.array):
        if self.wk_weights_proj is not None:
            out = self.wk_weights_proj(x)
            return mx.split(out, [self.head_dim], axis=-1)

        return None

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any] = None,
    ):
        # Computes top_k indices for attention
        b, s, _ = x.shape
        q = self.wq_b(qr)
        q = q.reshape(b, s, self.n_heads, self.head_dim).swapaxes(1, 2)
        fused_kw = self._fused_wk_weights_proj(x)
        if fused_kw is None:
            k = self.wk(x)
            weights_lh = self.weights_proj(x)
        else:
            k, weights_lh = fused_kw
        k = self.k_norm(k)
        k = mx.reshape(k, (b, 1, s, self.head_dim))

        offset = cache.offset if cache is not None else 0

        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k, _ = cache.update_and_fetch(k, mx.zeros([b, 1, s, 0]))
        if k.shape[2] <= self.index_topk:
            return None
        use_fast_topk = glm_fast.has("dsa_topk_indices")
        sort_exact_topk = True
        bucketed_topk = use_fast_topk and s > 1
        causal_valid_prefix_topk = False
        prefix_topk_rows = 0

        def causal_prefix_topk(prefix_rows: int):
            offset = k.shape[2] - s
            slots = mx.arange(self.index_topk, dtype=mx.uint32).reshape(
                1, 1, 1, self.index_topk
            )
            lengths = mx.arange(prefix_rows, dtype=mx.uint32).reshape(
                1, 1, prefix_rows, 1
            ) + mx.array(offset + 1, dtype=mx.uint32)
            prefix = mx.where(slots < lengths, slots, mx.array(0, dtype=mx.uint32))
            return mx.broadcast_to(prefix, (b, 1, prefix_rows, self.index_topk))

        def finish_topk_indices(indices, prefix_rows: int = 0):
            if indices is not None:
                indices = (
                    mx.sort(indices, axis=-1)
                    if sort_exact_topk and not bucketed_topk
                    else indices
                )
            if prefix_rows > 0:
                if (
                    indices is not None
                    and self.default_block_sparse_sdpa
                ):
                    return indices, None, prefix_rows
                prefix = causal_prefix_topk(prefix_rows)
                return (
                    prefix
                    if indices is None
                    else mx.concatenate([prefix, indices], axis=2)
                )
            return indices

        def select_topk(
            scores, prefix_rows: int = 0, causal_valid_prefix: Optional[bool] = None
        ):
            indices = None
            use_native_topk = (
                use_fast_topk
                and self.index_topk == 2048
                and scores is not None
                and scores.shape[-1] >= 2048
            )
            if use_native_topk:
                indices = glm_fast.dsa_topk_indices(
                    scores,
                    self.index_topk,
                    bucketed=bucketed_topk,
                    causal_valid_prefix=(
                        causal_valid_prefix_topk
                        if causal_valid_prefix is None
                        else causal_valid_prefix
                    ),
                )
            elif scores is not None:
                indices = mx.argpartition(scores, kth=-self.index_topk, axis=-1)[
                    ..., -self.index_topk :
                ]
            return finish_topk_indices(indices, prefix_rows)

        if s == 1:
            # Fused decode scan: one strided pass over the (capacity-backed)
            # K cache view computes the head-summed scores with fp32
            # accumulation — no ensure_row_contiguous copy, no [B,H,1,S]
            # intermediates. Scores come out in the cache dtype and feed the
            # existing select_topk (native radix) unchanged.
            if (
                mask is None
                and glm_fast.has("dsa_decode_scores")
                and self.n_heads == 32
                and self.head_dim == 128
                and q.dtype in (mx.float16, mx.bfloat16)
                and k.dtype == q.dtype
                and k.shape[2] >= 4096
            ):
                w_dec = (weights_lh * self.weight_scale).astype(q.dtype)
                scores = glm_fast.dsa_decode_scores(
                    q, k, w_dec.reshape(b, self.n_heads)
                )
                return select_topk(scores)
            scores = q @ k.swapaxes(-1, -2)
            scores = mx.maximum(scores, 0)
            weights = weights_lh * self.weight_scale
            weights = weights.swapaxes(-1, -2)[..., None]
            scores = scores * weights
            scores = scores.sum(axis=1, keepdims=True)
            if mask is not None:
                scores = mx.where(mask, scores, -float("inf"))
            return select_topk(scores)
        weights_lh = weights_lh * self.weight_scale
        # A causal-only kernel cannot represent per-row left padding. Apply
        # the full batch mask before top-k so padding cannot displace real keys.
        fuse_causal_mask = mask is not None and not hasattr(cache, "left_padding")
        causal_valid_prefix_topk = fuse_causal_mask

        scores = None
        if s >= _FUSED_SCORES_MIN_S and (mask is None or fuse_causal_mask):
            scores_feed_exact_topk = causal_valid_prefix_topk and use_fast_topk
            candidate_prefix_rows = 0
            if use_fast_topk and scores_feed_exact_topk:
                candidate_prefix_rows = min(
                    s, max(0, self.index_topk - (k.shape[2] - s))
                )
            if candidate_prefix_rows == s:
                return select_topk(None, candidate_prefix_rows)
            score_q = q[:, :, candidate_prefix_rows:, :] if candidate_prefix_rows else q
            score_weights = (
                weights_lh[:, candidate_prefix_rows:, :]
                if candidate_prefix_rows
                else weights_lh
            )
            default_chunk_mb = (
                "128" if self.default_block_sparse_sdpa and k.shape[2] <= 65536 else "0"
            )
            chunk_mb = int(default_chunk_mb)
            chunked_topk = None
            if (
                chunk_mb > 0
                and use_fast_topk
                and score_q.shape[2] > 64
            ):
                bytes_per_score = 2
                max_scores = max(1, (chunk_mb * 1024 * 1024) // bytes_per_score)
                chunk_rows = max(64, (max_scores // k.shape[2]) // 64 * 64)
                if chunk_rows < score_q.shape[2]:
                    chunk_indices = []
                    full_q_offset = k.shape[2] - s
                    for row_start in range(0, score_q.shape[2], chunk_rows):
                        row_end = min(score_q.shape[2], row_start + chunk_rows)
                        chunk_scores = fused_indexer_scores(
                            score_q[:, :, row_start:row_end, :],
                            k,
                            score_weights[:, row_start:row_end, :],
                            causal=fuse_causal_mask,
                            causal_q_offset=(
                                full_q_offset + candidate_prefix_rows + row_start
                                if fuse_causal_mask
                                else -1
                            ),
                        )
                        if chunk_scores is None:
                            chunk_indices = []
                            break
                        chunk_indices.append(
                            select_topk(
                                chunk_scores,
                                causal_valid_prefix=False,
                            )
                        )
                    if chunk_indices:
                        chunked_topk = mx.concatenate(chunk_indices, axis=2)
                        return finish_topk_indices(chunked_topk, candidate_prefix_rows)
            if chunked_topk is None:
                scores = fused_indexer_scores(
                    score_q,
                    k,
                    score_weights,
                    causal=fuse_causal_mask,
                    skip_causal_future_store=scores_feed_exact_topk,
                )
            if scores is not None:
                prefix_topk_rows = candidate_prefix_rows

        weights = weights_lh.swapaxes(-1, -2)[..., None]
        head_scores = None
        if scores is None and s > 1:
            head_scores = q @ k.swapaxes(-1, -2)
            scores = fused_index_score_reduce(
                head_scores,
                weights,
                causal=fuse_causal_mask,
            )
        if scores is None:
            if head_scores is None:
                head_scores = q @ k.swapaxes(-1, -2)
            scores = mx.maximum(head_scores, 0)
            scores = scores * weights
            scores = scores.sum(axis=1, keepdims=True)
            fuse_causal_mask = False
        if mask is not None and not fuse_causal_mask:
            scores = mx.where(mask, scores, -float("inf"))
        return select_topk(scores, prefix_topk_rows)


class DeepseekV32Attention(_up.DeepseekV32Attention):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.indexer = Indexer(config)


class DeepseekV32MLP(_up.DeepseekV32MLP):
    def __init__(
        self,
        config: ModelArgs,
        hidden_size: int = None,
        intermediate_size: int = None,
        fused_gate_up: bool = False,
    ):
        super().__init__(config, hidden_size=hidden_size, intermediate_size=intermediate_size)
        if fused_gate_up:
            del self.gate_proj, self.up_proj
            self.gate_up_proj = nn.Linear(
                self.hidden_size, self.intermediate_size * 2, bias=False
            )

    def __call__(self, x):
        if not hasattr(self, "gate_up_proj"):
            return super().__call__(x)
        gate, up = mx.split(self.gate_up_proj(x), [self.intermediate_size], axis=-1)
        return self.down_proj(_up.swiglu(gate, up))


class DeepseekV32MoE(_up.DeepseekV32MoE):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts,
            fused_gate_up=_use_glm_moe_fused_gate_up(config),
            inverse_scatter=_use_glm_moe_inverse_scatter(config),
        )
        if config.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = DeepseekV32MLP(
                config=config,
                intermediate_size=intermediate_size,
                fused_gate_up=_use_glm_shared_fused_gate_up(config),
            )

    def __call__(self, x):
        if not _use_glm_moe_weighted_sum(self.config) or not hasattr(glm_fast, "moe_weighted_sum"):
            return super().__call__(x)
        if self.sharding_group is not None:
            x = _up.sum_gradients(self.sharding_group)(x)
        inds, scores = self.gate(x)
        use_weighted_sum = inds.size >= 64
        y = self.switch_mlp(
            x,
            inds,
            scores=scores if use_weighted_sum else None,
            weighted_sum=use_weighted_sum,
        )
        if y.ndim == x.ndim + 1:
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(x)
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y


class DeepseekV32DecoderLayer(_up.DeepseekV32DecoderLayer):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = DeepseekV32Attention(config)
        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        ):
            self.mlp = DeepseekV32MoE(config)
        else:
            self.mlp = DeepseekV32MLP(config)


class DeepseekV32Model(_up.DeepseekV32Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.layers = [
            DeepseekV32DecoderLayer(config, idx)
            for idx in range(config.num_hidden_layers)
        ]

    @property
    def num_layers(self):
        return len(self.pipeline_layers)


class Model(_up.Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.model = DeepseekV32Model(config)

    def sanitize(self, weights):
        weights = _up.Model.sanitize(self, weights)
        if _use_load_fused_wk_weights_proj(self.args):
            for l in range(self.args.num_hidden_layers):
                prefix = f"model.layers.{l}.self_attn.indexer"
                if f"{prefix}.wk.weight" in weights and f"{prefix}.weights_proj.weight" in weights:
                    _fuse_proj_pair(weights, prefix, "wk", "weights_proj", "wk_weights_proj", axis=0)
                    weights.pop(f"{prefix}.wk.bias", None)
                    weights.pop(f"{prefix}.weights_proj.bias", None)
        if _use_glm_moe_fused_gate_up(self.args):
            for l in range(self.args.num_hidden_layers):
                _fuse_proj_pair(
                    weights,
                    f"model.layers.{l}.mlp.switch_mlp",
                    "gate_proj",
                    "up_proj",
                    "gate_up_proj",
                    axis=1,
                )
        return weights

    def shard(self, group=None):
        group = group or mx.distributed.init()
        n, rank = group.size(), group.rank()
        for layer in self.model.layers:
            layer.self_attn.q_b_proj = _up.shard_linear(layer.self_attn.q_b_proj, "all-to-sharded", group=group)
            layer.self_attn.o_proj = _up.shard_linear(layer.self_attn.o_proj, "sharded-to-all", group=group)
            layer.self_attn.num_heads //= n
            nh = layer.self_attn.num_heads
            sh, eh = rank * nh, rank * nh + nh
            layer.self_attn.embed_q.apply(lambda w: w[sh:eh])
            layer.self_attn.unembed_out.apply(lambda w: w[sh:eh])
            if isinstance(layer.mlp, DeepseekV32MLP):
                for attr, kind in (("gate_proj", "all-to-sharded"), ("down_proj", "sharded-to-all"), ("up_proj", "all-to-sharded")):
                    setattr(layer.mlp, attr, _up.shard_linear(getattr(layer.mlp, attr), kind, group=group))
                continue
            layer.mlp.sharding_group = group
            for proj, attr, kind in (
                (layer.mlp.shared_experts, "gate_proj", "all-to-sharded"),
                (layer.mlp.shared_experts, "up_proj", "all-to-sharded"),
                (layer.mlp.shared_experts, "down_proj", "sharded-to-all"),
                (layer.mlp.switch_mlp, "gate_proj", "all-to-sharded"),
                (layer.mlp.switch_mlp, "up_proj", "all-to-sharded"),
                (layer.mlp.switch_mlp, "down_proj", "sharded-to-all"),
            ):
                if attr == "gate_proj" and hasattr(proj, "gate_up_proj"):
                    kw = {"segments": 2} if proj is layer.mlp.switch_mlp else {}
                    shard_inplace(proj.gate_up_proj, kind, group=group, **kw)
                elif attr == "up_proj" and hasattr(proj, "gate_up_proj"):
                    continue
                else:
                    shard_inplace(getattr(proj, attr), kind, group=group)
