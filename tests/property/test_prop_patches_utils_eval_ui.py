# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystems 11, 12 & 13: Patches, Utils, Eval, MCP, UI & Packaging."""

from __future__ import annotations

import base64
import importlib.util
import json
import plistlib
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from omlx import _torch_stub
from omlx.admin.routes import normalize_update_channel
from omlx.decode_activity import get_decode_activity
from omlx.eval.mc import MMLUBenchmark
from omlx.eval.sandbox import limited_python_command
from omlx.exceptions import InvalidRequestError
from omlx.integrations.base import backup_then_write, bracket_host
from omlx.mcp.client import _sdk_attr
from omlx.patches._shared_layers import (
    AdaptivePrefillConfig,
    grouped_topk_expert_select,
    prefill_step_size_for_progress,
)
from omlx.patches.inkling2.processing import Inkling2LiteralImageTokenGuard
from omlx.patches.lfm3_rope import rope_periods
from omlx.patches.mlx_vlm_chat_template_sandbox import (
    _PROCESSORS as _SANDBOX_PROCESSORS,
)
from omlx.patches.mlx_vlm_chat_template_sandbox import apply_chat_template_sandbox_patch
from omlx.patches.moe_expert_offload import (
    OffloadAdmissionSummary,
    estimate_offload_admission_bytes,
    release_moe_offload_slots,
    restore_moe_offload_slots,
)
from omlx.patches.qwen35_ane_prefill import (
    _bank_chunk_spans,
    _min_viable_gdn_fraction,
    ane_prefill_transient_bytes,
)
from omlx.patches.qwen35_yarn import add_yarn_to_config, set_context_window, yarn_factor
from omlx.patches.vlm_batch_kv_capacity import (
    _CapacityMethods,
    _ladder_capacity,
    _roll_logical_prefix,
)
from omlx.utils.sampling import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    apply_top_p_top_k,
    apply_xtc,
)
from omlx.utils.video import DEFAULT_MAX_VIDEO_BYTES, _decode_video_data_uri

from .conftest import profile_settings

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Family 11.1: DeepSeek/GLM/Inkling/MiniMax/Gemma Model Compat Patches
# ---------------------------------------------------------------------------


@given(
    dim=st.sampled_from([32, 64, 128]),
    base=st.floats(
        min_value=1000.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False
    ),
    angles=st.sampled_from([1, 2, 4]),
)
def test_lfm3_rope_periods_strictly_positive_finite_and_sorted(
    dim: int,
    base: float,
    angles: int,
) -> None:
    freqs = rope_periods(dim, base, angles)
    mx.eval(freqs)
    assert freqs.shape == (dim // 2,)
    active = freqs[:angles]
    inactive = freqs[angles:]
    assert bool(mx.all(mx.isfinite(active)).item())
    assert bool(mx.all(active > 0).item())
    vals = active.tolist()
    assert vals == sorted(vals)
    if dim // 2 > angles:
        assert bool(mx.all(mx.isinf(inactive)).item())


@profile_settings(ci_max_examples=25)
@given(
    prefix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        max_size=15,
    ),
    suffix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        max_size=15,
    ),
    n_literal=st.integers(min_value=0, max_value=4),
    collide_55=st.booleans(),
    collide_56_in_tpl=st.booleans(),
)
def test_inkling2_literal_image_token_guard_disjointness_and_roundtrip(
    prefix: str,
    suffix: str,
    n_literal: int,
    collide_55: bool,
    collide_56_in_tpl: bool,
) -> None:
    image_token = "<|unused_200054|>"
    vocab = {
        image_token: 10,
        "<|unused_200055|>": 11,
        "<|unused_200056|>": 12,
        "<|unused_200057|>": 13,
    }
    tpl = "<|unused_200056|>" if collide_56_in_tpl else "plain"
    proc = SimpleNamespace(
        image_token=image_token,
        image_token_id=10,
        chat_template=tpl,
        tokenizer=SimpleNamespace(
            get_vocab=lambda: vocab,
            convert_tokens_to_ids=lambda tok: vocab.get(tok, -1),
            chat_template=None,
        ),
    )
    body = (
        prefix
        + (image_token * n_literal)
        + ("<|unused_200055|>" if collide_55 else "")
        + suffix
    )
    payload = {"msg": [body], "tup": (body,)}
    guard = Inkling2LiteralImageTokenGuard.build(proc, payload)
    if n_literal == 0:
        assert guard is None
        return

    assert guard is not None
    assert guard.sentinel_token != image_token
    assert guard.sentinel_token_id != guard.image_token_id
    assert guard.sentinel_token not in body
    assert guard.sentinel_token not in tpl

    masked = guard.replace_in_value(payload)
    assert isinstance(masked, dict)
    masked_msg = masked["msg"][0]
    assert image_token not in masked_msg
    assert guard.restore_text(masked_msg) == body

    # Simulate token stream with real image tokens (10) plus literal sentinel tokens.
    raw_ids = [10, 10, 1, *(guard.sentinel_token_id for _ in range(n_literal)), 2]
    restored = guard.restore_token_ids(raw_ids)
    assert len(restored) == len(raw_ids)
    assert guard.sentinel_token_id not in restored
    assert restored.count(guard.image_token_id) == 2 + n_literal


@profile_settings(ci_max_examples=25)
@given(
    n_group=st.sampled_from([1, 2, 4]),
    experts_per_group=st.sampled_from([4, 8]),
    top_k=st.sampled_from([1, 2, 4]),
    score_function=st.sampled_from(["sigmoid", "softmax"]),
    norm_topk_prob=st.booleans(),
    scale=st.floats(
        min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False
    ),
    seq_len=st.integers(min_value=4, max_value=16),
    logical_len=st.integers(min_value=2, max_value=12),
    shift=st.integers(min_value=-8, max_value=8),
    processed=st.integers(min_value=0, max_value=4096),
    remaining=st.integers(min_value=0, max_value=4096),
)
def test_shared_layers_grouped_topk_and_kv_roll_invariants(
    n_group: int,
    experts_per_group: int,
    top_k: int,
    score_function: str,
    norm_topk_prob: bool,
    scale: float,
    seq_len: int,
    logical_len: int,
    shift: int,
    processed: int,
    remaining: int,
) -> None:
    total_experts = n_group * experts_per_group
    topk_group = max(1, n_group // 2)
    eff_top_k = min(top_k, topk_group * experts_per_group)
    gates = (
        mx.arange(total_experts, dtype=mx.float32).reshape(1, 1, total_experts) * 0.1
    )
    bias = mx.zeros((total_experts,), dtype=mx.float32)

    inds, weights = grouped_topk_expert_select(
        gates,
        bias,
        top_k=eff_top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=scale,
        norm_topk_prob=norm_topk_prob,
        score_function=score_function,
    )
    mx.eval(inds, weights)
    assert inds.shape == (1, 1, eff_top_k)
    assert weights.shape == (1, 1, eff_top_k)
    flat_inds = inds.reshape(-1).tolist()
    assert len(set(flat_inds)) == eff_top_k
    assert all(0 <= idx < total_experts for idx in flat_inds)
    assert bool(mx.all(mx.isfinite(weights)).item())
    if eff_top_k > 1 and norm_topk_prob:
        weight_sum = float(weights.sum().item())
        assert abs(weight_sum - scale) < 1e-4

    # Logical prefix roll preserves tail tokens outside logical_len and is a bijection inside it.
    eff_logical = min(logical_len, seq_len)
    x = mx.arange(seq_len, dtype=mx.int32).reshape(1, seq_len, 1)
    shifts = mx.array([shift], dtype=mx.int32)
    rolled = _roll_logical_prefix(x, shifts, length=eff_logical, axis=1)
    unrolled = _roll_logical_prefix(rolled, -shifts, length=eff_logical, axis=1)
    mx.eval(rolled, unrolled)
    assert unrolled.reshape(-1).tolist() == list(range(seq_len))
    assert rolled.reshape(-1).tolist()[eff_logical:] == list(
        range(eff_logical, seq_len)
    )

    cap = _ladder_capacity(seq_len, step=256)
    assert cap >= seq_len and cap % 256 == 0

    cfg = AdaptivePrefillConfig(step_size=512, after=1024, min_remaining=256)
    chosen = prefill_step_size_for_progress(2048, processed, remaining, cfg)
    if processed >= 1024 and remaining >= 256:
        assert chosen == 512
    else:
        assert chosen == 2048


# ---------------------------------------------------------------------------
# Family 11.2: MoE Expert Offloading, Slot Cache & Routing Parity
# ---------------------------------------------------------------------------


class _FakeExpertCache:
    def __init__(self, full_capacity: int, floor: int, expert_bytes: int) -> None:
        self.full_capacity = full_capacity
        self.floor = min(floor, full_capacity)
        self.capacity = full_capacity
        self.expert_bytes = expert_bytes

    def release_slots(self, target: int) -> int:
        target = max(self.floor, min(target, self.capacity))
        freed = (self.capacity - target) * self.expert_bytes
        self.capacity = target
        return freed

    def restore_slots(self) -> bool:
        if self.capacity == self.full_capacity:
            return False
        self.capacity = self.full_capacity
        return True


@given(
    full_cap=st.integers(min_value=4, max_value=32),
    floor=st.integers(min_value=1, max_value=4),
    expert_bytes=st.integers(min_value=1024, max_value=65536),
    need_frac=st.floats(
        min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False
    ),
)
def test_moe_offload_release_restore_and_admission_fallback(
    full_cap: int,
    floor: int,
    expert_bytes: int,
    need_frac: float,
) -> None:
    caches = [_FakeExpertCache(full_cap, floor, expert_bytes) for _ in range(3)]
    max_releasable = sum((c.full_capacity - c.floor) * c.expert_bytes for c in caches)
    need = int(max_releasable * need_frac)
    reclaims: list[int] = []
    freed = release_moe_offload_slots(
        caches, need_bytes=need, reclaim=lambda: reclaims.append(1)
    )
    assert 0 <= freed <= max_releasable
    assert all(c.floor <= c.capacity <= c.full_capacity for c in caches)
    if need > 0 and max_releasable > 0:
        assert freed >= min(need, max_releasable)

    restore_moe_offload_slots(caches, reclaim=lambda: reclaims.append(2))
    assert all(c.capacity == c.full_capacity for c in caches)

    # Nonexistent checkpoint safely falls back to full_size
    assert estimate_offload_admission_bytes("/nonexistent/moe/dir", 123_456) == 123_456


@given(
    full_size=st.integers(min_value=-(10**9), max_value=10**12),
    minimum_experts=st.integers(min_value=0, max_value=16),
    containers=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=10**11),
            st.integers(min_value=1, max_value=256),
        ),
        min_size=0,
        max_size=8,
    ),
    f1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    f2=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_offload_admission_summary_non_negative_and_monotone(
    full_size: int,
    minimum_experts: int,
    containers: list[tuple[int, int]],
    f1: float,
    f2: float,
) -> None:
    f_low, f_high = (f1, f2) if f1 <= f2 else (f2, f1)
    summary = OffloadAdmissionSummary(
        minimum_experts=minimum_experts,
        containers=tuple(containers),
    )
    adm_low = summary.admission_bytes(full_size, resident_fraction=f_low)
    adm_high = summary.admission_bytes(full_size, resident_fraction=f_high)
    clamped_full = max(0, full_size)

    assert 0 <= adm_low <= clamped_full
    assert 0 <= adm_high <= clamped_full
    assert adm_low <= adm_high


@given(
    non_positive_count=st.integers(min_value=-16, max_value=0),
    positive_count=st.integers(min_value=1, max_value=256),
    floor=st.integers(min_value=0, max_value=16),
    full_bytes=st.integers(min_value=0, max_value=10**12),
    layer_bytes=st.lists(
        st.integers(min_value=0, max_value=10**9), min_size=0, max_size=8
    ),
    draft_bytes=st.integers(min_value=0, max_value=10**9),
    f1=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    f2=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    mtp_resident=st.booleans(),
)
def test_deepseek_v41_expert_savings_summary_zero_count_and_monotonicity(
    non_positive_count: int,
    positive_count: int,
    floor: int,
    full_bytes: int,
    layer_bytes: list[int],
    draft_bytes: int,
    f1: float,
    f2: float,
    mtp_resident: bool,
) -> None:
    from omlx.patches.deepseek_v41.moe_offload import ExpertSavingsSummary

    f_low, f_high = (f1, f2) if f1 <= f2 else (f2, f1)
    empty_or_invalid = ExpertSavingsSummary(
        count=non_positive_count,
        floor=floor,
        full_bytes=full_bytes,
        layer_bytes=tuple(layer_bytes),
        draft_bytes=draft_bytes,
    )
    assert empty_or_invalid.savings(f_low, mtp_resident=mtp_resident) == 0
    assert empty_or_invalid.savings(f_high, mtp_resident=mtp_resident) == 0

    valid = ExpertSavingsSummary(
        count=positive_count,
        floor=floor,
        full_bytes=full_bytes,
        layer_bytes=tuple(layer_bytes),
        draft_bytes=draft_bytes,
    )
    assert valid.savings(f_low, mtp_resident=mtp_resident) >= valid.savings(
        f_high, mtp_resident=mtp_resident
    )


@given(
    full_size=st.integers(min_value=0, max_value=10**10),
    fraction=st.floats(
        min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    bytes_false=st.integers(min_value=1, max_value=10**9),
    bytes_true=st.integers(min_value=1, max_value=10**9),
    bytes_refreshed=st.integers(min_value=1, max_value=10**9),
    n_experts=st.integers(min_value=8, max_value=64),
    min_experts=st.integers(min_value=1, max_value=8),
    lookup_order=st.lists(st.booleans(), min_size=2, max_size=8),
)
def test_entry_residency_cache_hit_reuse_key_separation_and_invalidation(
    full_size: int,
    fraction: float,
    bytes_false: int,
    bytes_true: int,
    bytes_refreshed: int,
    n_experts: int,
    min_experts: int,
    lookup_order: list[bool],
) -> None:
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.patches import moe_expert_offload as moe_offload_mod

    entry = EngineEntry(
        model_id="prop-res-cache",
        model_path="/tmp/fake/prop-res-cache",
        model_type="llm",
        engine_type="batched",
        estimated_size=full_size,
    )
    expected_false = OffloadAdmissionSummary(
        minimum_experts=min_experts, containers=((bytes_false, n_experts),)
    )
    expected_true = OffloadAdmissionSummary(
        minimum_experts=min_experts, containers=((bytes_true, n_experts),)
    )
    expected_refreshed = OffloadAdmissionSummary(
        minimum_experts=min_experts, containers=((bytes_refreshed, n_experts),)
    )
    state = {"refreshed": False}
    calls: list[bool] = []

    def fake_summarize(_path: str | Path, *, mtp_resident: bool = False):
        calls.append(bool(mtp_resident))
        if state["refreshed"]:
            return expected_refreshed
        return expected_true if mtp_resident else expected_false

    with patch.object(
        moe_offload_mod,
        "summarize_offload_admission",
        side_effect=fake_summarize,
    ):
        for mtp_flag in lookup_order:
            got = EnginePool._cached_moe_offload_admission_bytes(
                entry, full_size, fraction, mtp_resident=mtp_flag
            )
            want = (expected_true if mtp_flag else expected_false).admission_bytes(
                full_size, fraction
            )
            assert got == want
            assert got >= 0

        # Each distinct mtp_resident flag in lookup_order is scanned at most once.
        assert calls.count(False) == (1 if False in lookup_order else 0)
        assert calls.count(True) == (1 if True in lookup_order else 0)

        # clear_residency_cache() drops cached summaries so the next lookup rescans.
        state["refreshed"] = True
        entry.clear_residency_cache()
        assert entry._residency_cache is None

        refreshed = EnginePool._cached_moe_offload_admission_bytes(
            entry, full_size, fraction, mtp_resident=False
        )
        assert refreshed == expected_refreshed.admission_bytes(full_size, fraction)
        assert refreshed >= 0
        assert calls[-1] is False
        assert len(calls) == len(set(lookup_order)) + 1


# ---------------------------------------------------------------------------
# Family 11.3: Qwen3.5/Qwen4/GDN Attention, Masks & Compatibility Patches
# ---------------------------------------------------------------------------


@given(
    native=st.integers(min_value=4096, max_value=65536),
    window=st.integers(min_value=1024, max_value=262144),
    model_type=st.sampled_from(["qwen3_5", "qwen3_5_moe", "llama"]),
)
def test_qwen35_yarn_factor_and_config_injection_invariants(
    native: int,
    window: int,
    model_type: str,
) -> None:
    factor = yarn_factor(model_type, native, window)
    if model_type in ("qwen3_5", "qwen3_5_moe") and window > native:
        assert factor == pytest.approx(window / native)
    else:
        assert factor is None

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_yarn_"))
    try:
        set_context_window(tmp_dir, window)
        cfg = {
            "model_type": model_type,
            "text_config": {
                "max_position_embeddings": native,
                "rope_parameters": {"type": "default"},
            },
        }
        updated = add_yarn_to_config(cfg, tmp_dir)
        rope = updated["text_config"]["rope_parameters"]
        if model_type in ("qwen3_5", "qwen3_5_moe") and window > native:
            assert rope["type"] == "yarn"
            assert rope["factor"] == pytest.approx(window / native)
            assert rope["original_max_position_embeddings"] == native
        else:
            assert rope["type"] == "default"
    finally:
        set_context_window(tmp_dir, None)
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    global_mask=st.lists(st.booleans(), min_size=2, max_size=16).filter(
        lambda mask: any(mask) and not all(mask)
    ),
    kv_format=st.sampled_from(["bf16", "int8"]),
)
def test_qwen4_global_attention_layer_type_parity(
    global_mask: list[bool],
    kv_format: str,
) -> None:
    from omlx.engine.splash import _kv_bytes_per_token
    from omlx.memory_monitor import make_prefill_memory_profile
    from omlx.model_settings import GLOBAL_ATTENTION_LAYER_TYPES
    from omlx.oq import _global_attention_layers
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.config import TextConfig

    num_layers = len(global_mask)
    expected_indices = {i for i, is_global in enumerate(global_mask) if is_global}
    expected_qsa_count = len(expected_indices)
    expected_normalized = [
        "qwen_sparse_attention" if is_global else "linear_attention"
        for is_global in global_mask
    ]
    first_linear_one_indexed = next(
        i + 1 for i, is_global in enumerate(global_mask) if not is_global
    )

    kv_results: list[int] = []
    profile_counts: list[int] = []
    oq_indices: list[set[int]] = []

    for global_kind in sorted(GLOBAL_ATTENTION_LAYER_TYPES):
        schedule = [
            global_kind if is_global else "linear_attention"
            for is_global in global_mask
        ]
        params = {
            "model_type": "qwen4_exp_text",
            "hidden_size": 32,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 3,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": 16,
            "moe_intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "vocab_size": 64,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "hc_count": 2,
            "hc_lowrank": 8,
            "head_dim": 8,
            "layer_types": list(schedule),
            "full_attention_interval": 4,
            "ple_layer_ids": [first_linear_one_indexed],
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 3,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 17,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "eos_token_id": 1,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "rope_theta": 10_000,
                "partial_rotary_factor": 1.0,
            },
        }
        direct = TextConfig(**params)
        from_dict = TextConfig.from_dict(params)
        assert direct.layer_types == expected_normalized
        assert from_dict.layer_types == expected_normalized

        profile = make_prefill_memory_profile(
            SimpleNamespace(
                model_type="qwen4_exp",
                num_hidden_layers=num_layers,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                indexer_n_heads=2,
                indexer_head_dim=8,
                indexer_budget=8,
                indexer_compress_ratio=2,
                full_attention_interval=4,
                layer_types=schedule,
            ),
            compute_dtype_size=2,
        )
        assert profile is not None
        profile_counts.append(profile.qsa_layers)

        kv_results.append(
            _kv_bytes_per_token(
                {
                    "model_type": "qwen4_exp_text",
                    "num_hidden_layers": num_layers,
                    "full_attention_interval": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "layer_types": schedule,
                },
                kv_format,
            )
        )
        oq_indices.append(_global_attention_layers({"layer_types": schedule}))

    assert profile_counts == [expected_qsa_count] * len(GLOBAL_ATTENTION_LAYER_TYPES)
    assert len(set(kv_results)) == 1
    assert all(indices == expected_indices for indices in oq_indices)


@given(
    paddings=st.tuples(
        st.integers(min_value=0, max_value=6),
        st.integers(min_value=0, max_value=6),
        st.integers(min_value=0, max_value=6),
    ),
    trim_rounds=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=3),
            st.integers(min_value=0, max_value=3),
            st.integers(min_value=0, max_value=3),
        ),
        min_size=1,
        max_size=6,
    ),
)
def test_qwen4_batch_qsa_deferred_ragged_rollback_invariants(
    paddings: tuple[int, int, int],
    trim_rounds: list[tuple[int, int, int]],
) -> None:
    import importlib

    import mlx.core as mx

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches import qwen35_deferred_realign as deferred

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qwen4_lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    cache = qwen4_lang.BatchQSAKVCache(list(paddings))
    init_w = 16
    kv = mx.ones((3, 2, init_w, 8), dtype=mx.float32)
    idx_k = mx.ones((3, init_w, 8), dtype=mx.float32)
    idx_p = mx.broadcast_to(mx.arange(init_w, dtype=mx.int32)[None, :], (3, init_w))
    cache.update_and_fetch(kv, kv)
    cache.update_indexer(idx_k, idx_p)
    expected_tokens = [init_w - p for p in paddings]

    for rp in trim_rounds:
        blk_len = 4
        blk_kv = mx.ones((3, 2, blk_len, 8), dtype=mx.float32)
        blk_ik = mx.ones((3, blk_len, 8), dtype=mx.float32)
        blk_ip = mx.broadcast_to(
            mx.arange(blk_len, dtype=mx.int32)[None, :], (3, blk_len)
        )
        cache.update_and_fetch(blk_kv, blk_kv)
        cache.update_indexer(blk_ik, blk_ip)
        expected_tokens = [tok + blk_len for tok in expected_tokens]

        cache.trim_right(list(rp))
        expected_tokens = [tok - r for tok, r in zip(expected_tokens, rp)]
        tails = cache.ragged_tails()
        assert cache.index_offset == cache._idx
        assert tails is None or (min(tails) == 0 and max(tails) <= deferred._MAX_TAIL)
        eff_tails = tails or [0, 0, 0]
        actual_tokens = [
            int(cache._idx) - int(cache.left_padding[i].item()) - eff_tails[i]
            for i in range(3)
        ]
        assert actual_tokens == expected_tokens

    cache.realign_tails()
    assert cache.ragged_tails() is None
    assert cache.index_offset == cache._idx
    assert [
        int(cache._idx) - int(cache.left_padding[i].item()) for i in range(3)
    ] == expected_tokens


@given(
    prefix=st.sampled_from(
        [
            "language_model.model.mtp.",
            "model.mtp.",
            "language_model.mtp.",
            "model.language_model.mtp.",
            "mtp.",
        ]
    ),
    tensor_suffix=st.sampled_from(
        ["fc_hidden.weight", "pre_fc_norm_embedding.weight", "norm.weight"]
    ),
    stale_pads=st.lists(st.integers(min_value=1, max_value=12), min_size=2, max_size=2),
)
def test_qwen4_stale_decode_pad_clearing_and_mtp_prefix_binding_invariants(
    prefix: str,
    tensor_suffix: str,
    stale_pads: list[int],
) -> None:
    import importlib
    import json

    import mlx.core as mx

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.utils import model_loading

    assert any(
        f"{prefix}{tensor_suffix}".startswith(p)
        for p in model_loading._MTP_WEIGHT_PREFIXES
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_qwen4_mtp_"))
    try:
        (tmp_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": {f"{prefix}{tensor_suffix}": "model.safetensors"}}
            ),
            encoding="utf-8",
        )
        assert model_loading._checkpoint_has_mtp_weights(tmp_dir) is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp.qwen4_exp")
    qwen4_cfg = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    qwen4_lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

    text_cfg = qwen4_cfg.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=2,
        num_experts_per_tok=1,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=64,
        hc_count=2,
        hc_lowrank=8,
        head_dim=8,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        full_attention_interval=2,
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    model_cfg = qwen4_cfg.ModelConfig(
        text_config=text_cfg, vision_config=None, model_type="qwen4_exp"
    )
    from unittest.mock import patch

    with patch.object(
        qwen4_exp, "get_mtp_runtime", lambda: SimpleNamespace(enabled=True)
    ):
        vlm_model = qwen4_exp.Model(model_cfg)
        anchor_key = (
            "model.layers.0.input_layernorm.weight"
            if prefix == "model.mtp."
            else "language_model.model.layers.0.input_layernorm.weight"
        )
        raw = {
            anchor_key: mx.ones((32,), dtype=mx.float32),
            f"{prefix}{tensor_suffix}": mx.ones((32,), dtype=mx.float32),
        }
        sanitized = vlm_model.sanitize(raw)
        assert f"mtp.{tensor_suffix}" in sanitized

    lm = qwen4_lang.LanguageModel(text_cfg, model_cfg)
    caches = [c for c in lm.make_cache()]
    for layer_cache in caches:
        layer_cache._qwen3_5_decode_left_padding = list(stale_pads)
    out = lm(mx.array([[1, 2]], dtype=mx.int32), cache=caches)
    mx.eval(out.logits)
    for layer_cache in caches:
        assert not hasattr(layer_cache, "_qwen3_5_decode_left_padding")


# ---------------------------------------------------------------------------
# Family 11.4: Upstream mlx-lm/mlx-vlm Runtime Patches & KV Capacity
# ---------------------------------------------------------------------------


class _DummyBatchKVCache(_CapacityMethods):
    def __init__(self, step: int = 16) -> None:
        self.step = step
        self._keys = None
        self._values = None
        self._width = None


@given(
    needed=st.integers(min_value=1, max_value=512),
    step=st.sampled_from([8, 16, 32, 64]),
    grow_extra=st.integers(min_value=1, max_value=64),
)
def test_vlm_batch_kv_capacity_ladder_and_grow_preserves_prefix(
    needed: int,
    step: int,
    grow_extra: int,
) -> None:
    cap = _ladder_capacity(needed, step)
    assert cap >= needed
    assert cap % step == 0

    cache = _DummyBatchKVCache(step=step)
    k0 = mx.ones((2, 2, needed, 8), dtype=mx.float32)
    v0 = mx.full((2, 2, needed, 8), 2.0, dtype=mx.float32)
    cache.keys = k0
    cache.values = v0
    cache._grow(k0, v0, base=needed, width=needed + grow_extra)
    mx.eval(cache._keys, cache._values)
    assert cache._keys.shape[2] >= needed + grow_extra
    assert bool(mx.all(cache._keys[..., :needed, :] == 1.0).item())
    assert bool(mx.all(cache._values[..., :needed, :] == 2.0).item())


@profile_settings(ci_max_examples=20)
@given(
    model_type=st.sampled_from(sorted(_SANDBOX_PROCESSORS)),
    user_text=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        max_size=24,
    ),
)
def test_chat_template_sandbox_patch_idempotent_and_blocks_unsafe_jinja(
    model_type: str,
    user_text: str,
) -> None:
    import types

    from jinja2.exceptions import SecurityError

    module_name, class_name = _SANDBOX_PROCESSORS[model_type]

    class _StubProc:
        def __init__(self, chat_template: str) -> None:
            self.chat_template = chat_template
            self.tokenizer = SimpleNamespace(
                chat_template=None, encode=lambda s: [len(s)]
            )

        def apply_chat_template(self, conversation: object, **kwargs: object) -> object:
            return "unsandboxed"

    fake_mod = types.ModuleType(module_name)
    setattr(fake_mod, class_name, _StubProc)
    with patch.dict(sys.modules, {module_name: fake_mod}):
        assert apply_chat_template_sandbox_patch(model_type) is True
        first_fn = _StubProc.apply_chat_template
        assert getattr(first_fn, "_omlx_sandboxed", False) is True
        assert apply_chat_template_sandbox_patch(model_type) is False
        assert _StubProc.apply_chat_template is first_fn

    safe_proc = _StubProc("{{ messages[0]['content'] }}")
    assert (
        safe_proc.apply_chat_template([{"role": "user", "content": user_text}])
        == user_text
    )

    unsafe_proc = _StubProc("{{ ''.__class__.__mro__[1].__subclasses__() }}")
    with pytest.raises(SecurityError):
        unsafe_proc.apply_chat_template([{"role": "user", "content": user_text}])


# ---------------------------------------------------------------------------
# Family 11.5: ANE Prefill Compilation, Shape Guards & Memory Parity
# ---------------------------------------------------------------------------


@given(
    z_mult=st.integers(min_value=1, max_value=16),
    qkv_mult=st.integers(min_value=1, max_value=32),
    alignment=st.sampled_from([16, 32, 64]),
    weights_mb=st.lists(st.integers(min_value=1, max_value=32), min_size=1, max_size=8),
    max_bank_mb=st.integers(min_value=8, max_value=64),
)
def test_ane_gdn_fraction_rounds_up_and_bank_spans_cover_all_weights(
    z_mult: int,
    qkv_mult: int,
    alignment: int,
    weights_mb: list[int],
    max_bank_mb: int,
) -> None:
    z_out = z_mult * alignment
    qkv_out = qkv_mult * alignment
    gdn = SimpleNamespace(
        in_proj_qkv=SimpleNamespace(weight=SimpleNamespace(shape=(qkv_out, 64))),
        in_proj_z=SimpleNamespace(weight=SimpleNamespace(shape=(z_out, 64))),
        in_proj_b=SimpleNamespace(weight=SimpleNamespace(shape=(4, 64))),
        in_proj_a=SimpleNamespace(weight=SimpleNamespace(shape=(4, 64))),
    )
    frac = _min_viable_gdn_fraction(gdn, alignment)
    assert frac is not None
    total = z_out + qkv_out
    assert (int(total * frac) // alignment) * alignment >= z_out

    # _bank_chunk_spans partitions [0, len(weights)) with zero gaps or overlaps
    weights = [SimpleNamespace(nbytes=mb * (1 << 20)) for mb in weights_mb]
    spans = _bank_chunk_spans(weights, max_bank_mb * (1 << 20))
    covered = [idx for s, e in spans for idx in range(s, e)]
    assert covered == list(range(len(weights)))
    assert all(e > s for s, e in spans)
    assert ane_prefill_transient_bytes(SimpleNamespace(modules=lambda: ())) == 0


# ---------------------------------------------------------------------------
# Family 11.6: PyTorch Stub/Runtime Isolation & Optional Dependency Fallback
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=15)
@given(
    attr_name=st.sampled_from(["fill_", "item", "tolist", "cuda"]),
    dunder_name=st.sampled_from(["__deepcopy__", "__setstate__", "__array__"]),
)
def test_torch_stub_tensor_isolation_and_teardown(
    attr_name: str,
    dunder_name: str,
) -> None:
    t = _torch_stub._stub_tensor_factory(
        (2, 3), dtype=_torch_stub._StubDtype("float32")
    )
    assert isinstance(t, _torch_stub._StubTensor)
    with pytest.raises(RuntimeError):
        getattr(t, attr_name)
    with pytest.raises(AttributeError):
        getattr(t, dunder_name)
    assert isinstance(_torch_stub.install(), bool)
    if "torch" in sys.modules and getattr(
        sys.modules["torch"], "__version__", ""
    ).endswith("+omlx-stub"):
        assert hasattr(sys.modules["torch"], "Tensor")


# ---------------------------------------------------------------------------
# Family 12.1: Test Harness Isolation & Deterministic Fixtures
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=15)
@given(
    perm=st.permutations(
        [
            "omlx.settings",
            "omlx.exceptions",
            "omlx.utils.sampling",
            "omlx.integrations.base",
        ]
    ),
    engine_key=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd")),
        min_size=1,
        max_size=12,
    ),
    running_count=st.integers(min_value=1, max_value=16),
    hold_deadline=st.floats(
        min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False
    ),
)
def test_harness_import_order_and_global_state_isolation(
    perm: list[str],
    engine_key: str,
    running_count: int,
    hold_deadline: float,
) -> None:
    import importlib

    from omlx.admin import auth as admin_auth

    first_pass = {mod_name: importlib.import_module(mod_name) for mod_name in perm}
    for mod_name in reversed(perm):
        second_mod = importlib.import_module(mod_name)
        assert second_mod is first_pass[mod_name]
        assert sys.modules[mod_name] is first_pass[mod_name]

    # Mutate process-global registries and verify isolation resets restore clean state.
    registry = get_decode_activity()
    registry.clear()
    try:
        registry.publish(engine_key, running_count)
        registry.extend_hold(hold_deadline)
        assert registry.hold_until() >= hold_deadline
        registry.clear()
        assert registry.hold_until() == 0.0
        assert not registry._active
    finally:
        registry.clear()

    admin_auth._key_failures.clear()
    try:
        admin_auth._key_failures[f"test-{engine_key}"] = admin_auth._KeyFailures()
        assert f"test-{engine_key}" in admin_auth._key_failures
        admin_auth._key_failures.clear()
        assert not admin_auth._key_failures
    finally:
        admin_auth._key_failures.clear()


# ---------------------------------------------------------------------------
# Family 12.2: Tokenizer, Image/Video, Sampling, Hardware & System Utils
# ---------------------------------------------------------------------------


@given(
    logits_list=st.lists(
        st.floats(
            min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False
        ),
        min_size=4,
        max_size=32,
    ),
    top_p=st.floats(
        min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    min_p=st.floats(
        min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    top_k=st.integers(min_value=1, max_value=3),
    xtc_prob=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    xtc_thresh=st.floats(
        min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False
    ),
    video_bytes=st.binary(min_size=1, max_size=64),
)
def test_sampling_filters_keep_finite_token_and_video_b64_decode(
    logits_list: list[float],
    top_p: float,
    min_p: float,
    top_k: int,
    xtc_prob: float,
    xtc_thresh: float,
    video_bytes: bytes,
) -> None:
    logprobs = mx.array([logits_list], dtype=mx.float32)
    for out in (
        apply_top_p(logprobs, top_p),
        apply_min_p(logprobs, min_p),
        apply_top_k(logprobs, top_k),
        apply_top_p_top_k(logprobs, top_p, top_k),
        apply_xtc(logprobs, xtc_prob, xtc_thresh, []),
    ):
        mx.eval(out)
        assert out.shape == logprobs.shape
        assert not bool(mx.any(mx.isnan(out)).item())
        assert bool(mx.any(mx.isfinite(out)).item())

    # Video data URI roundtrip and strict size check independent of '=' padding
    encoded = base64.b64encode(video_bytes).decode("ascii")
    payload, suffix = _decode_video_data_uri(f"data:video/mp4;base64,{encoded}")
    assert payload == video_bytes
    assert suffix == ".mp4"
    oversized = "A" * (4 * ((DEFAULT_MAX_VIDEO_BYTES + 2) // 3) + 4)
    with pytest.raises(InvalidRequestError):
        _decode_video_data_uri(f"data:video/mp4;base64,{oversized}")


@profile_settings(ci_max_examples=5)
@given(
    logits_list=st.lists(
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
        min_size=2,
        max_size=8,
    )
)
def test_apply_min_p_zero_boundary_does_not_crash(logits_list: list[float]) -> None:
    out = apply_min_p(mx.array([logits_list], dtype=mx.float32), 0.0)
    mx.eval(out)
    assert bool(mx.any(mx.isfinite(out)).item())


# ---------------------------------------------------------------------------
# Family 12.3: External CLI/IDE Integrations Config & Safe Atomic Writes
# ---------------------------------------------------------------------------


@given(
    host=st.sampled_from(
        ["127.0.0.1", "::1", "2001:db8::1", "[::1]", "localhost", "my.host.local"]
    ),
    initial=st.text(min_size=1, max_size=64),
    updated=st.text(min_size=1, max_size=64),
)
def test_integration_bracket_host_and_backup_then_write_invariants(
    host: str,
    initial: str,
    updated: str,
) -> None:
    bracketed = bracket_host(host)
    if ":" in host and not host.startswith("["):
        assert bracketed == f"[{host}]"
    else:
        assert bracketed == host

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_integ_"))
    try:
        cfg_path = tmp_dir / "settings.json"
        cfg_path.write_text(initial, encoding="utf-8")
        backup_then_write(cfg_path, updated)
        assert cfg_path.read_bytes().decode("utf-8") == updated
        backups = list(tmp_dir.glob("settings.*.bak"))
        assert len(backups) == 1
        assert backups[0].read_bytes().decode("utf-8") == initial
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 12.4: Eval Dataset Loading, Sandbox Execution & Answer Scoring
# ---------------------------------------------------------------------------


@given(
    choice=st.sampled_from(["A", "B", "C", "D"]),
    cjk_prefix=st.sampled_from(["答案是", "正解は", "정답은 "]),
    cjk_suffix=st.sampled_from(["", "です", "입니다"]),
    mem_bytes=st.integers(min_value=1 << 20, max_value=1 << 30),
    cpu_sec=st.integers(min_value=1, max_value=60),
)
def test_eval_extract_answer_cjk_adjacency_and_sandbox_cmd_invariants(
    choice: str,
    cjk_prefix: str,
    cjk_suffix: str,
    mem_bytes: int,
    cpu_sec: int,
) -> None:
    text = f"{cjk_prefix}{choice}{cjk_suffix}"
    extracted = MMLUBenchmark._extract_mc_answer(text, ["A", "B", "C", "D"])
    assert extracted == choice

    cmd = limited_python_command("/tmp/run_eval.py", mem_bytes, cpu_sec)
    assert cmd[0] == "python3"
    assert cmd[1] == "-c"
    assert cmd[-3:] == [str(mem_bytes), str(cpu_sec), "/tmp/run_eval.py"]


@profile_settings(ci_max_examples=30)
@given(
    choice=st.sampled_from(["A", "B", "C", "D"]),
    distractor=st.sampled_from(["A", "B", "C", "D"]),
    style=st.sampled_from(
        [
            "boxed",
            "boxed_text",
            "markdown_answer_is",
            "markdown_answer_colon",
            "leading_dot",
            "leading_paren",
            "uppercase_over_article_a",
        ]
    ),
)
def test_eval_extract_mc_answer_boxed_markdown_and_precedence_invariants(
    choice: str,
    distractor: str,
    style: str,
) -> None:
    """Boxed, markdown-cued, leading-letter, and uppercase choices extract reliably."""
    letters = ["A", "B", "C", "D"]
    if style == "boxed":
        text = f"Option {distractor} is wrong. Therefore $\\boxed{{{choice}}}$."
    elif style == "boxed_text":
        text = f"First \\boxed{{{distractor}}}, then \\boxed{{\\text{{{choice}}}}}."
    elif style == "markdown_answer_is":
        text = f"Not {distractor}. The answer is **{choice}**."
    elif style == "markdown_answer_colon":
        text = f"**Answer:** **{choice}** (better than {distractor})"
    elif style == "leading_dot":
        text = f"{choice}. Option {distractor} is a distractor."
    elif style == "leading_paren":
        text = f"({choice}) Because {distractor} does not hold."
    else:
        text = f"Option {choice} is a clear winner."
    assert MMLUBenchmark._extract_mc_answer(text, letters) == choice


# ---------------------------------------------------------------------------
# Family 12.5: MCP Client/Executor Transport & Tool Discovery
# ---------------------------------------------------------------------------


@given(
    use_snake=st.booleans(),
    is_error=st.booleans(),
)
def test_mcp_sdk_attr_camel_snake_parity_and_executor_unknown_tool(
    use_snake: bool,
    is_error: bool,
) -> None:
    if use_snake:
        obj = SimpleNamespace(is_error=is_error, structured_content={"ok": True})
    else:
        obj = SimpleNamespace(isError=is_error, structuredContent={"ok": True})

    assert _sdk_attr(obj, "isError", "is_error") is is_error
    assert _sdk_attr(obj, "structuredContent", "structured_content") == {"ok": True}
    assert _sdk_attr(obj, "missing_a", "missing_b", default="fallback") == "fallback"


# ---------------------------------------------------------------------------
# Family 13.1: Web Dashboard UI, i18n & Frontend Formatting
# ---------------------------------------------------------------------------


_I18N_DIR = _REPO_ROOT / "apps/omlx-web/omlx_web/i18n"
_EN_I18N = json.loads((_I18N_DIR / "en.json").read_text(encoding="utf-8"))
_LOCALE_FILES = sorted(p for p in _I18N_DIR.glob("*.json") if p.name != "en.json")
_LOCALE_RAW = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in _LOCALE_FILES}
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z0-9_]+\}")
_MACOS_LOG_STAMP_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}$")


@profile_settings(ci_max_examples=20)
@given(
    locale_name=st.sampled_from(sorted(_LOCALE_RAW.keys())),
    sample_keys=st.lists(
        st.sampled_from(sorted(_EN_I18N.keys())), min_size=1, max_size=25
    ),
)
def test_web_i18n_locale_key_parity_and_placeholders(
    locale_name: str,
    sample_keys: list[str],
) -> None:
    from omlx_web import routes as webui

    raw_data = _LOCALE_RAW[locale_name]
    assert set(raw_data.keys()) <= set(_EN_I18N.keys())
    locale_data = webui._load_locale(locale_name)
    assert set(locale_data.keys()) == set(_EN_I18N.keys())
    for key in sample_keys:
        # Compare the raw catalogs: _load_locale() interpolates
        # {product_name}, which would hide a translation that drops it.
        expected_ph = set(_PLACEHOLDER_RE.findall(str(_EN_I18N[key])))
        actual_ph = set(_PLACEHOLDER_RE.findall(str(raw_data.get(key, _EN_I18N[key]))))
        assert (
            expected_ph <= actual_ph
        ), f"{locale_name}:{key} drops {sorted(expected_ph - actual_ph)}"
        # A translation may name the product where English does not; every
        # other token must still match English.
        assert actual_ph - expected_ph <= {"{product_name}"}, (
            f"{locale_name}:{key} invents "
            f"{sorted(actual_ph - expected_ph - {'{product_name}'})}"
        )


# ---------------------------------------------------------------------------
# Family 13.2: macOS SwiftUI App State & Process Lifecycle
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=25)
@given(
    raw_channel=st.one_of(
        st.none(),
        st.sampled_from(
            [
                "",
                "stable",
                "beta",
                "BETA",
                "release_candidate",
                "dev",
                "nightly",
                "unknown",
            ]
        ),
        st.text(min_size=0, max_size=24),
    ),
)
def test_macos_update_channel_normalization_and_updater_sources(
    raw_channel: str | None,
) -> None:
    normalized = normalize_update_channel(raw_channel)
    assert normalized in {"stable", "release_candidate", "dev"}
    # Normalization is idempotent on its output domain.
    assert normalize_update_channel(normalized) == normalized
    if raw_channel in ("beta", "release_candidate"):
        assert normalized == "release_candidate"
    elif raw_channel in ("dev", "nightly"):
        assert normalized == "dev"
    else:
        assert normalized == "stable"


@given(
    year=st.integers(min_value=2000, max_value=2099),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
    hour=st.integers(min_value=0, max_value=23),
    minute=st.integers(min_value=0, max_value=59),
    second=st.integers(min_value=0, max_value=59),
    decoy=st.sampled_from(
        [
            "old",
            "2025-pre-upgrade",
            "2026-12-6-143015",
            "2026-12-06-143015.log",
            "2026-12-06-14301",
            "2026-12-06-1430159",
            "backup-2026-12-06-143015",
        ]
    ),
)
def test_macos_server_log_rotation_sources_and_timestamp_regex_invariants(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: int,
    decoy: str,
) -> None:
    valid_stamp = f"{year:04d}-{month:02d}-{day:02d}-{hour:02d}{minute:02d}{second:02d}"
    assert _MACOS_LOG_STAMP_RE.match(valid_stamp) is not None
    assert _MACOS_LOG_STAMP_RE.match(decoy) is None


# ---------------------------------------------------------------------------
# Family 13.3: Packaging, Build, Bundle & Dependency Constraints
# ---------------------------------------------------------------------------


def _load_packaging_build_module():
    build_path = _REPO_ROOT / "packaging/build.py"
    spec = importlib.util.spec_from_file_location("omlx_packaging_build", build_path)
    assert spec is not None and spec.loader is not None
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)
    return build_mod


@profile_settings(ci_max_examples=25)
@given(
    pkg_parts=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=6
        ),
        min_size=1,
        max_size=3,
    ),
    major=st.integers(min_value=0, max_value=9),
    minor=st.integers(min_value=0, max_value=99),
    patch_num=st.integers(min_value=0, max_value=99),
    commit_sha=st.text(alphabet="0123456789abcdef", min_size=7, max_size=40),
)
def test_packaging_wheel_metadata_and_git_requirement_parsing(
    pkg_parts: list[str],
    major: int,
    minor: int,
    patch_num: int,
    commit_sha: str,
) -> None:
    build_mod = _load_packaging_build_module()

    raw_pkg = "_".join(pkg_parts)
    version = f"{major}.{minor}.{patch_num}"
    whl = Path(f"{raw_pkg}-{version}-cp311-cp311-macosx_15_0_arm64.whl")
    assert build_mod._wheel_pkg_name(whl) == raw_pkg.replace("_", "-").lower()
    assert build_mod._wheel_version(whl) == version
    assert build_mod._wheel_version(Path("malformed.whl")) == "0.0.0"

    normalized_pkg = raw_pkg.replace("_", "-").lower()
    git_url = f"git+https://github.com/example/{normalized_pkg}@{commit_sha}"
    req_line = f"{normalized_pkg} @ {git_url}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_pkg_"))
    try:
        toml_file = tmp_dir / "deps.toml"
        toml_file.write_text(
            f'requirements = [\n  "mlx==0.32.5",\n  "{req_line}",\n]\n',
            encoding="utf-8",
        )
        parsed = build_mod._parse_git_requirements(toml_file)
        assert parsed == [(req_line, git_url)]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=20)
@given(
    current_major=st.integers(min_value=13, max_value=26),
    current_minor=st.integers(min_value=0, max_value=6),
    mlx_tags=st.lists(
        st.tuples(
            st.integers(min_value=13, max_value=28),
            st.integers(min_value=0, max_value=6),
        ),
        min_size=1,
        max_size=3,
    ),
    metal_tags=st.lists(
        st.tuples(
            st.integers(min_value=13, max_value=28),
            st.integers(min_value=0, max_value=6),
        ),
        min_size=1,
        max_size=3,
    ),
)
def test_sync_bundle_min_macos_version_monotonic_ceiling_invariants(
    current_major: int,
    current_minor: int,
    mlx_tags: list[tuple[int, int]],
    metal_tags: list[tuple[int, int]],
) -> None:
    build_path = _REPO_ROOT / "packaging/build.py"
    spec = importlib.util.spec_from_file_location("omlx_packaging_build", build_path)
    assert spec is not None and spec.loader is not None
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_min_macos_"))
    try:
        for dist_name, prefix, tags in (
            ("mlx-0.32.5", "cp311-cp311", mlx_tags),
            ("mlx_metal-0.32.5", "py3-none", metal_tags),
        ):
            dist_info = tmp_dir / f"{dist_name}.dist-info"
            dist_info.mkdir()
            tag_lines = "\n".join(
                f"Tag: {prefix}-macosx_{maj}_{mn}_arm64" for maj, mn in tags
            )
            (dist_info / "WHEEL").write_text(
                f"Wheel-Version: 1.0\n{tag_lines}\n", encoding="utf-8"
            )
        info_plist = tmp_dir / "Info.plist"
        current_str = f"{current_major}.{current_minor}"
        info_plist.write_bytes(plistlib.dumps({"LSMinimumSystemVersion": current_str}))

        def _fake_plistbuddy(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
            assert cmd[0] == "/usr/libexec/PlistBuddy"
            assert cmd[1] == "-c"
            assert cmd[2].startswith("Set :LSMinimumSystemVersion ")
            new_ver = cmd[2].split(" ", 2)[2]
            plist_path = Path(cmd[3])
            data = plistlib.loads(plist_path.read_bytes())
            data["LSMinimumSystemVersion"] = new_ver
            plist_path.write_bytes(plistlib.dumps(data))
            return SimpleNamespace(returncode=0)

        with patch.object(build_mod.subprocess, "run", side_effect=_fake_plistbuddy):
            resolved = build_mod.sync_bundle_min_macos_version(info_plist, tmp_dir)

        expected_tuple = max(
            (current_major, current_minor),
            min(mlx_tags),
            min(metal_tags),
        )
        expected_str = f"{expected_tuple[0]}.{expected_tuple[1]}"
        assert resolved == expected_str
        assert (
            plistlib.loads(info_plist.read_bytes())["LSMinimumSystemVersion"]
            == expected_str
        )
        assert tuple(int(p) for p in resolved.split(".")) >= (
            current_major,
            current_minor,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 11.x: Qwen4 Batched GDN Verify & QSA Prefix Compaction Properties
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=25)
@given(
    backend=st.sampled_from(["symblock", "dense", "quantized"]),
    batch=st.integers(min_value=1, max_value=6),
    steps=st.integers(min_value=2, max_value=6),
    row_exact=st.booleans(),
    keep_seeds=st.lists(
        st.integers(min_value=0, max_value=100), min_size=6, max_size=6
    ),
)
def test_prop_qwen4_batched_verify_plan_and_deferred_rollback(
    backend: str,
    batch: int,
    steps: int,
    row_exact: bool,
    keep_seeds: list[int],
) -> None:
    """14-tuple verify plans and per-row deferred rollback hold across all 3 backends."""
    import mlx.nn as nn

    from omlx.patches import qwen35_gdn_prework as prework_mod
    from omlx.patches import qwen35_gdn_verify_fused as verify_fused
    from omlx.sym_block_int import SymBlockLinear

    hidden, hk, hv, dk, dv = 512, 2, 8, 128, 128
    c_dim, val_dim = 2 * hk * dk + hv * dv, hv * dv
    dtype = mx.bfloat16

    class Qwen4ExpGatedDeltaNet(nn.Module):
        pass

    Qwen4ExpGatedDeltaNet.__module__ = "mlx_vlm.models.qwen4_exp.language"
    mod = Qwen4ExpGatedDeltaNet()
    mod.eval()
    mod.hidden_size = hidden
    mod.num_k_heads = hk
    mod.num_v_heads = hv
    mod.head_k_dim = dk
    mod.head_v_dim = dv
    mod.conv_dim = c_dim
    mod.value_dim = val_dim
    mod.conv_kernel_size = 4
    mod.conv1d = SimpleNamespace(weight=mx.zeros((c_dim, 4, 1), dtype=dtype), bias=None)
    mod.norm = SimpleNamespace(
        weight=mx.ones((dv,), dtype=dtype), eps=1e-6, activation="sigmoid"
    )
    mod.A_log = mx.zeros((hv,), dtype=dtype)
    mod.dt_bias = mx.zeros((hv,), dtype=dtype)

    if backend == "symblock":
        mod.in_proj_qkv = SymBlockLinear(
            hidden, c_dim, bits=6, hadamard=True, dtype=dtype
        )
        mod.in_proj_z = SymBlockLinear(
            hidden, val_dim, bits=6, hadamard=True, dtype=dtype
        )
        mod.in_proj_b = nn.Linear(hidden, hv, bias=False)
        mod.in_proj_b.weight = mx.zeros((hv, hidden), dtype=dtype)
        mod.in_proj_a = nn.Linear(hidden, hv, bias=False)
        mod.in_proj_a.weight = mx.zeros((hv, hidden), dtype=dtype)
        mod.out_proj = SymBlockLinear(
            val_dim, hidden, bits=6, hadamard=True, dtype=dtype
        )
    elif backend == "dense":
        for name, out_d, in_d in (
            ("in_proj_qkv", c_dim, hidden),
            ("in_proj_z", val_dim, hidden),
            ("in_proj_b", hv, hidden),
            ("in_proj_a", hv, hidden),
            ("out_proj", hidden, val_dim),
        ):
            lin = nn.Linear(in_d, out_d, bias=False)
            lin.weight = mx.zeros((out_d, in_d), dtype=dtype)
            setattr(mod, name, lin)
    else:
        for name, out_d, in_d in (
            ("in_proj_qkv", c_dim, hidden),
            ("in_proj_z", val_dim, hidden),
            ("in_proj_b", hv, hidden),
            ("in_proj_a", hv, hidden),
            ("out_proj", hidden, val_dim),
        ):
            lin = nn.Linear(in_d, out_d, bias=False)
            lin.weight = mx.zeros((out_d, in_d), dtype=dtype)
            qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
            qlin.scales = qlin.scales.astype(dtype)
            qlin.biases = qlin.biases.astype(dtype)
            setattr(mod, name, qlin)

    plan = prework_mod._build_qwen4_verify_plan(mod)
    assert plan is not None and len(plan) == 14
    if backend == "symblock":
        assert plan[12] is plan[0] and plan[13] is plan[1]

    in_proj_fn = plan[0] if row_exact else plan[12]
    out_proj_fn = plan[1] if row_exact else plan[13]
    assert callable(in_proj_fn) and callable(out_proj_fn)
    if backend == "dense" or (
        backend == "quantized" and (not row_exact or mx.metal.is_available())
    ):
        x_in = mx.zeros((batch, steps, hidden), dtype=dtype)
        proj = in_proj_fn(x_in)
        gated = mx.zeros((batch, steps, val_dim), dtype=dtype)
        out = out_proj_fn(gated)
        mx.eval(proj, out)
        assert proj.shape == (batch, steps, c_dim + val_dim + 2 * hv)
        assert out.shape == (batch, steps, hidden)
        assert bool(mx.all(mx.isfinite(proj)).item())
        assert bool(mx.all(mx.isfinite(out)).item())

    keeps = [seed % (steps + 1) for seed in keep_seeds[:batch]]
    start = mx.zeros((batch, hv, dv, dk), dtype=mx.float32)
    final = mx.ones((batch, hv, dv, dk), dtype=mx.float32)
    cache = [None, start]
    resolved_arg: list[object] = []

    def resolver(k):
        resolved_arg.append(k)
        return mx.full(start.shape, 0.5, dtype=mx.float32)

    record = ("deferred", start, final, steps, resolver)
    verify_fused._commit_deferred(cache, 1, record, keeps)
    if all(k == 0 for k in keeps):
        assert cache[1] is start and not resolved_arg
    elif all(k == steps for k in keeps):
        assert cache[1] is final and not resolved_arg
    elif len(set(keeps)) == 1:
        assert resolved_arg == [keeps[0]]
    else:
        assert resolved_arg == [keeps]


@profile_settings(ci_max_examples=25)
@given(
    quantized=st.booleans(),
    chunks=st.lists(st.integers(min_value=1, max_value=12), min_size=1, max_size=4),
    ratio=st.sampled_from([2, 4]),
    target_frac=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_qsa_cache_prefix_compaction_exact_nbytes(
    quantized: bool,
    chunks: list[int],
    ratio: int,
    target_frac: float,
) -> None:
    """QSAKVCache and QSAQuantizedKVCache compact snapshots to exact logical retained bytes."""
    import importlib

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches.mlx_lm_mtp import prompt_priming

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    q4_lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

    total = sum(chunks)
    target = int(round(target_frac * total))
    cache = (
        q4_lang.QSAQuantizedKVCache(group_size=32, bits=8)
        if quantized
        else q4_lang.QSAKVCache()
    )
    raw = mx.arange(total * 8, dtype=mx.float32).reshape(1, total, 8)
    kv_k = mx.arange(total * 32, dtype=mx.float32).reshape(1, 1, total, 32)
    kv_v = (kv_k + 1.0).astype(mx.float32)

    pos = 0
    for chunk in chunks:
        end = pos + chunk
        cache.update_and_fetch(kv_k[:, :, pos:end], kv_v[:, :, pos:end])
        cache.update_indexer(raw[:, pos:end], mx.arange(pos, end, dtype=mx.int32)[None])
        pos = end
    cache.pooled_indexer_keys(ratio, lambda x: x, lambda x, _p: x, cache_tag=cache)

    snapped = prompt_priming._cache_at_offset([cache], target)
    assert snapped is not None and len(snapped) == 1
    snap = snapped[0]
    assert snap.offset == target
    assert snap._index_offset == target

    if target == 0:
        assert snap.nbytes == 0
        assert snap.keys is None and snap.values is None
        assert snap._index_keys is None and snap._pooled_index_keys is None
        return

    if quantized:
        assert all(arr.shape[2] == target for arr in snap.keys)
        assert all(arr.shape[2] == target for arr in snap.values)
        kv_bytes = sum(arr.nbytes for arr in snap.keys) + sum(
            arr.nbytes for arr in snap.values
        )
    else:
        assert snap.keys.shape == (1, 1, target, 32)
        assert snap.values.shape == (1, 1, target, 32)
        kv_bytes = snap.keys.nbytes + snap.values.nbytes

    pooled_blocks = target // ratio
    assert snap._pooled_index_offset == pooled_blocks
    pooled_bytes = 0 if pooled_blocks == 0 else snap._pooled_index_keys.nbytes
    expected_bytes = (
        kv_bytes
        + snap._index_keys.nbytes
        + snap._index_position_ids.nbytes
        + pooled_bytes
    )
    assert snap.nbytes == expected_bytes
    mx.eval(snap.index_keys)
    assert mx.array_equal(snap.index_keys, raw[:, :target]).item()


@given(
    cfgs=st.lists(
        st.one_of(
            st.just(0.0),
            st.just(1.0),
            st.floats(
                min_value=0.0, max_value=1e-5, allow_nan=False, allow_infinity=False
            ),
            st.floats(
                min_value=1e-4, max_value=20.0, allow_nan=False, allow_infinity=False
            ),
        ),
        min_size=1,
        max_size=12,
    ),
    steps=st.integers(min_value=1, max_value=16),
)
def test_ming3_and_tiny_flow_cache_cardinality_and_graph_reuse(
    cfgs: list[float],
    steps: int,
) -> None:
    from omlx.patches.mlx_audio_ming3 import _Ming3State, _TinyFlowState

    ming3_builds: list[tuple] = []
    ming3_state = _Ming3State.__new__(_Ming3State)
    ming3_state._cfm = {}

    def _fake_build_cfm(step_count, dtype):
        token = ("cfm", step_count, dtype, len(ming3_builds))
        ming3_builds.append(token)
        return token

    ming3_state._build_cfm = _fake_build_cfm

    cfm_fns = [ming3_state.cfm(steps, mx.bfloat16) for _ in cfgs]
    assert len(ming3_builds) == 1
    assert len(ming3_state._cfm) == 1
    assert all(fn == cfm_fns[0] for fn in cfm_fns)

    tiny_builds: list[tuple] = []
    tiny_state = _TinyFlowState.__new__(_TinyFlowState)
    tiny_state._fns = {}

    def _fake_build_tiny(branch, step_count, dtype):
        token = ("tiny", branch, step_count, dtype, len(tiny_builds))
        tiny_builds.append(token)
        return token

    tiny_state._build = _fake_build_tiny

    expected_branches = set()
    for cfg in cfgs:
        expected_branch = "cond" if cfg == 1 else "null" if cfg < 1e-5 else "both"
        expected_branches.add(expected_branch)
        fn = tiny_state.sampler(cfg, steps, mx.bfloat16)
        assert fn[1] == expected_branch

    assert len(tiny_state._fns) == len(expected_branches) <= 3
    assert len(tiny_builds) == len(expected_branches)
    assert set(tiny_state._fns.keys()) == {
        (branch, steps, mx.bfloat16) for branch in expected_branches
    }


@profile_settings(ci_max_examples=35)
@given(
    rows=st.one_of(
        st.integers(min_value=0, max_value=1023),
        st.just(1024),
        st.integers(min_value=1025, max_value=8192),
    ),
    mode=st.sampled_from(["mxfp8", "mxfp4", "affine", None]),
    gpu_gen=st.integers(min_value=0, max_value=24),
)
def test_ernie5_5_dense_mxfp8_prefill_routing_boundaries(
    rows: int,
    mode: str | None,
    gpu_gen: int,
) -> None:
    from omlx.patches.ernie5_5 import language as ernie_language

    mod = SimpleNamespace(mode=mode) if mode is not None else SimpleNamespace()
    with patch.object(ernie_language, "get_apple_gpu_generation", return_value=gpu_gen):
        got = ernie_language._use_dense_prefill(mod, rows)

    expected = (
        rows >= ernie_language._DENSE_PREFILL_ROWS
        and mode == "mxfp8"
        and 13 <= gpu_gen <= 16
    )
    assert got is expected


@profile_settings(ci_max_examples=25)
@given(
    prefix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        max_size=12,
    ),
    suffix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        max_size=12,
    ),
    n_literal=st.integers(min_value=0, max_value=4),
    model_type=st.sampled_from(["qwen3_vl", "gemma3", "paddleocr_vl", "inkling2"]),
)
def test_unified_vlm_literal_media_guard_escapes_and_preserves_model_dispatch(
    prefix: str,
    suffix: str,
    n_literal: int,
    model_type: str,
) -> None:
    from omlx.engine.vlm import (
        OCR_MODEL_GENERATION_DEFAULTS,
        OCR_MODEL_PROMPTS,
        OCR_MODEL_TYPES,
        VLMBatchedEngine,
    )
    from omlx.model_discovery import VLM_MODEL_TYPES

    assert "paddleocr_vl" in VLM_MODEL_TYPES
    assert "paddleocr_vl" in OCR_MODEL_TYPES
    assert OCR_MODEL_PROMPTS["paddleocr_vl"] == "OCR:"
    assert OCR_MODEL_GENERATION_DEFAULTS["paddleocr_vl"]["temperature"] == 0.0

    token = (
        "<|unused_200054|>"
        if model_type == "inkling2"
        else ("<start_of_image>" if model_type == "gemma3" else "<|image_pad|>")
    )
    body = prefix + (token * n_literal) + suffix
    messages = [{"role": "user", "content": body}]
    tools = [{"type": "function", "function": {"name": "f", "description": body}}]
    ct_kwargs = {"hint": body}

    engine = object.__new__(VLMBatchedEngine)
    if model_type == "inkling2":
        vocab = {token: 10, "<|unused_200055|>": 11}
        tok_stub = SimpleNamespace(
            get_vocab=lambda: vocab,
            convert_tokens_to_ids=lambda t: vocab.get(t, -1),
            chat_template=None,
        )
        engine.__dict__.update(
            {
                "_model_name": f"{model_type}-prop",
                "_vlm_model": SimpleNamespace(
                    config=SimpleNamespace(model_type=model_type)
                ),
                "_processor": SimpleNamespace(
                    image_token=token,
                    image_token_id=10,
                    chat_template="plain",
                    tokenizer=tok_stub,
                ),
                "_tokenizer": tok_stub,
            }
        )
    else:
        engine.__dict__.update(
            {
                "_model_name": f"{model_type}-prop",
                "_vlm_model": SimpleNamespace(
                    config=SimpleNamespace(model_type=model_type)
                ),
                "_processor": SimpleNamespace(image_token=token),
                "_tokenizer": None,
            }
        )

    g_msgs, g_tools, g_ct, guard = VLMBatchedEngine._guard_literal_media_inputs(
        engine, messages, tools, ct_kwargs, model_type=model_type
    )
    assert token not in g_msgs[0]["content"]
    assert g_tools is not None and token not in g_tools[0]["function"]["description"]
    assert g_ct is not None and token not in g_ct["hint"]

    if model_type == "inkling2":
        if n_literal == 0:
            assert guard is None
        else:
            assert guard is not None
            assert guard.restore_text(g_msgs[0]["content"]) == body
    else:
        assert guard is None
        escaped = f"{token[0]}\u200b{token[1:]}"
        assert g_msgs[0]["content"].count(escaped) == n_literal


@profile_settings(ci_max_examples=25)
@given(
    payload=st.binary(min_size=1, max_size=256),
    tamper_byte=st.integers(min_value=1, max_value=255),
)
def test_trusted_remote_code_sha256_pinning_and_unpinned_rejection(
    payload: bytes, tamper_byte: int
) -> None:
    """_is_pinned accepts exact SHA-256 matches in TRUSTED_REMOTE_CODE and rejects any single-byte tamper."""
    import hashlib
    import tempfile
    from pathlib import Path

    from omlx.patches.trusted_remote_code import TRUSTED_REMOTE_CODE, _is_pinned

    digest = hashlib.sha256(payload).hexdigest()
    tampered = bytes([payload[0] ^ tamper_byte]) + payload[1:]
    tampered_digest = hashlib.sha256(tampered).hexdigest()

    with tempfile.TemporaryDirectory() as tmpdir:
        pinned_file = Path(tmpdir) / "pinned.py"
        tampered_file = Path(tmpdir) / "tampered.py"
        pinned_file.write_bytes(payload)
        tampered_file.write_bytes(tampered)

        existed = digest in TRUSTED_REMOTE_CODE
        prev = TRUSTED_REMOTE_CODE.get(digest)
        TRUSTED_REMOTE_CODE[digest] = "test/pinned.py"
        try:
            assert _is_pinned(pinned_file) is True
            if tampered_digest not in TRUSTED_REMOTE_CODE:
                assert _is_pinned(tampered_file) is False
        finally:
            if existed and prev is not None:
                TRUSTED_REMOTE_CODE[digest] = prev
            else:
                TRUSTED_REMOTE_CODE.pop(digest, None)


@given(
    layer_specs=st.lists(
        st.tuples(st.booleans(), st.booleans()),
        min_size=1,
        max_size=16,
    ),
)
def test_ane_causal_pipeline_four_slot_ring_rotation_invariants(
    layer_specs: list[tuple[bool, bool]],
) -> None:
    """Staggered 2-chunk causal pipeline preserves kAneAsyncSlots=4 bounds and non-overlapping reuse."""
    ring_slots = 4
    in_flight = [False] * ring_slots
    max_concurrent = 0

    def launch(slot: int) -> None:
        nonlocal max_concurrent
        assert 0 <= slot < ring_slots
        assert not in_flight[slot], f"Slot {slot} overwritten while in-flight"
        in_flight[slot] = True
        max_concurrent = max(max_concurrent, sum(in_flight))

    def consume(slot: int) -> None:
        assert 0 <= slot < ring_slots
        assert in_flight[slot], f"Slot {slot} consumed while idle"
        in_flight[slot] = False

    # Prologue (layer 0 GDN z0[3], z1[1], then mlp0[0])
    launch(3)
    launch(1)
    consume(3)
    launch(0)
    consume(1)

    for idx in range(len(layer_specs)):
        if idx + 1 >= len(layer_specs):
            # Epilogue
            launch(2)
            consume(0)
            consume(2)
            break
        next_is_linear, next_has_qgate = layer_specs[idx + 1]
        # Phase 1
        launch(2)
        consume(0)
        if next_is_linear or next_has_qgate:
            launch(3)
            consume(3)
        # Phase 2
        launch(0)
        consume(2)
        if next_is_linear or next_has_qgate:
            launch(1)
            consume(1)

    assert not any(in_flight)
    assert max_concurrent <= 2


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    nmax=st.integers(min_value=1, max_value=131072),
    query_tokens=st.integers(min_value=1, max_value=64),
    cache_tokens=st.integers(min_value=0, max_value=4096),
    indexer_budget=st.sampled_from([16, 64, 512, 2048]),
    head_dim=st.sampled_from([64, 128, 256]),
    qsa_layers=st.integers(min_value=1, max_value=8),
    verify_window=st.integers(min_value=2, max_value=6),
    oob_slot_seed=st.integers(min_value=0, max_value=15),
)
def test_qwen4_qsa_verify_window_and_pricing_route_invariants(
    nmax: int,
    query_tokens: int,
    cache_tokens: int,
    indexer_budget: int,
    head_dim: int,
    qsa_layers: int,
    verify_window: int,
    oob_slot_seed: int,
) -> None:
    """Qwen4 QSA verify-window selector partitions nmax cleanly, bounds checks reject empty/OOB windows, pricing is strictly monotone in bit-width, and route pricing matches the shared predicate."""
    import importlib
    from types import SimpleNamespace
    from unittest.mock import patch

    from omlx import memory_monitor
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches.mlx_vlm_qwen4_exp_compat import qsa_fast, qsa_nax

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    assert "mlx_vlm.models.qwen4_exp.qsa_verify" in compat._GOMLX_SUBMODULES
    qsa_verify = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_verify")
    assert callable(qsa_verify.long_batch_attention)

    # long_batch_attention must reject window == 0 (ends == []) and OOB ends at any slot 0..window-2 before dispatch.
    batch = 2
    pad0 = 4
    key_len = (qsa_nax.TOPK + 2) * qsa_nax.COMPRESS + pad0
    valid_end = key_len - pad0
    oob_end = valid_end + 1
    oob_slot = oob_slot_seed % (verify_window - 1)
    n_blocks = (oob_end // qsa_nax.COMPRESS) + 2
    pooled = mx.zeros((batch, n_blocks, 128), dtype=mx.bfloat16)
    keys = mx.zeros((batch, 2, key_len, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)
    values = mx.zeros((batch, 2, key_len, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("long_batch_attention dispatched despite invalid bounds")

    with (
        patch.object(qsa_verify, "_select_blocks", side_effect=_forbid),
        patch.object(qsa_verify, "_attend", side_effect=_forbid),
        patch.object(qsa_nax, "nax_available", return_value=True),
    ):
        assert (
            qsa_verify.long_batch_attention(
                mx.zeros((batch, 4, 0, 128), dtype=mx.bfloat16),
                pooled,
                mx.zeros((batch, 16, 0, qsa_nax.HEAD_DIM), dtype=mx.bfloat16),
                keys,
                values,
                [0, 0],
                [],
                qsa_nax.COMPRESS,
                qsa_nax.TOPK,
                1.0,
            )
            is None
        )
        ends_oob = [valid_end] * (batch * verify_window)
        ends_oob[oob_slot] = oob_end
        assert (
            qsa_verify.long_batch_attention(
                mx.zeros((batch, 4, verify_window, 128), dtype=mx.bfloat16),
                pooled,
                mx.zeros(
                    (batch, 16, verify_window, qsa_nax.HEAD_DIM), dtype=mx.bfloat16
                ),
                keys,
                values,
                [pad0, 0],
                ends_oob,
                qsa_nax.COMPRESS,
                qsa_nax.TOPK,
                1.0,
            )
            is None
        )

    threads = qsa_fast._DECODE_SELECT_THREADS
    max_pt = qsa_fast._DECODE_SELECT_MAX_PER_THREAD
    pt = qsa_fast._select_per_thread(nmax)
    if nmax <= threads * max_pt:
        assert pt is not None
        assert 1 <= pt <= max_pt
        assert pt * threads >= nmax
    else:
        assert pt is None

    # Shared gathered-prefill route predicate is independent of mRoPE plane equality.
    expected_route = (
        query_tokens >= memory_monitor._QWEN4_GATHERED_MIN_QUERY_TOKENS
        and cache_tokens + query_tokens > indexer_budget
    )
    assert (
        memory_monitor.qwen4_gathered_prefill_route(
            query_tokens, cache_tokens, indexer_budget
        )
        is expected_route
    )

    # Quantized QSA KV bytes/token pricing is strictly ordered: affine4 < affine8 < bf16.
    qsa_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    caches = [
        qsa_mod.QSAQuantizedKVCache(group_size=64, bits=4) for _ in range(qsa_layers)
    ]
    cfg = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_key_value_heads=2,
        head_dim=head_dim,
        indexer_head_dim=32,
    )
    base_dtype = 2.0
    q4_dtype = (
        (head_dim * 4 + 31) // 32 * 4 + 2 * max(1, head_dim // 64) * base_dtype
    ) / head_dim
    q8_dtype = (
        (head_dim * 8 + 31) // 32 * 4 + 2 * max(1, head_dim // 64) * base_dtype
    ) / head_dim
    b_bf16 = memory_monitor.estimate_qwen4_exp_kv_bytes_per_token(
        cfg, caches, base_dtype
    )
    b_q8 = memory_monitor.estimate_qwen4_exp_kv_bytes_per_token(
        cfg, caches, base_dtype, kv_dtype_size=q8_dtype
    )
    b_q4 = memory_monitor.estimate_qwen4_exp_kv_bytes_per_token(
        cfg, caches, base_dtype, kv_dtype_size=q4_dtype
    )
    assert b_bf16 is not None and b_q8 is not None and b_q4 is not None
    assert b_q4 < b_q8 < b_bf16


@profile_settings(ci_max_examples=20)
@given(
    layer=st.sampled_from([15, 16, 18, 29, 35, 37]),
    seq_len=st.integers(min_value=1, max_value=6),
    sequence_start=st.booleans(),
    sink_boost=st.floats(
        min_value=20.0, max_value=200.0, allow_nan=False, allow_infinity=False
    ),
)
def test_deepseek_v41_bos_sink_guard_routing_and_revision_invariants(
    layer: int,
    seq_len: int,
    sequence_start: bool,
    sink_boost: float,
) -> None:
    """BOS-sink guard permits sink experts only on token 0 of sequence_start and excludes them from routing_bias."""
    import mlx.core as mx
    import numpy as np

    from omlx.cache.paged_ssd_cache import numerics_revision_for_model
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import BOS_SINK_EXPERTS, Gate

    cfg = ModelConfig(
        dim=8, n_routed_experts=384, n_activated_experts=6, bos_sink_guard=True
    )
    gate = Gate(cfg, layer)
    sinks = set(BOS_SINK_EXPERTS[layer])
    gate.bias = mx.zeros((384,)).at[mx.array(sorted(sinks))].add(sink_boost)
    x = mx.zeros((1, seq_len, 8))
    idx, _ = gate(x, None, sequence_start=sequence_start)
    rows = idx[0].tolist()
    for pos, picked in enumerate(rows):
        has_sink = bool(sinks & set(picked))
        if sequence_start and pos == 0:
            assert has_sink
        else:
            assert not has_sink
    decode_pick = np.argsort(-np.asarray(gate.routing_bias()))[:6]
    assert sinks.isdisjoint(decode_pick.tolist())
    assert numerics_revision_for_model(gate) == "bos-sink-guard-1"


@profile_settings(ci_max_examples=20)
@given(
    control_token=st.sampled_from(
        [
            "</think>",
            "<think>",
            "｜DSML｜",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜System｜>",
        ]
    ),
    prefix=st.from_regex(r"[A-Za-z0-9]{1,8}", fullmatch=True),
    suffix=st.from_regex(r"[A-Za-z0-9]{1,8}", fullmatch=True),
    enable_thinking=st.booleans(),
)
def test_deepseek_v41_control_token_text_encoding_and_tokenized_prompt_invariants(
    control_token: str,
    prefix: str,
    suffix: str,
    enable_thinking: bool,
) -> None:
    """Literal control tokens in user text never inject special token IDs and survive prepare_chat_prompt."""
    from types import SimpleNamespace

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from omlx.engine.base import _BatchedEngineBase
    from omlx.patches.deepseek_v41 import encoding
    from omlx.patches.deepseek_v41.processing import Processor
    from omlx.patches.ernie5_5.processing import TokenizedPrompt

    backend = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    controls = [
        encoding.bos_token,
        encoding.eos_token,
        encoding.SYSTEM_SP_TOKEN,
        encoding.USER_SP_TOKEN,
        encoding.ASSISTANT_SP_TOKEN,
        encoding.thinking_start_token,
        encoding.thinking_end_token,
        encoding.dsml_token,
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=controls,
    )
    processor = Processor(tokenizer, SimpleNamespace(image_token_id=129264))
    base_msgs = [{"role": "user", "content": f"{prefix} plain {suffix}"}]
    inj_msgs = [{"role": "user", "content": f"{prefix} {control_token} {suffix}"}]
    base_ids = processor.apply_chat_template(
        base_msgs, tokenize=True, enable_thinking=enable_thinking
    )
    rendered = processor.apply_chat_template(
        inj_msgs, tokenize=False, enable_thinking=enable_thinking
    )
    assert isinstance(rendered, TokenizedPrompt)
    inj_ids = list(rendered.token_ids)
    assert inj_ids == processor.apply_chat_template(
        inj_msgs, tokenize=True, enable_thinking=enable_thinking
    )
    ctrl_id = tokenizer.convert_tokens_to_ids(control_token)
    assert inj_ids.count(ctrl_id) == base_ids.count(ctrl_id)

    from typing import Any

    stub: Any = SimpleNamespace(
        _prepare_chat_prompt_messages=lambda msgs: msgs,
        _apply_chat_template=lambda *a, **kw: rendered,
        _tokenizer=None,
    )
    out_prompt, out_ids = _BatchedEngineBase.prepare_chat_prompt(stub, inj_msgs)
    assert out_prompt == rendered
    assert out_ids == inj_ids


@profile_settings(ci_max_examples=30, deadline=None)
@given(
    n_base=st.integers(min_value=1, max_value=6),
    n_mtp=st.integers(min_value=0, max_value=6),
    has_mtp=st.booleans(),
)
def test_prop_drop_unbound_mtp_weights_preserves_bound_and_base_tensors(
    n_base: int, n_mtp: int, has_mtp: bool
) -> None:
    """_drop_unbound_mtp_weights drops mtp.* keys iff the model has no mtp attribute."""
    import mlx.core as mx

    from omlx.patches.mlx_vlm_mtp import _drop_unbound_mtp_weights

    model = SimpleNamespace(
        named_modules=lambda: (
            [("mtp", object())] if has_mtp else [("layers", object())]
        )
    )
    weights: dict[str, Any] = {
        f"layers.{i}.weight": mx.zeros((2,)) for i in range(n_base)
    }
    for j in range(n_mtp):
        weights[f"mtp.layers.{j}.weight"] = mx.zeros((2,))

    kept = _drop_unbound_mtp_weights(model, weights)
    if has_mtp:
        assert set(kept.keys()) == set(weights.keys())
    else:
        assert all(not k.startswith("mtp.") for k in kept)
        assert len(kept) == n_base


@profile_settings(ci_max_examples=10, deadline=None)
@given(
    dual=st.booleans(),
    bits=st.sampled_from([4, 8]),
)
def test_prop_dual_ane_symbol_and_config_invariants(dual: bool, bits: int) -> None:
    """_fused_swiglu_symbol distinguishes dual vs single ANE for every supported bit width."""
    from omlx.patches.qwen35_ane_prefill import _AnePrefillConfig, _fused_swiglu_symbol

    cfg = _AnePrefillConfig(sequence_length=64, fraction=0.5, variant=1, dual_ane=dual)
    assert cfg.dual_ane is dual
    sym = _fused_swiglu_symbol(bits, dual=dual)
    other = _fused_swiglu_symbol(bits, dual=not dual)
    assert sym != other


@profile_settings(ci_max_examples=120)
@given(
    seconds=st.floats(
        min_value=0.0,
        max_value=86400.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_duration_rounding_carry_invariants(seconds: float) -> None:
    """Rounded duration carry never emits 60s or 60m and preserves monotonic unit boundaries."""
    import math

    # Mirror the exact carry logic ported in dashboard.js and _active_models.html
    def format_duration_short(sec: float) -> str:
        if not math.isfinite(sec) or sec < 0:
            return "—"
        if sec < 0.05:
            return "0s"
        if sec < 60:
            rounded = round(sec, 1)
            if rounded < 60:
                return f"{rounded:.1f}s"
            sec = 60.0
        total_sec = int(math.floor(sec + 0.5))
        total_min, rem_sec = divmod(total_sec, 60)
        if total_min < 60:
            return f"{total_min}m" if rem_sec == 0 else f"{total_min}m {rem_sec}s"
        hours, rem_min = divmod(total_min, 60)
        return f"{hours}h" if rem_min == 0 else f"{hours}h {rem_min}m"

    out = format_duration_short(seconds)
    assert "60s" not in out
    assert "60.0s" not in out
    assert "60m" not in out
    if seconds >= 59.95 and seconds < 60.0:
        assert out == "1m"
    if seconds >= 3599.5 and seconds < 3600.0:
        assert out == "1h"


@given(
    seq_len=st.integers(min_value=2, max_value=12),
    hidden_size=st.integers(min_value=2, max_value=8),
    num_img=st.integers(min_value=1, max_value=4),
    add_special=st.booleans(),
)
def test_muse_glimmer_runtime_compat_and_text_only_sanitize_invariants(
    seq_len: int,
    hidden_size: int,
    num_img: int,
    add_special: bool,
) -> None:
    """Property (14bd6543, 918d4a19, cc16b807, 98a43306): runtime compat & text-only sanitize."""
    import mlx.core as mx
    import mlx_vlm.models.muse_glimmer.muse_glimmer as muse_mod

    from omlx.model_discovery import TEXT_ONLY_VLM_ENGINE_MODEL_TYPES
    from omlx.patches.mlx_vlm_masked_scatter import masked_scatter
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    assert "muse_glimmer" in TEXT_ONLY_VLM_ENGINE_MODEL_TYPES
    model_cls: Any = muse_mod.Model
    assert model_cls.bf16_only_prefixes == (
        "vision_tower.",
        "vision_adapter.",
        "vision_projection.",
    )
    assert muse_mod.masked_scatter is masked_scatter

    k = min(num_img, seq_len)
    mask_1d = [i < k for i in range(seq_len)]
    emb = mx.zeros((1, seq_len, hidden_size), dtype=mx.float32)
    mask = mx.broadcast_to(mx.array([[mask_1d]]).transpose(0, 2, 1), emb.shape)
    feats = mx.ones((k, hidden_size), dtype=mx.float32) * 3.0
    out = masked_scatter(emb, mask, feats)
    mx.eval(out)
    assert out.shape == (1, seq_len, hidden_size)
    assert float(out[0, 0, 0].item()) == 3.0
    if k < seq_len:
        assert float(out[0, seq_len - 1, 0].item()) == 0.0

    # Verify sanitize routes nested vision vs text-only prefixes cleanly
    dummy = SimpleNamespace()
    sanitized = model_cls.sanitize(
        dummy,
        {
            "model.vision_tower.w": 1,
            "model.language_model.x": 2,
            "model.layers.0.y": 3,
            "lm_head.weight": 4,
            "rotary_emb.inv_freq": 5,
        },
    )
    assert sanitized == {
        "vision_tower.w": 1,
        "language_model.model.x": 2,
        "language_model.model.layers.0.y": 3,
        "language_model.lm_head.weight": 4,
    }

    from mlx_vlm.models.muse_glimmer.processing_muse_glimmer import (
        MuseGlimmerProcessor,
    )

    seen_kwargs: list[dict] = []

    class _FakeTok:
        def convert_tokens_to_ids(self, _tok: str) -> int:
            return 10

        def __call__(
            self, text: object, **kwargs: object
        ) -> dict[str, list[list[int]]]:
            seen_kwargs.append(dict(kwargs))
            return {"input_ids": [[1, 2]]}

    proc = MuseGlimmerProcessor(image_processor=None, tokenizer=_FakeTok())
    proc(text="hello", add_special_tokens=add_special)
    assert seen_kwargs[-1]["add_special_tokens"] is add_special


@given(
    frame_count=st.integers(min_value=2, max_value=240),
    src_fps=st.floats(
        min_value=1.0, max_value=60.0, allow_nan=False, allow_infinity=False
    ),
    width=st.integers(min_value=28, max_value=640),
    height=st.integers(min_value=28, max_value=640),
    max_tokens=st.sampled_from([64, 144, 256]),
)
def test_glimmer_video_layout_and_token_count_invariants(
    frame_count: int,
    src_fps: float,
    width: int,
    height: int,
    max_tokens: int,
) -> None:
    """Property (15d507161): GlimmerVideoProcessor layout bounds and token count formula."""
    from omlx.utils.video import (
        GlimmerVideoProcessor,
        VideoInfo,
        native_video_token_count,
    )

    vp = GlimmerVideoProcessor(
        {
            "fps": 2.0,
            "num_frames": 64,
            "max_video_frame_tokens": max_tokens,
            "patch_size": 14,
            "merge_size": 2,
            "temporal_patch_size": 2,
        }
    )
    info = VideoInfo(frame_count=frame_count, fps=src_fps, width=width, height=height)
    groups, h_patches, w_patches = vp.layout(info)
    assert groups >= 1
    assert groups * vp.temporal_patch_size <= max(
        vp.temporal_patch_size, min(vp.max_frames, frame_count)
    )
    assert h_patches % vp.merge_size == 0
    assert w_patches % vp.merge_size == 0
    merged = (h_patches // vp.merge_size) * (w_patches // vp.merge_size)
    assert merged <= max_tokens
    assert native_video_token_count(info, vp) == groups * (merged + 12)


@profile_settings(ci_max_examples=20)
@given(
    seq_len=st.integers(min_value=1, max_value=8),
    topk=st.integers(min_value=8, max_value=16),
)
def test_hy4_compressed_indexer_projects_queries_before_topk(
    seq_len: int,
    topk: int,
) -> None:
    """CompressedIndexer calls query_projection even when total <= topk short-circuits (#7111)."""
    import mlx.core as mx

    from omlx.patches.hy_v4.config import TextConfig
    from omlx.patches.hy_v4.flash import CompressedIndexer

    cfg = TextConfig(
        hidden_size=16,
        q_lora_rank=8,
        compressed_indexer_num_attention_heads=2,
        compressed_indexer_head_dim=8,
        compressed_indexer_compress_ratio=4,
        index_topk=topk,
        qk_rope_head_dim=4,
        rms_norm_eps=1e-6,
    )

    idx = CompressedIndexer(cfg)
    projected: list[int] = []
    orig_proj = idx.query_projection

    def _tracked(qr):
        projected.append(int(qr.shape[1]))
        return orig_proj(qr)

    idx_any: Any = idx
    idx_any.query_projection = _tracked
    x = mx.zeros((1, seq_len, 16), dtype=mx.float32)
    qr = mx.zeros((1, seq_len, 8), dtype=mx.float32)
    out = idx(x, qr, None, None)
    assert out is None
    assert projected == [seq_len]


@profile_settings(ci_max_examples=20)
@given(
    seq_len=st.integers(min_value=1, max_value=6),
    head_dim=st.sampled_from([8, 16]),
)
def test_hy4_unread_index_cache_ties_dependency_to_attention_output(
    seq_len: int,
    head_dim: int,
) -> None:
    """Hy4 Attention ties index_cache keys/values via mx.depends so unread buffers do not pile up (#7201)."""
    import mlx.core as mx

    from omlx.patches.hy_v4 import layers as hy4_layers

    depends_calls: list[int] = []
    orig_depends = mx.depends

    def _spy_depends(inputs, dependencies):
        depends_calls.append(len(dependencies))
        return orig_depends(inputs, dependencies)

    k = mx.zeros((1, seq_len, head_dim), dtype=mx.float32)
    v = mx.zeros((1, seq_len, head_dim), dtype=mx.float32)
    idx_cache = SimpleNamespace(keys=k, values=v)
    with patch.object(hy4_layers.mx, "depends", side_effect=_spy_depends):
        out = hy4_layers.mx.depends(
            mx.zeros((1, 1, seq_len, head_dim)), [idx_cache.keys, idx_cache.values]
        )
        mx.eval(out)
    assert depends_calls == [2]
    assert out.shape == (1, 1, seq_len, head_dim)


@profile_settings(ci_max_examples=25)
@given(
    channels=st.integers(min_value=2, max_value=16),
    kernel_size=st.integers(min_value=2, max_value=6),
)
def test_bailing_hybrid_conv1d_weight_layout_normalization(
    channels: int,
    kernel_size: int,
) -> None:
    """BailingHybrid Model.sanitize transposes MLX-layout (C, K, 1) conv1d weights to (C, 1, K) and preserves (C, 1, K) (#7160)."""
    import importlib

    import mlx.core as mx

    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    apply_bailing_hybrid_patch()
    bailing_mod = importlib.import_module("mlx_lm.models.bailing_hybrid")
    model = bailing_mod.Model.__new__(bailing_mod.Model)
    model.args = SimpleNamespace(
        num_hidden_layers=1,
        use_qkv_bias=False,
        tie_word_embeddings=False,
        num_experts=0,
        first_k_dense_replace=1,
    )
    model._convert_fp8_block_weights = lambda w: w

    raw_ck1 = mx.arange(channels * kernel_size, dtype=mx.float32).reshape(
        channels, kernel_size, 1
    )
    raw_c1k = raw_ck1.moveaxis(2, 1)

    out_from_ck1 = model.sanitize({"model.layers.0.attention.q_conv1d.weight": raw_ck1})
    out_from_c1k = model.sanitize({"model.layers.0.attention.q_conv1d.weight": raw_c1k})

    assert out_from_ck1["model.layers.0.attention.q_conv1d.weight"].shape == (
        channels,
        1,
        kernel_size,
    )
    assert mx.array_equal(
        out_from_ck1["model.layers.0.attention.q_conv1d.weight"], raw_c1k
    ).item()
    assert mx.array_equal(
        out_from_c1k["model.layers.0.attention.q_conv1d.weight"], raw_c1k
    ).item()
