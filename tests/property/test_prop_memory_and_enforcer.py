# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 3: Memory Monitor & Process Enforcer (Families 3.1-3.2)."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

from unittest.mock import patch

from hypothesis import assume, given, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from omlx import process_memory_enforcer as pme
from omlx import settings as omlx_settings
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.memory_monitor import (
    MemoryMonitor,
    _DeepSeekV41PrefillMemoryProfile,
    _DeepSeekV4PrefillMemoryProfile,
    _GLM5NextPrefillMemoryProfile,
    _Qwen4ExpPrefillMemoryProfile,
    estimate_unfused_sdpa_call_bytes,
)
from omlx.process_memory_enforcer import (
    ProcessMemoryEnforcer,
    get_effective_metal_cap_bytes,
    preview_tier_ceilings,
    tier_reserve_bytes,
)


# ---------------------------------------------------------------------------
# Family 3.1: Memory Ceiling, Tier Thresholds & Emergency Abort/Reclaim
# ---------------------------------------------------------------------------


@given(
    total_ram_gb=st.integers(min_value=16, max_value=512),
    tier=st.sampled_from(["safe", "balanced", "aggressive", "custom"]),
    custom_gb=st.floats(min_value=4.0, max_value=512.0, allow_nan=False, allow_infinity=False),
    use_soft_override=st.booleans(),
    use_hard_override=st.booleans(),
    soft_frac=st.floats(min_value=0.05, max_value=0.99, allow_nan=False, allow_infinity=False),
    hard_frac=st.floats(min_value=0.05, max_value=0.99, allow_nan=False, allow_infinity=False),
)
def test_tier_reserve_bytes_and_ceilings_monotonic_bounds(
    total_ram_gb: int,
    tier: str,
    custom_gb: float,
    use_soft_override: bool,
    use_hard_override: bool,
    soft_frac: float,
    hard_frac: float,
) -> None:
    soft_override = soft_frac if use_soft_override else None
    hard_override = hard_frac if use_hard_override else None
    total_ram = total_ram_gb * 1024**3
    r_safe = tier_reserve_bytes("safe", total_ram)
    r_bal = tier_reserve_bytes("balanced", total_ram)
    r_agg = tier_reserve_bytes("aggressive", total_ram)
    assert r_safe >= r_bal >= r_agg > 0
    assert tier_reserve_bytes(tier, total_ram) > 0

    pool = SimpleNamespace(
        loaded_models={},
        _lock=None,
        get_total_resident_memory=lambda: 0,
        _scheduler_config=None,
    )
    vm_stats = {
        "free": total_ram // 2,
        "inactive": total_ram // 4,
        "active": total_ram // 8,
        "external": total_ram // 8,
    }
    metal_cap_sim = int(total_ram * 0.75)
    with (
        patch.object(omlx_settings, "get_system_memory", return_value=total_ram),
        patch.object(pme, "get_macos_vm_stats", return_value=vm_stats),
        patch.object(pme, "get_phys_footprint", return_value=1024**3),
        patch.object(pme, "get_graphics_footprint", return_value=512 * 1024**2),
        patch.object(pme, "get_graphics_footprint_compressed", return_value=0),
        patch.object(pme, "get_effective_metal_cap_bytes", return_value=metal_cap_sim),
    ):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=pool,
            memory_guard_tier=tier,
            memory_guard_custom_ceiling_gb=custom_gb,
            soft_threshold=soft_override,
            hard_threshold=hard_override,
        )
        soft_b = enforcer._soft_bytes()
        hard_b = enforcer._hard_bytes()
        final_c = enforcer.get_final_ceiling()
        abort_b = enforcer._get_abort_limit_bytes()

    assert final_c > 0
    assert final_c <= metal_cap_sim + 512 * 1024**2
    assert 0 < enforcer._soft_threshold <= enforcer._hard_threshold <= 1.0
    assert 0 < soft_b <= hard_b <= final_c
    assert abort_b >= final_c
    if tier == "custom" and custom_gb > 0:
        assert abort_b == final_c


@given(
    total_ram_gb=st.integers(min_value=16, max_value=512),
    free_frac=st.floats(
        min_value=0.1, max_value=0.6, allow_nan=False, allow_infinity=False
    ),
    inactive_frac=st.floats(
        min_value=0.05, max_value=0.3, allow_nan=False, allow_infinity=False
    ),
    metal_cap_frac=st.floats(
        min_value=0.5, max_value=0.9, allow_nan=False, allow_infinity=False
    ),
)
def test_preview_tier_ceilings_ordering(
    total_ram_gb: int,
    free_frac: float,
    inactive_frac: float,
    metal_cap_frac: float,
) -> None:
    total_ram = total_ram_gb * 1024**3
    free_bytes = int(total_ram * free_frac)
    inactive_bytes = int(total_ram * inactive_frac)
    active_bytes = max(0, total_ram - free_bytes - inactive_bytes) // 2
    vm_stats = {
        "free": free_bytes,
        "inactive": inactive_bytes,
        "active": active_bytes,
        "external": active_bytes // 2,
    }
    metal_cap_sim = int(total_ram * metal_cap_frac)
    with (
        patch.object(omlx_settings, "get_system_memory", return_value=total_ram),
        patch.object(pme, "get_macos_vm_stats", return_value=vm_stats),
        patch.object(pme, "get_phys_footprint", return_value=1024**3),
        patch.object(pme, "get_graphics_footprint", return_value=512 * 1024**2),
        patch.object(pme, "get_graphics_footprint_compressed", return_value=0),
        patch.object(pme, "get_effective_metal_cap_bytes", return_value=metal_cap_sim),
    ):
        ceilings = preview_tier_ceilings()

    assert set(ceilings.keys()) >= {"safe", "balanced", "aggressive", "custom"}
    assert ceilings["safe"]["reserve_bytes"] >= ceilings["balanced"]["reserve_bytes"]
    assert ceilings["balanced"]["reserve_bytes"] >= ceilings["aggressive"]["reserve_bytes"]
    assert (
        ceilings["safe"]["ceiling_bytes"]
        <= ceilings["balanced"]["ceiling_bytes"]
        <= ceilings["aggressive"]["ceiling_bytes"]
    )
    for tier in ("safe", "balanced", "aggressive", "custom"):
        assert ceilings[tier]["ceiling_bytes"] > 0
        assert ceilings[tier]["binding"] in {"static", "dynamic", "metal_cap"}


class MemoryEnforcerPressureStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.aborted = False
        self.drained_hot = 0
        self.reclaimed_sched = 0
        self.usage_bytes = 10 * 1024**3
        self.hot_bytes = 0
        self.pool_bytes = 0
        self.reclaim_available = False

        pool = EnginePool()
        dummy_scheduler = SimpleNamespace(
            set_memory_limit=lambda *args, **kwargs: None,
            request_idle_reclaim=lambda: None,
            adjust_store_cache_cap=lambda *args, **kwargs: None,
        )
        pool._entries["pinned-model"] = EngineEntry(
            model_id="pinned-model",
            model_path="/tmp/fake/pinned-model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1024**3,
            engine=SimpleNamespace(scheduler=dummy_scheduler),
            is_pinned=True,
            last_access=1.0,
        )
        self.enforcer = ProcessMemoryEnforcer(
            engine_pool=pool,
            memory_guard_tier="balanced",
        )
        self.enforcer._running = True
        self.ceiling = self.enforcer.get_final_ceiling()
        self.abort_limit = self.enforcer._get_abort_limit_bytes()
        self.enforcer._get_hard_limit_bytes = lambda: self.ceiling
        self.enforcer._get_abort_limit_bytes = lambda: self.abort_limit
        self.enforcer._current_usage_bytes = lambda: self.usage_bytes
        self.enforcer._hot_cache_used_bytes = lambda: self.hot_bytes
        self.enforcer._pool_bytes = lambda: self.pool_bytes
        self.enforcer._has_active_requests = lambda: True

        def _shrink_hot(bytes_to_free: int, protected_hashes=None) -> int:
            freed = min(self.hot_bytes, max(0, bytes_to_free))
            self.hot_bytes -= freed
            self.usage_bytes = max(0, self.usage_bytes - freed)
            self.drained_hot += freed
            return freed

        def _sched_reclaim(freed_hot: int, relieves: bool = False) -> int:
            self.reclaimed_sched += max(0, freed_hot)
            return 1 if self.reclaim_available else 0

        async def _abort() -> int:
            self.aborted = True
            return 1

        self.enforcer._shrink_hot_cache_by = _shrink_hot
        self.enforcer._request_scheduler_cache_reclaim = _sched_reclaim
        self.enforcer._abort_loaded_requests_for_memory_emergency = _abort
        self._loop = asyncio.new_event_loop()

    def teardown(self) -> None:
        self._loop.close()

    @rule(
        usage_ratio=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
        hot_ratio=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
        pool_ratio=st.floats(min_value=0.0, max_value=0.3, allow_nan=False, allow_infinity=False),
        reclaim_available=st.booleans(),
    )
    def step_pressure(
        self,
        usage_ratio: float,
        hot_ratio: float,
        pool_ratio: float,
        reclaim_available: bool,
    ) -> None:
        self.aborted = False
        self.reclaim_available = reclaim_available
        self.usage_bytes = int(self.ceiling * usage_ratio)
        self.hot_bytes = min(self.usage_bytes, int(self.ceiling * hot_ratio))
        self.pool_bytes = min(self.usage_bytes - self.hot_bytes, int(self.ceiling * pool_ratio))
        ceiling = self.ceiling
        soft = int(ceiling * self.enforcer._soft_threshold)
        hard = int(ceiling * self.enforcer._hard_threshold)
        emergency_limit = self.abort_limit if self.abort_limit > 0 else ceiling
        max_hot_freed = (
            min(self.hot_bytes, max(0, self.usage_bytes - soft))
            if self.usage_bytes >= hard
            else 0
        )
        could_avoid_emergency = (self.usage_bytes - max_hot_freed) < emergency_limit
        guaranteed_emergency = (
            self.usage_bytes - self.hot_bytes
            >= emergency_limit + pme._EMERGENCY_OVER_CEILING_MARGIN_BYTES
        )

        self._loop.run_until_complete(self.enforcer._check_and_enforce())

        if self.usage_bytes < soft:
            assert self.enforcer.get_pressure_level() == "ok"
            assert self.enforcer._pressure_reclaim_grace_polls == 0
        elif self.usage_bytes < hard:
            assert self.enforcer.get_pressure_level() == "soft"
        else:
            assert self.enforcer.get_pressure_level() == "hard"

        if could_avoid_emergency:
            assert not self.aborted
        if guaranteed_emergency:
            assert self.aborted

    @invariant()
    def pressure_level_valid(self) -> None:
        lvl = self.enforcer.get_pressure_level()
        assert lvl in {"ok", "soft", "hard"}
        assert 0 <= self.enforcer._pressure_reclaim_grace_polls <= self.enforcer._PRESSURE_RECLAIM_GRACE_POLLS_MAX
        if lvl == "ok":
            assert self.enforcer._pressure_reclaim_grace_polls == 0


TestMemoryEnforcerPressureStateMachine = MemoryEnforcerPressureStateMachine.TestCase


# ---------------------------------------------------------------------------
# Family 3.2: Prefill Memory Estimation, SDPA256 & Transient Headroom
# ---------------------------------------------------------------------------


@given(
    q1=st.integers(min_value=1, max_value=2048),
    q2=st.integers(min_value=1, max_value=2048),
    kv1=st.integers(min_value=1, max_value=8192),
    kv2=st.integers(min_value=1, max_value=8192),
    gathered=st.booleans(),
)
def test_prefill_memory_profiles_monotonic_and_non_negative(
    q1: int,
    q2: int,
    kv1: int,
    kv2: int,
    gathered: bool,
) -> None:
    q_lo, q_hi = min(q1, q2), max(q1, q2)
    kv_lo, kv_hi = min(kv1, kv2), max(kv1, kv2)

    profiles = [
        _DeepSeekV4PrefillMemoryProfile(
            local_layers=4,
            ratio4_layers=2,
            ratio128_layers=2,
            num_attention_heads=16,
            head_dim=128,
            sliding_window=512,
            index_n_heads=8,
            index_head_dim=64,
            index_topk=256,
            dtype_size=2.0,
        ),
        _Qwen4ExpPrefillMemoryProfile(
            qsa_layers=8,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            indexer_n_heads=4,
            indexer_head_dim=64,
            indexer_budget=512,
            compress_ratio=4,
            dtype_size=2.0,
            score_dtype_size=2.0,
        ),
        _GLM5NextPrefillMemoryProfile(
            sparse_layers=4,
            linear_layers=4,
            num_attention_heads=16,
            qk_nope_head_dim=64,
            v_head_dim=64,
            kv_lora_rank=128,
            index_n_heads=8,
            index_head_dim=64,
            index_topk=256,
            index_kpool=128,
            linear_num_heads=8,
            linear_head_dim=64,
            moe_top_k=4,
            hidden_size=2048,
            dtype_size=2.0,
            score_dtype_size=2.0,
            fused_sparse_kernels=True,
        ),
        _DeepSeekV41PrefillMemoryProfile(
            num_attention_heads=16,
            head_dim=128,
            dim=2048,
            window_size=512,
            index_topk=256,
            index_n_heads=8,
            index_head_dim=64,
            n_activated_experts=4,
            moe_inter_dim=1024,
            hc_mult=2,
            resident_kv_bytes_per_token=4096,
            dtype_size=2.0,
        ),
    ]

    for prof in profiles:
        if isinstance(prof, _Qwen4ExpPrefillMemoryProfile):
            t_lo = prof.estimate_prefill_transient_bytes(q_lo, kv_hi, gathered_core=gathered)
            t_hi = prof.estimate_prefill_transient_bytes(q_hi, kv_hi, gathered_core=gathered)
        else:
            t_lo = prof.estimate_prefill_transient_bytes(q_lo, kv_hi)
            t_hi = prof.estimate_prefill_transient_bytes(q_hi, kv_hi)
        assert t_lo >= 0
        assert t_hi >= t_lo

        r_lo = prof.estimate_resident_kv_bytes(kv_lo, chunk_tokens=q_lo)
        r_hi = prof.estimate_resident_kv_bytes(kv_hi, chunk_tokens=q_hi)
        assert r_lo >= 0
        assert r_hi >= r_lo

    # Bounded sparse/sliding profiles stay strictly below naive full-context unfused SDPA on long contexts
    dense_sdpa = estimate_unfused_sdpa_call_bytes(16, 1024, 16384, 128, 2.0)
    assert profiles[3].estimate_prefill_transient_bytes(1024, 16384) < dense_sdpa


@given(
    num_layers=st.integers(min_value=1, max_value=64),
    num_kv_heads=st.integers(min_value=1, max_value=16),
    head_dim=st.sampled_from([64, 128, 256]),
    seq_len=st.integers(min_value=1, max_value=8192),
    cached_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    chunk_size=st.integers(min_value=1, max_value=2048),
)
def test_memory_monitor_prefill_peak_and_unfused_sdpa_bounds(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    cached_frac: float,
    chunk_size: int,
) -> None:
    monitor = MemoryMonitor(max_kv_cache_memory=16 * 1024**3)
    monitor.set_model_info(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype_size=2.0,
    )
    cached_tokens = int(seq_len * cached_frac)
    new_tokens = max(0, seq_len - cached_tokens)
    peak = monitor.estimate_prefill_peak_bytes(
        new_tokens, min(chunk_size, max(1, new_tokens)), cached_tokens=cached_tokens
    )
    assert math.isfinite(peak) and peak >= 0.0
    assert monitor.estimate_prompt_kv_bytes(0) == 0

    sdpa_small = estimate_unfused_sdpa_call_bytes(num_kv_heads, 64, 512, head_dim)
    sdpa_large = estimate_unfused_sdpa_call_bytes(num_kv_heads, 256, 2048, head_dim)
    assert sdpa_small >= 0
    assert sdpa_large >= sdpa_small


@given(
    n_attn=st.integers(min_value=1, max_value=24),
    n_gdp=st.integers(min_value=0, max_value=48),
    n_sparse=st.integers(min_value=1, max_value=24),
    n_kv_heads=st.integers(min_value=1, max_value=8),
    head_dim=st.sampled_from([64, 128, 256]),
    v_head_dim=st.sampled_from([64, 128, 256]),
    index_head_dim=st.sampled_from([32, 64, 128]),
    kv_bytes=st.sampled_from([1.0, 2.0]),
)
def test_mistral_large5_keys_only_indexer_kv_pricing_properties(
    n_attn: int,
    n_gdp: int,
    n_sparse: int,
    n_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    index_head_dim: int,
    kv_bytes: float,
) -> None:
    from omlx.memory_monitor import estimate_mistral_large5_kv_bytes_per_token
    from omlx.patches.mistral_large5.config import TextConfig

    sparse_count = min(n_sparse, n_attn)
    total_layers = n_attn + n_gdp
    cfg = TextConfig(
        num_hidden_layers=total_layers,
        layer_types=["full_attention"] * n_attn + ["linear_attention"] * n_gdp,
        ffn_layer_types=["dense"] * total_layers,
        index_topk_pattern=["F"] * sparse_count + ["D"] * (total_layers - sparse_count),
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        index_head_dim=index_head_dim,
    )
    got = estimate_mistral_large5_kv_bytes_per_token(cfg, kv_bytes)
    kv_width = n_kv_heads * (head_dim + v_head_dim)
    attn_only = float(n_attn * kv_width * kv_bytes)
    expected = float((n_attn * kv_width + sparse_count * index_head_dim) * kv_bytes)
    kv_overcount = float(
        (n_attn * kv_width + sparse_count * 2 * index_head_dim) * kv_bytes
    )
    assert got == expected
    assert attn_only < got < kv_overcount

    # Adding GDP layers does not change per-token KV cost (fixed recurrent state).
    more_total = total_layers + 8
    cfg_more_gdp = TextConfig(
        num_hidden_layers=more_total,
        layer_types=["full_attention"] * n_attn + ["linear_attention"] * (n_gdp + 8),
        ffn_layer_types=["dense"] * more_total,
        index_topk_pattern=["F"] * sparse_count + ["D"] * (more_total - sparse_count),
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        index_head_dim=index_head_dim,
    )
    assert estimate_mistral_large5_kv_bytes_per_token(cfg_more_gdp, kv_bytes) == got


@given(
    total_ram_gb=st.integers(min_value=24, max_value=256),
    tier=st.sampled_from(["safe", "balanced", "aggressive", "custom"]),
    custom_gb=st.integers(min_value=0, max_value=300),
    cap_gb=st.integers(min_value=8, max_value=300),
)
def test_wired_limit_target_and_metal_cap_custom_ceiling_invariants(
    total_ram_gb: int,
    tier: str,
    custom_gb: int,
    cap_gb: int,
) -> None:
    """Property (#6577): wired limit target clamps to positive custom ceilings on custom tier and falls back otherwise."""
    from unittest.mock import MagicMock

    total_bytes = total_ram_gb * 1024**3
    custom_bytes = custom_gb * 1024**3
    cap_bytes = cap_gb * 1024**3

    enforcer = ProcessMemoryEnforcer(
        engine_pool=MagicMock(),
        memory_guard_tier=tier,
        memory_guard_custom_ceiling_gb=float(custom_gb),
    )
    with (
        patch("omlx.settings.get_system_memory", return_value=total_bytes),
        patch(
            "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
            return_value=cap_bytes,
        ),
        patch(
            "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
            return_value=cap_bytes,
        ),
        patch("omlx.process_memory_enforcer.mx") as mock_mx,
    ):
        mock_mx.set_wired_limit.return_value = 0
        static_ceiling = enforcer._get_static_ceiling()
        target = enforcer._get_wired_limit_target()

        if tier == "custom" and custom_gb > 0:
            assert target == min(static_ceiling, custom_bytes)
        else:
            assert target == static_ceiling

        applied, _ = pme._apply_metal_wired_limit(target, wired_bytes=static_ceiling)
        expected_wired = max(target, static_ceiling)
        expected_applied = min(cap_bytes, expected_wired)
        assert applied == expected_applied
        mock_mx.set_wired_limit.assert_called_once_with(expected_applied)
