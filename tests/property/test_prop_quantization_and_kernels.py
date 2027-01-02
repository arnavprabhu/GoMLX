# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 8: Quantization & Custom Kernels (Families 8.1-8.4)."""

from __future__ import annotations

import io
import json
import math
import shutil
import struct
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    rule,
    run_state_machine_as_test,
)

from omlx import _sym_vq, oq, sym_block_int
from omlx.gguf import (
    GgufError,
    _Reader,
    file_kind,
    find_models,
    is_split_variant,
    projector_rank,
    split_file_groups,
    tensor_bytes,
)
from omlx.model_discovery import VLM_NATIVE_TEXT_MODEL_TYPES, detect_model_type
from omlx.model_settings import QWEN4_EXP_MODEL_TYPES
from omlx.oq import (
    OQImatrixCollector,
    OQImatrixEntry,
    _TrackedTensor,
    resolve_output_name,
    universal_quant_predicate,
    validate_gemma4_assistant_pair,
)
from omlx.oqh import format as oqh_fmt
from omlx.oqh import loading as oqh_loading
from omlx.oqh import modules as oqh_modules
from omlx.oqh import runtime as oqh_runtime
from omlx.oqh import targets as oqh_targets
from omlx.oqh import writer as oqh_writer
from omlx.oqh.quantize import (
    dequantize,
    dequantize_affine,
    quantize,
    quantize_affine,
)
from omlx.sym_block_int import (
    _AUTO_BUDGET_BPW,
    SYM_CODEBOOKS,
    SYM_NONUNIFORM_BITS,
    SYM_SUPPORTED_BITS,
    SYM_VQ_BITS,
    SymBlockLinear,
    SymSwitchLinear,
    _hessian_refine_full_gpu,
    _hessian_refine_nonuniform_gpu,
    _is_mtp_key,
    _nearest_lut_idx,
    _refit_block_scales_full_h,
    _sym_lut_array,
    _sym_pack_words,
    _unpack_sym_codes,
    compute_block_hessian,
    estimate_sym_block_int,
    fast,
    pack_sym_weights,
    plan_sym_bits_by_sensitivity,
    quantize_checkpoint_streaming,
)

from .conftest import profile_settings

# ---------------------------------------------------------------------------
# Family 8.1: oQ/oQh/SymBlock Quantization Plan, Sanitization & MTP Merge
# ---------------------------------------------------------------------------


def _oqh_refine_ctx():
    """Use real Metal refinement on GPU, or a monotonic CPU noop when Metal is unavailable."""
    if mx.metal.is_available():
        return nullcontext()

    def _cpu_noop_refine(w3, u3, s64, b64, h, b, gs):
        err = mx.repeat(s64, gs, axis=-1) * u3 + mx.repeat(b64, gs, axis=-1) - w3
        obj = float(mx.sum(err * (err @ h)).item())
        return u3, obj, obj

    return patch.object(oq, "_refine_code_block", side_effect=_cpu_noop_refine)


@profile_settings(ci_max_examples=8)
@given(
    out_dim=st.sampled_from([64, 128]),
    in_dim=st.sampled_from([128, 256]),
    bits=st.sampled_from([4, 6, 8]),
    oq_level=st.sampled_from([3, 4, 5, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oqh_quantize_dequantize_and_pack_sym_weights_invariants(
    out_dim: int,
    in_dim: int,
    bits: int,
    oq_level: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    w = mx.random.normal((out_dim, in_dim), dtype=mx.float32) * 0.1
    packed, scales = pack_sym_weights(w, bits=bits, hadamard=True, mse_clip=True)
    mx.eval(packed, scales)
    assert packed.shape[0] == out_dim
    assert bool(mx.all(mx.isfinite(scales)).item())

    gram = mx.eye(in_dim, dtype=mx.float32)[None]
    signs = mx.ones((in_dim,), dtype=mx.float32)
    with _oqh_refine_ctx():
        q_packed, rscale, before, after = quantize(
            w, gram, bits=bits, signs=signs, block=128
        )
    assert math.isfinite(before) and math.isfinite(after)
    assert after <= before + 1e-4
    assert bool(mx.all(mx.isfinite(rscale)).item())
    recon = dequantize(q_packed, rscale, bits=bits, signs=signs, block=128)
    mx.eval(recon)
    assert recon.shape == w.shape
    assert bool(mx.all(mx.isfinite(recon)).item())

    out_name = resolve_output_name("org/MyModel", oq_level=oq_level, hadamard=True)
    assert f"oQ{oq_level}" in out_name or "MyModel" in out_name

    # universal_quant_predicate skips MoE router, vision, audio, and SSM dt_bias tensors
    assert (
        universal_quant_predicate("model.layers.0.mlp.gate", object(), {"num_experts": 8}, oq_level=oq_level)
        is False
    )
    assert (
        universal_quant_predicate("vision_tower.encoder.layers.0.fc1", object(), {}, oq_level=oq_level)
        is False
    )
    # validate_gemma4_assistant_pair accepts matching hidden_size and rejects mismatch
    base_cfg = {"model_type": "gemma4", "text_config": {"hidden_size": 256}}
    asst_cfg = {
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 256,
        "text_config": {"num_hidden_layers": 2},
    }
    validate_gemma4_assistant_pair(base_cfg, asst_cfg)
    try:
        validate_gemma4_assistant_pair(base_cfg, {**asst_cfg, "backbone_hidden_size": 999})
        raise AssertionError("Expected ValueError on mismatched backbone_hidden_size")
    except ValueError:
        pass


@profile_settings(ci_max_examples=12, deadline=None)
@given(
    out_dim=st.sampled_from([16, 32]),
    in_dim=st.sampled_from([128, 256]),
    bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oqh_all_supported_bits_row_scale_and_affine_invariants(
    out_dim: int,
    in_dim: int,
    bits: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    block = oqh_fmt.block_for(in_dim)
    signs = mx.array(oqh_fmt.make_signs(f"prop_{seed}", in_dim)).astype(mx.float32)
    w = mx.random.normal((out_dim, in_dim), dtype=mx.float32) * 0.1
    gram = mx.eye(in_dim, dtype=mx.float32)[None]

    with _oqh_refine_ctx():
        packed, rscale, before, after = quantize(
            w, gram, bits=bits, signs=signs, block=block
        )
        apacked, ascales, abiases, abefore, aafter = quantize_affine(
            w, gram, bits=bits, signs=signs, block=block, group_size=128
        )

    assert math.isfinite(before) and math.isfinite(after)
    assert after <= before + 1e-4
    assert bool(mx.all(mx.isfinite(rscale)).item())
    recon = dequantize(packed, rscale, bits=bits, signs=signs, block=block)
    mx.eval(recon)
    assert recon.shape == w.shape
    assert bool(mx.all(mx.isfinite(recon)).item())

    assert math.isfinite(abefore) and math.isfinite(aafter)
    assert aafter <= abefore + 1e-4
    assert bool(mx.all(mx.isfinite(ascales)).item())
    assert bool(mx.all(mx.isfinite(abiases)).item())
    arecon = dequantize_affine(
        apacked, ascales, abiases, bits=bits, signs=signs, block=block
    )
    mx.eval(arecon)
    assert arecon.shape == w.shape
    assert bool(mx.all(mx.isfinite(arecon)).item())

    # Round-trip tensor loading through from_tensors
    signs_2d = signs.reshape(in_dim // block, block).astype(mx.bfloat16)
    row_mod = oqh_modules.from_tensors(
        "layer",
        {"layer.weight": packed, "layer.oqh_signs": signs_2d, "layer.rscale": rscale},
    )
    assert isinstance(row_mod, oqh_modules.OqhLinear)
    assert row_mod.bits == bits
    assert row_mod.input_dims == in_dim

    aff_mod = oqh_modules.from_tensors(
        "layer",
        {
            "layer.weight": apacked,
            "layer.oqh_signs": signs_2d,
            "layer.oqh_scales": ascales,
            "layer.oqh_biases": abiases,
        },
    )
    assert isinstance(aff_mod, oqh_modules.OqhAffineLinear)
    assert aff_mod.bits == bits
    assert aff_mod.group_size == 128


@profile_settings(ci_max_examples=12, deadline=None)
@given(
    bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
    scale_mag=st.sampled_from([0.0, 1e-6, 1e4, 1e14]),
    cond_exp=st.sampled_from([0.0, 3.0, 6.0]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oqh_adversarial_extreme_scales_and_ill_conditioned_hessian(
    bits: int,
    scale_mag: float,
    cond_exp: float,
    seed: int,
) -> None:
    mx.random.seed(seed)
    out_dim, in_dim, block = 8, 128, 128
    signs = mx.array(oqh_fmt.make_signs(f"adv_{seed}", in_dim)).astype(mx.float32)
    if scale_mag == 0.0:
        w = mx.zeros((out_dim, in_dim), dtype=mx.float32)
    else:
        w = mx.random.normal((out_dim, in_dim), dtype=mx.float32) * scale_mag

    # Ill-conditioned PSD Hessian with diagonal spectrum spanning 1..10**cond_exp
    diag = mx.array(np.geomspace(1.0, 10.0**cond_exp, in_dim, dtype=np.float32))
    gram = mx.diag(diag)[None]

    with _oqh_refine_ctx():
        packed, rscale, before, after = quantize(
            w, gram, bits=bits, signs=signs, block=block
        )
    mx.eval(packed, rscale)
    assert bool(mx.all(mx.isfinite(rscale)).item())
    if math.isfinite(before):
        assert math.isfinite(after)
        assert after <= before + 1e-4 * max(1.0, abs(before))
    recon = dequantize(packed, rscale, bits=bits, signs=signs, block=block)
    mx.eval(recon)
    assert bool(mx.all(mx.isfinite(recon)).item())


@profile_settings(ci_max_examples=12, deadline=None)
@given(
    bits=st.sampled_from((2, 3, 4, 5, 6, 8)),
    group_size=st.sampled_from((32, 64, 128)),
    out_dim=st.sampled_from((4, 8)),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oq_pack_unpack_affine_codes_roundtrip_all_widths(
    bits: int,
    group_size: int,
    out_dim: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    in_dim = group_size * 2
    w = mx.array((rng.standard_normal((out_dim, in_dim)) * 0.25).astype(np.float32))
    grouped = w.reshape(out_dim, 2, group_size)
    scales, biases = oq._affine_minmax_params(grouped, bits)
    packed = oq._pack_affine_codes(w, scales, biases, group_size=group_size, bits=bits)
    unpacked = oq._unpack_affine_codes(
        packed, bits=bits, group_size=group_size, in_dim=in_dim
    )
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    expected = mx.clip(mx.round((grouped - biases) / scales), 0, n_bins).reshape(
        out_dim, in_dim
    )
    mx.eval(packed, unpacked, expected)
    assert tuple(packed.shape) == (out_dim, (in_dim * bits) // 32)
    assert tuple(unpacked.shape) == (out_dim, in_dim)
    assert bool(mx.all(mx.isfinite(unpacked)).item())
    assert float(np.asarray(mx.min(unpacked).item()).item()) >= 0.0
    assert float(np.asarray(mx.max(unpacked).item()).item()) <= float((1 << bits) - 1)
    np.testing.assert_allclose(np.array(unpacked), np.array(expected), atol=1e-4)


@profile_settings(ci_max_examples=12, deadline=None)
@given(
    bits=st.sampled_from((2, 3, 4, 5, 6, 8)),
    group_size=st.sampled_from((32, 64)),
    degenerate_last_row=st.booleans(),
    subnormal_fp16_row=st.booleans(),
    large_span_fp16_row=st.booleans(),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oq_weighted_lsq_refit_and_weighted_affine_quantize_invariants(
    bits: int,
    group_size: int,
    degenerate_last_row: bool,
    subnormal_fp16_row: bool,
    large_span_fp16_row: bool,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    out_dim, n_groups = 6, 2
    in_dim = group_size * n_groups
    w_np = (rng.standard_normal((out_dim, in_dim)) * 0.25).astype(np.float32)
    if subnormal_fp16_row:
        half_gs = group_size // 2
        w_np[0, :half_gs] = -(2.0**-24)
        w_np[0, half_gs:group_size] = -8.0 * (2.0**-24)
        w_np[0, group_size:] = rng.integers(-16, 17, size=(group_size,)).astype(
            np.float32
        ) * (2.0**-24)
    if large_span_fp16_row:
        half_gs = group_size // 2
        w_np[1, :half_gs] = -65504.0
        w_np[1, half_gs:group_size] = 65472.0
        w_np[1, group_size:] = rng.uniform(
            -65504.0, 65472.0, size=(group_size,)
        ).astype(np.float32)
    if degenerate_last_row:
        w_np[-1, :] = float(rng.uniform(-0.5, 0.5))
    w = mx.array(w_np, dtype=mx.float16)
    grouped = w.astype(mx.float32).reshape(out_dim, n_groups, group_size)

    # Strictly non-uniform positive importance so _importance_is_uniform is False
    imp_np = rng.uniform(0.1, 10.0, size=(in_dim,)).astype(np.float32)
    imp_np[0] = 0.05
    imp_np[-1] = 15.0
    imp_1d = mx.array(imp_np, dtype=mx.float32)
    assert not oq._importance_is_uniform(imp_1d)
    imp = mx.broadcast_to(imp_1d, (out_dim, in_dim)).reshape(
        out_dim, n_groups, group_size
    )

    n_bins = mx.array((1 << bits) - 1, mx.float32)
    s0, b0 = oq._affine_minmax_params(grouped, bits)
    s0_st = mx.clip(s0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
    b0_st = mx.clip(b0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
    c0 = mx.clip(mx.round((grouped - b0_st) / s0_st), 0, n_bins)
    err0 = mx.sum(imp * (grouped - (c0 * s0_st + b0_st)) ** 2, axis=-1, keepdims=True)

    s1, b1 = oq._weighted_lsq_refit(grouped, imp, s0, b0, bits, mx.float16)
    c1 = mx.clip(mx.round((grouped - b1) / s1), 0, n_bins)
    res1 = grouped - (c1 * s1 + b1)
    err1 = mx.sum(imp * res1**2, axis=-1, keepdims=True)
    mx.eval(s1, b1, res1, err0, err1)

    assert bool(mx.all(mx.isfinite(s1)).item())
    assert bool(mx.all(mx.isfinite(b1)).item())
    assert bool(mx.all(mx.isfinite(res1)).item())
    assert bool(mx.all(mx.isfinite(err1)).item())
    assert float(np.asarray(mx.min(mx.abs(s1)).item()).item()) > 0.0
    assert float(np.asarray(mx.max(mx.abs(s1)).item()).item()) <= 65504.0
    assert float(np.asarray(mx.max(mx.abs(b1)).item()).item()) <= 65504.0
    assert bool(mx.all(mx.where(mx.isfinite(err0), err1 <= err0 + 1e-6, True)).item())

    if large_span_fp16_row:
        half_gs = group_size // 2
        big_np = np.empty((1, 1, group_size), dtype=np.float32)
        big_np[0, 0, :half_gs] = -200000.0
        big_np[0, 0, half_gs:] = 200000.0
        big_grouped = mx.array(big_np, dtype=mx.float32)
        big_imp = imp[:1, :1, :]
        big_s0, big_b0 = oq._affine_minmax_params(big_grouped, bits)
        big_s0_st = (
            mx.clip(big_s0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
        )
        big_b0_st = (
            mx.clip(big_b0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
        )
        big_c0 = mx.clip(mx.round((big_grouped - big_b0_st) / big_s0_st), 0, n_bins)
        big_err0 = mx.sum(
            big_imp * (big_grouped - (big_c0 * big_s0_st + big_b0_st)) ** 2,
            axis=-1,
            keepdims=True,
        )
        big_s1, big_b1 = oq._weighted_lsq_refit(
            big_grouped, big_imp, big_s0, big_b0, bits, mx.float16
        )
        big_c1 = mx.clip(mx.round((big_grouped - big_b1) / big_s1), 0, n_bins)
        big_res1 = big_grouped - (big_c1 * big_s1 + big_b1)
        big_err1 = mx.sum(big_imp * big_res1**2, axis=-1, keepdims=True)
        mx.eval(big_s1, big_b1, big_res1, big_err0, big_err1)
        assert bool(mx.all(mx.isfinite(big_s1)).item())
        assert bool(mx.all(mx.isfinite(big_b1)).item())
        assert bool(mx.all(mx.isfinite(big_res1)).item())
        assert bool(mx.all(mx.isfinite(big_err1)).item())
        assert float(np.asarray(mx.min(mx.abs(big_s1)).item()).item()) > 0.0
        assert float(np.asarray(mx.max(mx.abs(big_s1)).item()).item()) <= 65504.0
        assert float(np.asarray(mx.max(mx.abs(big_b1)).item()).item()) <= 65504.0
        assert bool(mx.all(big_err1 <= big_err0 + 1e-6).item())

    packed, scales, biases = oq._weighted_affine_quantize(w, group_size, bits, imp_1d)
    mx.eval(packed, scales, biases)
    assert tuple(packed.shape) == (out_dim, (in_dim * bits) // 32)
    assert tuple(scales.shape) == (out_dim, n_groups)
    assert tuple(biases.shape) == (out_dim, n_groups)
    assert bool(mx.all(mx.isfinite(scales)).item())
    assert bool(mx.all(mx.isfinite(biases)).item())
    assert float(np.asarray(mx.min(mx.abs(scales)).item()).item()) > 0.0
    assert float(np.asarray(mx.max(mx.abs(scales)).item()).item()) <= 65504.0
    assert float(np.asarray(mx.max(mx.abs(biases)).item()).item()) <= 65504.0


@profile_settings(ci_max_examples=12, deadline=None)
@given(
    bits=st.sampled_from((2, 3, 4, 5, 6, 8)),
    mode=st.sampled_from(
        ("improve_then_worsen", "improve_then_nan", "immediate_worsen")
    ),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oq_refine_code_block_monotonic_rollback_cpu(
    bits: int,
    mode: str,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_exp, n_rows, gs = 1, 4, 32
    n_groups = 2
    n_in = n_groups * gs
    qmax = (1 << bits) - 1
    scales = mx.array(
        rng.uniform(0.1, 0.5, size=(n_exp, n_rows, n_groups)).astype(np.float32)
    )
    biases = mx.zeros((n_exp, n_rows, n_groups), dtype=mx.float32)
    diag = mx.array(rng.uniform(0.5, 2.0, size=(n_in,)).astype(np.float32))
    h = mx.diag(diag)[None]

    s_full = mx.repeat(scales, gs, axis=-1)
    # Place target at code 1 and start at code qmax (for bits>=2, qmax >= 3)
    target_code = 1.0
    start_code = float(qmax)
    mid_code = float(max(1, qmax // 2))
    w = s_full * target_code
    init_codes = mx.full((n_exp, n_rows, n_in), start_code, dtype=mx.float32)

    if mode == "improve_then_worsen":
        sweep_vals = [mid_code, float(qmax + 4)]
        expected_code = mid_code
    elif mode == "improve_then_nan":
        sweep_vals = [mid_code, float("nan")]
        expected_code = mid_code
    else:
        sweep_vals = [float(qmax + 4)]
        expected_code = start_code

    call_idx = [0]

    def _stub_kernel(*, inputs, **_kwargs):
        codes_g, scales_g = inputs[0], inputs[1]
        sweep = call_idx[0] // n_groups
        call_idx[0] += 1
        val = sweep_vals[min(sweep, len(sweep_vals) - 1)]
        new_codes = mx.full(codes_g.shape, val, dtype=mx.float32)
        delta = (new_codes - codes_g) * scales_g[:, None]
        return new_codes, delta

    with patch.object(oq, "_code_refine_kernel", return_value=_stub_kernel):
        out_codes, before, after = oq._refine_code_block(
            w, init_codes, scales, biases, h, bits, gs
        )
        mx.eval(out_codes)

    assert math.isfinite(before) and math.isfinite(after)
    assert after <= before
    assert bool(mx.all(mx.isfinite(out_codes)).item())
    np.testing.assert_allclose(np.array(out_codes), expected_code, atol=1e-5)


@profile_settings(ci_max_examples=16, deadline=None)
@given(
    in_dim=st.sampled_from([64, 128, 256, 384, 512, 768, 1024]),
    row_parallel=st.booleans(),
    bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
    base_bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
    group_size=st.sampled_from([None, 128]),
    score0=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    score1=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
)
def test_oqh_reinvest_block_for_and_from_tensors_invariants(
    in_dim: int,
    row_parallel: bool,
    bits: int,
    base_bits: int,
    group_size: int | None,
    score0: float,
    score1: float,
) -> None:
    # 1. block_for invariants and rejection of non-positive widths
    blk = oqh_fmt.block_for(in_dim, row_parallel=row_parallel)
    assert 1 <= blk <= oqh_fmt.MAX_BLOCK
    assert (blk & (blk - 1)) == 0
    assert in_dim % blk == 0
    if row_parallel and in_dim % oqh_fmt.TP_BLOCK_RANKS == 0:
        assert (in_dim // oqh_fmt.TP_BLOCK_RANKS) % blk == 0
    with pytest.raises(ValueError):
        oqh_fmt.block_for(0, row_parallel=row_parallel)
    with pytest.raises(ValueError):
        oqh_fmt.block_for(-in_dim, row_parallel=row_parallel)

    # 2. reinvest byte-budget conservation and partner coupling
    dim = max(128, (in_dim // 128) * 128)
    named_shapes = {
        "model.layers.0.mlp.gate_proj": (128, dim),
        "model.layers.0.mlp.up_proj": (128, dim),
        "model.layers.0.mlp.down_proj": (dim, 128),
        "model.layers.1.mlp.w1": (128, dim),
        "model.layers.1.mlp.w3": (128, dim),
        "model.layers.1.mlp.w2": (dim, 128),
    }
    planned = {k: {"bits": base_bits, "group_size": 64} for k in named_shapes}
    init_cost = sum(
        oqh_targets.price(named_shapes[p], base_bits, group_size) for p in planned
    )
    affine_budget = sum(
        oqh_targets._affine_bytes(named_shapes[p], planned[p]) for p in planned
    )
    out = oqh_targets.reinvest(
        named_shapes, planned, {"0": score0, "1": score1}, group_size=group_size
    )
    final_cost = sum(
        oqh_targets.price(named_shapes[p], out[p], group_size) for p in planned
    )
    if affine_budget >= init_cost:
        assert final_cost <= affine_budget
    else:
        assert final_cost == init_cost
    assert out["model.layers.0.mlp.gate_proj"] == out["model.layers.0.mlp.up_proj"]
    assert out["model.layers.1.mlp.w1"] == out["model.layers.1.mlp.w3"]
    for b in out.values():
        assert b in oqh_fmt.SUPPORTED_BITS
        assert b >= base_bits

    # 3. from_tensors valid construction & malformed-input rejection
    signs = mx.ones((dim // 128, 128), dtype=mx.bfloat16)
    packed_cols = (dim * bits) // 32
    w_dense = mx.zeros((16, packed_cols), dtype=mx.uint32)
    mod = oqh_modules.from_tensors(
        "m",
        {
            "m.weight": w_dense,
            "m.oqh_signs": signs,
            "m.rscale": mx.ones((16,), dtype=mx.bfloat16),
        },
    )
    assert isinstance(mod, oqh_modules.OqhLinear)
    assert mod.bits == bits
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "m",
            {
                "m.weight": mx.zeros((16, (dim * 7) // 32), dtype=mx.uint32),
                "m.oqh_signs": signs,
            },
        )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "m",
            {
                "m.weight": w_dense,
                "m.oqh_signs": signs,
                "m.oqh_scales": mx.ones((16, 7), dtype=mx.bfloat16),
                "m.oqh_biases": mx.zeros((16, 7), dtype=mx.bfloat16),
            },
        )


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    in_dim=st.sampled_from([128, 256]),
    out_dim=st.sampled_from([8, 16]),
    num_experts=st.sampled_from([2, 4]),
    bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
    bad_bits=st.sampled_from([0, 1, 7, 9, 12]),
    bad_block=st.sampled_from([-8, 0, 3, 12, 48, 96, 192, 512]),
    is_switch=st.booleans(),
)
def test_oqh_dequantize_and_from_tensors_malformed_rejection(
    in_dim: int,
    out_dim: int,
    num_experts: int,
    bits: int,
    bad_bits: int,
    bad_block: int,
    is_switch: bool,
) -> None:
    block = oqh_fmt.block_for(in_dim)
    packed_cols = (in_dim * bits) // 32
    lead = (num_experts, out_dim) if is_switch else (out_dim,)
    w = mx.zeros((*lead, packed_cols), dtype=mx.uint32)
    signs_2d = mx.ones((in_dim // block, block), dtype=mx.bfloat16)
    signs_1d = mx.ones((in_dim,), dtype=mx.float32)
    rscale = mx.ones(lead, dtype=mx.bfloat16)
    scales = mx.ones((*lead, in_dim // 64), dtype=mx.bfloat16)
    biases = mx.zeros((*lead, in_dim // 64), dtype=mx.bfloat16)

    # 1. dequantize and dequantize_affine reject unsupported bits, bad blocks,
    #    non-divisible packed widths, and invalid affine group counts.
    with pytest.raises(ValueError):
        dequantize(w, rscale, bits=bad_bits, signs=signs_1d, block=block)
    with pytest.raises(ValueError):
        dequantize_affine(w, scales, biases, bits=bad_bits, signs=signs_1d, block=block)
    with pytest.raises(ValueError):
        dequantize(w, rscale, bits=bits, signs=signs_1d, block=bad_block)
    with pytest.raises(ValueError):
        dequantize_affine(w, scales, biases, bits=bits, signs=signs_1d, block=bad_block)
    # Packed width 1 * 32 is not divisible by 3 or 5 or 6
    w_trunc = mx.zeros((*lead, 1), dtype=mx.uint32)
    with pytest.raises(ValueError):
        dequantize(w_trunc, rscale, bits=3, signs=signs_1d, block=32)
    with pytest.raises(ValueError):
        dequantize_affine(w_trunc, scales, biases, bits=3, signs=signs_1d, block=32)
    # Invalid affine scale groups (0 or non-dividing 3)
    for bad_g in (0, 3):
        with pytest.raises(ValueError):
            dequantize_affine(
                w,
                mx.ones((*lead, bad_g), dtype=mx.bfloat16),
                mx.zeros((*lead, bad_g), dtype=mx.bfloat16),
                bits=bits,
                signs=signs_1d,
                block=block,
            )

    # 2. from_tensors rejects non-power-of-two/out-of-range blocks, bad ranks,
    #    missing/mismatched rscale, and missing/mismatched oqh_biases/oqh_scales.
    if bad_block > 0:
        with pytest.raises(ValueError):
            oqh_modules.from_tensors(
                "p",
                {
                    "p.weight": w,
                    "p.oqh_signs": mx.ones((2, bad_block), dtype=mx.bfloat16),
                    "p.rscale": rscale,
                },
            )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "p",
            {
                "p.weight": w,
                "p.oqh_signs": signs_1d.astype(mx.bfloat16),
                "p.rscale": rscale,
            },
        )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "p",
            {
                "p.weight": mx.zeros((1, 1, out_dim, packed_cols), dtype=mx.uint32),
                "p.oqh_signs": signs_2d,
                "p.rscale": rscale,
            },
        )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors("p", {"p.weight": w, "p.oqh_signs": signs_2d})
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "p",
            {
                "p.weight": w,
                "p.oqh_signs": signs_2d,
                "p.rscale": mx.ones((out_dim + 1,), dtype=mx.bfloat16),
            },
        )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "p", {"p.weight": w, "p.oqh_signs": signs_2d, "p.oqh_scales": scales}
        )
    with pytest.raises(ValueError):
        oqh_modules.from_tensors(
            "p",
            {
                "p.weight": w,
                "p.oqh_signs": signs_2d,
                "p.oqh_scales": scales,
                "p.oqh_biases": mx.zeros((*lead, 1), dtype=mx.bfloat16),
            },
        )


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    version=st.integers(min_value=-1, max_value=4),
    has_native=st.booleans(),
    swap_mask=st.tuples(st.booleans(), st.booleans(), st.booleans()),
    use_affine=st.booleans(),
    bits=st.sampled_from(oqh_fmt.SUPPORTED_BITS),
)
def test_oqh_loading_swap_modules_and_require_native_properties(
    version: int,
    has_native: bool,
    swap_mask: tuple[bool, bool, bool],
    use_affine: bool,
    bits: int,
) -> None:
    from omlx.custom_kernels.oqh import fast as oqh_fast

    # 1. require_native accepts non-oQh configs and gates oQh configs on v1 + native
    oqh_loading.require_native({})
    cfg = {oqh_fmt.CONFIG_KEY: {"version": version}}
    with patch.object(oqh_fast, "has_native", return_value=has_native):
        if version == oqh_fmt.FORMAT_VERSION and has_native:
            oqh_loading.require_native(cfg)
        else:
            with pytest.raises(ValueError):
                oqh_loading.require_native(cfg)

    # 2. _swap_modules swaps exactly the targeted leaves and rejects unknown prefixes
    class _ThreeProjModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p0 = nn.Linear(128, 16)
            self.p1 = nn.Linear(128, 16)
            self.p2 = nn.Linear(128, 16)

    model = _ThreeProjModel()
    weights: dict[str, mx.array] = {}
    packed_cols = (128 * bits) // 32
    for idx, do_swap in enumerate(swap_mask):
        prefix = f"p{idx}"
        if do_swap:
            weights[f"{prefix}.weight"] = mx.zeros((16, packed_cols), dtype=mx.uint32)
            weights[f"{prefix}.oqh_signs"] = mx.ones((1, 128), dtype=mx.bfloat16)
            if use_affine:
                weights[f"{prefix}.oqh_scales"] = mx.ones((16, 2), dtype=mx.bfloat16)
                weights[f"{prefix}.oqh_biases"] = mx.zeros((16, 2), dtype=mx.bfloat16)
            else:
                weights[f"{prefix}.rscale"] = mx.ones((16,), dtype=mx.bfloat16)
        else:
            weights[f"{prefix}.weight"] = mx.zeros((16, 128), dtype=mx.float32)

    expected_count = sum(1 for flag in swap_mask if flag)
    assert oqh_loading._swap_modules(model, weights) == expected_count
    expected_cls = oqh_modules.OqhAffineLinear if use_affine else oqh_modules.OqhLinear
    for idx, do_swap in enumerate(swap_mask):
        mod = getattr(model, f"p{idx}")
        if do_swap:
            assert isinstance(mod, expected_cls)
            assert mod.bits == bits
        else:
            assert isinstance(mod, nn.Linear)

    # Unknown prefix raises ValueError
    with pytest.raises(ValueError, match="has no matching module"):
        oqh_loading._swap_modules(
            model,
            {
                "unknown.weight": mx.zeros((16, packed_cols), dtype=mx.uint32),
                "unknown.oqh_signs": mx.ones((1, 128), dtype=mx.bfloat16),
                "unknown.rscale": mx.ones((16,), dtype=mx.bfloat16),
            },
        )


class _OqhWriterStateMachine(RuleBasedStateMachine):
    """Stateful model checking OqhWriter shard flushes, weight_map, and finish completeness."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = Path(tempfile.mkdtemp(prefix="oqh_writer_sm_"))
        self.targets = {f"layer.{i}.proj": 4 for i in range(4)}
        self.refine = SimpleNamespace(
            output=self._tmpdir,
            weight_map={},
            layers_done=[],
            finished=False,
        )
        self.refine.layer_done = lambda idx: self.refine.layers_done.append(idx)
        self.refine.finish = lambda: setattr(self.refine, "finished", True)
        scheme = SimpleNamespace(rotation=lambda name, in_dim: (f"k_{name}", 64))
        self.writer = oqh_writer.OqhWriter(
            refine=self.refine,
            target_bits=self.targets,
            dtype=mx.bfloat16,
            shard_index=0,
            scheme=scheme,
        )
        self.emitted: set[str] = set()
        self.prev_shard_index = 0
        self.layer_counter = 0

    @rule(idx=st.integers(min_value=0, max_value=3))
    def emit_target(self, idx: int) -> None:
        name = f"layer.{idx}.proj"
        if name in self.emitted:
            return
        signs = mx.ones((64,), dtype=mx.float32)
        packed = mx.zeros((8, 8), dtype=mx.uint32)
        rscale = mx.ones((8,), dtype=mx.bfloat16)
        self.writer._emit(name, {"weight": packed, "rscale": rscale}, signs, 64, 4)
        self.emitted.add(name)

    @rule(force_threshold=st.booleans())
    def layer_done(self, force_threshold: bool) -> None:
        threshold = 1 if force_threshold else 1 << 30
        with patch.object(oq, "_MAX_SHARD_BYTES", threshold):
            self.writer.layer_done(self.layer_counter)
        self.layer_counter += 1

    @rule()
    def explicit_flush(self) -> None:
        had_pending = bool(self.writer._out)
        before_idx = self.writer.shard_index
        self.writer._flush_oqh()
        assert self.writer.shard_index == before_idx + (1 if had_pending else 0)
        assert self.writer._out == {}

    @rule()
    def try_finish(self) -> None:
        if len(self.emitted) < len(self.targets):
            with pytest.raises(RuntimeError, match="got no calibration input"):
                self.writer.finish()
        else:
            self.writer.finish()
            assert self.refine.finished
            assert self.writer._out == {}

    @invariant()
    def shard_and_manifest_invariants(self) -> None:
        assert self.writer.shard_index >= self.prev_shard_index
        self.prev_shard_index = self.writer.shard_index
        assert set(self.writer.entries) == self.emitted
        expected_keys = {
            f"{name}.{suffix}"
            for name in self.emitted
            for suffix in ("weight", "rscale", "oqh_signs")
        }
        assert set(self.refine.weight_map) | set(self.writer._out) == expected_keys
        for shard in set(self.refine.weight_map.values()):
            assert (self._tmpdir / shard).is_file()

    def teardown(self) -> None:
        try:
            for name in sorted(set(self.targets) - self.emitted):
                signs = mx.ones((64,), dtype=mx.float32)
                packed = mx.zeros((8, 8), dtype=mx.uint32)
                rscale = mx.ones((8,), dtype=mx.bfloat16)
                self.writer._emit(
                    name, {"weight": packed, "rscale": rscale}, signs, 64, 4
                )
                self.emitted.add(name)
            self.writer.finish()
            assert self.writer._out == {}
            assert set(self.writer.entries) == set(self.targets)
        finally:
            shutil.rmtree(self._tmpdir, ignore_errors=True)


def test_oqh_writer_shard_flush_state_machine() -> None:
    """Run _OqhWriterStateMachine under the active profile_settings budget."""
    run_state_machine_as_test(_OqhWriterStateMachine)


class _OqhRuntimeInstallReleaseStateMachine(RuleBasedStateMachine):
    """Stateful model checking runtime.install, runtime.release_wrapped, and handoff keys."""

    def __init__(self) -> None:
        super().__init__()

        class _MLP(nn.Module):
            def __init__(self):
                super().__init__()
                signs = mx.ones((1, 256), dtype=mx.bfloat16)
                self.gate_proj = oqh_modules.OqhLinear(256, 32, 4, 256)
                self.up_proj = oqh_modules.OqhLinear(256, 32, 4, 256)
                self.down_proj = oqh_modules.OqhLinear(256, 32, 4, 256)
                self.gate_proj.oqh_signs = signs
                self.up_proj.oqh_signs = signs
                self.down_proj.oqh_signs = signs

        class _Mixer(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.RMSNorm(128)
                self.out_proj = oqh_modules.OqhLinear(256, 32, 4, 256)

        class _Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.RMSNorm(256)
                self.post_attention_layernorm = nn.RMSNorm(256)
                self.linear_attn = _Mixer()
                self.mlp = _MLP()

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer0 = _Layer()

        self.orig_mlp_cls = _MLP
        self.model = _Model()
        self.saved_projs = {
            "gate_proj": self.model.layer0.mlp.gate_proj,
            "up_proj": self.model.layer0.mlp.up_proj,
            "down_proj": self.model.layer0.mlp.down_proj,
        }
        self.layer_installed = False
        self.mlp_installed = False
        self.wrapped: set[str] = set()

    @rule()
    def call_install(self) -> None:
        count = oqh_runtime.install(self.model)
        if not self.layer_installed:
            assert count == 1
            self.layer_installed = True
            if not self.wrapped:
                self.mlp_installed = True
        elif not self.mlp_installed and not self.wrapped:
            assert count == 1
            self.mlp_installed = True
        else:
            assert count == 0

    @rule(proj=st.sampled_from(["gate_proj", "up_proj", "down_proj"]))
    def wrap_projection(self, proj: str) -> None:
        setattr(self.model.layer0.mlp, proj, nn.Linear(256, 32))
        self.wrapped.add(proj)

    @rule(proj=st.sampled_from(["gate_proj", "up_proj", "down_proj"]))
    def unwrap_projection(self, proj: str) -> None:
        setattr(self.model.layer0.mlp, proj, self.saved_projs[proj])
        self.wrapped.discard(proj)

    @rule()
    def call_release_wrapped(self) -> None:
        was_fused = isinstance(self.model.layer0.mlp, oqh_runtime._FusedMLP)
        released = oqh_runtime.release_wrapped(self.model)
        if was_fused and self.wrapped:
            assert len(released) == 1
            assert released[0][0] is self.model.layer0.mlp
            assert type(self.model.layer0.mlp) is self.orig_mlp_cls
        else:
            assert len(released) == 0

    @invariant()
    def runtime_invariants(self) -> None:
        mlp = self.model.layer0.mlp
        # Never double-rebased
        if isinstance(mlp, oqh_runtime._FusedMLP):
            assert type(mlp).__bases__[1] is self.orig_mlp_cls
        else:
            assert type(mlp) is self.orig_mlp_cls
        # Once layer is installed, gated norm and out_proj share a positive handoff key
        if self.layer_installed:
            norm = self.model.layer0.linear_attn.norm
            out_proj = self.model.layer0.linear_attn.out_proj
            assert norm._oqh_handoff is not None
            assert norm._oqh_handoff == out_proj._oqh_handoff


def test_oqh_runtime_install_release_state_machine() -> None:
    """Run _OqhRuntimeInstallReleaseStateMachine under the active profile_settings budget."""
    run_state_machine_as_test(_OqhRuntimeInstallReleaseStateMachine)


# ---------------------------------------------------------------------------
# Family 8.2: Custom Metal/NAX Kernels, Quantized GEMM/QMV & Row-Exact Verify
# ---------------------------------------------------------------------------


@pytest.mark.native_kernel
@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@profile_settings(ci_max_examples=8)
@given(
    m=st.integers(min_value=1, max_value=18),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_fwht_involution_and_sym_block_linear_row_exactness(
    m: int,
    k: int,
    n: int,
    bits: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    x = mx.random.normal((m, k), dtype=mx.bfloat16) * 0.25
    fwht_twice = fast.sym_fwht_128(fast.sym_fwht_128(x))
    mx.eval(x, fwht_twice)
    inv_diff = float(mx.max(mx.abs(x.astype(mx.float32) - fwht_twice.astype(mx.float32))).item())
    assert inv_diff < 0.05

    layer = SymBlockLinear(k, n, bits=bits, hadamard=True, dtype=mx.bfloat16, a8_min_tokens=16)
    w = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.1
    packed, scales = pack_sym_weights(w, bits=bits, hadamard=True, mse_clip=True)
    layer.weight = packed
    layer.scales = scales
    mx.eval(layer.weight, layer.scales)

    y_batch = layer(x)
    y_serial = mx.concatenate([layer(x[i : i + 1]) for i in range(m)], axis=0)
    mx.eval(y_batch, y_serial)
    assert y_batch.shape == (m, n)
    assert bool(mx.all(mx.isfinite(y_batch)).item())
    assert bool(mx.all(mx.isfinite(y_serial)).item())

    diff = y_batch.astype(mx.float32) - y_serial.astype(mx.float32)
    ref_rms = mx.maximum(mx.sqrt(mx.mean(y_serial.astype(mx.float32) ** 2)), mx.array(1e-6))
    rel_rmse = float((mx.sqrt(mx.mean(diff ** 2)) / ref_rms).item())
    if m < layer.a8_min_tokens:
        max_abs = float(mx.max(mx.abs(diff)).item())
        assert max_abs < 0.05
        assert rel_rmse < 0.015
    else:
        assert rel_rmse < 0.03


@pytest.mark.native_kernel
@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@profile_settings(ci_max_examples=12)
@given(
    n_experts=st.integers(min_value=2, max_value=4),
    top_k=st.integers(min_value=1, max_value=2),
    batch=st.integers(min_value=1, max_value=4),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_switch_linear_rmsnorm_and_hessian_monotonicity(
    n_experts: int,
    top_k: int,
    batch: int,
    k: int,
    n: int,
    bits: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    sw = SymSwitchLinear(k, n, n_experts, bits=bits, hadamard=True, dtype=mx.bfloat16)
    pw_list, sc_list = [], []
    for _ in range(n_experts):
        wf = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.05
        pw, sc = pack_sym_weights(wf, bits=bits, hadamard=True, mse_clip=False)
        pw_list.append(pw)
        sc_list.append(sc)
    sw.weight = mx.stack(pw_list, axis=0)
    sw.scales = mx.stack(sc_list, axis=0)
    x = mx.random.normal((batch, 1, 1, k), dtype=mx.bfloat16) * 0.3
    idx = mx.array(
        [[(b + t) % n_experts for t in range(top_k)] for b in range(batch)],
        dtype=mx.uint32,
    )
    out = sw(x, idx)
    mx.eval(out)
    assert out.shape == (batch, top_k, 1, n)
    assert bool(mx.all(mx.isfinite(out)).item())

    # RMSNorm + FWHT-128 fusion matches unfused rms_norm + sym_fwht_128
    nw = mx.ones((k,), dtype=mx.bfloat16)
    x2d = x.reshape(batch, k)
    rot, plain = fast.sym_rmsnorm_fwht_128(x2d, nw, 1e-6)
    ref_rot = fast.sym_fwht_128(mx.fast.rms_norm(x2d, nw, 1e-6))
    mx.eval(rot, plain, ref_rot)
    assert float(mx.max(mx.abs(rot.astype(mx.float32) - ref_rot.astype(mx.float32)))) < 0.04

    # Hessian coordinate descent never worsens quadratic error
    w0 = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.05
    H = compute_block_hessian(mx.random.normal((16, k), dtype=mx.bfloat16), hadamard=True)
    p0, s0 = pack_sym_weights(w0, bits=bits, hadamard=True, mse_clip=False)
    p1, s1 = pack_sym_weights(w0, bits=bits, hadamard=True, mse_clip=False, hessian=H)
    w_rot = fast.sym_fwht_128(w0).astype(mx.float32).reshape(n, k // 128, 128)
    e0 = w_rot - fast.sym_dequant(p0, s0, bits).astype(mx.float32).reshape(n, k // 128, 128)
    e1 = w_rot - fast.sym_dequant(p1, s1, bits).astype(mx.float32).reshape(n, k // 128, 128)
    obj0 = sum(float(mx.sum(e0[:, g] * (e0[:, g] @ H[g]))) for g in range(k // 128))
    obj1 = sum(float(mx.sum(e1[:, g] * (e1[:, g] @ H[g]))) for g in range(k // 128))
    assert obj1 <= obj0 + 1e-4


# ---------------------------------------------------------------------------
# Family 8.3: oQ/oQe Calibration, iMatrix & Streamed Hessian Refinement
# ---------------------------------------------------------------------------


@given(
    rows_a=st.integers(min_value=1, max_value=16),
    rows_b=st.integers(min_value=1, max_value=16),
    dim=st.integers(min_value=4, max_value=32),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oq_imatrix_additivity_and_tracked_tensor_algebra(
    rows_a: int,
    rows_b: int,
    dim: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    xa = rng.normal(size=(rows_a, dim)).astype(np.float32)
    xb = rng.normal(size=(rows_b, dim)).astype(np.float32)
    x_all = np.concatenate([xa, xb], axis=0)

    entry_full = OQImatrixEntry(
        in_sum2=(x_all * x_all).sum(axis=0),
        counts=np.full((dim,), rows_a + rows_b, dtype=np.int64),
    )
    entry_split = OQImatrixEntry(
        in_sum2=(xa * xa).sum(axis=0) + (xb * xb).sum(axis=0),
        counts=np.full((dim,), rows_a, dtype=np.int64) + np.full((dim,), rows_b, dtype=np.int64),
    )
    assert np.allclose(entry_full.in_sum2, entry_split.in_sum2, rtol=1e-5, atol=1e-5)
    assert np.array_equal(entry_full.counts, entry_split.counts)

    t = _TrackedTensor((4, dim), mx.float16, sources=["w0"])
    t_t = t.T
    assert t_t.shape == (dim, 4)
    t_rs = t.reshape((2, 2 * dim))
    assert t_rs.shape == (2, 2 * dim)
    assert t_rs.sources == ["w0"]


@profile_settings(ci_max_examples=12)
@given(
    model_type=st.sampled_from(sorted(QWEN4_EXP_MODEL_TYPES)),
    text_only=st.booleans(),
    has_vision=st.booleans(),
)
def test_qwen4_exp_text_only_sanitizer_and_model_type_invariants(
    model_type: str,
    text_only: bool,
    has_vision: bool,
) -> None:
    assert model_type in VLM_NATIVE_TEXT_MODEL_TYPES

    config: dict[str, object] = {"model_type": model_type}
    if has_vision:
        config["vision_config"] = {"hidden_size": 64}

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_qwen4_type_"))
    try:
        (tmp_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        detected = detect_model_type(tmp_dir)
        assert detected == ("vlm" if has_vision else "llm")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    called_vlm: list[dict[str, object]] = []

    class _FakeModelConfig:
        vision_config = None
        text_config = None

        @classmethod
        def from_dict(cls, _cfg: dict[str, object]) -> "_FakeModelConfig":
            return cls()

    class _FakeModel:
        def sanitize(self, weights: dict[str, object]) -> dict[str, object]:
            return weights

    fake_vlm_module = SimpleNamespace(ModelConfig=_FakeModelConfig, Model=_FakeModel)

    def _fake_vlm_get_model_and_args(cfg: dict[str, object]) -> tuple[SimpleNamespace, dict[str, object]]:
        called_vlm.append(cfg)
        return fake_vlm_module, cfg

    def _forbid_mlx_lm(_cfg: dict[str, object]) -> tuple[type, type]:
        raise AssertionError("Qwen4-Exp must not fall back to mlx-lm sanitizer")

    with (
        patch("omlx.patches.mlx_vlm_qwen4_exp_compat.apply_mlx_vlm_qwen4_exp_compat_patch", return_value=True),
        patch("mlx_vlm.utils.get_model_and_args", side_effect=_fake_vlm_get_model_and_args),
        patch("mlx_lm.utils._get_classes", side_effect=_forbid_mlx_lm),
    ):
        sanitizer = oq._build_model_sanitizer(config, text_only=text_only)
        assert sanitizer is not None
        assert len(called_vlm) == 1
        sample_weights = {"model.embed_tokens.weight": mx.zeros((2, 2))}
        assert sanitizer(sample_weights) is sample_weights


@profile_settings(ci_max_examples=12)
@given(
    model_type=st.sampled_from(sorted(QWEN4_EXP_MODEL_TYPES)),
    skip_lm_head=st.booleans(),
    seq_len=st.integers(min_value=1, max_value=6),
    hidden_size=st.sampled_from([16, 32]),
)
def test_qwen4_exp_imatrix_signature_and_final_mixer_capture_invariants(
    model_type: str,
    skip_lm_head: bool,
    seq_len: int,
    hidden_size: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_qwen4_sig_"))
    try:
        (tmp_dir / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8"
        )
        sig = oq._source_imatrix_signature(
            tmp_dir,
            {"model_type": model_type},
            num_samples=2,
            seq_length=seq_len,
            calib_dataset="wikitext",
        )
        assert sig["layer_walk"] == "qwen4_mtp_final_mixer_lm_head_v2"
        assert sig["layer_walk"] != "qwen4_mtp_batch_positions_v1"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    class _TinyMixer(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def _forward(self, x: mx.array) -> mx.array:
            return self.proj(x)

    mixer = _TinyMixer(hidden_size)
    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    root.language_model.model.hyper_connection_mixer = mixer
    root.language_model.model.layers = []
    root.language_model.lm_head = nn.Linear(hidden_size, 16, bias=False)

    skip = frozenset({"language_model.lm_head"}) if skip_lm_head else frozenset()
    collector = OQImatrixCollector(skip=skip)
    collector.install(root)
    hidden = mx.random.normal((1, seq_len, hidden_size))
    mixer_key = "language_model.model.hyper_connection_mixer.proj"
    try:
        captured_head = oq._collect_qwen4_exp_lm_head_imatrix(root, hidden, collector)
        assert captured_head is (not skip_lm_head)
        assert ("language_model.lm_head" in collector.entries) is (not skip_lm_head)
        assert mixer_key in collector.entries
    finally:
        collector.restore(root)

    captured_modules: list[set[str]] = []

    def _record_refine(gram_collector, modules, _writer, _stats) -> None:
        captured_modules.append(set(modules.keys()))
        assert mixer_key in gram_collector.grams

    class _MixerOnlyWriter:
        def spec(self, name: str) -> tuple[int, int] | None:
            return (4, 32) if name == mixer_key else None

    stats = {"tensors": 0, "kept": 0, "before": 0.0, "after": 0.0, "quantized": 0}
    with patch.object(oq, "_refine_captured", side_effect=_record_refine):
        oq._refine_head(root, root.language_model.model.layers, [hidden], _MixerOnlyWriter(), stats)
    assert captured_modules == [{mixer_key}]


@profile_settings(ci_max_examples=50)
@given(
    rounds_spec=st.lists(
        st.tuples(
            st.booleans(),
            st.integers(min_value=0, max_value=64),
            st.floats(
                min_value=0.0,
                max_value=64.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        min_size=0,
        max_size=5,
    )
)
def test_imatrix_coverage_stalled_round_transition_invariants(
    rounds_spec: list[tuple[bool, int, float]],
) -> None:
    coverages: list[dict[str, bool | int | float]] = [
        {
            "has_expert_counts": has_counts,
            "zero_count_experts": zeros,
            "p05_count": p05,
        }
        for has_counts, zeros, p05 in rounds_spec
    ]
    rounds = [
        {"processed_samples": (idx + 1) * 8, "coverage": coverage}
        for idx, coverage in enumerate(coverages)
    ]
    before_last = dict(coverages[-1]) if coverages else None

    stalled = oq._imatrix_coverage_stalled(rounds)

    if coverages:
        assert coverages[-1] == before_last

    if len(rounds_spec) < 2:
        expected = False
    else:
        _, prev_zeros, _ = rounds_spec[-2]
        cur_has_counts, cur_zeros, cur_p05 = rounds_spec[-1]
        expected = (
            cur_has_counts
            and cur_zeros == prev_zeros
            and cur_p05 >= oq._OQE_MIN_EXPERT_COUNT
        )
    assert stalled is expected


@profile_settings(ci_max_examples=12)
@given(
    num_unique_layers=st.integers(min_value=2, max_value=4),
    share_first=st.integers(min_value=0, max_value=3),
    share_second=st.integers(min_value=0, max_value=3),
    repeat_idx=st.one_of(st.none(), st.integers(min_value=0, max_value=3)),
    share_with_head=st.booleans(),
)
def test_resident_refine_shared_module_refcount_release_invariants(
    num_unique_layers: int,
    share_first: int,
    share_second: int,
    repeat_idx: int | None,
    share_with_head: bool,
) -> None:
    s0 = share_first % num_unique_layers
    s1 = share_second % num_unique_layers
    if s0 == s1:
        s1 = (s0 + 1) % num_unique_layers
    shared_layer_indices = {s0, s1}
    dim = 16

    class _Block(nn.Module):
        def __init__(
            self,
            shared: nn.Linear | None,
            head_norm: nn.RMSNorm | None,
        ) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)
            if shared is not None:
                self.shared = shared
            if head_norm is not None:
                self.head_norm = head_norm

        def __call__(self, x, mask=None, cache=None):
            assert self.proj.weight.size == dim * dim
            y = self.proj(x)
            if hasattr(self, "shared"):
                assert self.shared.weight.size == dim * dim
                y = y + self.shared(x)
            if hasattr(self, "head_norm"):
                assert self.head_norm.weight.size == dim
                y = self.head_norm(y)
            return y

    shared_proj = nn.Linear(dim, dim, bias=False)
    head_norm = nn.RMSNorm(dim)
    unique_blocks = [
        _Block(
            shared=shared_proj if i in shared_layer_indices else None,
            head_norm=head_norm if (share_with_head and i == 0) else None,
        )
        for i in range(num_unique_layers)
    ]
    walk_layers = list(unique_blocks)
    if repeat_idx is not None:
        walk_layers.append(unique_blocks[repeat_idx % num_unique_layers])

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, dim)
            self.layers = walk_layers
            self.norm = head_norm
            self.lm_head = nn.Linear(dim, 16, bias=False)

    model = _Model()
    tokens = mx.zeros((1, 4), dtype=mx.int32)
    config = {
        "model_type": "llama",
        "hidden_size": dim,
        "num_hidden_layers": len(walk_layers),
    }

    last_visit: dict[int, int] = {}
    for step, block in enumerate(walk_layers):
        last_visit[id(block)] = step
    last_shared_step = max(
        step for step, block in enumerate(walk_layers) if hasattr(block, "shared")
    )

    class _NoopWriter:
        def spec(self, _name: str):
            return None

        def process(self, _collector, _modules, _stats):
            return None

        def layer_done(self, _layer_idx: int):
            return None

    def _check_after_step(done: int, _total: int) -> None:
        step = done - 1
        for block in unique_blocks:
            finished = step >= last_visit[id(block)]
            assert (block.proj.weight.size == 0) is finished
        assert (shared_proj.weight.size == 0) is (step >= last_shared_step)
        assert head_norm.weight.size == dim

    stats = {
        "tensors": 0,
        "kept": 0,
        "before": 0.0,
        "after": 0.0,
        "quantized": 0,
        "skipped_layers": 0,
    }
    with (
        patch.object(oq, "_load_calibration_model", return_value=(model, None)),
        patch.object(oq, "_load_calibration_data", return_value=tokens),
        patch.object(oq, "_calibration_resident_checkpoint_bytes", return_value=0),
    ):
        oq._refine_oqe_resident(
            Path("/tmp/unused"),
            config,
            _NoopWriter(),
            stats,
            trust_remote_code=False,
            progress=_check_after_step,
        )
    assert stats["skipped_layers"] == 0
    assert head_norm.weight.size == dim
    assert model.lm_head.weight.size == 16 * dim


# ---------------------------------------------------------------------------
# Family 8.4: GGUF Binary Parsing, Split Variants & Projector Discovery
# ---------------------------------------------------------------------------


@given(
    strings=st.lists(
        st.text(alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=127), min_size=1, max_size=12),
        min_size=1,
        max_size=8,
    ),
    truncate_by=st.integers(min_value=1, max_value=16),
    local_projector=st.booleans(),
    include_sibling_projector=st.booleans(),
)
def test_gguf_reader_roundtrip_skip_strings_and_split_discovery(
    strings: list[str],
    truncate_by: int,
    local_projector: bool,
    include_sibling_projector: bool,
) -> None:
    # Build an array of strings (GGUF ARRAY=9, item type STRING=8)
    buf = bytearray()
    buf += struct.pack("<I", 8)  # item type = STRING
    buf += struct.pack("<Q", len(strings))
    for s in strings:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b)) + b

    r_keep = _Reader(io.BytesIO(bytes(buf)))
    decoded = r_keep.value(9, keep=True)
    assert decoded == strings
    pos_keep = r_keep._stream.tell()

    r_skip = _Reader(io.BytesIO(bytes(buf)))
    r_skip.value(9, keep=False)
    assert r_skip._stream.tell() == pos_keep

    # Truncated buffer must raise GgufError cleanly for both keep=True and keep=False
    cut = max(0, len(buf) - truncate_by)
    for keep_flag in (True, False):
        r_bad = _Reader(io.BytesIO(bytes(buf[:cut])))
        with pytest.raises(GgufError):
            r_bad.value(9, keep=keep_flag)
        assert r_bad._stream.tell() <= cut

    # Truncated scalar array with keep=False must also raise GgufError without seeking past EOF
    scalar_buf = bytearray(struct.pack("<IQ", 4, len(strings)))
    scalar_buf += struct.pack(f"<{len(strings)}I", *range(len(strings)))
    sc_cut = max(0, len(scalar_buf) - truncate_by)
    r_sc_bad = _Reader(io.BytesIO(bytes(scalar_buf[:sc_cut])))
    with pytest.raises(GgufError):
        r_sc_bad.value(9, keep=False)
    assert r_sc_bad._stream.tell() <= sc_cut

    # Split variant + projector discovery inside tmp_path:
    # subfolder projectors pair with their own split variant, falling back to root projectors,
    # and sibling variant projectors must never bleed across variants.
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gguf_"))
    try:
        split_dir = tmp_dir / "Q4_K_M"
        split_dir.mkdir(parents=True)
        (split_dir / "model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
        (split_dir / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")
        root_proj = tmp_dir / "mmproj-model-f16.gguf"
        root_proj.write_bytes(b"GGUF")
        local_proj = split_dir / "mmproj-local-f16.gguf"
        if local_projector:
            local_proj.write_bytes(b"GGUF")
        if include_sibling_projector:
            sib_dir = tmp_dir / "Q8_0"
            sib_dir.mkdir(parents=True)
            (sib_dir / "model-Q8_0-00001-of-00002.gguf").write_bytes(b"GGUF")
            (sib_dir / "model-Q8_0-00002-of-00002.gguf").write_bytes(b"GGUF")
            (sib_dir / "mmproj-sibling-f16.gguf").write_bytes(b"GGUF")
        assert file_kind("mmproj-model-f16.gguf") == "mmproj"
        assert is_split_variant("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf")
        assert not is_split_variant("model-Q4_K_M-00001-of-00002.gguf")
        models = {m.parts[0].parent.name: m for m in find_models(tmp_dir)}
        q4_model = models["Q4_K_M"]
        assert len(q4_model.parts) == 2
        expected_proj = (local_proj,) if local_projector else (root_proj,)
        assert q4_model.projectors == expected_proj
        if include_sibling_projector:
            q8_model = models["Q8_0"]
            assert q8_model.projectors == (tmp_dir / "Q8_0/mmproj-sibling-f16.gguf",)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    version=st.sampled_from([2, 3]),
    alignment=st.one_of(st.none(), st.sampled_from([1, 8, 16, 32, 64, 128])),
    tensor_sizes=st.lists(
        st.integers(min_value=1, max_value=256), min_size=1, max_size=5
    ),
    bad_magic=st.binary(min_size=4, max_size=4).filter(lambda b: b != b"GGUF"),
    bad_version=st.integers(min_value=0, max_value=1),
    bad_align_case=st.sampled_from(
        ["zero", "negative", "bool_true", "bool_false", "str", "float"]
    ),
    oob_delta=st.integers(min_value=1, max_value=4096),
)
def test_gguf_tensor_bytes_header_alignment_and_bounds(
    version: int,
    alignment: int | None,
    tensor_sizes: list[int],
    bad_magic: bytes,
    bad_version: int,
    bad_align_case: str,
    oob_delta: int,
) -> None:
    def _pack_gguf(
        *,
        magic: bytes = b"GGUF",
        ver: int = version,
        align_kv: tuple[int, bytes] | None = None,
        tensors: list[tuple[str, int]],
        eff_align: int = 32,
        data_len: int,
        pad_header: bool = True,
    ) -> bytes:
        kv_count = 1 if align_kv is not None else 0
        out = bytearray(magic)
        out += struct.pack("<IQQ", ver, len(tensors), kv_count)
        if align_kv is not None:
            k = b"general.alignment"
            kind, raw = align_kv
            out += struct.pack("<Q", len(k)) + k + struct.pack("<I", kind) + raw
        for name, off in tensors:
            nb = name.encode("utf-8")
            out += struct.pack("<Q", len(nb)) + nb
            out += struct.pack("<IQI", 1, 4, 0)
            out += struct.pack("<Q", off)
        if pad_header and tensors:
            out += b"\0" * (-len(out) % eff_align)
        out += b"\0" * data_len
        return bytes(out)

    eff_align = 32 if alignment is None else alignment
    align_kv = None if alignment is None else (4, struct.pack("<I", alignment))
    offsets: list[int] = []
    cur = 0
    for sz in tensor_sizes:
        offsets.append(cur)
        cur += sz
    tensors = [(f"t{i}.weight", off) for i, off in enumerate(offsets)]

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gguf_tb_"))
    try:
        valid_path = tmp_dir / "valid.gguf"
        valid_path.write_bytes(
            _pack_gguf(
                align_kv=align_kv,
                tensors=tensors,
                eff_align=eff_align,
                data_len=cur,
            )
        )
        for i, sz in enumerate(tensor_sizes):
            got = tensor_bytes(valid_path, f"t{i}.weight")
            assert got == sz
            assert 0 <= got <= cur
        assert tensor_bytes(valid_path, "absent.weight") == 0

        # Bad magic must raise GgufError
        p_magic = tmp_dir / "bad_magic.gguf"
        p_magic.write_bytes(
            _pack_gguf(
                magic=bad_magic,
                align_kv=align_kv,
                tensors=tensors,
                eff_align=eff_align,
                data_len=cur,
            )
        )
        with pytest.raises(GgufError):
            tensor_bytes(p_magic, "t0.weight")

        # Version < 2 must raise GgufError
        p_ver = tmp_dir / "bad_ver.gguf"
        p_ver.write_bytes(
            _pack_gguf(
                ver=bad_version,
                align_kv=align_kv,
                tensors=tensors,
                eff_align=eff_align,
                data_len=cur,
            )
        )
        with pytest.raises(GgufError):
            tensor_bytes(p_ver, "t0.weight")

        # Invalid general.alignment must raise GgufError
        bad_align_map = {
            "zero": (4, struct.pack("<I", 0)),
            "negative": (5, struct.pack("<i", -16)),
            "bool_true": (7, struct.pack("<?", True)),
            "bool_false": (7, struct.pack("<?", False)),
            "str": (8, struct.pack("<Q", 3) + b"bad"),
            "float": (6, struct.pack("<f", 32.0)),
        }
        p_align = tmp_dir / "bad_align.gguf"
        p_align.write_bytes(
            _pack_gguf(
                align_kv=bad_align_map[bad_align_case],
                tensors=tensors,
                eff_align=32,
                data_len=cur,
            )
        )
        with pytest.raises(GgufError):
            tensor_bytes(p_align, "t0.weight")

        # Out-of-bounds tensor offset must raise GgufError
        oob_tensors = [(tensors[0][0], cur + oob_delta)]
        p_oob = tmp_dir / "oob.gguf"
        p_oob.write_bytes(
            _pack_gguf(
                align_kv=align_kv,
                tensors=oob_tensors,
                eff_align=eff_align,
                data_len=cur,
            )
        )
        with pytest.raises(GgufError):
            tensor_bytes(p_oob, tensors[0][0])

        # Truncated data section (data < 0) when header needs alignment padding must raise GgufError
        raw_unpadded = _pack_gguf(
            align_kv=(4, struct.pack("<I", 64)),
            tensors=tensors,
            eff_align=64,
            data_len=0,
            pad_header=False,
        )
        if len(raw_unpadded) % 64 != 0:
            p_trunc = tmp_dir / "trunc.gguf"
            p_trunc.write_bytes(raw_unpadded)
            with pytest.raises(GgufError):
                tensor_bytes(p_trunc, "t0.weight")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.mark.native_kernel
@profile_settings(ci_max_examples=8)
@given(
    m_tok=st.sampled_from([16, 24, 32]),
    top_k=st.sampled_from([2, 4]),
    num_experts=st.sampled_from([4, 8]),
    bits=st.sampled_from([4, 6, 8]),
    sorted_flag=st.booleans(),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties(
    m_tok: int,
    top_k: int,
    num_experts: int,
    bits: int,
    sorted_flag: bool,
    seed: int,
) -> None:
    if not (fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax")):
        pytest.skip("NAX kernels unavailable")
    mx.random.seed(seed)
    N, K = 128, 256
    sw = SymSwitchLinear(K, N, num_experts, bits=bits, hadamard=True)
    sw.nax_min_routes = 1  # Always exercise the NAX gather path
    pws, scs = [], []
    for _ in range(num_experts):
        pw, sc = pack_sym_weights(
            mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05,
            bits,
            hadamard=True,
            mse_clip=False,
        )
        pws.append(pw)
        scs.append(sc)
    sw.weight = mx.contiguous(mx.stack(pws, axis=0))
    sw.scales = mx.contiguous(mx.stack(scs, axis=0))

    x_tok = mx.random.normal((m_tok, K)).astype(mx.bfloat16)
    idx = mx.random.randint(0, num_experts + 1, (m_tok, top_k)).astype(mx.uint32)
    if sorted_flag:
        order = mx.argsort(idx.reshape(-1)).astype(mx.uint32)
        idx_in = mx.take(idx.reshape(-1), order, axis=0)
        x_in = mx.expand_dims(mx.take(x_tok, order // top_k, axis=0), -2)
        ref = fast.sym_gather_qmv(
            fast.sym_fwht_128(x_in.squeeze(-2)),
            sw.weight,
            sw.scales,
            idx_in,
            bits,
            hadamard=False,
        )
        got = sw(x_in, idx_in, sorted_indices=True).squeeze(-2)
        oob_mask = (idx_in >= num_experts)[:, None]
    else:
        x_in = mx.expand_dims(x_tok, (-2, -3))
        ref = fast.sym_gather_qmv(
            fast.sym_fwht_128(x_tok),
            sw.weight,
            sw.scales,
            idx,
            bits,
            hadamard=False,
        )
        got = sw(x_in, idx, sorted_indices=False).squeeze(-2)
        oob_mask = mx.expand_dims(idx >= num_experts, -1)

    mx.eval(got, ref)
    assert float(mx.max(mx.abs(mx.where(oob_mask, got, 0)))) == 0.0
    rel = float(
        mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
        / mx.maximum(mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2)), mx.array(1e-6))
    )
    assert rel < 0.025

    if fast.has_symbol("sym_rmsnorm_a8_stage_a"):
        nw = mx.random.normal((K,)).astype(mx.bfloat16)
        plain, qa, sa = fast.sym_rmsnorm_a8_stage_a(x_tok, nw, 1e-6, hadamard=True)
        plain_ref = mx.fast.rms_norm(
            x_tok.astype(mx.float32), nw.astype(mx.float32), 1e-6
        ).astype(x_tok.dtype)
        qa_ref, sa_ref = fast.sym_a8_stage_a(plain_ref, hadamard=True)
        mx.eval(plain, qa, sa, plain_ref, qa_ref, sa_ref)
        assert plain.shape == plain_ref.shape
        assert qa.shape == qa_ref.shape
        assert sa.shape == sa_ref.shape
        assert float(mx.max(mx.abs(plain.astype(mx.float32) - plain_ref.astype(mx.float32))).item()) < 0.05
        assert float(mx.min(sa).item()) >= 0.0
        assert bool(mx.all(mx.isfinite(sa)).item())
        deq = qa.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa.T[
            ..., None
        ].astype(mx.float32)
        deq_ref = qa_ref.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa_ref.T[
            ..., None
        ].astype(mx.float32)
        a8_rel = float(
            (
                mx.sqrt(mx.mean((deq - deq_ref) ** 2))
                / mx.maximum(mx.sqrt(mx.mean(deq_ref ** 2)), mx.array(1e-6))
            ).item()
        )
        assert a8_rel < 0.03


@profile_settings(ci_max_examples=12)
@given(
    out_dim=st.sampled_from([128, 256]),
    in_dim=st.sampled_from([128, 256]),
    num_layers=st.integers(min_value=1, max_value=3),
    hessian_refine=st.booleans(),
    auto_preset=st.sampled_from(
        ["auto_45", "auto_47", "auto_50", "auto_60", "v4_2bpw", "v4_4bpw"]
    ),
)
def test_sym_auto_presets_budget_monotonicity_and_streaming_delegation(
    out_dim: int,
    in_dim: int,
    num_layers: int,
    hessian_refine: bool,
    auto_preset: str,
) -> None:
    import json
    from unittest.mock import patch

    import omlx.sym_block_int as sbi

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_sym_auto_"))
    try:
        src_dir = tmp_dir / "src"
        out_dir = tmp_dir / "out"
        src_dir.mkdir()
        tensors: dict[str, mx.array] = {}
        for idx in range(num_layers):
            tensors[f"layers.{idx}.self_attn.q_proj.weight"] = mx.zeros(
                (out_dim, in_dim), dtype=mx.bfloat16
            )
            tensors[f"layers.{idx}.mlp.down_proj.weight"] = mx.zeros(
                (out_dim, in_dim), dtype=mx.bfloat16
            )
        tensors["lm_head.weight"] = mx.zeros((64, in_dim), dtype=mx.bfloat16)
        mx.eval(*tensors.values())
        mx.save_safetensors(str(src_dir / "model.safetensors"), tensors)
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "tiny_lm",
                    "num_hidden_layers": num_layers,
                    "hidden_size": in_dim,
                }
            )
        )

        ordered = sorted(sbi._AUTO_BUDGET_BPW.items(), key=lambda item: item[1])
        estimates = [
            sbi.estimate_sym_block_int(src_dir, preset=name) for name, _ in ordered
        ]
        for prev_est, next_est in zip(estimates, estimates[1:]):
            assert prev_est["estimated_size_bytes"] < next_est["estimated_size_bytes"]
            assert prev_est["effective_bpw"] < next_est["effective_bpw"]
        for est in estimates:
            assert est["memory_streaming"] == max(
                256 * 1024 * 1024, est["source_size_bytes"]
            )

        delegated: dict[str, dict[str, object]] = {}

        def _fake_quantize_checkpoint(*args, **kwargs):
            delegated["kwargs"] = kwargs
            return {
                "preset": kwargs["preset"],
                "hessian_refine": kwargs["hessian_refine"],
            }

        with patch.object(
            sbi, "quantize_checkpoint", side_effect=_fake_quantize_checkpoint
        ):
            res = sbi.quantize_checkpoint_streaming(
                src_dir,
                out_dir,
                preset=auto_preset,
                hessian_refine=hessian_refine,
            )
        assert res["preset"] == auto_preset
        assert delegated["kwargs"]["hessian_refine"] is hessian_refine
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _unpack_nonuniform_indices_cpu(packed: mx.array, bits: int) -> np.ndarray:
    """Pure-NumPy unpacker for non-uniform W2N/W3N/W4N/W5N uint32 packed words."""
    w = np.array(packed, dtype=np.uint32)
    n, n_words = w.shape
    if bits == 2:
        k = n_words * 16
        out = np.empty((n, k), dtype=np.int32)
        for grp in range(k // 16):
            w0 = w[:, grp]
            for t in range(4):
                lo = (w0 >> (2 * t)) & 0x03030303
                for c in range(4):
                    out[:, grp * 16 + 4 * t + c] = (lo >> (8 * c)) & 0xFF
        return out
    if bits == 3:
        k = (n_words // 3) * 32
        out = np.empty((n, k), dtype=np.int32)
        for grp in range(k // 32):
            w0, w1, w2 = w[:, 3 * grp], w[:, 3 * grp + 1], w[:, 3 * grp + 2]
            for odd in range(2):
                wl = w0 if odd == 0 else w1
                for t in range(4):
                    lo = (wl >> (2 * t)) & 0x03030303
                    hi = ((w2 >> (odd * 4 + t)) & 0x01010101) << 2
                    comb = lo | hi
                    for c in range(4):
                        out[:, grp * 32 + odd * 16 + 4 * t + c] = (
                            comb >> (8 * c)
                        ) & 0xFF
        return out
    if bits == 14:
        k = n_words * 8
        out = np.empty((n, k), dtype=np.int32)
        for grp in range(k // 16):
            w0, w1 = w[:, 2 * grp], w[:, 2 * grp + 1]
            for t in range(4):
                wp = w0 if t < 2 else w1
                lo = (wp >> (4 * (t & 1))) & 0x0F0F0F0F
                for c in range(4):
                    out[:, grp * 16 + 4 * t + c] = (lo >> (8 * c)) & 0xFF
        return out
    # bits == 5
    k = (n_words // 5) * 32
    out = np.empty((n, k), dtype=np.int32)
    for grp in range(k // 32):
        ws = [w[:, 5 * grp + j] for j in range(5)]
        for odd in range(2):
            for t in range(4):
                wp = ws[odd * 2 + (0 if t < 2 else 1)]
                lo = (wp >> (4 * (t & 1))) & 0x0F0F0F0F
                hi = ((ws[4] >> (odd * 4 + t)) & 0x01010101) << 4
                comb = lo | hi
                for c in range(4):
                    out[:, grp * 32 + odd * 16 + 4 * t + c] = (comb >> (8 * c)) & 0xFF
    return out


def _unpack_vq_cpu(packed: mx.array, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy unpacker returning (idx, sgn) for VQ formats W2V8/W3V4/W25V4."""
    w = np.array(packed, dtype=np.uint32)
    n, n_words = w.shape
    if bits == 22:
        n_vecs = n_words * 2
        idx = np.empty((n, n_vecs), dtype=np.int32)
        sgn = np.empty((n, n_vecs), dtype=np.int32)
        oct0 = w & 0xFFFF
        oct1 = (w >> 16) & 0xFFFF
        idx[:, 0::2] = oct0 & 0xFF
        sgn[:, 0::2] = (oct0 >> 8) & 0xFF
        idx[:, 1::2] = oct1 & 0xFF
        sgn[:, 1::2] = (oct1 >> 8) & 0xFF
        return idx, sgn
    if bits == 23:
        n_pairs = n_words // 3
        idx = np.empty((n, n_pairs * 8), dtype=np.int32)
        sgn = np.empty((n, n_pairs * 8), dtype=np.int32)
        for p in range(n_pairs):
            w0, w1, w2 = w[:, 3 * p], w[:, 3 * p + 1], w[:, 3 * p + 2]
            for odd in range(2):
                wi = w0 if odd == 0 else w1
                for t in range(4):
                    idx[:, p * 8 + odd * 4 + t] = (wi >> (8 * t)) & 0xFF
                    sgn[:, p * 8 + odd * 4 + t] = (w2 >> (odd * 16 + 4 * t)) & 0xF
        return idx, sgn
    # bits == 25
    n_subs = n_words // 5
    idx = np.empty((n, n_subs * 16), dtype=np.int32)
    sgn = np.empty((n, n_subs * 16), dtype=np.int32)
    for sub in range(n_subs):
        w_hi = w[:, 5 * sub + 4]
        for rx in range(4):
            wr = w[:, 5 * sub + rx]
            for t in range(4):
                bv = (wr >> (8 * t)) & 0xFF
                idx[:, sub * 16 + rx * 4 + t] = bv & 63
                sgn[:, sub * 16 + rx * 4 + t] = (bv >> 6) | (
                    ((w_hi >> (rx * 8 + 2 * t)) & 3) << 2
                )
    return idx, sgn


def _dequant_vq_cpu(packed: mx.array, scales: mx.array, bits: int) -> mx.array:
    """Reconstruct dequantized float32 matrix from VQ packed words and scales."""
    cb, _, vdim = _sym_vq.get_vq_codebook(bits)
    cb_np = np.array(cb, dtype=np.float32)
    idx_np, sgn_np = _unpack_vq_cpu(packed, bits)
    mags = cb_np[idx_np]  # [N, K//vdim, vdim]
    shifts = np.arange(vdim, dtype=np.int32)[None, None, :]
    neg = ((sgn_np[..., None] >> shifts) & 1) != 0
    q_np = np.where(neg, -mags, mags).reshape(packed.shape[0], -1)
    s_np = np.repeat(np.array(scales.astype(mx.float32)), 128, axis=-1)
    return mx.array(q_np * s_np, dtype=mx.float32)


@profile_settings(ci_max_examples=12)
@given(
    n=st.sampled_from([1, 16, 64]),
    k=st.sampled_from([128, 256]),
    bits=st.sampled_from(SYM_SUPPORTED_BITS),
    use_fp16=st.booleans(),
    hadamard=st.booleans(),
    mse_clip=st.booleans(),
    scale_mag=st.sampled_from([0.0, 1e-7, 0.05, 5.0, 60000.0]),
)
def test_v2_pack_sym_weights_bounds_and_underflow_properties(
    n: int,
    k: int,
    bits: int,
    use_fp16: bool,
    hadamard: bool,
    mse_clip: bool,
    scale_mag: float,
) -> None:
    dtype = mx.float16 if use_fp16 else mx.bfloat16
    mx.random.seed(77)
    if scale_mag == 0.0:
        w = mx.zeros((n, k), dtype=dtype)
    else:
        raw = mx.random.normal((n, k), dtype=mx.float32) * scale_mag
        if use_fp16:
            raw = mx.clip(raw, -65504.0, 65504.0)
        w = raw.astype(dtype)

    packed, scales = pack_sym_weights(
        w, bits=bits, hadamard=hadamard, mse_clip=mse_clip
    )
    mx.eval(packed, scales)

    assert packed.shape == (n, _sym_pack_words(k, bits))
    assert scales.shape == (n, k // 128)
    assert bool(mx.all(mx.isfinite(scales)).item())
    assert float(mx.min(scales).item()) >= 0.0
    if scales.dtype == mx.float16:
        assert float(np.asarray(mx.max(scales).item()).item()) <= 65504.0
    if scale_mag == 0.0:
        assert float(mx.max(scales).item()) == 0.0

    if bits in SYM_NONUNIFORM_BITS:
        idx_np = _unpack_nonuniform_indices_cpu(packed, bits)
        assert idx_np.shape == (n, k)
        assert int(idx_np.min()) >= 0
        assert int(idx_np.max()) <= len(SYM_CODEBOOKS[bits]) - 1
    elif bits in SYM_VQ_BITS:
        idx_np, sgn_np = _unpack_vq_cpu(packed, bits)
        cb, _, vdim = _sym_vq.get_vq_codebook(bits)
        assert idx_np.shape == (n, k // vdim)
        assert int(idx_np.min()) >= 0
        assert int(idx_np.max()) < int(cb.shape[0])
        assert int(sgn_np.min()) >= 0
        assert int(sgn_np.max()) < (1 << vdim)
    else:
        codes = _unpack_sym_codes(packed, bits)
        mx.eval(codes)
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        codes_np = np.array(codes)
        assert int(codes_np.min()) >= qmin
        assert int(codes_np.max()) <= qmax
        if scale_mag == 0.0:
            assert int(np.max(np.abs(codes_np))) == 0


@profile_settings(ci_max_examples=8)
@given(
    n=st.sampled_from([4, 8]),
    k=st.sampled_from([128, 256]),
    bits=st.sampled_from(SYM_SUPPORTED_BITS),
    refit_scales=st.booleans(),
    seed=st.integers(min_value=1, max_value=1000),
)
def test_full_k_gpu_hessian_refit_monotonicity_properties(
    n: int,
    k: int,
    bits: int,
    refit_scales: bool,
    seed: int,
) -> None:
    mx.random.seed(seed)
    g = k // 128
    wf = mx.random.normal((n, g, 128), dtype=mx.float32) * 0.2
    x_cal = mx.random.normal((16, k), dtype=mx.float32)
    h_mat = (x_cal.T @ x_cal) / 16.0 + mx.eye(k, dtype=mx.float32) * 0.05
    h_3d = h_mat[None]
    w2 = wf.reshape(n, k)

    if bits in SYM_NONUNIFORM_BITS:
        lut = _sym_lut_array(bits)
        lut_rms = float(mx.sqrt(mx.mean(lut * lut)))
        rms = mx.sqrt(mx.mean(wf * wf, axis=-1))
        scales_f = mx.maximum(rms / lut_rms, 0.0).astype(mx.float16).astype(mx.float32)
        inv = mx.where(scales_f > 0, 1.0 / mx.maximum(scales_f, 1e-30), 0.0)
        idx_init = _nearest_lut_idx(wf * inv[..., None], lut)
        e0 = w2 - lut[idx_init].reshape(n, k) * mx.repeat(scales_f, 128, axis=-1)
        obj_before = float(mx.sum((e0 @ h_mat) * e0))

        if mx.default_device() == mx.gpu:
            idx_out, s_out = _hessian_refine_nonuniform_gpu(
                wf,
                scales_f,
                idx_init,
                h_3d,
                bits,
                mx.float16,
                rounds=2,
                refit_scales=refit_scales,
            )
        else:

            def _cpu_nu_noop(*, inputs, **_kwargs):
                u_blk = inputs[0]
                return u_blk, mx.zeros_like(u_blk)

            with patch.object(
                sym_block_int, "_nu_code_refine_kernel", return_value=_cpu_nu_noop
            ):
                idx_out, s_out = _hessian_refine_nonuniform_gpu(
                    wf,
                    scales_f,
                    idx_init,
                    h_3d,
                    bits,
                    mx.float16,
                    rounds=2,
                    refit_scales=refit_scales,
                )

        mx.eval(idx_out, s_out)
        assert bool(mx.all(mx.isfinite(s_out)).item())
        assert float(mx.min(s_out)) >= 0.0
        idx_np = np.array(idx_out)
        assert int(idx_np.min()) >= 0
        assert int(idx_np.max()) <= len(SYM_CODEBOOKS[bits]) - 1
        e1 = w2 - lut[idx_out].reshape(n, k) * mx.repeat(s_out, 128, axis=-1)
        obj_after = float(mx.sum((e1 @ h_mat) * e1))
        assert obj_after <= obj_before + 1e-3
        return

    if bits in SYM_VQ_BITS:
        chan_weights = mx.maximum(mx.diagonal(h_mat), 1e-12).reshape(1, g, 128)
        packed0, s0 = _sym_vq.pack_vq_weights(
            wf,
            bits,
            mx.float16,
            mse_clip=refit_scales,
            hessian=None,
            is_full_gram=False,
            chan_weights=chan_weights,
        )
        dq0 = _dequant_vq_cpu(packed0, s0, bits)
        e0 = w2 - dq0
        obj_before = float(mx.sum((e0 @ h_mat) * e0))

        if mx.default_device() == mx.gpu:
            packed1, s1 = _sym_vq.pack_vq_weights(
                wf,
                bits,
                mx.float16,
                mse_clip=refit_scales,
                hessian=h_3d,
                is_full_gram=True,
                chan_weights=chan_weights,
                refit_fn=_refit_block_scales_full_h,
            )
        else:

            def _cpu_vq_noop(*, inputs, **_kwargs):
                q_blk, i_blk, s_blk = inputs[0], inputs[1], inputs[2]
                return q_blk, mx.zeros_like(q_blk), i_blk, s_blk

            with patch.object(_sym_vq, "_vq_cd_kernel", return_value=_cpu_vq_noop):
                packed1, s1 = _sym_vq.pack_vq_weights(
                    wf,
                    bits,
                    mx.float16,
                    mse_clip=refit_scales,
                    hessian=h_3d,
                    is_full_gram=True,
                    chan_weights=chan_weights,
                    refit_fn=_refit_block_scales_full_h,
                )

        mx.eval(packed1, s1)
        assert bool(mx.all(mx.isfinite(s1)).item())
        assert float(mx.min(s1)) >= 0.0
        dq1 = _dequant_vq_cpu(packed1, s1, bits)
        e1 = w2 - dq1
        obj_after = float(mx.sum((e1 @ h_mat) * e1))
        assert obj_after <= obj_before + 1e-3
        return

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    amax = mx.max(mx.abs(wf), axis=-1)
    scales_f = (
        mx.where(amax > 0, amax / float(qmax), 0.0)
        .astype(mx.bfloat16)
        .astype(mx.float32)
    )
    inv = mx.where(scales_f > 0, 1.0 / mx.maximum(scales_f, 1e-30), 0.0)
    q_init = mx.clip(mx.round(wf * inv[..., None]), float(qmin), float(qmax)).astype(
        mx.int32
    )

    e0 = w2 - q_init.reshape(n, k).astype(mx.float32) * mx.repeat(
        scales_f, 128, axis=-1
    )
    obj_before = float(mx.sum((e0 @ h_mat) * e0).item())

    if mx.default_device() == mx.gpu:
        q_out, s_out = _hessian_refine_full_gpu(
            wf,
            scales_f,
            q_init,
            h_3d,
            bits,
            mx.bfloat16,
            rounds=2,
            refit_scales=refit_scales,
        )
    else:

        def _cpu_noop_refine(w3, u3, s64, b64, h, b, gs):
            err = mx.repeat(s64, gs, axis=-1) * u3 + mx.repeat(b64, gs, axis=-1) - w3
            obj = float(mx.sum(err * (err @ h)).item())
            return u3, obj, obj

        def _cpu_noop_kernel(*, inputs, **_kwargs):
            u_blk = inputs[0]
            return u_blk, mx.zeros_like(u_blk)

        with (
            patch.object(oq, "_refine_code_block", side_effect=_cpu_noop_refine),
            patch.object(oq, "_code_refine_kernel", return_value=_cpu_noop_kernel),
        ):
            q_out, s_out = _hessian_refine_full_gpu(
                wf,
                scales_f,
                q_init,
                h_3d,
                bits,
                mx.bfloat16,
                rounds=2,
                refit_scales=refit_scales,
            )

    mx.eval(q_out, s_out)
    assert bool(mx.all(mx.isfinite(s_out)).item())
    assert float(mx.min(s_out).item()) >= 0.0
    q_np = np.array(q_out)
    assert int(q_np.min()) >= qmin
    assert int(q_np.max()) <= qmax

    e1 = w2 - q_out.reshape(n, k).astype(mx.float32) * mx.repeat(s_out, 128, axis=-1)
    obj_after = float(mx.sum((e1 @ h_mat) * e1).item())
    assert obj_after <= obj_before + 1e-3


@profile_settings(ci_max_examples=12)
@given(
    target_bpw=st.sampled_from([3.5, 4.125, 4.5, 5.0, 6.0, 8.5]),
    n_experts=st.sampled_from([2, 4]),
    k=st.sampled_from([128, 256]),
    hadamard=st.booleans(),
    seed=st.integers(min_value=1, max_value=1000),
)
def test_plan_sym_bits_by_sensitivity_budget_and_switch_properties(
    target_bpw: float,
    n_experts: int,
    k: int,
    hadamard: bool,
    seed: int,
) -> None:
    class SwitchLinear(nn.Module):
        def __init__(self, weight: mx.array):
            super().__init__()
            self.weight = weight

    class _PropMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(k, 8, bias=False)
            self.l1 = nn.Linear(k, 16, bias=False)
            self.sw = SwitchLinear(
                mx.random.normal((n_experts, 8, k), dtype=mx.bfloat16) * 0.2
            )

    mx.random.seed(seed)
    model = _PropMoE()
    model.l0.weight = mx.random.normal((8, k), dtype=mx.bfloat16) * 0.3
    model.l1.weight = mx.random.normal((16, k), dtype=mx.bfloat16) * 0.05
    h_eye = mx.eye(k, dtype=mx.float32)[None]
    hessians = {"l0": h_eye, "l1": h_eye, "sw": h_eye}

    plan = plan_sym_bits_by_sensitivity(model, hessians, target_bpw, hadamard=hadamard)
    assert set(plan.keys()) == {"l0", "l1", "sw"}
    assert all(b in (4, 6, 8) for b in plan.values())

    elems_map = {"l0": 8 * k, "l1": 16 * k, "sw": n_experts * 8 * k}
    total_elems = sum(elems_map.values())
    budget = int((max(0.0, target_bpw - 4.125) * total_elems) / 8.0)
    used_bytes = sum(((plan[p] - 4) * elems_map[p]) // 8 for p in plan)
    assert used_bytes <= budget
    if target_bpw <= 4.125:
        assert all(b == 4 for b in plan.values())
        assert used_bytes == 0


@profile_settings(ci_max_examples=20)
@given(
    target_bpw=st.floats(
        min_value=4.0, max_value=8.5, allow_nan=False, allow_infinity=False
    ),
    n_layers=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym_rate_distortion_knapsack_universal_properties(
    target_bpw: float,
    n_layers: int,
    seed: int,
) -> None:
    """Rate-distortion knapsack always respects byte budget and assigns bits in {4, 6, 8}."""
    from omlx.sym_block_int import _solve_bit_knapsack

    rng = np.random.default_rng(seed)
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for i in range(n_layers):
        elems = int(rng.integers(1, 17)) * 128 * 64
        e8 = float(rng.uniform(0.0, 0.02))
        e6 = e8 + float(rng.uniform(0.0, 0.2))
        e4 = e6 + float(rng.uniform(0.0, 1.0))
        sens[f"layer.{i}"] = ({4: e4, 6: e6, 8: e8}, elems)

    plan = _solve_bit_knapsack(sens, target_bpw)
    assert set(plan.keys()) == set(sens.keys())
    assert set(plan.values()).issubset({4, 6, 8})
    total_elems = sum(elems for _, elems in sens.values())
    budget = int((max(0.0, target_bpw - 4.125) * total_elems) / 8.0)
    used = sum(((plan[p] - 4) * elems) // 8 for p, (_, elems) in sens.items())
    assert 0 <= used <= budget
    if target_bpw <= 4.125:
        assert all(b == 4 for b in plan.values())


@profile_settings(ci_max_examples=20)
@given(
    target_bpw=st.floats(
        min_value=2.0, max_value=6.5, allow_nan=False, allow_infinity=False
    ),
    n_layers=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym_v4_multi_tier_knapsack_budget_and_monotonicity(
    target_bpw: float,
    n_layers: int,
    seed: int,
) -> None:
    """V4/V4.6 multi-tier knapsack over (W2V8, W25V4, W3V4, W4N, W5N, W6S, W8S) respects exact byte budget."""
    from omlx.sym_block_int import _solve_bit_knapsack, _sym_eff_bits

    tiers = (22, 25, 23, 14, 5, 6, 8)
    rng = np.random.default_rng(seed)
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for i in range(n_layers):
        elems = int(rng.integers(1, 17)) * 128 * 64
        # Strictly decreasing distortion as effective bpw rises
        cur = float(rng.uniform(0.0, 0.005))
        errs: dict[int, float] = {}
        for b in reversed(tiers):
            errs[b] = cur
            cur += float(rng.uniform(0.001, 0.25))
        sens[f"layer.{i}"] = (errs, elems)

    plan = _solve_bit_knapsack(sens, target_bpw, tiers=tiers)
    assert set(plan.keys()) == set(sens.keys())
    assert set(plan.values()).issubset(set(tiers))
    total_elems = sum(elems for _, elems in sens.values())
    base_eff = _sym_eff_bits(tiers[0])
    budget = int((max(0.0, target_bpw - (base_eff + 0.125)) * total_elems) / 8.0)
    used = sum(
        int(((_sym_eff_bits(plan[p]) - base_eff) * elems) / 8.0)
        for p, (_, elems) in sens.items()
    )
    assert 0 <= used <= budget
    if target_bpw <= base_eff + 0.125:
        assert all(b == tiers[0] for b in plan.values())


@profile_settings(ci_max_examples=12)
@given(
    bits=st.sampled_from([4, 6]),
    bad_val=st.sampled_from([-5.0, -1.0, 16.0, 64.0, 128.0]),
    pack_bits=st.sampled_from([2, 4, 14]),
    lane_idx=st.integers(min_value=0, max_value=127),
    seed=st.integers(min_value=1, max_value=1000),
)
def test_hessian_refine_full_gpu_clips_adversarial_codes_and_pack_isolates_lanes(
    bits: int,
    bad_val: float,
    pack_bits: int,
    lane_idx: int,
    seed: int,
) -> None:
    """Adversarial GPU refinement outputs are clipped to [qmin, qmax] and bit packing isolates lanes."""
    from omlx.sym_block_int import _pack_sym_uint_indices

    mx.random.seed(seed)
    n, k = 4, 128
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    wf = mx.random.normal((n, 1, k), dtype=mx.float32) * 0.2
    scales_f = mx.ones((n, 1), dtype=mx.float32) * 0.1
    q_init = mx.zeros((n, 1, k), dtype=mx.int32)
    h_eye = mx.eye(k, dtype=mx.float32)[None]
    u3_bad = mx.full((1, n, k), bad_val, dtype=mx.float32)

    def _adv_refine_block(_w3, _u3, _s64, _b64, _h, _b, _gs):
        return u3_bad, 10.0, 1.0

    def _adv_kernel(*, inputs, **_kwargs):
        u_blk = inputs[0]
        return mx.full(u_blk.shape, bad_val, dtype=mx.float32), mx.zeros_like(u_blk)

    with (
        patch.object(oq, "_refine_code_block", side_effect=_adv_refine_block),
        patch.object(oq, "_code_refine_kernel", return_value=_adv_kernel),
    ):
        q_out, _ = _hessian_refine_full_gpu(
            wf,
            scales_f,
            q_init,
            h_eye,
            bits,
            mx.float16,
            rounds=1,
            refit_scales=False,
        )
    mx.eval(q_out)
    q_np = np.array(q_out)
    assert int(q_np.min()) >= qmin
    assert int(q_np.max()) <= qmax

    rng = np.random.default_rng(seed)
    n_lev = 4 if pack_bits == 2 else 16
    base = rng.integers(0, n_lev, size=(2, 128), dtype=np.int32)
    dirty = base.copy()
    dirty[0, lane_idx] = int(bad_val)
    p_clean = _pack_sym_uint_indices(mx.array(base), pack_bits)
    p_dirty = _pack_sym_uint_indices(mx.array(dirty), pack_bits)
    if pack_bits == 4:
        c_clean = np.array(_unpack_sym_codes(p_clean, 4))
        c_dirty = np.array(_unpack_sym_codes(p_dirty, 4))
    else:
        c_clean = _unpack_nonuniform_indices_cpu(p_clean, pack_bits)
        c_dirty = _unpack_nonuniform_indices_cpu(p_dirty, pack_bits)
    mask = np.ones(128, dtype=bool)
    mask[lane_idx] = False
    np.testing.assert_array_equal(c_dirty[0, mask], c_clean[0, mask])
    np.testing.assert_array_equal(c_dirty[1], c_clean[1])


@profile_settings(ci_max_examples=8)
@given(
    n=st.sampled_from([4, 8]),
    k=st.sampled_from([128, 256]),
    bits=st.sampled_from([2, 3, 5, 14]),
    mse_clip=st.booleans(),
    seed=st.integers(min_value=1, max_value=1000),
)
def test_nonuniform_block_diagonal_hessian_refinement_monotonicity(
    n: int,
    k: int,
    bits: int,
    mse_clip: bool,
    seed: int,
) -> None:
    """Block-diagonal (G, 128, 128) Hessian refinement on non-uniform bits is monotonically non-increasing."""
    from omlx.sym_block_int import compute_block_hessian

    mx.random.seed(seed)
    g = k // 128
    w = (mx.random.normal((n, k), dtype=mx.float32) * 0.2).astype(mx.bfloat16)
    x_cal = mx.random.normal((24, k), dtype=mx.float32)
    x_rot = mx.hadamard_transform(x_cal.reshape(24, g, 128)).reshape(24, k)
    h_blk = compute_block_hessian(x_rot, hadamard=False)
    assert h_blk.shape == (g, 128, 128)

    diag_h = mx.maximum(mx.diagonal(h_blk, axis1=-2, axis2=-1), 1e-12).reshape(k)
    pw_base, sc_base = pack_sym_weights(
        w,
        bits,
        hadamard=True,
        mse_clip=mse_clip,
        imatrix=diag_h if not mse_clip else None,
    )
    pw_ref, sc_ref = pack_sym_weights(
        w, bits, hadamard=True, mse_clip=mse_clip, hessian=h_blk
    )
    mx.eval(pw_base, sc_base, pw_ref, sc_ref)

    assert bool(mx.all(mx.isfinite(sc_ref)).item())
    assert float(np.asarray(mx.min(sc_ref).item()).item()) >= 0.0
    assert float(np.asarray(mx.max(sc_ref).item()).item()) <= 65504.0

    lut = _sym_lut_array(bits)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(n, g, 128))
    idx_ref = mx.array(_unpack_nonuniform_indices_cpu(pw_ref, bits).reshape(n, g, 128))
    inv_ref = mx.where(
        sc_ref.astype(mx.float32) > 0,
        1.0 / mx.maximum(sc_ref.astype(mx.float32), 1e-30),
        0.0,
    )
    idx_unrefined = _nearest_lut_idx(w_rot * inv_ref[..., None], lut)

    e_before = (
        w_rot - lut[idx_unrefined] * sc_ref.astype(mx.float32)[..., None]
    ).transpose(1, 0, 2)
    e_after = (w_rot - lut[idx_ref] * sc_ref.astype(mx.float32)[..., None]).transpose(
        1, 0, 2
    )
    obj_before = float(
        np.asarray(mx.sum(mx.matmul(e_before, h_blk) * e_before).item()).item()
    )
    obj_after = float(
        np.asarray(mx.sum(mx.matmul(e_after, h_blk) * e_after).item()).item()
    )
    assert obj_after <= obj_before + 1e-3


@profile_settings(ci_max_examples=20)
@given(
    tiers=st.sampled_from(
        [
            (4, 14, 6, 8),
            (2, 22, 3, 6),
            (3, 23, 14, 6),
            (2, 22, 25, 3, 23, 4, 14, 6, 8),
        ]
    ),
    target_bpw=st.floats(
        min_value=2.0, max_value=8.5, allow_nan=False, allow_infinity=False
    ),
    n_layers=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym_knapsack_equal_width_tier_dominance_and_budget(
    tiers: tuple[int, ...],
    target_bpw: float,
    n_layers: int,
    seed: int,
) -> None:
    """Two-phase knapsack selects minimum-error equal-width tiers within exact half-bit budget."""
    from omlx.sym_block_int import _solve_bit_knapsack, _sym_eff_bits

    rng = np.random.default_rng(seed)
    ordered = tuple(sorted(tiers, key=_sym_eff_bits))
    eff_hb = {b: int(round(_sym_eff_bits(b) * 2)) for b in ordered}
    base_eff = _sym_eff_bits(ordered[0])
    base_hb = eff_hb[ordered[0]]

    sens: dict[str, tuple[dict[int, float], int]] = {}
    for i in range(n_layers):
        elems = int(rng.integers(1, 9)) * 128 * 32
        errs = {b: float(rng.uniform(0.01, 2.0)) for b in ordered}
        sens[f"layer.{i}"] = (errs, elems)

    plan = _solve_bit_knapsack(sens, target_bpw, tiers=tiers)
    assert set(plan.keys()) == set(sens.keys())
    assert set(plan.values()).issubset(set(ordered))

    total_elems = sum(elems for _, elems in sens.values())
    budget_hb = int(max(0.0, target_bpw - (base_eff + 0.125)) * total_elems * 2.0)
    used_hb = sum((eff_hb[plan[p]] - base_hb) * elems for p, (_, elems) in sens.items())
    assert 0 <= used_hb <= budget_hb

    for p, (errs, _elems) in sens.items():
        chosen_b = plan[p]
        chosen_hb = eff_hb[chosen_b]
        same_hb = [b for b in ordered if eff_hb[b] == chosen_hb]
        min_same_err = min(errs[b] for b in same_hb)
        assert errs[chosen_b] <= min_same_err + 1e-12
        if target_bpw <= base_eff + 0.125:
            assert chosen_hb == base_hb


def _write_ordered_safetensors(path: Path, items: list[tuple[str, mx.array]]) -> None:
    """Write a safetensors file preserving the exact caller-supplied key order."""
    dtype_map = {
        mx.float32: ("F32", np.float32),
        mx.float16: ("F16", np.float16),
        mx.bfloat16: ("BF16", None),
        mx.uint32: ("U32", np.uint32),
    }
    header: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    offset = 0
    for key, arr in items:
        mx.eval(arr)
        dt_name, np_dt = dtype_map[arr.dtype]
        if arr.dtype == mx.bfloat16:
            raw = np.array(arr.view(mx.uint16), dtype=np.uint16).tobytes()
        else:
            raw = np.array(arr, dtype=np_dt).tobytes()
        end = offset + len(raw)
        header[key] = {
            "dtype": dt_name,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


class StreamingQuantizerStateMachine(RuleBasedStateMachine):
    """Stateful verification of quantize_checkpoint_streaming & estimate_sym_block_int."""

    def __init__(self) -> None:
        super().__init__()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_stream_"))
        self.run_idx = 0
        mx.random.seed(77)

        # Float layer (plannable 128x256)
        w_float = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
        # MLX affine 4-bit quantized layer (plannable 128x256, gs=64)
        w_aff_src = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
        w_aff_q, w_aff_s, w_aff_b = mx.quantize(
            w_aff_src, group_size=64, bits=4, mode="affine"
        )
        # Plannable MTP layer (128x256) and unplannable MTP layer (64x64)
        w_mtp_plan = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
        w_mtp_small = mx.random.normal((64, 64)).astype(mx.bfloat16) * 0.05
        # Unconverted lm_head (128x256)
        w_lm_head = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
        mx.eval(w_float, w_aff_q, w_aff_s, w_aff_b, w_mtp_plan, w_mtp_small, w_lm_head)

        self.tensors: dict[str, mx.array] = {
            "layers.0.self_attn.q_proj.weight": w_float,
            "layers.0.mlp.gate_proj.weight": w_aff_q,
            "layers.0.mlp.gate_proj.scales": w_aff_s,
            "layers.0.mlp.gate_proj.biases": w_aff_b,
            "mtp.layers.0.mlp.up_proj.weight": w_mtp_plan,
            "language_model.mtp.fc_hidden.weight": w_mtp_small,
            "lm_head.weight": w_lm_head,
        }
        self.base_config: dict[str, object] = {
            "model_type": "tiny_lm",
            "num_hidden_layers": 1,
            "hidden_size": 256,
            "mtp_num_hidden_layers": 1,
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        }
        self.key_order: list[str] = sorted(self.tensors.keys())
        self.shard_map: dict[str, int] = {k: 0 for k in self.key_order}
        self.preserve_mtp: bool = True
        self.include_quantized: bool = True
        self.preset: str = "w6s"
        self._ref_cache: dict[
            tuple[str, bool, bool], tuple[dict[str, object], dict[str, mx.array]]
        ] = {}

    def teardown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _materialize_checkpoint(
        self,
        key_order: list[str],
        shard_map: dict[str, int],
    ) -> Path:
        self.run_idx += 1
        src = self.tmp_dir / f"src_{self.run_idx}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "config.json").write_text(json.dumps(self.base_config) + "\n")

        shards_by_idx: dict[int, list[tuple[str, mx.array]]] = {}
        for k in key_order:
            shards_by_idx.setdefault(shard_map[k], []).append((k, self.tensors[k]))

        ordered_shard_ids = sorted(shards_by_idx.keys())
        if len(ordered_shard_ids) == 1:
            _write_ordered_safetensors(
                src / "model.safetensors", shards_by_idx[ordered_shard_ids[0]]
            )
        else:
            weight_map: dict[str, str] = {}
            total = len(ordered_shard_ids)
            for pos, sid in enumerate(ordered_shard_ids, start=1):
                fname = f"model-{pos:05d}-of-{total:05d}.safetensors"
                _write_ordered_safetensors(src / fname, shards_by_idx[sid])
                for k, _ in shards_by_idx[sid]:
                    weight_map[k] = fname
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}) + "\n"
            )
        return src

    def _load_all_weights(self, ckpt_dir: Path) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for sf in sorted(ckpt_dir.glob("*.safetensors")):
            loaded = mx.load(str(sf))
            assert isinstance(loaded, dict)
            out.update(loaded)
        return out

    def _get_canonical_ref(
        self, preset: str, preserve_mtp: bool, include_quantized: bool
    ):
        key = (preset, preserve_mtp, include_quantized)
        if key not in self._ref_cache:
            canon_order = sorted(self.tensors.keys())
            canon_shards = {k: 0 for k in canon_order}
            src = self._materialize_checkpoint(canon_order, canon_shards)
            out = self.tmp_dir / f"ref_{self.run_idx}"
            qcfg = quantize_checkpoint_streaming(
                src,
                out,
                preset=preset,
                hadamard=True,
                mse_clip=False,
                include_quantized=include_quantized,
                preserve_mtp=preserve_mtp,
            )
            self._ref_cache[key] = (qcfg, self._load_all_weights(out))
        return self._ref_cache[key]

    @rule(
        perm=st.permutations(
            [
                "layers.0.self_attn.q_proj.weight",
                "layers.0.mlp.gate_proj.weight",
                "layers.0.mlp.gate_proj.scales",
                "layers.0.mlp.gate_proj.biases",
                "mtp.layers.0.mlp.up_proj.weight",
                "language_model.mtp.fc_hidden.weight",
                "lm_head.weight",
            ]
        )
    )
    def permute_keys(self, perm: list[str]) -> None:
        self.key_order = list(perm)

    @rule(
        shard_w=st.integers(min_value=0, max_value=2),
        shard_s=st.integers(min_value=0, max_value=2),
        shard_b=st.integers(min_value=0, max_value=2),
        shard_other=st.integers(min_value=0, max_value=2),
    )
    def reshard_checkpoint(
        self, shard_w: int, shard_s: int, shard_b: int, shard_other: int
    ) -> None:
        self.shard_map = {k: shard_other for k in self.tensors}
        self.shard_map["layers.0.mlp.gate_proj.weight"] = shard_w
        self.shard_map["layers.0.mlp.gate_proj.scales"] = shard_s
        self.shard_map["layers.0.mlp.gate_proj.biases"] = shard_b

    @rule(
        preserve_mtp=st.booleans(),
        include_quantized=st.booleans(),
        preset=st.sampled_from(["w6s", "w4s", "auto_45", "auto_50", "auto_60"]),
    )
    def configure_options(
        self, preserve_mtp: bool, include_quantized: bool, preset: str
    ) -> None:
        self.preserve_mtp = preserve_mtp
        self.include_quantized = include_quantized
        self.preset = preset

    @invariant()
    def check_streaming_and_estimate_invariants(self) -> None:
        src = self._materialize_checkpoint(self.key_order, self.shard_map)

        # 1. estimate_sym_block_int logical parameter accounting & auto budget
        est = estimate_sym_block_int(
            src,
            preset=self.preset,
            include_quantized=self.include_quantized,
            preserve_mtp=self.preserve_mtp,
        )
        expected_converted = (
            1 + (1 if self.include_quantized else 0) + (1 if self.preserve_mtp else 0)
        )
        assert est["converted_tensors"] == expected_converted
        # Logical params: q_proj(32768) + gate_proj(32768) + lm_head(32768) + optional mtp(32768 + 4096)
        expected_params = 3 * (128 * 256) + (
            (128 * 256 + 64 * 64) if self.preserve_mtp else 0
        )
        expected_bpw = round((est["estimated_size_bytes"] * 8.0) / expected_params, 2)
        assert est["effective_bpw"] == expected_bpw
        if self.preset in _AUTO_BUDGET_BPW:
            # Verify auto_* preset uses _AUTO_BUDGET_BPW[preset] for converted layers
            conv_bytes = expected_converted * int(
                round((128 * 256 * _AUTO_BUDGET_BPW[self.preset]) / 8.0)
            )
            unconv_bytes = 128 * 256 * 2  # lm_head BF16
            if not self.include_quantized:
                # U32 weight (128*32*4) + F16 scales (128*4*2) + F16 biases (128*4*2)
                unconv_bytes += 128 * 32 * 4 + 128 * 4 * 2 + 128 * 4 * 2
            if self.preserve_mtp:
                unconv_bytes += 64 * 64 * 2  # unplannable mtp_small BF16
            assert est["estimated_size_bytes"] == conv_bytes + unconv_bytes

        # 2. quantize_checkpoint_streaming order/shard invariance & MTP exclusion
        if self.preset in _AUTO_BUDGET_BPW:
            return
        out = self.tmp_dir / f"out_{self.run_idx}"
        qcfg = quantize_checkpoint_streaming(
            src,
            out,
            preset=self.preset,
            hadamard=True,
            mse_clip=False,
            include_quantized=self.include_quantized,
            preserve_mtp=self.preserve_mtp,
        )
        out_weights = self._load_all_weights(out)
        out_cfg = json.loads((out / "config.json").read_text())

        if not self.preserve_mtp:
            assert not any(_is_mtp_key(k) for k in qcfg["layers"])
            assert not any(_is_mtp_key(k) for k in out_weights)
            assert "mtp_num_hidden_layers" not in out_cfg
        else:
            assert "mtp.layers.0.mlp.up_proj" in qcfg["layers"]
            assert "language_model.mtp.fc_hidden.weight" in out_weights
            assert out_cfg.get("mtp_num_hidden_layers") == 1

        ref_qcfg, ref_weights = self._get_canonical_ref(
            self.preset, self.preserve_mtp, self.include_quantized
        )
        assert qcfg == ref_qcfg
        assert set(out_weights.keys()) == set(ref_weights.keys())
        for k, ref_arr in ref_weights.items():
            got_arr = out_weights[k]
            assert got_arr.shape == ref_arr.shape
            assert got_arr.dtype == ref_arr.dtype
            assert bool(mx.array_equal(got_arr, ref_arr).item())


StreamingQuantizerStateMachine.TestCase.settings = profile_settings(
    ci_max_examples=12,
    ci_stateful_step_count=5,
)
TestStreamingQuantizerStateMachine = StreamingQuantizerStateMachine.TestCase


@given(
    root_layer_idxs=st.lists(
        st.integers(min_value=0, max_value=15), min_size=1, max_size=4, unique=True
    ),
    prefixed_layer_idxs=st.lists(
        st.integers(min_value=0, max_value=15), max_size=4, unique=True
    ),
    include_root_norm=st.booleans(),
    include_prefixed_norm=st.booleans(),
    other_suffixes=st.lists(
        st.sampled_from(
            ["rotary_emb.inv_freq", "aux.scale", "my_layers.0.weight", "extra.bias"]
        ),
        max_size=4,
        unique=True,
    ),
)
@profile_settings(ci_max_examples=25, deadline=None)
def test_prop_v4_streaming_key_partition_completeness(
    root_layer_idxs: list[int],
    prefixed_layer_idxs: list[int],
    include_root_norm: bool,
    include_prefixed_norm: bool,
    other_suffixes: list[str],
) -> None:
    """Every tensor key in a V4 streaming checkpoint lands in exactly one bucket with zero drops."""
    from omlx._sym_streaming import _StreamingShardReader

    tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "lm_head.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
    }
    for idx in root_layer_idxs:
        tensors[f"layers.{idx}.self_attn.q_proj.weight"] = mx.zeros(
            (4, 4), dtype=mx.bfloat16
        )
    for idx in prefixed_layer_idxs:
        tensors[f"model.layers.{idx}.mlp.down_proj.weight"] = mx.zeros(
            (4, 4), dtype=mx.bfloat16
        )
    if include_root_norm:
        tensors["norm.weight"] = mx.ones((4,), dtype=mx.bfloat16)
    if include_prefixed_norm:
        tensors["model.norm.weight"] = mx.ones((4,), dtype=mx.bfloat16)
    for key in other_suffixes:
        tensors[key] = mx.ones((4,), dtype=mx.float32)

    mx.eval(*tensors.values())
    with tempfile.TemporaryDirectory(prefix="omlx_prop_v4_keys_") as td:
        src = Path(td)
        mx.save_safetensors(str(src / "model.safetensors"), tensors)
        reader = _StreamingShardReader(src, nn.Module())

        for idx in root_layer_idxs:
            assert f"layers.{idx}.self_attn.q_proj.weight" in reader._by_layer.get(
                idx, []
            )
        for idx in prefixed_layer_idxs:
            assert f"model.layers.{idx}.mlp.down_proj.weight" in reader._by_layer.get(
                idx, []
            )
        if include_root_norm:
            assert "norm.weight" in reader._tail_keys
        if include_prefixed_norm:
            assert "model.norm.weight" in reader._tail_keys

        all_routed = [
            *[k for ks in reader._by_layer.values() for k in ks],
            *reader._ple_shards.values(),
            *reader._embed_keys,
            *reader._tail_keys,
            *reader._vision_keys,
            *reader._mtp_keys,
            *reader._other_keys,
        ]
        assert len(all_routed) == len(tensors)
        assert set(all_routed) == set(tensors.keys())
        assert set(reader.load_other().keys()) == set(other_suffixes)


@given(
    prior_flushes=st.integers(min_value=0, max_value=4),
    has_remaining=st.booleans(),
)
@profile_settings(ci_max_examples=20, deadline=None)
def test_prop_v4_streaming_shard_finalization(
    prior_flushes: int,
    has_remaining: bool,
) -> None:
    """Shard finalization leaves zero .tmp.safetensors and emits valid single or indexed shards."""
    from omlx._sym_streaming import _finalize_output_shards

    if prior_flushes == 0 and not has_remaining:
        return

    with tempfile.TemporaryDirectory(prefix="omlx_prop_v4_shards_") as td:
        out = Path(td)
        out_shards: list[str] = []
        weight_map: dict[str, str] = {}
        total_size = 0

        for idx in range(1, prior_flushes + 1):
            fname = f"model-{idx:05d}.tmp.safetensors"
            arr = mx.array([float(idx)], dtype=mx.float32)
            mx.eval(arr)
            mx.save_safetensors(str(out / fname), {f"t_{idx}": arr})
            out_shards.append(fname)
            weight_map[f"t_{idx}"] = fname
            total_size += arr.nbytes

        if has_remaining:
            idx = len(out_shards) + 1
            fname = (
                "model.safetensors"
                if (prior_flushes == 0 and idx == 1)
                else f"model-{idx:05d}.tmp.safetensors"
            )
            arr = mx.array([float(idx)], dtype=mx.float32)
            mx.eval(arr)
            mx.save_safetensors(str(out / fname), {f"t_{idx}": arr})
            out_shards.append(fname)
            weight_map[f"t_{idx}"] = fname
            total_size += arr.nbytes

        final_shards = _finalize_output_shards(out, out_shards, weight_map, total_size)
        expected_total = prior_flushes + (1 if has_remaining else 0)
        assert len(final_shards) == expected_total
        assert not list(out.glob("*.tmp.safetensors"))

        if expected_total == 1:
            assert final_shards == ["model.safetensors"]
            assert (out / "model.safetensors").is_file()
            assert not (out / "model.safetensors.index.json").exists()
        else:
            index_path = out / "model.safetensors.index.json"
            assert index_path.is_file()
            index = json.loads(index_path.read_text(encoding="utf-8"))
            assert index["metadata"]["total_size"] == total_size
            assert len(set(index["weight_map"].values())) == expected_total
            for shard_name in final_shards:
                assert (out / shard_name).is_file()


def _make_v4_fault_stubs(fault_mode: str):
    """Build (uniform, non-uniform, VQ) CD kernel stubs for rollback property testing."""

    def _stub_u(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        u_blk, s_blk, r_blk = inputs[0], inputs[1], inputs[2]
        if fault_mode == "noop":
            return u_blk, mx.zeros_like(u_blk)
        qmax_u = float(dict(template)["QMAX"])
        if fault_mode == "worsen":
            flip_u = mx.where(
                u_blk > qmax_u / 2.0, mx.zeros_like(u_blk), mx.full(u_blk.shape, qmax_u)
            )
            new_u = mx.where(
                r_blk > 0.0,
                mx.full(u_blk.shape, qmax_u),
                mx.where(r_blk < 0.0, mx.zeros_like(u_blk), flip_u),
            )
            return new_u, (new_u - u_blk) * s_blk[:, None]
        bad = (
            -1.0
            if fault_mode == "oob_low"
            else (qmax_u + 1.0 if fault_mode == "oob_high" else float("nan"))
        )
        return mx.full(u_blk.shape, bad, dtype=mx.float32), mx.zeros_like(u_blk)

    def _stub_nu(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        u_blk, s_blk, r_blk, lut = inputs[0], inputs[1], inputs[2], inputs[4]
        if fault_mode == "noop":
            return u_blk, mx.zeros_like(u_blk)
        n_lev = int(dict(template)["NLEV"])
        if fault_mode == "worsen":
            flip_u = mx.where(
                u_blk >= float(n_lev // 2),
                mx.zeros_like(u_blk),
                mx.full(u_blk.shape, float(n_lev - 1)),
            )
            new_u = mx.where(
                r_blk > 0.0,
                mx.full(u_blk.shape, float(n_lev - 1)),
                mx.where(r_blk < 0.0, mx.zeros_like(u_blk), flip_u),
            )
            delta = (lut[new_u.astype(mx.int32)] - lut[u_blk.astype(mx.int32)]) * s_blk[
                :, None
            ]
            return new_u, delta
        bad = (
            -1.0
            if fault_mode == "oob_low"
            else (float(n_lev) if fault_mode == "oob_high" else float("nan"))
        )
        return mx.full(u_blk.shape, bad, dtype=mx.float32), mx.zeros_like(u_blk)

    def _stub_vq(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        q_blk, idx_blk, sgn_blk, s_blk, r_blk = (
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
        )
        if fault_mode == "noop":
            return q_blk, mx.zeros_like(q_blk), idx_blk, sgn_blk
        if fault_mode == "worsen":
            new_q = mx.where(
                r_blk >= 0.0,
                mx.maximum(q_blk, 0.0) + 5.0,
                mx.minimum(q_blk, 0.0) - 5.0,
            )
            return (
                new_q,
                (new_q - q_blk) * s_blk[:, None],
                mx.zeros_like(idx_blk),
                mx.zeros_like(sgn_blk),
            )
        n_code = int(dict(template)["NCODE"])
        if fault_mode == "oob_low":
            return (
                q_blk,
                mx.zeros_like(q_blk),
                mx.full(idx_blk.shape, -1.0, dtype=mx.float32),
                sgn_blk,
            )
        if fault_mode == "oob_high":
            return (
                q_blk,
                mx.zeros_like(q_blk),
                mx.full(idx_blk.shape, float(n_code), dtype=mx.float32),
                sgn_blk,
            )
        return (
            mx.full(q_blk.shape, float("nan"), dtype=mx.float32),
            mx.zeros_like(q_blk),
            idx_blk,
            sgn_blk,
        )

    return _stub_u, _stub_nu, _stub_vq


@given(
    seed=st.integers(min_value=0, max_value=1000),
    bits=st.sampled_from([4, 6, 8, 2, 3, 5, 14, 22, 23, 25]),
    weight_scale=st.sampled_from([0.05, 45000.0]),
    hadamard=st.booleans(),
    mse_clip=st.booleans(),
    extreme_rhs=st.booleans(),
    fault_mode=st.sampled_from(["noop", "worsen", "oob_low", "oob_high", "nan"]),
)
@profile_settings(ci_max_examples=20, deadline=None)
def test_prop_v4_batched_expert_scale_refit_finiteness(
    seed: int,
    bits: int,
    weight_scale: float,
    hadamard: bool,
    mse_clip: bool,
    extreme_rhs: bool,
    fault_mode: str,
) -> None:
    """_pack_batched_experts_v4 preserves finite non-negative scales and exact pw rollback across all tiers."""
    from omlx import _sym_streaming as streaming
    from omlx import _sym_vq
    from omlx import sym_block_int as sbi

    mx.random.seed(seed)
    e_cnt, n_out, k_in = 1, 2, 128
    base_w = mx.random.normal((e_cnt, n_out, k_in)).astype(mx.float32)
    w_all = (
        (mx.abs(base_w) + 1.0) * weight_scale
        if weight_scale > 1.0
        else base_w * weight_scale
    )
    h_sh = mx.eye(k_in, dtype=mx.float32)
    h_qq = [mx.eye(k_in, dtype=mx.float32)]
    h_qb = [
        (
            mx.full((k_in, k_in), 1e38, dtype=mx.float32)
            if extreme_rhs
            else mx.eye(k_in, dtype=mx.float32)
        )
    ]

    stub_u, stub_nu, stub_vq = _make_v4_fault_stubs(fault_mode)
    with (
        patch.object(oq, "_code_refine_kernel", return_value=stub_u),
        patch.object(sbi, "_nu_code_refine_kernel", return_value=stub_nu),
        patch.object(_sym_vq, "_vq_cd_kernel", return_value=stub_vq),
    ):
        pw, sc = streaming._pack_batched_experts_v4(
            w_all,
            bits,
            h_qq,
            h_qb,
            [1],
            h_sh,
            hadamard=hadamard,
            mse_clip=mse_clip,
            alpha=1.0 if extreme_rhs else 0.0,
            scale_dtype=mx.float16,
            batch_experts=1,
        )
    mx.eval(pw, sc)
    assert sc.dtype == mx.float16
    assert bool(mx.all(mx.isfinite(sc)).item())
    sc_f32 = sc.astype(mx.float32)
    assert bool(mx.all(sc_f32 >= 0.0).item())
    assert float(mx.max(sc_f32)) <= 65504.0
    if extreme_rhs and weight_scale < 1.0:
        assert float(mx.max(sc_f32)) < 10.0

    if fault_mode != "noop":
        noop_u, noop_nu, noop_vq = _make_v4_fault_stubs("noop")
        with (
            patch.object(oq, "_code_refine_kernel", return_value=noop_u),
            patch.object(sbi, "_nu_code_refine_kernel", return_value=noop_nu),
            patch.object(_sym_vq, "_vq_cd_kernel", return_value=noop_vq),
        ):
            pw_base, _ = streaming._pack_batched_experts_v4(
                w_all,
                bits,
                h_qq,
                h_qb,
                [1],
                h_sh,
                hadamard=hadamard,
                mse_clip=mse_clip,
                alpha=1.0 if extreme_rhs else 0.0,
                scale_dtype=mx.float16,
                batch_experts=1,
            )
        mx.eval(pw_base)
        assert bool(mx.array_equal(pw, pw_base).item())


class V4AndVQQuantizerStateMachine(RuleBasedStateMachine):
    """Stateful verification of _prepare_expert_batch_gram, _pack_batched_experts_v4, and _sym_vq."""

    def __init__(self) -> None:
        super().__init__()
        self.k_in = 128
        self.n_out = 2
        self.n_experts = 2
        self.counts = [16, 0]
        self.alpha = 0.5
        self.shrink = 0.5
        self.hadamard = False
        self.mse_clip = True
        self.bits = 14
        self.vq_bits = 22
        self.fault_mode = "noop"
        self.extreme_rhs = False
        self.last_scales_finite = True
        mx.random.seed(131)
        self.w_pool = (mx.random.normal((3, self.n_out, self.k_in)) * 0.05).astype(
            mx.float32
        )
        self.h_sh = mx.eye(self.k_in, dtype=mx.float32) * 1.5
        mx.eval(self.w_pool, self.h_sh)

    def _build_grams(self):
        h_qq = [
            mx.eye(self.k_in, dtype=mx.float32) * float(i + 1)
            for i in range(self.n_experts)
        ]
        if self.extreme_rhs:
            h_qb = [
                mx.full((self.k_in, self.k_in), 1e38, dtype=mx.float32)
                for _ in range(self.n_experts)
            ]
        else:
            h_qb = [
                mx.eye(self.k_in, dtype=mx.float32) * float(i + 2)
                for i in range(self.n_experts)
            ]
        return h_qq, h_qb

    @rule(
        n_experts=st.integers(min_value=1, max_value=3),
        counts=st.lists(st.sampled_from([0, 1, 16, 64]), min_size=3, max_size=3),
        alpha=st.sampled_from([0.0, 0.5, 1.0]),
        shrink=st.sampled_from([0.0, 0.5, 1.0]),
        hadamard=st.booleans(),
        extreme_rhs=st.booleans(),
    )
    def configure_experts(
        self,
        n_experts: int,
        counts: list[int],
        alpha: float,
        shrink: float,
        hadamard: bool,
        extreme_rhs: bool,
    ) -> None:
        self.n_experts = n_experts
        self.counts = counts[:n_experts]
        self.alpha = alpha
        self.shrink = shrink
        self.hadamard = hadamard
        self.extreme_rhs = extreme_rhs

    @rule(
        bits=st.sampled_from([4, 2, 3, 5, 14, 22, 23, 25]),
        vq_bits=st.sampled_from([22, 23, 25]),
        mse_clip=st.booleans(),
        fault_mode=st.sampled_from(["noop", "worsen", "oob_low", "oob_high", "nan"]),
    )
    def configure_tier_and_fault(
        self,
        bits: int,
        vq_bits: int,
        mse_clip: bool,
        fault_mode: str,
    ) -> None:
        self.bits = bits
        self.vq_bits = vq_bits
        self.mse_clip = mse_clip
        self.fault_mode = fault_mode

    @rule()
    def step_prepare_expert_batch_gram(self) -> None:
        from omlx import _sym_streaming as streaming

        h_qq, h_qb = self._build_grams()
        wf_b, h_b, rhs_b, h_diag = streaming._prepare_expert_batch_gram(
            self.w_pool[: self.n_experts],
            0,
            self.n_experts,
            h_qq,
            h_qb,
            self.counts,
            self.h_sh,
            hadamard=self.hadamard,
            alpha=self.alpha,
            shrink=self.shrink,
            prior_n=64.0,
        )
        mx.eval(wf_b, h_b, h_diag)
        assert wf_b.shape == (self.n_experts, self.n_out, 1, self.k_in)
        assert h_b.shape == (self.n_experts, self.k_in, self.k_in)
        assert bool(mx.all(h_diag >= mx.array(1e-12, dtype=mx.float32)).item())
        if self.alpha <= 0.0:
            assert rhs_b is None
        else:
            assert rhs_b is not None
            mx.eval(rhs_b)
            for idx_e, ne in enumerate(self.counts):
                if ne <= 0:
                    assert (
                        float(np.asarray(mx.max(mx.abs(rhs_b[idx_e])).item()).item())
                        == 0.0
                    )

    @rule()
    def step_pack_batched_experts_v4(self) -> None:
        from omlx import _sym_streaming as streaming
        from omlx import _sym_vq
        from omlx import sym_block_int as sbi

        h_qq, h_qb = self._build_grams()
        stub_u, stub_nu, stub_vq = _make_v4_fault_stubs(self.fault_mode)
        with (
            patch.object(oq, "_code_refine_kernel", return_value=stub_u),
            patch.object(sbi, "_nu_code_refine_kernel", return_value=stub_nu),
            patch.object(_sym_vq, "_vq_cd_kernel", return_value=stub_vq),
        ):
            pw, sc = streaming._pack_batched_experts_v4(
                self.w_pool[: self.n_experts],
                self.bits,
                h_qq,
                h_qb,
                self.counts,
                self.h_sh,
                hadamard=self.hadamard,
                mse_clip=self.mse_clip,
                alpha=self.alpha,
                shrink=self.shrink,
                scale_dtype=mx.float16,
                batch_experts=2,
            )
        mx.eval(pw, sc)
        assert pw.shape == (
            self.n_experts,
            self.n_out,
            sbi._sym_pack_words(self.k_in, self.bits),
        )
        self.last_scales_finite = bool(
            mx.all(mx.isfinite(sc)).item()
            and mx.all(sc.astype(mx.float32) >= 0.0).item()
        )
        assert self.last_scales_finite

        if self.fault_mode != "noop":
            noop_u, noop_nu, noop_vq = _make_v4_fault_stubs("noop")
            with (
                patch.object(oq, "_code_refine_kernel", return_value=noop_u),
                patch.object(sbi, "_nu_code_refine_kernel", return_value=noop_nu),
                patch.object(_sym_vq, "_vq_cd_kernel", return_value=noop_vq),
            ):
                pw_base, _ = streaming._pack_batched_experts_v4(
                    self.w_pool[: self.n_experts],
                    self.bits,
                    h_qq,
                    h_qb,
                    self.counts,
                    self.h_sh,
                    hadamard=self.hadamard,
                    mse_clip=self.mse_clip,
                    alpha=self.alpha,
                    shrink=self.shrink,
                    scale_dtype=mx.float16,
                    batch_experts=2,
                )
            mx.eval(pw_base)
            assert bool(mx.array_equal(pw, pw_base).item())

    @rule()
    def step_vq_assign_and_pack(self) -> None:
        from omlx import _sym_vq
        from omlx import sym_block_int as sbi

        cb, cb_norm2, vdim = _sym_vq.get_vq_codebook(self.vq_bits)
        n_code = int(cb.shape[0])
        wf = self.w_pool[0].reshape(self.n_out, 1, self.k_in)
        vals = (wf * 10.0).reshape(self.n_out, self.k_in // vdim, vdim)
        idx, sgn, qv = _sym_vq._assign_vq_nearest(vals, cb, cb_norm2, vdim)
        packed = _sym_vq.pack_vq_words(idx, sgn, self.vq_bits)
        mx.eval(idx, sgn, qv, packed)
        assert int(np.asarray(mx.min(idx).item()).item()) >= 0
        assert int(np.asarray(mx.max(idx).item()).item()) <= n_code - 1
        assert int(np.asarray(mx.min(sgn).item()).item()) >= 0
        assert int(np.asarray(mx.max(sgn).item()).item()) <= (1 << vdim) - 1
        assert packed.shape == (
            self.n_out,
            sbi._sym_pack_words(self.k_in, self.vq_bits),
        )

        _, _, stub_vq = _make_v4_fault_stubs(self.fault_mode)
        with patch.object(_sym_vq, "_vq_cd_kernel", return_value=stub_vq):
            pw, sc = _sym_vq.pack_vq_weights(
                wf,
                self.vq_bits,
                mx.float16,
                mse_clip=self.mse_clip,
                hessian=self.h_sh,
                is_full_gram=True,
            )
        mx.eval(pw, sc)
        self.last_scales_finite = bool(
            mx.all(mx.isfinite(sc)).item()
            and mx.all(sc.astype(mx.float32) >= 0.0).item()
        )
        assert self.last_scales_finite

        if self.fault_mode != "noop":
            _, _, noop_vq = _make_v4_fault_stubs("noop")
            with patch.object(_sym_vq, "_vq_cd_kernel", return_value=noop_vq):
                pw_base, _ = _sym_vq.pack_vq_weights(
                    wf,
                    self.vq_bits,
                    mx.float16,
                    mse_clip=self.mse_clip,
                    hessian=self.h_sh,
                    is_full_gram=True,
                )
            mx.eval(pw_base)
            assert bool(mx.array_equal(pw, pw_base).item())

    @invariant()
    def check_last_scales_finite(self) -> None:
        assert self.last_scales_finite


V4AndVQQuantizerStateMachine.TestCase.settings = profile_settings(
    ci_max_examples=12,
    ci_stateful_step_count=6,
)
TestV4AndVQQuantizerStateMachine = V4AndVQQuantizerStateMachine.TestCase


# ---------------------------------------------------------------------------
# oQ Budget Allocator: Stateful _QuantBudget & Stateless Plan Properties
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20, ci_stateful_step_count=15, deadline=None)
class OQBudgetStateMachine(RuleBasedStateMachine):
    """Stateful property tests for oq._QuantBudget conservation and hard-cap compliance."""

    def __init__(self) -> None:
        super().__init__()
        self.named_shapes: dict[str, tuple[int, ...]] = {
            "model.layers.0.self_attn.q_proj": (128, 256),
            "model.layers.0.self_attn.k_proj": (128, 256),
            "model.layers.0.mlp.down_proj": (128, 256),
            "model.layers.1.self_attn.q_proj": (64, 256),
            "model.layers.1.mlp.switch_mlp.down_proj": (2, 64, 128),
        }
        self.paths = tuple(self.named_shapes.keys())
        self.base_bits = 2
        self.base_gs = 64
        self.base_mode = "affine"
        self.base = {
            "bits": self.base_bits,
            "group_size": self.base_gs,
            "mode": self.base_mode,
        }
        self.total_params = sum(math.prod(s) for s in self.named_shapes.values())
        init_bpw = oq._estimate_effective_bpw(
            self.named_shapes,
            self.base_bits,
            self.base_gs,
            self.base_mode,
        )
        self.boost_map: dict[str, dict] = {}
        self.budget = oq._QuantBudget(
            boost_map=self.boost_map,
            base=dict(self.base),
            total_params=self.total_params,
            total_bits=init_bpw * self.total_params,
            hard_cap_bpw=init_bpw + 2.5,
        )

    @rule(
        idx=st.integers(min_value=0, max_value=4),
        bits=st.sampled_from((2, 3, 4, 5, 6, 8)),
        gs=st.sampled_from((64, 128)),
    )
    def try_set_tensor(self, idx: int, bits: int, gs: int) -> None:
        path = self.paths[idx]
        shape = self.named_shapes[path]
        prev_bits = self.budget.total_bits
        prev_map = {k: dict(v) for k, v in self.boost_map.items()}
        accepted = self.budget.try_set(path, shape, bits, gs, "affine", check_cap=True)
        if not accepted:
            assert self.budget.total_bits == prev_bits
            assert self.boost_map == prev_map
        else:
            assert self.budget.total_bits > prev_bits
            assert self.boost_map[path] == {
                "bits": bits,
                "group_size": gs,
                "mode": "affine",
            }

    @rule(
        indices=st.lists(
            st.integers(min_value=0, max_value=4),
            min_size=1,
            max_size=3,
            unique=True,
        ),
        bits=st.sampled_from((2, 3, 4, 5, 6, 8)),
        gs=st.sampled_from((64, 128)),
    )
    def try_group_tensors(self, indices: list[int], bits: int, gs: int) -> None:
        items = [(self.paths[i], self.named_shapes[self.paths[i]]) for i in indices]
        prev_bits = self.budget.total_bits
        prev_map = {k: dict(v) for k, v in self.boost_map.items()}
        accepted = self.budget.try_group(items, bits, gs, "affine")
        if not accepted:
            assert self.budget.total_bits == prev_bits
            assert self.boost_map == prev_map
        else:
            assert self.budget.total_bits > prev_bits

    @rule(
        indices=st.lists(
            st.integers(min_value=0, max_value=4),
            min_size=1,
            max_size=3,
            unique=True,
        ),
        supported=st.sets(
            st.sampled_from((2, 3, 4, 5, 6, 8)),
            min_size=1,
            max_size=6,
        ),
    )
    def raise_ladder_tensors(self, indices: list[int], supported: set[int]) -> None:
        items = [(self.paths[i], self.named_shapes[self.paths[i]]) for i in indices]
        supported_tuple = tuple(sorted(supported))
        before_bits = {p: int(self.budget.spec_for(p)["bits"]) for p, _ in items}
        self.budget.raise_ladder(items, supported_tuple)
        for p, _ in items:
            after_b = int(self.budget.spec_for(p)["bits"])
            assert after_b >= before_bits[p]
            if after_b > before_bits[p]:
                assert after_b in supported_tuple

    @invariant()
    def check_budget_conservation_and_hard_cap(self) -> None:
        expected_bpw = oq._estimate_effective_bpw(
            self.named_shapes,
            self.base_bits,
            self.base_gs,
            self.base_mode,
            overrides=self.boost_map,
        )
        assert math.isclose(self.budget.bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(
            self.budget.total_bits,
            expected_bpw * self.total_params,
            rel_tol=1e-9,
            abs_tol=1e-5,
        )
        assert self.budget.bpw <= self.budget.hard_cap_bpw + 1e-12


def test_prop_oq_budget_state_machine() -> None:
    """Run OQBudgetStateMachine under the active profile_settings budget."""
    run_state_machine_as_test(OQBudgetStateMachine)


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    topology=st.sampled_from(["dense", "moe", "muse_spark", "mtp_moe"]),
    oq_level=st.sampled_from([2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8]),
    extra_target=st.floats(
        min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False
    ),
    extra_cap=st.floats(
        min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False
    ),
    score0=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    score1=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    fix_first=st.booleans(),
)
def test_prop_oq_budget_quant_plan_invariants(
    topology: str,
    oq_level,
    extra_target: float,
    extra_cap: float,
    score0: float,
    score1: float,
    fix_first: bool,
) -> None:
    """_build_quant_plan conserves bits, protects fixed_overrides, respects supported_bits, fused groups, and MTP isolation."""
    base_bits = oq._base_bits_for_level(oq_level)
    base_gs = oq._gs_for_mode(base_bits, oq._OQ_DEFAULT_GROUP_SIZE)
    base_mode = oq._mode_for_bits(base_bits)
    base_spec = {"bits": base_bits, "group_size": base_gs, "mode": base_mode}
    scores = {"0": score0, "1": score1}

    if topology == "dense":
        config: dict[str, object] = {
            "model_type": "llama",
            "num_hidden_layers": 2,
            "_oq_sensitivity_map": scores,
        }
        named_shapes: dict[str, tuple[int, ...]] = {
            "model.embed_tokens": (128, 256),
            "model.layers.0.self_attn.q_proj": (128, 256),
            "model.layers.0.mlp.gate_proj": (128, 256),
            "model.layers.1.self_attn.q_proj": (128, 256),
            "model.layers.1.mlp.down_proj": (128, 256),
            "lm_head": (128, 256),
        }
    elif topology == "muse_spark":
        config = {
            "model_type": "muse_spark",
            "num_hidden_layers": 2,
            "_oq_sensitivity_map": scores,
        }
        named_shapes = {
            "model.layers.0.self_attn.q_proj": (128, 256),
            "model.layers.0.self_attn.k_proj": (128, 256),
            "model.layers.0.self_attn.v_proj": (128, 256),
            "model.layers.0.self_attn.gate_proj": (128, 256),
            "model.layers.0.self_attn.o_proj": (128, 256),
            "model.layers.1.self_attn.q_proj": (128, 256),
            "model.layers.1.self_attn.k_proj": (128, 256),
            "model.layers.1.self_attn.v_proj": (128, 256),
            "model.layers.1.self_attn.gate_proj": (128, 256),
            "lm_head": (128, 256),
        }
    else:
        config = {
            "model_type": "deepseek_v3",
            "num_hidden_layers": 2,
            "_oq_sensitivity_map": scores,
        }
        named_shapes = {
            "model.embed_tokens": (128, 256),
            "model.layers.0.self_attn.q_proj": (128, 256),
            "model.layers.0.mlp.switch_mlp.down_proj": (2, 64, 256),
            "model.layers.0.mlp.switch_mlp.gate_proj": (2, 64, 256),
            "model.layers.1.self_attn.q_proj": (128, 256),
            "model.layers.1.mlp.switch_mlp.down_proj": (2, 64, 256),
            "model.layers.1.mlp.switch_mlp.up_proj": (2, 64, 256),
            "lm_head": (128, 256),
        }
        if topology == "mtp_moe":
            named_shapes["mtp.layers.0.self_attn.q_proj"] = (128, 256)
            named_shapes["mtp.layers.0.mlp.down_proj"] = (128, 256)

    fixed_overrides: dict[str, dict] = {}
    if fix_first:
        fixed_overrides["model.layers.1.self_attn.q_proj"] = dict(base_spec)

    target_bpw = float(base_bits) + 0.4 + extra_target
    hard_cap_bpw = target_bpw + 0.1 + extra_cap
    plan = oq._build_quant_plan(
        named_shapes,
        config,
        oq_level,
        target_bpw=target_bpw,
        hard_cap_bpw=hard_cap_bpw,
        fixed_overrides=fixed_overrides,
        supported_bits=oq._VALID_QUANT_BITS,
    )

    for fixed_path in fixed_overrides:
        assert fixed_path not in plan.boost_map
    for spec in plan.boost_map.values():
        assert spec["bits"] in oq._VALID_QUANT_BITS
        assert spec["bits"] >= base_bits

    expected_bpw = oq._estimate_effective_bpw(
        named_shapes,
        base_bits,
        base_gs,
        base_mode,
        overrides={**fixed_overrides, **plan.boost_map},
    )
    assert math.isclose(plan.effective_bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9)

    if topology == "muse_spark":
        for layer_idx in (0, 1):
            members = [
                f"model.layers.{layer_idx}.self_attn.{proj}"
                for proj in ("q_proj", "k_proj", "v_proj", "gate_proj")
                if f"model.layers.{layer_idx}.self_attn.{proj}" not in fixed_overrides
            ]
            specs = [plan.boost_map.get(p, base_spec) for p in members]
            assert all(s == specs[0] for s in specs)

    if topology == "mtp_moe":
        bb_shapes = {p: s for p, s in named_shapes.items() if not oq._is_mtp_tensor(p)}
        bb_plan = oq._build_quant_plan(
            bb_shapes,
            config,
            oq_level,
            target_bpw=target_bpw,
            hard_cap_bpw=hard_cap_bpw,
            fixed_overrides=fixed_overrides,
            supported_bits=oq._VALID_QUANT_BITS,
        )
        for bb_path in bb_shapes:
            assert plan.boost_map.get(bb_path) == bb_plan.boost_map.get(bb_path)


@profile_settings(ci_max_examples=15, deadline=None)
@given(oq_level=st.sampled_from([2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8]))
def test_prop_oq_budget_quant_plan_rejects_unsupported_base_bits(
    oq_level,
) -> None:
    """_build_quant_plan raises ValueError whenever base_bits is excluded from supported_bits."""
    base_bits = oq._base_bits_for_level(oq_level)
    unsupported = tuple(b for b in oq._VALID_QUANT_BITS if b != base_bits)
    shapes = {"model.layers.0.self_attn.q_proj": (128, 256)}
    with pytest.raises(ValueError, match="not supported"):
        oq._build_quant_plan(
            shapes,
            {"model_type": "llama", "num_hidden_layers": 1},
            oq_level,
            supported_bits=unsupported,
        )


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    specs=st.lists(
        st.tuples(
            st.sampled_from((2, 3, 4, 5, 6, 8)),
            st.sampled_from((64, 128)),
        ),
        min_size=4,
        max_size=4,
    ),
    fixed_flags=st.lists(st.booleans(), min_size=4, max_size=4),
)
def test_prop_oq_budget_unify_shared_bits_invariants(
    specs: list[tuple[int, int]],
    fixed_flags: list[bool],
) -> None:
    """_unify_shared_bits unifies non-fixed fused members to widest (bits, -group_size), conserves added_bits, and is idempotent."""
    projs = ("q_proj", "k_proj", "v_proj", "gate_proj")
    named_shapes = {f"model.layers.0.self_attn.{p}": (128, 256) for p in projs}
    config = {"model_type": "muse_spark"}
    base = {"bits": 2, "group_size": 128, "mode": "affine"}
    boost_map: dict[str, dict] = {}
    fixed_overrides: dict[str, dict] = {}
    for p, (bits, gs), is_fixed in zip(projs, specs, fixed_flags):
        full_path = f"model.layers.0.self_attn.{p}"
        spec = {"bits": bits, "group_size": gs, "mode": "affine"}
        if is_fixed:
            fixed_overrides[full_path] = spec
        else:
            boost_map[full_path] = spec

    def total_bits() -> int:
        total = 0
        for path, shape in named_shapes.items():
            eff = fixed_overrides.get(path) or {**base, **boost_map.get(path, {})}
            total += 8 * oq._tensor_quantized_bytes(
                shape, eff["bits"], eff["group_size"], eff["mode"]
            )
        return total

    before = total_bits()
    added = oq._unify_shared_bits(
        named_shapes, config, boost_map, fixed_overrides, base
    )
    after = total_bits()
    assert added == after - before

    non_fixed = [
        f"model.layers.0.self_attn.{p}"
        for p, is_fixed in zip(projs, fixed_flags)
        if not is_fixed
    ]
    if non_fixed:
        eff_specs = [{**base, **boost_map.get(p, {})} for p in non_fixed]
        assert all(s == eff_specs[0] for s in eff_specs)
    for fixed_path in fixed_overrides:
        assert fixed_path not in boost_map

    snap = {k: dict(v) for k, v in boost_map.items()}
    assert (
        oq._unify_shared_bits(named_shapes, config, boost_map, fixed_overrides, base)
        == 0
    )
    assert boost_map == snap


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    oq_level=st.sampled_from([2, 2.5, 2.7, 3, 3.5, 4]),
    base_bits=st.sampled_from([2, 3, 4]),
    score0=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    score1=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    target_slack=st.floats(
        min_value=-0.1, max_value=1.2, allow_nan=False, allow_infinity=False
    ),
    cap_slack=st.floats(
        min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False
    ),
    fix_down0=st.booleans(),
)
def test_prop_oq_budget_routed_layer_boosts_invariants(
    oq_level: float,
    base_bits: int,
    score0: float,
    score1: float,
    target_slack: float,
    cap_slack: float,
    fix_down0: bool,
) -> None:
    """_apply_routed_layer_boosts conserves bits, respects gating/hard_cap/fixed_overrides, and only boosts to 3-bit."""
    named_shapes: dict[str, tuple[int, ...]] = {
        "model.layers.0.mlp.switch_mlp.down_proj": (2, 64, 128),
        "model.layers.0.mlp.switch_mlp.gate_proj": (2, 64, 128),
        "model.layers.0.mlp.switch_mlp.up_proj": (2, 64, 128),
        "model.layers.1.mlp.switch_mlp.down_proj": (2, 64, 128),
        "model.layers.1.mlp.switch_mlp.gate_proj": (2, 64, 128),
        "model.layers.1.mlp.switch_mlp.up_proj": (2, 64, 128),
    }
    config = {
        "model_type": "mixtral",
        "_oq_sensitivity_map": {"0": score0, "1": score1},
    }
    fixed_overrides: dict[str, dict] = {}
    if fix_down0:
        fixed_overrides["model.layers.0.mlp.switch_mlp.down_proj"] = {
            "bits": base_bits,
            "group_size": 64,
            "mode": "affine",
        }
    total_params = sum(math.prod(s) for s in named_shapes.values())
    init_bpw = oq._estimate_effective_bpw(
        named_shapes, base_bits, 64, "affine", overrides=fixed_overrides
    )
    init_bits = init_bpw * total_params
    target_bpw = init_bpw + target_slack
    hard_cap_bpw = init_bpw + cap_slack
    boost_map: dict[str, dict] = {}

    out_bits, out_bpw = oq._apply_routed_layer_boosts(
        named_shapes,
        config,
        oq_level,
        boost_map,
        fixed_overrides,
        base_bits,
        64,
        "affine",
        init_bits,
        total_params,
        init_bpw,
        target_bpw,
        hard_cap_bpw,
    )

    if oq_level not in oq._ROUTED_LAYER_BOOST_LEVELS or base_bits >= 3:
        assert boost_map == {}
        assert out_bits == init_bits
        assert out_bpw == init_bpw
        return

    for fixed_path in fixed_overrides:
        assert fixed_path not in boost_map
    for spec in boost_map.values():
        assert spec["bits"] == 3
    assert out_bpw <= hard_cap_bpw + 1e-12
    expected_bpw = oq._estimate_effective_bpw(
        named_shapes,
        base_bits,
        64,
        "affine",
        overrides={**fixed_overrides, **boost_map},
    )
    assert math.isclose(out_bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        out_bits, expected_bpw * total_params, rel_tol=1e-9, abs_tol=1e-5
    )


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    oq_level=st.sampled_from([2, 2.5, 3, 4, 5, 6]),
    fix_head=st.booleans(),
    extra_cap=st.floats(
        min_value=0.2, max_value=2.0, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_oq_budget_plan_mtp_head_invariants(
    oq_level,
    fix_head: bool,
    extra_cap: float,
) -> None:
    """_plan_mtp_head never mutates backbone boost_map entries and conserves combined effective_bpw."""
    base_bits = oq._base_bits_for_level(oq_level)
    base_gs = oq._gs_for_mode(base_bits, oq._OQ_DEFAULT_GROUP_SIZE)
    base_mode = oq._mode_for_bits(base_bits)
    backbone_shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens": (128, 256),
        "model.layers.0.self_attn.q_proj": (128, 256),
        "model.layers.0.mlp.down_proj": (128, 256),
        "lm_head": (128, 256),
    }
    head_shapes: dict[str, tuple[int, ...]] = {
        "mtp.layers.0.self_attn.q_proj": (128, 256),
        "mtp.layers.0.mlp.down_proj": (128, 256),
    }
    config = {"model_type": "deepseek_v3", "num_hidden_layers": 1}
    fixed_overrides: dict[str, dict] = {}
    if fix_head:
        fixed_overrides["mtp.layers.0.mlp.down_proj"] = {
            "bits": base_bits,
            "group_size": base_gs,
            "mode": base_mode,
        }
    bb_plan = oq._build_quant_plan(
        backbone_shapes,
        config,
        oq_level,
        target_bpw=float(base_bits) + 0.5,
        hard_cap_bpw=float(base_bits) + 0.5 + extra_cap,
        fixed_overrides=fixed_overrides,
        supported_bits=oq._VALID_QUANT_BITS,
    )
    bb_snap = {k: dict(v) for k, v in bb_plan.boost_map.items()}
    mtp_plan = oq._plan_mtp_head(
        bb_plan,
        backbone_shapes,
        head_shapes,
        config,
        oq_level,
        fixed_overrides,
        oq._VALID_QUANT_BITS,
    )

    assert bb_plan.boost_map == bb_snap
    for bb_path in backbone_shapes:
        assert mtp_plan.boost_map.get(bb_path) == bb_snap.get(bb_path)
    for fixed_path in fixed_overrides:
        assert fixed_path not in mtp_plan.boost_map

    combined_shapes = {**backbone_shapes, **head_shapes}
    expected_bpw = oq._estimate_effective_bpw(
        combined_shapes,
        base_bits,
        base_gs,
        base_mode,
        overrides={**fixed_overrides, **mtp_plan.boost_map},
    )
    assert math.isclose(
        mtp_plan.effective_bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9
    )


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    dense_s0=st.floats(
        min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    dense_s1=st.floats(
        min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    routed_s0=st.floats(
        min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    routed_s1=st.floats(
        min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    base_bits=st.sampled_from([3, 4]),
    group_size=st.sampled_from([None, 128]),
)
def test_prop_oqh_reinvest_sensitivity_monotonicity_and_budget_conservation(
    dense_s0: float,
    dense_s1: float,
    routed_s0: float,
    routed_s1: float,
    base_bits: int,
    group_size: int | None,
) -> None:
    """oQh targets.reinvest conserves affine byte budget, couples gate/up, and respects routed_scores."""
    shapes: dict[str, tuple[int, ...]] = {
        "model.layers.0.self_attn.q_proj": (256, 256),
        "model.layers.1.self_attn.q_proj": (256, 256),
        "model.layers.0.mlp.gate_proj": (512, 256),
        "model.layers.0.mlp.up_proj": (512, 256),
        "model.layers.1.mlp.gate_proj": (512, 256),
        "model.layers.1.mlp.up_proj": (512, 256),
        "model.layers.0.mlp.switch_mlp.down_proj": (4, 256, 256),
        "model.layers.1.mlp.switch_mlp.down_proj": (4, 256, 256),
    }
    planned = {
        p: {"bits": base_bits, "group_size": 64, "mode": "affine"} for p in shapes
    }
    layer_scores = {"0": dense_s0, "1": dense_s1}
    routed_scores = {"0": routed_s0, "1": routed_s1}

    plan = oqh_targets.reinvest(
        shapes,
        planned,
        layer_scores,
        group_size=group_size,
        routed_scores=routed_scores,
    )

    affine_budget = sum(oqh_targets._affine_bytes(shapes[p], planned[p]) for p in plan)
    used_bytes = sum(oqh_targets.price(shapes[p], plan[p], group_size) for p in plan)
    assert used_bytes <= affine_budget
    assert all(plan[p] >= base_bits for p in plan)
    for layer_idx in (0, 1):
        assert (
            plan[f"model.layers.{layer_idx}.mlp.gate_proj"]
            == plan[f"model.layers.{layer_idx}.mlp.up_proj"]
        )

    if routed_s0 > routed_s1:
        assert (
            plan["model.layers.0.mlp.switch_mlp.down_proj"]
            >= plan["model.layers.1.mlp.switch_mlp.down_proj"]
        )
    elif routed_s1 > routed_s0:
        assert (
            plan["model.layers.1.mlp.switch_mlp.down_proj"]
            >= plan["model.layers.0.mlp.switch_mlp.down_proj"]
        )

    if dense_s0 > dense_s1:
        assert (
            plan["model.layers.0.self_attn.q_proj"]
            >= plan["model.layers.1.self_attn.q_proj"]
        )
    elif dense_s1 > dense_s0:
        assert (
            plan["model.layers.1.self_attn.q_proj"]
            >= plan["model.layers.0.self_attn.q_proj"]
        )


@profile_settings(ci_max_examples=25, deadline=None)
@given(
    dense_scores=st.lists(
        st.floats(
            min_value=0.01, max_value=50.0, allow_nan=False, allow_infinity=False
        ),
        min_size=4,
        max_size=4,
    ),
    routed_scores=st.lists(
        st.floats(
            min_value=0.01, max_value=50.0, allow_nan=False, allow_infinity=False
        ),
        min_size=4,
        max_size=4,
    ),
    target_bump=st.floats(
        min_value=0.1, max_value=0.8, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_oq_routed_layer_boost_tiebreak_and_budget(
    dense_scores: list[float],
    routed_scores: list[float],
    target_bump: float,
) -> None:
    """_apply_routed_layer_boosts ranks routed layers by _oq_routed_sensitivity_map and stays within hard_cap_bpw."""
    named_shapes = {
        f"model.layers.{i}.mlp.switch_mlp.down_proj": (4, 128, 256) for i in range(4)
    }
    config = {
        "_oq_sensitivity_map": {str(i): dense_scores[i] for i in range(4)},
        "_oq_routed_sensitivity_map": {str(i): routed_scores[i] for i in range(4)},
    }
    base_bits = 2
    base_gs = 64
    base_mode = "affine"
    total_params = sum(math.prod(s) for s in named_shapes.values())
    current_bpw = oq._estimate_effective_bpw(
        named_shapes, base_bits, base_gs, base_mode
    )
    hard_cap_bpw = current_bpw + target_bump
    boost_map: dict[str, dict] = {}
    out_bits, out_bpw = oq._apply_routed_layer_boosts(
        named_shapes,
        config,
        2.5,
        boost_map,
        {},
        base_bits,
        base_gs,
        base_mode,
        current_bpw * total_params,
        total_params,
        current_bpw,
        hard_cap_bpw,
        hard_cap_bpw,
    )
    assert out_bpw <= hard_cap_bpw + 1e-12
    assert math.isclose(out_bits, out_bpw * total_params, rel_tol=1e-9, abs_tol=1e-5)

    boosted = [
        i for i in range(4) if f"model.layers.{i}.mlp.switch_mlp.down_proj" in boost_map
    ]
    unboosted = [
        i
        for i in range(4)
        if f"model.layers.{i}.mlp.switch_mlp.down_proj" not in boost_map
    ]
    if boosted and unboosted:
        min_boosted = min(routed_scores[i] for i in boosted)
        max_unboosted = max(routed_scores[i] for i in unboosted)
        assert min_boosted >= max_unboosted - 1e-12


@profile_settings(ci_max_examples=10, deadline=None)
@given(
    dense_s0=st.floats(
        min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    dense_s1=st.floats(
        min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    routed_s0=st.floats(
        min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    routed_s1=st.floats(
        min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_sym_block_sensitivity_monotonicity_and_default_yaqa(
    dense_s0: float,
    dense_s1: float,
    routed_s0: float,
    routed_s1: float,
) -> None:
    """plan_sym_bits_by_sensitivity preserves YAQA default and allocates monotonically with layer/routed scores."""
    w_dense = mx.random.normal((128, 256), key=mx.random.key(3)).astype(mx.float16)
    w_routed = mx.random.normal((2, 128, 256), key=mx.random.key(5)).astype(mx.float16)
    packed_experts = [
        pack_sym_weights(w_routed[e], bits=6, hadamard=False) for e in range(2)
    ]
    sw_w = mx.stack([p for p, _ in packed_experts], axis=0)
    sw_s = mx.stack([s for _, s in packed_experts], axis=0)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.self_attn.q_proj.weight = w_dense
            self.mlp = nn.Module()
            self.mlp.switch_mlp = nn.Module()
            sw = SymSwitchLinear(256, 128, 2, bits=6, hadamard=False)
            sw.weight = sw_w
            sw.scales = sw_s
            self.mlp.switch_mlp.down_proj = sw

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = [_Layer(), _Layer()]

    model = _Model()
    eye = mx.eye(256, dtype=mx.float32)
    hessians = {
        "model.layers.0.self_attn.q_proj": eye,
        "model.layers.1.self_attn.q_proj": eye,
        "model.layers.0.mlp.switch_mlp.down_proj": eye,
        "model.layers.1.mlp.switch_mlp.down_proj": eye,
    }

    default_plan = plan_sym_bits_by_sensitivity(model, hessians, 5.0, hadamard=False)
    none_plan = plan_sym_bits_by_sensitivity(
        model,
        hessians,
        5.0,
        hadamard=False,
        layer_scores=None,
        routed_scores=None,
    )
    assert default_plan == none_plan

    scored = plan_sym_bits_by_sensitivity(
        model,
        hessians,
        5.0,
        hadamard=False,
        layer_scores={"0": dense_s0, "1": dense_s1},
        routed_scores={"0": routed_s0, "1": routed_s1},
    )
    if dense_s0 > dense_s1 * 1.05:
        assert (
            scored["model.layers.0.self_attn.q_proj"]
            >= scored["model.layers.1.self_attn.q_proj"]
        )
    elif dense_s1 > dense_s0 * 1.05:
        assert (
            scored["model.layers.1.self_attn.q_proj"]
            >= scored["model.layers.0.self_attn.q_proj"]
        )
    if routed_s0 > routed_s1 * 1.05:
        assert (
            scored["model.layers.0.mlp.switch_mlp.down_proj"]
            >= scored["model.layers.1.mlp.switch_mlp.down_proj"]
        )
    elif routed_s1 > routed_s0 * 1.05:
        assert (
            scored["model.layers.1.mlp.switch_mlp.down_proj"]
            >= scored["model.layers.0.mlp.switch_mlp.down_proj"]
        )


@profile_settings(ci_max_examples=20)
@given(
    n_layers=st.integers(min_value=1, max_value=4),
    non_layer_name=st.sampled_from(["lm_head", "model.embed_tokens", "model.norm"]),
    shared_shard=st.booleans(),
)
def test_oq_refine_writer_non_layer_flush_and_no_read_cache_retention(
    n_layers: int,
    non_layer_name: str,
    shared_shard: bool,
) -> None:
    """_OQRefineWriter ignores non-layer tensors for layer flush scheduling and never caches read shards."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_refine_writer_"))
    try:
        shard_a = "model-00001-of-00002.safetensors"
        shard_b = shard_a if shared_shard else "model-00002-of-00002.safetensors"
        weight_map: dict[str, str] = {}
        tensors_a: dict[str, mx.array] = {}
        tensors_b: dict[str, mx.array] = {}
        for idx in range(n_layers):
            base = f"model.layers.{idx}.self_attn.q_proj"
            w = mx.zeros((4, 32), dtype=mx.float16)
            pw, sc, bi = mx.quantize(w, group_size=32, bits=4)
            for suffix, arr in (("weight", pw), ("scales", sc), ("biases", bi)):
                key = f"{base}.{suffix}"
                weight_map[key] = shard_a
                tensors_a[key] = arr
        w_nl = mx.zeros((4, 32), dtype=mx.float16)
        pw_nl, sc_nl, bi_nl = mx.quantize(w_nl, group_size=32, bits=4)
        for suffix, arr in (("weight", pw_nl), ("scales", sc_nl), ("biases", bi_nl)):
            key = f"{non_layer_name}.{suffix}"
            weight_map[key] = shard_b
            (tensors_a if shared_shard else tensors_b)[key] = arr
        mx.save_safetensors(str(tmp_dir / shard_a), tensors_a)
        if not shared_shard:
            mx.save_safetensors(str(tmp_dir / shard_b), tensors_b)

        writer = oq._OQRefineWriter(tmp_dir, weight_map, {"bits": 4, "group_size": 32})
        # Non-layer tensors must not inflate last_layer to sys.maxsize.
        assert writer.last_layer.get(shard_a) == n_layers - 1
        if not shared_shard:
            assert shard_b not in writer.last_layer

        # Reading must not retain shard tensors on the writer instance (#7180).
        read_parts = writer.read("model.layers.0.self_attn.q_proj")
        assert len(read_parts) == 3
        assert not hasattr(writer, "_read_tensors")

        # Flushing last layer flushes shard_a; writing non-layer tensor is flushed by finish().
        writer.write("model.layers.0.self_attn.q_proj", read_parts[0])
        writer.layer_done(n_layers - 1)
        assert shard_a not in writer.pending
        writer.write(non_layer_name, pw_nl)
        assert shard_b in writer.pending
        writer.finish()
        assert writer.pending == {}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=20)
@given(
    attr_val=st.integers(min_value=1, max_value=100),
    n_calls=st.integers(min_value=1, max_value=4),
)
def test_oq_sensitivity_recorded_preserves_metadata_and_records_calls(
    attr_val: int,
    n_calls: int,
) -> None:
    """oq_sensitivity._recorded preserves wrapped __call__ metadata via functools.wraps (#6886)."""
    from omlx import oq_sensitivity

    class _DummyBlock:
        def __call__(self, x):
            return x + attr_val

    _DummyBlock.__call__._omlx_mtp_marker = attr_val  # type: ignore[attr-defined]
    blk = _DummyBlock()
    targets = {0: (blk, "layer0")}
    calls: dict[int, list] = {}
    with oq_sensitivity._recorded(targets, calls, eps={}) as rec:
        assert getattr(_DummyBlock.__call__, "__wrapped__", None) is not None
        assert getattr(_DummyBlock.__call__, "_omlx_mtp_marker", None) == attr_val
        for i in range(n_calls):
            out = blk(mx.array([float(i)]))
            assert float(out.item()) == float(i + attr_val)
        assert len(calls.get(0, [])) == n_calls
        assert isinstance(rec, dict)


@profile_settings(ci_max_examples=12)
@given(
    should_fail=st.booleans(),
    cancelled=st.booleans(),
)
def test_oq_manager_run_quantization_releases_mlx_memory_on_completion(
    should_fail: bool,
    cancelled: bool,
) -> None:
    """OQManager._run_quantization releases MLX and malloc memory after success/failure, skipping only on cancel (#6842)."""
    import asyncio

    from omlx.admin.oq_manager import OQManager, QuantStatus, QuantTask

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_oq_mgr_"))
    try:
        mgr = OQManager([str(tmp_dir)])
        task = QuantTask(
            task_id="prop-task",
            model_name="prop-model",
            model_path=str(tmp_dir / "src"),
            output_name="out",
            output_path=str(tmp_dir / "out"),
            oq_level=4.0,
        )
        mgr._tasks[task.task_id] = task
        clear_calls: list[int] = []
        malloc_calls: list[int] = []

        def _fake_quantize(*_args, **_kwargs):
            if cancelled:
                raise asyncio.CancelledError()
            if should_fail:
                raise RuntimeError("boom")
            return {"output_path": task.output_path}

        async def _noop_progress(_tid: str) -> None:
            return None

        with (
            patch("omlx.oq.quantize_oq_streaming", side_effect=_fake_quantize),
            patch("omlx.admin.oq_manager.HAS_MLX", True),
            patch("omlx.admin.oq_manager.mx.synchronize", create=True),
            patch(
                "omlx.admin.oq_manager.mx.clear_cache",
                side_effect=lambda: clear_calls.append(1),
                create=True,
            ),
            patch(
                "omlx.admin.oq_manager.release_free_malloc_memory",
                side_effect=lambda: malloc_calls.append(1),
            ),
            patch.object(mgr, "_estimate_progress", side_effect=_noop_progress),
        ):
            asyncio.run(mgr._run_quantization(task.task_id))

        if cancelled:
            assert task.status is QuantStatus.CANCELLED
            assert len(clear_calls) == 1
            assert malloc_calls == []
        else:
            expected_status = (
                QuantStatus.FAILED if should_fail else QuantStatus.COMPLETED
            )
            assert task.status is expected_status
            assert len(clear_calls) == 2
            assert len(malloc_calls) == 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=20)
@given(
    low_score=st.floats(
        min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    high_score=st.floats(
        min_value=5.0, max_value=50.0, allow_nan=False, allow_infinity=False
    ),
    n_layers=st.integers(min_value=4, max_value=8),
)
def test_oq_capped_boosts_prioritize_most_sensitive_layers(
    low_score: float,
    high_score: float,
    n_layers: int,
) -> None:
    """_build_quant_plan visits highest-sensitivity layers first when boosts are cap-limited (#7013)."""
    named_shapes: dict[str, tuple[int, ...]] = {}
    layer_scores: dict[str, float] = {}
    hot_layer = n_layers - 1
    for i in range(n_layers):
        named_shapes[f"model.layers.{i}.self_attn.q_proj"] = (256, 256)
        named_shapes[f"model.layers.{i}.self_attn.k_proj"] = (256, 256)
        named_shapes[f"model.layers.{i}.self_attn.v_proj"] = (256, 256)
        named_shapes[f"model.layers.{i}.self_attn.o_proj"] = (256, 256)
        named_shapes[f"model.layers.{i}.mlp.gate_proj"] = (512, 256)
        named_shapes[f"model.layers.{i}.mlp.up_proj"] = (512, 256)
        named_shapes[f"model.layers.{i}.mlp.down_proj"] = (256, 512)
        layer_scores[str(i)] = high_score if i == hot_layer else low_score

    config = {
        "model_type": "qwen3",
        "num_hidden_layers": n_layers,
        "hidden_size": 256,
        "_oq_sensitivity_map": layer_scores,
    }
    plan = oq._build_quant_plan(named_shapes, config, 3)
    hot_bits = plan.boost_map.get(f"model.layers.{hot_layer}.self_attn.q_proj", {}).get(
        "bits", 3
    )
    cold_bits = [
        plan.boost_map.get(f"model.layers.{i}.self_attn.q_proj", {}).get("bits", 3)
        for i in range(hot_layer)
    ]
    assert hot_bits >= min(cold_bits)


@profile_settings(ci_max_examples=20)
@given(
    n_parts=st.integers(min_value=2, max_value=4),
    in_dim=st.sampled_from([8, 16]),
    n_rows=st.integers(min_value=2, max_value=6),
)
def test_oq_gram_collector_switch_rows_merge_clears_cache(
    n_parts: int,
    in_dim: int,
    n_rows: int,
) -> None:
    """_OQGramCollector._merged_switch_rows merges chunks and clears MLX cache (#6972)."""
    collector = oq._OQGramCollector()
    parts = [
        (
            mx.ones((n_rows, in_dim), dtype=mx.float16),
            np.arange(n_rows, dtype=np.int64),
            np.zeros(n_rows, dtype=np.int64),
        )
        for _ in range(n_parts)
    ]
    collector.switch_rows["layer0.switch"] = list(parts)
    clears: list[int] = []
    with (
        patch.object(oq.mx, "synchronize"),
        patch.object(oq.mx, "clear_cache", side_effect=lambda: clears.append(1)),
    ):
        merged_x, merged_row_idx, merged_exp_idx = collector._merged_rows(
            "layer0.switch"
        )
    assert merged_x.shape == (n_parts * n_rows, in_dim)
    assert merged_row_idx.shape == (n_parts * n_rows,)
    assert merged_exp_idx.shape == (n_parts * n_rows,)
    assert len(clears) == 1
    assert len(collector.switch_rows["layer0.switch"]) == 1


@profile_settings(ci_max_examples=20)
@given(
    initial_nax=st.booleans(),
    raise_inside=st.booleans(),
)
def test_oq_sensitivity_bypasses_m5_kernels_while_measuring(
    initial_nax: bool,
    raise_inside: bool,
) -> None:
    """oq_sensitivity._without_custom_kernels disables M5 NAX host check during measurement and restores it (#7074)."""
    from omlx import oq_sensitivity
    from omlx.patches import m5_gather_qmm

    with patch.object(m5_gather_qmm, "_on_nax_host", return_value=initial_nax):
        assert m5_gather_qmm._on_nax_host() is initial_nax
        try:
            with oq_sensitivity._differentiable(nn.Module()):
                assert m5_gather_qmm._on_nax_host() is False
                if raise_inside:
                    raise ValueError("probe")
        except ValueError:
            assert raise_inside
        assert m5_gather_qmm._on_nax_host() is initial_nax


@profile_settings(ci_max_examples=12)
@given(
    hidden_size=st.sampled_from([32, 64]),
    vocab_size=st.sampled_from([16, 32]),
    n_states=st.integers(min_value=1, max_value=3),
)
def test_oq_streamed_refine_refines_untied_output_head(
    hidden_size: int,
    vocab_size: int,
    n_states: int,
) -> None:
    """_refine_normed_head captures Gram statistics and refines an untied lm_head (#7179)."""
    norm = nn.RMSNorm(hidden_size)
    head = nn.Linear(hidden_size, vocab_size, bias=False)
    hidden_states = [
        mx.ones((1, 4, hidden_size), dtype=mx.float32) for _ in range(n_states)
    ]
    captured_names: list[str] = []

    def _fake_refine_captured(collector, modules, writer, stats):
        captured_names.extend(modules.keys())
        assert "lm_head" in collector.grams
        assert collector.grams["lm_head"].shape == (hidden_size, hidden_size)
        stats["refined"] = stats.get("refined", 0) + 1

    stats: dict[str, int] = {"refined": 0}
    with patch.object(oq, "_refine_captured", side_effect=_fake_refine_captured):
        oq._refine_normed_head("lm_head", norm, head, hidden_states, object(), stats)

    assert captured_names == ["lm_head"]
    assert stats["refined"] == 1


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    oq_level=st.one_of(
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
        st.sampled_from(
            [3, 3.0, 3.5, 4, 4.0, float("nan"), float("inf"), float("-inf")]
        ),
    ),
    is_ml5=st.booleans(),
    layer_idx=st.integers(min_value=0, max_value=31),
    trunk_bytes=st.lists(
        st.integers(min_value=0, max_value=10_000), min_size=0, max_size=3
    ),
    block_bytes=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=2),
            st.integers(min_value=0, max_value=10_000),
        ),
        min_size=0,
        max_size=6,
    ),
)
def test_prop_mistral_large5_oq_level_plan_override_and_calibration_bytes(
    oq_level: float,
    is_ml5: bool,
    layer_idx: int,
    trunk_bytes: list[int],
    block_bytes: list[tuple[int, int]],
) -> None:
    """Mistral Large 5 oQ check_level, plan_level, routed_up_formats, quant_override, and calibration_bytes invariants."""
    from omlx.patches.mistral_large5 import oq as ml5_oq

    config = {"model_type": ml5_oq.MODEL_TYPE if is_ml5 else "qwen3"}

    # check_level: non-finite or out-of-range levels must raise ValueError for mistral_large5.
    if is_ml5 and (not math.isfinite(oq_level) or oq_level < 3 or oq_level > 4):
        with pytest.raises(ValueError):
            ml5_oq.check_level(config, oq_level)
    else:
        ml5_oq.check_level(config, oq_level)

    # plan_level: only (mistral_large5, 3.5) maps to (3, True).
    planned, keep_routed_up = ml5_oq.plan_level(config, oq_level)
    if is_ml5 and oq_level == 3.5:
        assert planned == 3
        assert keep_routed_up is True
    else:
        if math.isnan(oq_level):
            assert math.isnan(planned)
        else:
            assert planned == oq_level
        assert keep_routed_up is False

    # routed_up_formats: matches switch_mlp.w1 and excludes switch_mlp.w2.
    w1_path = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.w1"
    w2_path = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.w2"
    formats = ml5_oq.routed_up_formats([w1_path, w2_path])
    assert formats == {w1_path: {"bits": 4, "group_size": 32, "mode": "mxfp4"}}

    # quant_override: fixed float passthrough and Q8 indexer rules scoped to mistral_large5.
    float_path = f"language_model.model.layers.{layer_idx}.self_attn.conv1d"
    wqb_path = f"language_model.model.layers.{layer_idx}.self_attn.indexer.wq_b"
    plain_path = f"language_model.model.layers.{layer_idx}.self_attn.o_proj"
    if is_ml5:
        assert ml5_oq.quant_override(float_path, config) is False
        assert ml5_oq.quant_override(wqb_path, config) == dict(oq._GLM_INDEXER_Q8)
        assert ml5_oq.quant_override(plain_path, config) is None
    else:
        assert ml5_oq.quant_override(float_path, config) is None
        assert ml5_oq.quant_override(wqb_path, config) is None
        assert ml5_oq.quant_override(plain_path, config) is None

    # calibration_bytes: empty per_block returns trunk, and MTP/lm_head keys never
    # count toward trunk; tok_embeddings is peak-resident alongside the largest block.
    top_keys = ("tok_embeddings.weight", "norm.weight", "output.weight")
    entries: dict[str, tuple] = {}
    offset = 0
    expected_trunk = 0
    embed_bytes = 0
    for key, size in zip(top_keys, trunk_bytes):
        entries[key] = ("f", "BF16", offset, offset + size, (1,), None)
        offset += size
        if key == "tok_embeddings.weight":
            embed_bytes = size
        elif key != "output.weight":
            expected_trunk += size
    entries["mtp_norm.weight"] = ("f", "BF16", offset, offset + 512, (1,), None)
    offset += 512

    # Pattern "M-M*E" has 3 sublayers: sublayers 0, 1 -> block 0; sublayer 2 -> block 1.
    per_block_expected: dict[int, int] = {}
    for idx_i, (sublayer, size) in enumerate(block_bytes):
        key = f"layers.{sublayer}.attention.wq_{idx_i}.weight"
        entries[key] = ("f", "BF16", offset, offset + size, (1,), None)
        offset += size
        block_id = 0 if sublayer < 2 else 1
        per_block_expected[block_id] = per_block_expected.get(block_id, 0) + size

    cal_cfg = {"text_config": {"hybrid_layer_pattern": "M-M*E"}}
    got_bytes = ml5_oq.calibration_bytes(SimpleNamespace(_index=entries), cal_cfg)
    max_block = max(per_block_expected.values(), default=0)
    expected_bytes = expected_trunk + max((embed_bytes, max_block), default=0)
    assert got_bytes == expected_bytes
    assert got_bytes >= expected_trunk >= 0


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    n_layers=st.integers(min_value=0, max_value=4),
    seq_len=st.integers(min_value=1, max_value=6),
    values=st.lists(
        st.floats(
            min_value=0.0,
            max_value=1e4,
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ),
        min_size=24,
        max_size=24,
    ),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    inject_bad=st.booleans(),
)
def test_prop_oq_sensitivity_fisher_normalization_and_empty_inputs(
    n_layers: int,
    seq_len: int,
    values: list[float],
    bad_val: float,
    inject_bad: bool,
) -> None:
    """_add_normalized and streamed_layer_fisher preserve finite math, isolate NaN/Inf, and guard empty inputs."""
    from omlx.oq_sensitivity import _add_normalized, streamed_layer_fisher

    # streamed_layer_fisher with empty inputs always returns {} without raising IndexError.
    assert streamed_layer_fisher([], iter(()), lambda: nn.Linear(4, 4), iter(())) == {}

    scores: dict[str, dict[int, float]] = {"dense": {i: 0.0 for i in range(n_layers)}}
    if n_layers == 0:
        _add_normalized(scores, {"dense": {}})
        assert scores == {"dense": {}}
        return

    by_layer: dict[int, mx.array] = {}
    clean_rows: list[list[float]] = []
    for layer in range(n_layers):
        row = list(values[layer * seq_len : (layer + 1) * seq_len])
        if inject_bad and layer == 0:
            bad_row = list(row)
            bad_row[0] = bad_val
            by_layer[layer] = mx.array([bad_row], dtype=mx.float32)
            row[0] = 0.0
        else:
            by_layer[layer] = mx.array([row], dtype=mx.float32)
        clean_rows.append(row)

    _add_normalized(scores, {"dense": by_layer})

    # Reference computation on sanitized finite values.
    stacked_ref = mx.array([[r] for r in clean_rows], dtype=mx.float32)
    total_ref = mx.sqrt(mx.maximum(stacked_ref.sum(axis=0), 1e-30))
    expected = (stacked_ref / total_ref).sum(axis=(1, 2)).tolist()
    assert isinstance(expected, list)

    for layer in range(n_layers):
        val = scores["dense"][layer]
        assert math.isfinite(val)
        assert val >= 0.0
        assert math.isclose(val, float(expected[layer]), rel_tol=1e-5, abs_tol=1e-6)


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=4),
    n_groups=st.integers(min_value=1, max_value=3),
    scale_dtype=st.sampled_from([mx.float32, mx.float16, mx.bfloat16]),
    use_weights=st.booleans(),
    refit_iters=st.integers(min_value=0, max_value=2),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_prop_search_wls_scales_monotonic_and_finite_guard(
    n_rows: int,
    n_groups: int,
    scale_dtype: mx.Dtype,
    use_weights: bool,
    refit_iters: int,
    seed: int,
) -> None:
    """_search_wls_scales never degrades init_scales and ignores non-finite candidates."""
    rng = np.random.default_rng(seed)
    blk = 16
    q_true = rng.integers(-7, 8, size=(n_rows, n_groups, blk)).astype(np.float32)
    s_true = rng.uniform(0.05, 2.0, size=(n_rows, n_groups)).astype(np.float32)
    wf = mx.array(q_true * s_true[..., None], dtype=mx.float32)
    init_s = mx.array(s_true, dtype=mx.float32)
    chan_w = (
        mx.array(rng.uniform(0.1, 2.0, size=(1, n_groups, blk)).astype(np.float32))
        if use_weights
        else None
    )

    def _qfn(x: mx.array) -> mx.array:
        return mx.clip(mx.round(x), -7.0, 7.0)

    def _score_np(s_arr: mx.array) -> np.ndarray:
        inv = mx.where(s_arr > 0, 1.0 / mx.maximum(s_arr, 1e-30), 0.0)
        q_c = _qfn(wf * inv[..., None])
        sq = (wf - q_c * s_arr[..., None]) ** 2
        res = (
            mx.sum(sq * chan_w, axis=-1) if chan_w is not None else mx.mean(sq, axis=-1)
        )
        mx.eval(res)
        return np.asarray(res, dtype=np.float32)

    candidates = [init_s * float(mult) for mult in rng.uniform(0.25, 3.0, size=3)]
    candidates.append(mx.full(init_s.shape, float("nan"), dtype=mx.float32))
    candidates.append(mx.full(init_s.shape, float("inf"), dtype=mx.float32))

    out_s = sym_block_int._search_wls_scales(
        wf,
        init_s,
        candidates,
        scale_dtype,
        _qfn,
        chan_weights=chan_w,
        refit_iters=refit_iters,
    )
    mx.eval(out_s)
    assert out_s.shape == init_s.shape
    assert bool(mx.all(mx.isfinite(out_s)).item())

    cast_init = sym_block_int._cast_sym_scale(init_s, scale_dtype)
    err_init = _score_np(cast_init)
    err_out = _score_np(out_s)
    assert np.all(np.isfinite(err_out))
    assert np.all(err_out <= err_init + 1e-5)


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    bits=st.sampled_from(sorted(SYM_NONUNIFORM_BITS)),
    frac_shift=st.floats(
        min_value=0.51, max_value=0.99, allow_nan=False, allow_infinity=False
    ),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_prop_gpu_cd_lut_rounding_parity_and_monotonic_rollback(
    bits: int,
    frac_shift: float,
    seed: int,
) -> None:
    """_validate_cd_sweep_step and _run_gpu_cd_refinement decode fractional LUT codes via round()."""
    rng = np.random.default_rng(seed)
    lut = _sym_lut_array(bits)
    n_lev = int(lut.shape[0])
    mx.eval(lut)

    base_idx = rng.integers(0, n_lev - 1, size=(1, 1, 128)).astype(np.int32)
    cand_f = mx.array(base_idx.astype(np.float32) + float(frac_shift), dtype=mx.float32)
    rounded_idx = mx.clip(mx.round(cand_f).astype(mx.int32), 0, n_lev - 1)
    s_full = mx.ones((1, 1, 128), dtype=mx.float32)
    w = mx.array(rng.normal(0.0, 0.5, size=(1, 1, 128)).astype(np.float32))
    err_round = s_full * lut[rounded_idx] - w
    expected_obj = float(np.asarray(mx.sum(err_round * err_round)).item())

    # Validation objective with H = I must match the rounded-index commit objective.
    accepted, _, got_obj = sym_block_int._validate_cd_sweep_step(
        cand_f,
        s_full,
        w,
        err_round,
        last=expected_obj + 1.0,
        base_scale=max(expected_obj, 1.0),
        lut=lut,
    )
    assert accepted
    assert abs(got_obj - expected_obj) <= 1e-4 * max(1.0, abs(expected_obj))

    # _run_gpu_cd_refinement must roll back a fractional sweep whose rounded LUT objective rises.
    init_codes = mx.array(base_idx.astype(np.float32), dtype=mx.float32)
    w_exact = s_full * lut[mx.array(base_idx, dtype=mx.int32)]
    cur_s = mx.ones((1, 1, 1), dtype=mx.float32)
    h_b = mx.eye(128, dtype=mx.float32)[None]

    def _worse_frac_step(c_g, s_g, r_g, h_gg, _vi, _vs):
        new_c = c_g + float(frac_shift)
        q_new = lut[mx.clip(mx.round(new_c).astype(mx.int32), 0, n_lev - 1)]
        q_old = lut[mx.clip(mx.round(c_g).astype(mx.int32), 0, n_lev - 1)]
        return (new_c, (q_new - q_old) * s_g[:, None])

    out_codes, _, _, _ = sym_block_int._run_gpu_cd_refinement(
        w_exact,
        init_codes,
        cur_s,
        h_b,
        rounds=1,
        sweeps_for_round=1,
        eval_every=1,
        group_step=_worse_frac_step,
        lut=lut,
    )
    mx.eval(out_codes)
    assert mx.allclose(out_codes, init_codes, atol=1e-6).item()


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=4),
    n_groups=st.integers(min_value=1, max_value=2),
    qmax=st.sampled_from([7.0, 31.0, 127.0]),
    sweeps=st.integers(min_value=1, max_value=2),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_prop_hessian_refine_codes_monotonic_and_nonfinite_rejection(
    n_rows: int,
    n_groups: int,
    qmax: float,
    sweeps: int,
    seed: int,
) -> None:
    """_hessian_refine_codes is monotonic on SPD Hessians and rejects -inf d_obj overflow."""
    rng = np.random.default_rng(seed)
    blk = 8
    wf = mx.array(rng.normal(0.0, 1.0, size=(n_rows, n_groups, blk)).astype(np.float32))
    scales_f = mx.array(
        rng.uniform(0.05, 0.5, size=(n_rows, n_groups)).astype(np.float32)
    )
    q_init = mx.array(
        rng.integers(-int(qmax), int(qmax) + 1, size=(n_rows, n_groups, blk)).astype(
            np.int32
        )
    )
    # Build random symmetric positive-definite block Hessians.
    a_np = rng.normal(0.0, 0.5, size=(n_groups, blk, blk)).astype(np.float32)
    h_np = (
        np.matmul(np.swapaxes(a_np, -1, -2), a_np)
        + 0.5 * np.eye(blk, dtype=np.float32)[None]
    )
    hessian = mx.array(h_np, dtype=mx.float32)

    q_out = sym_block_int._hessian_refine_codes(
        wf, scales_f, q_init, hessian, qmax=qmax, sweeps=sweeps
    )
    mx.eval(q_out)
    assert q_out.shape == q_init.shape
    assert int(np.asarray(mx.min(q_out)).item()) >= -int(qmax)
    assert int(np.asarray(mx.max(q_out)).item()) <= int(qmax)

    def _quad_obj(q_arr: mx.array) -> float:
        w_gn = wf.transpose(1, 0, 2)
        s_gn = scales_f.transpose(1, 0)[..., None]
        e_gn = w_gn - q_arr.astype(mx.float32).transpose(1, 0, 2) * s_gn
        val = mx.sum(mx.matmul(e_gn, hessian) * e_gn)
        mx.eval(val)
        return float(np.asarray(val).item())

    obj_before = _quad_obj(q_init)
    obj_after = _quad_obj(q_out)
    assert math.isfinite(obj_after)
    assert obj_after <= obj_before + 1e-3 * max(1.0, abs(obj_before))

    # Overflow case: d_obj = -inf must be rejected and preserve q_init exactly.
    wf_ovf = mx.full((1, 1, 4), 1e19, dtype=mx.float32)
    s_ovf = mx.array([[1e18]], dtype=mx.float32)
    q_ovf = mx.zeros((1, 1, 4), dtype=mx.int32)
    h_ovf = mx.eye(4, dtype=mx.float32)[None] * 1e18
    q_ovf_out = sym_block_int._hessian_refine_codes(
        wf_ovf, s_ovf, q_ovf, h_ovf, qmax=qmax, sweeps=1
    )
    mx.eval(q_ovf_out)
    assert mx.array_equal(q_ovf_out, q_ovf).item()


@given(
    explicit_eps=st.one_of(
        st.none(),
        st.floats(
            min_value=1e-7, max_value=1e-3, allow_nan=False, allow_infinity=False
        ),
    ),
    is_muse=st.booleans(),
)
def test_muse_glimmer_oqe_output_head_eps_and_weighted_chunk_invariants(
    explicit_eps: float | None,
    is_muse: bool,
) -> None:
    """Property (778f3d32): Muse Glimmer oQe output-head eps rule, signature, and weighted chunk bound."""
    model_type = "muse_glimmer" if is_muse else "qwen3_5"
    text_cfg: dict[str, object] = {}
    if explicit_eps is not None:
        text_cfg["rms_norm_eps"] = explicit_eps
    config: dict[str, object] = {"model_type": model_type, "text_config": text_cfg}

    eps = oq._stream_final_norm_eps(config)
    if explicit_eps is not None:
        assert eps == float(explicit_eps)
    else:
        assert eps == (1e-5 if is_muse else 1e-6)

    assert oq._WEIGHTED_QUANTIZE_CHUNK_ELEMS == (1 << 23)
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_muse_sig_"))
    try:
        (tmp_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        sig = oq._source_imatrix_signature(
            tmp_dir, config, num_samples=1, seq_length=16, calib_dataset="wikitext"
        )
        if is_muse:
            assert sig["layer_walk"] == "muse_glimmer_lm_head_v1"
        else:
            assert sig["layer_walk"] != "muse_glimmer_lm_head_v1"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    r0_len=st.integers(min_value=1, max_value=4),
    r1_len=st.integers(min_value=1, max_value=4),
    end0=st.integers(min_value=2, max_value=12),
    end1=st.integers(min_value=2, max_value=12),
    window=st.one_of(st.none(), st.integers(min_value=1, max_value=8)),
    hide_bit=st.integers(min_value=1, max_value=4),
)
def test_muse_glimmer_packed_rows_spans_and_hidden_bitmask_invariants(
    r0_len: int,
    r1_len: int,
    end0: int,
    end1: int,
    window: int | None,
    hide_bit: int,
) -> None:
    """Property (07aede4c / 858e033f / f16d82bd / 5b51fe5e): RowLayout spans, hidden bitmask, and query_spans bounds."""
    from omlx.patches.mlx_lm_mtp import packed_rows
    from omlx.patches.mlx_vlm_muse_glimmer_compat import norm_kernels, span_attention

    req = mx.array([0] * r0_len + [1] * r1_len, dtype=mx.int32)
    depth = mx.array(list(range(r0_len)) + list(range(r1_len)), dtype=mx.int32)
    cap = max(r0_len, r1_len)
    layout = packed_rows.RowLayout(req, depth, requests=2, cap=cap)
    layout.hidden = mx.full((layout.total,), 1 << hide_bit, dtype=mx.int32)

    spans = layout.spans((0, 1), (end0, end1), window)
    total = max(end0, end1) + cap + 2
    seen = packed_rows.RowLayout.seen(spans, total)
    mx.eval(spans, seen)

    spans_np = np.asarray(spans)
    seen_np = np.asarray(seen)
    for row_idx in range(layout.total):
        lo, hi, bank, hid = [int(v) for v in spans_np[row_idx]]
        assert bank in (0, 1)
        assert lo <= hi
        if window is not None:
            assert hi - lo <= window
        seen_row = seen_np[row_idx]
        for col in range(total):
            expected = (lo <= col < hi) and (
                ((hid >> min(max(hi - 1 - col, 0), 31)) & 1) == 0
            )
            assert bool(seen_row[col]) is expected

    # span_attention.query_spans matches [max(start, e - window), e, bank, 0]
    q_spans = span_attention.query_spans(((0, end0), (1, end1)), 1, window)
    mx.eval(q_spans)
    assert q_spans.shape == (2, 1, 4)
    q_spans_np = np.asarray(q_spans)
    assert int(q_spans_np[0, 0, 3]) == 0
    assert int(q_spans_np[1, 0, 3]) == 0
    assert norm_kernels.fits(mx.zeros((1, 16), dtype=mx.float32)) is False
