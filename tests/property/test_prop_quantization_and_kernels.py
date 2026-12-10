# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 8: Quantization & Custom Kernels (Families 8.1-8.4)."""

from __future__ import annotations

import io
import shutil
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from omlx.gguf import (
    GgufError,
    _Reader,
    file_kind,
    find_models,
    is_split_variant,
    projector_rank,
    split_file_groups,
)
from omlx.oq import (
    OQImatrixEntry,
    _TrackedTensor,
    resolve_output_name,
    universal_quant_predicate,
    validate_gemma4_assistant_pair,
)
from omlx.oqh.quantize import dequantize, quantize
from omlx import oq
from omlx.sym_block_int import (
    SymBlockLinear,
    SymSwitchLinear,
    _hessian_refine_full_gpu,
    _unpack_sym_codes,
    compute_block_hessian,
    fast,
    pack_sym_weights,
    plan_sym_bits_by_sensitivity,
)


# ---------------------------------------------------------------------------
# Family 8.1: oQ/oQh/SymBlock Quantization Plan, Sanitization & MTP Merge
# ---------------------------------------------------------------------------


@settings(max_examples=8)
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

    if bits == 4:
        gram = mx.eye(in_dim, dtype=mx.float32)[None]
        signs = mx.ones((in_dim,), dtype=mx.float32)
        q_packed, rscale, before, after = quantize(w, gram, bits=bits, signs=signs, block=128)
        assert after <= before + 1e-4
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


# ---------------------------------------------------------------------------
# Family 8.2: Custom Metal/NAX Kernels, Quantized GEMM/QMV & Row-Exact Verify
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@settings(max_examples=8)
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


@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@settings(max_examples=12)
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
)
def test_gguf_reader_roundtrip_skip_strings_and_split_discovery(
    strings: list[str],
    truncate_by: int,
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

    # Truncated buffer must raise GgufError cleanly (never raw struct.error)
    cut = max(0, len(buf) - truncate_by)
    r_bad = _Reader(io.BytesIO(bytes(buf[:cut])))
    try:
        r_bad.value(9, keep=True)
        raise AssertionError("Expected GgufError on truncated GGUF buffer")
    except GgufError:
        pass

    # Split variant + projector discovery inside tmp_path
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gguf_"))
    try:
        split_dir = tmp_dir / "Q4_K_M"
        split_dir.mkdir(parents=True)
        (split_dir / "model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
        (split_dir / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")
        (tmp_dir / "mmproj-model-f16.gguf").write_bytes(b"GGUF")
        assert file_kind("mmproj-model-f16.gguf") == "mmproj"
        assert is_split_variant("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf")
        assert not is_split_variant("model-Q4_K_M-00001-of-00002.gguf")
        models = find_models(tmp_dir)
        assert len(models) == 1
        assert len(models[0].parts) == 2
        assert len(models[0].projectors) == 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@settings(max_examples=8, deadline=None)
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
        plain_ref = mx.fast.rms_norm(x_tok, nw, 1e-6)
        qa_ref, sa_ref = fast.sym_a8_stage_a(plain_ref, hadamard=True)
        mx.eval(plain, qa, sa, plain_ref, qa_ref, sa_ref)
        assert plain.shape == plain_ref.shape
        assert qa.shape == qa_ref.shape
        assert sa.shape == sa_ref.shape
        assert float(mx.max(mx.abs(plain.astype(mx.float32) - plain_ref.astype(mx.float32))).item()) < 0.05
        assert float(mx.min(sa).item()) >= 0.0
        assert bool(mx.all(mx.isfinite(sa)).item())
        deq = qa.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa[..., None].astype(mx.float32)
        deq_ref = qa_ref.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa_ref[..., None].astype(mx.float32)
        a8_rel = float(
            (
                mx.sqrt(mx.mean((deq - deq_ref) ** 2))
                / mx.maximum(mx.sqrt(mx.mean(deq_ref ** 2)), mx.array(1e-6))
            ).item()
        )
        assert a8_rel < 0.03


@settings(max_examples=12, deadline=None)
@given(
    n=st.sampled_from([1, 16, 64]),
    k=st.sampled_from([128, 256]),
    bits=st.sampled_from([4, 6, 8]),
    use_fp16=st.booleans(),
    hadamard=st.booleans(),
    mse_clip=st.booleans(),
    scale_mag=st.sampled_from([0.0, 1e-7, 0.05, 5.0]),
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
        w = (mx.random.normal((n, k), dtype=mx.float32) * scale_mag).astype(dtype)

    packed, scales = pack_sym_weights(w, bits=bits, hadamard=hadamard, mse_clip=mse_clip)
    codes = _unpack_sym_codes(packed, bits)
    mx.eval(packed, scales, codes)

    assert packed.shape == (n, (k * bits) // 32)
    assert scales.shape == (n, k // 128)
    assert bool(mx.all(mx.isfinite(scales)).item())
    assert float(mx.min(scales).item()) >= 0.0

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    codes_np = np.array(codes)
    assert int(codes_np.min()) >= qmin
    assert int(codes_np.max()) <= qmax
    if scale_mag == 0.0:
        assert float(mx.max(scales).item()) == 0.0
        assert int(np.max(np.abs(codes_np))) == 0


@settings(max_examples=8, deadline=None)
@given(
    n=st.sampled_from([4, 8]),
    k=st.sampled_from([128, 256]),
    bits=st.sampled_from([4, 6, 8]),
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
    wf = (mx.random.normal((n, g, 128), dtype=mx.float32) * 0.2)
    x_cal = mx.random.normal((16, k), dtype=mx.float32)
    h_mat = (x_cal.T @ x_cal) / 16.0 + mx.eye(k, dtype=mx.float32) * 0.05
    H = h_mat[None]

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    amax = mx.max(mx.abs(wf), axis=-1)
    scales_f = mx.where(amax > 0, amax / float(qmax), 0.0).astype(mx.bfloat16).astype(mx.float32)
    inv = mx.where(scales_f > 0, 1.0 / mx.maximum(scales_f, 1e-30), 0.0)
    q_init = mx.clip(mx.round(wf * inv[..., None]), float(qmin), float(qmax)).astype(mx.int32)

    w2 = wf.reshape(n, k)
    e0 = w2 - q_init.reshape(n, k).astype(mx.float32) * mx.repeat(scales_f, 128, axis=-1)
    obj_before = float(mx.sum((e0 @ h_mat) * e0).item())

    if mx.default_device() == mx.gpu:
        q_out, s_out = _hessian_refine_full_gpu(
            wf, scales_f, q_init, H, bits, mx.bfloat16, rounds=2, refit_scales=refit_scales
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
                wf, scales_f, q_init, H, bits, mx.bfloat16, rounds=2, refit_scales=refit_scales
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


@settings(max_examples=12, deadline=None)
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
            self.sw = SwitchLinear(mx.random.normal((n_experts, 8, k), dtype=mx.bfloat16) * 0.2)

    mx.random.seed(seed)
    model = _PropMoE()
    model.l0.weight = mx.random.normal((8, k), dtype=mx.bfloat16) * 0.3
    model.l1.weight = mx.random.normal((16, k), dtype=mx.bfloat16) * 0.05
    H = mx.eye(k, dtype=mx.float32)[None]
    hessians = {"l0": H, "l1": H, "sw": H}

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


@settings(max_examples=20, deadline=None)
@given(
    target_bpw=st.floats(min_value=4.0, max_value=8.5, allow_nan=False, allow_infinity=False),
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


@settings(max_examples=20, deadline=None)
@given(
    target_bpw=st.floats(min_value=2.0, max_value=6.5, allow_nan=False, allow_infinity=False),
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
