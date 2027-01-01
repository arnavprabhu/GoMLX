# SPDX-License-Identifier: Apache-2.0
"""Tests for GoMLX Symmetric Block-Integer (W8S / W6S / W4S, GS=128) kernels and layers."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx import sym_block_int as sbi
from omlx.custom_kernels.quant_matmul import fast
from omlx.sym_block_int import (
    SYM_QUANT_METHOD,
    SymBlockLinear,
    SymSwitchLinear,
    _filter_strict_weights,
    compute_block_hessian,
    convert_model_to_sym_block_int,
    estimate_sym_block_int,
    install_sym_block_int_shells,
    install_sym_runtime,
    pack_sym_weights,
    quantize_checkpoint_streaming,
    release_wrapped,
    save_sym_block_int_checkpoint,
    sym_block_shared_call,
    sym_block_stacked_call,
)

pytestmark = pytest.mark.native_kernel

requires_sym_kernels = pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)


@requires_sym_kernels
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fwht_128_self_inverse_and_orthogonal(dtype):
    rng = np.random.default_rng(7)
    x = mx.array(rng.standard_normal((13, 384)).astype(np.float32), dtype)
    y = mx.array(rng.standard_normal((13, 384)).astype(np.float32), dtype)
    hx = fast.sym_fwht_128(x)
    hhx = fast.sym_fwht_128(hx)
    hy = fast.sym_fwht_128(y)
    mx.eval(x, y, hx, hhx, hy)

    max_err = float(mx.max(mx.abs(hhx.astype(mx.float32) - x.astype(mx.float32))))
    assert max_err < 0.05

    dot_orig = np.sum(np.array(x.astype(mx.float32)) * np.array(y.astype(mx.float32)), axis=-1)
    dot_rot = np.sum(np.array(hx.astype(mx.float32)) * np.array(hy.astype(mx.float32)), axis=-1)
    rel = np.max(np.abs(dot_orig - dot_rot)) / max(np.max(np.abs(dot_orig)), 1e-6)
    assert rel < 0.01


@requires_sym_kernels
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("hadamard", [False, True])
def test_sym_block_linear_decode_and_prefill_parity(bits, hadamard):
    rng = np.random.default_rng(100 + bits + int(hadamard))
    lin = nn.Linear(256, 128, bias=True)
    lin.weight = mx.array((rng.standard_normal((128, 256)) * 0.08).astype(np.float32), mx.bfloat16)
    lin.bias = mx.array((rng.standard_normal((128,)) * 0.02).astype(np.float32), mx.bfloat16)
    sym = SymBlockLinear.from_linear(lin, bits=bits, hadamard=hadamard, a8_min_tokens=64)

    wd = fast.sym_dequant(sym.weight, sym.scales, bits)
    x_dec = mx.array((rng.standard_normal((1, 4, 256)) * 0.5).astype(np.float32), mx.bfloat16)
    x_pre = mx.array((rng.standard_normal((1, 96, 256)) * 0.5).astype(np.float32), mx.bfloat16)

    y_dec = sym(x_dec)
    x_dec_rot = fast.sym_fwht_128(x_dec) if hadamard else x_dec
    ref_dec = x_dec_rot.astype(mx.float32) @ wd.astype(mx.float32).T + sym.bias.astype(mx.float32)
    mx.eval(y_dec, ref_dec)
    dec_rmse = float(
        mx.sqrt(mx.mean((y_dec.astype(mx.float32) - ref_dec) ** 2))
        / mx.sqrt(mx.mean(ref_dec ** 2))
    )
    assert dec_rmse < 0.006

    if fast.sym_int_nax_available():
        y_pre = sym(x_pre)
        x_pre_rot = fast.sym_fwht_128(x_pre) if hadamard else x_pre
        ref_pre = x_pre_rot.astype(mx.float32) @ wd.astype(mx.float32).T + sym.bias.astype(mx.float32)
        mx.eval(y_pre, ref_pre)
        pre_rmse = float(
            mx.sqrt(mx.mean((y_pre.astype(mx.float32) - ref_pre) ** 2))
            / mx.sqrt(mx.mean(ref_pre ** 2))
        )
        assert pre_rmse < 0.015


@requires_sym_kernels
def test_sym_block_shared_call_mixed_bits_matches_individual():
    rng = np.random.default_rng(31)
    l8 = nn.Linear(256, 128, bias=False)
    l4 = nn.Linear(256, 64, bias=False)
    l8.weight = mx.array((rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16)
    l4.weight = mx.array((rng.standard_normal((64, 256)) * 0.05).astype(np.float32), mx.bfloat16)

    s8 = SymBlockLinear.from_linear(l8, bits=8, hadamard=True, a8_min_tokens=64)
    s4 = SymBlockLinear.from_linear(l4, bits=4, hadamard=True, a8_min_tokens=64)

    for seq_len in (1, 128):
        x = mx.array((rng.standard_normal((1, seq_len, 256)) * 0.5).astype(np.float32), mx.bfloat16)
        g8, g4 = sym_block_shared_call(x, (s8, s4))
        r8, r4 = s8(x), s4(x)
        mx.eval(g8, g4, r8, r4)
        np.testing.assert_array_equal(np.array(g8.astype(mx.float32)), np.array(r8.astype(mx.float32)))
        np.testing.assert_array_equal(np.array(g4.astype(mx.float32)), np.array(r4.astype(mx.float32)))


@requires_sym_kernels
@pytest.mark.parametrize("bits_list", [(4, 4), (8, 4), (6, 5)])
@pytest.mark.parametrize("seq_len", [1, 32])
def test_fp16_scales_with_bf16_activations_for_shared_stacked(bits_list, seq_len):
    from omlx.sym_block_int import pack_sym_weights

    rng = np.random.default_rng(300 + bits_list[0] * 17 + bits_list[1] + seq_len)
    linears = []
    for bits, output_dims in zip(bits_list, (128, 64)):
        lin = SymBlockLinear(
            256, output_dims, bits=bits, hadamard=True, dtype=mx.float16
        )
        weight = mx.array(
            (rng.standard_normal((output_dims, 256)) * 0.05).astype(np.float32),
            mx.bfloat16,
        )
        lin.weight, lin.scales = pack_sym_weights(
            weight, bits, hadamard=True, mse_clip=True, scale_dtype=mx.float16
        )
        mx.eval(lin.weight, lin.scales)
        assert lin.scales.dtype == mx.float16
        linears.append(lin)

    x = mx.array(
        (rng.standard_normal((1, seq_len, 256)) * 0.5).astype(np.float32),
        mx.bfloat16,
    )
    individual = tuple(linear(x) for linear in linears)
    shared = sym_block_shared_call(x, tuple(linears))
    stacked = sym_block_stacked_call(x, tuple(linears))
    mx.eval(*individual, *shared)
    for expected, observed in zip(individual, shared):
        assert expected.dtype == mx.bfloat16
        assert observed.dtype == mx.bfloat16
        assert mx.array_equal(expected, observed).item()
    if bits_list[0] == bits_list[1]:
        assert stacked is not None
        cat_out, splits = stacked
        mx.eval(cat_out)
        assert cat_out.dtype == mx.bfloat16
        assert splits == [128]
        assert mx.array_equal(cat_out, mx.concatenate(individual, axis=-1)).item()
    else:
        assert stacked is None


@requires_sym_kernels
def test_convert_and_checkpoint_roundtrip(tmp_path):
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.feed_forward = nn.Module()
            self.feed_forward.w1 = nn.Linear(256, 128, bias=False)

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "tiny"}) + "\n")

    model = TinyBlock()
    mx.eval(model.parameters())
    qcfg = convert_model_to_sym_block_int(model, preset="hybrid_w6_w4", hadamard=True)
    assert qcfg["quant_method"] == SYM_QUANT_METHOD
    assert qcfg["layers"]["self_attn.q_proj"]["bits"] == 6
    assert qcfg["layers"]["feed_forward.w1"]["bits"] == 4

    save_sym_block_int_checkpoint(model, src_dir, out_dir, qcfg)
    saved_cfg = json.loads((out_dir / "config.json").read_text())
    assert saved_cfg["quantization_config"]["quant_method"] == SYM_QUANT_METHOD

    reloaded = TinyBlock()
    installed = install_sym_block_int_shells(reloaded, saved_cfg["quantization_config"])
    assert installed == 2
    weights = mx.load(str(out_dir / "model.safetensors"))
    reloaded.load_weights(list(weights.items()), strict=False)
    mx.eval(reloaded.parameters())

    x = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
    y_orig = model.feed_forward.w1(x)
    y_new = reloaded.feed_forward.w1(x)
    mx.eval(y_orig, y_new)
    np.testing.assert_array_equal(
        np.array(y_orig.astype(mx.float32)), np.array(y_new.astype(mx.float32))
    )


@requires_sym_kernels
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("hadamard", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 9])
def test_sym_qmv_tile_multi_row_parity(bits, hadamard, rows):
    rng = np.random.default_rng(200 + bits * 17 + rows + int(hadamard))
    lin = nn.Linear(256, 70, bias=False)
    lin.weight = mx.array(
        (rng.standard_normal((70, 256)) * 0.06).astype(np.float32), mx.bfloat16
    )
    sym = SymBlockLinear.from_linear(lin, bits=bits, hadamard=hadamard, a8_min_tokens=64)
    wd = fast.sym_dequant(sym.weight, sym.scales, bits)
    x = mx.array((rng.standard_normal((1, rows, 256)) * 0.4).astype(np.float32), mx.bfloat16)

    got = fast.sym_qmv(x, sym.weight, sym.scales, bits, hadamard=hadamard)
    x_rot = fast.sym_fwht_128(x) if hadamard else x
    ref = x_rot.astype(mx.float32) @ wd.astype(mx.float32).T
    mx.eval(got, ref)
    rmse = float(
        mx.sqrt(mx.mean((got.astype(mx.float32) - ref) ** 2))
        / mx.sqrt(mx.mean(ref ** 2))
    )
    assert rmse < 0.008


@requires_sym_kernels
def test_sym_block_stacked_call_matches_individual():
    rng = np.random.default_rng(77)
    l0 = nn.Linear(256, 128, bias=False)
    l1 = nn.Linear(256, 64, bias=False)
    l0.weight = mx.array((rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16)
    l1.weight = mx.array((rng.standard_normal((64, 256)) * 0.05).astype(np.float32), mx.bfloat16)

    s0 = SymBlockLinear.from_linear(l0, bits=8, hadamard=True, a8_min_tokens=16)
    s1 = SymBlockLinear.from_linear(l1, bits=8, hadamard=True, a8_min_tokens=16)

    for seq_len in (1, 4, 32):
        x = mx.array((rng.standard_normal((1, seq_len, 256)) * 0.5).astype(np.float32), mx.bfloat16)
        r0, r1 = s0(x), s1(x)
        g0, g1 = sym_block_shared_call(x, (s0, s1))
        stacked = sym_block_stacked_call(x, (s0, s1))
        assert stacked is not None
        cat_out, splits = stacked
        mx.eval(r0, r1, g0, g1, cat_out)
        assert splits == [128]
        np.testing.assert_array_equal(np.array(g0.astype(mx.float32)), np.array(r0.astype(mx.float32)))
        np.testing.assert_array_equal(np.array(g1.astype(mx.float32)), np.array(r1.astype(mx.float32)))
        np.testing.assert_array_equal(
            np.array(cat_out.astype(mx.float32)),
            np.concatenate([np.array(r0.astype(mx.float32)), np.array(r1.astype(mx.float32))], axis=-1),
        )


@requires_sym_kernels
def test_dense_preset_preserves_mlx_quantization_and_skips_switch_mlp(tmp_path):
    class TinyMoe(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.QuantizedLinear(
                256, 128, bias=False, group_size=64, bits=8
            )
            self.switch_mlp = nn.Module()
            self.switch_mlp.gate_proj = nn.QuantizedLinear(
                256, 128, bias=False, group_size=64, bits=4
            )
            self.lm_head = nn.QuantizedLinear(
                256, 128, bias=False, group_size=64, bits=6
            )

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    orig_mlx_q = {"bits": 4, "group_size": 64, "mode": "affine"}
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_moe", "quantization": orig_mlx_q}) + "\n"
    )

    model = TinyMoe()
    mx.eval(model.parameters())
    qcfg = convert_model_to_sym_block_int(model, preset="dense_w8s", hadamard=True)
    assert set(qcfg["layers"].keys()) == {"self_attn.q_proj"}
    assert qcfg["layers"]["self_attn.q_proj"]["bits"] == 8
    assert isinstance(model.switch_mlp.gate_proj, nn.QuantizedLinear)
    assert isinstance(model.lm_head, nn.QuantizedLinear)

    save_sym_block_int_checkpoint(model, src_dir, out_dir, qcfg)
    saved_cfg = json.loads((out_dir / "config.json").read_text())
    assert saved_cfg["quantization_config"]["quant_method"] == SYM_QUANT_METHOD
    assert saved_cfg["quantization"] == orig_mlx_q


@requires_sym_kernels
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("hadamard", [False, True])
def test_sym_switch_linear_matches_reference(bits, hadamard):
    from mlx_lm.models.switch_layers import SwitchLinear

    rng = np.random.default_rng(100 + bits + int(hadamard))
    E, N, K = 4, 128, 256
    sl = SwitchLinear(K, N, E, bias=True)
    sl.weight = mx.array((rng.standard_normal((E, N, K)) * 0.05).astype(np.float32), mx.bfloat16)
    sl.bias = mx.array((rng.standard_normal((E, N)) * 0.02).astype(np.float32), mx.bfloat16)

    sw = SymSwitchLinear.from_switch_linear(sl, bits=bits, hadamard=hadamard, mse_clip=True)
    assert sw.weight.shape == (E, N, (K * bits) // 32)
    assert sw.scales.shape == (E, N, K // 128)

    # Unsorted MoE decode shape: x [B, 1, 1, K], indices [B, top_k]
    x = mx.array((rng.standard_normal((3, 1, 1, K)) * 0.5).astype(np.float32), mx.bfloat16)
    idx = mx.array([[0, 2], [3, 1], [2, 0]], dtype=mx.uint32)
    got = sw(x, idx)
    ref = sl(x, idx)
    mx.eval(got, ref)
    assert got.shape == ref.shape == (3, 2, 1, N)
    rel_rmse = float(
        mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
        / mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2))
    )
    tol = {8: 0.015, 6: 0.04, 4: 0.14}[bits]
    assert rel_rmse < tol

    # Sorted MoE shape: x [R, 1, K], indices [R]
    x_s = mx.array((rng.standard_normal((6, 1, K)) * 0.5).astype(np.float32), mx.bfloat16)
    idx_s = mx.array([0, 0, 1, 2, 2, 3], dtype=mx.uint32)
    got_s = sw(x_s, idx_s, sorted_indices=True)
    ref_s = sl(x_s, idx_s, sorted_indices=True)
    mx.eval(got_s, ref_s)
    assert got_s.shape == ref_s.shape == (6, 1, N)


@requires_sym_kernels
def test_sym_rmsnorm_fwht_128_and_producer_fusion():
    rng = np.random.default_rng(202)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.self_attn.k_proj = nn.Linear(256, 128, bias=False)
            self.self_attn.q_proj.weight = mx.array(
                (rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16
            )
            self.self_attn.k_proj.weight = mx.array(
                (rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16
            )

        def __call__(self, x):
            h = self.input_layernorm(x)
            return self.self_attn.q_proj(h), self.self_attn.k_proj(h)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TinyBlock()]

        def __call__(self, x):
            return self.layers[0](x)

    model = TinyModel()
    convert_model_to_sym_block_int(model, preset="w6s", hadamard=True)
    x = mx.array((rng.standard_normal((1, 4, 256)) * 0.5).astype(np.float32), mx.bfloat16)
    q_unfused, k_unfused = model(x)
    mx.eval(q_unfused, k_unfused)

    fused_count = install_sym_runtime(model)
    assert fused_count == 1
    q_fused, k_fused = model(x)
    mx.eval(q_fused, k_fused)
    np.testing.assert_allclose(
        np.array(q_fused.astype(mx.float32)),
        np.array(q_unfused.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        np.array(k_fused.astype(mx.float32)),
        np.array(k_unfused.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )

    # Wrapping a downstream projection (like LoRA) releases producer norm fusion cleanly.
    model.layers[0].self_attn.q_proj = nn.Linear(256, 128, bias=False)
    assert len(release_wrapped(model)) == 1
    assert type(model.layers[0].input_layernorm) is nn.RMSNorm


@requires_sym_kernels
@pytest.mark.parametrize("bits", [4, 6])
def test_sym_imatrix_and_hessian_refinement_reduces_output_error(bits):
    rng = np.random.default_rng(303 + bits)
    N, K = 128, 256
    # Correlated calibration activations with strong channel anisotropy.
    basis = rng.standard_normal((K, 32)).astype(np.float32)
    z = rng.standard_normal((128, 32)).astype(np.float32)
    x_cal = mx.array((z @ basis.T).astype(np.float32), mx.bfloat16)
    w = mx.array((rng.standard_normal((N, K)) * 0.08).astype(np.float32), mx.bfloat16)

    H = compute_block_hessian(x_cal, hadamard=True)
    pw_base, sc_base = pack_sym_weights(w, bits, hadamard=True, mse_clip=True)
    pw_ref, sc_ref = pack_sym_weights(w, bits, hadamard=True, mse_clip=True, hessian=H)

    dq_base = fast.sym_dequant(pw_base, sc_base, bits).astype(mx.float32)
    dq_ref = fast.sym_dequant(pw_ref, sc_ref, bits).astype(mx.float32)
    x_rot = fast.sym_fwht_128(x_cal).astype(mx.float32)
    w_rot = fast.sym_fwht_128(w).astype(mx.float32)

    y_true = x_rot @ w_rot.T
    err_base = float(mx.mean((x_rot @ dq_base.T - y_true) ** 2))
    err_ref = float(mx.mean((x_rot @ dq_ref.T - y_true) ** 2))
    assert err_ref < err_base


@requires_sym_kernels
def test_streaming_quantize_estimate_and_strict_load(tmp_path):
    from mlx_lm.models.switch_layers import SwitchLinear

    rng = np.random.default_rng(404)
    src_dir = tmp_path / "src_model"
    out_dir = tmp_path / "out_model"
    src_dir.mkdir()

    class TinyMoeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Module()]
            self.layers[0].self_attn = nn.Module()
            self.layers[0].self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.switch_mlp = nn.Module()
            self.layers[0].mlp.switch_mlp.gate_proj = SwitchLinear(256, 128, 4, bias=False)
            self.lm_head = nn.Linear(256, 128, bias=False)

    net = TinyMoeNet()
    net.layers[0].self_attn.q_proj.weight = mx.array(
        (rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16
    )
    net.layers[0].mlp.switch_mlp.gate_proj.weight = mx.array(
        (rng.standard_normal((4, 128, 256)) * 0.05).astype(np.float32), mx.bfloat16
    )
    net.lm_head.weight = mx.array(
        (rng.standard_normal((128, 256)) * 0.05).astype(np.float32), mx.bfloat16
    )
    weights = dict(tree_flatten(net.parameters()))
    mx.eval(*weights.values())
    mx.save_safetensors(str(src_dir / "model.safetensors"), weights)
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_moe", "num_hidden_layers": 1, "num_experts": 4}) + "\n"
    )

    est = estimate_sym_block_int(src_dir, preset="moe_w6_w4")
    assert est["converted_tensors"] == 2
    assert est["estimated_size_bytes"] < est["source_size_bytes"]
    assert 4.0 < est["effective_bpw"] < 12.0

    progress_events: list[tuple[str, float]] = []
    qcfg = quantize_checkpoint_streaming(
        src_dir,
        out_dir,
        preset="moe_w6_w4",
        hadamard=True,
        mse_clip=True,
        progress_cb=lambda phase, pct, *_a: progress_events.append((phase, pct)),
    )
    assert progress_events
    assert set(qcfg["layers"].keys()) == {"layers.0.self_attn.q_proj"}
    assert set(qcfg["switch_layers"].keys()) == {"layers.0.mlp.switch_mlp.gate_proj"}
    assert qcfg["layers"]["layers.0.self_attn.q_proj"]["bits"] == 6
    assert qcfg["switch_layers"]["layers.0.mlp.switch_mlp.gate_proj"]["bits"] == 4

    reloaded = TinyMoeNet()
    installed = install_sym_block_int_shells(reloaded, qcfg)
    assert installed == 2
    assert isinstance(reloaded.layers[0].self_attn.q_proj, SymBlockLinear)
    assert isinstance(reloaded.layers[0].mlp.switch_mlp.gate_proj, SymSwitchLinear)

    loaded_weights = mx.load(str(out_dir / "model.safetensors"))
    strict_items = _filter_strict_weights(reloaded, loaded_weights)
    reloaded.load_weights(strict_items, strict=True)

    # Strict validation rejects missing and unexpected keys.
    missing_w = dict(loaded_weights)
    missing_w.pop("lm_head.weight")
    with pytest.raises(ValueError, match="missing"):
        _filter_strict_weights(reloaded, missing_w)

    extra_w = dict(loaded_weights)
    extra_w["stray.unknown.weight"] = mx.zeros((4,))
    with pytest.raises(ValueError, match="unexpected"):
        _filter_strict_weights(reloaded, extra_w)


@requires_sym_kernels
def test_lora_adapter_attaches_to_sym_block_linear_and_refuses_switch(tmp_path):
    from mlx_lm.models.switch_layers import SwitchLinear
    from omlx.lora_adapters import AdapterError, LoRALinear, apply_adapter

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.mlp = nn.Module()
            self.mlp.switch_mlp = nn.Module()
            self.mlp.switch_mlp.gate_proj = SwitchLinear(256, 128, 4, bias=False)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TinyLayer()]

    model = TinyLM()
    convert_model_to_sym_block_int(model, preset="moe_w6_w4", hadamard=True)
    assert install_sym_runtime(model) == 1

    # Valid PEFT LoRA targeting SymBlockLinear q_proj
    adapter_dir = tmp_path / "lora_q"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8})
    )
    mx.save_safetensors(
        str(adapter_dir / "adapter_model.safetensors"),
        {
            "model.layers.0.self_attn.q_proj.lora_A.weight": mx.ones((4, 256), dtype=mx.bfloat16) * 0.01,
            "model.layers.0.self_attn.q_proj.lora_B.weight": mx.ones((128, 4), dtype=mx.bfloat16) * 0.01,
        },
    )
    wrapped = apply_adapter(model, adapter_dir)
    assert wrapped == 1
    assert isinstance(model.layers[0].self_attn.q_proj, LoRALinear)
    assert type(model.layers[0].input_layernorm) is nn.RMSNorm
    out = model.layers[0].self_attn.q_proj(mx.ones((1, 2, 256), dtype=mx.bfloat16))
    mx.eval(out)
    assert out.shape == (1, 2, 128)

    # Adapter targeting SymSwitchLinear is refused cleanly
    bad_dir = tmp_path / "lora_switch"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8})
    )
    mx.save_safetensors(
        str(bad_dir / "adapter_model.safetensors"),
        {
            "model.layers.0.mlp.switch_mlp.gate_proj.lora_A.weight": mx.ones((4, 256), dtype=mx.bfloat16),
            "model.layers.0.mlp.switch_mlp.gate_proj.lora_B.weight": mx.ones((128, 4), dtype=mx.bfloat16),
        },
    )
    with pytest.raises(AdapterError, match="MoE"):
        apply_adapter(model, bad_dir)


@requires_sym_kernels
def test_oq_manager_creates_gomlx_sym_quant_end_to_end(tmp_path):
    import asyncio
    from omlx.admin.oq_manager import OQManager, QuantStatus

    src_dir = tmp_path / "Tiny-BF16"
    src_dir.mkdir()
    w = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
    mx.eval(w)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {"layers.0.self_attn.q_proj.weight": w, "lm_head.weight": w},
    )
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256})
    )

    async def _run():
        mgr = OQManager([str(tmp_path)])
        task = await mgr.start_sym_quantization(str(src_dir), preset="w6s", hadamard=True)
        assert task.quant_format == "gomlx_sym"
        assert task.sym_preset == "w6s"
        assert task.output_name == "Tiny-BF16-GoMLX-W6S"
        active = mgr._active_tasks.get(task.task_id)
        if active is not None:
            await active
        assert task.status == QuantStatus.COMPLETED
        assert task.progress == 100.0
        out_cfg = json.loads((Path(task.output_path) / "config.json").read_text())
        assert out_cfg["quantization_config"]["quant_method"] == SYM_QUANT_METHOD
        assert out_cfg["quantization_config"]["preset"] == "w6s"

        # Discovered as quantized GoMLX checkpoint in list_quantizable_models
        _sources, all_models = await mgr.list_quantizable_models()
        found = [m for m in all_models if m["name"] == "Tiny-BF16-GoMLX-W6S"]
        assert len(found) == 1
        assert found[0]["is_gomlx_sym"] is True
        assert found[0]["gomlx_sym_preset"] == "w6s"
        assert found[0]["is_quantized"] is True

    asyncio.run(_run())


@requires_sym_kernels
def test_admin_api_estimate_and_start_gomlx_sym(tmp_path):
    import asyncio
    from omlx.admin import routes
    from omlx.admin.oq_manager import OQManager

    src_dir = tmp_path / "Tiny-API"
    src_dir.mkdir()
    w = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
    mx.eval(w)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {"layers.0.self_attn.q_proj.weight": w, "lm_head.weight": w},
    )
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256})
    )

    async def _run():
        mgr = OQManager([str(tmp_path)])
        prev = routes._oq_manager
        routes._oq_manager = mgr
        try:
            est = await routes.estimate_oq(
                model_path=str(src_dir),
                quant_format="gomlx_sym",
                sym_preset="w6s",
                is_admin=True,
            )
            assert est["preset"] == "w6s"
            assert est["converted_tensors"] == 1
            assert est["output_size_bytes"] > 0
            assert est["output_size_formatted"]

            req = routes.OQStartRequest(
                model_path=str(src_dir),
                quant_format="gomlx_sym",
                sym_preset="w6s",
                hadamard=True,
                sym_mse_clip=True,
            )
            resp = await routes.start_oq_quantization(req, is_admin=True)
            assert resp["success"] is True
            assert resp["task"]["quant_format"] == "gomlx_sym"
            assert resp["task"]["sym_preset"] == "w6s"
            active = mgr._active_tasks.get(resp["task"]["task_id"])
            if active is not None:
                await active
            assert mgr._tasks[resp["task"]["task_id"]].status.value == "completed"
        finally:
            routes._oq_manager = prev

    asyncio.run(_run())


@requires_sym_kernels
def test_sym_stage_a_memoization_and_fused_rmsnorm_a8():
    from unittest.mock import patch
    from omlx.sym_block_int import (
        SymBlockLinear,
        _SymDualNorm,
        _clear_sym_rot_memo,
        install_sym_runtime,
    )

    if not fast.sym_int_nax_available():
        pytest.skip("NAX kernels unavailable")

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = SymBlockLinear(256, 128, bits=6, hadamard=True)
            self.self_attn.k_proj = SymBlockLinear(256, 128, bits=6, hadamard=True)
            self.self_attn.v_proj = SymBlockLinear(256, 128, bits=4, hadamard=True)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Block()]

    mx.random.seed(7)
    m = _Model()
    for name in ("q_proj", "k_proj", "v_proj"):
        lin = getattr(m.layers[0].self_attn, name)
        pw, sc = pack_sym_weights(
            mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05,
            lin.bits,
            hadamard=True,
        )
        lin.weight, lin.scales = pw, sc
    m.layers[0].input_layernorm.weight = mx.ones((256,), dtype=mx.bfloat16)
    assert install_sym_runtime(m) == 1
    assert isinstance(m.layers[0].input_layernorm, _SymDualNorm)

    # Prefill M=12 (>= _DEFAULT_A8_MIN_TOKENS=9): _SymDualNorm runs sym_rmsnorm_a8_stage_a
    # once and all 3 projections reuse cached (qa, sa) with ZERO sym_a8_stage_a calls!
    _clear_sym_rot_memo()
    x = mx.random.normal((1, 12, 256)).astype(mx.bfloat16)
    with patch.object(fast, "sym_a8_stage_a", wraps=fast.sym_a8_stage_a) as spy_a8:
        h = m.layers[0].input_layernorm(x)
        q = m.layers[0].self_attn.q_proj(h)
        k = m.layers[0].self_attn.k_proj(h)
        v = m.layers[0].self_attn.v_proj(h)
        mx.eval(q, k, v)
        assert spy_a8.call_count == 0

    # Without fused norm, sibling projections still share 1 sym_a8_stage_a call (not 3).
    _clear_sym_rot_memo()
    x_raw = mx.random.normal((1, 12, 256)).astype(mx.bfloat16)
    with patch.object(fast, "sym_a8_stage_a", wraps=fast.sym_a8_stage_a) as spy_a8:
        q = m.layers[0].self_attn.q_proj(x_raw)
        k = m.layers[0].self_attn.k_proj(x_raw)
        v = m.layers[0].self_attn.v_proj(x_raw)
        mx.eval(q, k, v)
        assert spy_a8.call_count == 1


@requires_sym_kernels
def test_sym_switch_glu_nax_prefill_and_release():
    from mlx_lm.models.switch_layers import SwitchGLU
    from omlx.sym_block_int import (
        SymSwitchLinear,
        _SymSwitchGLU,
        _clear_sym_rot_memo,
        install_sym_runtime,
        release_wrapped,
    )

    if not (fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax")):
        pytest.skip("sym_gather_qmm_nax unavailable")

    E, K, N = 8, 256, 128
    mx.random.seed(11)
    glu_ref = SwitchGLU(K, N, E)
    glu_sym = SwitchGLU(K, N, E)
    for attr in ("gate_proj", "up_proj", "down_proj"):
        in_d = K if attr != "down_proj" else N
        out_d = N if attr != "down_proj" else K
        sw = SymSwitchLinear(in_d, out_d, E, bits=4, hadamard=True)
        sw.nax_min_routes = 16
        pws, scs = [], []
        for _ in range(E):
            pw, sc = pack_sym_weights(
                mx.random.normal((out_d, in_d)).astype(mx.bfloat16) * 0.05,
                4,
                hadamard=True,
                mse_clip=False,
            )
            pws.append(pw)
            scs.append(sc)
        sw.weight = mx.contiguous(mx.stack(pws, axis=0))
        sw.scales = mx.contiguous(mx.stack(scs, axis=0))
        setattr(glu_sym, attr, sw)
        # Reference clone with NAX disabled so it uses sym_gather_qmv
        sw_ref = SymSwitchLinear(in_d, out_d, E, bits=4, hadamard=True)
        sw_ref.nax_min_routes = 10**9
        sw_ref.weight = sw.weight
        sw_ref.scales = sw.scales
        setattr(glu_ref, attr, sw_ref)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(K)
            self.mlp = nn.Module()
            self.mlp.switch_mlp = glu_sym

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Layer()]

    model = _Model()
    model.layers[0].post_attention_layernorm.weight = mx.ones((K,), dtype=mx.bfloat16)
    assert install_sym_runtime(model) == 1
    assert isinstance(model.layers[0].mlp.switch_mlp, _SymSwitchGLU)

    _clear_sym_rot_memo()
    x = mx.random.normal((1, 32, K)).astype(mx.bfloat16)
    idx = mx.random.randint(0, E, (1, 32, 4)).astype(mx.uint32)
    h = model.layers[0].post_attention_layernorm(x)
    out_sym = model.layers[0].mlp.switch_mlp(h, idx)
    out_ref = glu_ref(h, idx)
    mx.eval(out_sym, out_ref)
    rel = float(
        mx.sqrt(mx.mean((out_sym.astype(mx.float32) - out_ref.astype(mx.float32)) ** 2))
        / mx.sqrt(mx.mean(out_ref.astype(mx.float32) ** 2))
    )
    assert rel < 0.03

    # Wrapping a child releases _SymSwitchGLU cleanly
    model.layers[0].mlp.switch_mlp.gate_proj = nn.Linear(K, N)
    assert len(release_wrapped(model)) >= 1
    assert not isinstance(model.layers[0].mlp.switch_mlp, _SymSwitchGLU)


@requires_sym_kernels
def test_sym_preserve_mtp_streaming_and_save(tmp_path):
    from omlx.sym_block_int import quantize_checkpoint_streaming

    src_dir = tmp_path / "src_mtp"
    src_dir.mkdir()
    w = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
    mtp_plan_w = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
    mtp_w = mx.random.normal((64, 64)).astype(mx.bfloat16) * 0.05
    mx.eval(w, mtp_plan_w, mtp_w)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {
            "layers.0.self_attn.q_proj.weight": w,
            "mtp.layers.0.mlp.gate_proj.weight": mtp_plan_w,
            "mtp.fc_hidden.weight": mtp_w,
            "lm_head.weight": w,
        },
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_lm",
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "mtp_num_hidden_layers": 1,
            }
        )
    )

    out_keep = tmp_path / "out_keep"
    q_keep = quantize_checkpoint_streaming(src_dir, out_keep, preset="w6s", preserve_mtp=True)
    assert q_keep["preserve_mtp"] is True
    assert "mtp.layers.0.mlp.gate_proj" in q_keep["layers"]
    kept_weights = mx.load(str(out_keep / "model.safetensors"))
    kept_cfg = json.loads((out_keep / "config.json").read_text())
    assert "mtp.layers.0.mlp.gate_proj.weight" in kept_weights
    assert "mtp.layers.0.mlp.gate_proj.scales" in kept_weights
    assert "mtp.fc_hidden.weight" in kept_weights
    assert kept_cfg["mtp_num_hidden_layers"] == 1

    out_drop = tmp_path / "out_drop"
    q_drop = quantize_checkpoint_streaming(src_dir, out_drop, preset="w6s", preserve_mtp=False)
    assert q_drop["preserve_mtp"] is False
    assert "mtp.layers.0.mlp.gate_proj" not in q_drop["layers"]
    dropped_weights = mx.load(str(out_drop / "model.safetensors"))
    dropped_cfg = json.loads((out_drop / "config.json").read_text())
    assert not any(k.startswith("mtp.") for k in dropped_weights)
    assert "mtp_num_hidden_layers" not in dropped_cfg


def _write_ordered_safetensors(path: Path, items: list[tuple[str, mx.array]]) -> None:
    import struct

    dtype_map = {
        mx.float32: ("F32", np.float32),
        mx.float16: ("F16", np.float16),
        mx.bfloat16: ("BF16", None),
        mx.uint32: ("U32", np.uint32),
        mx.uint8: ("U8", np.uint8),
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


def test_streaming_deferred_mlx_key_order_cross_shard_and_corrupt_validation(tmp_path):
    from omlx.sym_block_int import _pack_mlx_deferred

    mx.random.seed(99)
    w_src = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    w_q, w_s, w_b = mx.quantize(w_src, group_size=64, bits=4, mode="affine")
    w_lm = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    mx.eval(w_q, w_s, w_b, w_lm)

    cfg = {
        "model_type": "tiny_lm",
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }

    # 1. Same shard with .weight BEFORE .scales and .biases (previously crashed with KeyError)
    src_weight_first = tmp_path / "src_weight_first"
    src_weight_first.mkdir()
    (src_weight_first / "config.json").write_text(json.dumps(cfg))
    _write_ordered_safetensors(
        src_weight_first / "model.safetensors",
        [
            ("layers.0.self_attn.q_proj.weight", w_q),
            ("layers.0.self_attn.q_proj.scales", w_s),
            ("layers.0.self_attn.q_proj.biases", w_b),
            ("lm_head.weight", w_lm),
        ],
    )
    out_wf = tmp_path / "out_weight_first"
    qcfg_wf = quantize_checkpoint_streaming(
        src_weight_first, out_wf, preset="w6s", include_quantized=True, mse_clip=False
    )
    assert "layers.0.self_attn.q_proj" in qcfg_wf["layers"]
    wf_weights = mx.load(str(out_wf / "model.safetensors"))
    assert "layers.0.self_attn.q_proj.biases" not in wf_weights

    # 2. Cross-shard split: weight in shard 1, scales in shard 2, biases in shard 3
    src_cross = tmp_path / "src_cross"
    src_cross.mkdir()
    (src_cross / "config.json").write_text(json.dumps(cfg))
    _write_ordered_safetensors(
        src_cross / "model-00001-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.weight", w_q)],
    )
    _write_ordered_safetensors(
        src_cross / "model-00002-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.scales", w_s)],
    )
    _write_ordered_safetensors(
        src_cross / "model-00003-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.biases", w_b), ("lm_head.weight", w_lm)],
    )
    (src_cross / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
                    "layers.0.self_attn.q_proj.scales": "model-00002-of-00003.safetensors",
                    "layers.0.self_attn.q_proj.biases": "model-00003-of-00003.safetensors",
                    "lm_head.weight": "model-00003-of-00003.safetensors",
                },
            }
        )
    )
    out_cross = tmp_path / "out_cross"
    qcfg_cross = quantize_checkpoint_streaming(
        src_cross, out_cross, preset="w6s", include_quantized=True, mse_clip=False
    )
    assert qcfg_cross == qcfg_wf
    cross_weights = mx.load(str(out_cross / "model.safetensors"))
    for k in wf_weights:
        assert bool(mx.array_equal(wf_weights[k], cross_weights[k]).item())

    # 3. Non-affine MLX mode (mxfp4, no .biases tensor) with .weight before .scales
    w_mx_q, w_mx_s = mx.quantize(w_src, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w_mx_q, w_mx_s)
    src_mxfp4 = tmp_path / "src_mxfp4"
    src_mxfp4.mkdir()
    (src_mxfp4 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_lm",
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
            }
        )
    )
    _write_ordered_safetensors(
        src_mxfp4 / "model.safetensors",
        [
            ("layers.0.self_attn.q_proj.weight", w_mx_q),
            ("layers.0.self_attn.q_proj.scales", w_mx_s),
            ("lm_head.weight", w_lm),
        ],
    )
    out_mxfp4 = tmp_path / "out_mxfp4"
    qcfg_mxfp4 = quantize_checkpoint_streaming(
        src_mxfp4, out_mxfp4, preset="w6s", include_quantized=True, mse_clip=False
    )
    assert "layers.0.self_attn.q_proj" in qcfg_mxfp4["layers"]

    # 4. Corrupt checkpoint buffer missing weight/scales raises ValueError
    with pytest.raises(ValueError, match="missing weight"):
        _pack_mlx_deferred(
            "layers.0.self_attn.q_proj",
            {"src_gs": 64, "src_bits": 4, "src_mode": "affine", "dtype": "float16"},
            {"scales": w_s},
            True,
            False,
            lambda _k, _v: None,
        )


def test_estimate_sym_block_int_u32_logical_params_auto_bpw_and_mtp(tmp_path):
    src = tmp_path / "src_est"
    src.mkdir()
    w_q = mx.zeros((128, 32), dtype=mx.uint32)  # 4-bit packed (128, 256)
    w_s = mx.ones((128, 4), dtype=mx.float16)  # gs=64 -> 4*64 = 256
    w_b = mx.zeros((128, 4), dtype=mx.float16)
    w_f = mx.zeros((128, 256), dtype=mx.bfloat16)
    w_mtp = mx.zeros((128, 256), dtype=mx.bfloat16)
    mx.eval(w_q, w_s, w_b, w_f, w_mtp)
    mx.save_safetensors(
        str(src / "model.safetensors"),
        {
            "layers.0.self_attn.q_proj.weight": w_f,
            "layers.0.mlp.gate_proj.weight": w_q,
            "layers.0.mlp.gate_proj.scales": w_s,
            "layers.0.mlp.gate_proj.biases": w_b,
            "mtp.layers.0.mlp.up_proj.weight": w_mtp,
        },
    )
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_lm",
                "num_hidden_layers": 1,
                "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            }
        )
    )

    # Unconverted U32 weight counts logical 128*256 elements (not 128*32 uint32 words)
    est_no_q = estimate_sym_block_int(
        src, preset="auto_45", include_quantized=False, preserve_mtp=False
    )
    assert est_no_q["converted_tensors"] == 1
    # q_proj converted at auto_45 (4.50 bpw = 18432 B) + unconverted gate_proj (16384 + 1024 + 1024 = 18432 B)
    assert est_no_q["estimated_size_bytes"] == 18432 + 18432
    # Total logical params = 2 * 32768 = 65536 -> effective_bpw = 4.50
    assert est_no_q["effective_bpw"] == 4.5

    est_auto50 = estimate_sym_block_int(
        src, preset="auto_50", include_quantized=True, preserve_mtp=False
    )
    assert est_auto50["converted_tensors"] == 2
    assert est_auto50["effective_bpw"] == 5.0

    est_keep_mtp = estimate_sym_block_int(
        src, preset="auto_60", include_quantized=True, preserve_mtp=True
    )
    assert est_keep_mtp["converted_tensors"] == 3
    assert est_keep_mtp["effective_bpw"] == 6.0

    # Fallback when config omits quantization dict (default_gs = 64)
    (src / "config.json").write_text(
        json.dumps({"model_type": "tiny_lm", "num_hidden_layers": 1})
    )
    est_no_cfg = estimate_sym_block_int(
        src, preset="auto_45", include_quantized=False, preserve_mtp=False
    )
    assert est_no_cfg["effective_bpw"] == 4.5

    # Fallback to raw element count when U32 .weight has no .scales entry
    src_raw_u32 = tmp_path / "src_raw_u32"
    src_raw_u32.mkdir()
    mx.save_safetensors(
        str(src_raw_u32 / "model.safetensors"), {"custom.table.weight": w_q}
    )
    (src_raw_u32 / "config.json").write_text(json.dumps({"model_type": "tiny_lm"}))
    est_raw_u32 = estimate_sym_block_int(src_raw_u32, preset="w6s")
    assert est_raw_u32["estimated_size_bytes"] == 128 * 32 * 4
    assert est_raw_u32["effective_bpw"] == 32.0


@requires_sym_kernels
def test_sym_full_gram_cd_refit_and_sensitivity_planner():
    from omlx.sym_block_int import (
        collect_sym_layer_hessians,
        plan_sym_bits_by_sensitivity,
    )

    class _TinyCalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 256)
            self.w_sensitive = nn.Linear(256, 128, bias=False)
            self.w_easy = nn.Linear(256, 128, bias=False)
            self.lm_head = nn.Linear(256, 64, bias=False)

        def __call__(self, x):
            h = self.embed_tokens(x).astype(mx.bfloat16)
            a = self.w_sensitive(h)
            b = self.w_easy(h)
            return self.lm_head(h) + mx.mean(a + b) * 0.0

    class _FakeTok:
        def encode(self, text: str):
            return [((ord(c) + i) % 60) + 1 for i, c in enumerate(text[:64])]

    mx.random.seed(42)
    m = _TinyCalModel()
    m.w_sensitive.weight = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.5
    m.w_easy.weight = mx.zeros((128, 256), dtype=mx.bfloat16)
    mx.eval(m.parameters())

    grams = collect_sym_layer_hessians(m, _FakeTok(), hadamard=True, num_samples=4, seq_length=32)
    assert "w_sensitive" in grams and "w_easy" in grams
    assert grams["w_sensitive"].shape == (1, 256, 256)

    # Full-K GPU CD + Refit strictly reduces (or matches) full-H quadratic output error vs RTN
    w = m.w_sensitive.weight
    H = grams["w_sensitive"][0]
    pw_rtn, sc_rtn = pack_sym_weights(w, 4, hadamard=True, mse_clip=True)
    pw_cd, sc_cd = pack_sym_weights(w, 4, hadamard=True, mse_clip=True, hessian=grams["w_sensitive"])
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(128, 2, 128)).reshape(128, 256)
    e_rtn = w_rot - fast.sym_dequant(pw_rtn, sc_rtn, 4).astype(mx.float32)
    e_cd = w_rot - fast.sym_dequant(pw_cd, sc_cd, 4).astype(mx.float32)
    obj_rtn = float(mx.sum((e_rtn @ H) * e_rtn))
    obj_cd = float(mx.sum((e_cd @ H) * e_cd))
    assert obj_cd <= obj_rtn

    # Sensitivity planner allocates higher bits to w_sensitive than w_easy under tight budget
    plan = plan_sym_bits_by_sensitivity(m, grams, target_bpw=5.2, hadamard=True)
    assert plan["w_sensitive"] > plan["w_easy"]


def test_unpack_sym_codes_rejects_unsupported_bits_and_planner_skips_them():
    from omlx.sym_block_int import _unpack_sym_codes, plan_sym_bits_by_sensitivity

    packed = mx.zeros((2, 4), dtype=mx.uint32)
    for bits in (2, 3, 5, 14):
        with pytest.raises(ValueError, match=f"unsupported bits={bits}"):
            _unpack_sym_codes(packed, bits)
    assert _unpack_sym_codes(mx.zeros((1, 4), dtype=mx.uint32), 4).shape == (1, 32)

    class _TinyModel(nn.Module):
        def __init__(self, switch_bits: int):
            super().__init__()
            self.dense = nn.Linear(128, 4, bias=False)
            self.switch = SymSwitchLinear(
                128, 4, 2, bits=switch_bits, hadamard=False, dtype=mx.bfloat16
            )

    h_id = mx.eye(128, dtype=mx.float32)[None]
    for switch_bits in (3, 5):
        plan = plan_sym_bits_by_sensitivity(
            _TinyModel(switch_bits),
            {"dense": h_id, "switch": h_id},
            target_bpw=5.0,
            hadamard=False,
        )
        assert set(plan) == {"dense"}
        assert plan["dense"] in (4, 6, 8)


@requires_sym_kernels
def test_sym_switch_glu_decode_shares_fwht_across_up_and_gate():
    from unittest.mock import patch
    from mlx_lm.models.switch_layers import SwitchGLU
    from omlx.sym_block_int import (
        SymSwitchLinear,
        _clear_sym_rot_memo,
        install_sym_runtime,
    )

    E, K, N = 4, 256, 128
    mx.random.seed(19)
    glu = SwitchGLU(K, N, E)
    for attr in ("gate_proj", "up_proj", "down_proj"):
        in_d = K if attr != "down_proj" else N
        out_d = N if attr != "down_proj" else K
        sw = SymSwitchLinear(in_d, out_d, E, bits=4, hadamard=True)
        sw.nax_min_routes = 10**9
        pws, scs = [], []
        for _ in range(E):
            pw, sc = pack_sym_weights(
                mx.random.normal((out_d, in_d)).astype(mx.bfloat16) * 0.05, 4, hadamard=True
            )
            pws.append(pw); scs.append(sc)
        sw.weight = mx.contiguous(mx.stack(pws, axis=0))
        sw.scales = mx.contiguous(mx.stack(scs, axis=0))
        setattr(glu, attr, sw)

    class _Wrap(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.layers = [nn.Module()]
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.switch_mlp = g

    install_sym_runtime(_Wrap(glu))
    _clear_sym_rot_memo()
    x = mx.random.normal((1, 2, K)).astype(mx.bfloat16)
    idx = mx.array([[[0, 2], [3, 1]]], dtype=mx.uint32)
    with patch.object(fast, "sym_fwht_128", wraps=fast.sym_fwht_128) as spy_fwht:
        out = glu(x, idx)
        mx.eval(out)
        # up_proj rotates x once and caches it so gate_proj skips sym_fwht_128!
        assert spy_fwht.call_count == 1


@requires_sym_kernels
def test_estimate_sym_block_int_hessian_refine_memory_mode(tmp_path):
    import asyncio
    import shutil
    from types import SimpleNamespace
    from unittest.mock import patch

    from fastapi import HTTPException

    from omlx.admin import routes
    from omlx.admin.oq_manager import OQManager

    src_dir = tmp_path / "Tiny-Hessian"
    src_dir.mkdir()
    w = mx.random.normal((128, 256)).astype(mx.bfloat16) * 0.05
    mx.eval(w)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {"layers.0.self_attn.q_proj.weight": w, "lm_head.weight": w},
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256}
        )
    )

    est_stream = estimate_sym_block_int(src_dir, preset="w6s", hessian_refine=False)
    est_hessian = estimate_sym_block_int(src_dir, preset="w6s", hessian_refine=True)
    assert est_stream["memory_mode"] == "streaming"
    assert est_hessian["memory_mode"] == "full_model"
    assert est_hessian["memory_streaming"] > est_hessian["source_size_bytes"]
    assert est_hessian["memory_streaming"] > est_stream["memory_streaming"]

    async def _run():
        mgr = OQManager([str(tmp_path)])
        prev = routes._oq_manager
        routes._oq_manager = mgr
        try:
            with patch(
                "omlx.utils.psutil_compat.virtual_memory",
                return_value=SimpleNamespace(available=64 * 1024**3),
            ):
                api_stream = await routes.estimate_oq(
                    model_path=str(src_dir),
                    quant_format="gomlx_sym",
                    sym_preset="w6s",
                    sym_hessian_refine=False,
                    is_admin=True,
                )
                api_hessian = await routes.estimate_oq(
                    model_path=str(src_dir),
                    quant_format="gomlx_sym",
                    sym_preset="w6s",
                    sym_hessian_refine=True,
                    is_admin=True,
                )
            assert api_stream["memory_mode"] == "streaming"
            assert api_hessian["memory_mode"] == "full_model"
            assert api_hessian["ram_required_bytes"] > api_hessian["source_size_bytes"]
            for key in (
                "disk_free_bytes",
                "disk_required_bytes",
                "fits_disk",
                "ram_available_bytes",
                "ram_required_bytes",
                "fits_ram",
                "memory_mode",
            ):
                assert key in api_stream
                assert key in api_hessian

            # Low disk space rejects POST /api/oq/start with HTTP 400
            with patch.object(
                shutil,
                "disk_usage",
                return_value=shutil._ntuple_diskusage(total=1024, used=1000, free=24),
            ):
                req = routes.OQStartRequest(
                    model_path=str(src_dir),
                    quant_format="gomlx_sym",
                    sym_preset="w6s",
                )
                with pytest.raises(HTTPException) as exc_info:
                    await routes.start_oq_quantization(req, is_admin=True)
                assert exc_info.value.status_code == 400
                assert "Insufficient free disk space" in exc_info.value.detail
        finally:
            routes._oq_manager = prev

    asyncio.run(_run())


@pytest.mark.parametrize(
    "preset", ["auto_45", "auto_47", "auto_50", "auto_60", "v4_2bpw", "v4_4bpw"]
)
@pytest.mark.parametrize("hessian_refine", [False, True])
def test_streaming_delegates_auto_presets_and_preserves_hessian_refine(
    tmp_path, preset, hessian_refine
):
    from unittest.mock import patch

    import omlx.sym_block_int as sbi

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    captured: dict[str, object] = {}

    def _fake_quantize_checkpoint(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"quant_method": SYM_QUANT_METHOD, "preset": kwargs["preset"]}

    with patch.object(
        sbi, "quantize_checkpoint", side_effect=_fake_quantize_checkpoint
    ):
        result = sbi.quantize_checkpoint_streaming(
            src_dir,
            out_dir,
            preset=preset,
            hadamard=True,
            mse_clip=False,
            quantize_experts=True,
            hessian_refine=hessian_refine,
            include_quantized=False,
            preserve_mtp=False,
        )

    assert result["preset"] == preset
    assert captured["args"] == (src_dir, out_dir)
    assert captured["kwargs"]["preset"] == preset
    assert captured["kwargs"]["hessian_refine"] is hessian_refine
    assert captured["kwargs"]["hadamard"] is True
    assert captured["kwargs"]["mse_clip"] is False
    assert captured["kwargs"]["quantize_experts"] is True
    assert captured["kwargs"]["preserve_mtp"] is False

    # Verify quantize_checkpoint(..., streaming=True) does not recurse back for auto presets
    with (
        patch.object(
            sbi,
            "quantize_checkpoint_streaming",
            side_effect=AssertionError("unexpected recursion"),
        ),
        pytest.raises(FileNotFoundError),
    ):
        sbi.quantize_checkpoint(src_dir, out_dir, preset=preset, streaming=True)


def test_estimate_sym_block_int_auto_presets_monotonic_and_full_memory(tmp_path):
    from unittest.mock import patch

    from omlx.sym_block_int import _AUTO_BUDGET_BPW

    src_dir = tmp_path / "auto_est"
    src_dir.mkdir()
    w_q = mx.zeros((128, 256), dtype=mx.bfloat16)
    w_mlp = mx.zeros((256, 256), dtype=mx.bfloat16)
    w_head = mx.zeros((64, 256), dtype=mx.bfloat16)
    mx.eval(w_q, w_mlp, w_head)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {
            "layers.0.self_attn.q_proj.weight": w_q,
            "layers.0.mlp.down_proj.weight": w_mlp,
            "lm_head.weight": w_head,
        },
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256}
        )
    )

    est_45 = estimate_sym_block_int(src_dir, preset="auto_45")
    est_50 = estimate_sym_block_int(src_dir, preset="auto_50")
    est_60 = estimate_sym_block_int(src_dir, preset="auto_60")

    assert (
        est_45["estimated_size_bytes"]
        < est_50["estimated_size_bytes"]
        < est_60["estimated_size_bytes"]
    )
    assert est_45["effective_bpw"] < est_50["effective_bpw"] < est_60["effective_bpw"]
    for preset_name, est in (
        ("auto_45", est_45),
        ("auto_50", est_50),
        ("auto_60", est_60),
    ):
        assert est["effective_bpw"] > _AUTO_BUDGET_BPW[preset_name]
        assert est["memory_streaming"] == max(
            256 * 1024 * 1024, est["source_size_bytes"]
        )

    # When all tensors are converted, effective_bpw matches the target budget directly
    pure_dir = tmp_path / "auto_est_pure"
    pure_dir.mkdir()
    mx.save_safetensors(
        str(pure_dir / "model.safetensors"),
        {
            "layers.0.self_attn.q_proj.weight": w_q,
            "layers.0.mlp.down_proj.weight": w_mlp,
        },
    )
    (pure_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256}
        )
    )
    for preset_name, budget in _AUTO_BUDGET_BPW.items():
        est_pure = estimate_sym_block_int(pure_dir, preset=preset_name)
        assert est_pure["effective_bpw"] == round(budget, 2)

    # Large model reports full-model calibration RAM rather than 15% streaming floor
    large_bytes = 2 * 1024 * 1024 * 1024
    real_stat = Path.stat

    class _LargeStat:
        def __init__(self, st_size: int):
            self.st_size = st_size

    def _fake_stat(self, *args, **kwargs):
        if self.suffix == ".safetensors":
            return _LargeStat(large_bytes)
        return real_stat(self, *args, **kwargs)

    with patch.object(Path, "stat", _fake_stat):
        est_auto_large = estimate_sym_block_int(src_dir, preset="auto_50")
        est_w6s_large = estimate_sym_block_int(src_dir, preset="w6s")
    assert est_auto_large["memory_streaming"] == large_bytes
    assert est_auto_large["memory_streaming"] > est_w6s_large["memory_streaming"]


def test_oq_manager_and_admin_api_auto_preset_task_creation(tmp_path):
    import asyncio
    from unittest.mock import patch

    import omlx.sym_block_int as sbi
    from omlx.admin import routes
    from omlx.admin.oq_manager import OQManager, QuantStatus

    src_dir = tmp_path / "Tiny-Auto-API"
    src_dir.mkdir()
    w = mx.zeros((128, 256), dtype=mx.bfloat16)
    mx.eval(w)
    mx.save_safetensors(
        str(src_dir / "model.safetensors"),
        {"layers.0.self_attn.q_proj.weight": w, "lm_head.weight": w},
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256}
        )
    )

    delegated_calls: list[dict[str, object]] = []

    def _fake_quantize_checkpoint(src, out, **kwargs):
        delegated_calls.append({"src": str(src), "out": str(out), **kwargs})
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"quant_method": SYM_QUANT_METHOD, "preset": kwargs["preset"]}

    async def _run():
        mgr = OQManager([str(tmp_path)])
        prev = routes._oq_manager
        routes._oq_manager = mgr
        try:
            est = await routes.estimate_oq(
                model_path=str(src_dir),
                quant_format="gomlx_sym",
                sym_preset="auto_50",
                is_admin=True,
            )
            assert est["preset"] == "auto_50"
            assert est["output_size_bytes"] > 0
            assert est["memory_streaming_formatted"]

            with patch.object(
                sbi, "quantize_checkpoint", side_effect=_fake_quantize_checkpoint
            ):
                for preset, expected_bpw in (
                    ("auto_45", 4.5),
                    ("auto_50", 5.0),
                    ("auto_60", 6.0),
                ):
                    req = routes.OQStartRequest(
                        model_path=str(src_dir),
                        quant_format="gomlx_sym",
                        sym_preset=preset,
                        hadamard=True,
                        sym_mse_clip=True,
                        sym_hessian_refine=False,
                    )
                    resp = await routes.start_oq_quantization(req, is_admin=True)
                    assert resp["success"] is True
                    assert resp["task"]["sym_preset"] == preset
                    assert resp["task"]["oq_level"] == expected_bpw
                    active = mgr._active_tasks.get(resp["task"]["task_id"])
                    if active is not None:
                        await active
                    assert (
                        mgr._tasks[resp["task"]["task_id"]].status
                        == QuantStatus.COMPLETED
                    )
        finally:
            routes._oq_manager = prev

    asyncio.run(_run())
    assert [(c["preset"], c["hessian_refine"]) for c in delegated_calls] == [
        ("auto_45", False),
        ("auto_50", False),
        ("auto_60", False),
    ]


def test_web_ui_sym_presets_match_backend_presets():
    repo_root = Path(__file__).resolve().parent.parent
    dashboard_js = (
        repo_root / "apps" / "omlx-web" / "omlx_web" / "static" / "js" / "dashboard.js"
    ).read_text(encoding="utf-8")
    models_html = (
        repo_root
        / "apps"
        / "omlx-web"
        / "omlx_web"
        / "templates"
        / "dashboard"
        / "_models.html"
    ).read_text(encoding="utf-8")

    assert "/admin/api/oq/presets" in dashboard_js
    assert "symPresets: []" in dashboard_js
    assert 'x-for="preset in symPresets"' in models_html
    assert ':value="preset.id"' in models_html
    assert '<option value="w6s">' not in models_html


@pytest.mark.asyncio
async def test_admin_start_gomlx_sym_resolves_hadamard_default_and_override(
    tmp_path, monkeypatch
):
    from omlx.admin import routes
    from omlx.admin.oq_manager import OQManager

    src_dir = tmp_path / "Tiny-Sym-Defaults"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_lm", "num_hidden_layers": 1, "hidden_size": 256})
    )
    (src_dir / "model.safetensors").write_bytes(b"\x00" * 16)

    calls = []

    def _fake_sym_quantize(model_path, output_path, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr(
        "omlx.sym_block_int.quantize_checkpoint_streaming", _fake_sym_quantize
    )

    mgr = OQManager([str(tmp_path)])
    monkeypatch.setattr(routes, "_oq_manager", mgr)

    # Default hadamard=None resolves to True for gomlx_sym and sym_preset="w6s".
    req_default = routes.OQStartRequest(
        model_path=str(src_dir),
        quant_format="gomlx_sym",
    )
    assert req_default.hadamard is None
    resp_default = await routes.start_oq_quantization(req_default, is_admin=True)
    await mgr._active_tasks[resp_default["task"]["task_id"]]
    assert resp_default["task"]["hadamard"] is True
    assert resp_default["task"]["sym_preset"] == "w6s"

    # Explicit hadamard=False overrides the gomlx_sym default.
    out_dir = Path(resp_default["task"]["output_path"])
    if out_dir.exists():
        out_dir.rmdir()
    req_override = routes.OQStartRequest(
        model_path=str(src_dir),
        quant_format="gomlx_sym",
        hadamard=False,
    )
    resp_override = await routes.start_oq_quantization(req_override, is_admin=True)
    await mgr._active_tasks[resp_override["task"]["task_id"]]
    assert resp_override["task"]["hadamard"] is False
    assert [(c["preset"], c["hadamard"]) for c in calls] == [
        ("w6s", True),
        ("w6s", False),
    ]


def test_preset_metadata_matches_presets_and_has_no_jargon():
    from omlx.sym_block_int import _AUTO_BUDGET_BPW, PRESET_METADATA, PRESETS

    assert tuple(PRESET_METADATA.keys()) == tuple(PRESETS.keys())
    assert len(PRESET_METADATA) == len(PRESETS) == 20
    forbidden = ("GS=128", "SymSwitchLinear", "SymBlockLinear", "QuantizedLinear", "SwitchLinear", "FWHT-128")
    for preset_id, meta in PRESET_METADATA.items():
        assert isinstance(meta["label"], str) and meta["label"]
        assert isinstance(meta["description"], str) and meta["description"]
        assert meta["target_model_type"] in ("general", "moe", "mlx_moe")
        assert meta["requires_calibration"] is (preset_id in _AUTO_BUDGET_BPW)
        combined = f"{meta['label']} {meta['description']}"
        for term in forbidden:
            assert term not in combined


@pytest.mark.parametrize("preset", ["auto_45", "auto_50", "auto_60"])
def test_streaming_delegates_auto_presets_preserving_hessian_refine(tmp_path, preset):
    from unittest.mock import MagicMock, patch
    from omlx import sym_block_int

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    out_dir = tmp_path / "out"

    fake_model = MagicMock()
    fake_tok = MagicMock()
    fake_hessians = {"layers.0.self_attn.q_proj": mx.ones((1, 128, 128))}
    fake_plan = {"layers.0.self_attn.q_proj": 6}

    with (
        patch("mlx_lm.load", return_value=(fake_model, fake_tok)),
        patch.object(sym_block_int, "_locate_decoder_layers", return_value=None),
        patch.object(sym_block_int, "collect_sym_layer_hessians", return_value=fake_hessians) as mock_collect,
        patch.object(sym_block_int, "plan_sym_bits_by_sensitivity", return_value=fake_plan) as mock_plan,
        patch.object(
            sym_block_int,
            "convert_model_to_sym_block_int",
            return_value={"layers": {}, "hadamard": True, "mse_clip": True},
        ) as mock_convert,
        patch.object(sym_block_int, "save_sym_block_int_checkpoint") as mock_save,
    ):
        qcfg = sym_block_int.quantize_checkpoint_streaming(
            src_dir,
            out_dir,
            preset=preset,
            is_vlm=False,
            hessian_refine=False,
        )

    assert qcfg["is_vlm"] is False
    mock_collect.assert_called_once()
    mock_plan.assert_called_once_with(
        fake_model, fake_hessians, sym_block_int._AUTO_BUDGET_BPW[preset], hadamard=True
    )
    assert mock_convert.call_args.kwargs["bit_plan"] == fake_plan
    assert mock_convert.call_args.kwargs["hessians"] is None
    mock_save.assert_called_once()


@pytest.mark.parametrize("preset", ["auto_45", "auto_50", "auto_60"])
def test_oq_manager_auto_preset_delegates_to_quantize_checkpoint(tmp_path, preset):
    import asyncio
    from unittest.mock import patch
    from omlx import sym_block_int
    from omlx.admin.oq_manager import OQManager, QuantStatus

    src_dir = tmp_path / f"Tiny-{preset}"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (src_dir / "model.safetensors").write_bytes(b"\x00" * 64)

    captured: dict[str, object] = {}

    def _fake_quantize_checkpoint(s_dir, o_dir, **kwargs):
        captured["preset"] = kwargs["preset"]
        captured["hessian_refine"] = kwargs["hessian_refine"]
        Path(o_dir).mkdir(parents=True, exist_ok=True)
        (Path(o_dir) / "config.json").write_text(json.dumps({"quantization_config": {"preset": preset}}))
        return {"layers": {}, "hadamard": True, "mse_clip": True}

    async def _run():
        mgr = OQManager([str(tmp_path)])
        with patch.object(sym_block_int, "quantize_checkpoint", side_effect=_fake_quantize_checkpoint):
            task = await mgr.start_sym_quantization(
                str(src_dir), preset=preset, hessian_refine=False
            )
            active = mgr._active_tasks.get(task.task_id)
            if active is not None:
                await active
            assert task.status == QuantStatus.COMPLETED

    asyncio.run(_run())
    assert captured == {"preset": preset, "hessian_refine": False}


def test_admin_api_list_oq_presets():
    import asyncio
    from omlx.admin import routes
    from omlx.sym_block_int import _AUTO_BUDGET_BPW, PRESET_METADATA, PRESETS

    resp = asyncio.run(routes.list_oq_presets(is_admin=True))
    presets = resp["presets"]
    assert [p["id"] for p in presets] == list(PRESETS.keys())
    assert len(presets) == len(PRESETS) == 20
    for item in presets:
        meta = PRESET_METADATA[item["id"]]
        assert item["label"] == meta["label"]
        assert item["description"] == meta["description"]
        assert item["target_model_type"] == meta["target_model_type"]
        assert item["requires_calibration"] is (item["id"] in _AUTO_BUDGET_BPW)


@requires_sym_kernels
def test_pack_sym_weights_direct_gradient_asymmetric_gptaq_monotonic():
    """Direct-gradient asym_rhs lowers the exact GPTAQ objective without matrix inversion."""
    mx.random.seed(7)
    N, K = 64, 256
    w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05
    x_b = mx.random.normal((128, K)).astype(mx.float32)
    x_q = x_b + 0.15 * mx.random.normal((128, K)).astype(mx.float32)
    xb_r = mx.hadamard_transform(x_b.reshape(128, 2, 128)).reshape(128, K)
    xq_r = mx.hadamard_transform(x_q.reshape(128, 2, 128)).reshape(128, K)
    h_qq = (xq_r.T @ xq_r) / 128.0
    h_qb = (xq_r.T @ xb_r) / 128.0
    h_reg = sbi._shrink_sym_gram(h_qq, 1.0)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(N, 2, 128)).reshape(N, K)
    asym_rhs = 0.5 * (w_rot @ (h_qb.T - h_qq))

    pw0, sc0 = sbi.pack_sym_weights(w, 4, hadamard=True, mse_clip=True)
    pw1, sc1 = sbi.pack_sym_weights(
        w, 4, hadamard=True, mse_clip=True, hessian=h_reg, asym_rhs=asym_rhs
    )

    def _asym_obj(pw, sc):
        wq = fast.sym_dequant(pw, sc, 4).astype(mx.float32)
        d = wq - w_rot
        return float(mx.sum(d * (d @ h_reg[0] - 2.0 * asym_rhs)).item())

    assert _asym_obj(pw1, sc1) < _asym_obj(pw0, sc0)


def test_foldable_rmsnorm_scaling_preserves_output_and_skips_high_bits():
    """W4-only RMSNorm folding preserves layer output and leaves W6/W8 norm groups untouched."""
    mx.random.seed(11)
    K = 256

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.operator_norm = nn.RMSNorm(K)
            self.ffn_norm = nn.RMSNorm(K)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(K, 128, bias=False)
            self.self_attn.k_proj = nn.Linear(K, 128, bias=False)
            self.feed_forward = nn.Module()
            self.feed_forward.w1 = nn.Linear(K, 128, bias=False)
            self.feed_forward.w3 = nn.Linear(K, 128, bias=False)
            self.feed_forward.w2 = nn.Linear(128, K, bias=False)

        def __call__(self, x):
            h = self.operator_norm(x)
            a = self.self_attn.q_proj(h) + self.self_attn.k_proj(h)
            f = self.ffn_norm(x)
            m = self.feed_forward.w2(nn.silu(self.feed_forward.w1(f)) * self.feed_forward.w3(f))
            return x + m + mx.concatenate([a, a], axis=-1)

    blk = _MiniBlock()
    # Inject strong channel outliers into probe input so exponent p > 0 is chosen
    scale_vec = mx.where(mx.arange(K) % 16 == 0, 8.0, 0.5).astype(mx.bfloat16)
    x = (mx.random.normal((2, 16, K)).astype(mx.bfloat16)) * scale_vec
    y_before = blk(x)
    op_norm_before = mx.array(blk.operator_norm.weight)
    mx.eval(y_before, op_norm_before)

    # Attention is W6 (must NOT be folded), MLP is W4 (eligible for folding)
    bits_map = {
        "self_attn.q_proj": 6,
        "self_attn.k_proj": 6,
        "feed_forward.w1": 4,
        "feed_forward.w3": 4,
        "feed_forward.w2": 4,
    }
    folded = sbi._apply_foldable_rmsnorm_scaling(
        blk, [x], (), {}, bits_map, hadamard=True, max_bits=4
    )
    y_after = blk(x)
    mx.eval(y_after, blk.operator_norm.weight)

    assert folded <= 1
    assert float(mx.max(mx.abs(blk.operator_norm.weight - op_norm_before)).item()) == 0.0
    rel_err = float(
        mx.sqrt(mx.mean((y_after.astype(mx.float32) - y_before.astype(mx.float32)) ** 2))
        / mx.maximum(mx.sqrt(mx.mean(y_before.astype(mx.float32) ** 2)), mx.array(1e-6))
    )
    assert rel_err < 0.015


def test_foldable_rmsnorm_scaling_skips_mixed_switch_linear_and_router():
    """Norm groups with non-Linear sibling consumers (SwitchLinear or custom Router) are skipped."""
    from mlx_lm.models.switch_layers import SwitchLinear

    mx.random.seed(17)
    k_dim = 256
    scale_vec = mx.where(mx.arange(k_dim) % 16 == 0, 8.0, 0.5).astype(mx.bfloat16)
    x = mx.random.normal((2, 16, k_dim)).astype(mx.bfloat16) * scale_vec

    class _SwitchMoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(k_dim)
            self.mlp = nn.Module()
            self.mlp.shared_mlp = nn.Module()
            self.mlp.shared_mlp.gate_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.shared_mlp.up_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.shared_mlp.down_proj = nn.Linear(128, k_dim, bias=False)
            self.mlp.switch_mlp = nn.Module()
            self.mlp.switch_mlp.gate_proj = SwitchLinear(k_dim, 128, 4, bias=False)

        def __call__(self, h_in):
            h = self.post_attention_layernorm(h_in)
            shared = self.mlp.shared_mlp.down_proj(
                nn.silu(self.mlp.shared_mlp.gate_proj(h))
                * self.mlp.shared_mlp.up_proj(h)
            )
            idx = mx.zeros(h.shape[:-1], dtype=mx.uint32)
            routed = self.mlp.switch_mlp.gate_proj(h[..., None, :], idx).squeeze(-2)
            return h_in + shared + mx.concatenate([routed, routed], axis=-1)

    class _CustomRouter(nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.weight = mx.random.normal((4, width)) * 0.05

        def __call__(self, h_in):
            return h_in.astype(mx.float32) @ self.weight.astype(mx.float32).T

    class _RouterMoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(k_dim)
            self.mlp = nn.Module()
            self.mlp.gate = _CustomRouter(k_dim)
            self.mlp.shared_experts = nn.Module()
            self.mlp.shared_experts.gate_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.shared_experts.up_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.shared_experts.down_proj = nn.Linear(128, k_dim, bias=False)

        def __call__(self, h_in):
            h = self.post_attention_layernorm(h_in)
            score = (
                mx.sigmoid(self.mlp.gate(h))
                .mean(axis=-1, keepdims=True)
                .astype(h.dtype)
            )
            shared = self.mlp.shared_experts.down_proj(
                nn.silu(self.mlp.shared_experts.gate_proj(h))
                * self.mlp.shared_experts.up_proj(h)
            )
            return h_in + shared * score

    class _MismatchedWidthBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(k_dim)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.up_proj = nn.Linear(k_dim, 128, bias=False)
            self.mlp.extra_proj = nn.Linear(128, k_dim, bias=False)
            self.mlp.down_proj = nn.Linear(128, k_dim, bias=False)

        def __call__(self, h_in):
            h = self.post_attention_layernorm(h_in)
            mid = nn.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
            return h_in + self.mlp.down_proj(mid) + self.mlp.extra_proj(mid)

    cases = [
        (
            _SwitchMoEBlock(),
            {
                "mlp.shared_mlp.gate_proj": 4,
                "mlp.shared_mlp.up_proj": 4,
                "mlp.shared_mlp.down_proj": 4,
            },
        ),
        (
            _RouterMoEBlock(),
            {
                "mlp.shared_experts.gate_proj": 4,
                "mlp.shared_experts.up_proj": 4,
                "mlp.shared_experts.down_proj": 4,
            },
        ),
        (
            _MismatchedWidthBlock(),
            {
                "mlp.gate_proj": 4,
                "mlp.up_proj": 4,
                "mlp.down_proj": 4,
            },
        ),
    ]
    for blk, bits_map in cases:
        norm_before = mx.array(blk.post_attention_layernorm.weight)
        y_before = blk(x)
        mx.eval(norm_before, y_before)
        folded = sbi._apply_foldable_rmsnorm_scaling(
            blk, [x], (), {}, bits_map, hadamard=True, max_bits=4
        )
        y_after = blk(x)
        mx.eval(blk.post_attention_layernorm.weight, y_after)
        assert folded == 0
        assert bool(
            mx.array_equal(blk.post_attention_layernorm.weight, norm_before).item()
        )
        assert bool(mx.array_equal(y_after, y_before).item())


def test_foldable_rmsnorm_scaling_ignores_non_consuming_attention_params():
    """q/k norm, GDN conv/A_log/dt_bias do not disqualify the attention norm group."""
    mx.random.seed(13)
    k_dim = 256
    x = mx.random.normal((2, 16, k_dim)).astype(mx.bfloat16) * mx.where(
        mx.arange(k_dim) % 16 == 0, 8.0, 0.5
    ).astype(mx.bfloat16)

    class _GDNBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(k_dim)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(k_dim, 128, bias=False)
            self.self_attn.k_proj = nn.Linear(k_dim, 128, bias=False)
            self.self_attn.q_norm = nn.RMSNorm(128)
            self.self_attn.k_norm = nn.RMSNorm(128)
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(k_dim, 128, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(k_dim, 128, bias=False)
            self.linear_attn.conv1d = nn.Conv1d(128, 128, kernel_size=3, padding=1)
            self.linear_attn.norm = nn.RMSNorm(128)
            self.linear_attn.A_log = mx.zeros((128,))
            self.linear_attn.dt_bias = mx.zeros((128,))
            self.linear_attn.out_proj = nn.Linear(128, k_dim, bias=False)

        def __call__(self, h_in):
            h = self.input_layernorm(h_in)
            a = self.self_attn.q_norm(self.self_attn.q_proj(h)) * self.self_attn.k_norm(
                self.self_attn.k_proj(h)
            )
            g = self.linear_attn.conv1d(self.linear_attn.in_proj_qkv(h)) + (
                self.linear_attn.in_proj_z(h)
            )
            g = self.linear_attn.norm(g) * mx.sigmoid(
                self.linear_attn.A_log + self.linear_attn.dt_bias
            )
            return h_in + self.linear_attn.out_proj(g) + mx.concatenate([a, a], axis=-1)

    blk = _GDNBlock()
    bits_map = {
        "self_attn.q_proj": 4,
        "self_attn.k_proj": 4,
        "linear_attn.in_proj_qkv": 4,
        "linear_attn.in_proj_z": 4,
    }
    y_before = blk(x)
    norm_before = mx.array(blk.input_layernorm.weight)
    mx.eval(y_before, norm_before)

    folded = sbi._apply_foldable_rmsnorm_scaling(
        blk, [x], (), {}, bits_map, hadamard=False, max_bits=4
    )
    y_after = blk(x)
    mx.eval(y_after, blk.input_layernorm.weight)

    assert folded == 1
    assert not bool(mx.array_equal(blk.input_layernorm.weight, norm_before).item())
    rel_err = float(
        mx.sqrt(
            mx.mean((y_after.astype(mx.float32) - y_before.astype(mx.float32)) ** 2)
        )
        / mx.maximum(mx.sqrt(mx.mean(y_before.astype(mx.float32) ** 2)), mx.array(1e-6))
    )
    assert rel_err < 0.015


def test_foldable_rmsnorm_scaling_rejects_k_dim_wide_conv_and_norm():
    """A k_dim-wide Conv1d or RMSNorm under the attention prefix may read the norm output."""
    mx.random.seed(19)
    k_dim = 128
    x = mx.random.normal((2, 8, k_dim)).astype(mx.bfloat16)

    class _ConvConsumerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(k_dim)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(k_dim, k_dim, bias=False)
            self.self_attn.conv = nn.Conv1d(k_dim, k_dim, kernel_size=3, padding=1)

        def __call__(self, h_in):
            h = self.input_layernorm(h_in)
            return self.self_attn.q_proj(h) + self.self_attn.conv(h)

    class _NormConsumerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(k_dim)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(k_dim, k_dim, bias=False)
            self.self_attn.extra_norm = nn.RMSNorm(k_dim)

        def __call__(self, h_in):
            h = self.input_layernorm(h_in)
            return self.self_attn.q_proj(h) + self.self_attn.extra_norm(h)

    for blk in (_ConvConsumerBlock(), _NormConsumerBlock()):
        bits_map = {"self_attn.q_proj": 4}
        norm_before = mx.array(blk.input_layernorm.weight)
        y_before = blk(x)
        mx.eval(norm_before, y_before)
        folded = sbi._apply_foldable_rmsnorm_scaling(
            blk, [x], (), {}, bits_map, hadamard=False, max_bits=4
        )
        y_after = blk(x)
        mx.eval(blk.input_layernorm.weight, y_after)
        assert folded == 0
        assert bool(mx.array_equal(blk.input_layernorm.weight, norm_before).item())
        assert bool(mx.array_equal(y_after, y_before).item())


@requires_sym_kernels
def test_yaqa_fisher_knapsack_and_quantize_model_gptaq_end_to_end():
    """YAQA Fisher knapsack + 4-stage quantize_model_gptaq convert a mini decoder cleanly."""
    mx.random.seed(23)
    K, V = 128, 64

    class _ToyDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.operator_norm = nn.RMSNorm(K)
            self.ffn_norm = nn.RMSNorm(K)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(K, K, bias=False)
            self.self_attn.o_proj = nn.Linear(K, K, bias=False)
            self.feed_forward = nn.Module()
            self.feed_forward.w1 = nn.Linear(K, K, bias=False)
            self.feed_forward.w3 = nn.Linear(K, K, bias=False)
            self.feed_forward.w2 = nn.Linear(K, K, bias=False)

        def __call__(self, x):
            x = x + self.self_attn.o_proj(self.self_attn.q_proj(self.operator_norm(x)))
            f = self.ffn_norm(x)
            return x + self.feed_forward.w2(
                nn.silu(self.feed_forward.w1(f)) * self.feed_forward.w3(f)
            )

    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(V, K)
            self.layers = [_ToyDecoderLayer(), _ToyDecoderLayer()]
            self.lm_head = nn.Linear(K, V, bias=False)

        def __call__(self, ids):
            h = self.embed_tokens(ids)
            for lyr in self.layers:
                h = lyr(h)
            return self.lm_head(h)

    model = _ToyLM()
    batches = [mx.random.randint(0, V, (2, 16)).astype(mx.int32) for _ in range(2)]
    ref_logits = model(batches[0])
    mx.eval(ref_logits)

    plan = sbi.plan_sym_bits_by_yaqa_fisher(model, batches, target_bpw=5.0, hadamard=True)
    assert len(plan) == 10
    assert set(plan.values()).issubset({4, 6, 8})
    assert any(b > 4 for b in plan.values())

    qcfg = sbi.quantize_model_gptaq(
        model, batches, preset="auto_47", hadamard=True, bit_plan=plan
    )
    assert qcfg["asymmetric_gptaq"] is True
    assert len(qcfg["layers"]) == 10
    assert all(
        isinstance(mod, sbi.SymBlockLinear)
        for p, mod in model.named_modules()
        if p in qcfg["layers"]
    )
    got_logits = model(batches[0])
    mx.eval(got_logits)
    assert got_logits.shape == ref_logits.shape
    assert bool(mx.all(mx.isfinite(got_logits)).item())


def test_solve_bit_knapsack_direct_4_to_8_upgrade_and_budget():
    """Rate-distortion knapsack supports direct 4->8 jumps and never exceeds byte budget."""
    sens = {
        "a": ({4: 1.0, 6: 0.99, 8: 0.0}, 1024),  # 4->8 gives huge gain/byte vs 4->6
        "b": ({4: 0.1, 6: 0.05, 8: 0.0}, 1024),
    }
    # Budget for +2 bits average across 2048 elems = 512 bytes = enough for 'a' 4->8 (512 bytes)
    plan = sbi._solve_bit_knapsack(sens, target_bpw=6.125)
    assert plan["a"] == 8
    assert plan["b"] == 4


@pytest.mark.parametrize("bits", [2, 3, 5, 14, 22, 23, 25])
def test_v4_nonuniform_and_vq_pack_dequant_qmv_nax_and_mixed_fp16_scales(bits: int):
    """All V4/V4.6 non-uniform and VQ bit-widths match reference dequant and preserve bf16 activations."""
    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(100 + bits)
    N, K = 64, 256
    w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.03
    x_dec = mx.random.normal((1, K)).astype(mx.bfloat16)
    x_pre = mx.random.normal((32, K)).astype(mx.bfloat16)
    pw, sc = sbi.pack_sym_weights(w, bits, hadamard=True, mse_clip=True, scale_dtype=mx.float16)
    mx.eval(pw, sc)

    assert sc.dtype == mx.float16
    assert pw.shape == (N, sbi._sym_pack_words(K, bits))
    dq_rot = fast.sym_dequant(pw, sc, bits).astype(mx.float32)
    dq = mx.hadamard_transform(dq_rot.reshape(N, K // 128, 128)).reshape(N, K)

    lin = sbi.SymBlockLinear(K, N, bits=bits, hadamard=True, dtype=mx.float16)
    lin.weight = pw
    lin.scales = sc
    y_dec = lin(x_dec)
    y_pre = lin(x_pre)
    mx.eval(y_dec, y_pre)

    assert y_dec.dtype == mx.bfloat16
    assert y_pre.dtype == mx.bfloat16
    ref_dec = (x_dec.astype(mx.float32) @ dq.T).astype(mx.bfloat16)
    ref_pre = (x_pre.astype(mx.float32) @ dq.T).astype(mx.bfloat16)
    assert float(mx.max(mx.abs(y_dec.astype(mx.float32) - ref_dec.astype(mx.float32))).item()) < 0.05
    rel_pre = float(
        mx.sqrt(mx.mean((y_pre.astype(mx.float32) - ref_pre.astype(mx.float32)) ** 2))
        / mx.maximum(mx.sqrt(mx.mean(ref_pre.astype(mx.float32) ** 2)), mx.array(1e-6))
    )
    assert rel_pre < 0.025


def test_v4_sqnr_hierarchy_w2n_w2v8_w25v4_w3n_w3v4_w4n_w5n():
    """VQ and Lloyd-Max tiers form a strictly improving Gaussian SQNR hierarchy."""
    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(77)
    N, K = 128, 512
    w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05
    wf = w.astype(mx.float32)
    sig = float(mx.mean(wf * wf).item())
    sqnrs: dict[int, float] = {}
    for bits in (2, 22, 25, 3, 23, 14, 5, 6):
        pw, sc = sbi.pack_sym_weights(w, bits, hadamard=True, mse_clip=True, scale_dtype=mx.float16)
        dq = mx.hadamard_transform(
            fast.sym_dequant(pw, sc, bits).astype(mx.float32).reshape(N, K // 128, 128)
        ).reshape(N, K)
        mse = float(mx.mean((wf - dq) ** 2).item())
        sqnrs[bits] = 10.0 * float(mx.log10(mx.array(sig / max(mse, 1e-12))).item())

    assert sqnrs[22] > sqnrs[2] + 0.5
    assert sqnrs[25] > sqnrs[22] + 2.0
    assert sqnrs[23] > sqnrs[3] + 0.8
    assert sqnrs[23] > sqnrs[25] + 2.5
    assert sqnrs[5] > sqnrs[14] + 5.0
    assert sqnrs[6] > sqnrs[5] + 4.0


def test_sharded_safetensors_writer_single_empty_and_multishard(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_writer = sbi._ShardedSafetensorsWriter(empty_dir, max_shard_bytes=1024)
    empty_writer.flush(force_single=False)
    empty_writer.finalize()
    assert list(empty_dir.iterdir()) == []

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    a = mx.arange(16, dtype=mx.float32)
    b = mx.ones((4, 4), dtype=mx.float16)
    single_writer = sbi._ShardedSafetensorsWriter(single_dir, max_shard_bytes=10_000)
    single_writer.emit("a.weight", a)
    single_writer.emit("b.weight", b)
    single_writer.finalize()
    assert (single_dir / "model.safetensors").exists()
    assert not (single_dir / "model.safetensors.index.json").exists()
    loaded_single = mx.load(str(single_dir / "model.safetensors"))
    assert set(loaded_single.keys()) == {"a.weight", "b.weight"}
    assert bool(mx.array_equal(loaded_single["a.weight"], a).item())
    assert bool(mx.array_equal(loaded_single["b.weight"], b).item())

    flushed_single_dir = tmp_path / "flushed_single"
    flushed_single_dir.mkdir()
    flushed_writer = sbi._ShardedSafetensorsWriter(
        flushed_single_dir, max_shard_bytes=10_000
    )
    flushed_writer.emit("a.weight", a)
    flushed_writer.flush(force_single=False)
    flushed_writer.finalize()
    assert (flushed_single_dir / "model.safetensors").exists()
    assert not (flushed_single_dir / "model.safetensors.index.json").exists()
    assert list(flushed_single_dir.glob("*.tmp.safetensors")) == []

    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    t0 = mx.arange(32, dtype=mx.float32)  # 128 bytes
    t1 = mx.arange(32, 64, dtype=mx.float32)  # 128 bytes
    t2 = mx.arange(64, 96, dtype=mx.float32)  # 128 bytes
    multi_writer = sbi._ShardedSafetensorsWriter(multi_dir, max_shard_bytes=150)
    multi_writer.emit("t0.weight", t0)
    multi_writer.emit("t1.weight", t1)
    multi_writer.emit("t2.weight", t2)
    multi_writer.finalize()

    assert not (multi_dir / "model.safetensors").exists()
    assert list(multi_dir.glob("*.tmp.safetensors")) == []
    index = json.loads((multi_dir / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == t0.nbytes + t1.nbytes + t2.nbytes
    assert index["weight_map"] == {
        "t0.weight": "model-00001-of-00003.safetensors",
        "t1.weight": "model-00002-of-00003.safetensors",
        "t2.weight": "model-00003-of-00003.safetensors",
    }
    for key, expected in (("t0.weight", t0), ("t1.weight", t1), ("t2.weight", t2)):
        shard_path = multi_dir / index["weight_map"][key]
        assert shard_path.exists()
        got = mx.load(str(shard_path))[key]
        assert bool(mx.array_equal(got, expected).item())


def test_refit_block_scales_full_h_3d_parity_and_finite_guards():
    mx.random.seed(11)
    batch_e, n_out, k_in = 3, 6, 256
    n_groups = k_in // sbi.SYM_GROUP_SIZE
    w3 = mx.random.normal((batch_e, n_out, k_in)).astype(mx.float32) * 0.2
    q3 = mx.clip(
        mx.round(mx.random.normal((batch_e, n_out, k_in)) * 2.0), -7.0, 7.0
    ).astype(mx.float32)
    cur_s3 = mx.full((batch_e, n_out, n_groups), 0.05, dtype=mx.float32)
    a_mat = mx.random.normal((batch_e, k_in, k_in)).astype(mx.float32) * 0.05
    h3 = (
        mx.matmul(mx.swapaxes(a_mat, -1, -2), a_mat)
        + mx.eye(k_in, dtype=mx.float32)[None]
    )
    rhs3 = mx.random.normal((batch_e, n_out, k_in)).astype(mx.float32) * 0.02
    mx.eval(w3, q3, cur_s3, h3, rhs3)

    for rhs_arg in (None, rhs3):
        got_3d = sbi._refit_block_scales_full_h(
            w3, q3, cur_s3, h3, mx.float16, rhs=rhs_arg
        )
        expected_2d = mx.stack(
            [
                sbi._refit_block_scales_full_h(
                    w3[e],
                    q3[e],
                    cur_s3[e],
                    h3[e],
                    mx.float16,
                    rhs=(None if rhs_arg is None else rhs_arg[e]),
                )
                for e in range(batch_e)
            ],
            axis=0,
        )
        mx.eval(got_3d, expected_2d)
        assert got_3d.shape == (batch_e, n_out, n_groups)
        np.testing.assert_allclose(
            np.array(got_3d), np.array(expected_2d), rtol=1e-5, atol=1e-5
        )

    bad_rhs_2d = mx.full((n_out, k_in), float("nan"), dtype=mx.float32)
    guarded_2d = sbi._refit_block_scales_full_h(
        w3[0], q3[0], cur_s3[0], h3[0], mx.float16, rhs=bad_rhs_2d
    )
    mx.eval(guarded_2d)
    assert bool(mx.all(mx.isfinite(guarded_2d)).item())
    np.testing.assert_array_equal(np.array(guarded_2d), np.array(cur_s3[0]))

    bad_rhs_3d = mx.concatenate(
        [
            mx.full((1, n_out, k_in), float("inf"), dtype=mx.float32),
            mx.full((1, n_out, k_in), float("nan"), dtype=mx.float32),
            rhs3[2:3],
        ],
        axis=0,
    )
    guarded_3d = sbi._refit_block_scales_full_h(
        w3, q3, cur_s3, h3, mx.float16, rhs=bad_rhs_3d
    )
    ref_expert2 = sbi._refit_block_scales_full_h(
        w3[2], q3[2], cur_s3[2], h3[2], mx.float16, rhs=rhs3[2]
    )
    mx.eval(guarded_3d, ref_expert2)
    assert bool(mx.all(mx.isfinite(guarded_3d)).item())
    np.testing.assert_array_equal(np.array(guarded_3d[0]), np.array(cur_s3[0]))
    np.testing.assert_array_equal(np.array(guarded_3d[1]), np.array(cur_s3[1]))
    np.testing.assert_allclose(
        np.array(guarded_3d[2]), np.array(ref_expert2), rtol=1e-5, atol=1e-5
    )


def test_prepare_expert_batch_gram_parity():
    from omlx import _sym_streaming

    mx.random.seed(19)
    n_experts, n_out, k_in = 3, 4, 256
    n_groups = k_in // sbi.SYM_GROUP_SIZE
    w_all = mx.random.normal((n_experts, n_out, k_in)).astype(mx.float16) * 0.1
    base = mx.random.normal((k_in, k_in)).astype(mx.float32) * 0.05
    h_sh = base.T @ base + mx.eye(k_in, dtype=mx.float32)
    h_qq_list = [h_sh * (1.0 + 0.2 * e) for e in range(n_experts)]
    h_qb_list = [
        h_sh * (1.0 + 0.1 * e) + 0.01 * mx.eye(k_in, dtype=mx.float32)
        for e in range(n_experts)
    ]
    counts_list = [0, 32, 128]
    prior_n = 64.0
    shrink = 1.0

    wf_no_had, h_no_had, rhs_zero, h_diag_no_had = (
        _sym_streaming._prepare_expert_batch_gram(
            w_all,
            0,
            n_experts,
            h_qq_list,
            h_qb_list,
            counts_list,
            h_sh,
            hadamard=False,
            alpha=0.0,
            shrink=shrink,
            prior_n=prior_n,
        )
    )
    mx.eval(wf_no_had, h_no_had, h_diag_no_had)
    assert rhs_zero is None
    assert wf_no_had.shape == (n_experts, n_out, n_groups, sbi.SYM_GROUP_SIZE)
    assert h_no_had.shape == (n_experts, k_in, k_in)
    assert h_diag_no_had.shape == (n_experts, 1, n_groups, sbi.SYM_GROUP_SIZE)
    np.testing.assert_allclose(
        np.array(wf_no_had.reshape(n_experts, n_out, k_in)),
        np.array(w_all.astype(mx.float32)),
        rtol=1e-6,
        atol=1e-6,
    )

    alpha = 0.5
    wf_had, h_had, rhs_had, h_diag_had = _sym_streaming._prepare_expert_batch_gram(
        w_all,
        0,
        n_experts,
        h_qq_list,
        h_qb_list,
        counts_list,
        h_sh,
        hadamard=True,
        alpha=alpha,
        shrink=shrink,
        prior_n=prior_n,
    )
    assert rhs_had is not None
    mx.eval(wf_had, h_had, rhs_had, h_diag_had)

    expected_wf = mx.hadamard_transform(
        w_all.astype(mx.float32).reshape(
            n_experts * n_out, n_groups, sbi.SYM_GROUP_SIZE
        )
    ).reshape(n_experts, n_out, n_groups, sbi.SYM_GROUP_SIZE)
    np.testing.assert_allclose(
        np.array(wf_had), np.array(expected_wf), rtol=1e-5, atol=1e-5
    )

    exp_h0 = sbi._shrink_sym_gram(h_sh, shrink)[0]
    np.testing.assert_allclose(
        np.array(h_had[0]), np.array(exp_h0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(
        np.array(rhs_had[0]), np.zeros((n_out, k_in), dtype=np.float32)
    )

    raw_qq1 = (h_qq_list[1] + prior_n * h_sh) / (32.0 + prior_n)
    raw_qb1 = (h_qb_list[1] + prior_n * h_sh) / (32.0 + prior_n)
    exp_h1 = sbi._shrink_sym_gram(raw_qq1, shrink)[0]
    exp_rhs1 = alpha * (expected_wf[1].reshape(n_out, k_in) @ (raw_qb1.T - raw_qq1))
    mx.eval(exp_h1, exp_rhs1)
    np.testing.assert_allclose(
        np.array(h_had[1]), np.array(exp_h1), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.array(rhs_had[1]), np.array(exp_rhs1), rtol=1e-5, atol=1e-5
    )


def test_streaming_cross_shard_deferred_scales_first_and_multishard_output(tmp_path):
    mx.random.seed(123)
    w_src = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    w_q, w_s, w_b = mx.quantize(w_src, group_size=64, bits=4, mode="affine")
    w_lm = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    mx.eval(w_q, w_s, w_b, w_lm)

    cfg = {
        "model_type": "tiny_lm",
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }

    src_single = tmp_path / "src_single"
    src_single.mkdir()
    (src_single / "config.json").write_text(json.dumps(cfg))
    _write_ordered_safetensors(
        src_single / "model.safetensors",
        [
            ("layers.0.self_attn.q_proj.weight", w_q),
            ("layers.0.self_attn.q_proj.scales", w_s),
            ("layers.0.self_attn.q_proj.biases", w_b),
            ("lm_head.weight", w_lm),
        ],
    )
    out_single = tmp_path / "out_single"
    qcfg_single = quantize_checkpoint_streaming(
        src_single, out_single, preset="w6s", include_quantized=True, mse_clip=False
    )
    single_weights = mx.load(str(out_single / "model.safetensors"))

    src_cross = tmp_path / "src_cross_scales_first"
    src_cross.mkdir()
    (src_cross / "config.json").write_text(json.dumps(cfg))
    _write_ordered_safetensors(
        src_cross / "model-00001-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.scales", w_s)],
    )
    _write_ordered_safetensors(
        src_cross / "model-00002-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.biases", w_b)],
    )
    _write_ordered_safetensors(
        src_cross / "model-00003-of-00003.safetensors",
        [("layers.0.self_attn.q_proj.weight", w_q), ("lm_head.weight", w_lm)],
    )
    (src_cross / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "layers.0.self_attn.q_proj.scales": "model-00001-of-00003.safetensors",
                    "layers.0.self_attn.q_proj.biases": "model-00002-of-00003.safetensors",
                    "layers.0.self_attn.q_proj.weight": "model-00003-of-00003.safetensors",
                    "lm_head.weight": "model-00003-of-00003.safetensors",
                },
            }
        )
    )

    out_multi = tmp_path / "out_multi"
    qcfg_multi = quantize_checkpoint_streaming(
        src_cross,
        out_multi,
        preset="w6s",
        include_quantized=True,
        mse_clip=False,
        max_shard_bytes=16_384,
    )
    assert qcfg_multi == qcfg_single
    assert (out_multi / "model.safetensors.index.json").exists()
    assert not (out_multi / "model.safetensors").exists()

    index = json.loads((out_multi / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].keys()) == set(single_weights.keys())
    reloaded: dict[str, mx.array] = {}
    for shard_name in sorted(set(index["weight_map"].values())):
        reloaded.update(mx.load(str(out_multi / shard_name)))
    for k, expected in single_weights.items():
        assert bool(mx.array_equal(reloaded[k], expected).item())


@requires_sym_kernels
@pytest.mark.parametrize("bits", [6, 8])
def test_sym_qmm_t_nax_prefill_dispatch_matches_dequant(bits):
    if not fast.sym_int_nax_available():
        pytest.skip("NAX kernels unavailable")
    rng = np.random.default_rng(700 + bits)
    weight = mx.array(
        (rng.standard_normal((4096, 256)) * 0.05).astype(np.float32), mx.bfloat16
    )
    packed, scales = pack_sym_weights(weight, bits, hadamard=False)
    x = mx.array(
        (rng.standard_normal((256, 256)) * 0.5).astype(np.float32), mx.bfloat16
    )
    qa, sa = fast.sym_a8_stage_a(x, hadamard=False)
    out = fast.sym_qmm_t_nax(qa, sa, packed, scales, bits)
    ref = (
        x.astype(mx.float32)
        @ fast.sym_dequant(packed, scales, bits).astype(mx.float32).T
    )
    mx.eval(out, ref)
    rmse = float(
        mx.sqrt(mx.mean((out.astype(mx.float32) - ref) ** 2)) / mx.sqrt(mx.mean(ref**2))
    )
    assert rmse < 0.02


def test_plan_sym_bits_by_sensitivity_optional_layer_and_routed_scores():
    from omlx.sym_block_int import SymSwitchLinear, plan_sym_bits_by_sensitivity

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 128, bias=False)
            self.mlp = nn.Module()
            self.mlp.switch_mlp = nn.Module()
            w = mx.random.normal((2, 128, 256), key=mx.random.key(7)).astype(mx.float16)
            experts = [pack_sym_weights(w[e], bits=6, hadamard=False) for e in range(2)]
            sw = SymSwitchLinear(256, 128, 2, bits=6, hadamard=False)
            sw.weight = mx.stack([p for p, _ in experts], axis=0)
            sw.scales = mx.stack([s for _, s in experts], axis=0)
            self.mlp.switch_mlp.down_proj = sw

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = [_Layer(), _Layer()]

    mx.random.seed(11)
    model = _ToyModel()
    # Make layer 0 and layer 1 have identical weights & Hessians so only scores break ties.
    model.model.layers[1].self_attn.q_proj.weight = model.model.layers[
        0
    ].self_attn.q_proj.weight
    model.model.layers[1].mlp.switch_mlp.down_proj.weight = model.model.layers[
        0
    ].mlp.switch_mlp.down_proj.weight
    model.model.layers[1].mlp.switch_mlp.down_proj.scales = model.model.layers[
        0
    ].mlp.switch_mlp.down_proj.scales
    eye = mx.eye(256, dtype=mx.float32)
    hessians = {
        "model.layers.0.self_attn.q_proj": eye,
        "model.layers.1.self_attn.q_proj": eye,
        "model.layers.0.mlp.switch_mlp.down_proj": eye,
        "model.layers.1.mlp.switch_mlp.down_proj": eye,
    }

    # Default YAQA path is identical whether scores are omitted or passed as None.
    plan_default = plan_sym_bits_by_sensitivity(
        model, hessians, target_bpw=5.0, hadamard=False
    )
    plan_explicit_none = plan_sym_bits_by_sensitivity(
        model,
        hessians,
        target_bpw=5.0,
        hadamard=False,
        layer_scores=None,
        routed_scores=None,
    )
    assert plan_default == plan_explicit_none

    # Layer 1 has higher dense score; layer 0 has higher routed score.
    plan_scored = plan_sym_bits_by_sensitivity(
        model,
        hessians,
        target_bpw=5.0,
        hadamard=False,
        layer_scores={"0": 1.0, "1": 10.0},
        routed_scores={"0": 10.0, "1": 1.0},
    )
    assert (
        plan_scored["model.layers.1.self_attn.q_proj"]
        >= plan_scored["model.layers.0.self_attn.q_proj"]
    )
    assert (
        plan_scored["model.layers.0.mlp.switch_mlp.down_proj"]
        >= plan_scored["model.layers.1.mlp.switch_mlp.down_proj"]
    )
@pytest.mark.parametrize(
    "bad_bpw", [0.0, -1.5, float("nan"), float("inf"), float("-inf")]
)
def test_estimate_sym_block_int_rejects_nonpositive_or_nonfinite_target_bpw(
    tmp_path, bad_bpw
):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(ValueError, match="target_bpw"):
        sbi.estimate_sym_block_int(src, "w6s", target_bpw=bad_bpw)


def test_quantize_checkpoint_and_streaming_reject_same_directory(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
    src_link = tmp_path / "src-link"
    src_link.symlink_to(src)

    for target in (src, src_link):
        with pytest.raises(ValueError, match="must differ"):
            sbi.quantize_checkpoint(src, target, preset="w6s")
        with pytest.raises(ValueError, match="must differ"):
            sbi.quantize_checkpoint_streaming(src, target, preset="w6s")


def test_save_sym_block_int_checkpoint_cleans_stale_shards(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "llama"}) + "\n")
    (src_dir / "tokenizer.json").write_text("{}\n")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "model-00001-of-00003.safetensors").write_bytes(b"stale1")
    (out_dir / "model-00002-of-00003.safetensors").write_bytes(b"stale2")
    (out_dir / "model-00001.tmp.safetensors").write_bytes(b"stale-tmp")
    (out_dir / "model.safetensors.index.json").write_text('{"stale": true}\n')
    (out_dir / "keep.txt").write_text("preserve\n")

    class _TwoTensorModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = mx.arange(32, dtype=mx.float32)
            self.w1 = mx.arange(32, 64, dtype=mx.float32)

    model = _TwoTensorModel()
    qcfg = {"layers": {}, "hadamard": True, "mse_clip": True}

    save_sym_block_int_checkpoint(
        model, src_dir, out_dir, dict(qcfg), preserve_mtp=False
    )
    assert (out_dir / "model.safetensors").exists()
    assert not (out_dir / "model-00001-of-00003.safetensors").exists()
    assert not (out_dir / "model-00002-of-00003.safetensors").exists()
    assert not (out_dir / "model-00001.tmp.safetensors").exists()
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert (out_dir / "keep.txt").exists()

    (out_dir / "model-00099.tmp.safetensors").write_bytes(b"stale-tmp-2")
    save_sym_block_int_checkpoint(
        model,
        src_dir,
        out_dir,
        dict(qcfg),
        preserve_mtp=False,
        max_shard_bytes=128,
    )
    assert not (out_dir / "model.safetensors").exists()
    assert not (out_dir / "model-00099.tmp.safetensors").exists()
    index = json.loads((out_dir / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values()) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }


def test_sharded_safetensors_writer_cleans_stale_shards_before_writing(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "model-00001-of-00002.safetensors").write_bytes(b"stale1")
    (out_dir / "model-00002-of-00002.safetensors").write_bytes(b"stale2")
    (out_dir / "model-00001.tmp.safetensors").write_bytes(b"stale-tmp")
    (out_dir / "model.safetensors.index.json").write_text('{"stale": true}\n')
    (out_dir / "config.json").write_text("{}\n")

    t0 = mx.arange(32, dtype=mx.float32)
    t1 = mx.arange(32, 64, dtype=mx.float32)
    writer = sbi._ShardedSafetensorsWriter(out_dir, max_shard_bytes=10_000)
    writer.emit("t0.weight", t0)
    writer.finalize()

    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "config.json").exists()
    assert not (out_dir / "model-00001-of-00002.safetensors").exists()
    assert not (out_dir / "model-00002-of-00002.safetensors").exists()
    assert not (out_dir / "model-00001.tmp.safetensors").exists()
    assert not (out_dir / "model.safetensors.index.json").exists()

    (out_dir / "model-00099.tmp.safetensors").write_bytes(b"stale-tmp-2")
    multi_writer = sbi._ShardedSafetensorsWriter(out_dir, max_shard_bytes=128)
    multi_writer.emit("t0.weight", t0)
    multi_writer.emit("t1.weight", t1)
    multi_writer.finalize()

    assert not (out_dir / "model.safetensors").exists()
    assert not (out_dir / "model-00099.tmp.safetensors").exists()
    assert list(out_dir.glob("*.tmp.safetensors")) == []
    index = json.loads((out_dir / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {
        "t0.weight": "model-00001-of-00002.safetensors",
        "t1.weight": "model-00002-of-00002.safetensors",
    }
    loaded_t0 = mx.load(str(out_dir / "model-00001-of-00002.safetensors"))["t0.weight"]
    loaded_t1 = mx.load(str(out_dir / "model-00002-of-00002.safetensors"))["t1.weight"]
    assert bool(mx.array_equal(loaded_t0, t0).item())
    assert bool(mx.array_equal(loaded_t1, t1).item())
