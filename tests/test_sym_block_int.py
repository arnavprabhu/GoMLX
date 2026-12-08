# SPDX-License-Identifier: Apache-2.0
"""Tests for GoMLX Symmetric Block-Integer (W8S / W6S / W4S, GS=128) kernels and layers."""

from __future__ import annotations

import json
import numpy as np
import pytest
import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.quant_matmul import fast
from omlx.sym_block_int import (
    SYM_QUANT_METHOD,
    SymBlockLinear,
    convert_model_to_sym_block_int,
    install_sym_block_int_shells,
    save_sym_block_int_checkpoint,
    sym_block_shared_call,
)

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
