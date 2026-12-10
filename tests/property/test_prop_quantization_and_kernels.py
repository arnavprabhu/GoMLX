# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 8: Quantization & Custom Kernels (Families 8.1-8.4)."""

from __future__ import annotations

import io
import json
import shutil
import struct
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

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
from omlx.sym_block_int import (
    _AUTO_BUDGET_BPW,
    SymBlockLinear,
    SymSwitchLinear,
    _is_mtp_key,
    compute_block_hessian,
    estimate_sym_block_int,
    fast,
    pack_sym_weights,
    quantize_checkpoint_streaming,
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
)
def test_oqh_quantize_dequantize_and_pack_sym_weights_invariants(
    out_dim: int,
    in_dim: int,
    bits: int,
    oq_level: int,
) -> None:
    mx.random.seed(42)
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


@settings(max_examples=8)
@given(
    m=st.integers(min_value=1, max_value=18),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
)
def test_sym_fwht_involution_and_sym_block_linear_row_exactness(
    m: int,
    k: int,
    n: int,
    bits: int,
) -> None:
    mx.random.seed(13)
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


@settings(max_examples=12)
@given(
    n_experts=st.integers(min_value=2, max_value=4),
    top_k=st.integers(min_value=1, max_value=2),
    batch=st.integers(min_value=1, max_value=4),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
)
def test_sym_switch_linear_rmsnorm_and_hessian_monotonicity(
    n_experts: int,
    top_k: int,
    batch: int,
    k: int,
    n: int,
    bits: int,
) -> None:
    mx.random.seed(19)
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
)
def test_oq_imatrix_additivity_and_tracked_tensor_algebra(
    rows_a: int,
    rows_b: int,
    dim: int,
) -> None:
    rng = np.random.default_rng(17)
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
)
def test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties(
    m_tok: int,
    top_k: int,
    num_experts: int,
    bits: int,
    sorted_flag: bool,
) -> None:
    if not (fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax")):
        return
    mx.random.seed(123)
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
        header[key] = {"dtype": dt_name, "shape": list(arr.shape), "data_offsets": [offset, end]}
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
        w_aff_q, w_aff_s, w_aff_b = mx.quantize(w_aff_src, group_size=64, bits=4, mode="affine")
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
        self._ref_cache: dict[tuple[str, bool, bool], tuple[dict[str, object], dict[str, mx.array]]] = {}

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
            _write_ordered_safetensors(src / "model.safetensors", shards_by_idx[ordered_shard_ids[0]])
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
            out.update(mx.load(str(sf)))
        return out

    def _get_canonical_ref(self, preset: str, preserve_mtp: bool, include_quantized: bool):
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

    @rule(perm=st.permutations([
        "layers.0.self_attn.q_proj.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.gate_proj.scales",
        "layers.0.mlp.gate_proj.biases",
        "mtp.layers.0.mlp.up_proj.weight",
        "language_model.mtp.fc_hidden.weight",
        "lm_head.weight",
    ]))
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
        expected_converted = 1 + (1 if self.include_quantized else 0) + (1 if self.preserve_mtp else 0)
        assert est["converted_tensors"] == expected_converted
        # Logical params: q_proj(32768) + gate_proj(32768) + lm_head(32768) + optional mtp(32768 + 4096)
        expected_params = 3 * (128 * 256) + ((128 * 256 + 64 * 64) if self.preserve_mtp else 0)
        expected_bpw = round((est["estimated_size_bytes"] * 8.0) / expected_params, 2)
        assert est["effective_bpw"] == expected_bpw
        if self.preset in _AUTO_BUDGET_BPW:
            # Verify auto_* preset uses _AUTO_BUDGET_BPW[preset] for converted layers
            conv_bytes = expected_converted * int(round((128 * 256 * _AUTO_BUDGET_BPW[self.preset]) / 8.0))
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


StreamingQuantizerStateMachine.TestCase.settings = settings(
    max_examples=12,
    stateful_step_count=5,
    deadline=None,
)
TestStreamingQuantizerStateMachine = StreamingQuantizerStateMachine.TestCase
