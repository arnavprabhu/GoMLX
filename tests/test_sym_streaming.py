# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the V4 streaming quantizer in omlx._sym_streaming."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx import _sym_streaming as streaming
from omlx import _sym_vq, oq
from omlx import sym_block_int as sbi


class _IdentityLayer(nn.Module):
    """Minimal decoder layer for streaming checkpoint tests."""

    is_linear = True

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden)

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        out: mx.array = self.input_layernorm(x)
        return out


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_IdentityLayer(hidden)]
        self.norm = nn.RMSNorm(hidden)


class _TinyStreamingModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.model = _TinyInnerModel(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def _write_tiny_checkpoint(
    src: Path,
    *,
    vocab: int = 32,
    hidden: int = 64,
    extra_tensors: dict[str, mx.array] | None = None,
) -> dict[str, mx.array]:
    src.mkdir(parents=True, exist_ok=True)
    mx.random.seed(11)
    tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": (mx.random.normal((vocab, hidden)) * 0.05).astype(
            mx.bfloat16
        ),
        "model.layers.0.input_layernorm.weight": mx.ones((hidden,), dtype=mx.bfloat16),
        "model.norm.weight": mx.ones((hidden,), dtype=mx.bfloat16),
        "lm_head.weight": (mx.random.normal((vocab, hidden)) * 0.05).astype(
            mx.bfloat16
        ),
    }
    if extra_tensors:
        tensors.update(extra_tensors)
    mx.eval(*tensors.values())
    mx.save_safetensors(str(src / "model.safetensors"), tensors)
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_v4",
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "vocab_size": vocab,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return tensors


def _make_stub_uniform_kernel(mode: str, *, qmin: float) -> object:
    """Deterministic Python stand-in for oq._code_refine_kernel()."""

    def _kernel(
        *,
        inputs: list[mx.array],
        template: list[tuple[str, int]],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, int]],
        output_dtypes: list[mx.Dtype],
    ) -> tuple[mx.array, mx.array]:
        u_blk, s_blk, r_blk, _h_blk = inputs
        if mode == "noop":
            return u_blk, mx.zeros_like(u_blk)
        if mode == "worsen":
            qmax_u = float(dict(template)["QMAX"])
            new_u = mx.where(
                u_blk > qmax_u / 2.0, mx.zeros_like(u_blk), mx.full(u_blk.shape, qmax_u)
            )
            delta = (new_u - u_blk) * s_blk[:, None]
            return new_u, delta
        if mode == "nonfinite":
            new_u = u_blk
            delta = mx.full(u_blk.shape, float("inf"), dtype=mx.float32)
            return new_u, delta
        if mode == "improve":
            qmax_u = float(dict(template)["QMAX"])
            step = mx.where(r_blk > 0.0, -1.0, mx.where(r_blk < 0.0, 1.0, 0.0))
            new_u = mx.clip(u_blk + step, 0.0, qmax_u)
            delta = (new_u - u_blk) * s_blk[:, None]
            return new_u, delta
        raise ValueError(f"Unknown stub mode: {mode}")

    return _kernel


def _make_stub_vq_kernel(mode: str) -> object:
    """Deterministic Python stand-in for _sym_vq._vq_cd_kernel()."""

    def _kernel(
        *,
        inputs: list[mx.array],
        template: list[tuple[str, int]],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, int]],
        output_dtypes: list[mx.Dtype],
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        q_blk, idx_blk, sgn_blk, s_blk, _r_blk, _h_blk, _cb, _cb_norm2 = inputs
        if mode == "noop":
            return q_blk, mx.zeros_like(q_blk), idx_blk, sgn_blk
        if mode == "worsen":
            new_q = -q_blk - 5.0
            delta = (new_q - q_blk) * s_blk[:, None]
            new_idx = mx.zeros_like(idx_blk)
            new_sgn = mx.zeros_like(sgn_blk)
            return new_q, delta, new_idx, new_sgn
        if mode == "nonfinite":
            delta = mx.full(q_blk.shape, float("inf"), dtype=mx.float32)
            return q_blk, delta, idx_blk, sgn_blk
        raise ValueError(f"Unknown stub VQ mode: {mode}")

    return _kernel


def test_layer_regex_and_reader_key_routing(tmp_path: Path) -> None:
    """Root-level layers.*, norm.*, and _other_keys are partitioned completely without drops."""
    src = tmp_path / "src_routing"
    src.mkdir()
    tensors = {
        "layers.0.self_attn.q_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "layers.12.mlp.down_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.layers.1.self_attn.k_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "language_model.model.layers.2.mlp.up_proj.weight": mx.zeros(
            (4, 4), dtype=mx.bfloat16
        ),
        "norm.weight": mx.ones((4,), dtype=mx.bfloat16),
        "model.norm.weight": mx.ones((4,), dtype=mx.bfloat16),
        "lm_head.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.embed_tokens.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "visual.patch_embed.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "mtp.layers.0.mlp.gate_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.ple.ngram_embedding.shard_0.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "rotary_emb.inv_freq": mx.array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32),
        "my_layers.0.aux.weight": mx.array([5.0, 6.0], dtype=mx.float32),
    }
    mx.eval(*tensors.values())
    mx.save_safetensors(str(src / "model.safetensors"), tensors)

    model = nn.Module()
    reader = streaming._StreamingShardReader(src, model)

    assert reader._by_layer[0] == ["layers.0.self_attn.q_proj.weight"]
    assert reader._by_layer[12] == ["layers.12.mlp.down_proj.weight"]
    assert reader._by_layer[1] == ["model.layers.1.self_attn.k_proj.weight"]
    assert reader._by_layer[2] == ["language_model.model.layers.2.mlp.up_proj.weight"]
    assert "norm.weight" in reader._tail_keys
    assert "model.norm.weight" in reader._tail_keys
    assert "lm_head.weight" in reader._tail_keys
    assert reader._embed_keys == ["model.embed_tokens.weight"]
    assert reader._vision_keys == ["visual.patch_embed.weight"]
    assert reader._mtp_keys == ["mtp.layers.0.mlp.gate_proj.weight"]
    assert reader._ple_shards == {0: "model.ple.ngram_embedding.shard_0.weight"}
    assert set(reader._other_keys) == {"rotary_emb.inv_freq", "my_layers.0.aux.weight"}

    buckets = [
        *[k for ks in reader._by_layer.values() for k in ks],
        *reader._ple_shards.values(),
        *reader._embed_keys,
        *reader._tail_keys,
        *reader._vision_keys,
        *reader._mtp_keys,
        *reader._other_keys,
    ]
    assert len(buckets) == len(tensors)
    assert set(buckets) == set(tensors.keys())

    other_loaded = reader.load_other()
    assert set(other_loaded.keys()) == {"rotary_emb.inv_freq", "my_layers.0.aux.weight"}
    np.testing.assert_allclose(
        np.array(other_loaded["rotary_emb.inv_freq"]), np.array([1.0, 2.0, 3.0, 4.0])
    )


def test_quantize_v4_streaming_emits_other_keys_and_single_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_other_keys tensors are emitted and single-shard finalization leaves zero .tmp files."""
    src = tmp_path / "src_single"
    out = tmp_path / "out_single"
    aux = mx.array([1.25, -2.5, 3.75, 4.0], dtype=mx.float32)
    _write_tiny_checkpoint(src, extra_tensors={"aux_scale.weight": aux})

    monkeypatch.setattr(
        streaming,
        "_build_model_shell",
        lambda _p, is_vlm=None: (_TinyStreamingModel(), SimpleNamespace(), False),
    )

    calib = [mx.array([[0, 1, 2, 3]], dtype=mx.int32)]
    streaming.quantize_checkpoint_v4_streaming(
        src,
        out,
        preset="w6s",
        calib_batches=calib,
        embed_bits=0,
        lm_head_bits=0,
        hadamard=False,
        mse_clip=False,
        max_shard_bytes=10_000_000,
    )

    assert not list(out.glob("*.tmp.safetensors"))
    assert (out / "model.safetensors").is_file()
    assert not (out / "model.safetensors.index.json").exists()

    saved = mx.load(str(out / "model.safetensors"))
    assert isinstance(saved, dict)
    assert "aux_scale.weight" in saved
    assert "model.embed_tokens.weight" in saved
    assert "model.norm.weight" in saved
    assert "lm_head.weight" in saved
    np.testing.assert_allclose(np.array(saved["aux_scale.weight"]), np.array(aux))


def test_quantize_v4_streaming_loads_root_level_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint that keys the final norm at the root (norm.*) loads under strict=True."""
    src = tmp_path / "src_root_norm"
    out = tmp_path / "out_root_norm"
    tensors = _write_tiny_checkpoint(src)
    tensors["norm.weight"] = tensors.pop("model.norm.weight")
    mx.save_safetensors(str(src / "model.safetensors"), tensors)

    monkeypatch.setattr(
        streaming,
        "_build_model_shell",
        lambda _p, is_vlm=None: (_TinyStreamingModel(), SimpleNamespace(), False),
    )

    calib = [mx.array([[0, 1, 2, 3]], dtype=mx.int32)]
    streaming.quantize_checkpoint_v4_streaming(
        src,
        out,
        preset="w6s",
        calib_batches=calib,
        embed_bits=0,
        lm_head_bits=0,
        hadamard=False,
        mse_clip=False,
        max_shard_bytes=10_000_000,
    )

    saved = mx.load(str(out / "model.safetensors"))
    assert isinstance(saved, dict)
    assert "model.norm.weight" in saved
    assert "norm.weight" not in saved


def test_quantize_v4_streaming_multi_shard_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-shard runs rename all .tmp.safetensors shards and write model.safetensors.index.json."""
    src = tmp_path / "src_multi"
    out = tmp_path / "out_multi"
    _write_tiny_checkpoint(src)

    orig_save = mx.save_safetensors
    saved_names: list[str] = []

    def _spy_save(path: str, arrays: dict[str, mx.array]) -> None:
        saved_names.append(Path(path).name)
        orig_save(path, arrays)

    monkeypatch.setattr(mx, "save_safetensors", _spy_save)
    monkeypatch.setattr(
        streaming,
        "_build_model_shell",
        lambda _p, is_vlm=None: (_TinyStreamingModel(), SimpleNamespace(), False),
    )

    calib = [mx.array([[0, 1, 2, 3]], dtype=mx.int32)]
    streaming.quantize_checkpoint_v4_streaming(
        src,
        out,
        preset="w6s",
        calib_batches=calib,
        embed_bits=0,
        lm_head_bits=0,
        hadamard=False,
        mse_clip=False,
        max_shard_bytes=4400,
    )

    assert not list(out.glob("*.tmp.safetensors"))
    assert (out / "model-00001-of-00002.safetensors").is_file()
    assert (out / "model-00002-of-00002.safetensors").is_file()
    index = json.loads(
        (out / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert set(index["weight_map"].values()) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert any(name.endswith(".tmp.safetensors") for name in saved_names)


def test_finalize_output_shards_renames_single_tmp_shard_to_model_safetensors(
    tmp_path: Path,
) -> None:
    """When one .tmp.safetensors shard is flushed before finalization, it renames to model.safetensors."""
    out = tmp_path / "out_single_tmp"
    out.mkdir()
    w = mx.array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32)
    mx.eval(w)
    tmp_name = "model-00001.tmp.safetensors"
    mx.save_safetensors(str(out / tmp_name), {"w": w})

    out_shards = [tmp_name]
    weight_map = {"w": tmp_name}
    final_shards = streaming._finalize_output_shards(
        out, out_shards, weight_map, w.nbytes
    )

    assert final_shards == ["model.safetensors"]
    assert not list(out.glob("*.tmp.safetensors"))
    assert (out / "model.safetensors").is_file()
    assert not (out / "model.safetensors.index.json").exists()
    assert weight_map == {"w": "model.safetensors"}
    loaded = mx.load(str(out / "model.safetensors"))
    assert isinstance(loaded, dict) and "w" in loaded
    np.testing.assert_allclose(np.array(loaded["w"]), np.array(w))


def test_batched_experts_v4_scale_refit_rejects_nonfinite_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scale refit rejects the non-finite witness (s_cand=65504, num=inf, d_obj=-inf)."""
    monkeypatch.setattr(
        oq, "_code_refine_kernel", lambda: _make_stub_uniform_kernel("noop", qmin=-8.0)
    )
    monkeypatch.setattr(_sym_vq, "_vq_cd_kernel", lambda: _make_stub_vq_kernel("noop"))

    mx.random.seed(42)
    e_cnt, n_out, k_in = 1, 4, 128
    w_all = (mx.random.normal((e_cnt, n_out, k_in)) * 0.05).astype(mx.float32)
    # Normal shared Hessian + extreme h_qb that causes diff_bq -> rhs_b = inf -> num = inf, d_obj = -inf
    h_sh = mx.eye(k_in, dtype=mx.float32)
    h_qq = [mx.eye(k_in, dtype=mx.float32)]
    h_qb = [mx.full((k_in, k_in), 1e38, dtype=mx.float32)]
    counts = [1]

    for bits in (4, 22):
        pw, sc = streaming._pack_batched_experts_v4(
            w_all,
            bits,
            h_qq,
            h_qb,
            counts,
            h_sh,
            hadamard=False,
            mse_clip=True,
            alpha=1.0,
            shrink=1.0,
            scale_dtype=mx.float16,
            batch_experts=1,
        )
        mx.eval(pw, sc)
        assert bool(
            mx.all(mx.isfinite(sc)).item()
        ), f"bits={bits}: non-finite scales {sc}"
        # Witness must NOT have jumped to float16 max (65504.0)
        assert (
            float(mx.max(sc.astype(mx.float32))) < 10.0
        ), f"bits={bits}: accepted extreme non-finite witness scale {sc}"


def test_batched_experts_v4_cd_rollback_on_worsening_and_nonfinite_sweeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worsening or non-finite CD sweeps are rolled back to pre-sweep codes on both VQ and uniform paths."""
    mx.random.seed(123)
    e_cnt, n_out, k_in = 1, 4, 128
    w_all = (mx.random.normal((e_cnt, n_out, k_in)) * 0.1).astype(mx.float32)
    h_sh = mx.eye(k_in, dtype=mx.float32)
    h_qq = [mx.eye(k_in, dtype=mx.float32)]
    h_qb = [mx.eye(k_in, dtype=mx.float32)]
    counts = [16]

    # 1. Uniform path (bits=4)
    monkeypatch.setattr(
        oq, "_code_refine_kernel", lambda: _make_stub_uniform_kernel("noop", qmin=-8.0)
    )
    pw_base, sc_base = streaming._pack_batched_experts_v4(
        w_all, 4, h_qq, h_qb, counts, h_sh, hadamard=False, mse_clip=False, alpha=0.0
    )

    for bad_mode in ("worsen", "nonfinite"):
        monkeypatch.setattr(
            oq,
            "_code_refine_kernel",
            lambda m=bad_mode: _make_stub_uniform_kernel(m, qmin=-8.0),
        )
        pw_bad, sc_bad = streaming._pack_batched_experts_v4(
            w_all,
            4,
            h_qq,
            h_qb,
            counts,
            h_sh,
            hadamard=False,
            mse_clip=False,
            alpha=0.0,
        )
        mx.eval(pw_base, pw_bad, sc_base, sc_bad)
        assert bool(
            mx.array_equal(pw_bad, pw_base).item()
        ), f"uniform {bad_mode} was not rolled back"
        assert bool(mx.array_equal(sc_bad, sc_base).item())

    # 2. VQ path (bits=22)
    monkeypatch.setattr(_sym_vq, "_vq_cd_kernel", lambda: _make_stub_vq_kernel("noop"))
    pw_vq_base, sc_vq_base = streaming._pack_batched_experts_v4(
        w_all, 22, h_qq, h_qb, counts, h_sh, hadamard=False, mse_clip=False, alpha=0.0
    )
    for bad_mode in ("worsen", "nonfinite"):
        monkeypatch.setattr(
            _sym_vq, "_vq_cd_kernel", lambda m=bad_mode: _make_stub_vq_kernel(m)
        )
        pw_vq_bad, sc_vq_bad = streaming._pack_batched_experts_v4(
            w_all,
            22,
            h_qq,
            h_qb,
            counts,
            h_sh,
            hadamard=False,
            mse_clip=False,
            alpha=0.0,
        )
        mx.eval(pw_vq_base, pw_vq_bad, sc_vq_base, sc_vq_bad)
        assert bool(
            mx.array_equal(pw_vq_bad, pw_vq_base).item()
        ), f"VQ {bad_mode} was not rolled back"
        assert bool(mx.array_equal(sc_vq_bad, sc_vq_base).item())


def test_batched_experts_v4_cd_accepts_improving_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An improving CD sweep is accepted and produces strictly lower or equal quadratic objective."""
    mx.random.seed(7)
    e_cnt, n_out, k_in = 1, 4, 128
    w_all = (mx.random.normal((e_cnt, n_out, k_in)) * 0.1).astype(mx.float32)
    # Non-diagonal SPD Hessian so greedy rounding is not already optimal
    a = mx.random.normal((k_in, k_in)).astype(mx.float32) * 0.1
    h_mat = (a.T @ a) / k_in + 0.5 * mx.eye(k_in, dtype=mx.float32)
    mx.eval(w_all, h_mat)

    h_qq = [h_mat]
    h_qb = [h_mat]
    counts = [64]

    monkeypatch.setattr(
        oq, "_code_refine_kernel", lambda: _make_stub_uniform_kernel("noop", qmin=-8.0)
    )
    pw_noop, sc_noop = streaming._pack_batched_experts_v4(
        w_all, 4, h_qq, h_qb, counts, h_mat, hadamard=False, mse_clip=False, alpha=0.0
    )

    monkeypatch.setattr(
        oq,
        "_code_refine_kernel",
        lambda: _make_stub_uniform_kernel("improve", qmin=-8.0),
    )
    pw_imp, sc_imp = streaming._pack_batched_experts_v4(
        w_all, 4, h_qq, h_qb, counts, h_mat, hadamard=False, mse_clip=False, alpha=0.0
    )
    mx.eval(pw_noop, sc_noop, pw_imp, sc_imp)

    # Verify both are finite and shapes match
    assert pw_imp.shape == pw_noop.shape
    assert sc_imp.shape == sc_noop.shape
    assert bool(mx.all(mx.isfinite(sc_imp)).item())

    def _unpack_u4(pw: mx.array) -> mx.array:
        # 8 nibbles per uint32 in _pack_sym_uint_indices
        u = pw[0].reshape(n_out, k_in // 8)
        parts = [((u >> (4 * i)) & 0xF).astype(mx.float32) for i in range(8)]
        return mx.stack(parts, axis=-1).reshape(n_out, k_in) - 8.0

    h_reg = sbi._shrink_sym_gram(h_mat, 1.0)[0]
    e_noop = (
        mx.repeat(sc_noop[0].astype(mx.float32), sbi.SYM_GROUP_SIZE, axis=-1)
        * _unpack_u4(pw_noop)
        - w_all[0]
    )
    e_imp = (
        mx.repeat(sc_imp[0].astype(mx.float32), sbi.SYM_GROUP_SIZE, axis=-1)
        * _unpack_u4(pw_imp)
        - w_all[0]
    )
    obj_noop = float(mx.sum(e_noop * (e_noop @ h_reg)))
    obj_imp = float(mx.sum(e_imp * (e_imp @ h_reg)))
    assert obj_imp <= obj_noop + 1e-5


def test_batched_experts_v4_fp16_scale_clamping_high_magnitude_rotated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-magnitude FWHT-128 rotated blocks clamp float16 scales to 65504.0 without overflow."""

    def _noop_nu(
        *,
        inputs: list[mx.array],
        template: list[tuple[str, int]],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, int]],
        output_dtypes: list[mx.Dtype],
    ) -> tuple[mx.array, mx.array]:
        u_blk = inputs[0]
        return u_blk, mx.zeros_like(u_blk)

    monkeypatch.setattr(
        oq, "_code_refine_kernel", lambda: _make_stub_uniform_kernel("noop", qmin=-8.0)
    )
    monkeypatch.setattr(sbi, "_nu_code_refine_kernel", lambda: _noop_nu)
    monkeypatch.setattr(_sym_vq, "_vq_cd_kernel", lambda: _make_stub_vq_kernel("noop"))

    e_cnt, n_out, k_in = 1, 2, 128
    h_sh = mx.eye(k_in, dtype=mx.float32)
    h_qq = [mx.eye(k_in, dtype=mx.float32)]
    counts = [16]

    for mag in (45000.0, 1e6):
        w_high = mx.full((e_cnt, n_out, k_in), mag, dtype=mx.float32)
        for bits in (4, 6, 8, 2, 3, 5, 14, 22, 23, 25):
            for mse_clip in (True, False):
                pw, sc = streaming._pack_batched_experts_v4(
                    w_high,
                    bits,
                    h_qq,
                    h_qq,
                    counts,
                    h_sh,
                    hadamard=True,
                    mse_clip=mse_clip,
                    alpha=0.0,
                    scale_dtype=mx.float16,
                    batch_experts=1,
                )
                mx.eval(pw, sc)
                assert sc.dtype == mx.float16
                assert bool(
                    mx.all(mx.isfinite(sc)).item()
                ), f"mag={mag}, bits={bits}, mse_clip={mse_clip}: non-finite scales {sc}"
                sc_f32 = sc.astype(mx.float32)
                assert bool(mx.all(sc_f32 >= 0.0).item())
                assert float(mx.max(sc_f32)) <= 65504.0

    # Verify float16 clamps at 65504.0 while bfloat16 preserves uncapped finite scales.
    w_overflow = mx.full((e_cnt, n_out, k_in), 45000.0, dtype=mx.float32)
    _, sc_f16 = streaming._pack_batched_experts_v4(
        w_overflow,
        4,
        h_qq,
        h_qq,
        counts,
        h_sh,
        hadamard=True,
        mse_clip=False,
        alpha=0.0,
        scale_dtype=mx.float16,
        batch_experts=1,
    )
    _, sc_bf16 = streaming._pack_batched_experts_v4(
        w_overflow,
        4,
        h_qq,
        h_qq,
        counts,
        h_sh,
        hadamard=True,
        mse_clip=False,
        alpha=0.0,
        scale_dtype=mx.bfloat16,
        batch_experts=1,
    )
    mx.eval(sc_f16, sc_bf16)
    assert sc_f16.dtype == mx.float16
    assert sc_bf16.dtype == mx.bfloat16
    assert float(mx.max(sc_f16.astype(mx.float32))) == 65504.0
    assert bool(mx.all(mx.isfinite(sc_bf16)).item())
    assert float(mx.max(sc_bf16.astype(mx.float32))) > 65504.0
