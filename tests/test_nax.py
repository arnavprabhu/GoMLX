# SPDX-License-Identifier: Apache-2.0
"""Tests for NAX (M5 tensor unit) detection and qmm dispatch gating."""

from __future__ import annotations

import types

import numpy as np
import pytest

import omlx.custom_kernels.quant_matmul.ane as ane
import omlx.custom_kernels.quant_matmul.fast as fast
from omlx.custom_kernels.nax import is_nax_available


@pytest.fixture(autouse=True)
def _fresh_nax_state(monkeypatch):
    monkeypatch.setattr(fast, "_nax_available_cache", None)
    monkeypatch.setattr(fast, "_stock_nax_cache", None)
    monkeypatch.setattr(fast, "_qmm_nax_cache", None)
    yield


@pytest.mark.parametrize(
    ("version", "arch", "expected"),
    [
        ("26.2", "applegpu_g17s", True),
        ("26.2.1", "applegpu_g17d", True),
        ("26.2", "applegpu_g18p", True),
        ("26.2", "applegpu_g17p", False),
        ("26.2", "applegpu_g15d", False),
        ("26.1", "applegpu_g17s", False),
        ("15.5", "applegpu_g17s", False),
        ("26.2", "applegpu_gXYs", False),
        ("26.2", "", False),
        ("garbage", "applegpu_g17s", False),
    ],
)
def test_nax_fallback_mirrors_mlx_gate(version, arch, expected):
    assert fast._nax_available_fallback(version, arch) is expected


def test_is_nax_available_uses_fallback_without_ext(monkeypatch):
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", False)
    monkeypatch.setattr(fast, "_nax_available_fallback", lambda: True)
    monkeypatch.setattr(fast, "_stock_mlx_has_nax", lambda: True)
    assert fast.is_nax_available() is True


def test_is_nax_available_requires_stock_nax_kernels(monkeypatch):
    # NAX hardware with a no-NAX mlx wheel (e.g. the macosx_15 sequoia
    # bundle): stock stays classic, so route-to-stock must not engage.
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", False)
    monkeypatch.setattr(fast, "_nax_available_fallback", lambda: True)
    monkeypatch.setattr(fast, "_stock_mlx_has_nax", lambda: False)
    assert fast.is_nax_available() is False


def test_stock_mlx_probe_scans_metallib(tmp_path):
    with_nax = tmp_path / "with_nax.metallib"
    with_nax.write_bytes(b"\x00" * 100 + b"affine_qmm_t_nax_bfloat16_t" + b"\x00" * 100)
    assert fast._stock_mlx_has_nax(with_nax) is True

    without_nax = tmp_path / "without_nax.metallib"
    without_nax.write_bytes(b"\x00" * 100 + b"affine_qmm_t_classic" + b"\x00" * 100)
    assert fast._stock_mlx_has_nax(without_nax) is False

    # Absent metallib (JIT build) falls back to the hardware-only gate.
    assert fast._stock_mlx_has_nax(tmp_path / "missing.metallib") is True


def test_stock_mlx_probe_finds_needle_across_chunks(tmp_path, monkeypatch):
    lib = tmp_path / "boundary.metallib"
    chunk = 1 << 23
    needle = b"affine_qmm_t_nax"
    # Place the needle straddling the first chunk boundary.
    lib.write_bytes(b"\x00" * (chunk - 8) + needle + b"\x00" * 64)
    assert fast._stock_mlx_has_nax(lib) is True


def test_nax_shim_reexports_fast_impl():
    assert is_nax_available is fast.is_nax_available


def test_qmm_nax_kwargs_empty_for_pre_nax_ext(monkeypatch):
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", False)
    assert fast._qmm_nax_kwargs(4) == {}


def test_qmm_nax_kwargs_on_nax_machine(monkeypatch):
    fake_ext = types.SimpleNamespace(
        is_nax_available=lambda: True,
        nax_qmm_kernels_built=lambda: True,
    )
    monkeypatch.setattr(fast, "_ext", fake_ext)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", True)
    kwargs = fast._qmm_nax_kwargs(4)
    assert kwargs["use_nax"] is True
    assert kwargs["nax_variant"] == fast.QMM_NAX_VARIANT


def test_qmm_nax_disabled_without_kernels(monkeypatch):
    fake_ext = types.SimpleNamespace(
        is_nax_available=lambda: True,
        nax_qmm_kernels_built=lambda: False,
    )
    monkeypatch.setattr(fast, "_ext", fake_ext)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", True)
    assert fast._qmm_nax_kwargs(4)["use_nax"] is False


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_qmm_nax_kwargs_supported_bits_use_nax(monkeypatch, bits):
    fake_ext = types.SimpleNamespace(
        is_nax_available=lambda: True,
        nax_qmm_kernels_built=lambda: True,
    )
    monkeypatch.setattr(fast, "_ext", fake_ext)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", True)
    assert fast._qmm_nax_kwargs(bits)["use_nax"] is True


def test_qmm_nax_kwargs_never_requests_nax_for_bits2(monkeypatch):
    # affine_qmm_nax.metal only defines kernels for bits 4/5/6/8. Routing a
    # q2 call through NAX anyway fails the kernel lookup and latches
    # nax_qmm_runtime_ok=false process-wide, permanently demoting every
    # q4/q5/q6/q8 layer for the rest of the process — bits==2 must never
    # even attempt NAX, regardless of hardware/build availability.
    fake_ext = types.SimpleNamespace(
        is_nax_available=lambda: True,
        nax_qmm_kernels_built=lambda: True,
    )
    monkeypatch.setattr(fast, "_ext", fake_ext)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", True)
    assert fast._qmm_nax_kwargs(2) == {}


def test_ane_hybrid_nax_capability_reports_native_state(monkeypatch):
    fake_ext = types.SimpleNamespace(ane_hybrid_nax_enabled=lambda: True)
    monkeypatch.setattr(ane, "_ext", fake_ext)
    assert ane.ane_hybrid_nax_enabled() is True


def test_ane_hybrid_nax_capability_is_false_for_older_extension(monkeypatch):
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace())
    assert ane.ane_hybrid_nax_enabled() is False


def _nax_qmm_ready() -> bool:
    return (
        fast.is_native_available()
        and fast.is_nax_available()
        and fast.nax_qmm_kernels_built()
        and fast._qmm_use_nax()
    )


@pytest.mark.skipif(not _nax_qmm_ready(), reason="bundled NAX qmm kernels unavailable")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("variant", list(fast.NAX_QMM_VARIANTS))
def test_every_bundled_nax_qmm_tile_matches_stock(
    monkeypatch, bits, group_size, variant
):
    """Each opt-in tile must reproduce stock MLX (the dropped wn=4 tile did not)."""
    import mlx.core as mx

    n, k, t = 640, 512, 320
    keys = mx.random.split(mx.random.key(bits * 100 + variant), 2)
    w = (mx.random.normal((n, k), key=keys[0]) * 0.05).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    x = mx.random.normal((1, t, k), key=keys[1]).astype(mx.bfloat16)
    ref = mx.quantized_matmul(
        x, wq, scales, biases, transpose=True, group_size=group_size, bits=bits
    )
    monkeypatch.setattr(fast, "QMM_NAX_VARIANT", variant)
    native = getattr(fast, f"affine_q{bits}_qmm_t")
    out = native(x, wq, scales, biases, 8, group_size)
    ref32 = ref.astype(mx.float32)
    err = mx.abs(out.astype(mx.float32) - ref32).max().item()
    scale = mx.abs(ref32).max().item()
    # Reduction order costs at most a bf16 ulp or two; the dropped wn=4 tile
    # was off by whole units (err ~ scale).
    assert err <= 0.02 * scale, (
        f"variant {variant} q{bits}/gs{group_size}: max err {err} (scale {scale})"
    )


def test_shared_metal_nax_available_sees_nax_monkeypatches(monkeypatch):
    import omlx.custom_kernels.nax as nax_mod
    from omlx.patches import _shared_metal

    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)
    assert _shared_metal.nax_available() is True
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: False)
    assert _shared_metal.nax_available() is False


def test_shared_metal_get_or_compile_kernel_evaluates_callable_once(monkeypatch):
    import mlx.core as mx
    from omlx.patches import _shared_metal

    compiled = []

    def fake_metal_kernel(**kwargs):
        compiled.append(kwargs)
        return ("kernel", kwargs["name"], kwargs["source"])

    monkeypatch.setattr(mx.fast, "metal_kernel", fake_metal_kernel)
    cache = {}
    source_calls = 0

    def build_source() -> str:
        nonlocal source_calls
        source_calls += 1
        return f"src_{source_calls}"

    k1 = _shared_metal.get_or_compile_kernel(
        cache,
        "omlx_test_callable_kernel",
        input_names=["x"],
        output_names=["y"],
        source=build_source,
        ensure_row_contiguous=False,
    )
    k2 = _shared_metal.get_or_compile_kernel(
        cache,
        "omlx_test_callable_kernel",
        input_names=["x"],
        output_names=["y"],
        source=build_source,
        ensure_row_contiguous=False,
    )
    assert k1 is k2
    assert source_calls == 1
    assert len(compiled) == 1
    assert compiled[0]["source"] == "src_1"
    assert compiled[0]["ensure_row_contiguous"] is False


@pytest.mark.parametrize(
    "arch,expected_gen,expected_class",
    [
        ("applegpu_g17x", 17, "x"),
        ("applegpu_g16p", 16, "p"),
        ("applegpu_g13g", 13, "g"),
        ("unknown", None, "n"),
        ("", None, ""),
    ],
)
def test_shared_metal_gpu_arch_helpers(monkeypatch, arch, expected_gen, expected_class):
    import mlx.core as mx
    from omlx.patches import _shared_metal

    _shared_metal.gpu_arch_name.cache_clear()
    _shared_metal.gpu_arch_generation.cache_clear()
    _shared_metal.gpu_arch_class.cache_clear()
    try:
        monkeypatch.setattr(mx, "device_info", lambda: {"architecture": arch})
        assert _shared_metal.gpu_arch_name() == arch
        assert _shared_metal.gpu_arch_generation() == expected_gen
        assert _shared_metal.gpu_arch_class() == expected_class
    finally:
        _shared_metal.gpu_arch_name.cache_clear()
        _shared_metal.gpu_arch_generation.cache_clear()
        _shared_metal.gpu_arch_class.cache_clear()


def test_inkling2_verify_attention_uses_gpu_arch_class(monkeypatch):
    from omlx.patches.inkling2 import verify_attention

    monkeypatch.setattr(verify_attention, "gpu_arch_class", lambda: "s")
    assert verify_attention._two_pass(1024, 1) is True
    assert verify_attention._blocks(16384, 8) == 256
    monkeypatch.setattr(verify_attention, "gpu_arch_class", lambda: "d")
    assert verify_attention._blocks(16384, 2) == 256


@pytest.mark.skipif(not is_nax_available(), reason="needs M5 (NAX) GPU")
def test_nax_tile_mma_tall_a_tile_covers_both_row_fragments():
    import mlx.core as mx

    from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

    source = r"""
using namespace omlx_nax;
NAXTile<bfloat16_t, 2, 1> A;
NAXTile<bfloat16_t, 1, 1> B;
NAXTile<float, 2, 1> C;
A.load(a, 16);
B.load(b, 16);
C.clear();
tile_matmad_nax(C, A, metal::bool_constant<false>{}, B, metal::bool_constant<false>{});
C.store(c, 16);
"""
    kernel = mx.fast.metal_kernel(
        name="omlx_nax_tile_mma_32x16",
        input_names=["a", "b"],
        output_names=["c"],
        header=NAX_TILE_HEADER,
        source=source,
    )
    rng = np.random.default_rng(0)
    a = mx.array(rng.standard_normal((32, 16)).astype(np.float32), mx.bfloat16)
    b = mx.array(rng.standard_normal((16, 16)).astype(np.float32), mx.bfloat16)
    ref = a.astype(mx.float32) @ b.astype(mx.float32)
    (got,) = kernel(
        inputs=[a, b],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(32, 16)],
        output_dtypes=[mx.float32],
    )
    np.testing.assert_allclose(np.array(got), np.array(ref), atol=1e-4, rtol=1e-4)
