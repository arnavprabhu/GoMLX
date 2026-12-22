# SPDX-License-Identifier: Apache-2.0
"""Tests for the custom-kernel nanobind ABI probe (issue #2139).

An extension built with a nanobind whose ABI tag differs from the mlx
wheel's imports cleanly and lists every symbol, but rejects every mlx
array at call time. ``verify_abi`` must catch that once at import and
disable the native symbols instead of letting each routed call raise.
"""

import pytest

from omlx.custom_kernels import _loader
from omlx.custom_kernels.attention import fast as attention_fast
from omlx.custom_kernels.lowbit import fast as lowbit_fast
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.custom_kernels.sparse_index import fast as index_fast

ALL_FAST = (attention_fast, index_fast, quant_fast, lowbit_fast)

pytestmark = pytest.mark.native_kernel


class _MismatchedExt:
    """Mimics a wrong-nanobind build: symbols exist, every call raises."""

    def abi_probe(self, a):
        raise TypeError(
            "abi_probe(): incompatible function arguments. The following "
            "argument types are supported: ..."
        )


class _HealthyExt:
    def abi_probe(self, a):
        return 1


class _LegacyExt:
    """A build predating the probe symbol: assumed compatible."""


def test_mismatched_build_is_disabled_with_import_error():
    ext, err = _loader.verify_abi(_MismatchedExt(), None, "pkg")
    assert ext is None
    assert isinstance(err, TypeError)


def test_healthy_build_passes_through():
    ext = _HealthyExt()
    out, err = _loader.verify_abi(ext, None, "pkg")
    assert out is ext
    assert err is None


def test_legacy_build_without_probe_passes_through():
    ext = _LegacyExt()
    out, err = _loader.verify_abi(ext, None, "pkg")
    assert out is ext
    assert err is None


def test_missing_extension_passes_through():
    sentinel = ImportError("no native build")
    out, err = _loader.verify_abi(None, sentinel, "pkg")
    assert out is None
    assert err is sentinel


@pytest.mark.parametrize("fast", ALL_FAST, ids=lambda m: m.__name__)
def test_local_build_probe_is_healthy(fast):
    """The in-tree builds must expose abi_probe and accept mlx arrays."""
    if not fast.is_native_available():
        pytest.skip(f"{fast.__name__} native build unavailable")
    import mlx.core as mx

    assert fast._ext.abi_probe(mx.zeros((3,))) == 3


def test_native_symbols_live_in_one_package():
    """Each native kernel is bound by exactly one method package."""
    built = [fast for fast in ALL_FAST if fast.is_native_available()]
    if len(built) < len(ALL_FAST):
        pytest.skip("native builds unavailable")
    owners = {}
    for fast in built:
        for name in dir(fast._ext):
            if not name.startswith("_") and name != "abi_probe":
                owners.setdefault(name, []).append(fast.__name__)
    assert {name: mods for name, mods in owners.items() if len(mods) > 1} == {}


class _FoldAwareExt:
    """New build: nanobind-style doc includes the mask-fold kwargs."""

    def dsa_indexer_scores(self, *args, **kwargs):
        raise AssertionError("probe must not call the kernel")

    dsa_indexer_scores.__doc__ = (
        "dsa_indexer_scores(queries: array, keys: array, weights: array, "
        "causal: bool = True, unused_causal_prefix_topk: int = 0, "
        "skip_causal_future_store: bool = False, causal_q_offset: int = -1, "
        "mask_ratio: int = 0, mask_q_offset: int = 0, stream: None = None)"
    )


class _PreFoldExt:
    """Old build: same symbol, but without the mask-fold kwargs."""

    def dsa_indexer_scores(self, *args, **kwargs):
        raise AssertionError("probe must not call the kernel")

    dsa_indexer_scores.__doc__ = (
        "dsa_indexer_scores(queries: array, keys: array, weights: array, "
        "causal: bool = True, unused_causal_prefix_topk: int = 0, "
        "skip_causal_future_store: bool = False, causal_q_offset: int = -1, "
        "stream: None = None)"
    )


class _NoScoresExt:
    """A build without dsa_indexer_scores at all."""


def test_mask_fold_probe_detects_fold_aware_build():
    assert index_fast._probe_mask_fold(_FoldAwareExt()) is True


def test_mask_fold_probe_rejects_pre_fold_build():
    assert index_fast._probe_mask_fold(_PreFoldExt()) is False


def test_mask_fold_probe_handles_missing_symbol_and_ext():
    assert index_fast._probe_mask_fold(_NoScoresExt()) is False
    assert index_fast._probe_mask_fold(None) is False


def test_pre_fold_build_keeps_historical_call_signature(monkeypatch):
    """An old _ext must receive no mask kwargs and still get exact masking.

    Regression for the unconditional-kwargs break: GLM-5.2's native path
    raised TypeError on every call, and the V4 indexer silently fell back
    while the startup probe still reported the kernels as available.
    """
    import mlx.core as mx

    calls = []

    def old_scores(queries, keys, weights, **kwargs):
        assert "mask_ratio" not in kwargs
        assert "mask_q_offset" not in kwargs
        calls.append(kwargs)
        B, H, L, D = queries.shape
        P = keys.shape[2]
        return mx.zeros((B, H, L, P), dtype=queries.dtype)

    monkeypatch.setattr(index_fast, "_ext", type("E", (), {"dsa_indexer_scores": staticmethod(old_scores)})())
    monkeypatch.setattr(index_fast, "_EXT_MASK_FOLD", False)

    H, D, L, P = 64, 128, 64, 512
    q = mx.zeros((1, H, L, D), dtype=mx.bfloat16)
    keys = mx.zeros((1, 1, P, D), dtype=mx.bfloat16)
    weights = mx.zeros((1, L, H), dtype=mx.bfloat16)

    ratio, q_off = 4, 256
    out = index_fast.dsa_indexer_scores(
        q, keys, weights, causal=False, mask_ratio=ratio, mask_q_offset=q_off
    )
    assert len(calls) == 1

    rows = mx.arange(L)[:, None]
    cols = mx.arange(P)[None, :]
    expected = mx.where(
        (cols < ((q_off + rows + 1) // ratio))[None, None],
        mx.zeros((1, H, L, P), dtype=mx.bfloat16),
        mx.finfo(mx.bfloat16).min,
    )
    mx.eval(out, expected)
    assert bool(mx.array_equal(out.view(mx.uint16), expected.view(mx.uint16)))


def test_fold_aware_build_receives_mask_kwargs(monkeypatch):
    import mlx.core as mx

    seen = {}

    def new_scores(queries, keys, weights, **kwargs):
        seen.update(kwargs)
        B, H, L, _ = queries.shape
        P = keys.shape[2]
        return mx.zeros((B, H, L, P), dtype=queries.dtype)

    monkeypatch.setattr(index_fast, "_ext", type("E", (), {"dsa_indexer_scores": staticmethod(new_scores)})())
    monkeypatch.setattr(index_fast, "_EXT_MASK_FOLD", True)

    H, D, L, P = 64, 128, 64, 512
    q = mx.zeros((1, H, L, D), dtype=mx.bfloat16)
    keys = mx.zeros((1, 1, P, D), dtype=mx.bfloat16)
    weights = mx.zeros((1, L, H), dtype=mx.bfloat16)

    index_fast.dsa_indexer_scores(
        q, keys, weights, causal=False, mask_ratio=4, mask_q_offset=256
    )
    assert seen.get("mask_ratio") == 4
    assert seen.get("mask_q_offset") == 256


def test_require_symbol_returns_present_symbol_without_calling_error_factory():
    calls = []

    def factory(name: str) -> RuntimeError:
        calls.append(name)
        return RuntimeError(f"unexpected: {name}")

    def kernel(x):
        return x + 1

    ext = type("Ext", (), {"my_kernel": staticmethod(kernel)})()
    resolved = _loader.require_symbol(ext, "my_kernel", error_factory=factory)
    assert resolved is kernel
    assert calls == []


def test_require_symbol_missing_ext_or_symbol_raises_default_and_custom():
    with pytest.raises(RuntimeError, match="^missing_op native kernel is unavailable$"):
        _loader.require_symbol(None, "missing_op")

    empty_ext = type("EmptyExt", (), {})()
    with pytest.raises(RuntimeError, match="^missing_op native kernel is unavailable$"):
        _loader.require_symbol(empty_ext, "missing_op")

    with pytest.raises(RuntimeError, match="^custom unavailable message$"):
        _loader.require_symbol(empty_ext, "missing_op", "custom unavailable message")


def test_require_symbol_error_factory_invoked_lazily_on_missing():
    seen = []

    def exc_factory(name: str) -> RuntimeError:
        seen.append(name)
        return RuntimeError(f"{name}: custom factory error")

    with pytest.raises(RuntimeError, match="^sym_op: custom factory error$"):
        _loader.require_symbol(None, "sym_op", error_factory=exc_factory)
    assert seen == ["sym_op"]

    with pytest.raises(RuntimeError, match="^sym_op: string factory error$"):
        _loader.require_symbol(
            None,
            "sym_op",
            error_factory=lambda name: f"{name}: string factory error",
        )


def test_call_bool_probe_handles_missing_and_present_probes():
    assert _loader.call_bool_probe(None, "ane_available") is False
    assert _loader.call_bool_probe(type("Empty", (), {})(), "ane_available") is False

    truthy = type("Truthy", (), {"ane_available": staticmethod(lambda: 1)})()
    falsy = type("Falsy", (), {"ane_available": staticmethod(lambda: 0)})()
    assert _loader.call_bool_probe(truthy, "ane_available") is True
    assert _loader.call_bool_probe(falsy, "ane_available") is False


def test_ext_has_symbol_getattr_and_dir():
    assert _loader.ext_has_symbol(None, "__str__") is False
    assert _loader.ext_has_symbol(None, "foo") is False

    ext = type("Ext", (), {"foo": 42, "none_attr": None})()
    assert _loader.ext_has_symbol(ext, "foo") is True
    assert _loader.ext_has_symbol(ext, "missing") is False

    assert _loader.ext_getattr(ext, "demo.mod", "foo") == 42
    assert _loader.ext_getattr(ext, "demo.mod", "none_attr") is None
    with pytest.raises(
        AttributeError, match="module 'demo.mod' has no attribute 'missing'"
    ):
        _loader.ext_getattr(ext, "demo.mod", "missing")
    with pytest.raises(
        AttributeError, match="module 'demo.mod' has no attribute 'foo'"
    ):
        _loader.ext_getattr(None, "demo.mod", "foo")

    names_none = _loader.ext_dir({"b": 1, "a": 2}, None)
    assert names_none == ["a", "b"]
    names_ext = _loader.ext_dir({"local_sym": 1}, ext)
    assert "local_sym" in names_ext
    assert "foo" in names_ext
    assert names_ext == sorted(names_ext)
