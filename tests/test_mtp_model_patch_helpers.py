# SPDX-License-Identifier: Apache-2.0
"""Unit tests for composable helpers in ``omlx.patches.mlx_lm_mtp._model_patch``."""

from __future__ import annotations

import ast
import gc
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from omlx.patches.mlx_lm_mtp._model_patch import (
    configure_mtp_instance,
    is_our_method,
    mtp_logits_tail,
    patch_inner_model_capture,
    run_paired_cache_mtp_blocks,
    wrap_args_from_dict,
)


class _DummyTensor:
    """Minimal array-like supporting ``.shape`` and ``[:, -k:]`` slicing."""

    def __init__(self, rows: list[list[float]]):
        self.rows = rows
        self.shape = (1, len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
            return _DummyTensor(self.rows[item[1]])
        raise TypeError(f"Unsupported index: {item!r}")


def test_model_patch_cold_import_stdlib_only():
    """_model_patch.py must have zero top-level mlx/mlx_lm/mlx_vlm imports."""
    path = (
        Path(__file__).resolve().parents[1]
        / "omlx"
        / "patches"
        / "mlx_lm_mtp"
        / "_model_patch.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = ("mlx", "mlx_lm", "mlx_vlm", "omlx")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports not allowed in _model_patch.py"
            if node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"Forbidden from-import: {node.module}"

    repo_root = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import omlx.patches.mlx_lm_mtp._model_patch as mp\n"
                "bad = [m for m in sys.modules if m == 'mlx' or m.startswith(('mlx.', 'mlx_lm', 'mlx_vlm'))]\n"
                "assert not bad, bad\n"
                "for name in ('is_our_method', 'wrap_args_from_dict', 'configure_mtp_instance', "
                "'patch_inner_model_capture', 'mtp_logits_tail', 'run_paired_cache_mtp_blocks'):\n"
                "    assert hasattr(mp, name), name\n"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cold_import_mtp_packages_no_circular_import():
    """Importing mlx_lm_mtp and mlx_vlm_mtp in cold processes must not fail."""
    repo_root = str(Path(__file__).resolve().parents[1])
    for pkg in ("omlx.patches.mlx_lm_mtp", "omlx.patches.mlx_vlm_mtp"):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {pkg}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{pkg} failed cold import:\n{proc.stderr}"


def test_is_our_method_checks_direct_class_dict_only():
    class Base:
        def __call__(self):
            return "base"

    Base.__call__._my_marker = True

    class Child(Base):
        pass

    class Overridden(Base):
        def __call__(self):
            return "child"

    assert is_our_method(Base, "__call__", "_my_marker") is True
    assert is_our_method(Child, "__call__", "_my_marker") is False
    assert is_our_method(Overridden, "__call__", "_my_marker") is False
    assert is_our_method(Base, "missing", "_my_marker") is False


def test_wrap_args_from_dict_pre_fn_and_extend_fn():
    order: list[str] = []

    class FakeArgs:
        def __init__(self, seen_injected=None):
            self.seen_injected = seen_injected

        @classmethod
        def from_dict(cls, params):
            order.append("orig")
            return cls(seen_injected=(params or {}).get("injected"))

    def _pre(params: dict) -> None:
        order.append("pre")
        params["injected"] = "from_pre"

    def _extend(args, params: dict) -> None:
        order.append("extend")
        args.extra = params.get("extra_val")

    wrap_args_from_dict(
        FakeArgs,
        extend_fn=_extend,
        marker="_test_from_dict_patched",
        attr_name="mtp_num_hidden_layers",
        pre_fn=_pre,
    )
    # Idempotency: second call is a no-op.
    wrap_args_from_dict(
        FakeArgs,
        extend_fn=_extend,
        marker="_test_from_dict_patched",
        attr_name="mtp_num_hidden_layers",
        pre_fn=_pre,
    )

    params = {"mtp_num_hidden_layers": "3", "extra_val": 42}
    inst = FakeArgs.from_dict(params)
    assert order == ["pre", "orig", "extend"]
    assert inst.seen_injected == "from_pre"
    assert inst.mtp_num_hidden_layers == 3
    assert inst.extra == 42

    # None params must not crash pre_fn or extend_fn.
    inst_none = FakeArgs.from_dict(None)
    assert inst_none.mtp_num_hidden_layers == 0
    assert inst_none.extra is None


def test_configure_mtp_instance_disabled_enabled_cap_and_weakref(caplog):
    class Model:
        pass

    class Inner:
        pass

    disabled = Model()
    assert (
        configure_mtp_instance(
            disabled,
            enabled=False,
            chain=True,
            depth=4,
            depth_fixed=True,
            head_clone=True,
            batch_rollback=True,
            marginal_ms=35.0,
            prime_host_target=Inner(),
        )
        == 0
    )
    assert disabled._omlx_mtp_decode_enabled is False
    assert not hasattr(disabled, "_omlx_mtp_chain")
    assert not hasattr(disabled, "_omlx_mtp_depth")

    host = Model()
    inner = Inner()
    test_log = logging.getLogger("test.configure_mtp_instance")
    with caplog.at_level(logging.INFO, logger=test_log.name):
        eff = configure_mtp_instance(
            host,
            enabled=True,
            chain=True,
            depth=8,
            depth_fixed=True,
            max_depth=5,
            head_clone=False,
            batch_rollback=True,
            marginal_ms=35.0,
            prime_host_target=inner,
            cap_log=test_log,
            cap_label="demo",
            cap_reason="pool limit",
        )

    assert eff == 5
    assert host._omlx_mtp_decode_enabled is True
    assert host._omlx_mtp_chain is True
    assert host._omlx_mtp_depth == 5
    assert host._omlx_mtp_depth_fixed is True
    assert host._omlx_mtp_head_clone is False
    assert host._omlx_mtp_batch_rollback is True
    assert host._omlx_mtp_marginal_ms == 35.0
    assert inner._omlx_mtp_prime_host() is host
    assert any(
        "demo MTP chain depth capped at 5 (requested 8): pool limit" in rec.message
        for rec in caplog.records
    )

    del host
    gc.collect()
    assert inner._omlx_mtp_prime_host() is None


def test_patch_inner_model_capture_predicate_weakref_and_error_handling(caplog):
    captured: list[tuple] = []

    class InnerModel:
        def __call__(self, inputs, cache=None, allow=True):
            return f"out:{inputs}"

    class Host:
        pass

    test_log = logging.getLogger("test.patch_inner_model_capture")

    def _pred(_self, args, kwargs):
        return bool(kwargs.get("allow", True))

    def _capture(host, out, args, kwargs):
        if args[0] == "boom":
            raise RuntimeError("capture boom")
        captured.append((host, out, args[0], kwargs.get("cache")))

    assert (
        patch_inner_model_capture(
            InnerModel,
            predicate=_pred,
            capture_fn=_capture,
            log=test_log,
            error_message="custom capture error",
        )
        is True
    )
    # Second patch is a no-op.
    assert (
        patch_inner_model_capture(
            InnerModel,
            predicate=_pred,
            capture_fn=_capture,
            log=test_log,
        )
        is False
    )

    inner = InnerModel()
    host = Host()
    configure_mtp_instance(host, enabled=True, prime_host_target=inner)

    assert inner("tok1", cache="c1") == "out:tok1"
    assert captured == [(host, "out:tok1", "tok1", "c1")]

    # Predicate false skips capture.
    assert inner("tok2", cache="c2", allow=False) == "out:tok2"
    assert len(captured) == 1

    # Capture exception is swallowed and logged at debug level.
    with caplog.at_level(logging.DEBUG, logger=test_log.name):
        assert inner("boom", cache="c3") == "out:boom"
    assert any("custom capture error" in rec.message for rec in caplog.records)

    # Dead weakref skips capture cleanly (use a fresh host not captured in
    # pytest's exc_info log handler frames).
    inner2 = InnerModel()
    host2 = Host()
    configure_mtp_instance(host2, enabled=True, prime_host_target=inner2)
    del host2
    gc.collect()
    captured.clear()
    assert inner2("tok3", cache="c4") == "out:tok3"
    assert captured == []


def test_mtp_logits_tail_slicing_and_return_hidden():
    h = _DummyTensor([[1.0], [2.0], [3.0], [4.0]])
    seen_shapes: list[tuple[int, ...]] = []

    def head_fn(x: _DummyTensor) -> list[list[float]]:
        seen_shapes.append(x.shape)
        return [[row[0] * 10.0] for row in x.rows]

    # logits_keep=0 projects all positions.
    assert mtp_logits_tail(h, head_fn, logits_keep=0, return_hidden=False) == [
        [10.0],
        [20.0],
        [30.0],
        [40.0],
    ]
    assert seen_shapes[-1] == (1, 4, 1)

    # logits_keep=2 slices tail for head_fn, but return_hidden returns unsliced h.
    logits, hidden = mtp_logits_tail(h, head_fn, logits_keep=2, return_hidden=True)
    assert logits == [[30.0], [40.0]]
    assert hidden is h
    assert seen_shapes[-1] == (1, 2, 1)

    # logits_keep >= seq_len does not slice.
    assert mtp_logits_tail(h, head_fn, logits_keep=10) == [
        [10.0],
        [20.0],
        [30.0],
        [40.0],
    ]
    assert seen_shapes[-1] == (1, 4, 1)


def test_run_paired_cache_mtp_blocks_none_and_populated():
    calls: list[tuple[int, object, object]] = []

    def make_block(idx: int):
        def _block(h, embed_tokens, input_ids, mask, pair):
            calls.append((idx, h, pair))
            return f"{h}->b{idx}"

        return _block

    blocks = [make_block(0), make_block(1)]

    # cache=None -> each block receives None.
    out, last = run_paired_cache_mtp_blocks(blocks, "h0", "emb", "ids", "mask", None)
    assert out == "h0->b0->b1"
    assert last is blocks[1]
    assert calls == [(0, "h0", None), (1, "h0->b0", None)]

    # Populated pairs and a pair whose first element is None.
    calls.clear()
    c0, c1 = SimpleNamespace(id=0), SimpleNamespace(id=1)
    out2, last2 = run_paired_cache_mtp_blocks(
        blocks, "h1", "emb", "ids", "mask", [c0, c1, None, None]
    )
    assert out2 == "h1->b0->b1"
    assert last2 is blocks[1]
    assert calls == [(0, "h1", [c0, c1]), (1, "h1->b0", None)]
