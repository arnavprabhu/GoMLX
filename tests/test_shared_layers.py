# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``omlx.patches._shared_layers`` and AST bypass regression guard."""

from __future__ import annotations

import ast
import logging
import sys
import types
from pathlib import Path

import pytest

from omlx.patches._shared_layers import (
    gather_sparse_mla_decode_kv,
    grouped_topk_expert_select,
    patch_prompt_utils_get_message_json,
    register_module_alias,
    register_vendored_module,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PATCHES_DIR = _REPO_ROOT / "omlx" / "patches"
_SYS_MODULES_MUTATING_METHODS = frozenset(
    {"setdefault", "update", "pop", "popitem", "clear"}
)


def _is_sys_modules_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _find_shared_layer_bypasses(source: str, filename: str = "<fixture>") -> list[str]:
    """Return human-readable violations for direct sys.modules or prompt_utils writes."""
    tree = ast.parse(source, filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _SYS_MODULES_MUTATING_METHODS
                and _is_sys_modules_expr(node.func.value)
            ):
                violations.append(
                    f"{filename}:{node.lineno}: direct sys.modules.{node.func.attr}() "
                    "(use omlx.patches._shared_layers)"
                )
            continue
        else:
            continue

        for target in targets:
            if isinstance(target, ast.Subscript) and _is_sys_modules_expr(target.value):
                violations.append(
                    f"{filename}:{node.lineno}: direct sys.modules[...] mutation "
                    "(use register_module_alias or register_vendored_module)"
                )
            elif (
                isinstance(target, ast.Attribute) and target.attr == "get_message_json"
            ):
                violations.append(
                    f"{filename}:{node.lineno}: direct get_message_json assignment "
                    "(use patch_prompt_utils_get_message_json)"
                )
    return violations


def test_shared_layers_has_no_top_level_mlx_import():
    source = (_PATCHES_DIR / "_shared_layers.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(
                    "mlx"
                ), f"Top-level mlx import forbidden in _shared_layers.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith(
                "mlx"
            ), f"Top-level mlx import forbidden in _shared_layers.py: {module}"


def test_register_module_alias_evicts_stale_submodules_and_wires_parent(
    monkeypatch, caplog
):
    parent = types.ModuleType("_omlx_test_pkg")
    old_mod = types.ModuleType("_omlx_test_pkg.target")
    old_mod.__file__ = "/old/target.py"
    stale_sub = types.ModuleType("_omlx_test_pkg.target.sub")
    new_mod = types.ModuleType("_omlx_test_pkg.target")
    new_mod.__file__ = "/new/target.py"

    monkeypatch.setitem(sys.modules, "_omlx_test_pkg", parent)
    monkeypatch.setitem(sys.modules, "_omlx_test_pkg.target", old_mod)
    monkeypatch.setitem(sys.modules, "_omlx_test_pkg.target.sub", stale_sub)

    with caplog.at_level(logging.WARNING, logger="omlx.patches._shared_layers"):
        returned = register_module_alias("_omlx_test_pkg.target", new_mod)

    assert returned is new_mod
    assert sys.modules["_omlx_test_pkg.target"] is new_mod
    assert "_omlx_test_pkg.target.sub" not in sys.modules
    assert parent.target is new_mod
    assert any(
        "Replacing _omlx_test_pkg.target" in rec.message for rec in caplog.records
    )


def test_register_module_alias_parent_before_child_preserves_new_submodule(monkeypatch):
    parent = types.ModuleType("_omlx_test_ms_pkg")
    old_pkg = types.ModuleType("_omlx_test_ms_pkg.muse")
    old_sub = types.ModuleType("_omlx_test_ms_pkg.muse.proc")
    new_pkg = types.ModuleType("_omlx_test_ms_pkg.muse")
    new_sub = types.ModuleType("_omlx_test_ms_pkg.muse.proc")

    monkeypatch.setitem(sys.modules, "_omlx_test_ms_pkg", parent)
    monkeypatch.setitem(sys.modules, "_omlx_test_ms_pkg.muse", old_pkg)
    monkeypatch.setitem(sys.modules, "_omlx_test_ms_pkg.muse.proc", old_sub)

    register_module_alias("_omlx_test_ms_pkg.muse", new_pkg)
    register_module_alias("_omlx_test_ms_pkg.muse.proc", new_sub)

    assert sys.modules["_omlx_test_ms_pkg.muse"] is new_pkg
    assert sys.modules["_omlx_test_ms_pkg.muse.proc"] is new_sub
    assert new_pkg.proc is new_sub
    assert parent.muse is new_pkg


def test_register_module_alias_skip_if_present(monkeypatch):
    existing = types.ModuleType("_omlx_test_skip.mod")
    stale_sub = types.ModuleType("_omlx_test_skip.mod.child")
    replacement = types.ModuleType("_omlx_test_skip.mod")

    monkeypatch.setitem(sys.modules, "_omlx_test_skip.mod", existing)
    monkeypatch.setitem(sys.modules, "_omlx_test_skip.mod.child", stale_sub)

    result = register_module_alias(
        "_omlx_test_skip.mod", replacement, skip_if_present=True
    )

    assert result is existing
    assert sys.modules["_omlx_test_skip.mod"] is existing
    assert sys.modules["_omlx_test_skip.mod.child"] is stale_sub


def test_register_module_alias_ensure_parent_imports_unloaded_parent(
    monkeypatch, tmp_path
):
    pkg_dir = tmp_path / "_omlx_ep_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "_omlx_ep_pkg", raising=False)
    monkeypatch.delitem(sys.modules, "_omlx_ep_pkg.leaf", raising=False)
    monkeypatch.delitem(sys.modules, "_omlx_ep_pkg.leaf_no_parent", raising=False)

    mod_a = types.ModuleType("_omlx_ep_pkg.leaf_no_parent")
    register_module_alias("_omlx_ep_pkg.leaf_no_parent", mod_a, ensure_parent=False)
    assert "_omlx_ep_pkg" not in sys.modules

    mod_b = types.ModuleType("_omlx_ep_pkg.leaf")
    register_module_alias("_omlx_ep_pkg.leaf", mod_b, ensure_parent=True)
    assert "_omlx_ep_pkg" in sys.modules
    assert sys.modules["_omlx_ep_pkg"].leaf is mod_b

    # Clean up modules added during this test.
    sys.modules.pop("_omlx_ep_pkg.leaf_no_parent", None)
    sys.modules.pop("_omlx_ep_pkg.leaf", None)
    sys.modules.pop("_omlx_ep_pkg", None)


def test_register_vendored_module_aliases_and_early_return(monkeypatch, tmp_path):
    parent = types.ModuleType("_omlx_vend_pkg")
    monkeypatch.setitem(sys.modules, "_omlx_vend_pkg", parent)
    mod_file = tmp_path / "sample_mod.py"
    mod_file.write_text("VALUE = 42\n", encoding="utf-8")

    qualname = "_omlx_vend_pkg.primary"
    alias = "_omlx_vend_pkg.secondary"
    monkeypatch.delitem(sys.modules, qualname, raising=False)
    monkeypatch.delitem(sys.modules, alias, raising=False)

    loaded = register_vendored_module(
        qualname, mod_file, package="_omlx_vend_pkg", aliases=(alias,)
    )
    assert loaded.VALUE == 42
    assert sys.modules[qualname] is loaded
    assert sys.modules[alias] is loaded
    assert parent.primary is loaded
    assert parent.secondary is loaded

    # Even when the primary module is already loaded (skip_if_same_file / skip_if_present),
    # calling register_vendored_module ensures aliases are wired.
    sys.modules.pop(alias, None)
    reused = register_vendored_module(
        qualname,
        mod_file,
        package="_omlx_vend_pkg",
        aliases=(alias,),
        skip_if_same_file=True,
    )
    assert reused is loaded
    assert sys.modules[alias] is loaded

    sys.modules.pop(alias, None)
    skipped = register_vendored_module(
        qualname,
        mod_file,
        package="_omlx_vend_pkg",
        aliases=(alias,),
        skip_if_present=True,
    )
    assert skipped is loaded
    assert sys.modules[alias] is loaded

    sys.modules.pop(qualname, None)
    sys.modules.pop(alias, None)


def test_patch_prompt_utils_rewrite_and_guards():
    calls: list[tuple[str, str]] = []

    def original(
        model_name,
        prompt,
        role="user",
        skip_image_token=False,
        skip_audio_token=False,
        num_images=0,
        num_audios=0,
        **kwargs,
    ):
        calls.append((model_name, prompt))
        return {"model": model_name, "role": role, "prompt": prompt}

    prompt_utils = types.SimpleNamespace(get_message_json=original)
    patch_prompt_utils_get_message_json(
        prompt_utils,
        "_omlx_test_rewrite",
        rewrite_model_name=lambda name: "rewritten" if name == "custom" else name,
    )
    wrapped = prompt_utils.get_message_json
    assert wrapped._omlx_test_rewrite is True
    assert wrapped._omlx_original is original

    # Idempotent: second call must not double-wrap.
    patch_prompt_utils_get_message_json(
        prompt_utils,
        "_omlx_test_rewrite",
        rewrite_model_name=lambda name: "other",
    )
    assert prompt_utils.get_message_json is wrapped

    assert prompt_utils.get_message_json("custom", "hi") == {
        "model": "rewritten",
        "role": "user",
        "prompt": "hi",
    }
    assert prompt_utils.get_message_json("plain", "yo") == {
        "model": "plain",
        "role": "user",
        "prompt": "yo",
    }
    assert calls == [("rewritten", "hi"), ("plain", "yo")]

    # Missing get_message_json must be a no-op.
    empty_utils = types.SimpleNamespace()
    patch_prompt_utils_get_message_json(
        empty_utils,
        "_omlx_test_rewrite",
        rewrite_model_name=lambda name: name,
    )
    assert not hasattr(empty_utils, "get_message_json")


def test_grouped_topk_expert_select_dropped_group_value_and_norm():
    mx = pytest.importorskip("mlx.core")

    # 2 groups of 2 experts. Negative bias pushes group 1 scores below 0 while
    # keeping group 1's top-2 sum higher than group 0's (which has very negative bias).
    # With dropped_group_value=0.0, dropped group 0 (0.0) beats kept group 1 (-0.5);
    # with dropped_group_value=-inf, kept group 1 experts (indices 2, 3) win.
    gates = mx.array([[0.0, 0.0, 0.0, 0.0]], dtype=mx.float32)
    bias = mx.array([-5.0, -5.0, -1.0, -1.0], dtype=mx.float32)

    inds_zero, _ = grouped_topk_expert_select(
        gates,
        bias,
        top_k=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=True,
        dropped_group_value=0.0,
    )
    inds_ninf, _ = grouped_topk_expert_select(
        gates,
        bias,
        top_k=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=True,
        dropped_group_value=-mx.inf,
    )
    assert sorted(inds_zero[0].tolist()) == [0, 1]
    assert sorted(inds_ninf[0].tolist()) == [2, 3]

    # top_k=1 with norm_topk_prob=True:
    # require_multi_topk_for_norm=True keeps raw sigmoid (~0.5), False normalizes to ~1.0.
    _, w_no_norm = grouped_topk_expert_select(
        gates,
        None,
        top_k=1,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.0,
        norm_topk_prob=True,
        require_multi_topk_for_norm=True,
    )
    _, w_norm = grouped_topk_expert_select(
        gates,
        None,
        top_k=1,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.0,
        norm_topk_prob=True,
        require_multi_topk_for_norm=False,
    )
    assert w_no_norm.item() == pytest.approx(1.0, abs=1e-5)
    assert w_norm.item() == pytest.approx(2.0, abs=1e-5)


def test_gather_sparse_mla_decode_kv_clamp_bounds_and_masks():
    mx = pytest.importorskip("mlx.core")

    q_pe = mx.ones((1, 2, 1, 4), dtype=mx.float32)
    k_pe = mx.arange(12, dtype=mx.float32).reshape(1, 1, 3, 4)
    kv_latent = mx.arange(18, dtype=mx.float32).reshape(1, 1, 3, 6)
    # Include an out-of-bounds index (99 >= total=3) alongside valid indices 0 and 2.
    topk = mx.array([[[[0, 2, 99]]]], dtype=mx.int32)
    mask_4d = mx.array([[[[True, True, False]]]])

    gathered, pe_scores, out_mask = gather_sparse_mla_decode_kv(
        q_pe, k_pe, kv_latent, mask_4d, topk, scale=0.5, clamp_bounds=True
    )
    assert gathered.shape == (1, 1, 3, 6)
    assert out_mask.tolist() == [[[[True, False, False]]]]
    fmin = float(mx.finfo(mx.float32).min)
    scores_list = pe_scores[0, 0, 0].tolist()
    assert scores_list[0] == pytest.approx(3.0, abs=1e-5)
    assert scores_list[1] == pytest.approx(fmin)
    assert scores_list[2] == pytest.approx(fmin)

    # Without clamp_bounds and with mask=None, valid in-bounds gather works with no mask.
    in_bounds = mx.array([[[[0, 2]]]], dtype=mx.int32)
    gathered2, pe_scores2, out_mask2 = gather_sparse_mla_decode_kv(
        q_pe, k_pe, kv_latent, None, in_bounds, scale=0.5, clamp_bounds=False
    )
    assert gathered2.shape == (1, 1, 2, 6)
    assert out_mask2 is None
    assert pe_scores2.shape == (1, 2, 1, 2)


def test_gather_sparse_mla_decode_kv_masked_fill_values():
    mx = pytest.importorskip("mlx.core")

    q_pe = mx.ones((1, 1, 1, 2), dtype=mx.float32)
    k_pe = mx.ones((1, 1, 2, 2), dtype=mx.float32)
    kv_latent = mx.ones((1, 1, 2, 2), dtype=mx.float32)
    mask = mx.array([[[[True, False]]]])

    _, default_scores, _ = gather_sparse_mla_decode_kv(
        q_pe, k_pe, kv_latent, mask, None, scale=1.0
    )
    assert default_scores[0, 0, 0, 0].item() == pytest.approx(2.0)
    assert default_scores[0, 0, 0, 1].item() == mx.finfo(mx.float32).min

    _, inf_scores, _ = gather_sparse_mla_decode_kv(
        q_pe, k_pe, kv_latent, mask, None, scale=1.0, masked_fill=float("-inf")
    )
    assert inf_scores[0, 0, 0, 0].item() == pytest.approx(2.0)
    assert inf_scores[0, 0, 0, 1].item() == float("-inf")


def test_no_non_vendor_patch_bypasses_shared_layers():
    violations: list[str] = []
    for path in sorted(_PATCHES_DIR.rglob("*.py")):
        if "vendor" in path.parts or path.name == "_shared_layers.py":
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        violations.extend(
            _find_shared_layer_bypasses(path.read_text(encoding="utf-8"), rel)
        )
    assert violations == [], "Found _shared_layers bypasses:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "snippet",
    [
        'import sys\nsys.modules["mlx_lm.models.foo"] = object()\n',
        'import sys\nsys.modules.setdefault("mlx_lm.models.foo", object())\n',
        'import sys\ndel sys.modules["mlx_lm.models.foo"]\n',
        "prompt_utils.get_message_json = lambda *a, **k: {}\n",
    ],
)
def test_ast_regression_guard_rejects_bypass_fixtures(snippet):
    violations = _find_shared_layer_bypasses(snippet, "fixture.py")
    assert violations, f"AST guard failed to reject bypass snippet:\n{snippet}"
