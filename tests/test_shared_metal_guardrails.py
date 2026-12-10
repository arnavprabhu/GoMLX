# SPDX-License-Identifier: Apache-2.0
"""AST guardrails and unit tests for shared Metal helpers, SDPA hooks, and NAX dedup."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = REPO_ROOT / "omlx" / "patches"
SHARED_METAL_REL = "omlx/patches/_shared_metal.py"
# qwen35_verify_sdpa_split.py wraps a single class's module for ChainKVCache,
# which install_sdpa_hook (package-wide mlx_lm/mlx_vlm hook) does not represent.
SDPA_ASSIGN_ALLOWLIST = {
    SHARED_METAL_REL,
    "omlx/patches/qwen35_verify_sdpa_split.py",
}
MIGRATED_METAL_KERNEL_FILES = (
    "omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py",
    "omlx/patches/inkling2/kernels.py",
    "omlx/patches/deepseek_v41/decode_nax.py",
    "omlx/patches/qwen35_gdn_prework.py",
)


def _find_inline_mpp_headers(source: str, rel_path: str) -> list[tuple[str, int]]:
    if rel_path == SHARED_METAL_REL:
        return []
    hits = []
    for lineno, line in enumerate(source.splitlines(), 1):
        if "MetalPerformancePrimitives.h" in line:
            hits.append((rel_path, lineno))
    return hits


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _is_local_nax_wrapper(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    call_names = {_call_name(c) for c in calls}
    if "is_nax_available" not in call_names:
        return False

    # Pattern 1: try/except wrapping is_nax_available (returning or assigning False).
    for node in ast.walk(fn):
        if isinstance(node, ast.Try):
            try_calls = {
                _call_name(n) for n in ast.walk(node) if isinstance(n, ast.Call)
            }
            if "is_nax_available" in try_calls:
                return True

    # Pattern 2: 0-arg wrapper whose only calls are is_nax_available / bool.
    total_args = (
        len(fn.args.posonlyargs)
        + len(fn.args.args)
        + len(fn.args.kwonlyargs)
        + (1 if fn.args.vararg else 0)
        + (1 if fn.args.kwarg else 0)
    )
    return total_args == 0 and call_names <= {"is_nax_available", "bool"}


def _find_local_nax_wrappers(source: str, rel_path: str) -> list[tuple[str, int, str]]:
    if rel_path == SHARED_METAL_REL:
        return []
    tree = ast.parse(source, filename=rel_path)
    hits = []
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and _is_local_nax_wrapper(node):
            hits.append((rel_path, node.lineno, node.name))
    return hits


def _find_manual_sdpa_assignments(source: str, rel_path: str) -> list[tuple[str, int]]:
    if rel_path in SDPA_ASSIGN_ALLOWLIST:
        return []
    tree = ast.parse(source, filename=rel_path)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "scaled_dot_product_attention"
                ):
                    hits.append((rel_path, node.lineno))
        elif (
            isinstance(node, ast.Call)
            and _call_name(node) == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "scaled_dot_product_attention"
        ):
            hits.append((rel_path, node.lineno))
    return hits


def _iter_patch_files():
    for path in sorted(PATCHES_DIR.rglob("*.py")):
        yield path, path.relative_to(REPO_ROOT).as_posix()


def test_no_inline_mpp_headers_in_patches():
    violations = []
    for path, rel_path in _iter_patch_files():
        violations.extend(_find_inline_mpp_headers(path.read_text(), rel_path))
    assert (
        violations == []
    ), f"Inline MPP headers found outside _shared_metal.py: {violations}"


def test_no_local_nax_available_wrappers_in_patches():
    violations = []
    for path, rel_path in _iter_patch_files():
        violations.extend(_find_local_nax_wrappers(path.read_text(), rel_path))
    assert violations == [], f"Local is_nax_available wrappers found: {violations}"


def test_no_manual_sdpa_monkeypatching_in_patches():
    violations = []
    for path, rel_path in _iter_patch_files():
        violations.extend(_find_manual_sdpa_assignments(path.read_text(), rel_path))
    assert (
        violations == []
    ), f"Direct scaled_dot_product_attention assignment found: {violations}"


def test_ast_guardrails_catch_synthetic_bypasses():
    fake_path = "omlx/patches/synthetic_bypass.py"

    mpp_src = (
        '_H = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"\n'
    )
    assert _find_inline_mpp_headers(mpp_src, fake_path) == [(fake_path, 1)]

    nax_try_src = (
        "def check(model):\n"
        "    try:\n"
        "        from omlx.custom_kernels.nax import is_nax_available\n"
        "        return bool(is_nax_available())\n"
        "    except Exception:\n"
        "        return False\n"
    )
    assert _find_local_nax_wrappers(nax_try_src, fake_path) == [(fake_path, 1, "check")]

    nax_zero_arg_src = "def _on_nax():\n" "    return bool(is_nax_available())\n"
    assert _find_local_nax_wrappers(nax_zero_arg_src, fake_path) == [
        (fake_path, 1, "_on_nax")
    ]

    sdpa_attr_src = "mlx_base.scaled_dot_product_attention = patched\n"
    assert _find_manual_sdpa_assignments(sdpa_attr_src, fake_path) == [(fake_path, 1)]

    sdpa_setattr_src = 'setattr(mod, "scaled_dot_product_attention", patched)\n'
    assert _find_manual_sdpa_assignments(sdpa_setattr_src, fake_path) == [
        (fake_path, 1)
    ]


@pytest.mark.parametrize("rel_path", MIGRATED_METAL_KERNEL_FILES)
def test_migrated_files_use_get_or_compile_kernel(rel_path):
    source = (REPO_ROOT / rel_path).read_text()
    tree = ast.parse(source, filename=rel_path)
    direct_calls = []
    helper_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "metal_kernel"
            ):
                direct_calls.append(node.lineno)
            elif _call_name(node) == "get_or_compile_kernel":
                helper_calls += 1
    assert (
        direct_calls == []
    ), f"{rel_path} still calls metal_kernel directly at {direct_calls}"
    assert helper_calls > 0, f"{rel_path} does not call get_or_compile_kernel"


def test_nax_tiles_deduplicated_mma():
    source = (REPO_ROOT / "omlx" / "custom_kernels" / "nax_tiles.py").read_text()
    assert "namespace omlx_nax {" in source
    assert "} // namespace omlx_nax" in source
    assert source.count("mpp::tensor_ops::matmul2d_descriptor(") == 1
    assert "METAL_FUNC static constexpr void _mma_impl(" in source
    assert source.count("METAL_FUNC static constexpr void mma(") == 2
    assert "_mma_impl<false," in source
    assert "_mma_impl<true," in source


def test_turboquant_install_sdpa_hook_preserves_vlm_delegate(monkeypatch):
    lm_calls = []
    vlm_calls = []

    def lm_original_sdpa(queries, keys, values, cache, scale, mask=None, sinks=None):
        lm_calls.append((queries, scale))
        return "lm-result"

    def vlm_original_sdpa(queries, keys, values, cache, scale, mask=None, sinks=None):
        vlm_calls.append((queries, scale))
        return "vlm-result"

    fake_mlx_lm_base = types.ModuleType("mlx_lm.models.base")
    fake_mlx_lm_base.scaled_dot_product_attention = lm_original_sdpa
    fake_mlx_lm_sub = types.ModuleType("mlx_lm.models.fake_lm")
    fake_mlx_lm_sub.scaled_dot_product_attention = lm_original_sdpa

    fake_mlx_vlm_base = types.ModuleType("mlx_vlm.models.base")
    fake_mlx_vlm_base.scaled_dot_product_attention = vlm_original_sdpa
    fake_mlx_vlm_sub = types.ModuleType("mlx_vlm.models.fake_vlm")
    fake_mlx_vlm_sub.scaled_dot_product_attention = vlm_original_sdpa

    fake_tq_kv = types.ModuleType("omlx.turboquant_kv")
    fake_tq_kv._state_length = lambda x: 0

    stubbed_mlx = False
    try:
        importlib.import_module("mlx.core")
    except ImportError:
        stubbed_mlx = True

    saved_omlx_mods: dict[str, types.ModuleType | None] = {}
    if stubbed_mlx:
        # Provide lightweight fake mlx / omlx shells only when mlx is absent
        # (e.g. non-Apple-Silicon hosts), and restore sys.modules in finally so
        # fake mlx.core never leaks into subsequent tests.
        fake_mlx = types.ModuleType("mlx")
        fake_mx = types.ModuleType("mlx.core")
        fake_mx.array = object
        fake_mlx.core = fake_mx

        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_mlx_lm_models = types.ModuleType("mlx_lm.models")
        fake_mlx_lm_cache = types.ModuleType("mlx_lm.models.cache")
        fake_mlx_lm_cache.create_causal_mask = lambda *a, **kw: None
        fake_mlx_lm.models = fake_mlx_lm_models
        fake_mlx_lm_models.base = fake_mlx_lm_base
        fake_mlx_lm_models.cache = fake_mlx_lm_cache

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm_models = types.ModuleType("mlx_vlm.models")
        fake_mlx_vlm.models = fake_mlx_vlm_models
        fake_mlx_vlm_models.base = fake_mlx_vlm_base

        omlx_pkg = types.ModuleType("omlx")
        omlx_pkg.__path__ = [str(REPO_ROOT / "omlx")]
        patches_pkg = types.ModuleType("omlx.patches")
        patches_pkg.__path__ = [str(PATCHES_DIR)]

        for name, mod in {
            "mlx": fake_mlx,
            "mlx.core": fake_mx,
            "mlx_lm": fake_mlx_lm,
            "mlx_lm.models": fake_mlx_lm_models,
            "mlx_lm.models.cache": fake_mlx_lm_cache,
            "mlx_vlm": fake_mlx_vlm,
            "mlx_vlm.models": fake_mlx_vlm_models,
            "omlx": omlx_pkg,
            "omlx.patches": patches_pkg,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        for mod_name in (
            "omlx.patches._shared_metal",
            "omlx.patches.turboquant_attention",
        ):
            saved_omlx_mods[mod_name] = sys.modules.pop(mod_name, None)
    else:
        # Import turboquant_attention before monkeypatching sys.modules so its
        # top-level imports bind to the real mlx.core and mlx_lm.models.cache.
        importlib.import_module("omlx.patches.turboquant_attention")
        for pkg_root, pkg_models, base_mod in (
            ("mlx_lm", "mlx_lm.models", fake_mlx_lm_base),
            ("mlx_vlm", "mlx_vlm.models", fake_mlx_vlm_base),
        ):
            try:
                importlib.import_module(pkg_models)
            except ImportError:
                root_stub = types.ModuleType(pkg_root)
                models_stub = types.ModuleType(pkg_models)
                root_stub.models = models_stub
                models_stub.base = base_mod
                monkeypatch.setitem(sys.modules, pkg_root, root_stub)
                monkeypatch.setitem(sys.modules, pkg_models, models_stub)

    for name, mod in {
        "mlx_lm.models.base": fake_mlx_lm_base,
        "mlx_lm.models.fake_lm": fake_mlx_lm_sub,
        "mlx_vlm.models.base": fake_mlx_vlm_base,
        "mlx_vlm.models.fake_vlm": fake_mlx_vlm_sub,
        "omlx.turboquant_kv": fake_tq_kv,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    try:
        tq = importlib.import_module("omlx.patches.turboquant_attention")
        monkeypatch.setattr(tq, "_PATCHED", False)
        monkeypatch.setattr(tq, "_unwrap_tq_cache", lambda cache: (None, None))
        monkeypatch.setattr(tq, "_patch_update_eval_policy", lambda: None)
        monkeypatch.setattr(tq, "_patch_vlm_target_verify_attention", lambda: None)

        assert tq.apply_turboquant_attention_patch() is True
        assert fake_mlx_lm_base.scaled_dot_product_attention is not lm_original_sdpa
        assert fake_mlx_vlm_base.scaled_dot_product_attention is not vlm_original_sdpa
        assert (
            fake_mlx_lm_base.scaled_dot_product_attention
            is not fake_mlx_vlm_base.scaled_dot_product_attention
        )
        assert (
            fake_mlx_lm_sub.scaled_dot_product_attention
            is fake_mlx_lm_base.scaled_dot_product_attention
        )
        assert (
            fake_mlx_vlm_sub.scaled_dot_product_attention
            is fake_mlx_vlm_base.scaled_dot_product_attention
        )

        assert (
            fake_mlx_lm_base.scaled_dot_product_attention(
                "q_lm", "k", "v", None, 0.5, None
            )
            == "lm-result"
        )
        assert (
            fake_mlx_vlm_base.scaled_dot_product_attention(
                "q_vlm", "k", "v", None, 0.25, None
            )
            == "vlm-result"
        )
        assert lm_calls == [("q_lm", 0.5)]
        assert vlm_calls == [("q_vlm", 0.25)]
    finally:
        for mod_name, prev in saved_omlx_mods.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
