# SPDX-License-Identifier: Apache-2.0
"""Contract guardrails for CUDA helper model families."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

FAMILIES_DIR = Path(__file__).resolve().parents[1] / "omlx_cuda_helper" / "families"

_DUPLICATE_SCALAR_MARKERS = (
    "float to_float(",
    "void from_float(",
    "float v41_float(",
    "float ink_f(",
    "void mm3_store(",
)


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def check_family_source(source: str, path: str = "<snippet>") -> list[str]:
    """Return shared-base bypass violations found in a family module."""
    tree = ast.parse(source, filename=path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_Embedding":
            violations.append(
                f"{path}:{node.lineno}: local _Embedding class bypasses _stage_base"
            )
        elif isinstance(node, ast.Call):
            target = _dotted_name(node.func)
            if target is not None and (
                target == "cuda_kernel" or target.endswith(".fast.cuda_kernel")
            ):
                violations.append(
                    f"{path}:{node.lineno}: direct {target}() bypasses cached_kernel"
                )
            elif target is not None and target.endswith(".cuda.is_available"):
                violations.append(
                    f"{path}:{node.lineno}: direct {target}() bypasses cuda_available"
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for marker in _DUPLICATE_SCALAR_MARKERS:
                if marker in node.value:
                    violations.append(
                        f"{path}:{node.lineno}: duplicate CUDA scalar helper ({marker})"
                    )
    return violations


def test_family_modules_use_shared_bases() -> None:
    family_dirs = sorted(
        p for p in FAMILIES_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    assert len(family_dirs) >= 6
    violations: list[str] = []
    for family_dir in family_dirs:
        for py_file in sorted(family_dir.rglob("*.py")):
            rel = str(py_file.relative_to(FAMILIES_DIR))
            violations.extend(check_family_source(py_file.read_text(), rel))
    assert violations == []


def test_ast_guardrail_catches_bypasses() -> None:
    bad_kernel = "def build():\n    return mx.fast.cuda_kernel(name='x')\n"
    assert any("cached_kernel" in v for v in check_family_source(bad_kernel))

    bad_embedding = "class _Embedding:\n    pass\n"
    assert any("_Embedding" in v for v in check_family_source(bad_embedding))

    bad_header = 'HDR = "__device__ inline float to_float(float x) { return x; }"\n'
    assert any("scalar helper" in v for v in check_family_source(bad_header))

    bad_avail = "def available():\n    return mx.cuda.is_available()\n"
    assert any("cuda_available" in v for v in check_family_source(bad_avail))


def test_cuda_available_null_safe_and_delegated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx.core")
    from omlx_cuda_helper.families import _kernel_base
    from omlx_cuda_helper.families.deepseek_v41 import kernels as deepseek_kernels
    from omlx_cuda_helper.families.glm5_next import kernels as glm5_kernels
    from omlx_cuda_helper.families.inkling2 import kernels as inkling2_kernels
    from omlx_cuda_helper.families.minimax_m3_vl import kernels as minimax_kernels
    from omlx_cuda_helper.families.qwen3_5 import kernels as qwen3_5_kernels
    from omlx_cuda_helper.families.qwen4_exp import kernels as qwen4_kernels

    checks = (
        deepseek_kernels.available,
        glm5_kernels.active,
        inkling2_kernels.available,
        minimax_kernels.available,
        qwen3_5_kernels.available,
        qwen4_kernels.available,
    )

    monkeypatch.setattr(_kernel_base.mx, "cuda", None, raising=False)
    assert _kernel_base.cuda_available() is False
    for fn in checks:
        assert fn() is False

    monkeypatch.setattr(
        _kernel_base.mx,
        "cuda",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    assert _kernel_base.cuda_available() is True
    for fn in checks:
        assert fn() is True


def test_rel_l2_error_handles_zero_norm_reference() -> None:
    mx = pytest.importorskip("mlx.core")
    from omlx_cuda_helper.families import _kernel_base

    zeros = mx.zeros((4,), dtype=mx.float32)
    ones = mx.ones((4,), dtype=mx.float32)

    same_err = _kernel_base.rel_l2_error(zeros, zeros)
    assert same_err == 0.0
    assert not math.isnan(same_err)

    diff_err = _kernel_base.rel_l2_error(ones, zeros)
    assert math.isfinite(diff_err)
    assert diff_err > 1e20


def test_cached_kernel_recompiles_when_source_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx.core")
    from omlx_cuda_helper.families import _kernel_base

    compiled: list[str] = []

    def fake_cuda_kernel(*, source: str, **kwargs: object) -> SimpleNamespace:
        compiled.append(source)
        return SimpleNamespace(source=source)

    monkeypatch.setattr(
        _kernel_base,
        "mx",
        SimpleNamespace(fast=SimpleNamespace(cuda_kernel=fake_cuda_kernel)),
    )
    cache: dict[object, object] = {}
    first = _kernel_base.cached_kernel(
        cache,
        "key",
        name="k",
        input_names=["x"],
        output_names=["y"],
        source="source-a",
    )
    again = _kernel_base.cached_kernel(
        cache,
        "key",
        name="k",
        input_names=["x"],
        output_names=["y"],
        source="source-a",
    )
    changed = _kernel_base.cached_kernel(
        cache,
        "key",
        name="k",
        input_names=["x"],
        output_names=["y"],
        source="source-b",
    )

    assert first is again
    assert changed is not first
    assert compiled == ["source-a", "source-b"]


def test_minimax_and_qwen4_verify_handle_zero_norm_reference() -> None:
    mx = pytest.importorskip("mlx.core")
    from omlx_cuda_helper.families.minimax_m3_vl import stage as minimax_stage
    from omlx_cuda_helper.families.qwen4_exp import layers as qwen4_layers

    class _ZeroModule:
        def __init__(self, kernel_val: float) -> None:
            self.kernel = True
            self.router_kernel = False
            self._kernel_val = kernel_val

        def __call__(self, x, *args):
            val = self._kernel_val if self.kernel else 0.0
            out = mx.full(x.shape, val, dtype=mx.float32)
            return (out, None) if args else out

        def gates(self, x):
            return mx.zeros((x.shape[0], 2), dtype=mx.float32)

    layer = SimpleNamespace(
        attention=_ZeroModule(0.0),
        moe=True,
        mlp=_ZeroModule(1.0),
    )
    stage_stub = SimpleNamespace(
        hidden=4,
        dtype=mx.float32,
        _off=set(),
        layers=[layer],
    )
    cfg = SimpleNamespace(block=1, top_blocks=1)
    minimax_stage.Stage.__dict__["_verify_kernels"](stage_stub, cfg)
    assert layer.attention.kernel is True
    assert layer.mlp.kernel is False
    assert "routed experts" in stage_stub._off

    class _ZeroMoE(qwen4_layers.MoE):
        def __init__(self) -> None:
            self.gate_up = (mx.zeros((4, 4, 4)),)
            self.top_k = 2
            self.oqh = True
            self.expert_kernel = False
            object.__setattr__(self, "router", SimpleNamespace(weight=mx.zeros((4, 4))))

        def experts(self, x, chosen):
            zeros = mx.zeros((1, x.shape[1], 4))
            return zeros, zeros

    moe = _ZeroMoE()
    assert moe._experts_match(mx.float32) is True
