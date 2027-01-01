# SPDX-License-Identifier: Apache-2.0
"""Signature and mock-dispatch tests for quant_matmul ane.py and fast.py wrappers."""

from __future__ import annotations

import inspect
import types
from typing import Any

import mlx.core as mx
import pytest

import omlx.custom_kernels.quant_matmul.ane as ane
import omlx.custom_kernels.quant_matmul.fast as fast

_EMPTY = inspect.Parameter.empty
_POS_OR_KW = inspect.Parameter.POSITIONAL_OR_KEYWORD
_KW_ONLY = inspect.Parameter.KEYWORD_ONLY


def _sig_spec(fn: Any) -> list[tuple[str, Any, Any]]:
    return [
        (name, param.kind, param.default)
        for name, param in inspect.signature(fn).parameters.items()
    ]


def _make_recorder(
    return_value: Any = "ok",
) -> tuple[list[tuple[tuple[Any, ...], dict[str, Any]]], Any]:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fn(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return return_value

    return calls, _fn


def test_ane_exposes_ext_and_import_error_from_fast() -> None:
    assert hasattr(ane, "_ext")
    assert hasattr(ane, "_IMPORT_ERROR")
    assert ane._ext is fast._ext
    assert ane._IMPORT_ERROR is fast._IMPORT_ERROR


@pytest.mark.parametrize(
    ("fn_name", "expected_params"),
    [
        (
            "cpu_fp16_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
            ],
        ),
        (
            "ane_dual_cpu_fp16_q4_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_cpu_fp16_q4_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_cpu_fp16_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_cpu_fp16_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("profile_category", _POS_OR_KW, 1),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
            ],
        ),
        (
            "ane_dual_cpu_fp16_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_dual_cpu_fp16_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("profile_category", _POS_OR_KW, 1),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
            ],
        ),
        (
            "ane_compile_linear_bank",
            [
                ("weights", _POS_OR_KW, _EMPTY),
                ("sequence_length", _POS_OR_KW, _EMPTY),
                ("ane_instance", _POS_OR_KW, _EMPTY),
            ],
        ),
        ("ane_linear_bank_builder", [("sequence_length", _POS_OR_KW, _EMPTY)]),
        ("ane_fused_bank_builder", [("sequence_length", _POS_OR_KW, _EMPTY)]),
        (
            "ane_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("profile_category", _POS_OR_KW, 1),
            ],
        ),
        (
            "ane_compile_fp16_linear",
            [("weight", _POS_OR_KW, _EMPTY), ("sequence_length", _POS_OR_KW, _EMPTY)],
        ),
        (
            "ane_compile_swiglu_down",
            [
                ("gate_weight", _POS_OR_KW, _EMPTY),
                ("up_weight", _POS_OR_KW, _EMPTY),
                ("down_weight", _POS_OR_KW, _EMPTY),
                ("sequence_length", _POS_OR_KW, _EMPTY),
                ("ane_instance", _POS_OR_KW, 0),
            ],
        ),
        (
            "ane_compile_swiglu_down_bank",
            [
                ("gate_weights", _POS_OR_KW, _EMPTY),
                ("up_weights", _POS_OR_KW, _EMPTY),
                ("down_weights", _POS_OR_KW, _EMPTY),
                ("sequence_length", _POS_OR_KW, _EMPTY),
                ("ane_instance", _POS_OR_KW, _EMPTY),
            ],
        ),
        (
            "ane_q4_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
            ],
        ),
        (
            "ane_q4_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_affine_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_dual_affine_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("profile_category", _POS_OR_KW, 1),
            ],
        ),
        (
            "ane_dual_q4_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_dual_affine_swiglu_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_weight", _POS_OR_KW, _EMPTY),
                ("gpu_scales", _POS_OR_KW, _EMPTY),
                ("gpu_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("up_suffix", _POS_OR_KW, None),
            ],
        ),
        (
            "ane_q4_swiglu_down_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_weight", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_scales", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_biases", _POS_OR_KW, _EMPTY),
                ("gpu_down_weight", _POS_OR_KW, _EMPTY),
                ("gpu_down_scales", _POS_OR_KW, _EMPTY),
                ("gpu_down_biases", _POS_OR_KW, _EMPTY),
                ("ane_model", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
            ],
        ),
        (
            "ane_dual_q4_swiglu_down_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_weight", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_scales", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_biases", _POS_OR_KW, _EMPTY),
                ("gpu_down_weight", _POS_OR_KW, _EMPTY),
                ("gpu_down_scales", _POS_OR_KW, _EMPTY),
                ("gpu_down_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
            ],
        ),
        (
            "ane_dual_cpu_fp16_q4_swiglu_down_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("cpu_gate_up_weight", _POS_OR_KW, _EMPTY),
                ("cpu_down_weight", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_weight", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_scales", _POS_OR_KW, _EMPTY),
                ("gpu_gate_up_biases", _POS_OR_KW, _EMPTY),
                ("gpu_down_weight", _POS_OR_KW, _EMPTY),
                ("gpu_down_scales", _POS_OR_KW, _EMPTY),
                ("gpu_down_biases", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 128),
                ("cpu_threads", _POS_OR_KW, 0),
                ("cpu_shared_resource", _POS_OR_KW, False),
            ],
        ),
        (
            "ane_dual_only_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("fuse_swiglu", _KW_ONLY, False),
                ("profile_category", _KW_ONLY, 0),
            ],
        ),
        (
            "ane_dual_launch",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("slot", _KW_ONLY, 0),
                ("profile_category", _KW_ONLY, 0),
            ],
        ),
        (
            "ane_dual_consume",
            [
                ("token", _POS_OR_KW, _EMPTY),
                ("ane_model0", _POS_OR_KW, _EMPTY),
                ("ane_model1", _POS_OR_KW, _EMPTY),
                ("slot", _KW_ONLY, 0),
                ("fuse_swiglu", _KW_ONLY, False),
                ("profile_category", _KW_ONLY, 0),
                ("gpu_suffix", _KW_ONLY, None),
                ("output_dtype", _KW_ONLY, mx.bfloat16),
            ],
        ),
    ],
)
def test_ane_wrapper_signatures(
    fn_name: str, expected_params: list[tuple[str, Any, Any]]
) -> None:
    assert _sig_spec(getattr(ane, fn_name)) == expected_params


@pytest.mark.parametrize(
    ("fn_name", "expected_params"),
    [
        (
            "affine_q4_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 64),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "affine_q5_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 64),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "affine_q6_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 64),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "affine_q8_qmm_t",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 8),
                ("group_size", _POS_OR_KW, 64),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "moe_weighted_sum",
            [
                ("x_sorted", _POS_OR_KW, _EMPTY),
                ("inv_order", _POS_OR_KW, _EMPTY),
                ("scores", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "oq_a8_quantize",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("act_mode", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "oq_a8_qmm_t",
            [
                ("qa", _POS_OR_KW, _EMPTY),
                ("sa", _POS_OR_KW, _EMPTY),
                ("ra", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("act_mode", _POS_OR_KW, 0),
                ("variant", _POS_OR_KW, 800),
                ("packed", _KW_ONLY, False),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "oq_a8_stage_a_v8",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("act_mode", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "oq_a8_stage_a_natural",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("act_mode", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        ("sym_fwht_128", [("x", _POS_OR_KW, _EMPTY), ("stream", _KW_ONLY, None)]),
        (
            "sym_a8_stage_a",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("hadamard", _POS_OR_KW, False),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_qmm_t_nax",
            [
                ("qa", _POS_OR_KW, _EMPTY),
                ("sa", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("out_dtype_mode", _KW_ONLY, -1),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_qmv",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("hadamard", _POS_OR_KW, False),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_dequant",
            [
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_rmsnorm_fwht_128",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("eps", _POS_OR_KW, 1e-6),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_rmsnorm_a8_stage_a",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("eps", _POS_OR_KW, 1e-6),
                ("hadamard", _POS_OR_KW, True),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_gather_qmv",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("rhs_indices", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("hadamard", _POS_OR_KW, False),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_moe_tile_scan",
            [
                ("sorted_experts", _POS_OR_KW, _EMPTY),
                ("num_experts", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "sym_gather_qmm_nax",
            [
                ("qa", _POS_OR_KW, _EMPTY),
                ("sa", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("tile_meta", _POS_OR_KW, _EMPTY),
                ("tile_count", _POS_OR_KW, _EMPTY),
                ("row_order", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("routes_per_x", _POS_OR_KW, 1),
                ("use_order", _POS_OR_KW, False),
                ("order_mode", _KW_ONLY, None),
                ("out_dtype_mode", _KW_ONLY, -1),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "oq_a8_decode_weights",
            [
                ("weight", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("group_count", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "q8_head_flat_qmm",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "mxfp4_gather_qmm_blocks",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("block_meta", _POS_OR_KW, _EMPTY),
                ("block_count", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "mxfp4_gather_qmm_pair_blocks",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight0", _POS_OR_KW, _EMPTY),
                ("scales0", _POS_OR_KW, _EMPTY),
                ("weight1", _POS_OR_KW, _EMPTY),
                ("scales1", _POS_OR_KW, _EMPTY),
                ("block_meta", _POS_OR_KW, _EMPTY),
                ("block_count", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "mxfp4_gather_qmm_pair_concat_blocks",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight0", _POS_OR_KW, _EMPTY),
                ("scales0", _POS_OR_KW, _EMPTY),
                ("weight1", _POS_OR_KW, _EMPTY),
                ("scales1", _POS_OR_KW, _EMPTY),
                ("block_meta", _POS_OR_KW, _EMPTY),
                ("block_count", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "affine_gather_qmm_blocks",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("biases", _POS_OR_KW, _EMPTY),
                ("block_meta", _POS_OR_KW, _EMPTY),
                ("block_count", _POS_OR_KW, _EMPTY),
                ("group_size", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "nvfp4_gather_qmm_rhs",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight", _POS_OR_KW, _EMPTY),
                ("scales", _POS_OR_KW, _EMPTY),
                ("indices", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "affine_gather_qmm_pair_concat_blocks",
            [
                ("x", _POS_OR_KW, _EMPTY),
                ("weight0", _POS_OR_KW, _EMPTY),
                ("scales0", _POS_OR_KW, _EMPTY),
                ("biases0", _POS_OR_KW, _EMPTY),
                ("weight1", _POS_OR_KW, _EMPTY),
                ("scales1", _POS_OR_KW, _EMPTY),
                ("biases1", _POS_OR_KW, _EMPTY),
                ("block_meta", _POS_OR_KW, _EMPTY),
                ("block_count", _POS_OR_KW, _EMPTY),
                ("group_size", _POS_OR_KW, _EMPTY),
                ("bits", _POS_OR_KW, _EMPTY),
                ("variant", _POS_OR_KW, 0),
                ("stream", _KW_ONLY, None),
            ],
        ),
        (
            "mxfp8_qmv_pair",
            [
                ("input", _POS_OR_KW, _EMPTY),
                ("weight_a", _POS_OR_KW, _EMPTY),
                ("scales_a", _POS_OR_KW, _EMPTY),
                ("weight_b", _POS_OR_KW, _EMPTY),
                ("scales_b", _POS_OR_KW, _EMPTY),
                ("stream", _KW_ONLY, None),
            ],
        ),
    ],
)
def test_fast_wrapper_signatures(
    fn_name: str, expected_params: list[tuple[str, Any, Any]]
) -> None:
    assert _sig_spec(getattr(fast, fn_name)) == expected_params


@pytest.mark.parametrize("has_cpu_shared", [False, True])
def test_ane_cpu_fp16_affine_qmm_t_cpu_shared_gate(
    monkeypatch: pytest.MonkeyPatch, has_cpu_shared: bool
) -> None:
    calls, rec = _make_recorder("res")
    attrs: dict[str, Any] = {"cpu_fp16_affine_qmm_t": rec}
    if has_cpu_shared:
        attrs["cpu_shared_resource_available"] = lambda: True
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace(**attrs))

    out = ane.cpu_fp16_affine_qmm_t("x", "cw", "gw", "gs", "gb", 4, 9, 64, 6, True)
    assert out == "res"
    expected_args: tuple[Any, ...] = ("x", "cw", "gw", "gs", "gb", 4, 9, 64, 6)
    if has_cpu_shared:
        expected_args = (*expected_args, True)
    assert calls == [(expected_args, {})]


@pytest.mark.parametrize("has_cpu_shared", [False, True])
@pytest.mark.parametrize("up_suffix", [None, ("uw", "us", "ub")])
def test_ane_dual_cpu_fp16_q4_swiglu_t_cpu_shared_and_up_suffix(
    monkeypatch: pytest.MonkeyPatch,
    has_cpu_shared: bool,
    up_suffix: tuple[str, str, str] | None,
) -> None:
    calls, rec = _make_recorder("res")
    attrs: dict[str, Any] = {"ane_dual_cpu_fp16_q4_swiglu_t": rec}
    if has_cpu_shared:
        attrs["cpu_shared_resource_available"] = lambda: True
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace(**attrs))

    out = ane.ane_dual_cpu_fp16_q4_swiglu_t(
        "x", "cw", "gw", "gs", "gb", "m0", "m1", 9, 64, 4, True, up_suffix=up_suffix
    )
    assert out == "res"
    expected_args: tuple[Any, ...] = ("x", "cw", "gw", "gs", "gb", "m0", "m1", 9, 64, 4)
    if has_cpu_shared:
        expected_args = (*expected_args, True)
    expected_kwargs = (
        {}
        if up_suffix is None
        else {"up_weight": "uw", "up_scales": "us", "up_biases": "ub"}
    )
    assert calls == [(expected_args, expected_kwargs)]


@pytest.mark.parametrize(
    ("fn_name", "call_args", "expected_pos", "err_msg"),
    [
        (
            "ane_cpu_fp16_q4_swiglu_t",
            ("x", "cw", "gw", "gs", "gb", "m", 9, 64, 4, True),
            ("x", "cw", "gw", "gs", "gb", "m", 9, 64, 4, True),
            "Single-ANE/CPU/GPU fp16 q4 SwiGLU is unavailable",
        ),
        (
            "ane_cpu_fp16_swiglu_t",
            ("x", "cw", "gw", "gs", "gb", "m", 4, 9, 64, 4, True),
            ("x", "cw", "gw", "gs", "gb", "m", 4, 9, 64, 4, True),
            "Single-ANE/CPU/GPU fp16 SwiGLU is unavailable",
        ),
        (
            "ane_dual_cpu_fp16_swiglu_t",
            ("x", "cw", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 4, True),
            ("x", "cw", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 4, True),
            "ANE/CPU/GPU fp16 hybrid SwiGLU is unavailable",
        ),
        (
            "ane_q4_swiglu_t",
            ("x", "gw", "gs", "gb", "m", 9, 64),
            ("x", "gw", "gs", "gb", "m", 9, 64),
            "ANE hybrid q4 SwiGLU native kernel is unavailable",
        ),
        (
            "ane_affine_swiglu_t",
            ("x", "gw", "gs", "gb", "m", 4, 9, 64),
            ("x", "gw", "gs", "gb", "m", 4, 9, 64),
            "ANE hybrid affine SwiGLU native kernel is unavailable",
        ),
        (
            "ane_dual_q4_swiglu_t",
            ("x", "gw", "gs", "gb", "m0", "m1", 9, 64),
            ("x", "gw", "gs", "gb", "m0", "m1", 9, 64),
            "Dual ANE hybrid q4 SwiGLU native kernel is unavailable",
        ),
        (
            "ane_dual_affine_swiglu_t",
            ("x", "gw", "gs", "gb", "m0", "m1", 4, 9, 64),
            ("x", "gw", "gs", "gb", "m0", "m1", 4, 9, 64),
            "Dual ANE hybrid affine SwiGLU native kernel is unavailable",
        ),
    ],
)
def test_ane_swiglu_wrappers_dispatch_and_error(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    call_args: tuple[Any, ...],
    expected_pos: tuple[Any, ...],
    err_msg: str,
) -> None:
    fn = getattr(ane, fn_name)
    calls, rec = _make_recorder("swiglu_out")
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace(**{fn_name: rec}))

    assert fn(*call_args) == "swiglu_out"
    assert fn(*call_args, up_suffix=("uw", "us", "ub")) == "swiglu_out"
    assert calls == [
        (expected_pos, {}),
        (expected_pos, {"up_weight": "uw", "up_scales": "us", "up_biases": "ub"}),
    ]

    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=err_msg):
        fn(*call_args)


@pytest.mark.parametrize(
    ("fn_name", "call_args", "call_kwargs", "expected_pos", "err_msg"),
    [
        (
            "ane_cpu_fp16_affine_qmm_t",
            ("x", "cw", "gw", "gs", "gb", "m", 4, 9, 64, 2, 4, True),
            {},
            ("x", "cw", "gw", "gs", "gb", "m", 4, 9, 64, 2, 4, True),
            "Single-ANE/CPU/GPU fp16 affine qmm is unavailable",
        ),
        (
            "ane_dual_cpu_fp16_affine_qmm_t",
            ("x", "cw", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 2, 4, True),
            {},
            ("x", "cw", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 2, 4, True),
            "ANE/CPU/GPU fp16 hybrid affine qmm is unavailable",
        ),
        (
            "ane_affine_qmm_t",
            ("x", "gw", "gs", "gb", "m", 4, 9, 64, 2),
            {},
            ("x", "gw", "gs", "gb", "m", 4, 9, 64, 2),
            "ANE hybrid affine qmm native kernel is unavailable",
        ),
        (
            "ane_compile_swiglu_down_bank",
            (["g"], ["u"], ["d"], 32, 1),
            {},
            (["g"], ["u"], ["d"], 32, 1),
            "Private ANE SwiGLU/down bank compiler is unavailable",
        ),
        (
            "ane_q4_affine_qmm_t",
            ("x", "gw", "gs", "gb", "m", 9, 64),
            {},
            ("x", "gw", "gs", "gb", "m", 9, 64),
            "ANE hybrid q4 qmm native kernel is unavailable",
        ),
        (
            "ane_dual_affine_qmm_t",
            ("x", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 2),
            {},
            ("x", "gw", "gs", "gb", "m0", "m1", 4, 9, 64, 2),
            "Dual ANE hybrid affine qmm native kernel is unavailable",
        ),
        (
            "ane_dual_q4_swiglu_down_t",
            ("x", "guw", "gus", "gub", "dw", "ds", "db", "m0", "m1", 9, 64),
            {},
            ("x", "guw", "gus", "gub", "dw", "ds", "db", "m0", "m1", 9, 64),
            "Dual-ANE hybrid SwiGLU/down native kernel is unavailable",
        ),
        (
            "ane_dual_cpu_fp16_q4_swiglu_down_t",
            (
                "x",
                "cgu",
                "cd",
                "guw",
                "gus",
                "gub",
                "dw",
                "ds",
                "db",
                "m0",
                "m1",
                9,
                64,
                4,
                True,
            ),
            {},
            (
                "x",
                "cgu",
                "cd",
                "guw",
                "gus",
                "gub",
                "dw",
                "ds",
                "db",
                "m0",
                "m1",
                9,
                64,
                4,
                True,
            ),
            "Dual-ANE/CPU fused SwiGLU/down native kernel is unavailable",
        ),
        (
            "ane_dual_only_t",
            ("x", "m0", "m1"),
            {"fuse_swiglu": True, "profile_category": 3},
            ("x", "m0", "m1", True, 3),
            "Dual ANE-only native kernel is unavailable",
        ),
        (
            "ane_dual_launch",
            ("x", "m0", "m1"),
            {"slot": 2, "profile_category": 4},
            ("x", "m0", "m1", 2, 4),
            "Dual ANE async launch native kernel is unavailable",
        ),
        (
            "ane_dual_consume",
            ("tok", "m0", "m1"),
            {
                "slot": 1,
                "fuse_swiglu": True,
                "profile_category": 5,
                "gpu_suffix": "sfx",
                "output_dtype": mx.float16,
            },
            ("tok", "m0", "m1", 1, True, 5, "sfx", mx.float16),
            "Dual ANE async consume native kernel is unavailable",
        ),
    ],
)
def test_ane_direct_wrappers_dispatch_and_error(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    expected_pos: tuple[Any, ...],
    err_msg: str,
) -> None:
    fn = getattr(ane, fn_name)
    calls, rec = _make_recorder("ext_out")
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace(**{fn_name: rec}))

    assert fn(*call_args, **call_kwargs) == "ext_out"
    assert calls == [(expected_pos, {})]

    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=err_msg):
        fn(*call_args, **call_kwargs)


@pytest.mark.parametrize(
    ("fn_name", "probe_name", "symbol_name", "call_args", "err_msg"),
    [
        (
            "ane_compile_linear_bank",
            "ane_bank_compiler_available",
            "ane_compile_linear_bank",
            (["w"], 64, 1),
            "Private ANE procedure-bank compiler is unavailable",
        ),
        (
            "ane_linear_bank_builder",
            "ane_available",
            "AneLinearBankBuilder",
            (64,),
            "Private ANE procedure-bank builder is unavailable",
        ),
        (
            "ane_fused_bank_builder",
            "ane_available",
            "AneFusedBankBuilder",
            (64,),
            "Private ANE procedure-bank builder is unavailable",
        ),
        (
            "ane_compile_fp16_linear",
            "ane_available",
            "ane_compile_fp16_linear",
            ("w", 64),
            "Private ANE fp16 runtime is unavailable",
        ),
        (
            "ane_compile_swiglu_down",
            "ane_swiglu_down_available",
            "ane_compile_swiglu_down",
            ("gw", "uw", "dw", 64, 1),
            "Private ANE SwiGLU/down runtime is unavailable",
        ),
        (
            "ane_q4_swiglu_down_t",
            "ane_swiglu_down_available",
            "ane_q4_swiglu_down_t",
            ("x", "guw", "gus", "gub", "dw", "ds", "db", "m", 9, 64),
            "ANE hybrid SwiGLU/down native kernel is unavailable",
        ),
    ],
)
def test_ane_checked_wrappers_probe_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    probe_name: str,
    symbol_name: str,
    call_args: tuple[Any, ...],
    err_msg: str,
) -> None:
    fn = getattr(ane, fn_name)
    calls, rec = _make_recorder("checked_out")
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace(**{symbol_name: rec}))

    # Probe False short-circuits before calling _ext
    monkeypatch.setattr(ane, probe_name, lambda: False)
    with pytest.raises(RuntimeError, match=err_msg):
        fn(*call_args)
    assert calls == []

    # Probe True dispatches to _ext
    monkeypatch.setattr(ane, probe_name, lambda: True)
    assert fn(*call_args) == "checked_out"
    assert calls == [(call_args, {})]

    # Probe True with missing symbol still raises the same message
    monkeypatch.setattr(ane, "_ext", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=err_msg):
        fn(*call_args)


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_fast_affine_qmm_wrappers_dispatch(
    monkeypatch: pytest.MonkeyPatch, bits: int
) -> None:
    calls, rec = _make_recorder("qmm_out")
    sym = f"affine_q{bits}_qmm_t"
    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace(**{sym: rec}))
    monkeypatch.setattr(fast, "_stock_nax_qmm_matches", lambda _x, _w: False)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", False)
    monkeypatch.setattr(fast, "_EXT_HAS_QMM_GROUP_SIZE", True)

    fn = getattr(fast, sym)
    assert fn("x", "w", "s", "b", 7, 128, stream="s0") == "qmm_out"
    assert calls == [(("x", "w", "s", "b", 7), {"group_size": 128, "stream": "s0"})]


def test_fast_oq_a8_stage_a_wrappers_pass_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, rec = _make_recorder(("qa", "sa", "ra"))
    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace(oq_a8_quantize=rec))

    assert fast.oq_a8_stage_a_v8("x", 1, stream="s1") == ("qa", "sa", "ra")
    assert fast.oq_a8_stage_a_natural("x", 2, stream=mx.cpu) == ("qa", "sa", "ra")
    assert calls == [
        (("x", 1, 2), {"stream": "s1"}),
        (("x", 2, 1), {"stream": None}),
    ]


@pytest.mark.parametrize(
    ("fn_name", "call_args", "call_kwargs", "ret_val", "expected_pos", "expected_kw"),
    [
        ("sym_fwht_128", ("x",), {"stream": "s"}, "out", ("x",), {"stream": "s"}),
        (
            "sym_a8_stage_a",
            ("x", True),
            {"stream": "s"},
            ("qa", "sa"),
            ("x", True),
            {"stream": "s"},
        ),
        (
            "sym_qmm_t_nax",
            ("qa", "sa", "w", "sc", 4),
            {"out_dtype_mode": 2, "stream": "s"},
            "out",
            ("qa", "sa", "w", "sc", 4),
            {"out_dtype_mode": 2, "stream": "s"},
        ),
        (
            "sym_qmv",
            ("x", "w", "sc", 6, True),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", 6, True),
            {"stream": "s"},
        ),
        (
            "sym_dequant",
            ("w", "sc", 4),
            {"stream": "s"},
            "out",
            ("w", "sc", 4),
            {"stream": "s"},
        ),
        (
            "sym_rmsnorm_fwht_128",
            ("x", "w", 1e-5),
            {"stream": "s"},
            ("rot", "plain"),
            ("x", "w", 1e-5),
            {"stream": "s"},
        ),
        (
            "sym_rmsnorm_a8_stage_a",
            ("x", "w", 1e-5, False),
            {"stream": "s"},
            ("plain", "qa", "sa"),
            ("x", "w", 1e-5, False),
            {"stream": "s"},
        ),
        (
            "sym_gather_qmv",
            ("x", "w", "sc", "idx", 4, True),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", "idx", 4, True),
            {"stream": "s"},
        ),
        (
            "sym_moe_tile_scan",
            ("exp", 8),
            {"stream": "s"},
            ("meta", "cnt"),
            ("exp", 8),
            {"stream": "s"},
        ),
        (
            "sym_gather_qmm_nax",
            ("qa", "sa", "w", "sc", "meta", "cnt", "ord", 4, 2, True),
            {"out_dtype_mode": 1, "stream": "s"},
            "out",
            ("qa", "sa", "w", "sc", "meta", "cnt", "ord", 4, 2, 1),
            {"out_dtype_mode": 1, "stream": "s"},
        ),
        (
            "sym_gather_qmm_nax",
            ("qa", "sa", "w", "sc", "meta", "cnt", "ord", 4, 2, False),
            {"order_mode": 3, "out_dtype_mode": 0, "stream": mx.cpu},
            "out",
            ("qa", "sa", "w", "sc", "meta", "cnt", "ord", 4, 2, 3),
            {"out_dtype_mode": 0, "stream": None},
        ),
    ],
)
def test_fast_sym_wrappers_dispatch_and_error(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    ret_val: Any,
    expected_pos: tuple[Any, ...],
    expected_kw: dict[str, Any],
) -> None:
    fn = getattr(fast, fn_name)
    calls, rec = _make_recorder(ret_val)
    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace(**{fn_name: rec}))

    assert fn(*call_args, **call_kwargs) == ret_val
    assert calls == [(expected_pos, expected_kw)]

    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=f"{fn_name} native kernel is unavailable"):
        fn(*call_args, **call_kwargs)


@pytest.mark.parametrize(
    ("fn_name", "call_args", "call_kwargs", "ret_val", "expected_pos", "expected_kw"),
    [
        (
            "moe_weighted_sum",
            ("xs", "inv", "sc"),
            {"stream": "s"},
            "out",
            ("xs", "inv", "sc"),
            {"stream": "s"},
        ),
        (
            "oq_a8_quantize",
            ("x", 1),
            {"stream": "s"},
            ("qa", "sa", "ra"),
            ("x", 1),
            {"stream": "s"},
        ),
        (
            "oq_a8_qmm_t",
            ("qa", "sa", "ra", "w", "sc", "bi", 4, 1, 801),
            {"packed": True, "stream": "s"},
            "out",
            ("qa", "sa", "ra", "w", "sc", "bi", 4, 1, 801),
            {"packed": True, "stream": "s"},
        ),
        (
            "oq_a8_decode_weights",
            ("w", 4, 8),
            {"stream": "s"},
            "out",
            ("w", 4, 8),
            {"stream": "s"},
        ),
        (
            "q8_head_flat_qmm",
            ("x", "w", "sc", "bi"),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", "bi"),
            {"stream": "s"},
        ),
        (
            "mxfp4_gather_qmm_blocks",
            ("x", "w", "sc", "bm", "bc", 1),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", "bm", "bc", 1),
            {"stream": "s"},
        ),
        (
            "mxfp4_gather_qmm_pair_blocks",
            ("x", "w0", "s0", "w1", "s1", "bm", "bc", 1),
            {"stream": "s"},
            "out",
            ("x", "w0", "s0", "w1", "s1", "bm", "bc", 1),
            {"stream": "s"},
        ),
        (
            "mxfp4_gather_qmm_pair_concat_blocks",
            ("x", "w0", "s0", "w1", "s1", "bm", "bc", 1),
            {"stream": "s"},
            "out",
            ("x", "w0", "s0", "w1", "s1", "bm", "bc", 1),
            {"stream": "s"},
        ),
        (
            "affine_gather_qmm_blocks",
            ("x", "w", "sc", "bi", "bm", "bc", 64, 4, 1),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", "bi", "bm", "bc", 64, 4, 1),
            {"stream": "s"},
        ),
        (
            "nvfp4_gather_qmm_rhs",
            ("x", "w", "sc", "idx"),
            {"stream": "s"},
            "out",
            ("x", "w", "sc", "idx"),
            {"stream": "s"},
        ),
        (
            "affine_gather_qmm_pair_concat_blocks",
            ("x", "w0", "s0", "b0", "w1", "s1", "b1", "bm", "bc", 64, 4, 1),
            {"stream": "s"},
            "out",
            ("x", "w0", "s0", "b0", "w1", "s1", "b1", "bm", "bc", 64, 4, 1),
            {"stream": "s"},
        ),
        (
            "mxfp8_qmv_pair",
            ("inp", "wa", "sa", "wb", "sb"),
            {"stream": mx.cpu},
            "out",
            ("inp", "wa", "sa", "wb", "sb"),
            {"stream": None},
        ),
    ],
)
def test_fast_stream_wrappers_dispatch_and_error(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    ret_val: Any,
    expected_pos: tuple[Any, ...],
    expected_kw: dict[str, Any],
) -> None:
    fn = getattr(fast, fn_name)
    calls, rec = _make_recorder(ret_val)
    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace(**{fn_name: rec}))

    assert fn(*call_args, **call_kwargs) == ret_val
    assert calls == [(expected_pos, expected_kw)]

    monkeypatch.setattr(fast, "_ext", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=f"{fn_name} native kernel is unavailable"):
        fn(*call_args, **call_kwargs)
