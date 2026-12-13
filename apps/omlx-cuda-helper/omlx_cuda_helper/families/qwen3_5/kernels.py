# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels for Qwen3.5 prefill.

A block takes a kernel only after ``enable_kernels`` matched it with the
block's plain-ops reference.
"""

from __future__ import annotations

import logging

import mlx.core as mx

from .._kernel_base import arrays_close, cuda_available, run_depthwise_conv_kernel

logger = logging.getLogger(__name__)


def available() -> bool:
    return cuda_available()


def attention_matches(got: mx.array, want: mx.array) -> bool:
    """Whether fused attention agrees with the plain-ops reference."""
    return arrays_close(
        got,
        want,
        "Fused attention",
        logger,
        max_differ_fraction=None,
        f32_limit=1e-2,
        low_prec_limit=1e-2,
    )


def causal_conv(x: mx.array, taps: mx.array) -> mx.array:
    """``layers.causal_conv`` in one launch, with the same float32 rounding."""
    return run_depthwise_conv_kernel("qwen35", x, taps, dilation=1)
