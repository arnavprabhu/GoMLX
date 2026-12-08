# Copyright © 2026 Apple Inc.

import mlx.core as mx
from mlx_vlm.models.deepseek_v4 import hyper_connection as _up
from mlx_vlm.models.deepseek_v4.hyper_connection import (
    _hc_expand_op,
    _hc_kernel,
    _hc_ops,
)

from omlx.patches.deepseek_v4.decode_consistency import matmul as decode_matmul


class HyperConnection(_up.HyperConnection):
    def __call__(self, x: mx.array):
        B, L, H, D = x.shape
        y = x.astype(mx.float32)
        z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
        mixes = decode_matmul(z, self.fn.T)
        use_ops = (
            self.hc_mult != 4
            or D % 4
            or self.training
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        )
        hc_func = _hc_ops if use_ops else _hc_kernel
        return hc_func(
            x,
            y,
            mixes,
            self.scale,
            self.base,
            self.hc_mult,
            self.sinkhorn_iters,
            self.hc_eps,
        )


def hc_expand(x, residual, post, comb):
    return _hc_expand_op(x, residual, post, comb)


class HyperHead(_up.HyperHead):
    def __call__(self, x: mx.array):
        y = x.astype(mx.float32)
        z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
        mixes = decode_matmul(z, self.fn.T)
        pre = mx.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (pre[..., None] * y).sum(axis=2).astype(x.dtype)
