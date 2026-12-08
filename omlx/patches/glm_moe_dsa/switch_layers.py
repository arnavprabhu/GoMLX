# Copyright © 2023-2024 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear as _BaseQuantizedSwitchLinear,
    SwitchLinear as _BaseSwitchLinear,
    SwitchMLP as _BaseSwitchMLP,
    SwiGLU as _BaseSwiGLU,
    _scatter_unsort,
)
from omlx.patches.m5_gather_qmm import fused_gate_up_activation
from .kernels import fast as glm_fast


def _inverse_permutation(order, inverse_scatter=False):
    if inverse_scatter:
        return mx.put_along_axis(
            mx.zeros_like(order),
            order,
            mx.arange(order.size, dtype=order.dtype),
            axis=0,
        )
    return mx.argsort(order)


def _sort_rows(x, indices, inverse_scatter=False):
    """``_gather_sort`` without the gather: the token rows, the sorted row ->
    token row map, the sorted indices and the inverse order."""
    *_, M = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = _inverse_permutation(order, inverse_scatter)
    lhs_indices = order // M
    x = x.flatten(0, -3)
    return x, lhs_indices, indices[order], inv_order


def _gather_sort(x, indices, inverse_scatter=False):
    x, lhs_indices, indices, inv_order = _sort_rows(x, indices, inverse_scatter)
    return x[lhs_indices], indices, inv_order


class QuantizedSwitchLinear(_BaseQuantizedSwitchLinear):
    pass


class SwitchLinear(_BaseSwitchLinear):
    pass


class SwiGLU(_BaseSwiGLU):
    pass


class SwitchMLP(_BaseSwitchMLP):
    pass


class SwitchGLU(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation=SwiGLU(),
        bias: bool = False,
        fused_gate_up: bool = False,
        inverse_scatter: bool = False,
    ):
        super().__init__()

        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = activation
        self.inverse_scatter = inverse_scatter
        if fused_gate_up:
            self.gate_up_proj = SwitchLinear(
                input_dims, hidden_dims * 2, num_experts, bias=bias
            )
            del self.gate_proj
            del self.up_proj

    def __call__(
        self,
        x,
        indices,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
    ) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))

        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        token_rows = None
        if do_sort:
            x_tok, row_map, idx, inv_order = _sort_rows(
                x, indices, inverse_scatter=self.inverse_scatter
            )
            x = x_tok[row_map]
            token_rows = (x_tok, row_map)
        if self.training:
            idx = mx.stop_gradient(idx)
        if hasattr(self, "gate_up_proj"):
            x_act = None
            if do_sort and not self.training:
                x_act = fused_gate_up_activation(
                    self.gate_up_proj, x, idx, self.activation, token_rows=token_rows
                )
            if x_act is None:
                x_gate_up = self.gate_up_proj(x, idx, sorted_indices=do_sort)
                x_gate, x_up = mx.split(x_gate_up, 2, axis=-1)
                x_act = self.activation(x_up, x_gate)
            x = self.down_proj(x_act, idx, sorted_indices=do_sort)
        else:
            x_up = self.up_proj(x, idx, sorted_indices=do_sort)
            x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
            x = self.down_proj(
                self.activation(x_up, x_gate), idx, sorted_indices=do_sort
            )

        if (
            weighted_sum
            and scores is not None
            and do_sort
            and scores.shape[-1] in (6, 8)
            and hasattr(glm_fast, "moe_weighted_sum")
        ):
            try:
                return glm_fast.moe_weighted_sum(x, inv_order, scores)
            except ValueError:
                pass

        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)

        return x.squeeze(-2)
