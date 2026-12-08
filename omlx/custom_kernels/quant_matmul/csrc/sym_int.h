#pragma once

#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace omlx::quant_matmul {

// GoMLX Symmetric Block-Integer (W8S / W6S / W4S, GS=128, zero-point=0)
// with optional fused block-Hadamard (FWHT-128) for Apple M5 NAX.

// Orthonormal 128-point Fast Walsh-Hadamard Transform along the last axis.
mx::array sym_fwht_128(const mx::array& x, mx::StreamOrDevice s = {});

// Fused GS=128 Stage A. Returns {Qa int8 [..., K], Sa float32 [K/128, M]}.
// When hadamard is true, applies orthonormal FWHT-128 in registers before
// symmetric INT8 quantization.
std::vector<mx::array> sym_a8_stage_a(
    const mx::array& x,
    bool hadamard = false,
    mx::StreamOrDevice s = {});

// Symmetric M5 NAX prefill GEMM: (Qa, Sa) x packed W{4,6,8}S -> Y.
// N must be a multiple of 64; K must be a multiple of 128.
mx::array sym_qmm_t_nax(
    const mx::array& qa,
    const mx::array& sa,
    const mx::array& weight,
    const mx::array& scales,
    int bits,
    mx::StreamOrDevice s = {});

// Symmetric A16 decode GEMV / small-M matmul: X x packed W{4,6,8}S -> Y.
// Works for any N >= 1 and K % 128 == 0 without activation quantization.
// When hadamard is true, fuses orthonormal FWHT-128 in registers.
mx::array sym_qmv(
    const mx::array& x,
    const mx::array& weight,
    const mx::array& scales,
    int bits,
    bool hadamard = false,
    mx::StreamOrDevice s = {});

// Reference dequantization of packed W{4,6,8}S weights to scales.dtype [N, K].
mx::array sym_dequant(
    const mx::array& weight,
    const mx::array& scales,
    int bits,
    mx::StreamOrDevice s = {});

// Fused RMSNorm + FWHT-128: returns {rot [..., K], plain [..., K]}.
std::vector<mx::array> sym_rmsnorm_fwht_128(
    const mx::array& x,
    const mx::array& weight,
    float eps = 1e-6f,
    mx::StreamOrDevice s = {});

// Gathered symmetric A16 GEMV for routed MoE experts (SymSwitchLinear).
mx::array sym_gather_qmv(
    const mx::array& x,
    const mx::array& weight,
    const mx::array& scales,
    const mx::array& rhs_indices,
    int bits,
    bool hadamard = false,
    mx::StreamOrDevice s = {});

} // namespace omlx::quant_matmul
