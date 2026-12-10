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

// Symmetric M5 NAX prefill GEMM: (Qa, Sa) x packed W{2,3,4,14,6,8} -> Y.
// N must be a multiple of 64; K must be a multiple of 128.
// out_dtype_mode: -1=match scales.dtype, 0=float16, 1=bfloat16.
mx::array sym_qmm_t_nax(
    const mx::array& qa,
    const mx::array& sa,
    const mx::array& weight,
    const mx::array& scales,
    int bits,
    int out_dtype_mode = -1,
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

// Fused RMSNorm + optional FWHT-128 + GS=128 INT8 Stage A:
// returns {plain [..., K], Qa int8 [..., K], Sa float32 [K/128, M]}.
std::vector<mx::array> sym_rmsnorm_a8_stage_a(
    const mx::array& x,
    const mx::array& weight,
    float eps = 1e-6f,
    bool hadamard = true,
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

// Build 32-route NAX tile schedule from sorted non-decreasing expert IDs.
// Returns {tile_meta [max_tiles, 4] uint32, tile_count [1] uint32}.
std::vector<mx::array> sym_moe_tile_scan(
    const mx::array& sorted_experts,
    int num_experts,
    mx::StreamOrDevice s = {});

// Sorted-RHS M5 NAX INT8xINT8->INT32 gathered GEMM for routed MoE experts.
// order_mode: 0=contig-in/contig-out, 1=gather-in/scatter-out,
// 2=gather-in/contig-out (SwitchGLU up/gate), 3=contig-in/scatter-out (down).
mx::array sym_gather_qmm_nax(
    const mx::array& qa,
    const mx::array& sa,
    const mx::array& weight,
    const mx::array& scales,
    const mx::array& tile_meta,
    const mx::array& tile_count,
    const mx::array& row_order,
    int bits,
    int routes_per_x = 1,
    int order_mode = 0,
    int out_dtype_mode = -1,
    mx::StreamOrDevice s = {});

} // namespace omlx::quant_matmul
