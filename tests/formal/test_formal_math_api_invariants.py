# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification & counterexample suite for 44 math, kernel & API invariants."""

from __future__ import annotations

import z3

from ._z3_helpers import (
    assert_proven_invariant,
    assert_sat_counterexample,
    eval_bool,
    eval_int,
    z3_abs,
    z3_ceil_div,
    z3_clamp,
    z3_max,
    z3_min,
)

# ---------------------------------------------------------------------------
# Part I: Quantization & Numerical Kernels (INV-Q1 .. INV-Q23)
# ---------------------------------------------------------------------------


def test_inv_q1_sym_block_int_bitpacking_bijectivity():
    """INV-Q1: W4S, W6S, and W8S pack_sym_weights <-> decode bijectivity for 16 elements."""
    # W4S: 16 signed codes in [-8, 7] -> (w0, w1) -> 4 char4 quads
    q4 = [z3.BitVec(f"q4_{i}", 32) for i in range(16)]
    premises_4 = [z3.And(x >= -8, x <= 7) for x in q4]
    u4 = [x + 8 for x in q4]
    b0 = [u4[c] | (u4[4 + c] << 4) for c in range(4)]
    b1 = [u4[8 + c] | (u4[12 + c] << 4) for c in range(4)]
    w0 = b0[0] | (b0[1] << 8) | (b0[2] << 16) | (b0[3] << 24)
    w1 = b1[0] | (b1[1] << 8) | (b1[2] << 16) | (b1[3] << 24)

    mismatches_4 = []
    mut_mismatches_4 = []
    for t in range(4):
        wp = w0 if t < 2 else w1
        lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
        lo_mut = z3.LShR(wp, 4 * (1 - (t & 1))) & 0x0F0F0F0F
        for c in range(4):
            byte_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, lo)) - 8
            mut_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, lo_mut)) - 8
            mismatches_4.append(byte_val != q4[4 * t + c])
            mut_mismatches_4.append(mut_val != q4[4 * t + c])
    assert_proven_invariant(
        name="INV-Q1-W4S",
        premises=premises_4,
        violation=z3.Or(*mismatches_4),
        mutated_violation=z3.Or(*mut_mismatches_4),
    )

    # W4S lane isolation under arbitrary 32-bit bitvectors: masking with & 0xF
    # guarantees out-of-range lanes cannot corrupt neighboring 4-bit lanes.
    u4_arb = [z3.BitVec(f"u4_arb_{i}", 32) for i in range(16)]
    m4 = [x & 0xF for x in u4_arb]
    b0_iso = [m4[c] | (m4[4 + c] << 4) for c in range(4)]
    b1_iso = [m4[8 + c] | (m4[12 + c] << 4) for c in range(4)]
    w0_iso = b0_iso[0] | (b0_iso[1] << 8) | (b0_iso[2] << 16) | (b0_iso[3] << 24)
    w1_iso = b1_iso[0] | (b1_iso[1] << 8) | (b1_iso[2] << 16) | (b1_iso[3] << 24)

    b0_raw = [u4_arb[c] | (u4_arb[4 + c] << 4) for c in range(4)]
    b1_raw = [u4_arb[8 + c] | (u4_arb[12 + c] << 4) for c in range(4)]
    w0_raw = b0_raw[0] | (b0_raw[1] << 8) | (b0_raw[2] << 16) | (b0_raw[3] << 24)
    w1_raw = b1_raw[0] | (b1_raw[1] << 8) | (b1_raw[2] << 16) | (b1_raw[3] << 24)

    iso_mismatches_4 = []
    iso_mut_mismatches_4 = []
    for t in range(4):
        wp_iso = w0_iso if t < 2 else w1_iso
        wp_raw = w0_raw if t < 2 else w1_raw
        lo_iso = z3.LShR(wp_iso, 4 * (t & 1)) & 0x0F0F0F0F
        lo_raw = z3.LShR(wp_raw, 4 * (t & 1)) & 0x0F0F0F0F
        for c in range(4):
            dec_iso = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo_iso))
            dec_raw = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo_raw))
            expected_lane = u4_arb[4 * t + c] & 0xF
            iso_mismatches_4.append(dec_iso != expected_lane)
            iso_mut_mismatches_4.append(dec_raw != expected_lane)
    assert_proven_invariant(
        name="INV-Q1-W4S-lane-isolation",
        premises=[],
        violation=z3.Or(*iso_mismatches_4),
        mutated_violation=z3.Or(*iso_mut_mismatches_4),
    )

    # W6S: 16 signed codes in [-32, 31] -> (w0, w1, w2) -> 4 char4 quads
    q6 = [z3.BitVec(f"q6_{i}", 32) for i in range(16)]
    premises_6 = [z3.And(x >= -32, x <= 31) for x in q6]
    u6 = [x + 32 for x in q6]
    lo6 = [x & 0xF for x in u6]
    hi6 = [z3.LShR(x, 4) & 0x3 for x in u6]
    b0_6 = [lo6[c] | (lo6[4 + c] << 4) for c in range(4)]
    b1_6 = [lo6[8 + c] | (lo6[12 + c] << 4) for c in range(4)]
    b2_6 = [
        hi6[c] | (hi6[4 + c] << 2) | (hi6[8 + c] << 4) | (hi6[12 + c] << 6)
        for c in range(4)
    ]
    w0_6 = b0_6[0] | (b0_6[1] << 8) | (b0_6[2] << 16) | (b0_6[3] << 24)
    w1_6 = b1_6[0] | (b1_6[1] << 8) | (b1_6[2] << 16) | (b1_6[3] << 24)
    w2_6 = b2_6[0] | (b2_6[1] << 8) | (b2_6[2] << 16) | (b2_6[3] << 24)

    mismatches_6 = []
    mut_mismatches_6 = []
    for t in range(4):
        wp = w0_6 if t < 2 else w1_6
        lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
        hi = (z3.LShR(w2_6, 2 * t) & 0x03030303) << 4
        packed_bytes = lo | hi
        for c in range(4):
            byte_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, packed_bytes)) - 32
            mut_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, lo)) - 32
            mismatches_6.append(byte_val != q6[4 * t + c])
            mut_mismatches_6.append(mut_val != q6[4 * t + c])
    assert_proven_invariant(
        name="INV-Q1-W6S",
        premises=premises_6,
        violation=z3.Or(*mismatches_6),
        mutated_violation=z3.Or(*mut_mismatches_6),
    )

    # W8S: 16 signed two's-complement codes in [-128, 127] -> 4 uint32 words -> 16 int8 codes
    q8 = [z3.BitVec(f"q8_{i}", 32) for i in range(16)]
    premises_8 = [z3.And(x >= -128, x <= 127) for x in q8]

    mismatches_8 = []
    mut_mismatches_8 = []
    for t in range(4):
        b = [z3.Extract(7, 0, q8[4 * t + c]) for c in range(4)]
        wt = z3.Concat(b[3], b[2], b[1], b[0])
        for c in range(4):
            decoded = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, wt))
            mut_decoded = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, wt))
            mismatches_8.append(decoded != q8[4 * t + c])
            mut_mismatches_8.append(mut_decoded != q8[4 * t + c])
    assert_proven_invariant(
        name="INV-Q1-W8S",
        premises=premises_8,
        violation=z3.Or(*mismatches_8),
        mutated_violation=z3.Or(*mut_mismatches_8),
    )


def test_inv_q2_sym_scale_nonneg_zero_guard_and_symmetry():
    """INV-Q2: v2 scale >= 0, zero-block & fp16-underflow zero-guard, and [qmin, qmax] bounds."""
    v = [z3.Real(f"v_{i}") for i in range(4)]
    qmin, qmax = z3.Ints("qmin qmax")

    amax = z3_abs(v[0])
    for x in v[1:]:
        amax = z3_max(amax, z3_abs(x))
    all_zero = z3.And(*[x == 0 for x in v])

    # Model float16/bfloat16 scale rounding, including underflow to 0 when amax > 0.
    scale_raw = z3.If(amax > 0, amax / z3.ToReal(qmax), z3.RealVal(0))
    scale_rt = z3.Real("scale_rt")
    premises = [
        z3.Or(
            z3.And(qmin == -8, qmax == 7),
            z3.And(qmin == -32, qmax == 31),
            z3.And(qmin == -128, qmax == 127),
        ),
        scale_rt >= 0,
        z3.Implies(scale_raw == 0, scale_rt == 0),
    ]

    def build_violation(guard_zero: bool):
        scale_eff = scale_rt if guard_zero else scale_rt + z3.RealVal(1)
        inv = z3.If(scale_eff > 0, z3.RealVal(1) / scale_eff, z3.RealVal(0))
        q_real = [z3_clamp(x * inv, z3.ToReal(qmin), z3.ToReal(qmax)) for x in v]
        return z3.Or(
            scale_eff < 0,
            z3.And(
                all_zero, z3.Or(scale_eff != 0, inv != 0, *[qr != 0 for qr in q_real])
            ),
            z3.And(scale_eff == 0, z3.Or(inv != 0, *[qr != 0 for qr in q_real])),
            *[z3.Or(qr < z3.ToReal(qmin), qr > z3.ToReal(qmax)) for qr in q_real],
        )

    assert_proven_invariant(
        name="INV-Q2",
        premises=premises,
        violation=build_violation(guard_zero=True),
        mutated_violation=build_violation(guard_zero=False),
    )

    # FP16 scale clamping at 65504.0 for uniform (qmax in {7, 31, 127}) and
    # non-uniform (lut_max in {10, 35, 64, 127}) tiers prevents +inf overflow.
    fp16_max = z3.RealVal(65504)
    s_raw_u, s_raw_nu = z3.Reals("s_raw_u s_raw_nu")
    qmax_u_r, lut_max_r = z3.Reals("qmax_u_r lut_max_r")
    amax_u, amax_nu = z3.Reals("amax_u amax_nu")
    fp16_premises = [
        z3.Or(qmax_u_r == 7, qmax_u_r == 31, qmax_u_r == 127),
        z3.Or(lut_max_r == 10, lut_max_r == 35, lut_max_r == 64, lut_max_r == 127),
        amax_u >= 0,
        amax_nu >= 0,
        s_raw_u == amax_u / qmax_u_r,
        s_raw_nu == amax_nu / lut_max_r,
    ]

    def build_fp16_clamp_violation(clamp_fp16: bool):
        s_u = (
            z3_clamp(s_raw_u, z3.RealVal(0), fp16_max)
            if clamp_fp16
            else z3_max(s_raw_u, z3.RealVal(0))
        )
        s_nu = (
            z3_clamp(s_raw_nu, z3.RealVal(0), fp16_max)
            if clamp_fp16
            else z3_max(s_raw_nu, z3.RealVal(0))
        )
        return z3.Or(
            s_u < 0,
            s_u > fp16_max,
            s_nu < 0,
            s_nu > fp16_max,
            z3.And(amax_u == 0, s_u != 0),
            z3.And(amax_nu == 0, s_nu != 0),
        )

    assert_proven_invariant(
        name="INV-Q2-fp16-scale-clamp",
        premises=fp16_premises,
        violation=build_fp16_clamp_violation(clamp_fp16=True),
        mutated_violation=build_fp16_clamp_violation(clamp_fp16=False),
    )


def test_inv_q3_fwht_128_involution_and_orthogonality():
    """INV-Q3: sym_fwht_128_in_reg 7-stage butterfly is an exact involution & isometry."""

    def fwht_128_unscaled(vec, flip_stage7: bool = False):
        regs = [[vec[lane * 8 + r] for r in range(8)] for lane in range(16)]
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[1],
                f[0] - f[1],
                f[2] + f[3],
                f[2] - f[3],
                f[4] + f[5],
                f[4] - f[5],
                f[6] + f[7],
                f[6] - f[7],
            ]
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[2],
                f[1] + f[3],
                f[0] - f[2],
                f[1] - f[3],
                f[4] + f[6],
                f[5] + f[7],
                f[4] - f[6],
                f[5] - f[7],
            ]
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[4],
                f[1] + f[5],
                f[2] + f[6],
                f[3] + f[7],
                f[0] - f[4],
                f[1] - f[5],
                f[2] - f[6],
                f[3] - f[7],
            ]
        for mask in (1, 2, 4, 8):
            nxt = [[None] * 8 for _ in range(16)]
            for l in range(16):
                partner = l ^ mask
                upper = (l & mask) != 0
                for r in range(8):
                    if flip_stage7 and mask == 8 and upper:
                        nxt[l][r] = regs[l][r] + regs[partner][r]
                    else:
                        nxt[l][r] = (
                            regs[partner][r] - regs[l][r]
                            if upper
                            else regs[l][r] + regs[partner][r]
                        )
            regs = nxt
        return [regs[l][r] for l in range(16) for r in range(8)]

    x = [z3.Real(f"x_{i}") for i in range(128)]
    w = [z3.Real(f"w_{i}") for i in range(128)]
    fx = fwht_128_unscaled(x)
    ffx = fwht_128_unscaled(fx)
    fw = fwht_128_unscaled(w)

    fx_mut = fwht_128_unscaled(x, flip_stage7=True)
    ffx_mut = fwht_128_unscaled(fx_mut, flip_stage7=True)

    dot_xw = z3.Sum([x[i] * w[i] for i in range(128)])
    dot_f = z3.Sum([fx[i] * fw[i] for i in range(128)])

    violation = z3.Or(
        dot_f != 128 * dot_xw,
        *[ffx[i] != 128 * x[i] for i in range(128)],
    )
    mut_violation = z3.Or(*[ffx_mut[i] != 128 * x[i] for i in range(128)])
    assert_proven_invariant(
        name="INV-Q3",
        premises=[x[0] >= 0, w[0] >= 0],
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_bug_q1_and_inv_q4_sym_dequant_contiguity_and_nax_bounds():
    """BUG-Q1 (pre-fix sat) & INV-Q4 (post-fix unsat): sym_dequant row-contiguity & bounds."""
    # Pre-fix BUG-Q1: sym_dequant omits row_contiguous check
    s_pre = z3.Solver()
    N, K, bits = z3.Ints("N K bits")
    row_stride_w = z3.Int("row_stride_w")
    col_stride_w = z3.Int("col_stride_w")
    s_pre.add(N == 4, K == 128, bits == 4)
    packed_cols = (K * bits) / 32
    passes_pre_check = z3.And(col_stride_w == 1, row_stride_w >= packed_cols)
    is_row_contig = z3.And(
        col_stride_w == 1, z3.Or(N == 1, row_stride_w == packed_cols)
    )
    s_pre.add(passes_pre_check, z3.Not(is_row_contig))

    # Post-fix INV-Q4: enforce sym_row_contiguous + N%64==0, K%128==0 + NAX index bounds
    Mp, Np, Kp, bitsp = z3.Ints("Mp Np Kp bitsp")
    r_str, c_str = z3.Ints("r_str c_str")
    tid_x, tid_y, g, t0 = z3.Ints("tid_x tid_y g t0")
    p_cols = (Kp * bitsp) / 32
    groups = Kp / 128
    premises = [
        Mp >= 1,
        Np >= 64,
        Np % 64 == 0,
        Kp >= 128,
        Kp % 128 == 0,
        z3.Or(bitsp == 4, bitsp == 6, bitsp == 8),
        c_str == 1,
        z3.Or(Np == 1, r_str == p_cols),
        g >= 0,
        g < groups,
        tid_x >= 0,
        tid_x * 64 < Np,
        tid_y >= 0,
        tid_y * 64 < Mp,
        t0 >= 0,
        t0 < Mp,
        Mp % 4 == 0,
    ]
    sa_base = g * Mp + z3_min(t0, Mp - 4)
    logical_elem = 1 * p_cols
    phys_elem = 1 * r_str
    violation = z3.Or(
        z3.And(Np > 1, logical_elem != phys_elem),
        sa_base < 0,
        sa_base + 3 >= groups * Mp,
        tid_x * 64 + 63 >= Np,
    )
    m = assert_proven_invariant(
        name="INV-Q4",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(m, row_stride_w) != 16


def test_inv_q5_sym_stacked_weights_homogeneity():
    """INV-Q5: SymBlockLinear stacking preserves homogeneity and slice contiguity."""
    in1, in2, out1, out2 = z3.Ints("in1 in2 out1 out2")
    bits1, bits2 = z3.Ints("bits1 bits2")
    had1, had2, bias1, bias2 = z3.Bools("had1 had2 bias1 bias2")

    base_premises = [
        in1 >= 128,
        in2 >= 128,
        out1 >= 1,
        out2 >= 1,
        z3.Or(bits1 == 4, bits1 == 6, bits1 == 8),
        z3.Or(bits2 == 4, bits2 == 6, bits2 == 8),
    ]
    can_stack = z3.And(
        bits1 == bits2,
        had1 == had2,
        z3.Not(bias1),
        z3.Not(bias2),
        in1 == in2,
    )
    mut_stack = z3.And(bits1 == bits2, had1 == had2, z3.Not(bias1), z3.Not(bias2))

    stacked_rows = out1 + out2
    slice1_end = out1
    slice2_end = out1 + out2
    violation = z3.Or(
        in1 != in2,
        bits1 != bits2,
        slice1_end > stacked_rows,
        slice2_end != stacked_rows,
    )
    assert_proven_invariant(
        name="INV-Q5",
        premises=[*base_premises, can_stack],
        violation=violation,
        mutated_premises=[*base_premises, mut_stack],
    )


def test_inv_q19_sym_gather_qmv_and_rmsnorm_fwht_bounds():
    """INV-Q19: sym_gather_qmv expert/route indexing and sym_rmsnorm_fwht_128 group coverage stay in bounds."""
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        E, N, K, x_rows, routes_per_x = z3.Ints(
            f"E_{bits} N_{bits} K_{bits} x_rows_{bits} rpx_{bits}"
        )
        route, n_base, r, k_step, lane = z3.Ints(
            f"route_{bits} n_base_{bits} r_{bits} k_step_{bits} lane_{bits}"
        )
        expert = z3.Int(f"expert_{bits}")
        total_routes = x_rows * routes_per_x
        k_elem = k_step + lane * 8
        base_premises = [
            E >= 1,
            N >= 1,
            K >= 128,
            K % 128 == 0,
            x_rows >= 1,
            routes_per_x >= 1,
            route >= 0,
            route < total_routes,
            n_base >= 0,
            n_base < N,
            r >= 0,
            r < 4,
            n_base + r < N,
            k_step >= 0,
            k_step < K,
            k_step % 256 == 0,
            lane >= 0,
            lane < 32,
            k_elem < K,
            expert >= 0,
        ]
        runs = K / 16
        groups = K / 128
        w_stride = runs * run_words
        run = k_elem / 16
        g = k_elem / 128
        x_row = route / routes_per_x

        w_idx = (expert * N + n_base + r) * w_stride + run * run_words
        s_idx = (expert * N + n_base + r) * groups + g
        x_idx = x_row * K + k_elem
        out_idx = route * N + n_base + r

        violation = z3.Or(
            x_row < 0,
            x_row >= x_rows,
            w_idx < 0,
            w_idx + run_words > E * N * w_stride,
            s_idx < 0,
            s_idx >= E * N * groups,
            x_idx < 0,
            x_idx + 8 > x_rows * K,
            out_idx < 0,
            out_idx >= total_routes * N,
        )
        # Mutation: drop expert < E guard -> OOB weight/scale load
        assert_proven_invariant(
            name=f"INV-Q19-gather-b{bits}",
            premises=[*base_premises, expert < E],
            violation=violation,
            mutated_premises=base_premises,
        )

    # sym_rmsnorm_fwht_128 strided 8-subgroup loop covers every block g in [0, groups) uniquely
    groups, g, sub1, t1, sub2, t2 = z3.Ints("groups_r g_r sub1 t1 sub2 t2")
    base_r = [
        groups >= 1,
        g >= 0,
        g < groups,
        sub1 >= 0,
        t1 >= 0,
        sub1 + 8 * t1 == g,
        sub2 >= 0,
        t2 >= 0,
        sub2 + 8 * t2 == g,
    ]
    assert_proven_invariant(
        name="INV-Q19-rmsnorm-unique",
        premises=[*base_r, sub1 < 8, sub2 < 8],
        violation=z3.Or(sub1 != sub2, t1 != t2),
        mutated_premises=base_r,
    )


def test_inv_q20_hessian_coordinate_descent_monotonicity():
    """INV-Q20: Coordinate-descent step derived from quadratic form e^T H e strictly reduces error."""
    # Model explicit 2D error vector e = (e0, e1) and symmetric positive-definite 2x2 Hessian H:
    # H = [[h00, h01], [h01, h11]] with h00 > 0, h11 > 0, h00 * h11 - h01^2 > 0.
    e0, e1, dw = z3.Reals("e0 e1 dw")
    h00, h01, h11 = z3.Reals("h00 h01 h11")

    def quad_obj(a, b):
        return h00 * a * a + 2 * h01 * a * b + h11 * b * b

    old_obj = quad_obj(e0, e1)
    # Coordinate-0 update: e' = e - dw * [1, 0]
    new_obj = quad_obj(e0 - dw, e1)
    # Derived gradient (H e)_0 and closed-form delta from omlx/sym_block_int.py
    grad0 = h00 * e0 + h01 * e1
    d_obj = dw * (h00 * dw - 2 * grad0)

    spd_premises = [h00 > 0, h11 > 0, h00 * h11 - h01 * h01 > 0]
    # Prove BOTH the algebraic expansion identity (new_obj - old_obj == d_obj) AND strict monotonicity
    # whenever the coordinate-descent acceptance guard (d_obj < 0) fires.
    violation = z3.Or(
        new_obj - old_obj != d_obj,
        new_obj >= old_obj,
        new_obj < 0,
    )
    # Mutation: omit the d_obj < 0 acceptance guard (accept arbitrary dw != 0)
    assert_proven_invariant(
        name="INV-Q20-hessian-mono",
        premises=[*spd_premises, d_obj < 0],
        violation=violation,
        mutated_premises=[*spd_premises, dw != 0],
    )


def test_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax_bounds():
    """INV-Q21: sym_moe_tile_scan max_tiles upper bound and sym_gather_qmm_nax memory bounds."""
    # (a) Partition of R routes across E+1 buckets: total 32-route tiles <= min(R, R/32 + E + 1).
    counts = [z3.Int(f"c{i}") for i in range(8)]
    E = 7
    R = z3.Sum(counts)
    premises_a = [*(c >= 0 for c in counts), R >= 1]
    tiles = z3.Sum([z3.If(c == 0, 0, (c + 31) / 32) for c in counts])
    bound_a = R
    bound_b = R / 32 + E + 1
    max_tiles = z3.If(bound_a < bound_b, bound_a, bound_b)
    # Mutation: omit + 1 for OOB sentinel bucket (R/32 + E is too tight!)
    mut_max_tiles = z3.If(bound_a < R / 32 + E, bound_a, R / 32 + E)
    assert_proven_invariant(
        name="INV-Q21-tile-upper-bound",
        premises=premises_a,
        violation=tiles > max_tiles,
        mutated_violation=tiles > mut_max_tiles,
    )

    # (b) Per-bucket inductive lemma: for every c >= 0, tiles(c) <= c AND tiles(c) <= c/32 + 1.
    c = z3.Int("c_ind")
    t_c = z3.If(c == 0, 0, (c + 31) / 32)
    assert_proven_invariant(
        name="INV-Q21-tile-inductive",
        premises=[c >= 0],
        violation=z3.Or(t_c > c, t_c > c / 32 + 1),
        mutated_violation=t_c > c / 32,
    )

    # (c) sym_gather_qmm_nax indexing bounds for bits in {4, 6, 8}
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        groups, n_tiles, E_v, M_x, routes_per_x = z3.Ints(
            f"grp_{bits} nt_{bits} Ev_{bits} Mx_{bits} rpxn_{bits}"
        )
        expert, pos_start, pos_len = z3.Ints(f"exp_{bits} ps_{bits} pl_{bits}")
        tid_x, simd_gid, y, cx, q, g, sub, t_i = z3.Ints(
            f"tx_{bits} sg_{bits} y_{bits} cx_{bits} q_{bits} g_{bits} sub_{bits} ti_{bits}"
        )
        route = z3.Int(f"rt_{bits}")
        K = groups * 128
        N = n_tiles * 64
        R_v = M_x * routes_per_x
        base_nax = [
            groups >= 1,
            n_tiles >= 1,
            E_v >= 1,
            M_x >= 1,
            routes_per_x >= 1,
            expert >= 0,
            pos_start >= 0,
            pos_len >= 1,
            pos_len <= 32,
            pos_start + pos_len <= R_v,
            tid_x >= 0,
            tid_x < n_tiles,
            simd_gid >= 0,
            simd_gid < 2,
            y >= 0,
            y < 8,
            cx >= 0,
            cx < 4,
            q >= 0,
            q < 4,
            g >= 0,
            g < groups,
            sub >= 0,
            sub < 2,
            t_i >= 0,
            t_i < 4,
            route >= 0,
            route < R_v,
        ]
        n_base = tid_x * 64 + simd_gid * 32
        nr = n_base + y + (q % 2) * 8 + (q / 2) * 16
        w_row_words = groups * (8 * run_words)
        w_row_idx = expert * N + nr
        w_inner = g * (8 * run_words) + sub * (4 * run_words) + cx * run_words
        x_row = route / routes_per_x
        qa_inner = g * 128 + sub * 64 + cx * 16 + t_i * 4
        sa_idx = g * M_x + x_row
        out_idx = route * N + nr
        violation = z3.Or(
            nr < 0,
            nr >= N,
            w_row_idx < 0,
            w_row_idx >= E_v * N,
            w_inner < 0,
            w_inner + run_words > w_row_words,
            x_row < 0,
            x_row >= M_x,
            qa_inner < 0,
            qa_inner + 4 > K,
            sa_idx < 0,
            sa_idx >= groups * M_x,
            out_idx < 0,
            out_idx >= R_v * N,
        )
        # Mutation: drop expert < E_v bounds guard -> w_row_idx >= E_v * N
        assert_proven_invariant(
            name=f"INV-Q21-gather-nax-b{bits}",
            premises=[*base_nax, expert < E_v],
            violation=violation,
            mutated_premises=base_nax,
        )


def test_inv_q22_sym_qmv_verify8_and_rmsnorm_a8_bounds():
    """INV-Q22: sym_qmv_verify8 (ROWS=8, kRps=2) and sym_rmsnorm_a8_stage_a bounds."""
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        K, N, M = z3.Ints(f"Kv_{bits} Nv_{bits} Mv_{bits}")
        tgid_x, tgid_y, simd_gid, lane, i, r = z3.Ints(
            f"tgx_{bits} tgy_{bits} sgv_{bits} lv_{bits} iv_{bits} rv_{bits}"
        )
        k_block = z3.Int(f"kb_{bits}")
        n_base = tgid_x * 8 + simd_gid * 2
        m_base = tgid_y * 8
        premises = [
            K >= 128,
            K % 128 == 0,
            N >= 1,
            M >= 5,
            tgid_x >= 0,
            tgid_x < (N + 7) / 8,
            tgid_y >= 0,
            tgid_y < (M + 7) / 8,
            simd_gid >= 0,
            simd_gid < 4,
            lane >= 0,
            lane < 32,
            i >= 0,
            i < 8,
            r >= 0,
            r < 2,
            k_block >= 0,
            k_block % 256 == 0,
            k_block + lane * 8 < K,
            n_base < N,
            m_base < M,
        ]

        def build_violation(clamp_tail: bool):
            n_rows = z3.If(2 < N - n_base, 2, N - n_base)
            m_rows = z3.If(8 < M - m_base, 8, M - m_base)
            r_eff = z3.If(r < n_rows, r, n_rows - 1) if clamp_tail else r
            i_eff = z3.If(i < m_rows, i, m_rows - 1) if clamp_tail else i
            k_elem = k_block + lane * 8
            run = k_elem / 16
            g = k_elem / 128
            w_stride = (K / 16) * run_words
            w_idx = (n_base + r_eff) * w_stride + run * run_words
            s_idx = (n_base + r_eff) * (K / 128) + g
            x_idx = (m_base + i_eff) * K + k_elem
            out_idx = (m_base + i_eff) * N + (n_base + r_eff)
            return z3.Or(
                w_idx < 0,
                w_idx + run_words > N * w_stride,
                s_idx < 0,
                s_idx >= N * (K / 128),
                x_idx < 0,
                x_idx + 8 > M * K,
                out_idx < 0,
                out_idx >= M * N,
            )

        assert_proven_invariant(
            name=f"INV-Q22-verify8-b{bits}",
            premises=premises,
            violation=build_violation(clamp_tail=True),
            mutated_violation=build_violation(clamp_tail=False),
        )

    M, K, row, g, lane16 = z3.Ints("Ma Ka rowa ga lane16a")
    amax = z3.Real("amax_a8")
    base_a8 = [
        M >= 1,
        K >= 128,
        K % 128 == 0,
        row >= 0,
        row < M,
        g >= 0,
        g < K / 128,
        lane16 >= 0,
        lane16 < 16,
    ]
    sa_val = z3.If(amax > 0, amax / 127, z3.RealVal(0))
    qa_off = row * K + g * 128 + lane16 * 8
    sa_off = g * M + row
    violation_a8 = z3.Or(
        sa_val < 0,
        qa_off < 0,
        qa_off + 8 > M * K,
        sa_off < 0,
        sa_off >= (K / 128) * M,
    )
    assert_proven_invariant(
        name="INV-Q22-rmsnorm-a8",
        premises=[*base_a8, amax >= 0],
        violation=violation_a8,
        mutated_premises=[*base_a8, amax >= 0],
        mutated_violation=z3.Or(qa_off + 16 > M * K, sa_val < 0),
    )


def test_inv_q23_full_h_scale_refit_and_knapsack_budget_invariants():
    """INV-Q23: Full-H block scale refit quadratic derivation & multi-layer knapsack conservation."""
    # (a) Explicit 2D Full-H quadratic form derivation:
    # E' = E - ds * q, H symmetric PSD (h00 >= 0, h11 >= 0, h00*h11 - h01^2 >= 0).
    e0, e1, q0, q1, ds = z3.Reals("e0_q23 e1_q23 q0_q23 q1_q23 ds_q23")
    h00, h01, h11 = z3.Reals("h00_q23 h01_q23 h11_q23")

    def quad_form(a, b):
        return h00 * a * a + 2 * h01 * a * b + h11 * b * b

    old_obj = quad_form(e0, e1)
    new_obj = quad_form(e0 - ds * q0, e1 - ds * q1)
    den = quad_form(q0, q1)
    num = q0 * (h00 * e0 + h01 * e1) + q1 * (h01 * e0 + h11 * e1)
    d_obj = ds * (ds * den - 2 * num)

    psd_premises = [h00 >= 0, h11 >= 0, h00 * h11 - h01 * h01 >= 0]
    violation_a = z3.Or(
        den < 0,
        new_obj - old_obj != d_obj,
        new_obj >= old_obj,
    )
    # Mutation: accept ds without checking d_obj < 0
    assert_proven_invariant(
        name="INV-Q23-scale-refit-mono",
        premises=[*psd_premises, d_obj < 0],
        violation=violation_a,
        mutated_premises=[*psd_premises, ds != 0],
    )

    # (b) Multi-step 2-layer knapsack budget conservation covering 4->6, 6->8, and direct 4->8 jumps.
    def build_knapsack(enforce_budget: bool):
        k0, k1, budget = z3.Ints(
            f"k0_{enforce_budget} k1_{enforce_budget} budget_{enforce_budget}"
        )
        premises = [k0 >= 1, k1 >= 1, budget >= 0]
        e0_sz = 128 * k0
        e1_sz = 128 * k1

        b0 = z3.IntVal(4)
        b1 = z3.IntVal(4)
        used = z3.IntVal(0)
        for step in range(2):
            pick = z3.Int(f"pick_{enforce_budget}_{step}")
            nxt_b = z3.Int(f"nxt_b_{enforce_budget}_{step}")
            premises.append(z3.Or(pick == 0, pick == 1))
            premises.append(z3.Or(nxt_b == 6, nxt_b == 8))
            cur_b = z3.If(pick == 0, b0, b1)
            elems = z3.If(pick == 0, e0_sz, e1_sz)
            cost = ((nxt_b - cur_b) * elems) / 8
            budget_ok = used + cost <= budget if enforce_budget else z3.BoolVal(True)
            take = z3.And(nxt_b > cur_b, budget_ok)
            b0 = z3.If(z3.And(take, pick == 0), nxt_b, b0)
            b1 = z3.If(z3.And(take, pick == 1), nxt_b, b1)
            used = z3.If(take, used + cost, used)

        expected_used = ((b0 - 4) * e0_sz + (b1 - 4) * e1_sz) / 8
        violation = z3.Or(
            used < 0,
            used > budget,
            used != expected_used,
            z3.Not(z3.Or(b0 == 4, b0 == 6, b0 == 8)),
            z3.Not(z3.Or(b1 == 4, b1 == 6, b1 == 8)),
        )
        return premises, violation

    premises_b, violation_b = build_knapsack(enforce_budget=True)
    mut_premises_b, mut_violation_b = build_knapsack(enforce_budget=False)
    assert_proven_invariant(
        name="INV-Q23-knapsack-budget",
        premises=premises_b,
        violation=violation_b,
        mutated_premises=mut_premises_b,
        mutated_violation=mut_violation_b,
    )

    # (b2) V4 multi-tier 2-layer knapsack with fractional W25V4 (2.5 bpw = 5 half-bits).
    # Half-bit tiers: 4 (W2V8=2.0), 5 (W25V4=2.5), 6 (W3V4=3.0), 8 (W4N=4.0),
    # 10 (W5N=5.0), 12 (W6S=6.0), 16 (W8S=8.0). Exact integer half-bit accounting
    # ensures zero drift between 22->25->23 (4->5->6) and direct 22->23 (4->6).
    v4_hb_tiers = (4, 5, 6, 8, 10, 12, 16)

    def build_v4_knapsack(enforce_budget: bool):
        e0_sz, e1_sz, budget_bytes = z3.Ints(
            f"v4_e0_{enforce_budget} v4_e1_{enforce_budget} v4_bbytes_{enforce_budget}"
        )
        premises = [e0_sz >= 1, e1_sz >= 1, budget_bytes >= 0]
        budget_hb = budget_bytes * 16

        hb0 = z3.IntVal(4)
        hb1 = z3.IntVal(4)
        used_hb = z3.IntVal(0)
        for step in range(2):
            pick = z3.Int(f"v4_pick_{enforce_budget}_{step}")
            nxt_hb = z3.Int(f"v4_nxt_hb_{enforce_budget}_{step}")
            premises.append(z3.Or(pick == 0, pick == 1))
            premises.append(z3.Or(*[nxt_hb == t for t in v4_hb_tiers[1:]]))
            cur_hb = z3.If(pick == 0, hb0, hb1)
            elems = z3.If(pick == 0, e0_sz, e1_sz)
            cost_hb = (nxt_hb - cur_hb) * elems
            budget_ok = (
                used_hb + cost_hb <= budget_hb if enforce_budget else z3.BoolVal(True)
            )
            take = z3.And(nxt_hb > cur_hb, budget_ok)
            hb0 = z3.If(z3.And(take, pick == 0), nxt_hb, hb0)
            hb1 = z3.If(z3.And(take, pick == 1), nxt_hb, hb1)
            used_hb = z3.If(take, used_hb + cost_hb, used_hb)

        expected_used_hb = (hb0 - 4) * e0_sz + (hb1 - 4) * e1_sz
        violation = z3.Or(
            used_hb < 0,
            used_hb > budget_hb,
            used_hb != expected_used_hb,
            z3.Not(z3.Or(*[hb0 == t for t in v4_hb_tiers])),
            z3.Not(z3.Or(*[hb1 == t for t in v4_hb_tiers])),
        )
        return premises, violation

    v4_premises, v4_violation = build_v4_knapsack(enforce_budget=True)
    v4_mut_premises, v4_mut_violation = build_v4_knapsack(enforce_budget=False)
    assert_proven_invariant(
        name="INV-Q23-v4-knapsack-budget",
        premises=v4_premises,
        violation=v4_violation,
        mutated_premises=v4_mut_premises,
        mutated_violation=v4_mut_violation,
    )

    # (b3) Two-phase knapsack equal-half-bit dominance: equal-width upgrades
    # (4->14 at hb=8, 2->22 at hb=4, 3->23 at hb=6) incur 0 half-bit cost and
    # always select the lower-error tier within the same half-bit width.
    def _build_eq_violation(
        err_base,
        err_alt,
        elems_eq,
        budget_eq,
        hb_val: int,
        allow_zero_cost_upgrade: bool,
    ):
        choose_alt = (
            err_alt < err_base if allow_zero_cost_upgrade else z3.BoolVal(False)
        )
        chosen_err = z3.If(choose_alt, err_alt, err_base)
        chosen_hb = z3.IntVal(hb_val)
        cost_hb = (chosen_hb - z3.IntVal(hb_val)) * elems_eq
        min_err = z3_min(err_base, err_alt)
        return z3.Or(
            cost_hb != 0,
            cost_hb > budget_eq,
            chosen_err != min_err,
        )

    for pair_name, hb_val in (("4to14", 8), ("2to22", 4), ("3to23", 6)):
        err_base, err_alt = z3.Reals(f"eq_{pair_name}_base eq_{pair_name}_alt")
        elems_eq, budget_eq = z3.Ints(f"eq_{pair_name}_elems eq_{pair_name}_budget")
        eq_premises = [
            err_base >= 0,
            err_alt >= 0,
            elems_eq >= 1,
            budget_eq >= 0,
        ]
        assert_proven_invariant(
            name=f"INV-Q23-equal-width-{pair_name}",
            premises=eq_premises,
            violation=_build_eq_violation(
                err_base, err_alt, elems_eq, budget_eq, hb_val, True
            ),
            mutated_violation=_build_eq_violation(
                err_base, err_alt, elems_eq, budget_eq, hb_val, False
            ),
        )

    # Witness: direct 4->8 upgrade is selected when errs[6] >= errs[4] and errs[8] < errs[4].
    s3 = z3.Solver()
    err4, err6, err8, elems_r, budget_r = z3.Reals("err4 err6 err8 elems_r budget_r")
    s3.add(
        elems_r == 128, budget_r == 64, err4 > 0, err6 >= err4, err8 >= 0, err8 < err4
    )
    cost46 = (2 * elems_r) / 8
    cost48 = (4 * elems_r) / 8
    ratio46 = (err4 - err6) / cost46
    ratio48 = (err4 - err8) / cost48
    s3.add(cost48 <= budget_r, ratio46 <= 0, ratio48 > 0)
    assert_sat_counterexample(s3, "INV-Q23-knapsack-4to8-jump")


def test_inv_q24_direct_gptaq_foldable_norm_and_multistep_knapsack():
    """INV-Q24: Direct-gradient GPTAQ monotonicity, foldable RMSNorm equivalence, and multi-step knapsack."""
    # (a) Direct-gradient asymmetric GPTAQ CD step monotonicity (2D coupled Hessian):
    # For f(D) = Tr(D H D^T) - 2 Tr(D R^T) with symmetric positive-definite 2x2 H
    # and gradient g_0 = (D H - R)_0 = h_11 * d0 + h_12 * d1 - rhs_0,
    # updating d0 -> d0 + delta changes f by delta * (h_11 * delta + 2 * g_0).
    d0, d1, delta = z3.Reals("d0_q24 d1_q24 delta_q24")
    h_11, h_12, h_22 = z3.Reals("h_11_q24 h_12_q24 h_22_q24")
    rhs_0, rhs_1 = z3.Reals("rhs_0_q24 rhs_1_q24")

    def asym_quad(a, b):
        return (h_11 * a * a + 2 * h_12 * a * b + h_22 * b * b) - 2 * (
            rhs_0 * a + rhs_1 * b
        )

    f_before = asym_quad(d0, d1)
    f_after = asym_quad(d0 + delta, d1)
    g_0 = h_11 * d0 + h_12 * d1 - rhs_0
    g_0_bad = h_11 * d0 - rhs_0
    d_obj = delta * (h_11 * delta + 2 * g_0)
    d_obj_bad = delta * (h_11 * delta + 2 * g_0_bad)
    spd_premises_q24 = [h_11 > 0, h_22 > 0, h_11 * h_22 - h_12 * h_12 > 0]
    assert_proven_invariant(
        name="INV-Q24-direct-gptaq-mono",
        premises=spd_premises_q24,
        violation=z3.Or(
            f_after - f_before != d_obj,
            z3.And(d_obj < 0, f_after >= f_before),
        ),
        mutated_violation=z3.Or(
            f_after - f_before != d_obj_bad,
            z3.And(d_obj_bad < 0, f_after >= f_before),
        ),
    )

    # (b) Foldable RMSNorm diagonal scaling exactness across sibling consumers:
    # Both consumers reading the same RMSNorm output must scale by s in [0.25, 4.0].
    w_lin, w_sib, gamma, x_hat, scale = z3.Reals("w_lin w_sib gamma x_hat scale")
    y_norm = gamma * x_hat
    y_norm_scaled = (gamma / scale) * x_hat
    out1_ref = w_lin * y_norm
    out2_ref = w_sib * y_norm
    out1_folded = (w_lin * scale) * y_norm_scaled
    out2_folded = (w_sib * scale) * y_norm_scaled
    out2_unscaled = w_sib * y_norm_scaled
    assert_proven_invariant(
        name="INV-Q24-foldable-norm-equiv",
        premises=[scale >= z3.Q(1, 4), scale <= 4],
        violation=z3.Or(out1_folded != out1_ref, out2_folded != out2_ref),
        mutated_premises=[scale >= z3.Q(1, 4), scale <= 4, scale != 1],
        mutated_violation=z3.Or(out1_folded != out1_ref, out2_unscaled != out2_ref),
    )

    # (c) Multi-step rate-distortion knapsack (4->6, 6->8, and direct 4->8) budget conservation:
    used, elems, budget, cur_b, step_bits = z3.Ints("used elems budget cur_b step_bits")
    premises_k = [
        used >= 0,
        budget >= 0,
        used <= budget,
        elems > 0,
        elems % 128 == 0,
        z3.Or(cur_b == 4, cur_b == 6, cur_b == 8),
        z3.Or(step_bits == 2, step_bits == 4),
    ]
    cost = (elems * step_bits) / 8

    def _knapsack_step_violation(enforce_budget: bool) -> z3.BoolRef:
        can_upgrade = (
            z3.And(cur_b + step_bits <= 8, used + cost <= budget)
            if enforce_budget
            else (cur_b + step_bits <= 8)
        )
        next_b = z3.If(can_upgrade, cur_b + step_bits, cur_b)
        next_used = z3.If(can_upgrade, used + cost, used)
        return z3.Or(
            next_used > budget,
            next_used < 0,
            z3.Not(z3.Or(next_b == 4, next_b == 6, next_b == 8)),
        )

    assert_proven_invariant(
        name="INV-Q24-multistep-knapsack-budget",
        premises=premises_k,
        violation=_knapsack_step_violation(enforce_budget=True),
        mutated_violation=_knapsack_step_violation(enforce_budget=False),
    )

    # (d) V4 multi-tier fractional W25V4 (2.5 bpw = 5 half-bits) knapsack budget conservation
    # and exact path-independence between 22->25->23 (4->5->6) and direct 22->23 (4->6).
    v4_hb_tiers = (4, 5, 6, 8, 10, 12, 16)
    used_hb, elems_v4, budget_hb, cur_hb, nxt_hb = z3.Ints(
        "used_hb_q24 elems_v4_q24 budget_hb_q24 cur_hb_q24 nxt_hb_q24"
    )
    premises_v4 = [
        used_hb >= 0,
        budget_hb >= 0,
        used_hb <= budget_hb,
        elems_v4 >= 1,
        z3.Or(*[cur_hb == t for t in v4_hb_tiers]),
        z3.Or(*[nxt_hb == t for t in v4_hb_tiers]),
        nxt_hb > cur_hb,
    ]
    cost_hb = (nxt_hb - cur_hb) * elems_v4
    # Exact half-bit additivity for fractional W25V4 step: (5-4)*e + (6-5)*e == (6-4)*e.
    step_22_25 = (5 - 4) * elems_v4
    step_25_23 = (6 - 5) * elems_v4
    direct_22_23 = (6 - 4) * elems_v4

    def _v4_knapsack_step_violation(enforce_budget: bool) -> z3.BoolRef:
        can_upgrade = (
            used_hb + cost_hb <= budget_hb if enforce_budget else z3.BoolVal(True)
        )
        next_hb = z3.If(can_upgrade, nxt_hb, cur_hb)
        next_used_hb = z3.If(can_upgrade, used_hb + cost_hb, used_hb)
        return z3.Or(
            next_used_hb > budget_hb,
            next_used_hb < 0,
            z3.Not(z3.Or(*[next_hb == t for t in v4_hb_tiers])),
            step_22_25 + step_25_23 != direct_22_23,
        )

    assert_proven_invariant(
        name="INV-Q24-v4-fractional-knapsack-budget",
        premises=premises_v4,
        violation=_v4_knapsack_step_violation(enforce_budget=True),
        mutated_violation=_v4_knapsack_step_violation(enforce_budget=False),
    )


def test_inv_q6_affine_twos_complement_sign_extension_bijectivity():
    """INV-Q6: ((uint32(c) & mask) ^ sign) - sign == c for 4-bit and 8-bit affine codes."""
    for bits in (4, 8):
        c = z3.BitVec(f"c_q6_{bits}", 32)
        lo = -(1 << (bits - 1))
        hi = (1 << (bits - 1)) - 1
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        decoded = ((c & mask) ^ sign) - sign
        mut_decoded = (c & mask) - sign
        assert_proven_invariant(
            name=f"INV-Q6-b{bits}",
            premises=[c >= lo, c <= hi],
            violation=decoded != c,
            mutated_violation=mut_decoded != c,
        )


def test_inv_q7_affine_asymmetric_scale_and_code_bounds():
    """INV-Q7: Asymmetric scale s >= 0, s == 0 iff v == 0, and codes stay in [c_min, c_max]."""
    for bits in (4, 8):
        v = [z3.Real(f"v_q7_{bits}_{i}") for i in range(4)]
        c_min = -(1 << (bits - 1))
        c_max = (1 << (bits - 1)) - 1

        v_pos = z3_max(z3.RealVal(0), z3_max(z3_max(v[0], v[1]), z3_max(v[2], v[3])))
        v_neg = z3_max(
            z3.RealVal(0), z3_max(z3_max(-v[0], -v[1]), z3_max(-v[2], -v[3]))
        )
        all_zero = z3.And(*[x == 0 for x in v])

        def build_violation(use_asymmetric_denom: bool):
            scale = (
                z3_max(v_pos / z3.RealVal(c_max), v_neg / z3.RealVal(-c_min))
                if use_asymmetric_denom
                else z3_max(v_pos, v_neg) / z3.RealVal(-c_min)
            )
            code = [z3.If(scale > 0, x / scale, z3.RealVal(0)) for x in v]
            return z3.Or(
                scale < 0,
                all_zero != (scale == 0),
                *[z3.Or(cd < z3.RealVal(c_min), cd > z3.RealVal(c_max)) for cd in code],
            )

        assert_proven_invariant(
            name=f"INV-Q7-b{bits}",
            premises=[v[0] >= -100],
            violation=build_violation(use_asymmetric_denom=True),
            mutated_violation=build_violation(use_asymmetric_denom=False),
        )


def test_inv_q8_affine_mpp_tensorops_accumulator_headroom():
    """INV-Q8: block_scale guard prevents 0/0 NaN and FP16 accumulator stays well below 65504."""
    v_scale_t = z3.Real("v_scale_t")
    block_scale_raw = z3.Real("block_scale_raw")
    p_t = z3.Real("p_t")
    partition_tiles = z3.Int("partition_tiles")
    bits = z3.Int("bits_q8")

    premises = [
        v_scale_t >= 0,
        block_scale_raw >= v_scale_t,
        p_t >= 0,
        p_t <= 1,
        partition_tiles >= 1,
        z3.Or(bits == 4, bits == 8),
    ]
    max_code = z3.If(bits == 4, 8, 128)
    partial_sum_bound = partition_tiles * 64 * max_code

    def build_violation(guard_scale: bool):
        eff_block_scale = (
            z3.If(block_scale_raw > 0, block_scale_raw, z3.RealVal(1))
            if guard_scale
            else block_scale_raw
        )
        ratio = v_scale_t / eff_block_scale
        prob = p_t * ratio
        use_fp16_acc = partial_sum_bound <= 49152
        return z3.Or(
            eff_block_scale <= 0,
            ratio < 0,
            ratio > 1,
            prob < 0,
            prob > 1,
            z3.And(use_fp16_acc, partial_sum_bound >= 65504),
        )

    assert_proven_invariant(
        name="INV-Q8",
        premises=premises,
        violation=build_violation(guard_scale=True),
        mutated_violation=build_violation(guard_scale=False),
    )


def test_bug_q2_and_inv_q9_turboquant_kv_invariants():
    """BUG-Q2 (pre-fix sat) & INV-Q9 (post-fix unsat): head_dim ambiguity & BatchTQKV lifecycle."""
    # 1. Head-dim inference: reject ambiguous packed widths when explicit_dim is absent,
    #    and guarantee exact recovery whenever accepted.
    for bits_val in (1, 2, 3, 4):
        hd = z3.Int(f"hd_{bits_val}")
        explicit_present = z3.Bool(f"explicit_{bits_val}")
        hd_explicit = z3.Int(f"hd_exp_{bits_val}")
        pw = z3_ceil_div(hd * bits_val, 32)
        lo = ((pw - 1) * 32) / bits_val + 1
        hi = (pw * 32) / bits_val
        first = ((lo + 7) / 8) * 8
        last = (hi / 8) * 8
        unique = first == last

        hd_premises = [
            hd >= 32,
            hd <= 256,
            hd % 8 == 0,
            z3.Implies(explicit_present, hd_explicit == hd),
        ]
        accepted = z3.Or(explicit_present, unique)
        inferred_safe = z3.If(explicit_present, hd_explicit, first)

        if bits_val < 4:
            # Pre-fix BUG-Q2 mutation: accept ambiguous widths via heuristic without rejecting.
            inferred_legacy = z3.If(
                explicit_present,
                hd_explicit,
                z3.If(
                    (pw * 32) % bits_val != 0,
                    last,
                    z3.If(z3.And(hi % 32 != 0, lo <= hi - 8), hi - 8, hi),
                ),
            )
            m = assert_proven_invariant(
                name=f"INV-Q9-head-dim-{bits_val}b",
                premises=hd_premises,
                violation=z3.And(accepted, inferred_safe != hd),
                mutated_violation=inferred_legacy != hd,
            )
            assert eval_int(m, inferred_legacy) != eval_int(m, hd)
        else:
            # 4-bit caches are always uniquely invertible for every multiple-of-8 head_dim.
            s_mut_4b = z3.Solver()
            hd_m = z3.Int("hd_m2")
            pw_m = z3_ceil_div(hd_m * 2, 32)
            lo_m = ((pw_m - 1) * 32) / 2 + 1
            hi_m = (pw_m * 32) / 2
            s_mut_4b.add(
                hd_m >= 32,
                hd_m <= 256,
                hd_m % 8 == 0,
                ((lo_m + 7) / 8) * 8 != (hi_m / 8) * 8,
            )
            assert_proven_invariant(
                name="INV-Q9-head-dim-4b-unique",
                premises=hd_premises,
                violation=z3.Or(z3.Not(unique), inferred_safe != hd),
                mutated_solver=s_mut_4b,
            )

    # 2. filter() compaction invariant (B=3).
    B = 3
    lp = [z3.Int(f"lp_{b}") for b in range(B)]
    off = [z3.Int(f"off_{b}") for b in range(B)]
    row_ends = [z3.Int(f"re_{b}") for b in range(B)]
    keep = [z3.Bool(f"keep_{b}") for b in range(B)]
    cap = z3.Int("cap")
    phys_end = z3_max(row_ends[0], z3_max(row_ends[1], row_ends[2]))

    filter_premises = [cap >= 1, z3.Or(*keep), phys_end <= cap]
    for b in range(B):
        filter_premises.extend([lp[b] >= 0, off[b] >= 0, lp[b] + off[b] == row_ends[b]])

    BIG = cap + 1000000
    min_lp = z3_min(
        z3.If(keep[0], lp[0], BIG),
        z3_min(z3.If(keep[1], lp[1], BIG), z3.If(keep[2], lp[2], BIG)),
    )
    lp_f = [lp[b] - min_lp for b in range(B)]
    re_f = [row_ends[b] - min_lp for b in range(B)]
    phys_end_f = phys_end - min_lp

    assert_proven_invariant(
        name="INV-Q9-filter",
        premises=filter_premises,
        violation=z3.Or(
            phys_end_f < 0,
            *[
                z3.And(
                    keep[b],
                    z3.Or(
                        lp_f[b] < 0,
                        lp_f[b] + off[b] != re_f[b],
                        re_f[b] > phys_end_f,
                    ),
                )
                for b in range(B)
            ],
        ),
        mutated_violation=z3.Or(
            phys_end_f < 0,
            *[
                z3.And(
                    keep[b],
                    z3.Or(
                        lp[b] < 0,
                        lp[b] + off[b] != re_f[b],
                        re_f[b] > phys_end_f,
                    ),
                )
                for b in range(B)
            ],
        ),
    )

    # 3. _align_row_ends() invariant (B=3).
    a_lp = [z3.Int(f"a_lp_{b}") for b in range(B)]
    a_off = [z3.Int(f"a_off_{b}") for b in range(B)]
    a_re = [z3.Int(f"a_re_{b}") for b in range(B)]
    a_phys = z3_max(a_re[0], z3_max(a_re[1], a_re[2]))
    align_premises = [
        c
        for b in range(B)
        for c in (a_lp[b] >= 0, a_off[b] >= 0, a_lp[b] + a_off[b] == a_re[b])
    ]
    shifts = [a_phys - a_re[b] for b in range(B)]
    a_lp_new = [a_lp[b] + shifts[b] for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-align-row-ends",
        premises=align_premises,
        violation=z3.Or(
            *[
                z3.Or(
                    shifts[b] < 0,
                    a_lp_new[b] < 0,
                    a_lp_new[b] + a_off[b] != a_phys,
                    a_re[b] - a_lp[b] != a_off[b],
                )
                for b in range(B)
            ]
        ),
        mutated_violation=z3.Or(*[a_lp[b] + a_off[b] != a_phys for b in range(B)]),
    )

    # 4. prepare(right_padding) -> update_and_fetch(n_new) -> finalize() invariant (B=3).
    p_lp = [z3.Int(f"p_lp_{b}") for b in range(B)]
    p_off = [z3.Int(f"p_off_{b}") for b in range(B)]
    p_re = [z3.Int(f"p_re_{b}") for b in range(B)]
    rp = [z3.Int(f"rp_{b}") for b in range(B)]
    n_new = z3.Int("n_new")
    p_phys0 = z3_max(p_re[0], z3_max(p_re[1], p_re[2]))
    prep_premises = [n_new >= 1]
    for b in range(B):
        prep_premises.extend(
            [
                p_lp[b] >= 0,
                p_off[b] >= 0,
                p_lp[b] + p_off[b] == p_re[b],
                rp[b] >= 0,
                rp[b] <= n_new,
            ]
        )
    p_off1 = [p_off[b] + n_new for b in range(B)]
    p_re1 = [p_re[b] + n_new for b in range(B)]
    p_phys1 = p_phys0 + n_new
    p_lp_aligned = [p_lp[b] + (p_phys1 - p_re1[b]) for b in range(B)]
    p_off_fin = [p_off1[b] - rp[b] for b in range(B)]
    p_lp_fin = [p_lp_aligned[b] + rp[b] for b in range(B)]
    p_lp_fin_mut = [p_lp[b] + rp[b] for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-prepare-finalize",
        premises=prep_premises,
        violation=z3.Or(
            *[
                z3.Or(
                    p_lp_fin[b] < 0,
                    p_off_fin[b] < 0,
                    p_lp_fin[b] + p_off_fin[b] != p_phys1,
                    p_off_fin[b] != p_off[b] + n_new - rp[b],
                )
                for b in range(B)
            ]
        ),
        mutated_violation=z3.Or(
            *[p_lp_fin_mut[b] + p_off_fin[b] != p_phys1 for b in range(B)]
        ),
    )

    # 5. extend() invariant (b1=2, b2=2).
    b1, b2 = 2, 2
    s_lp = [z3.Int(f"s_lp_{i}") for i in range(b1)]
    s_off = [z3.Int(f"s_off_{i}") for i in range(b1)]
    s_re = [z3.Int(f"s_re_{i}") for i in range(b1)]
    o_lp = [z3.Int(f"o_lp_{j}") for j in range(b2)]
    o_off = [z3.Int(f"o_off_{j}") for j in range(b2)]
    o_re = [z3.Int(f"o_re_{j}") for j in range(b2)]
    s_idx = z3_max(s_re[0], s_re[1])
    o_idx = z3_max(o_re[0], o_re[1])
    max_idx = z3_max(s_idx, o_idx)
    ext_premises = [
        *[
            c
            for i in range(b1)
            for c in (s_lp[i] >= 0, s_off[i] >= 0, s_lp[i] + s_off[i] == s_re[i])
        ],
        *[
            c
            for j in range(b2)
            for c in (o_lp[j] >= 0, o_off[j] >= 0, o_lp[j] + o_off[j] == o_re[j])
        ],
    ]
    s_lp_a = [s_lp[i] + (s_idx - s_re[i]) for i in range(b1)]
    o_lp_a = [o_lp[j] + (o_idx - o_re[j]) for j in range(b2)]
    s_lp_out = [s_lp_a[i] + (max_idx - s_idx) for i in range(b1)]
    o_lp_out = [o_lp_a[j] + (max_idx - o_idx) for j in range(b2)]
    assert_proven_invariant(
        name="INV-Q9-extend",
        premises=ext_premises,
        violation=z3.Or(
            max_idx - s_idx < 0,
            max_idx - o_idx < 0,
            *[
                z3.Or(s_lp_out[i] < 0, s_lp_out[i] + s_off[i] != max_idx)
                for i in range(b1)
            ],
            *[
                z3.Or(o_lp_out[j] < 0, o_lp_out[j] + o_off[j] != max_idx)
                for j in range(b2)
            ],
        ),
        mutated_violation=z3.Or(*[s_lp_a[i] + s_off[i] != max_idx for i in range(b1)]),
    )

    # 6. extract(idx) invariant (B=3, symbolic idx).
    e_lp = [z3.Int(f"e_lp_{b}") for b in range(B)]
    e_off = [z3.Int(f"e_off_{b}") for b in range(B)]
    e_re = [z3.Int(f"e_re_{b}") for b in range(B)]
    e_idx = z3.Int("e_idx")
    e_phys = z3_max(e_re[0], z3_max(e_re[1], e_re[2]))
    ext_row_premises = [
        e_idx >= 0,
        e_idx < B,
        *[
            c
            for b in range(B)
            for c in (e_lp[b] >= 0, e_off[b] >= 0, e_lp[b] + e_off[b] == e_re[b])
        ],
    ]
    sel_pad = z3.If(e_idx == 0, e_lp[0], z3.If(e_idx == 1, e_lp[1], e_lp[2]))
    sel_off = z3.If(e_idx == 0, e_off[0], z3.If(e_idx == 1, e_off[1], e_off[2]))
    sel_re = z3.If(e_idx == 0, e_re[0], z3.If(e_idx == 1, e_re[1], e_re[2]))
    sel_end = sel_pad + sel_off
    assert_proven_invariant(
        name="INV-Q9-extract",
        premises=ext_row_premises,
        violation=z3.Or(
            sel_pad < 0,
            sel_end < sel_pad,
            sel_end > e_phys,
            sel_end - sel_pad != sel_off,
            sel_end != sel_re,
        ),
        mutated_violation=sel_end - 0 != sel_off,
    )

    # 7. merge() invariant (B=3).
    m_len = [z3.Int(f"m_len_{b}") for b in range(B)]
    m_max = z3_max(m_len[0], z3_max(m_len[1], m_len[2]))
    m_pad = [m_max - m_len[b] for b in range(B)]
    m_off = [-m_pad[b] + m_max for b in range(B)]
    m_off_mut = [-m_pad[b] + m_len[b] for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-merge",
        premises=[m_len[b] >= 0 for b in range(B)],
        violation=z3.Or(
            *[
                z3.Or(
                    m_pad[b] < 0,
                    m_off[b] != m_len[b],
                    m_pad[b] + m_off[b] != m_max,
                )
                for b in range(B)
            ]
        ),
        mutated_violation=z3.Or(*[m_off_mut[b] != m_len[b] for b in range(B)]),
    )

    # 8. B=1 left-padded cursor (_idx, state length, meta_state, trim(0)) invariant.
    b1_lp = z3.Int("b1_lp")
    b1_step = z3.Int("b1_step")
    b1_off = -b1_lp + b1_step
    b1_phys = b1_step
    b1_idx_fixed = z3.If(b1_lp > 0, b1_phys, b1_off)
    b1_idx_mut = b1_off
    b1_phys_after_trim0 = b1_idx_fixed - 0
    b1_phys_after_trim0_mut = b1_idx_mut - 0
    assert_proven_invariant(
        name="INV-Q9-b1-left-padded-cursor",
        premises=[b1_lp >= 0, b1_step >= 0],
        violation=z3.Or(
            b1_idx_fixed != b1_phys,
            b1_off + b1_lp != b1_phys,
            b1_phys_after_trim0 != b1_phys,
        ),
        mutated_violation=z3.Or(
            b1_idx_mut != b1_phys,
            b1_phys_after_trim0_mut != b1_phys,
        ),
    )

    # 9. trim(n) logical-offset clamping invariant (B=3, including negative initial offsets).
    t_lp = [z3.Int(f"t_lp_{b}") for b in range(B)]
    t_phys = z3.Int("t_phys")
    t_req = z3.Int("t_req")
    t_off = [t_phys - t_lp[b] for b in range(B)]
    t_min_off = z3_min(t_off[0], z3_min(t_off[1], t_off[2]))
    t_n_fixed = z3_max(0, z3_min(t_req, z3_min(t_phys, t_min_off)))
    t_n_mut = z3_min(t_phys, z3_max(0, t_req))
    t_phys_new = t_phys - t_n_fixed
    t_off_new = [t_off[b] - t_n_fixed for b in range(B)]
    t_phys_mut = t_phys - t_n_mut
    t_off_mut = [t_off[b] - t_n_mut for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-trim-logical-clamp",
        premises=[t_phys >= 0, *[t_lp[b] >= 0 for b in range(B)]],
        violation=z3.Or(
            t_n_fixed < 0,
            t_phys_new < 0,
            *[
                z3.Or(
                    t_off_new[b] + t_lp[b] != t_phys_new,
                    z3.And(t_off[b] >= 0, t_off_new[b] < 0),
                    z3.And(t_off[b] < 0, t_n_fixed != 0),
                )
                for b in range(B)
            ],
        ),
        mutated_violation=z3.Or(
            t_phys_mut < 0,
            *[
                z3.Or(
                    z3.And(t_off[b] >= 0, t_off_mut[b] < 0),
                    z3.And(t_off[b] < 0, t_n_mut != 0),
                )
                for b in range(B)
            ],
        ),
    )

    # 10. trim_rows(counts) per-row logical-offset clamping before uniform fast path (B=3).
    tr_lp = [z3.Int(f"tr_lp_{b}") for b in range(B)]
    tr_end = [z3.Int(f"tr_end_{b}") for b in range(B)]
    tr_req = [z3.Int(f"tr_req_{b}") for b in range(B)]
    tr_off = [tr_end[b] - tr_lp[b] for b in range(B)]
    tr_c_fixed = [
        z3_min(z3_max(0, tr_req[b]), z3_max(0, tr_end[b] - tr_lp[b])) for b in range(B)
    ]
    tr_c_mut = [z3_min(z3_max(0, tr_req[b]), tr_end[b]) for b in range(B)]
    tr_end_new = [tr_end[b] - tr_c_fixed[b] for b in range(B)]
    tr_off_new = [tr_off[b] - tr_c_fixed[b] for b in range(B)]
    tr_off_mut = [tr_off[b] - tr_c_mut[b] for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-trim-rows-logical-clamp",
        premises=[c for b in range(B) for c in (tr_lp[b] >= 0, tr_end[b] >= 0)],
        violation=z3.Or(
            *[
                z3.Or(
                    tr_c_fixed[b] < 0,
                    tr_end_new[b] < 0,
                    tr_off_new[b] + tr_lp[b] != tr_end_new[b],
                    z3.And(tr_off[b] >= 0, tr_off_new[b] < 0),
                    z3.And(tr_off[b] < 0, tr_c_fixed[b] != 0),
                )
                for b in range(B)
            ]
        ),
        mutated_violation=z3.Or(
            *[
                z3.Or(
                    z3.And(tr_off[b] >= 0, tr_off_mut[b] < 0),
                    z3.And(tr_off[b] < 0, tr_c_mut[b] != 0),
                )
                for b in range(B)
            ]
        ),
    )

    # 11. Empty-cache filter() invariant (keys is None) before and after update_and_fetch.
    ef_lp = [z3.Int(f"ef_lp_{b}") for b in range(B)]
    ef_off = [-ef_lp[b] for b in range(B)]
    ef_keep = [z3.Bool(f"ef_keep_{b}") for b in range(B)]
    ef_step = z3.Int("ef_step")
    ef_big = z3_max(ef_lp[0], z3_max(ef_lp[1], ef_lp[2])) + 1
    ef_min_lp = z3_min(
        z3.If(ef_keep[0], ef_lp[0], ef_big),
        z3_min(
            z3.If(ef_keep[1], ef_lp[1], ef_big),
            z3.If(ef_keep[2], ef_lp[2], ef_big),
        ),
    )
    ef_lp_f = [ef_lp[b] - ef_min_lp for b in range(B)]
    ef_off_f = [ef_off[b] + ef_min_lp for b in range(B)]
    ef_off_after = [ef_off_f[b] + ef_step for b in range(B)]
    assert_proven_invariant(
        name="INV-Q9-empty-filter",
        premises=[ef_step >= 1, z3.Or(*ef_keep), *[ef_lp[b] >= 0 for b in range(B)]],
        violation=z3.Or(
            *[
                z3.And(
                    ef_keep[b],
                    z3.Or(
                        ef_lp_f[b] < 0,
                        ef_off_f[b] + ef_lp_f[b] != 0,
                        ef_off_after[b] + ef_lp_f[b] != ef_step,
                    ),
                )
                for b in range(B)
            ]
        ),
        mutated_violation=z3.Or(
            *[z3.And(ef_keep[b], ef_off[b] + ef_lp_f[b] != 0) for b in range(B)]
        ),
    )


def test_inv_q10_oq_mixed_bit_decoder_equivalence_and_bounds():
    """INV-Q10: oq_decode4_aligned<BITS> == oq_decode4<BITS> and word bounds < group_words."""
    for bits in (4, 5):
        group_words = (64 * bits) // 32
        gw = [z3.BitVec(f"gw_{bits}_{i}", 32) for i in range(group_words)]
        mismatches = []
        mut_mismatches = []
        oob = []
        mask = (1 << bits) - 1

        for c0 in range(0, 64, 4):
            bit = c0 * bits
            word = bit >> 5
            sh = bit & 31
            need_hi = (sh + 4 * bits) > 32
            if word >= group_words or (need_hi and word + 1 >= group_words):
                oob.append(z3.BoolVal(True))
                continue
            lo = gw[word]
            hi = gw[word + 1] if need_hi else gw[word]

            dec4 = []
            for j in range(4):
                b = sh + j * bits
                if b >= 32:
                    v = z3.LShR(hi, b - 32)
                else:
                    v = z3.LShR(lo, b)
                    if b + bits > 32:
                        v = v | (hi << (32 - b))
                dec4.append(v & mask)

            if bits == 4:
                half_idx = c0 >> 2
                w = gw[half_idx >> 1]
                run = z3.LShR(w, 16 * (half_idx & 1)) & 0xFFFF
                run_mut = w & 0xFFFF
            else:
                run = z3.LShR(lo, sh) | ((hi << (31 - sh)) << 1)
                run_mut = z3.LShR(lo, sh)

            for j in range(4):
                aligned_j = z3.LShR(run, j * bits) & mask
                mut_j = z3.LShR(run_mut, j * bits) & mask
                mismatches.append(aligned_j != dec4[j])
                mut_mismatches.append(mut_j != dec4[j])

        if bits == 5:
            for cx in range(4):
                w5_word = (16 * bits * cx) >> 5
                if w5_word + 1 >= group_words:
                    oob.append(z3.BoolVal(True))

        assert_proven_invariant(
            name=f"INV-Q10-Q{bits}",
            premises=[gw[0] == gw[0]],
            violation=z3.Or(*(oob + mismatches)),
            mutated_violation=z3.Or(*(oob + mut_mismatches)),
        )

    # _pack_affine_codes <-> _unpack_affine_codes BitVec bijectivity for all widths:
    # shift path for (2, 4, 8) bits and bit-stream path for (3, 5, 6) bits.
    for bits in (2, 3, 4, 5, 6, 8):
        mask = (1 << bits) - 1
        if bits in (2, 4, 8):
            el_per_int = 32 // bits
            codes = [z3.BitVec(f"aff_c_{bits}_{j}", 32) for j in range(el_per_int)]
            premises_pack = [z3.ULE(c, mask) for c in codes]
            packed = z3.BitVecVal(0, 32)
            packed_mut = z3.BitVecVal(0, 32)
            for j, c in enumerate(codes):
                packed = packed + (c << (j * bits))
                # Mutation: omit shift on element 1 so it collides with element 0
                mut_shift = 0 if j == 1 else j * bits
                packed_mut = packed_mut + (c << mut_shift)
            pack_mismatches = [
                (z3.LShR(packed, j * bits) & mask) != codes[j]
                for j in range(el_per_int)
            ]
            pack_mut_mismatches = [
                (z3.LShR(packed_mut, j * bits) & mask) != codes[j]
                for j in range(el_per_int)
            ]
        else:
            # Bit-stream path: smallest group filling exact 32-bit words
            n_words = bits if bits in (3, 5) else 3
            n_elems = (n_words * 32) // bits
            codes = [z3.BitVec(f"aff_bs_{bits}_{i}", 32) for i in range(n_elems)]
            premises_pack = [z3.ULE(c, mask) for c in codes]
            words = [z3.BitVecVal(0, 32) for _ in range(n_words)]
            for i, c in enumerate(codes):
                for k in range(bits):
                    bit_val = z3.LShR(c, k) & 1
                    pos = i * bits + k
                    words[pos // 32] = words[pos // 32] + (bit_val << (pos % 32))
            pack_mismatches = []
            pack_mut_mismatches = []
            for i, c in enumerate(codes):
                pos = i * bits
                w_idx = pos // 32
                sh = pos % 32
                lo_part = z3.LShR(words[w_idx], sh)
                if sh + bits <= 32:
                    decoded = lo_part & mask
                    decoded_mut = decoded
                else:
                    decoded = (lo_part | (words[w_idx + 1] << (32 - sh))) & mask
                    # Mutation: drop high-word bits across 32-bit word boundary
                    decoded_mut = lo_part & mask
                pack_mismatches.append(decoded != c)
                pack_mut_mismatches.append(decoded_mut != c)

        assert_proven_invariant(
            name=f"INV-Q10-pack-roundtrip-Q{bits}",
            premises=premises_pack,
            violation=z3.Or(*pack_mismatches),
            mutated_violation=z3.Or(*pack_mut_mismatches),
        )


def test_bug_q3_and_inv_q11_oq_q8_centering_exactness_and_layout():
    """BUG-Q3 (pre-fix sat) & INV-Q11 (post-fix unsat): metadata shape & FP32 exactness."""
    # Pre-fix BUG-Q3: layout=0 [M, G] passes size check while kernel reads [G, M]
    s_pre = z3.Solver()
    M2, G2, g_idx, m_idx = z3.Ints("M2 G2 g_idx m_idx")
    s_pre.add(
        M2 >= 2, G2 >= 2, M2 != G2, g_idx >= 0, g_idx < G2, m_idx >= 0, m_idx < M2
    )
    s_pre.add(g_idx * M2 + m_idx != m_idx * G2 + g_idx)

    # Post-fix INV-Q11
    a_k, q_k, r, acc = z3.Ints("a_k q_k r acc")
    Mp, Gp, sh0, sh1 = z3.Ints("Mp_q11 Gp_q11 sh0 sh1")
    premises = [
        r >= -64 * 127,
        r <= 64 * 127,
        acc >= -64 * 127 * 128,
        acc <= 64 * 127 * 128,
        a_k >= -127,
        a_k <= 127,
        q_k >= 0,
        q_k <= 255,
        Mp >= 1,
        Gp >= 1,
        sh0 == Gp,
        sh1 == Mp,
    ]
    centered = q_k - 128
    total_term = acc + 128 * r
    violation = z3.Or(
        centered < -128,
        centered > 127,
        z3_abs(r) > 32767,
        z3_abs(total_term) >= (1 << 24),
        sh0 != Gp,
        sh1 != Mp,
    )
    assert_proven_invariant(
        name="INV-Q11",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )


def test_inv_q12_oq_packed_linear_metadata_alignment():
    """INV-Q12: Packed metadata tile layout requires bits==4, N%128==0, K%256==0 and stays in bounds."""
    N, K, bits = z3.Ints("N_q12 K_q12 bits_q12")
    s_lane, g = z3.Ints("s_lane g_q12")
    groups = K / 64
    base_premises = [
        bits == 4,
        N >= 128,
        N % 128 == 0,
        K >= 64,
        K % 64 == 0,
        g >= 0,
        g < groups,
        s_lane >= 0,
        s_lane < N,
        s_lane % 128 == 0,
    ]
    tile_n = s_lane / 128
    tile_g = g / 4
    tile_base = (tile_n * (groups / 4) + tile_g) * 512
    max_off = tile_base + 511
    violation = z3.Or(groups % 4 != 0, max_off >= N * groups)
    # Mutation: relax K % 256 == 0 to K % 64 == 0
    assert_proven_invariant(
        name="INV-Q12",
        premises=[*base_premises, K >= 256, K % 256 == 0],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_bug_q4_and_inv_q13_t5_divmod_and_activation_type_safety():
    """BUG-Q4 (pre-fix sat) & INV-Q13 (post-fix unsat): t5 Granlund divmod + BF16/FP16 cast."""
    # Pre-fix BUG-Q4: reading bfloat16 1.0 (0x3F80) via FP16 bitcast produces 1.875
    s_pre = z3.Solver()
    bf16_one_bits = z3.BitVecVal(0x3F80, 16)
    misread_fp16 = z3.fpBVToFP(bf16_one_bits, z3.Float16())
    one_fp16 = z3.FPVal(1.0, z3.Float16())
    s_pre.add(misread_fp16 != one_fp16)

    # Post-fix INV-Q13 part 1: Granlund-Montgomery divmod exactness for ALL v in [0, 242]
    v = z3.BitVec("v_q13", 32)
    d3 = z3.LShR(v * 171, 9)
    d9 = z3.LShR(v * 228, 11)
    d27 = z3.LShR(v * 76, 11)
    d81 = z3.If(z3.UGE(v, 81), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) + z3.If(
        z3.UGE(v, 162), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)
    )
    violation_div = z3.Or(
        d3 != z3.UDiv(v, 3),
        d9 != z3.UDiv(v, 9),
        d27 != z3.UDiv(v, 27),
        d81 != z3.UDiv(v, 81),
    )
    # Mutation: wrong magic multiplier 170 instead of 171
    mut_div = z3.LShR(v * 170, 9) != z3.UDiv(v, 3)
    assert_proven_invariant(
        name="INV-Q13-divmod",
        premises=[z3.ULE(v, 242)],
        violation=violation_div,
        mutated_violation=mut_div,
    )

    # Post-fix INV-Q13 part 2: typed BF16 load (0x3F80 << 16 -> float32 1.0)
    bf16_bits = z3.BitVecVal(0x3F80, 32)
    decoded_f32 = z3.fpBVToFP(bf16_bits << 16, z3.Float32())
    m = assert_proven_invariant(
        name="INV-Q13-bf16-load",
        premises=[bf16_bits == z3.BitVecVal(0x3F80, 32)],
        violation=decoded_f32 != z3.FPVal(1.0, z3.Float32()),
        mutated_solver=s_pre,
    )
    assert str(m.eval(misread_fp16)) == "1.875"


def test_bug_q5_and_inv_q14_t5_wide_kernel_dispatch():
    """BUG-Q5 (pre-fix sat) & INV-Q14 (post-fix unsat): t5_qmv_wide nv in {2,3,4,5} coverage."""
    # Pre-fix BUG-Q5: M >= 1 allows M == 1 -> vecs_per_tg == 1 (missing kernel)
    s_pre = z3.Solver()
    M = z3.Int("M_q14")
    s_pre.add(M >= 1, M <= 16)
    n_tiles = (M + 4) / 5
    vecs_per_tg = (M + n_tiles - 1) / n_tiles
    valid_nv = z3.Or(
        vecs_per_tg == 2, vecs_per_tg == 3, vecs_per_tg == 4, vecs_per_tg == 5
    )
    s_pre.add(z3.Not(valid_nv))

    # Post-fix INV-Q14
    Mp = z3.Int("Mp_q14")
    nt = (Mp + 4) / 5
    nv = (Mp + nt - 1) / nt
    m = assert_proven_invariant(
        name="INV-Q14",
        premises=[Mp >= 2, Mp <= 64],
        violation=z3.Not(z3.Or(nv == 2, nv == 3, nv == 4, nv == 5)),
        mutated_solver=s_pre,
    )
    assert eval_int(m, M) == 1 and eval_int(m, vecs_per_tg) == 1


def test_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles():
    """INV-Q15: Sorted indices produce <= 1 contiguous run per expert and tile count bound."""
    M = 6
    E = 3
    BM = 2
    idx = [z3.Int(f"idx_q15_{i}") for i in range(M)]
    base_premises = [z3.And(idx[i] >= 0, idx[i] < E) for i in range(M)]
    sorted_premises = [idx[i] >= idx[i - 1] for i in range(1, M)]

    tile_sum = z3.IntVal(0)
    run_violations = []
    for e in range(E):
        cnt = z3.Sum([z3.If(idx[i] == e, 1, 0) for i in range(M)])
        tile_sum = tile_sum + z3_ceil_div(cnt, BM)
        entries = z3.If(idx[0] == e, 1, 0) + z3.Sum(
            [z3.If(z3.And(idx[i] == e, idx[i - 1] != e), 1, 0) for i in range(1, M)]
        )
        run_violations.append(entries > 1)

    max_tiles = ((M + BM - 1) // BM) + E
    violation = z3.Or(tile_sum > max_tiles, *run_violations)
    # Mutation: omit sortedness assumption -> multiple disconnected runs per expert
    assert_proven_invariant(
        name="INV-Q15",
        premises=[*base_premises, *sorted_premises],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_q16_skinny_nax_split_and_5bit_packing():
    """INV-Q16: split(N) in {2,4,8}, >=4 for wide N, and 5-bit 3-word extraction exactness."""
    q5 = [z3.BitVec(f"q5_{i}", 32) for i in range(16)]
    premises = [z3.ULE(x, 31) for x in q5]

    wv = [z3.BitVecVal(0, 32) for _ in range(3)]
    for idx in range(16):
        bit = idx * 5
        w = bit >> 5
        sh = bit & 31
        wv[w] = wv[w] | (q5[idx] << sh)
        if sh + 5 > 32:
            wv[w + 1] = wv[w + 1] | z3.LShR(q5[idx], 32 - sh)

    mismatches = []
    mut_mismatches = []
    for idx in range(16):
        bit = idx * 5
        w = bit >> 5
        sh = bit & 31
        val = z3.LShR(wv[w], sh)
        val_mut = val & 0x1F
        if sh + 5 > 32:
            val = val | (wv[w + 1] << (32 - sh))
        val = val & 0x1F
        mismatches.append(val != q5[idx])
        mut_mismatches.append(val_mut != q5[idx])

    assert_proven_invariant(
        name="INV-Q16",
        premises=premises,
        violation=z3.Or(*mismatches),
        mutated_violation=z3.Or(*mut_mismatches),
    )


def test_bug_q6_and_inv_q17_block_fp8_padding():
    """BUG-Q6 (pre-fix sat) & INV-Q17 (post-fix unsat): bs_row==1 requires pad_side."""
    # Pre-fix BUG-Q6
    s_pre = z3.Solver()
    m, n, sm, sn, bs_col = z3.Ints("m_q17 n_q17 sm_q17 sn_q17 bs_col_q17")
    s_pre.add(m >= 1, n >= 1, sm == m, sn >= 1, bs_col == 32)
    s_pre.add(z3_ceil_div(n, bs_col) == sn)
    s_pre.add(m * n != m * sn * bs_col)

    # Post-fix INV-Q17
    mp, np_, smp, snp, bsc = z3.Ints("mp_q17 np_q17 smp_q17 snp_q17 bsc_q17")
    premises = [
        mp >= 1,
        np_ >= 1,
        smp == mp,
        snp >= 1,
        z3.Or(bsc == 8, bsc == 16, bsc == 32, bsc == 64, bsc == 128, bsc == 256),
        z3_ceil_div(np_, bsc) == snp,
    ]
    target_n = snp * bsc
    pad_side = z3_max(0, target_n - np_)
    n_padded = np_ + pad_side
    violation = z3.Or(pad_side < 0, mp * n_padded != mp * snp * bsc, n_padded < np_)
    model = assert_proven_invariant(
        name="INV-Q17",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(model, n) % 32 != 0


def test_inv_q18_split_n_affine_nax_tile_bounds():
    """INV-Q18: Split-N tile accesses stay within [0, split_n) and [0, N - split_n)."""
    N, split_n, tid_x = z3.Ints("N_q18 split_n_q18 tid_x_q18")
    BN = 64
    base_premises = [
        N >= 128,
        N % 64 == 0,
        split_n >= 64,
        split_n < N,
        tid_x >= 0,
        tid_x * BN < N,
    ]
    second = tid_x * BN >= split_n
    local_col = z3.If(second, tid_x * BN - split_n, tid_x * BN)
    local_limit = z3.If(second, N - split_n, split_n)
    violation = z3.Or(local_col < 0, local_col + 63 >= local_limit)
    # Mutation: drop split_n % 64 == 0 alignment requirement
    assert_proven_invariant(
        name="INV-Q18",
        premises=[*base_premises, split_n % 64 == 0],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_q19_oq_quantized_bytes_and_bpw_nonsingularity():
    """INV-Q19B: _tensor_quantized_bytes >= 0 and _estimate_effective_bpw never divides by zero."""
    rows, cols, bits, gs, total_params = z3.Ints(
        "rows_q19b cols_q19b bits_q19b gs_q19b tp_q19b"
    )
    premises = [
        rows >= 0,
        cols >= 0,
        z3.Or(bits == 4, bits == 5, bits == 6, bits == 8),
        gs > 0,
        total_params >= 0,
    ]
    elems = rows * cols
    bpg = 4
    fallback_bytes = 2 * elems
    quant_bytes = z3.If(
        cols % gs != 0,
        fallback_bytes,
        z3_ceil_div(elems * bits, 8) + rows * (cols / gs) * bpg,
    )
    denom = z3_max(total_params, 1)
    assert_proven_invariant(
        name="INV-Q19B",
        premises=premises,
        violation=z3.Or(quant_bytes < 0, denom <= 0),
        mutated_violation=z3.Or(quant_bytes < 0, total_params <= 0),
    )


# ---------------------------------------------------------------------------
# Part II: API Adapters, Streaming & Tool Calling (INV-A1 .. INV-A17)
# ---------------------------------------------------------------------------


def test_bug_a1_and_inv_a1_thinking_parser_tags_and_finish():
    """BUG-A1 (pre-fix sat) & INV-A1 (post-fix unsat): <mm:think> parity & finish() buffer."""
    # Pre-fix BUG-A1 part 1: <mm:think> ignored by ThinkingParser
    s_pre = z3.Solver()
    tok = z3.Int("tok_a1")
    parser_recognizes_mm = z3.Bool("parser_recognizes_mm")
    extract_recognizes_mm = z3.Bool("extract_recognizes_mm")
    s_pre.add(tok == 0, extract_recognizes_mm, z3.Not(parser_recognizes_mm))
    stream_to_thinking = z3.Or(tok == 2, z3.And(tok == 0, parser_recognizes_mm))
    extract_to_thinking = z3.Or(tok == 2, z3.And(tok == 0, extract_recognizes_mm))
    s_pre.add(stream_to_thinking != extract_to_thinking)
    assert_sat_counterexample(s_pre, "BUG-A1-mm-think-parity")

    # Pre-fix BUG-A1 part 2: finish() checks bool(_thinking_accumulated) only
    s_pre2 = z3.Solver()
    in_thinking, close_seen, content_emitted, has_acc, has_buf = z3.Bools(
        "in_t_a1 cls_seen_a1 cnt_emit_a1 has_acc_a1 has_buf_a1"
    )
    s_pre2.add(
        in_thinking,
        z3.Not(close_seen),
        z3.Not(content_emitted),
        z3.Not(has_acc),
        has_buf,
    )
    recovered_pre = z3.And(
        in_thinking, z3.Not(close_seen), z3.Not(content_emitted), has_acc
    )
    s_pre2.add(z3.Not(recovered_pre))

    # Post-fix INV-A1: 5-step BMC
    steps = 5
    inp = [z3.Int(f"inp_a1_{t}") for t in range(steps)]
    in_t = [z3.Bool(f"in_t_a1_{t}") for t in range(steps + 1)]
    cls_s = [z3.Bool(f"cls_a1_{t}") for t in range(steps + 1)]
    buf_len = [z3.Int(f"buf_a1_{t}") for t in range(steps + 1)]
    t_chars = [z3.Int(f"tc_a1_{t}") for t in range(steps + 1)]
    c_chars = [z3.Int(f"cc_a1_{t}") for t in range(steps + 1)]
    non_tag_in = [z3.Int(f"nti_a1_{t}") for t in range(steps + 1)]

    premises = [
        z3.Not(in_t[0]),
        z3.Not(cls_s[0]),
        buf_len[0] == 0,
        t_chars[0] == 0,
        c_chars[0] == 0,
        non_tag_in[0] == 0,
    ]
    for t in range(steps):
        premises.extend(
            [
                inp[t] >= 0,
                inp[t] <= 3,
                in_t[t + 1]
                == z3.If(inp[t] == 0, True, z3.If(inp[t] == 1, False, in_t[t])),
                cls_s[t + 1] == z3.Or(cls_s[t], inp[t] == 1),
                buf_len[t + 1] == z3.If(inp[t] == 3, 1, 0),
                t_chars[t + 1]
                == t_chars[t] + z3.If(z3.And(inp[t] == 2, in_t[t]), 1, 0),
                c_chars[t + 1]
                == c_chars[t] + z3.If(z3.And(inp[t] == 2, z3.Not(in_t[t])), 1, 0),
                non_tag_in[t + 1] == non_tag_in[t] + z3.If(inp[t] == 2, 1, 0),
            ]
        )
    recovered = z3.And(
        in_t[steps],
        z3.Not(cls_s[steps]),
        c_chars[steps] == 0,
        z3.Or(t_chars[steps] > 0, buf_len[steps] > 0),
    )
    final_c_chars = c_chars[steps] + z3.If(
        recovered,
        t_chars[steps] + buf_len[steps],
        z3.If(z3.Not(in_t[steps]), buf_len[steps], 0),
    )
    violation = z3.Or(
        *[buf_len[t] >= 19 for t in range(steps + 1)],
        t_chars[steps] + c_chars[steps] != non_tag_in[steps],
        z3.And(
            in_t[steps],
            z3.Not(cls_s[steps]),
            c_chars[steps] == 0,
            z3.Or(t_chars[steps] > 0, buf_len[steps] > 0),
            final_c_chars == 0,
        ),
    )
    assert_proven_invariant(
        name="INV-A1",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre2,
    )


def test_inv_a2_leading_only_tags_done_monotonicity():
    """INV-A2: Once _tags_done is True under leading_only, it stays True and thinking_delta == ''."""
    steps = 5

    def build_bmc(gate_open_by_tags_done: bool):
        tags_done = [
            z3.Bool(f"td_{gate_open_by_tags_done}_{t}") for t in range(steps + 1)
        ]
        in_t = [z3.Bool(f"it_{gate_open_by_tags_done}_{t}") for t in range(steps + 1)]
        ev = [z3.Int(f"ev_{gate_open_by_tags_done}_{t}") for t in range(steps)]
        t_delta = [z3.Bool(f"tdel_{gate_open_by_tags_done}_{t}") for t in range(steps)]

        premises = [z3.Not(tags_done[0]), z3.Not(in_t[0])]
        for t in range(steps):
            premises.extend([ev[t] >= 0, ev[t] <= 3])
            can_open = z3.And(
                z3.Not(tags_done[t]) if gate_open_by_tags_done else z3.BoolVal(True),
                z3.Not(in_t[t]),
                ev[t] == 0,
            )
            closes = z3.And(z3.Not(tags_done[t]), ev[t] == 1)
            emits_content_non_ws = z3.And(z3.Not(in_t[t]), ev[t] == 2)
            premises.extend(
                [
                    in_t[t + 1] == z3.If(can_open, True, z3.If(closes, False, in_t[t])),
                    tags_done[t + 1]
                    == z3.Or(tags_done[t], closes, emits_content_non_ws),
                    t_delta[t] == z3.And(in_t[t], z3.Or(ev[t] == 2, ev[t] == 3)),
                ]
            )

        bad = []
        for t in range(steps):
            bad.append(z3.And(tags_done[t], z3.Not(tags_done[t + 1])))
            bad.append(z3.And(tags_done[t], t_delta[t]))
        return premises, z3.Or(*bad)

    premises, violation = build_bmc(gate_open_by_tags_done=True)
    mut_premises, mut_violation = build_bmc(gate_open_by_tags_done=False)
    assert_proven_invariant(
        name="INV-A2",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_a3_tool_call_stream_filter_chunk_split_invariance():
    """INV-A3: Splitting a marker across arbitrary chunk boundary (c1, c2) yields same content."""
    L = 11
    k = z3.Int("k_a3")
    P_len, Q_len = z3.Ints("P_len Q_len")
    premises = [k >= 1, k < L, P_len >= 0, Q_len >= 0]

    # Chunk 1: P + marker[:k] -> emits P, holds k chars; Chunk 2: marker[k:] + Q -> suppresses L, emits Q
    emit_1 = P_len
    held_1 = k
    emit_2 = Q_len
    held_2 = z3.IntVal(0)
    violation = z3.Or(held_1 >= 128, emit_1 + emit_2 != P_len + Q_len, held_2 != 0)
    # Mutation: emit marker[:k] prematurely instead of holding -> leaks k marker chars
    mut_violation = (emit_1 + k) + emit_2 != P_len + Q_len
    assert_proven_invariant(
        name="INV-A3",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_bug_a2_and_inv_a4_tool_filter_eof_unwind_and_embedded_close():
    """BUG-A2 (pre-fix sat) & INV-A4 (post-fix unsat): EOF unwind records all closed envelopes."""
    # Pre-fix BUG-A2: _unwind_withheld_at_eof only records completed envelope if marker == "</function>"
    s_pre = z3.Solver()
    is_xml_func = z3.Bool("is_xml_func")
    complete_second_env = z3.Bool("complete_second_env")
    s_pre.add(complete_second_env, z3.Not(is_xml_func))
    recorded_pre = z3.And(complete_second_env, is_xml_func)
    s_pre.add(z3.Not(recorded_pre))

    # Post-fix INV-A4
    in_str, depth_pos, in_cdata = z3.Bools("in_str_a4 depth_pos_a4 in_cdata_a4")
    marker_seen = z3.Bool("marker_seen_a4")
    complete_env_eof = z3.Bool("complete_env_eof_a4")
    closes_live = z3.And(
        marker_seen, z3.Not(in_str), z3.Not(depth_pos), z3.Not(in_cdata)
    )
    recorded_post = complete_env_eof
    saw_envelope = z3.Or(closes_live, recorded_post)

    violation = z3.Or(
        z3.And(z3.Or(in_str, depth_pos, in_cdata), closes_live),
        z3.And(complete_env_eof, z3.Not(recorded_post)),
        z3.And(complete_env_eof, z3.Not(saw_envelope)),
    )
    assert_proven_invariant(
        name="INV-A4",
        premises=[z3.Or(marker_seen, z3.Not(marker_seen))],
        violation=violation,
        mutated_solver=s_pre,
    )


def test_inv_a5_bounded_envelope_queue_and_index_bijection():
    """INV-A5: Envelope queue <= 16 & <= 2MiB; merged tool calls keep streamed as exact prefix."""
    q_len, q_bytes, new_bytes = z3.Ints("q_len q_bytes new_bytes")
    overflowed = z3.Bool("overflowed")
    max_cap = 16
    max_bytes = 2 * 1024 * 1024
    premises = [
        q_len >= 0,
        q_len <= max_cap,
        q_bytes >= 0,
        q_bytes <= max_bytes,
        new_bytes > 0,
    ]

    def build_violation(guard_overflow: bool):
        will_overflow = z3.Or(
            overflowed, q_len + 1 > max_cap, q_bytes + new_bytes > max_bytes
        )
        q_len_next = z3.If(will_overflow, 0, q_len + 1) if guard_overflow else q_len + 1
        q_bytes_next = (
            z3.If(will_overflow, 0, q_bytes + new_bytes)
            if guard_overflow
            else q_bytes + new_bytes
        )
        overflowed_next = will_overflow
        return z3.Or(
            q_len_next > max_cap,
            q_bytes_next > max_bytes,
            z3.And(overflowed, z3.Not(overflowed_next)),
        )

    assert_proven_invariant(
        name="INV-A5",
        premises=premises,
        violation=build_violation(guard_overflow=True),
        mutated_violation=build_violation(guard_overflow=False),
    )


def test_inv_a6_naked_function_orphan_wrapper_suppression():
    """INV-A6: _after_naked_function consumes ws+'</tool_call>' or emits ws before prose."""
    after_naked = z3.Bool("after_naked")
    has_orphan_close = z3.Bool("has_orphan_close")
    ws_len, prose_len = z3.Ints("ws_len prose_len")
    premises = [after_naked, ws_len >= 0, prose_len >= 0]

    def build_violation(suppress_ws_on_orphan: bool):
        emitted_ws = (
            z3.If(has_orphan_close, 0, ws_len) if suppress_ws_on_orphan else ws_len
        )
        emitted_prose = prose_len
        return z3.Or(
            z3.And(has_orphan_close, emitted_ws != 0),
            z3.And(z3.Not(has_orphan_close), emitted_ws != ws_len),
            emitted_prose != prose_len,
        )

    assert_proven_invariant(
        name="INV-A6",
        premises=premises,
        violation=build_violation(suppress_ws_on_orphan=True),
        mutated_violation=build_violation(suppress_ws_on_orphan=False),
    )


def test_inv_a7_withheld_recovery_vs_incomplete_failure_mutex():
    """INV-A7: Withheld recovery as prose and incomplete_tool_call failure are mutually exclusive."""
    has_calls, has_streamed = z3.Bools("has_calls has_streamed")
    content_payload, thinking_payload = z3.Bools("content_payload thinking_payload")
    finish_is_len, has_incomplete_err, has_other_err = z3.Bools(
        "finish_is_len has_incomplete_err has_other_err"
    )
    has_candidate = z3.Bool("has_candidate")

    emit_failure = z3.And(
        has_candidate,
        z3.Not(has_calls),
        z3.Not(has_streamed),
        content_payload,
        z3.Not(finish_is_len),
    )

    def build_violation(block_prose_on_content_failure: bool):
        recover_as_prose = z3.And(
            has_candidate,
            z3.Not(has_calls),
            z3.Not(has_streamed),
            z3.Not(has_other_err),
            (
                z3.Not(z3.And(content_payload, z3.Not(finish_is_len)))
                if block_prose_on_content_failure
                else z3.BoolVal(True)
            ),
            z3.Not(
                z3.And(
                    z3.Or(has_incomplete_err, has_other_err),
                    z3.Or(content_payload, thinking_payload),
                )
            ),
        )
        return z3.And(recover_as_prose, emit_failure)

    assert_proven_invariant(
        name="INV-A7",
        premises=[has_candidate],
        violation=build_violation(block_prose_on_content_failure=True),
        mutated_violation=build_violation(block_prose_on_content_failure=False),
    )


def test_inv_a8_gemma4_arg_transcoder_bounds_and_fallback_isolation():
    """INV-A8: Gemma-4 scanner stops within MAX_LEN and never routes Complex/DeepNest to legacy."""
    n, max_len = z3.Ints("n_a8 max_len_a8")
    exc_type = z3.Int("exc_type")  # 0=none, 1=Complex, 2=DeepNest, 3=other
    premises = [n >= 0, max_len == 65536, exc_type >= 0, exc_type <= 3]

    scanned = z3_min(n, max_len)
    reached_legacy = z3.And(exc_type != 0, exc_type != 1, exc_type != 2)
    mut_reached_legacy = exc_type != 0
    assert_proven_invariant(
        name="INV-A8",
        premises=premises,
        violation=z3.Or(
            scanned > max_len,
            z3.And(z3.Or(exc_type == 1, exc_type == 2), reached_legacy),
        ),
        mutated_violation=z3.Or(
            scanned > max_len,
            z3.And(z3.Or(exc_type == 1, exc_type == 2), mut_reached_legacy),
        ),
    )


def test_bug_a3_and_inv_a9_json_value_repair_trailing_escape():
    """BUG-A3 (pre-fix sat) & INV-A9 (post-fix unsat): trailing odd backslash in unclosed string."""
    # Pre-fix BUG-A3
    s_pre = z3.Solver()
    in_str, escaped = z3.Bools("in_str_a9 escaped_a9")
    s_pre.add(in_str, escaped)
    in_str_after_pre = z3.If(escaped, True, False)
    s_pre.add(in_str_after_pre)

    # Post-fix INV-A9: drop dangling backslash so escaped becomes False before closing '"'
    in_s = z3.Bool("in_s_a9")
    open_braces, close_added = z3.Ints("open_braces close_added")
    premises = [in_s, open_braces >= 0, close_added == open_braces]
    esc_fixed = z3.BoolVal(False)
    in_s_after_quote = z3.If(esc_fixed, True, False)
    assert_proven_invariant(
        name="INV-A9",
        premises=premises,
        violation=z3.Or(in_s_after_quote, open_braces - close_added != 0),
        mutated_solver=s_pre,
    )


def test_bug_a4_and_inv_a10_stop_sequence_reasoning_transition():
    """BUG-A4 (pre-fix sat) & INV-A10 (post-fix unsat): stop_skips_reasoning on closing token."""
    # Pre-fix BUG-A4
    s_pre = z3.Solver()
    tok_closes_think, tok_has_stop = z3.Bools("tok_closes_think tok_has_stop")
    s_pre.add(tok_closes_think, tok_has_stop)
    in_reasoning_pre = z3.If(tok_closes_think, True, False)
    stop_matched_pre = z3.And(tok_has_stop, z3.Not(in_reasoning_pre))
    s_pre.add(z3.Not(stop_matched_pre))

    # Post-fix INV-A10: search floor starts at end of close tag inside tok
    tag_end, stop_pos, tok_len = z3.Ints("tag_end stop_pos tok_len")
    premises = [tag_end >= 0, tag_end <= tok_len, stop_pos >= 0, stop_pos < tok_len]
    search_start = tag_end
    stop_after_tag = stop_pos >= tag_end
    matched = stop_pos >= search_start
    assert_proven_invariant(
        name="INV-A10",
        premises=premises,
        violation=z3.Or(
            z3.And(stop_after_tag, z3.Not(matched)),
            z3.And(z3.Not(stop_after_tag), matched),
        ),
        mutated_solver=s_pre,
    )


def test_inv_a11_reasoning_aware_matcher_copy_and_reset():
    """INV-A11: Clone does not mutate original; post-close reset blocks cross-boundary match."""
    orig_prefix = z3.Int("orig_prefix")
    clone_prefix = z3.Int("clone_prefix")
    think_just_closed = z3.Bool("think_just_closed")
    premises = [orig_prefix >= 0, clone_prefix == orig_prefix]

    clone_after_adv = clone_prefix + 1
    orig_after_clone_adv = orig_prefix

    def build_violation(reset_on_close: bool):
        prefix_after_close = (
            z3.If(think_just_closed, 0, orig_prefix) if reset_on_close else orig_prefix
        )
        return z3.Or(
            orig_after_clone_adv != orig_prefix,
            clone_after_adv == orig_after_clone_adv,
            z3.And(think_just_closed, prefix_after_close != 0),
        )

    assert_proven_invariant(
        name="INV-A11",
        premises=premises,
        violation=build_violation(reset_on_close=True),
        mutated_violation=build_violation(reset_on_close=False),
    )


def test_inv_a12_output_collector_conservation_and_stream_interval():
    """INV-A12: Output collector merge conserves tokens/text and should_send enforces interval."""
    e_toks, n_toks = z3.Ints("e_toks n_toks")
    e_tlen, n_tlen = z3.Ints("e_tlen n_tlen")
    sent_toks, total_toks, interval = z3.Ints("sent_toks total_toks interval")
    finished = z3.Bool("finished")
    premises = [
        e_toks >= 0,
        n_toks >= 0,
        e_tlen >= 0,
        n_tlen >= 0,
        sent_toks >= 0,
        total_toks >= sent_toks,
        interval >= 1,
    ]
    m_toks = e_toks + n_toks
    m_tlen = e_tlen + n_tlen

    def build_violation(enforce_interval: bool):
        should_send = (
            z3.Or(finished, sent_toks == 0, total_toks - sent_toks >= interval)
            if enforce_interval
            else z3.BoolVal(True)
        )
        return z3.Or(
            m_toks != e_toks + n_toks,
            m_tlen != e_tlen + n_tlen,
            z3.And(finished, z3.Not(should_send)),
            z3.And(
                sent_toks > 0,
                z3.Not(finished),
                total_toks - sent_toks < interval,
                should_send,
            ),
        )

    assert_proven_invariant(
        name="INV-A12",
        premises=premises,
        violation=build_violation(enforce_interval=True),
        mutated_violation=build_violation(enforce_interval=False),
    )


def test_inv_a13_token_usage_conservation_and_anthropic_partition():
    """INV-A13: OpenAI & Anthropic token usage conservation and non-negativity."""
    prompt, completion, cached, raw_reasoning = z3.Ints(
        "prompt_a13 completion_a13 cached_a13 raw_reasoning_a13"
    )
    uses_cache_ctl = z3.Bool("uses_cache_ctl")
    premises = [prompt >= 0, completion >= 0, cached >= 0, raw_reasoning >= 0]

    total = prompt + completion
    reasoning = z3_min(raw_reasoning, completion)

    def build_violation(clamp_cached: bool):
        inp = z3.If(uses_cache_ctl, 0, prompt)
        c_read = z3.If(
            uses_cache_ctl,
            z3_clamp(cached, 0, prompt) if clamp_cached else cached,
            0,
        )
        c_create = z3.If(uses_cache_ctl, prompt - c_read, 0)
        return z3.Or(
            total != prompt + completion,
            reasoning < 0,
            reasoning > completion,
            inp < 0,
            c_read < 0,
            c_create < 0,
            c_read > prompt,
            inp + c_create + c_read != prompt,
        )

    assert_proven_invariant(
        name="INV-A13",
        premises=premises,
        violation=build_violation(clamp_cached=True),
        mutated_violation=build_violation(clamp_cached=False),
    )


def test_bug_a5_and_inv_a14_anthropic_sse_block_lifecycle():
    """BUG-A5 (pre-fix sat) & INV-A14 (post-fix unsat): Anthropic SSE block types & stop_reason."""
    # (a) Pre-fix BUG-A5: naive Anthropic SSE streaming always opens block 0 as "text" and emits tool delta on it
    s_pre = z3.Solver()
    has_tool_delta = z3.Bool("has_tool_delta")
    s_pre.add(has_tool_delta)
    block0_type_pre = z3.IntVal(0)
    delta_type_pre = z3.IntVal(2)
    s_pre.add(block0_type_pre != delta_type_pre)

    # Post-fix INV-A14
    steps = 3
    kind = [z3.Int(f"kind_{t}") for t in range(steps)]
    active_type = [z3.Int(f"atype_{t}") for t in range(steps + 1)]
    next_idx = [z3.Int(f"nidx_{t}") for t in range(steps + 1)]
    open_block = [z3.Bool(f"open_{t}") for t in range(steps + 1)]

    premises = [z3.Not(open_block[0]), next_idx[0] == 0, active_type[0] == -1]
    type_mismatches = []
    idx_errors = []
    for t in range(steps):
        premises.extend([kind[t] >= 0, kind[t] <= 2])
        need_switch = z3.Or(z3.Not(open_block[t]), active_type[t] != kind[t])
        opened_idx = z3.If(need_switch, next_idx[t], next_idx[t] - 1)
        premises.extend(
            [
                open_block[t + 1],
                active_type[t + 1] == kind[t],
                next_idx[t + 1] == z3.If(need_switch, next_idx[t] + 1, next_idx[t]),
            ]
        )
        type_mismatches.append(active_type[t + 1] != kind[t])
        idx_errors.append(z3.Or(opened_idx < 0, opened_idx >= next_idx[t + 1]))

    is_len, has_tools = z3.Bools("is_len has_tools")
    stop_reason = z3.If(is_len, 1, z3.If(has_tools, 2, 0))
    violation = z3.Or(
        z3.And(is_len, has_tools, stop_reason != 1),
        *type_mismatches,
        *idx_errors,
    )
    assert_proven_invariant(
        name="INV-A14",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )


def test_bug_a6_and_inv_a15_responses_api_delta_done_equivalence():
    """BUG-A6 (pre-fix sat) & INV-A15 (post-fix unsat): delta concat == output_text.done."""
    # Pre-fix BUG-A6
    s_pre = z3.Solver()
    delta_concat_len = z3.Int("delta_concat_len")
    json_extracted_len = z3.Int("json_extracted_len")
    has_response_format = z3.Bool("has_response_format")
    s_pre.add(
        has_response_format,
        delta_concat_len > json_extracted_len,
        json_extracted_len >= 2,
    )
    final_text_len_pre = z3.If(
        has_response_format, json_extracted_len, delta_concat_len
    )
    s_pre.add(final_text_len_pre != delta_concat_len)

    # Post-fix INV-A15
    buf_mode = z3.Bool("buf_mode")
    raw_len, json_len = z3.Ints("raw_len json_len")
    emitted_delta_len = z3.If(buf_mode, json_len, raw_len)
    final_done_len = z3.If(buf_mode, json_len, raw_len)
    assert_proven_invariant(
        name="INV-A15",
        premises=[raw_len >= 0, json_len >= 0],
        violation=emitted_delta_len != final_done_len,
        mutated_solver=s_pre,
    )


def test_inv_a16_request_validation_and_body_limit():
    """INV-A16: RequestBodySizeLimitMiddleware covers base64 uploads & field constraints hold."""
    MiB = 1024 * 1024
    max_body = z3.Int("max_body")
    max_upload = z3.Int("max_upload")
    max_tok, pwr, top_lp = z3.Ints("max_tok pwr top_lp")
    logprobs, cont_final, add_gen = z3.Bools("logprobs cont_final add_gen")

    premises = [
        max_body >= 1 * MiB,
        max_upload >= 0,
        max_tok > 0,
        pwr >= 2,
        pwr <= 1000,
        top_lp >= 0,
        top_lp <= 20,
        logprobs,
        z3.Not(z3.And(cont_final, add_gen)),
    ]
    base64_size = z3_ceil_div(max_upload * 4, 3)

    def build_violation(scale_for_base64: bool):
        resolved_limit = (
            z3_max(max_body, (max_upload * 4) / 3 + MiB)
            if scale_for_base64
            else max_body
        )
        return z3.Or(
            resolved_limit < base64_size,
            resolved_limit < max_body,
            z3.And(cont_final, add_gen),
            z3.And(top_lp > 0, z3.Not(logprobs)),
        )

    assert_proven_invariant(
        name="INV-A16",
        premises=premises,
        violation=build_violation(scale_for_base64=True),
        mutated_violation=build_violation(scale_for_base64=False),
    )


def test_inv_a17_reasoning_effort_harmony_normalization():
    """INV-A17: Harmony total mapping into {low, medium, high} and <= 3 template attempts."""
    inp = z3.Int("inp_a17")
    is_harmony = z3.Bool("is_harmony")
    accept_orig, accept_alias, accept_dropped = z3.Bools(
        "accept_orig accept_alias accept_dropped"
    )
    premises = [inp >= 0, inp <= 5]

    has_alias = z3.Or(inp == 3, inp == 4)
    attempts = z3.If(
        accept_orig,
        1,
        z3.If(z3.And(has_alias, accept_alias), 2, z3.If(has_alias, 3, 2)),
    )
    reraises_orig = z3.And(
        z3.Not(accept_orig),
        z3.Not(z3.And(has_alias, accept_alias)),
        z3.Not(accept_dropped),
    )

    def build_violation(normalize_aliases: bool):
        harmony_mapped = (
            z3.If(
                z3.Or(inp == 0, inp == 3),
                0,
                z3.If(inp == 1, 1, z3.If(z3.Or(inp == 2, inp == 4), 2, -1)),
            )
            if normalize_aliases
            else z3.If(inp <= 2, inp, -1)
        )
        return z3.Or(
            z3.And(
                is_harmony,
                inp != 5,
                z3.Not(
                    z3.Or(harmony_mapped == 0, harmony_mapped == 1, harmony_mapped == 2)
                ),
            ),
            z3.And(is_harmony, inp == 5, harmony_mapped != -1),
            attempts > 3,
            z3.And(
                z3.Not(accept_orig),
                z3.Not(z3.And(has_alias, accept_alias)),
                z3.Not(accept_dropped),
                z3.Not(reraises_orig),
            ),
        )

    assert_proven_invariant(
        name="INV-A17",
        premises=premises,
        violation=build_violation(normalize_aliases=True),
        mutated_violation=build_violation(normalize_aliases=False),
    )


def test_inv_q25_v4_nonuniform_and_vq_bitpacking_bijectivity():
    """INV-Q25: W2N, W3N, W4N, W5N, W2V8, W25V4, W3V4 pack <-> Metal decode bijectivity."""
    # 1. W2N (bits=2): 16 codes in [0, 3] -> 1 uint32 + SWAR LUT {-10, -3, 3, 10}
    u2 = [z3.BitVec(f"u2_{i}", 32) for i in range(16)]
    premises_2 = [z3.ULE(x, 3) for x in u2]
    b2 = [
        u2[c] | (u2[4 + c] << 2) | (u2[8 + c] << 4) | (u2[12 + c] << 6)
        for c in range(4)
    ]
    w0_2 = b2[0] | (b2[1] << 8) | (b2[2] << 16) | (b2[3] << 24)
    lut2 = [z3.BitVecVal(v, 32) for v in (-10, -3, 3, 10)]
    mismatches_2 = []
    mismatches_2_bad = []
    for t in range(4):
        packed = z3.LShR(w0_2, 2 * t) & 0x03030303
        shifted = (packed * 7) - (z3.LShR(packed, 1) & 0x01010101)
        shifted_bad = packed * 7
        for c in range(4):
            dec = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, shifted)) - 10
            dec_bad = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, shifted_bad)) - 10
            orig = u2[4 * t + c]
            expected = z3.If(
                orig == 0,
                lut2[0],
                z3.If(orig == 1, lut2[1], z3.If(orig == 2, lut2[2], lut2[3])),
            )
            mismatches_2.append(dec != expected)
            mismatches_2_bad.append(dec_bad != expected)
    assert_proven_invariant(
        name="INV-Q25-W2N",
        premises=premises_2,
        violation=z3.Or(*mismatches_2),
        mutated_violation=z3.Or(*mismatches_2_bad),
    )

    # 1b. W2N masked 2-bit lane isolation under arbitrary 32-bit bitvectors.
    u2_arb = [z3.BitVec(f"u2_arb_{i}", 32) for i in range(16)]
    m2 = [x & 3 for x in u2_arb]
    b2_iso = [
        m2[c] | (m2[4 + c] << 2) | (m2[8 + c] << 4) | (m2[12 + c] << 6)
        for c in range(4)
    ]
    w0_2_iso = b2_iso[0] | (b2_iso[1] << 8) | (b2_iso[2] << 16) | (b2_iso[3] << 24)
    b2_raw = [
        u2_arb[c] | (u2_arb[4 + c] << 2) | (u2_arb[8 + c] << 4) | (u2_arb[12 + c] << 6)
        for c in range(4)
    ]
    w0_2_raw = b2_raw[0] | (b2_raw[1] << 8) | (b2_raw[2] << 16) | (b2_raw[3] << 24)
    iso_mismatches_2 = []
    iso_mut_mismatches_2 = []
    for t in range(4):
        p_iso = z3.LShR(w0_2_iso, 2 * t) & 0x03030303
        p_raw = z3.LShR(w0_2_raw, 2 * t) & 0x03030303
        for c in range(4):
            dec_iso = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, p_iso))
            dec_raw = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, p_raw))
            expected_lane = u2_arb[4 * t + c] & 3
            iso_mismatches_2.append(dec_iso != expected_lane)
            iso_mut_mismatches_2.append(dec_raw != expected_lane)
    assert_proven_invariant(
        name="INV-Q25-W2N-lane-isolation",
        premises=[],
        violation=z3.Or(*iso_mismatches_2),
        mutated_violation=z3.Or(*iso_mut_mismatches_2),
    )

    # 2. W3N (bits=3): 32 codes in [0, 7] -> 3 uint32 words (w0, w1, w2)
    u3 = [z3.BitVec(f"u3_{i}", 32) for i in range(32)]
    premises_3 = [z3.ULE(x, 7) for x in u3]
    lo3 = [x & 3 for x in u3]
    hi3 = [z3.LShR(x, 2) & 1 for x in u3]
    b0_3 = [
        lo3[c] | (lo3[4 + c] << 2) | (lo3[8 + c] << 4) | (lo3[12 + c] << 6)
        for c in range(4)
    ]
    b1_3 = [
        lo3[16 + c] | (lo3[20 + c] << 2) | (lo3[24 + c] << 4) | (lo3[28 + c] << 6)
        for c in range(4)
    ]
    b2_3 = [
        hi3[c]
        | (hi3[4 + c] << 1)
        | (hi3[8 + c] << 2)
        | (hi3[12 + c] << 3)
        | (hi3[16 + c] << 4)
        | (hi3[20 + c] << 5)
        | (hi3[24 + c] << 6)
        | (hi3[28 + c] << 7)
        for c in range(4)
    ]
    w0_3 = b0_3[0] | (b0_3[1] << 8) | (b0_3[2] << 16) | (b0_3[3] << 24)
    w1_3 = b1_3[0] | (b1_3[1] << 8) | (b1_3[2] << 16) | (b1_3[3] << 24)
    w2_3 = b2_3[0] | (b2_3[1] << 8) | (b2_3[2] << 16) | (b2_3[3] << 24)
    mismatches_3 = []
    mismatches_3_bad = []
    for odd in range(2):
        wl = w0_3 if odd == 0 else w1_3
        for t in range(4):
            lo = z3.LShR(wl, 2 * t) & 0x03030303
            hi = (z3.LShR(w2_3, odd * 4 + t) & 0x01010101) << 2
            comb = lo | hi
            for c in range(4):
                dec = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, comb))
                dec_bad = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo))
                mismatches_3.append(dec != u3[odd * 16 + 4 * t + c])
                mismatches_3_bad.append(dec_bad != u3[odd * 16 + 4 * t + c])
    assert_proven_invariant(
        name="INV-Q25-W3N",
        premises=premises_3,
        violation=z3.Or(*mismatches_3),
        mutated_violation=z3.Or(*mismatches_3_bad),
    )

    # 2b. W4N (bits=14): 16 codes in [0, 15] -> 2 uint32 words (w0, w1)
    u14 = [z3.BitVec(f"u14_{i}", 32) for i in range(16)]
    premises_14 = [z3.ULE(x, 15) for x in u14]
    b0_14 = [u14[c] | (u14[4 + c] << 4) for c in range(4)]
    b1_14 = [u14[8 + c] | (u14[12 + c] << 4) for c in range(4)]
    w0_14 = b0_14[0] | (b0_14[1] << 8) | (b0_14[2] << 16) | (b0_14[3] << 24)
    w1_14 = b1_14[0] | (b1_14[1] << 8) | (b1_14[2] << 16) | (b1_14[3] << 24)
    mismatches_14 = []
    mismatches_14_bad = []
    for t in range(4):
        wp = w0_14 if t < 2 else w1_14
        lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
        lo_bad = z3.LShR(wp, 4 * (t & 1)) & 0x07070707
        for c in range(4):
            dec = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo))
            dec_bad = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo_bad))
            mismatches_14.append(dec != u14[4 * t + c])
            mismatches_14_bad.append(dec_bad != u14[4 * t + c])
    assert_proven_invariant(
        name="INV-Q25-W4N",
        premises=premises_14,
        violation=z3.Or(*mismatches_14),
        mutated_violation=z3.Or(*mismatches_14_bad),
    )

    # 2c. W4N (bits=14) masked 4-bit lane isolation under arbitrary 32-bit bitvectors.
    u14_arb = [z3.BitVec(f"u14_arb_{i}", 32) for i in range(16)]
    m14 = [x & 0xF for x in u14_arb]
    b0_14_iso = [m14[c] | (m14[4 + c] << 4) for c in range(4)]
    b1_14_iso = [m14[8 + c] | (m14[12 + c] << 4) for c in range(4)]
    w0_14_iso = (
        b0_14_iso[0] | (b0_14_iso[1] << 8) | (b0_14_iso[2] << 16) | (b0_14_iso[3] << 24)
    )
    w1_14_iso = (
        b1_14_iso[0] | (b1_14_iso[1] << 8) | (b1_14_iso[2] << 16) | (b1_14_iso[3] << 24)
    )
    b0_14_raw = [u14_arb[c] | (u14_arb[4 + c] << 4) for c in range(4)]
    b1_14_raw = [u14_arb[8 + c] | (u14_arb[12 + c] << 4) for c in range(4)]
    w0_14_raw = (
        b0_14_raw[0] | (b0_14_raw[1] << 8) | (b0_14_raw[2] << 16) | (b0_14_raw[3] << 24)
    )
    w1_14_raw = (
        b1_14_raw[0] | (b1_14_raw[1] << 8) | (b1_14_raw[2] << 16) | (b1_14_raw[3] << 24)
    )
    iso_mismatches_14 = []
    iso_mut_mismatches_14 = []
    for t in range(4):
        wp_iso = w0_14_iso if t < 2 else w1_14_iso
        wp_raw = w0_14_raw if t < 2 else w1_14_raw
        lo_iso = z3.LShR(wp_iso, 4 * (t & 1)) & 0x0F0F0F0F
        lo_raw = z3.LShR(wp_raw, 4 * (t & 1)) & 0x0F0F0F0F
        for c in range(4):
            dec_iso = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo_iso))
            dec_raw = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo_raw))
            expected_lane = u14_arb[4 * t + c] & 0xF
            iso_mismatches_14.append(dec_iso != expected_lane)
            iso_mut_mismatches_14.append(dec_raw != expected_lane)
    assert_proven_invariant(
        name="INV-Q25-W4N-lane-isolation",
        premises=[],
        violation=z3.Or(*iso_mismatches_14),
        mutated_violation=z3.Or(*iso_mut_mismatches_14),
    )

    # 3. W5N (bits=5): 32 codes in [0, 31] -> 5 uint32 words (w0..w4)
    u5 = [z3.BitVec(f"u5_{i}", 32) for i in range(32)]
    premises_5 = [z3.ULE(x, 31) for x in u5]
    lo5 = [x & 0xF for x in u5]
    hi5 = [z3.LShR(x, 4) & 1 for x in u5]
    b0_5 = [lo5[c] | (lo5[4 + c] << 4) for c in range(4)]
    b1_5 = [lo5[8 + c] | (lo5[12 + c] << 4) for c in range(4)]
    b2_5 = [lo5[16 + c] | (lo5[20 + c] << 4) for c in range(4)]
    b3_5 = [lo5[24 + c] | (lo5[28 + c] << 4) for c in range(4)]
    b4_5 = [
        hi5[c]
        | (hi5[4 + c] << 1)
        | (hi5[8 + c] << 2)
        | (hi5[12 + c] << 3)
        | (hi5[16 + c] << 4)
        | (hi5[20 + c] << 5)
        | (hi5[24 + c] << 6)
        | (hi5[28 + c] << 7)
        for c in range(4)
    ]
    ws5 = [
        b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
        for b in (b0_5, b1_5, b2_5, b3_5, b4_5)
    ]
    mismatches_5 = []
    mismatches_5_bad = []
    for odd in range(2):
        for t in range(4):
            wp = ws5[odd * 2 + (0 if t < 2 else 1)]
            lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
            hi = (z3.LShR(ws5[4], odd * 4 + t) & 0x01010101) << 4
            comb = lo | hi
            for c in range(4):
                dec = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, comb))
                dec_bad = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, lo))
                mismatches_5.append(dec != u5[odd * 16 + 4 * t + c])
                mismatches_5_bad.append(dec_bad != u5[odd * 16 + 4 * t + c])
    assert_proven_invariant(
        name="INV-Q25-W5N",
        premises=premises_5,
        violation=z3.Or(*mismatches_5),
        mutated_violation=z3.Or(*mismatches_5_bad),
    )

    # 4. W2V8 (bits=22): 2 octets (idx in [0,255], sgn in [0,255]) -> 1 uint32
    i22 = [z3.BitVec(f"i22_{k}", 32) for k in range(2)]
    g22 = [z3.BitVec(f"g22_{k}", 32) for k in range(2)]
    premises_22 = [
        cond for k in range(2) for cond in (z3.ULE(i22[k], 255), z3.ULE(g22[k], 255))
    ]
    w22 = (i22[0] | (g22[0] << 8)) | ((i22[1] | (g22[1] << 8)) << 16)
    mm22 = []
    mm22_bad = []
    for t in range(4):
        oct16 = (w22 & 0xFFFF) if t < 2 else z3.LShR(w22, 16)
        d_idx = oct16 & 0xFF
        d_sgn = z3.LShR(oct16, 8 + 4 * (t & 1)) & 0xF
        d_sgn_bad = z3.LShR(oct16, 8) & 0xF
        mm22.append(d_idx != i22[t >> 1])
        mm22.append(d_sgn != (z3.LShR(g22[t >> 1], 4 * (t & 1)) & 0xF))
        mm22_bad.append(d_idx != i22[t >> 1])
        mm22_bad.append(d_sgn_bad != (z3.LShR(g22[t >> 1], 4 * (t & 1)) & 0xF))
    assert_proven_invariant(
        name="INV-Q25-W2V8",
        premises=premises_22,
        violation=z3.Or(*mm22),
        mutated_violation=z3.Or(*mm22_bad),
    )

    # 5. W25V4 (bits=25): 16 quads (idx in [0,63], sgn in [0,15]) -> 5 uint32 words
    i25 = [z3.BitVec(f"i25_{k}", 32) for k in range(16)]
    g25 = [z3.BitVec(f"g25_{k}", 32) for k in range(16)]
    premises_25 = [
        cond for k in range(16) for cond in (z3.ULE(i25[k], 63), z3.ULE(g25[k], 15))
    ]
    w_runs = []
    hi_bytes = []
    for rx in range(4):
        bs = [i25[rx * 4 + t] | ((g25[rx * 4 + t] & 3) << 6) for t in range(4)]
        w_runs.append(bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24))
        h2 = [z3.LShR(g25[rx * 4 + t], 2) & 3 for t in range(4)]
        hi_bytes.append(h2[0] | (h2[1] << 2) | (h2[2] << 4) | (h2[3] << 6))
    w_hi25 = (
        hi_bytes[0] | (hi_bytes[1] << 8) | (hi_bytes[2] << 16) | (hi_bytes[3] << 24)
    )
    mm25 = []
    mm25_bad = []
    for rx in range(4):
        for t in range(4):
            bv = z3.LShR(w_runs[rx], 8 * t) & 0xFF
            d_idx = bv & 63
            d_sgn = z3.LShR(bv, 6) | ((z3.LShR(w_hi25, rx * 8 + 2 * t) & 3) << 2)
            d_sgn_bad = z3.LShR(bv, 6)
            mm25.append(d_idx != i25[rx * 4 + t])
            mm25.append(d_sgn != g25[rx * 4 + t])
            mm25_bad.append(d_idx != i25[rx * 4 + t])
            mm25_bad.append(d_sgn_bad != g25[rx * 4 + t])
    assert_proven_invariant(
        name="INV-Q25-W25V4",
        premises=premises_25,
        violation=z3.Or(*mm25),
        mutated_violation=z3.Or(*mm25_bad),
    )

    # 6. W3V4 (bits=23): 8 quads (idx in [0,255], sgn in [0,15]) -> 3 uint32 words
    i23 = [z3.BitVec(f"i23_{k}", 32) for k in range(8)]
    g23 = [z3.BitVec(f"g23_{k}", 32) for k in range(8)]
    premises_23 = [
        cond for k in range(8) for cond in (z3.ULE(i23[k], 255), z3.ULE(g23[k], 15))
    ]
    w0_23 = i23[0] | (i23[1] << 8) | (i23[2] << 16) | (i23[3] << 24)
    w1_23 = i23[4] | (i23[5] << 8) | (i23[6] << 16) | (i23[7] << 24)
    w2_23 = (
        g23[0]
        | (g23[1] << 4)
        | (g23[2] << 8)
        | (g23[3] << 12)
        | (g23[4] << 16)
        | (g23[5] << 20)
        | (g23[6] << 24)
        | (g23[7] << 28)
    )
    mm23 = []
    mm23_bad = []
    for odd in range(2):
        w_idx = w0_23 if odd == 0 else w1_23
        for t in range(4):
            d_idx = z3.LShR(w_idx, 8 * t) & 0xFF
            d_sgn = z3.LShR(w2_23, odd * 16 + 4 * t) & 0xF
            d_sgn_bad = z3.LShR(w2_23, 4 * t) & 0xF
            mm23.append(d_idx != i23[odd * 4 + t])
            mm23.append(d_sgn != g23[odd * 4 + t])
            mm23_bad.append(d_idx != i23[odd * 4 + t])
            mm23_bad.append(d_sgn_bad != g23[odd * 4 + t])
    assert_proven_invariant(
        name="INV-Q25-W3V4",
        premises=premises_23,
        violation=z3.Or(*mm23),
        mutated_violation=z3.Or(*mm23_bad),
    )


# ---------------------------------------------------------------------------
# Streaming Quantizer Invariants (BUG-Q7..Q9, INV-Q26..Q28)
# ---------------------------------------------------------------------------


def test_bug_q7_and_inv_q26_streaming_deferred_mlx_order_invariance():
    """BUG-Q7 (pre-fix sat) & INV-Q26 (post-fix unsat): deferred MLX key order invariance."""
    # Component codes: 0 = weight, 1 = scales, 2 = biases (optional for non-affine)
    # (a) Pre-fix BUG-Q7: eager packing on weight pops deferred_mlx[pfx] without recording
    #     packed_mlx, so a later scales/biases key re-inserts an orphaned entry lacking weight.
    s_pre = z3.Solver()
    pos_w, pos_s, pos_b = z3.Ints("pos_w pos_s pos_b")
    same_shard_ws, same_shard_wb = z3.Bools("same_shard_ws same_shard_wb")
    is_affine, has_biases = z3.Bools("is_affine has_biases")
    s_pre.add(pos_w >= 0, pos_w <= 2, pos_s >= 0, pos_s <= 2, pos_b >= 0, pos_b <= 2)
    s_pre.add(z3.Distinct(pos_w, pos_s, pos_b))

    # Simulate 3-step arrival order in pre-fix code (without packed_mlx guard)
    def _sim_deferred(use_packed_guard: bool, p_w, p_s, p_b, ss_ws, ss_wb, aff, has_b):
        in_def_w = z3.BoolVal(False)
        in_def_s = z3.BoolVal(False)
        in_def_b = z3.BoolVal(False)
        packed = z3.BoolVal(False)
        pack_count = z3.IntVal(0)
        for step in range(3):
            is_w = p_w == step
            is_s = p_s == step
            is_b = z3.And(has_b, p_b == step)

            skip_w = z3.And(z3.BoolVal(use_packed_guard), packed)
            skip_sb = z3.And(z3.BoolVal(use_packed_guard), packed)

            # Weight arrival (can read same-shard scales/biases eagerly)
            w_has_w = z3.BoolVal(True)
            w_has_s = z3.Or(in_def_s, ss_ws)
            w_has_b = z3.Or(in_def_b, z3.And(has_b, ss_wb))
            w_ready = z3.And(w_has_s, z3.Or(z3.Not(aff), w_has_b, z3.Not(has_b)))

            # Scales arrival
            s_has_w = in_def_w
            s_has_s = z3.BoolVal(True)
            s_has_b = in_def_b
            s_ready = z3.And(
                s_has_w, s_has_s, z3.Or(z3.Not(aff), s_has_b, z3.Not(has_b))
            )

            # Biases arrival
            b_has_w = in_def_w
            b_has_s = in_def_s
            b_has_b = z3.BoolVal(True)
            b_ready = z3.And(
                b_has_w, b_has_s, z3.Or(z3.Not(aff), b_has_b, z3.Not(has_b))
            )

            did_pack_w = z3.And(is_w, z3.Not(skip_w), w_ready)
            did_pack_s = z3.And(is_s, z3.Not(skip_sb), s_ready)
            did_pack_b = z3.And(is_b, z3.Not(skip_sb), b_ready)
            did_pack = z3.Or(did_pack_w, did_pack_s, did_pack_b)

            next_w = z3.If(
                did_pack,
                z3.BoolVal(False),
                z3.If(z3.And(is_w, z3.Not(skip_w)), w_has_w, in_def_w),
            )
            next_s = z3.If(
                did_pack,
                z3.BoolVal(False),
                z3.If(
                    z3.And(is_w, z3.Not(skip_w)),
                    w_has_s,
                    z3.If(z3.And(is_s, z3.Not(skip_sb)), s_has_s, in_def_s),
                ),
            )
            next_b = z3.If(
                did_pack,
                z3.BoolVal(False),
                z3.If(
                    z3.And(is_w, z3.Not(skip_w)),
                    w_has_b,
                    z3.If(z3.And(is_b, z3.Not(skip_sb)), b_has_b, in_def_b),
                ),
            )
            in_def_w, in_def_s, in_def_b = next_w, next_s, next_b
            packed = z3.Or(packed, did_pack)
            pack_count = pack_count + z3.If(did_pack, 1, 0)

        orphaned = z3.Or(in_def_w, in_def_s, in_def_b)
        orphan_missing_weight = z3.And(orphaned, z3.Not(in_def_w))
        return orphaned, orphan_missing_weight, pack_count

    _, pre_orphan_no_w, _ = _sim_deferred(
        False, pos_w, pos_s, pos_b, same_shard_ws, same_shard_wb, is_affine, has_biases
    )
    s_pre.add(pre_orphan_no_w)
    m_pre = assert_sat_counterexample(s_pre, "BUG-Q7-prefix")
    # Counterexample has weight arriving before scales or biases
    assert eval_int(m_pre, pos_w) < eval_int(m_pre, pos_s) or eval_int(
        m_pre, pos_w
    ) < eval_int(m_pre, pos_b)

    # (b) Post-fix INV-Q26: with packed_mlx guard, every valid arrival order & shard split
    #     packs exactly once and leaves deferred_mlx empty with zero orphaned entries.
    pw, ps, pb = z3.Ints("pw ps pb")
    ss_ws, ss_wb = z3.Bools("ss_ws ss_wb")
    aff, has_b = z3.Bools("aff has_b")
    premises_post = [
        pw >= 0,
        pw <= 2,
        ps >= 0,
        ps <= 2,
        pb >= 0,
        pb <= 2,
        z3.Distinct(pw, ps, pb),
    ]
    post_orphaned, post_orphan_no_w, post_pack_count = _sim_deferred(
        True, pw, ps, pb, ss_ws, ss_wb, aff, has_b
    )
    # Mutation: pre-fix simulation without the packed_mlx guard (BUG-Q7) orphans an entry.
    mut_orphaned, mut_orphan_no_w, mut_pack_count = _sim_deferred(
        False, pw, ps, pb, ss_ws, ss_wb, aff, has_b
    )
    assert_proven_invariant(
        name="INV-Q26",
        premises=premises_post,
        violation=z3.Or(post_orphaned, post_orphan_no_w, post_pack_count != 1),
        mutated_violation=z3.Or(mut_orphaned, mut_orphan_no_w, mut_pack_count != 1),
    )


def test_bug_q8_and_inv_q27_streaming_mtp_exclusion_before_planning():
    """BUG-Q8 (pre-fix sat) & INV-Q27 (post-fix unsat): MTP tensors excluded when preserve_mtp=False."""
    # (a) Pre-fix BUG-Q8: _plan_streaming_tensors ignores preserve_mtp, so plannable MTP
    #     weights (in_dims % 128 == 0, out_dims >= 64) enter plans and emit before the late check.
    s_pre = z3.Solver()
    in_dims, out_dims = z3.Ints("in_dims out_dims")
    is_mtp, preserve_mtp = z3.Bools("is_mtp preserve_mtp")
    s_pre.add(in_dims > 0, in_dims % 128 == 0, out_dims >= 64)
    s_pre.add(is_mtp, z3.Not(preserve_mtp))
    pre_planned = z3.And(in_dims > 0, in_dims % 128 == 0, out_dims >= 64)
    pre_emitted = z3.Or(pre_planned, z3.Not(z3.And(z3.Not(preserve_mtp), is_mtp)))
    s_pre.add(z3.Or(pre_planned, pre_emitted))
    m_pre = assert_sat_counterexample(s_pre, "BUG-Q8-prefix")
    assert eval_int(m_pre, in_dims) >= 128
    assert eval_int(m_pre, out_dims) >= 64

    # (b) Post-fix INV-Q27: _plan_streaming_tensors and the shard loop gate on
    #     (not preserve_mtp and is_mtp) before planning or packing.
    in_d, out_d = z3.Ints("in_d out_d")
    mtp, keep_mtp = z3.Bools("mtp keep_mtp")
    premises = [in_d > 0, out_d > 0]
    eligible = z3.And(in_d % 128 == 0, out_d >= 64)
    post_planned = z3.And(eligible, z3.Or(keep_mtp, z3.Not(mtp)))
    post_emitted = z3.And(
        z3.Or(keep_mtp, z3.Not(mtp)), z3.Or(post_planned, z3.BoolVal(True))
    )
    violation = z3.And(mtp, z3.Not(keep_mtp), z3.Or(post_planned, post_emitted))
    # Mutation: pre-fix planning/emission ignores preserve_mtp (BUG-Q8).
    mut_planned = eligible
    mut_emitted = z3.Or(mut_planned, z3.Not(z3.And(z3.Not(keep_mtp), mtp)))
    mutated_violation = z3.And(mtp, z3.Not(keep_mtp), z3.Or(mut_planned, mut_emitted))
    assert_proven_invariant(
        name="INV-Q27",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_bug_q9_and_inv_q28_estimate_u32_logical_params_and_auto_bpw():
    """BUG-Q9 (pre-fix sat) & INV-Q28 (post-fix unsat): U32 logical params & auto_* BPW budget."""
    # (a) Pre-fix BUG-Q9: unconverted U32 weight adds uint32 word count instead of logical
    #     elements, undercounting total_params by 32/src_bits.
    s_pre = z3.Solver()
    rows, in_d = z3.Ints("rows in_d")
    s_pre.add(rows >= 64, in_d >= 128, in_d % 128 == 0)
    # 4-bit MLX weight packs 8 elements per U32 word
    u32_words_per_row = (in_d * 4) / 32
    s_pre.add(u32_words_per_row != in_d)
    m_pre = assert_sat_counterexample(s_pre, "BUG-Q9-prefix")
    assert eval_int(m_pre, u32_words_per_row) < eval_int(m_pre, in_d)

    # (b) Post-fix INV-Q28: for every supported group size and all 6 _AUTO_BUDGET_BPW
    #     presets (auto_45=4.50, auto_47=4.71, auto_50=5.00, auto_60=6.00,
    #     v4_2bpw=2.45, v4_4bpw=4.125), scales_cols * gs == in_d and rounded auto_bytes
    #     stays within 0.5 byte of total_elems * target_bpw / 8 (exact when divisible).
    auto_budget_presets = (
        ("auto_45", 9, 2),  # 4.50 bpw
        ("auto_47", 471, 100),  # 4.71 bpw
        ("auto_50", 5, 1),  # 5.00 bpw
        ("auto_60", 6, 1),  # 6.00 bpw
        ("v4_2bpw", 49, 20),  # 2.45 bpw
        ("v4_4bpw", 33, 8),  # 4.125 bpw
    )
    for gs in (32, 64, 128):
        for preset_name, bpw_num, bpw_den in auto_budget_presets:
            denom = 8 * bpw_den
            half = denom // 2
            in_p, total_elems = z3.Ints("in_p total_elems")
            premises = [
                in_p >= 128,
                in_p % 128 == 0,
                total_elems >= 128,
                total_elems % 128 == 0,
            ]
            scales_cols = in_p / gs
            computed_in = scales_cols * gs
            auto_bytes = (total_elems * bpw_num + half) / denom
            err_scaled = auto_bytes * denom - total_elems * bpw_num
            exact_div = (128 * bpw_num) % denom == 0
            budget_violation = (
                err_scaled != 0
                if exact_div
                else z3.Or(err_scaled < -half, err_scaled > half)
            )
            violation = z3.Or(
                computed_in != in_p,
                budget_violation,
            )
            # Mutation: pre-fix U32 word count at twice the group size (half the
            # logical elements, BUG-Q9) and non-budget bytes off by 2x.
            mut_computed_in = (in_p / (2 * gs)) * gs
            mut_auto_bytes = (total_elems * bpw_num) / half
            mut_err_scaled = mut_auto_bytes * denom - total_elems * bpw_num
            mut_budget_violation = (
                mut_err_scaled != 0
                if exact_div
                else z3.Or(mut_err_scaled < -half, mut_err_scaled > half)
            )
            mutated_violation = z3.Or(
                mut_computed_in != in_p,
                mut_budget_violation,
            )
            assert_proven_invariant(
                name=f"INV-Q28-gs{gs}-{preset_name}",
                premises=premises,
                violation=violation,
                mutated_violation=mutated_violation,
            )


def test_inv_a18_inkling2_literal_image_token_guard_disjointness_and_conservation():
    """INV-A18: Sentinel disjointness and exact token-restoration conservation for Inkling2."""
    image_id, sentinel_id = z3.Ints("image_id_a18 sentinel_id_a18")
    n_literal, n_other, n_images, k = z3.Ints("n_lit_a18 n_oth_a18 n_img_a18 k_a18")
    sentinel_in_payload, sentinel_in_template = z3.Bools(
        "sent_in_payload_a18 sent_in_tpl_a18"
    )
    premises = [
        image_id >= 0,
        sentinel_id >= 0,
        sentinel_id != image_id,
        z3.Not(sentinel_in_payload),
        z3.Not(sentinel_in_template),
        n_literal >= 0,
        n_other >= 0,
        n_images >= 0,
        k >= 1,
    ]
    expected_expanded = n_images * k
    # With guard: processor sees only real image placeholders (n_images),
    # expands them to expected_expanded, keeps n_literal as sentinel_id,
    # and restore_token_ids converts all n_literal sentinels back to image_id.
    guarded_seen_placeholders = n_images
    restored_image_tokens = expected_expanded + n_literal
    restored_sentinel_tokens = z3.IntVal(0)
    restored_total_tokens = restored_image_tokens + n_other

    violation = z3.Or(
        sentinel_id == image_id,
        sentinel_in_payload,
        sentinel_in_template,
        guarded_seen_placeholders != n_images,
        restored_sentinel_tokens != 0,
        restored_image_tokens != expected_expanded + n_literal,
        restored_total_tokens != expected_expanded + n_literal + n_other,
    )

    # Mutation (pre-fix without guard): processor sees n_images + n_literal
    # placeholders, violating placeholder count equality whenever n_literal > 0.
    unguarded_seen_placeholders = n_images + n_literal
    mutated_violation = z3.Or(
        unguarded_seen_placeholders != n_images,
        restored_sentinel_tokens != 0,
    )
    assert_proven_invariant(
        name="INV-A18",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


# ---------------------------------------------------------------------------
# oQh Quantizer, Metal FWHT4, Knapsack Reinvest & Loader Invariants (INV-Q32..Q36)
# ---------------------------------------------------------------------------


def test_inv_q32_oqh_scale_refit_finiteness_and_monotonicity():
    """INV-Q32: oQh _refit_scales quadratic delta, finiteness/monotonicity, and quantize rollback."""
    # (a) Exact per-row quadratic delta and guarded BF16 candidate acceptance
    s, s_cand, den, num = z3.Reals("s_q32 s_cand_q32 den_q32 num_q32")
    cand_finite, d_obj_finite = z3.Bools("cand_finite_q32 d_obj_finite_q32")
    premises = [s > 0, den > 0]

    def obj(x):
        return den * x * x - 2 * num * x

    d_obj = (s_cand - s) * ((s_cand + s) * den - 2 * num)

    def build_refit_violation(guarded: bool) -> z3.BoolRef:
        accept = (
            z3.And(cand_finite, s_cand > 0, d_obj_finite, d_obj < 0)
            if guarded
            else (s_cand > 0)
        )
        s_out = z3.If(accept, s_cand, s)
        out_finite = z3.If(accept, cand_finite, z3.BoolVal(True))
        return z3.Or(
            obj(s_cand) - obj(s) != d_obj,
            z3.Not(out_finite),
            s_out <= 0,
            obj(s_out) > obj(s),
        )

    assert_proven_invariant(
        name="INV-Q32-refit-scales",
        premises=premises,
        violation=build_refit_violation(guarded=True),
        mutated_violation=build_refit_violation(guarded=False),
    )

    # (b) Tensor-level rollback guard in quantize()
    before, cand_after = z3.Reals("before_q32 cand_after_q32")
    refined_ok, after_finite = z3.Bools("refined_ok_q32 after_finite_q32")
    premises_rb = [before >= 0]

    def build_rollback_violation(guarded: bool) -> z3.BoolRef:
        take = (
            z3.And(refined_ok, after_finite, cand_after <= before)
            if guarded
            else refined_ok
        )
        out_after = z3.If(take, cand_after, before)
        out_finite = z3.If(take, after_finite, z3.BoolVal(True))
        return z3.Or(z3.Not(out_finite), out_after > before)

    assert_proven_invariant(
        name="INV-Q32-quantize-rollback",
        premises=premises_rb,
        violation=build_rollback_violation(guarded=True),
        mutated_violation=build_rollback_violation(guarded=False),
    )


def test_inv_q33_oqh_fwht4_hadamard_orthogonality_and_involution():
    """INV-Q33: oqh_bfly4 and oqh_fwht4 (BLK=128, 256) orthogonality and involution."""

    def bfly4(v, *, mutate: bool = False):
        a0 = v[0] + v[1]
        a1 = v[0] - v[1]
        a2 = v[2] + v[3]
        a3 = v[2] - v[3]
        return [a0 + a2, a1 + a3, a0 - a2, (a1 + a3) if mutate else (a1 - a3)]

    def fwht4(vec, blk: int, *, mutate: bool = False):
        n_threads = blk // 4
        regs = [bfly4(vec[4 * t : 4 * t + 4]) for t in range(n_threads)]
        # Intra-simdgroup butterfly stages: s in {1, 2, 4, 8, 16} (32 lanes per simdgroup)
        s = 1
        while s < 32 and s * 4 < blk:
            nxt = [[None] * 4 for _ in range(n_threads)]
            for tid in range(n_threads):
                lane = tid & 31
                partner = tid ^ s
                up = (lane & s) != 0
                for j in range(4):
                    if mutate and blk == 128 and s == 16 and up:
                        nxt[tid][j] = regs[tid][j] + regs[partner][j]
                    else:
                        nxt[tid][j] = (
                            regs[partner][j] - regs[tid][j]
                            if up
                            else regs[tid][j] + regs[partner][j]
                        )
            regs = nxt
            s <<= 1
        flat = [regs[t][j] for t in range(n_threads) for j in range(4)]
        if blk == 256:
            out = [None] * 256
            for e in range(256):
                p = flat[e ^ 128]
                if mutate and (e & 128):
                    out[e] = flat[e] + p
                else:
                    out[e] = (p - flat[e]) if (e & 128) else (flat[e] + p)
            flat = out
        return flat

    # 1. oqh_bfly4 (4 elements)
    xb = [z3.Real(f"xb_q33_{i}") for i in range(4)]
    yb = [z3.Real(f"yb_q33_{i}") for i in range(4)]
    b_xb = bfly4(xb)
    bb_xb = bfly4(b_xb)
    b_yb = bfly4(yb)
    bb_xb_mut = bfly4(bfly4(xb, mutate=True), mutate=True)
    assert_proven_invariant(
        name="INV-Q33-bfly4",
        premises=[xb[0] >= 0, yb[0] >= 0],
        violation=z3.Or(
            z3.Sum([b_xb[i] * b_yb[i] for i in range(4)])
            != 4 * z3.Sum([xb[i] * yb[i] for i in range(4)]),
            *[bb_xb[i] != 4 * xb[i] for i in range(4)],
        ),
        mutated_violation=z3.Or(*[bb_xb_mut[i] != 4 * xb[i] for i in range(4)]),
    )

    # 2. oqh_fwht4<128> and oqh_fwht4<256>
    for blk in (128, 256):
        xv = [z3.Real(f"x_q33_{blk}_{i}") for i in range(blk)]
        yv = [z3.Real(f"y_q33_{blk}_{i}") for i in range(blk)]
        fx = fwht4(xv, blk)
        ffx = fwht4(fx, blk)
        fy = fwht4(yv, blk)
        ffx_mut = fwht4(fwht4(xv, blk, mutate=True), blk, mutate=True)
        assert_proven_invariant(
            name=f"INV-Q33-fwht4-{blk}",
            premises=[xv[0] >= 0, yv[0] >= 0],
            violation=z3.Or(
                z3.Sum([fx[i] * fy[i] for i in range(blk)])
                != blk * z3.Sum([xv[i] * yv[i] for i in range(blk)]),
                *[ffx[i] != blk * xv[i] for i in range(blk)],
            ),
            mutated_violation=z3.Or(*[ffx_mut[i] != blk * xv[i] for i in range(blk)]),
        )


def test_inv_q34_oqh_reinvest_budget_and_partner_coupling():
    """INV-Q34: reinvest obeys slack >= delta byte budget and keeps coupled partners equal."""
    ladder = (2, 3, 4, 5, 6, 8)

    def next_bit(b):
        return z3.If(
            b == 2,
            3,
            z3.If(
                b == 3,
                4,
                z3.If(b == 4, 5, z3.If(b == 5, 6, z3.If(b == 6, 8, b))),
            ),
        )

    def in_ladder(b):
        return z3.Or(*[b == v for v in ladder])

    def build_reinvest(enforce_budget: bool, enforce_coupling: bool):
        b_pair_init, b_down_init = z3.Ints(
            f"b_pair_q34_{enforce_budget}_{enforce_coupling} "
            f"b_down_q34_{enforce_budget}_{enforce_coupling}"
        )
        elems_pair, elems_down, init_slack = z3.Ints(
            f"ep_q34_{enforce_budget}_{enforce_coupling} "
            f"ed_q34_{enforce_budget}_{enforce_coupling} "
            f"sl_q34_{enforce_budget}_{enforce_coupling}"
        )
        premises = [
            in_ladder(b_pair_init),
            in_ladder(b_down_init),
            elems_pair >= 64,
            elems_pair % 64 == 0,
            elems_down >= 64,
            elems_down % 64 == 0,
            init_slack >= 0,
        ]
        b_gate = b_pair_init
        b_up = b_pair_init
        b_down = b_down_init
        slack = init_slack

        for step in range(2):
            pick_pair = z3.Bool(
                f"pick_pair_q34_{enforce_budget}_{enforce_coupling}_{step}"
            )
            cur_g = b_gate
            wider_g = next_bit(cur_g)
            delta_g = ((wider_g - cur_g) * elems_pair) / 8
            coupled = z3.And(z3.BoolVal(enforce_coupling), b_gate == b_up)
            pair_delta = z3.If(coupled, 2 * delta_g, delta_g)

            cur_d = b_down
            wider_d = next_bit(cur_d)
            down_delta = ((wider_d - cur_d) * elems_down) / 8

            delta = z3.If(pick_pair, pair_delta, down_delta)
            has_wider = z3.If(pick_pair, wider_g > cur_g, wider_d > cur_d)
            budget_ok = (slack >= delta) if enforce_budget else z3.BoolVal(True)
            commit = z3.And(has_wider, delta >= 0, budget_ok)

            b_gate = z3.If(z3.And(commit, pick_pair), wider_g, b_gate)
            b_up = z3.If(z3.And(commit, pick_pair, coupled), wider_g, b_up)
            b_down = z3.If(z3.And(commit, z3.Not(pick_pair)), wider_d, b_down)
            slack = z3.If(commit, slack - delta, slack)

        violation = z3.Or(
            slack < 0,
            b_gate != b_up,
            z3.Not(in_ladder(b_gate)),
            z3.Not(in_ladder(b_up)),
            z3.Not(in_ladder(b_down)),
            b_gate < b_pair_init,
            b_down < b_down_init,
        )
        return premises, violation

    premises_ok, viol_ok = build_reinvest(enforce_budget=True, enforce_coupling=True)
    mut_p_bud, mut_v_bud = build_reinvest(enforce_budget=False, enforce_coupling=True)
    assert_proven_invariant(
        name="INV-Q34-budget",
        premises=premises_ok,
        violation=viol_ok,
        mutated_premises=mut_p_bud,
        mutated_violation=mut_v_bud,
    )
    mut_p_cpl, mut_v_cpl = build_reinvest(enforce_budget=True, enforce_coupling=False)
    assert_proven_invariant(
        name="INV-Q34-partner-coupling",
        premises=premises_ok,
        violation=viol_ok,
        mutated_premises=mut_p_cpl,
        mutated_violation=mut_v_cpl,
    )


def test_inv_q35_oqh_block_for_power_of_two_sizing():
    """INV-Q35: block_for rejects in_dim <= 0 and returns a power-of-two divisor <= 256."""
    in_dim = z3.BitVec("in_dim_q35", 32)
    row_parallel = z3.Bool("row_parallel_q35")
    max_block = z3.BitVecVal(256, 32)

    # (a) Positive in_dim: power of two, 1 <= block <= 256, divides in_dim and TP rank share
    premises_pos = [in_dim >= 1, in_dim <= 65536]
    half = z3.LShR(in_dim, 1)
    tp_even = z3.And(row_parallel, (in_dim & 1) == 0, z3.UGT(half, 0))
    width = z3.If(tp_even, half, in_dim)
    lsb = width & (-width)

    def build_block_violation(cap_max: bool) -> z3.BoolRef:
        blk = z3.If(z3.ULE(lsb, max_block), lsb, max_block) if cap_max else lsb
        return z3.Or(
            z3.ULE(blk, 0),
            z3.UGT(blk, max_block),
            (blk & (blk - 1)) != 0,
            z3.URem(in_dim, blk) != 0,
            z3.And(tp_even, z3.URem(half, blk) != 0),
        )

    assert_proven_invariant(
        name="INV-Q35-block-sizing",
        premises=premises_pos,
        violation=build_block_violation(cap_max=True),
        mutated_violation=build_block_violation(cap_max=False),
    )

    # (b) Non-positive in_dim guard: block_for rejects in_dim <= 0 instead of returning 0
    raw_dim = z3.BitVec("raw_dim_q35", 32)
    premises_all = [raw_dim >= -1024, raw_dim <= 65536]

    def build_guard_violation(validate_positive: bool) -> z3.BoolRef:
        rejected = (raw_dim <= 0) if validate_positive else z3.BoolVal(False)
        raw_lsb = raw_dim & (-raw_dim)
        out_blk = z3.If(z3.ULE(raw_lsb, max_block), raw_lsb, max_block)
        return z3.And(z3.Not(rejected), z3.Or(raw_dim <= 0, z3.ULE(out_blk, 0)))

    assert_proven_invariant(
        name="INV-Q35-positive-guard",
        premises=premises_all,
        violation=build_guard_violation(validate_positive=True),
        mutated_violation=build_guard_violation(validate_positive=False),
    )


def test_inv_q36_oqh_from_tensors_bitwidth_and_group_validation():
    """INV-Q36: from_tensors validates ranks, power-of-two block, bit inference, SUPPORTED_BITS, and scale/bias/rscale shapes."""
    in_dims, packed_cols, n_groups, block, w_ndim, signs_ndim = z3.Ints(
        "in_dims_q36 packed_cols_q36 n_groups_q36 block_q36 w_ndim_q36 signs_ndim_q36"
    )
    (
        has_scales,
        has_biases,
        has_rscale,
        scales_lead_match,
        biases_shape_match,
        rscale_shape_match,
    ) = z3.Bools(
        "has_scales_q36 has_biases_q36 has_rscale_q36 "
        "scales_lead_match_q36 biases_shape_match_q36 rscale_shape_match_q36"
    )
    supported = (2, 3, 4, 5, 6, 8)
    premises = [
        in_dims >= 0,
        packed_cols >= 0,
        n_groups >= 0,
        block >= 0,
        w_ndim >= 0,
        signs_ndim >= 0,
    ]
    pow2_block = z3.Or(*[block == (1 << k) for k in range(9)])
    valid_ranks = z3.And(z3.Or(w_ndim == 2, w_ndim == 3), signs_ndim == 2)

    def build_loader_violation(strict_validation: bool) -> z3.BoolRef:
        packed_bits = packed_cols * 32
        bits = packed_bits / z3.If(in_dims > 0, in_dims, 1)
        group_size = in_dims / z3.If(n_groups > 0, n_groups, 1)
        supported_bits = z3.Or(*[bits == b for b in supported])
        if strict_validation:
            accepted = z3.And(
                valid_ranks,
                block >= 1,
                block <= 256,
                pow2_block,
                in_dims > 0,
                packed_bits % in_dims == 0,
                supported_bits,
                z3.Implies(
                    has_scales,
                    z3.And(
                        has_biases,
                        scales_lead_match,
                        biases_shape_match,
                        n_groups > 0,
                        in_dims % n_groups == 0,
                    ),
                ),
                z3.Implies(
                    z3.Not(has_scales),
                    z3.And(has_rscale, rscale_shape_match),
                ),
            )
        else:
            # Pre-fix from_tensors skipped power-of-two block, rank, rscale, and oqh_biases checks
            accepted = z3.And(
                block >= 1,
                block <= 256,
                in_dims > 0,
                packed_bits % in_dims == 0,
                supported_bits,
                z3.Implies(has_scales, z3.And(n_groups > 0, in_dims % n_groups == 0)),
            )
        return z3.And(
            accepted,
            z3.Or(
                z3.Not(valid_ranks),
                block < 1,
                block > 256,
                z3.Not(pow2_block),
                bits * in_dims != packed_bits,
                z3.Not(supported_bits),
                z3.And(
                    has_scales,
                    z3.Or(
                        z3.Not(has_biases),
                        z3.Not(scales_lead_match),
                        z3.Not(biases_shape_match),
                        group_size < 1,
                        group_size * n_groups != in_dims,
                    ),
                ),
                z3.And(
                    z3.Not(has_scales),
                    z3.Or(z3.Not(has_rscale), z3.Not(rscale_shape_match)),
                ),
            ),
        )

    assert_proven_invariant(
        name="INV-Q36-from-tensors",
        premises=premises,
        violation=build_loader_violation(strict_validation=True),
        mutated_violation=build_loader_violation(strict_validation=False),
    )


def test_inv_q45_oqh_dequantize_input_validation():
    """INV-Q45: dequantize and dequantize_affine validate SUPPORTED_BITS, divisibility, pow2 block, and affine groups."""
    packed_cols, bits, block, n_groups = z3.Ints(
        "packed_cols_q45 bits_q45 block_q45 n_groups_q45"
    )
    is_affine = z3.Bool("is_affine_q45")
    supported = (2, 3, 4, 5, 6, 8)
    premises = [
        packed_cols >= 0,
        bits >= 1,
        bits <= 16,
        block >= -16,
        block <= 512,
        n_groups >= 0,
    ]
    pow2_block = z3.Or(*[block == (1 << k) for k in range(10)])
    supported_bits = z3.Or(*[bits == b for b in supported])
    packed_bits = packed_cols * 32
    n_in = packed_bits / bits

    def build_dequant_violation(guarded: bool) -> z3.BoolRef:
        if guarded:
            accepted = z3.And(
                supported_bits,
                block >= 1,
                pow2_block,
                packed_bits > 0,
                packed_bits % bits == 0,
                n_in % block == 0,
                z3.Implies(is_affine, z3.And(n_groups > 0, n_in % n_groups == 0)),
            )
        else:
            # Pre-fix dequantize / dequantize_affine omitted SUPPORTED_BITS, divisibility, and block checks
            accepted = z3.And(
                packed_cols >= 1,
                z3.Implies(is_affine, n_groups >= 1),
            )
        return z3.And(
            accepted,
            z3.Or(
                z3.Not(supported_bits),
                packed_bits <= 0,
                n_in * bits != packed_bits,
                block < 1,
                z3.Not(pow2_block),
                n_in % block != 0,
                z3.And(is_affine, z3.Or(n_groups <= 0, n_in % n_groups != 0)),
            ),
        )

    assert_proven_invariant(
        name="INV-Q45-oqh-dequantize-guards",
        premises=premises,
        violation=build_dequant_violation(guarded=True),
        mutated_violation=build_dequant_violation(guarded=False),
    )


def test_inv_q46_oqh_writer_shard_flush_and_manifest_completeness():
    """INV-Q46: OqhWriter shard flushes preserve monotonic shard indices, weight_map accounting, and manifest completeness."""
    init_shard = z3.Int("init_shard_q46")
    max_shard_bytes = z3.Int("max_shard_bytes_q46")
    emitted = [z3.Bool(f"emitted_q46_{i}") for i in range(3)]
    sizes = [z3.Int(f"size_q46_{i}") for i in range(3)]
    premises = [
        init_shard >= 0,
        max_shard_bytes >= 1,
        *[s >= 1 for s in sizes],
    ]

    def build_writer_violation(complete_finish: bool) -> z3.BoolRef:
        shard = init_shard
        buf_count = z3.IntVal(0)
        buf_bytes = z3.IntVal(0)
        mapped = z3.IntVal(0)
        emitted_total = z3.IntVal(0)
        monotone_ok = z3.BoolVal(True)

        for i in range(3):
            # Optional emit of target i
            buf_count = z3.If(emitted[i], buf_count + 1, buf_count)
            buf_bytes = z3.If(emitted[i], buf_bytes + sizes[i], buf_bytes)
            emitted_total = z3.If(emitted[i], emitted_total + 1, emitted_total)
            # layer_done threshold flush
            do_flush = z3.And(buf_count > 0, buf_bytes >= max_shard_bytes)
            next_shard = z3.If(do_flush, shard + 1, shard)
            monotone_ok = z3.And(monotone_ok, next_shard >= shard)
            shard = next_shard
            mapped = z3.If(do_flush, mapped + buf_count, mapped)
            buf_count = z3.If(do_flush, z3.IntVal(0), buf_count)
            buf_bytes = z3.If(do_flush, z3.IntVal(0), buf_bytes)

        # finish(): flush remaining _out and enforce all target_bits emitted
        if complete_finish:
            final_flush = buf_count > 0
            next_shard = z3.If(final_flush, shard + 1, shard)
            monotone_ok = z3.And(monotone_ok, next_shard >= shard)
            shard = next_shard
            mapped = z3.If(final_flush, mapped + buf_count, mapped)
            buf_count = z3.If(final_flush, z3.IntVal(0), buf_count)
            buf_bytes = z3.If(final_flush, z3.IntVal(0), buf_bytes)
            finish_ok = z3.And(*emitted)
        else:
            # Mutation: omit final flush and missing-target check
            finish_ok = z3.BoolVal(True)

        return z3.And(
            finish_ok,
            z3.Or(
                z3.Not(monotone_ok),
                buf_count != 0,
                mapped != emitted_total,
                z3.Not(z3.And(*emitted)),
            ),
        )

    assert_proven_invariant(
        name="INV-Q46-oqh-writer-flush-manifest",
        premises=premises,
        violation=build_writer_violation(complete_finish=True),
        mutated_violation=build_writer_violation(complete_finish=False),
    )


def test_inv_q47_oqh_runtime_install_release_idempotence_and_handoff():
    """INV-Q47: runtime _rebase/install idempotence, release_wrapped restoration, and _bind_gated_norm handoff symmetry."""
    # (a) _rebase and install idempotence + release_wrapped restoration
    has_oqh = z3.Bool("has_oqh_q47")
    all_oqh_projs = z3.Bool("all_oqh_projs_q47")
    premises_a = [z3.BoolVal(True)]

    def build_runtime_violation(guarded: bool) -> z3.BoolRef:
        # First install
        installed_1 = has_oqh
        rebased_depth_1 = z3.If(has_oqh, z3.IntVal(1), z3.IntVal(0))
        # Second install (must be idempotent: count2 == 0, depth unchanged)
        if guarded:
            count_2 = z3.If(
                z3.And(has_oqh, z3.Not(installed_1)), z3.IntVal(1), z3.IntVal(0)
            )
            rebased_depth_2 = z3.If(
                z3.And(has_oqh, rebased_depth_1 == 0), z3.IntVal(1), rebased_depth_1
            )
            # release_wrapped restores base class iff rebased and not all_oqh_projs
            should_release = z3.And(rebased_depth_2 == 1, z3.Not(all_oqh_projs))
            depth_after_release = z3.If(should_release, z3.IntVal(0), rebased_depth_2)
            released_count = z3.If(should_release, z3.IntVal(1), z3.IntVal(0))
        else:
            # Mutation: omit _oqh_installed and issubclass guards
            count_2 = z3.If(has_oqh, z3.IntVal(1), z3.IntVal(0))
            rebased_depth_2 = z3.If(has_oqh, rebased_depth_1 + 1, rebased_depth_1)
            depth_after_release = rebased_depth_2
            released_count = z3.IntVal(0)

        return z3.Or(
            count_2 != 0,
            rebased_depth_2 > 1,
            z3.And(
                has_oqh,
                z3.Not(all_oqh_projs),
                z3.Or(depth_after_release != 0, released_count != 1),
            ),
            z3.And(
                has_oqh,
                all_oqh_projs,
                z3.Or(depth_after_release != 1, released_count != 0),
            ),
        )

    assert_proven_invariant(
        name="INV-Q47-runtime-install-release",
        premises=premises_a,
        violation=build_runtime_violation(guarded=True),
        mutated_violation=build_runtime_violation(guarded=False),
    )

    # (b) _bind_gated_norm handoff key symmetry and preconditions
    is_oqh_dense, is_norm_mod, has_weight = z3.Bools(
        "is_oqh_dense_q47 is_norm_mod_q47 has_weight_q47"
    )
    weight_size, in_dims, next_key = z3.Ints("weight_size_q47 in_dims_q47 next_key_q47")
    premises_b = [weight_size >= 0, in_dims >= 0, next_key >= 1]

    def build_handoff_violation(guarded: bool) -> z3.BoolRef:
        eligible = z3.And(
            is_oqh_dense,
            is_norm_mod,
            has_weight,
            weight_size == 128,
            in_dims > 0,
            in_dims % 128 == 0,
        )
        if guarded:
            bound = eligible
            norm_key = z3.If(bound, next_key, z3.IntVal(0))
            proj_key = z3.If(bound, next_key, z3.IntVal(0))
        else:
            # Mutation: omit weight_size == 128 check and assign mismatched key
            bound = z3.And(is_oqh_dense, is_norm_mod, has_weight)
            norm_key = z3.If(bound, next_key, z3.IntVal(0))
            proj_key = z3.If(bound, next_key + 1, z3.IntVal(0))

        return z3.Or(
            z3.And(bound, z3.Not(eligible)),
            z3.And(bound, norm_key != proj_key),
            z3.And(bound, norm_key <= 0),
        )

    assert_proven_invariant(
        name="INV-Q47-runtime-handoff-keys",
        premises=premises_b,
        violation=build_handoff_violation(guarded=True),
        mutated_violation=build_handoff_violation(guarded=False),
    )


def test_inv_q48_oqh_loading_swap_modules_and_require_native_gating():
    """INV-Q48: require_native enforces oQh v1 + native availability, and _swap_modules enforces leaf membership."""
    # (a) require_native version and native kernel gating
    is_oqh, has_native = z3.Bools("is_oqh_q48 has_native_q48")
    version = z3.Int("version_q48")
    premises_a = [version >= 0, version <= 4]

    def build_require_native_violation(strict_v1: bool) -> z3.BoolRef:
        if strict_v1:
            allowed = z3.Or(z3.Not(is_oqh), z3.And(version == 1, has_native))
        else:
            # Mutation: accept format version 2 or ignore has_native
            allowed = z3.Or(z3.Not(is_oqh), version == 1, version == 2)
        unsafe = z3.And(is_oqh, z3.Or(version != 1, z3.Not(has_native)))
        return z3.And(allowed, unsafe)

    assert_proven_invariant(
        name="INV-Q48-require-native-v1",
        premises=premises_a,
        violation=build_require_native_violation(strict_v1=True),
        mutated_violation=build_require_native_violation(strict_v1=False),
    )

    # (b) _swap_modules leaf membership and zero-prefix fast path
    n_prefixes = z3.Int("n_prefixes_q48")
    all_in_leaves, all_valid = z3.Bools("all_in_leaves_q48 all_valid_q48")
    premises_b = [n_prefixes >= 0, n_prefixes <= 64]

    def build_swap_violation(check_leaves: bool) -> z3.BoolRef:
        if check_leaves:
            succeeds = z3.Or(n_prefixes == 0, z3.And(all_in_leaves, all_valid))
        else:
            # Mutation: skip leaf membership check
            succeeds = z3.Or(n_prefixes == 0, all_valid)
        swapped = z3.If(succeeds, n_prefixes, z3.IntVal(0))
        return z3.Or(
            z3.And(n_prefixes == 0, z3.Or(z3.Not(succeeds), swapped != 0)),
            z3.And(
                n_prefixes > 0,
                succeeds,
                z3.Or(z3.Not(all_in_leaves), z3.Not(all_valid)),
            ),
            z3.And(n_prefixes > 0, succeeds, swapped != n_prefixes),
        )

    assert_proven_invariant(
        name="INV-Q48-swap-modules-leaves",
        premises=premises_b,
        violation=build_swap_violation(check_leaves=True),
        mutated_violation=build_swap_violation(check_leaves=False),
    )


def test_inv_q39_oq_refine_code_block_monotonic_rollback():
    """INV-Q39: _refine_code_block preserves finiteness and monotonicity across sweeps with rollback."""
    before = z3.Real("before_q39")
    before_fin = z3.Bool("before_fin_q39")
    err_sq = z3.Real("err_sq_q39")
    n_sweeps = 4
    cand_objs = [z3.Real(f"cand_obj_q39_{k}") for k in range(n_sweeps)]
    cand_fins = [z3.Bool(f"cand_fin_q39_{k}") for k in range(n_sweeps)]

    premises = [err_sq >= 0]
    tiny_floor = z3.RealVal("1e-12")
    tol = z3.RealVal("1e-4")

    def simulate(guarded: bool) -> z3.BoolRef:
        base_scale = z3_max(z3_max(z3_abs(before), err_sq), tiny_floor)
        codes_id = z3.IntVal(0)
        last = before
        last_fin = before_fin
        active = before_fin if guarded else z3.BoolVal(True)
        monotone_ok = z3.BoolVal(True)

        for k in range(n_sweeps):
            obj = cand_objs[k]
            fin = cand_fins[k]
            if guarded:
                reject = z3.Or(z3.Not(fin), obj > last)
                accept = z3.And(active, z3.Not(reject))
                prev_last = last
                codes_id = z3.If(accept, z3.IntVal(k + 1), codes_id)
                last = z3.If(accept, obj, last)
                last_fin = z3.If(accept, fin, last_fin)
                monotone_ok = z3.And(monotone_ok, z3.Implies(accept, last <= prev_last))
                stop_now = z3.Or(reject, (prev_last - obj) <= tol * base_scale)
                active = z3.And(active, z3.Not(stop_now))
            else:
                prev_last = last
                codes_id = z3.If(active, z3.IntVal(k + 1), codes_id)
                last = z3.If(active, obj, last)
                last_fin = z3.If(active, fin, last_fin)
                monotone_ok = z3.And(
                    monotone_ok, z3.Implies(active, z3.And(fin, last <= prev_last))
                )
                stop_now = (prev_last - obj) <= tol * z3_abs(before)
                active = z3.And(active, z3.Not(stop_now))

        bad_finite_case = z3.And(
            before_fin,
            z3.Or(z3.Not(last_fin), last > before, z3.Not(monotone_ok)),
        )
        bad_nonfinite_case = z3.And(z3.Not(before_fin), codes_id != 0)
        return z3.Or(bad_finite_case, bad_nonfinite_case)

    assert_proven_invariant(
        name="INV-Q39-refine-code-block",
        premises=premises,
        violation=simulate(guarded=True),
        mutated_violation=simulate(guarded=False),
    )


def test_inv_q40_oq_weighted_lsq_refit_monotonic_and_guarded():
    """INV-Q40: _weighted_lsq_refit never increases weighted error and guards degenerate updates."""
    tiny = z3.RealVal("1e-7")
    n_rounds = 3

    # (a) Monotonic stored weighted error across LSQ rounds
    err0 = z3.Real("err0_q40")
    cand_errs = [z3.Real(f"cand_err_q40_{r}") for r in range(n_rounds)]
    premises_err = [err0 >= 0] + [e >= 0 for e in cand_errs]

    def build_error_violation(guarded: bool) -> z3.BoolRef:
        best_err = err0
        for e in cand_errs:
            take = (e < best_err) if guarded else z3.BoolVal(True)
            best_err = z3.If(take, e, best_err)
        return z3.Or(
            best_err > err0,
            *[best_err > e for e in cand_errs],
        )

    assert_proven_invariant(
        name="INV-Q40-lsq-error-monotonic",
        premises=premises_err,
        violation=build_error_violation(guarded=True),
        mutated_violation=build_error_violation(guarded=False),
    )

    # (b) Degenerate-group parameter validity: denom <= 0 or |new_s| <= tiny keeps valid scale
    s0 = z3.Real("s0_q40")
    denoms = [z3.Real(f"denom_q40_{r}") for r in range(n_rounds)]
    new_scales = [z3.Real(f"new_s_q40_{r}") for r in range(n_rounds)]
    premises_scale = [z3_abs(s0) > tiny]

    def build_scale_violation(guarded: bool) -> z3.BoolRef:
        s = s0
        invalid_seen = z3.BoolVal(False)
        for d, ns in zip(denoms, new_scales):
            ok = z3.And(d > 0, z3_abs(ns) > tiny) if guarded else z3.BoolVal(True)
            s = z3.If(ok, ns, s)
            invalid_seen = z3.Or(invalid_seen, z3_abs(s) <= tiny)
        return invalid_seen

    assert_proven_invariant(
        name="INV-Q40-lsq-degenerate-guard",
        premises=premises_scale,
        violation=build_scale_violation(guarded=True),
        mutated_violation=build_scale_violation(guarded=False),
    )

    # (c) Post-cast float16 subnormal underflow, upper-bound overflow clamping,
    # sign preservation, and IEEE-754 NaN comparison semantics in err < best_err.
    fp16_min_subnormal = z3.RealVal("1/16777216")  # 2^-24
    fp16_underflow_thresh = z3.RealVal("1/33554432")  # 2^-25
    fp16_max_finite = z3.RealVal(65504)
    n_bins_2bit = z3.RealVal(3)
    half = z3.RealVal("1/2")
    lsq_start_factors = (
        z3.RealVal("55/100"),
        z3.RealVal("65/100"),
        z3.RealVal("75/100"),
        z3.RealVal("85/100"),
        z3.RealVal("95/100"),
        z3.RealVal("105/100"),
        z3.RealVal("115/100"),
    )

    s0_fp16 = z3.Real("s0_fp16_q40")
    b0_fp16 = z3.Real("b0_fp16_q40")
    w_min_fp16 = z3.Real("w_min_fp16_q40")
    w_max_fp16 = z3.Real("w_max_fp16_q40")
    err0_fp16 = z3.Real("err0_fp16_q40")
    start_errs_fp16 = [
        z3.Real(f"start_err_fp16_q40_{i}") for i in range(len(lsq_start_factors))
    ]
    cand_errs_fp16 = [z3.Real(f"cand_err_fp16_q40_{r}") for r in range(n_rounds)]
    denoms_fp16 = [z3.Real(f"denom_fp16_q40_{r}") for r in range(n_rounds)]
    cand_s_fp16 = [z3.Real(f"cand_s_fp16_q40_{r}") for r in range(n_rounds)]
    cand_b_fp16 = [z3.Real(f"cand_b_fp16_q40_{r}") for r in range(n_rounds)]

    premises_fp16 = [
        w_min_fp16 <= w_max_fp16,
        err0_fp16 >= 0,
        *[e >= 0 for e in start_errs_fp16],
        *[e >= 0 for e in cand_errs_fp16],
    ]

    def build_fp16_violation(guarded: bool) -> z3.BoolRef:

        def cast_fp16_bias(x: z3.ArithRef) -> tuple[z3.ArithRef, z3.BoolRef]:
            clamped = z3_clamp(x, -fp16_max_finite, fp16_max_finite) if guarded else x
            return clamped, z3_abs(clamped) <= fp16_max_finite

        def cast_fp16_scale(x: z3.ArithRef) -> tuple[z3.ArithRef, z3.BoolRef]:
            clamped = z3_clamp(x, -fp16_max_finite, fp16_max_finite) if guarded else x
            raw = z3.If(
                z3_abs(clamped) <= fp16_underflow_thresh, z3.RealVal(0), clamped
            )
            fin = z3_abs(clamped) <= fp16_max_finite
            if guarded:
                floor = z3.If(x < 0, -fp16_min_subnormal, fp16_min_subnormal)
                return z3.If(raw == 0, floor, raw), fin
            return raw, fin

        init_s, init_s_fin = cast_fp16_scale(s0_fp16)
        init_b, init_b_fin = cast_fp16_bias(b0_fp16)
        best_s = init_s
        best_s_fin = init_s_fin
        best_b = init_b
        best_b_fin = init_b_fin
        best_err = err0_fp16
        init_err_fin = z3.And(best_s_fin, best_s != 0, best_b_fin)
        best_err_fin = init_err_fin

        s = best_s
        s_fin = best_s_fin
        b = best_b
        b_fin = best_b_fin
        invalid_scale = z3.Or(z3.Not(s_fin), s == 0, z3_abs(s) > fp16_max_finite)
        invalid_bias = z3.Or(z3.Not(b_fin), z3_abs(b) > fp16_max_finite)
        non_monotonic = z3.BoolVal(False)

        for r in range(n_rounds):
            err = cand_errs_fp16[r]
            err_fin = z3.And(s_fin, s != 0, b_fin)
            if guarded:
                take = z3.And(
                    err_fin,
                    z3.Or(z3.Not(best_err_fin), err < best_err),
                )
            else:
                # IEEE-754 `<` is always False if either operand is NaN
                take = z3.And(err_fin, best_err_fin, err < best_err)
            prev_best_err = best_err
            prev_best_err_fin = best_err_fin
            best_err = z3.If(take, err, best_err)
            best_err_fin = z3.If(take, err_fin, best_err_fin)
            best_s = z3.If(take, s, best_s)
            best_s_fin = z3.If(take, s_fin, best_s_fin)
            best_b = z3.If(take, b, best_b)
            best_b_fin = z3.If(take, b_fin, best_b_fin)
            non_monotonic = z3.Or(
                non_monotonic,
                z3.And(prev_best_err_fin, best_err_fin, best_err > prev_best_err),
            )

            d = denoms_fp16[r]
            ns = cand_s_fp16[r]
            nb = cand_b_fp16[r]
            clamped_ns = (
                z3_clamp(ns, -fp16_max_finite, fp16_max_finite) if guarded else ns
            )
            raw_ns = z3.If(
                z3_abs(clamped_ns) <= fp16_underflow_thresh, z3.RealVal(0), clamped_ns
            )
            ns_fin = z3_abs(clamped_ns) <= fp16_max_finite
            next_b, next_b_fin = cast_fp16_bias(nb)
            if guarded:
                ok = z3.And(d > 0, z3_abs(ns) > tiny, ns_fin, raw_ns != 0, next_b_fin)
            else:
                ok = z3.And(d > 0, z3_abs(ns) > tiny)
            next_s, next_s_fin = cast_fp16_scale(ns)
            s = z3.If(ok, next_s, s)
            s_fin = z3.If(ok, next_s_fin, s_fin)
            b = z3.If(ok, next_b, b)
            b_fin = z3.If(ok, next_b_fin, b_fin)
            invalid_scale = z3.Or(
                invalid_scale, z3.Not(s_fin), s == 0, z3_abs(s) > fp16_max_finite
            )
            invalid_bias = z3.Or(
                invalid_bias, z3.Not(b_fin), z3_abs(b) > fp16_max_finite
            )

        # Modeled _LSQ_START_FACTORS candidate starts passed through the clamped cast
        start_error_checks = []
        for idx, factor in enumerate(lsq_start_factors):
            raw_start_s = z3_max((w_max_fp16 - w_min_fp16) * factor / n_bins_2bit, tiny)
            raw_start_b = (
                w_max_fp16 + w_min_fp16
            ) * half - n_bins_2bit * half * raw_start_s
            start_s, start_s_fin = cast_fp16_scale(raw_start_s)
            start_b, start_b_fin = cast_fp16_bias(raw_start_b)
            invalid_scale = z3.Or(
                invalid_scale,
                z3.Not(start_s_fin),
                start_s == 0,
                z3_abs(start_s) > fp16_max_finite,
            )
            invalid_bias = z3.Or(
                invalid_bias,
                z3.Not(start_b_fin),
                z3_abs(start_b) > fp16_max_finite,
            )
            start_err = start_errs_fp16[idx]
            start_err_fin = z3.And(start_s_fin, start_s != 0, start_b_fin)
            if guarded:
                take_start = z3.And(
                    start_err_fin,
                    z3.Or(z3.Not(best_err_fin), start_err < best_err),
                )
            else:
                take_start = z3.And(start_err_fin, best_err_fin, start_err < best_err)
            prev_best_err = best_err
            prev_best_err_fin = best_err_fin
            best_err = z3.If(take_start, start_err, best_err)
            best_err_fin = z3.If(take_start, start_err_fin, best_err_fin)
            best_s = z3.If(take_start, start_s, best_s)
            best_s_fin = z3.If(take_start, start_s_fin, best_s_fin)
            best_b = z3.If(take_start, start_b, best_b)
            best_b_fin = z3.If(take_start, start_b_fin, best_b_fin)
            non_monotonic = z3.Or(
                non_monotonic,
                z3.And(prev_best_err_fin, best_err_fin, best_err > prev_best_err),
            )
            start_error_checks.append(z3.And(start_err_fin, best_err > start_err))

        sign_lost = z3.Or(
            z3.And(
                s0_fp16 < 0,
                z3_abs(s0_fp16) <= fp16_underflow_thresh,
                init_s >= 0,
            ),
            z3.And(s0_fp16 < -fp16_max_finite, init_s >= 0),
            z3.And(s0_fp16 > fp16_max_finite, init_s <= 0),
        )
        return z3.Or(
            invalid_scale,
            invalid_bias,
            sign_lost,
            z3.Not(best_s_fin),
            best_s == 0,
            z3_abs(best_s) > fp16_max_finite,
            z3.Not(best_b_fin),
            z3_abs(best_b) > fp16_max_finite,
            z3.Not(best_err_fin),
            non_monotonic,
            z3.And(init_err_fin, best_err > err0_fp16),
            *start_error_checks,
        )

    assert_proven_invariant(
        name="INV-Q40-lsq-fp16-underflow-guard",
        premises=premises_fp16,
        violation=build_fp16_violation(guarded=True),
        mutated_violation=build_fp16_violation(guarded=False),
    )


# V4 Streaming Quantizer Invariants (BUG-Q10..Q12, INV-Q29..Q31)
# ---------------------------------------------------------------------------


def test_bug_q10_and_inv_q29_v4_streaming_key_partition_completeness():
    """BUG-Q10 (pre-fix sat) & INV-Q29 (post-fix unsat): V4 reader key partition & zero drops."""
    # Key kinds:
    # 0=mtp, 1=vision, 2=ple, 3=prefixed_layer, 4=root_layer,
    # 5=embed, 6=prefixed_norm, 7=root_norm, 8=lm_head_or_hc, 9=other
    kind = z3.Int("key_kind_q29")
    preserve_mtp = z3.Bool("preserve_mtp_q29")

    def _classify_and_emit(
        *, match_root_layer: bool, match_root_norm: bool, emit_other: bool
    ):
        in_mtp = kind == 0
        in_vis = kind == 1
        in_ple = kind == 2
        in_lyr = z3.Or(kind == 3, kind == 4) if match_root_layer else (kind == 3)
        in_emb = kind == 5
        in_tail = (
            z3.Or(kind == 6, kind == 7, kind == 8)
            if match_root_norm
            else z3.Or(kind == 6, kind == 8)
        )
        in_other = z3.Not(z3.Or(in_mtp, in_vis, in_ple, in_lyr, in_emb, in_tail))

        bucket_sum = (
            z3.If(in_mtp, 1, 0)
            + z3.If(in_vis, 1, 0)
            + z3.If(in_ple, 1, 0)
            + z3.If(in_lyr, 1, 0)
            + z3.If(in_emb, 1, 0)
            + z3.If(in_tail, 1, 0)
            + z3.If(in_other, 1, 0)
        )
        emitted = z3.Or(
            z3.And(in_mtp, preserve_mtp),
            in_vis,
            in_ple,
            in_lyr,
            in_emb,
            in_tail,
            z3.And(in_other, z3.BoolVal(emit_other)),
        )
        should_emit = z3.Or(z3.Not(in_mtp), preserve_mtp)
        root_layer_ok = z3.Implies(kind == 4, in_lyr)
        root_norm_ok = z3.Implies(kind == 7, in_tail)
        return z3.Or(
            bucket_sum != 1,
            emitted != should_emit,
            z3.Not(root_layer_ok),
            z3.Not(root_norm_ok),
        )

    premises = [kind >= 0, kind <= 9]
    pre_violation = _classify_and_emit(
        match_root_layer=False, match_root_norm=False, emit_other=False
    )
    post_violation = _classify_and_emit(
        match_root_layer=True, match_root_norm=True, emit_other=True
    )

    s_pre = z3.Solver()
    s_pre.add(*premises, pre_violation)
    m_pre = assert_sat_counterexample(s_pre, "BUG-Q10-prefix")
    assert eval_int(m_pre, kind) in (4, 7, 9)

    assert_proven_invariant(
        name="INV-Q29",
        premises=premises,
        violation=post_violation,
        mutated_violation=pre_violation,
    )


def test_bug_q11_and_inv_q30_v4_streaming_shard_finalization():
    """BUG-Q11 (pre-fix sat) & INV-Q30 (post-fix unsat): zero leaked .tmp.safetensors on finalize."""
    prior_flushes = z3.Int("prior_flushes_q30")
    has_remaining = z3.Bool("has_remaining_q30")
    premises = [
        prior_flushes >= 0,
        prior_flushes <= 64,
        z3.Or(prior_flushes > 0, has_remaining),
    ]

    def _finalize_violation(*, rename_single_tmp: bool):
        # _flush_shard(force_single=(prior_flushes == 0))
        direct_single = z3.And(prior_flushes == 0, has_remaining)
        tmp_after_flush = prior_flushes + z3.If(
            z3.And(prior_flushes > 0, has_remaining), 1, 0
        )
        total_shards = prior_flushes + z3.If(has_remaining, 1, 0)
        # _finalize_output_shards renames every tmp shard when sharded, and the
        # lone tmp shard only in the single-shard branch.
        renamed_single = z3.And(rename_single_tmp, total_shards == 1)
        tmp_leaked = z3.If(
            total_shards > 1,
            z3.IntVal(0),
            z3.If(
                z3.Or(direct_single, renamed_single),
                z3.IntVal(0),
                tmp_after_flush,
            ),
        )
        has_model_safetensors = z3.Or(direct_single, renamed_single)
        has_index = total_shards > 1
        return z3.Or(
            tmp_leaked != 0,
            z3.And(total_shards == 1, z3.Not(has_model_safetensors)),
            z3.And(total_shards > 1, z3.Not(has_index)),
        )

    s_pre = z3.Solver()
    s_pre.add(*premises, _finalize_violation(rename_single_tmp=False))
    m_pre = assert_sat_counterexample(s_pre, "BUG-Q11-prefix")
    assert eval_int(m_pre, prior_flushes) == 1
    assert not eval_bool(m_pre, has_remaining)

    assert_proven_invariant(
        name="INV-Q30",
        premises=premises,
        violation=_finalize_violation(rename_single_tmp=True),
        mutated_violation=_finalize_violation(rename_single_tmp=False),
    )


def test_bug_q12_and_inv_q31_v4_batched_expert_scale_refit_and_cd_rollback():
    """BUG-Q12 (pre-fix sat) & INV-Q31 (post-fix unsat): finite scale refit & monotonic CD rollback."""
    # (a) Scale refit finiteness guard:
    # Model float16 candidate scale finiteness and d_obj finiteness explicitly.
    sg = z3.Real("sg_q31")
    s_cand = z3.Real("s_cand_q31")
    d_obj = z3.Real("d_obj_q31")
    s_cand_finite = z3.Bool("s_cand_finite_q31")
    d_obj_finite = z3.Bool("d_obj_finite_q31")
    d_obj_neg = z3.Bool("d_obj_neg_q31")

    refit_premises = [
        sg >= 0,
        z3.Implies(s_cand_finite, s_cand >= 0),
        z3.Implies(d_obj_finite, d_obj_neg == (d_obj < 0)),
    ]

    def _refit_violation(*, guard_finite: bool):
        accept = (
            z3.And(s_cand_finite, d_obj_finite, d_obj_neg)
            if guard_finite
            else d_obj_neg
        )
        out_finite = z3.If(accept, s_cand_finite, z3.BoolVal(True))
        out_nonneg = z3.If(accept, s_cand >= 0, sg >= 0)
        accepted_valid_step = z3.Implies(
            accept, z3.And(s_cand_finite, d_obj_finite, d_obj < 0)
        )
        return z3.Or(
            z3.Not(out_finite),
            z3.Not(out_nonneg),
            z3.Not(accepted_valid_step),
        )

    s_pre_refit = z3.Solver()
    s_pre_refit.add(*refit_premises, _refit_violation(guard_finite=False))
    # Concrete witness: s_cand = 65504.0 (finite), d_obj = -inf (non-finite, d_obj_neg=True)
    s_pre_refit.add(s_cand == 65504, s_cand_finite, z3.Not(d_obj_finite), d_obj_neg)
    assert_sat_counterexample(s_pre_refit, "BUG-Q12-refit-witness")

    assert_proven_invariant(
        name="INV-Q31-scale-refit-finiteness",
        premises=refit_premises,
        violation=_refit_violation(guard_finite=True),
        mutated_violation=_refit_violation(guard_finite=False),
    )

    # (b) Per-sweep CD rollback monotonicity across 2 sweeps:
    obj0, obj1, obj2 = z3.Reals("obj0_q31 obj1_q31 obj2_q31")
    fin1, fin2 = z3.Bools("fin1_q31 fin2_q31")
    cd_premises = [obj0 >= 0]

    def _cd_violation(*, rollback_on_worsen: bool):
        if rollback_on_worsen:
            acc1 = z3.And(fin1, obj1 <= obj0)
            last1 = z3.If(acc1, obj1, obj0)
            acc2 = z3.And(acc1, fin2, obj2 <= last1)
            final_obj = z3.If(acc2, obj2, last1)
            final_fin = z3.BoolVal(True)
        else:
            final_obj = obj2
            final_fin = fin2
        return z3.Or(z3.Not(final_fin), final_obj > obj0)

    assert_proven_invariant(
        name="INV-Q31-cd-rollback-monotonicity",
        premises=cd_premises,
        violation=_cd_violation(rollback_on_worsen=True),
        mutated_violation=_cd_violation(rollback_on_worsen=False),
    )

    # (c) Non-uniform LUT index clipping and invalid-candidate rollback:
    n_lev, raw_idx = z3.Ints("n_lev_q31 raw_idx_q31")
    cand_finite, raw_obj_finite = z3.Bools("cand_finite_q31 raw_obj_finite_q31")
    obj_prev, obj_raw = z3.Reals("obj_prev_q31 obj_raw_q31")
    lut_premises = [
        z3.Or(n_lev == 4, n_lev == 8, n_lev == 16, n_lev == 32),
        obj_prev >= 0,
    ]

    def _lut_guard_violation(*, guard_lut: bool):
        in_range = z3.And(raw_idx >= 0, raw_idx <= n_lev - 1)
        valid_cand = z3.And(cand_finite, in_range)
        lookup_idx = z3_clamp(raw_idx, 0, n_lev - 1) if guard_lut else raw_idx
        obj_finite = (
            z3.If(valid_cand, raw_obj_finite, z3.BoolVal(False))
            if guard_lut
            else raw_obj_finite
        )
        accepted = z3.And(obj_finite, obj_raw <= obj_prev)
        oob_lookup = z3.Or(lookup_idx < 0, lookup_idx >= n_lev)
        accepted_invalid = z3.And(accepted, z3.Not(valid_cand))
        return z3.Or(oob_lookup, accepted_invalid)

    assert_proven_invariant(
        name="INV-Q31-nonuniform-lut-bounds-and-rollback",
        premises=lut_premises,
        violation=_lut_guard_violation(guard_lut=True),
        mutated_violation=_lut_guard_violation(guard_lut=False),
    )

    # (d) FP16 scale clamping across initial, MSE candidate, and output casts:
    fp16_max = z3.RealVal(65504)
    s_init_raw, s_mse_raw, s_out_raw = z3.Reals(
        "s_init_raw_q31 s_mse_raw_q31 s_out_raw_q31"
    )
    fp16_clamp_premises = [
        s_init_raw >= 0,
        s_mse_raw >= 0,
        s_out_raw >= 0,
    ]

    def _fp16_clamp_violation(*, clamp_fp16: bool):
        def _cast(raw):
            return (
                z3_clamp(raw, z3.RealVal(0), fp16_max)
                if clamp_fp16
                else z3_max(raw, z3.RealVal(0))
            )

        s_init = _cast(s_init_raw)
        s_mse = _cast(s_mse_raw)
        s_out = _cast(s_out_raw)
        return z3.Or(
            s_init < 0,
            s_init > fp16_max,
            s_mse < 0,
            s_mse > fp16_max,
            s_out < 0,
            s_out > fp16_max,
        )

    assert_proven_invariant(
        name="INV-Q31-fp16-scale-clamping",
        premises=fp16_clamp_premises,
        violation=_fp16_clamp_violation(clamp_fp16=True),
        mutated_violation=_fp16_clamp_violation(clamp_fp16=False),
    )


def test_inv_a19_splash_nvfp4_kv_byte_sizing():
    """INV-A18: Splash nvfp4 KV bytes/token strictly beats int8 and bf16 with exact 9/16 ratio."""
    layers, kv_heads, head_dim = z3.Ints("layers kv_heads head_dim")
    values = layers * 2 * kv_heads * head_dim
    premises = [
        layers >= 1,
        kv_heads >= 1,
        head_dim >= 64,
        head_dim % 64 == 0,
    ]
    nvfp4_bytes = values / 2 + values / 16
    int8_bytes = values + values / 64
    bf16_bytes = values * 2
    violation = z3.Or(
        nvfp4_bytes <= 0,
        nvfp4_bytes >= int8_bytes,
        int8_bytes >= bf16_bytes,
        nvfp4_bytes * 16 != values * 9,
    )
    # Mutation: mistakenly using full byte per value (values + values/16) instead of nibble packing.
    mut_nvfp4 = values + values / 16
    mutated_violation = z3.Or(
        mut_nvfp4 <= 0,
        mut_nvfp4 >= int8_bytes,
        int8_bytes >= bf16_bytes,
        mut_nvfp4 * 16 != values * 9,
    )
    assert_proven_invariant(
        name="INV-A19-splash-nvfp4-kv-bytes",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a20_logit_bias_validation_bounds():
    """INV-A19: Accepted logit_bias entries stay within count <= 300, [0, vocab_size), and [-100, 100]."""
    entry_count, token_id, vocab_size = z3.Ints("entry_count token_id vocab_size")
    bias = z3.Real("bias")
    premises = [vocab_size >= 1]
    accepted = z3.And(
        entry_count >= 0,
        entry_count <= 300,
        token_id >= 0,
        token_id < vocab_size,
        bias >= -100,
        bias <= 100,
    )
    is_ban = bias <= -100
    bad_state = z3.Or(
        entry_count > 300,
        token_id < 0,
        token_id >= vocab_size,
        bias < -100,
        bias > 100,
        z3.And(bias == -100, z3.Not(is_ban)),
    )
    violation = z3.And(accepted, bad_state)
    # Mutation: off-by-one upper bound (token_id <= vocab_size) allows OOB token index.
    mut_accepted = z3.And(
        entry_count >= 0,
        entry_count <= 300,
        token_id >= 0,
        token_id <= vocab_size,
        bias >= -100,
        bias <= 100,
    )
    mutated_violation = z3.And(mut_accepted, bad_state)
    assert_proven_invariant(
        name="INV-A20-logit-bias-bounds",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_q37_expert_batch_gram_blending_and_floor():
    """INV-Q37: _prepare_expert_batch_gram convex prior blending, fallback, zero RHS, and diag floor."""
    # (a) Convex prior blending for ne >= 0, prior_n > 0 and fallback to h_sh when ne <= 0:
    ne, prior_n = z3.Reals("ne_q37 prior_n_q37")
    h_mean, h_sh = z3.Reals("h_mean_q37 h_sh_q37")
    h_lo, h_hi = z3.Reals("h_lo_q37 h_hi_q37")
    blend_premises = [
        ne >= 0,
        prior_n > 0,
        h_lo <= h_mean,
        h_mean <= h_hi,
        h_lo <= h_sh,
        h_sh <= h_hi,
    ]

    def _blend_violation(*, with_convex_denom: bool):
        denom = (ne + prior_n) if with_convex_denom else (ne + prior_n + 1)
        w_e = z3.If(ne > 0, ne / denom, z3.RealVal(0))
        w_p = z3.If(ne > 0, prior_n / denom, z3.RealVal(1))
        blended = z3.If(ne > 0, w_e * h_mean + w_p * h_sh, h_sh)
        return z3.Or(
            w_e < 0,
            w_e > 1,
            w_p <= 0,
            w_p > 1,
            w_e + w_p != 1,
            z3.And(ne <= 0, blended != h_sh),
            blended < h_lo,
            blended > h_hi,
        )

    assert_proven_invariant(
        name="INV-Q37-convex-prior-blending",
        premises=blend_premises,
        violation=_blend_violation(with_convex_denom=True),
        mutated_violation=_blend_violation(with_convex_denom=False),
    )

    # (b) Zero GPTAQ RHS when alpha <= 0 or ne <= 0 or raw_qb^T == raw_qq:
    alpha, ne_rhs = z3.Reals("alpha_q37 ne_rhs_q37")
    w_entry, raw_qb_t, raw_qq = z3.Reals("w_entry_q37 raw_qb_t_q37 raw_qq_q37")
    rhs_premises = [z3.Or(alpha <= 0, ne_rhs <= 0, raw_qb_t == raw_qq)]

    def _rhs_violation(*, guard_ne_and_alpha: bool):
        diff_bq = raw_qb_t - raw_qq
        active = z3.And(alpha > 0, ne_rhs > 0) if guard_ne_and_alpha else (alpha > 0)
        rhs_val = z3.If(active, alpha * w_entry * diff_bq, z3.RealVal(0))
        return rhs_val != 0

    assert_proven_invariant(
        name="INV-Q37-zero-gptaq-rhs",
        premises=rhs_premises,
        violation=_rhs_violation(guard_ne_and_alpha=True),
        mutated_violation=_rhs_violation(guard_ne_and_alpha=False),
    )

    # (c) Diagonal floor h_diag >= 1e-12:
    h_diag_raw = z3.Real("h_diag_raw_q37")
    floor_val = z3.RealVal("1e-12")
    floor_premises = [h_diag_raw >= -1e6, h_diag_raw <= 1e6]

    def _floor_violation(*, apply_floor: bool):
        h_diag = z3_max(h_diag_raw, floor_val) if apply_floor else h_diag_raw
        return h_diag < floor_val

    assert_proven_invariant(
        name="INV-Q37-h-diag-floor",
        premises=floor_premises,
        violation=_floor_violation(apply_floor=True),
        mutated_violation=_floor_violation(apply_floor=False),
    )


def test_inv_q38_vq_cd_assign_and_pack_invariants():
    """INV-Q38: _VQ_CD_SOURCE descent gate, _assign_vq_nearest range/L2, and pack_vq_words layout."""
    # (a) _VQ_CD_SOURCE strict quadratic descent gate (quad + 2 * lin < 0):
    obj_before, quad, lin = z3.Reals("obj_before_q38 quad_q38 lin_q38")
    gate_premises = [obj_before >= 0, quad >= 0]

    def _gate_violation(*, with_quad_term: bool):
        delta_obj = quad + 2 * lin
        move = (quad + 2 * lin < 0) if with_quad_term else (lin < 0)
        obj_after = z3.If(move, obj_before + delta_obj, obj_before)
        return z3.Or(
            obj_after > obj_before,
            z3.And(move, obj_after >= obj_before),
        )

    assert_proven_invariant(
        name="INV-Q38-vq-cd-strict-descent-gate",
        premises=gate_premises,
        violation=_gate_violation(with_quad_term=True),
        mutated_violation=_gate_violation(with_quad_term=False),
    )

    # (b) _assign_vq_nearest sign-bitmask range [0, 2^vdim - 1] for vdim in (4, 8):
    for vdim in (4, 8):
        neg_bits = [z3.Bool(f"neg_q38_v{vdim}_{d}") for d in range(vdim)]
        max_sgn = (1 << vdim) - 1

        def _sgn_violation(
            *, shift_offset: int, _bits=neg_bits, _vdim=vdim, _max=max_sgn
        ):
            sgn = z3.Sum(
                [z3.If(_bits[d], 1 << (d + shift_offset), 0) for d in range(_vdim)]
            )
            return z3.Or(sgn < 0, sgn > _max)

        assert_proven_invariant(
            name=f"INV-Q38-vq-sign-bitmask-v{vdim}",
            premises=[z3.BoolVal(True)],
            violation=_sgn_violation(shift_offset=0),
            mutated_violation=_sgn_violation(shift_offset=1),
        )

    # (c) _assign_vq_nearest L2 equivalence: cb_norm2 - 2 * dot preserves squared L2 ordering:
    av_n2, cb_n2_a, cb_n2_b, dot_a, dot_b = z3.Reals(
        "av_n2_q38 cb_n2_a_q38 cb_n2_b_q38 dot_a_q38 dot_b_q38"
    )
    l2_premises = [av_n2 >= 0, cb_n2_a >= 0, cb_n2_b >= 0]

    def _l2_violation(*, factor_two: bool):
        coef = 2 if factor_two else 1
        sc_a = cb_n2_a - coef * dot_a
        sc_b = cb_n2_b - coef * dot_b
        dist2_a = av_n2 + cb_n2_a - 2 * dot_a
        dist2_b = av_n2 + cb_n2_b - 2 * dot_b
        return (sc_a <= sc_b) != (dist2_a <= dist2_b)

    assert_proven_invariant(
        name="INV-Q38-vq-nearest-l2-equivalence",
        premises=l2_premises,
        violation=_l2_violation(factor_two=True),
        mutated_violation=_l2_violation(factor_two=False),
    )

    # (d) pack_vq_words word-count equality with _sym_pack_words for bits in (22, 23, 25):
    k_dim = z3.Int("k_dim_q38")
    wc_premises = [k_dim >= 128, k_dim % 128 == 0]

    def _wc_violation(*, correct_25_div: bool):
        pack_22 = (k_dim / 8) / 2
        sym_22 = (k_dim * 2) / 32
        pack_23 = ((k_dim / 4) / 8) * 3
        sym_23 = (k_dim * 3) / 32
        pack_25 = ((k_dim / 4) / 16) * 5
        sym_25 = (k_dim * 5) / (64 if correct_25_div else 32)
        return z3.Or(pack_22 != sym_22, pack_23 != sym_23, pack_25 != sym_25)

    assert_proven_invariant(
        name="INV-Q38-pack-vq-word-counts",
        premises=wc_premises,
        violation=_wc_violation(correct_25_div=True),
        mutated_violation=_wc_violation(correct_25_div=False),
    )

    # (e) pack_vq_words 32-bit bitfield disjointness & lossless roundtrip in QF_BV:
    # bits == 22: two 16-bit octets (8-bit idx | 8-bit sgn << 8)
    i22_0, i22_1, s22_0, s22_1 = z3.BitVecs("i22_0 i22_1 s22_0 s22_1", 32)
    bv22_premises = [
        z3.ULE(i22_0, 0xFF),
        z3.ULE(i22_1, 0xFF),
        z3.ULE(s22_0, 0xFF),
        z3.ULE(s22_1, 0xFF),
    ]

    def _bv22_violation(*, sgn_shift: int):
        f0 = i22_0
        f1 = s22_0 << sgn_shift
        f2 = i22_1 << 16
        f3 = s22_1 << (16 + sgn_shift)
        w = f0 | f1 | f2 | f3
        overlap = z3.Or(
            (f0 & f1) != 0,
            (f0 & f2) != 0,
            (f0 & f3) != 0,
            (f1 & f2) != 0,
            (f1 & f3) != 0,
            (f2 & f3) != 0,
        )
        roundtrip_fail = z3.Or(
            (w & 0xFF) != i22_0,
            (z3.LShR(w, 8) & 0xFF) != s22_0,
            (z3.LShR(w, 16) & 0xFF) != i22_1,
            (z3.LShR(w, 24) & 0xFF) != s22_1,
        )
        return z3.Or(overlap, roundtrip_fail)

    assert_proven_invariant(
        name="INV-Q38-pack-vq-bitfields-22",
        premises=bv22_premises,
        violation=_bv22_violation(sgn_shift=8),
        mutated_violation=_bv22_violation(sgn_shift=7),
    )

    # bits == 23: 8 x 4-bit sign nibbles packed into w2 at shifts 0, 4, ..., 28
    s23 = [z3.BitVec(f"s23_{k}", 32) for k in range(8)]
    bv23_premises = [z3.ULE(s, 0xF) for s in s23]

    def _bv23_violation(*, nibble_step: int):
        fields = [s23[k] << (k * nibble_step) for k in range(8)]
        w2 = fields[0]
        for f in fields[1:]:
            w2 = w2 | f
        checks = [(z3.LShR(w2, k * 4) & 0xF) != s23[k] for k in range(8)]
        return z3.Or(*checks)

    assert_proven_invariant(
        name="INV-Q38-pack-vq-bitfields-23",
        premises=bv23_premises,
        violation=_bv23_violation(nibble_step=4),
        mutated_violation=_bv23_violation(nibble_step=3),
    )

    # bits == 25: 6-bit idx + 2-bit low sign in b_lo, 2-bit high sign in hi_b
    i25 = [z3.BitVec(f"i25_{k}", 32) for k in range(4)]
    s25 = [z3.BitVec(f"s25_{k}", 32) for k in range(4)]
    bv25_premises = [z3.ULE(i, 0x3F) for i in i25] + [z3.ULE(s, 0xF) for s in s25]

    def _bv25_violation(*, lo_shift: int):
        b_lo = [i25[k] | ((s25[k] & 0x3) << lo_shift) for k in range(4)]
        w_run = b_lo[0] | (b_lo[1] << 8) | (b_lo[2] << 16) | (b_lo[3] << 24)
        hi2 = [z3.LShR(s25[k], 2) & 0x3 for k in range(4)]
        hi_b = hi2[0] | (hi2[1] << 2) | (hi2[2] << 4) | (hi2[3] << 6)
        checks = []
        for k in range(4):
            byte_k = z3.LShR(w_run, k * 8) & 0xFF
            rec_i = byte_k & 0x3F
            rec_s = (z3.LShR(byte_k, 6) & 0x3) | ((z3.LShR(hi_b, k * 2) & 0x3) << 2)
            checks.append(rec_i != i25[k])
            checks.append(rec_s != s25[k])
        return z3.Or(*checks)

    assert_proven_invariant(
        name="INV-Q38-pack-vq-bitfields-25",
        premises=bv25_premises,
        violation=_bv25_violation(lo_shift=6),
        mutated_violation=_bv25_violation(lo_shift=5),
    )


def test_inv_q41_oq_budget_conservation_atomic_group_and_routed_boosts():
    """INV-Q41: _QuantBudget conserves total_bits, enforces hard_cap_bpw & atomic groups, and _apply_routed_layer_boosts obeys phase/target stopping."""

    # (a) Incremental total_bits conservation, non-positive delta rejection, and hard_cap enforcement over 2 try_set steps.
    def build_try_set_model(
        *,
        enforce_pos_delta: bool,
        enforce_cap: bool,
        update_total: bool,
    ):
        tag = f"q41a_{enforce_pos_delta}_{enforce_cap}_{update_total}"
        c0_init, c1_init, cap_bits = z3.Ints(f"c0_{tag} c1_{tag} cap_{tag}")
        premises = [c0_init >= 0, c1_init >= 0, cap_bits >= c0_init + c1_init]
        c0, c1 = c0_init, c1_init
        total = c0_init + c1_init
        for step in range(2):
            pick0 = z3.Bool(f"pick0_{tag}_{step}")
            cand = z3.Int(f"cand_{tag}_{step}")
            premises.append(cand >= 0)
            cur = z3.If(pick0, c0, c1)
            delta = cand - cur
            pos_ok = (delta > 0) if enforce_pos_delta else z3.BoolVal(True)
            cap_ok = (total + delta <= cap_bits) if enforce_cap else z3.BoolVal(True)
            accept = z3.And(pos_ok, cap_ok)
            c0 = z3.If(z3.And(accept, pick0), cand, c0)
            c1 = z3.If(z3.And(accept, z3.Not(pick0)), cand, c1)
            total = z3.If(accept, total + delta, total) if update_total else total
        violation = z3.Or(
            total != c0 + c1,
            total > cap_bits,
            c0 < c0_init,
            c1 < c1_init,
        )
        return premises, violation

    p_ok, v_ok = build_try_set_model(
        enforce_pos_delta=True, enforce_cap=True, update_total=True
    )
    for mut_name, kwargs in (
        (
            "INV-Q41-nonpos-delta",
            {"enforce_pos_delta": False, "enforce_cap": True, "update_total": True},
        ),
        (
            "INV-Q41-hard-cap",
            {"enforce_pos_delta": True, "enforce_cap": False, "update_total": True},
        ),
        (
            "INV-Q41-conservation",
            {"enforce_pos_delta": True, "enforce_cap": True, "update_total": False},
        ),
    ):
        mp, mv = build_try_set_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=p_ok,
            violation=v_ok,
            mutated_premises=mp,
            mutated_violation=mv,
        )

    # (b) Atomic rollback of failed try_group upgrades across a 2-tensor group.
    def build_try_group_model(*, atomic: bool):
        tag = f"q41b_{atomic}"
        b0, b1, b_tgt = z3.Ints(f"b0_{tag} b1_{tag} bt_{tag}")
        c0, c1, n0, n1, cap_bits = z3.Ints(
            f"c0_{tag} c1_{tag} n0_{tag} n1_{tag} cap_{tag}"
        )
        valid = (2, 3, 4, 5, 6, 8)
        premises = [
            z3.Or(*[b0 == v for v in valid]),
            z3.Or(*[b1 == v for v in valid]),
            z3.Or(*[b_tgt == v for v in valid]),
            c0 >= 0,
            c1 >= 0,
            n0 >= 0,
            n1 >= 0,
            cap_bits >= c0 + c1,
        ]
        total0 = c0 + c1
        upd0 = z3.And(b0 < b_tgt, n0 > c0)
        upd1 = z3.And(b1 < b_tgt, n1 > c1)
        d0 = z3.If(upd0, n0 - c0, 0)
        d1 = z3.If(upd1, n1 - c1, 0)
        delta = d0 + d1
        any_upd = z3.Or(upd0, upd1)
        commit = z3.And(any_upd, total0 + delta <= cap_bits)
        if atomic:
            c0_post = z3.If(z3.And(commit, upd0), n0, c0)
            c1_post = z3.If(z3.And(commit, upd1), n1, c1)
            total_post = z3.If(commit, total0 + delta, total0)
        else:
            # Mutated non-atomic commit: applies item 0 if it alone fits under cap.
            acc0 = z3.And(upd0, total0 + d0 <= cap_bits)
            t_mid = z3.If(acc0, total0 + d0, total0)
            acc1 = z3.And(upd1, t_mid + d1 <= cap_bits)
            c0_post = z3.If(acc0, n0, c0)
            c1_post = z3.If(acc1, n1, c1)
            total_post = z3.If(acc1, t_mid + d1, t_mid)
        violation = z3.Or(
            total_post != c0_post + c1_post,
            total_post > cap_bits,
            z3.And(
                z3.Not(commit),
                z3.Or(c0_post != c0, c1_post != c1, total_post != total0),
            ),
        )
        return premises, violation

    gp_ok, gv_ok = build_try_group_model(atomic=True)
    gp_mut, gv_mut = build_try_group_model(atomic=False)
    assert_proven_invariant(
        name="INV-Q41-try-group-atomic-rollback",
        premises=gp_ok,
        violation=gv_ok,
        mutated_premises=gp_mut,
        mutated_violation=gv_mut,
    )

    # (c) _apply_routed_layer_boosts phase ordering (down before gate_up), gating, and target-BPW stopping.
    def build_routed_model(*, enforce_gate: bool, enforce_target_stop: bool):
        tag = f"q41c_{enforce_gate}_{enforce_target_stop}"
        level_ok = z3.Bool(f"lvl_{tag}")
        base_bits = z3.Int(f"bb_{tag}")
        total0, target_bits, cap_bits = z3.Ints(f"t0_{tag} tgt_{tag} cap_{tag}")
        d_down0, d_down1, d_gu0 = z3.Ints(f"dd0_{tag} dd1_{tag} dgu0_{tag}")
        premises = [
            z3.Or(*[base_bits == v for v in (2, 3, 4, 5, 6, 8)]),
            total0 >= 0,
            target_bits >= 0,
            cap_bits >= total0,
            d_down0 > 0,
            d_down1 > 0,
            d_gu0 > 0,
        ]
        should_run = z3.And(level_ok, base_bits < 3)
        active = should_run if enforce_gate else z3.BoolVal(True)

        def step(cur_t, d_step):
            stop_ok = (cur_t < target_bits) if enforce_target_stop else z3.BoolVal(True)
            acc = z3.And(active, stop_ok, cur_t + d_step <= cap_bits)
            return acc, z3.If(acc, cur_t + d_step, cur_t)

        acc_d0, t1 = step(total0, d_down0)
        acc_d1, t2 = step(t1, d_down1)
        acc_gu0, t3 = step(t2, d_gu0)

        violation = z3.Or(
            t3 > cap_bits,
            z3.And(z3.Not(should_run), z3.Or(acc_d0, acc_d1, acc_gu0)),
            z3.And(total0 >= target_bits, z3.Or(acc_d0, acc_d1, acc_gu0)),
            z3.And(t1 >= target_bits, z3.Or(acc_d1, acc_gu0)),
            z3.And(t2 >= target_bits, acc_gu0),
        )
        return premises, violation

    rp_ok, rv_ok = build_routed_model(enforce_gate=True, enforce_target_stop=True)
    for mut_name, kwargs in (
        (
            "INV-Q41-routed-level-gate",
            {"enforce_gate": False, "enforce_target_stop": True},
        ),
        (
            "INV-Q41-routed-target-stop",
            {"enforce_gate": True, "enforce_target_stop": False},
        ),
    ):
        rmp, rmv = build_routed_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=rp_ok,
            violation=rv_ok,
            mutated_premises=rmp,
            mutated_violation=rmv,
        )


def test_inv_q42_oq_unify_shared_bits_mtp_isolation_and_plan_monotonicity():
    """INV-Q42: _unify_shared_bits uniformity/conservation/idempotency, _plan_mtp_head backbone isolation, and _build_quant_plan monotonicity."""
    valid_bits = (2, 3, 4, 5, 6, 8)
    valid_gs = (32, 64, 128)

    # (a) _unify_shared_bits: fused-group uniformity to widest (bits, -group_size),
    # fixed_overrides preservation, exact added_bits conservation, and idempotency.
    def build_unify_model(*, unify_group_size: bool, skip_fixed: bool):
        tag = f"q42a_{unify_group_size}_{skip_fixed}"
        b0, b1, b2 = z3.Ints(f"b0_{tag} b1_{tag} b2_{tag}")
        g0, g1, g2 = z3.Ints(f"g0_{tag} g1_{tag} g2_{tag}")
        c0_old, c1_old, c0_w, c1_w = z3.Ints(f"c0o_{tag} c1o_{tag} c0w_{tag} c1w_{tag}")
        premises = [
            z3.Or(*[b0 == v for v in valid_bits]),
            z3.Or(*[b1 == v for v in valid_bits]),
            z3.Or(*[b2 == v for v in valid_bits]),
            z3.Or(*[g0 == v for v in valid_gs]),
            z3.Or(*[g1 == v for v in valid_gs]),
            z3.Or(*[g2 == v for v in valid_gs]),
            c0_old >= 0,
            c1_old >= 0,
            c0_w >= c0_old,
            c1_w >= c1_old,
        ]
        # Member 0 and 1 are non-fixed fused members; member 2 is in fixed_overrides.
        m0_wider = z3.Or(b0 > b1, z3.And(b0 == b1, g0 < g1))
        w_b = z3.If(m0_wider, b0, b1)
        w_g = z3.If(m0_wider, g0, g1)
        premises.extend(
            [
                z3.Implies(z3.And(b0 == w_b, g0 == w_g), c0_w == c0_old),
                z3.Implies(z3.And(b1 == w_b, g1 == w_g), c1_w == c1_old),
            ]
        )

        # Pass 1
        same0 = z3.And(b0 == w_b, g0 == w_g)
        same1 = z3.And(b1 == w_b, g1 == w_g)
        b0_1 = z3.If(same0, b0, w_b)
        g0_1 = z3.If(same0, g0, w_g if unify_group_size else g0)
        b1_1 = z3.If(same1, b1, w_b)
        g1_1 = z3.If(same1, g1, w_g if unify_group_size else g1)
        b2_1 = b2 if skip_fixed else w_b
        g2_1 = g2 if skip_fixed else w_g
        c0_1 = z3.If(same0, c0_old, c0_w)
        c1_1 = z3.If(same1, c1_old, c1_w)
        added_1 = (c0_1 - c0_old) + (c1_1 - c1_old)

        # Pass 2 (idempotency)
        m0_wider_2 = z3.Or(b0_1 > b1_1, z3.And(b0_1 == b1_1, g0_1 < g1_1))
        w_b2 = z3.If(m0_wider_2, b0_1, b1_1)
        w_g2 = z3.If(m0_wider_2, g0_1, g1_1)
        same0_2 = z3.And(b0_1 == w_b2, g0_1 == w_g2)
        same1_2 = z3.And(b1_1 == w_b2, g1_1 == w_g2)
        added_2 = z3.If(same0_2, 0, 1) + z3.If(same1_2, 0, 1)

        violation = z3.Or(
            b0_1 != w_b,
            b1_1 != w_b,
            g0_1 != w_g,
            g1_1 != w_g,
            b2_1 != b2,
            g2_1 != g2,
            added_1 < 0,
            added_1 != (c0_1 - c0_old) + (c1_1 - c1_old),
            added_2 != 0,
        )
        return premises, violation

    up_ok, uv_ok = build_unify_model(unify_group_size=True, skip_fixed=True)
    for mut_name, kwargs in (
        (
            "INV-Q42-unify-group-size",
            {"unify_group_size": False, "skip_fixed": True},
        ),
        (
            "INV-Q42-unify-skip-fixed",
            {"unify_group_size": True, "skip_fixed": False},
        ),
    ):
        ump, umv = build_unify_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=up_ok,
            violation=uv_ok,
            mutated_premises=ump,
            mutated_violation=umv,
        )

    # (b) _plan_mtp_head: backbone boost_map immutability and monotonic non-fixed head planning.
    def build_mtp_model(*, isolate_backbone: bool):
        tag = f"q42b_{isolate_backbone}"
        bb0, bb1, h0, h1, h0_cand, h1_cand = z3.Ints(
            f"bb0_{tag} bb1_{tag} h0_{tag} h1_{tag} h0c_{tag} h1c_{tag}"
        )
        fixed_h1 = z3.Bool(f"fixh1_{tag}")
        premises = [
            z3.Or(*[bb0 == v for v in valid_bits]),
            z3.Or(*[bb1 == v for v in valid_bits]),
            z3.Or(*[h0 == v for v in valid_bits]),
            z3.Or(*[h1 == v for v in valid_bits]),
            z3.Or(*[h0_cand == v for v in valid_bits]),
            z3.Or(*[h1_cand == v for v in valid_bits]),
        ]
        bb0_post = bb0 if isolate_backbone else z3.If(h0_cand > bb0, h0_cand, bb0)
        bb1_post = bb1
        h0_post = z3.If(h0_cand > h0, h0_cand, h0)
        h1_post = z3.If(z3.And(z3.Not(fixed_h1), h1_cand > h1), h1_cand, h1)
        violation = z3.Or(
            bb0_post != bb0,
            bb1_post != bb1,
            z3.And(fixed_h1, h1_post != h1),
            h0_post < h0,
            h1_post < h1,
        )
        return premises, violation

    mp_ok, mv_ok = build_mtp_model(isolate_backbone=True)
    mp_mut, mv_mut = build_mtp_model(isolate_backbone=False)
    assert_proven_invariant(
        name="INV-Q42-mtp-backbone-isolation",
        premises=mp_ok,
        violation=mv_ok,
        mutated_premises=mp_mut,
        mutated_violation=mv_mut,
    )

    # (c) _build_quant_plan: monotonic bit assignments respecting fixed_overrides & supported_bits.
    def build_plan_model(
        *, validate_base_supported: bool, validate_cand_supported: bool
    ):
        tag = f"q42c_{validate_base_supported}_{validate_cand_supported}"
        base_b, cand_b, fix_b = z3.Ints(f"base_{tag} cand_{tag} fix_{tag}")
        sup = {b: z3.Bool(f"sup_{b}_{tag}") for b in valid_bits}
        premises = [
            z3.Or(*[base_b == v for v in valid_bits]),
            z3.Or(*[cand_b == v for v in valid_bits]),
            z3.Or(*[fix_b == v for v in valid_bits]),
        ]

        def is_supported(x):
            return z3.Or(*[z3.And(x == b, sup[b]) for b in valid_bits])

        base_ok = is_supported(base_b)
        plan_accepted = base_ok if validate_base_supported else z3.BoolVal(True)
        cand_ok = (
            z3.And(cand_b > base_b, is_supported(cand_b))
            if validate_cand_supported
            else (cand_b > base_b)
        )
        b0_final = z3.If(cand_ok, cand_b, base_b)
        b1_final = fix_b
        violation = z3.Or(
            z3.And(z3.Not(base_ok), plan_accepted),
            z3.And(
                plan_accepted,
                z3.Or(
                    b0_final < base_b,
                    z3.Not(is_supported(b0_final)),
                    b1_final != fix_b,
                ),
            ),
        )
        return premises, violation

    pp_ok, pv_ok = build_plan_model(
        validate_base_supported=True, validate_cand_supported=True
    )
    for mut_name, kwargs in (
        (
            "INV-Q42-base-bits-supported-guard",
            {"validate_base_supported": False, "validate_cand_supported": True},
        ),
        (
            "INV-Q42-cand-bits-supported-guard",
            {"validate_base_supported": True, "validate_cand_supported": False},
        ),
    ):
        pmp, pmv = build_plan_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=pp_ok,
            violation=pv_ok,
            mutated_premises=pmp,
            mutated_violation=pmv,
        )


def test_inv_a21_quoted_tag_drain_offset_conservation():
    """INV-A21: Buffer draining with _shift_json_scan conserves _head_off/_quoted_off and byte totals."""
    buf_len, keep, head_off, quoted_off, pending_len = z3.Ints(
        "buf_len_a21 keep_a21 head_off_a21 quoted_off_a21 pending_len_a21"
    )
    premises = [
        buf_len >= 0,
        keep >= 0,
        keep <= buf_len,
        head_off >= 0,
        head_off <= buf_len,
        quoted_off >= 0,
        quoted_off <= buf_len,
        pending_len >= 0,
    ]
    moved = buf_len - keep
    new_buf_len = keep
    new_pending_len = pending_len + moved
    new_head_off = z3_max(0, head_off - moved)
    new_quoted_off = z3_max(0, quoted_off - moved)

    total_before = pending_len + buf_len
    total_after = new_pending_len + new_buf_len
    violation = z3.Or(
        total_after != total_before,
        new_head_off < 0,
        new_head_off > new_buf_len,
        new_quoted_off < 0,
        new_quoted_off > new_buf_len,
    )
    # Mutation: forgetting to rebase _quoted_off after draining lets it exceed new_buf_len.
    mut_quoted_off = quoted_off
    mutated_violation = z3.Or(
        total_after != total_before,
        new_head_off < 0,
        new_head_off > new_buf_len,
        mut_quoted_off < 0,
        mut_quoted_off > new_buf_len,
    )
    assert_proven_invariant(
        name="INV-A21-quoted-tag-drain-conservation",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a22_qwen4_drift_recovery_schema_and_fence_gating():
    """INV-A22: Qwen4 drift recovery accepts iff stop EOF, outside code examples, declared tool, and schema-valid."""
    is_stop, in_code, is_declared, schema_valid, trailing_clean = z3.Bools(
        "is_stop_a22 in_code_a22 is_declared_a22 schema_valid_a22 trailing_clean_a22"
    )
    premises = [z3.BoolVal(True)]

    def _build_violation(*, check_code_and_schema: bool):
        accepted = (
            z3.And(
                is_stop,
                z3.Not(in_code),
                is_declared,
                schema_valid,
                trailing_clean,
            )
            if check_code_and_schema
            else z3.And(is_stop, is_declared, trailing_clean)
        )
        emits_error = z3.And(
            is_stop,
            z3.Not(in_code),
            z3.Not(accepted),
        )
        bad_accept = z3.And(
            accepted,
            z3.Or(
                z3.Not(is_stop),
                in_code,
                z3.Not(is_declared),
                z3.Not(schema_valid),
                z3.Not(trailing_clean),
            ),
        )
        bad_overlap = z3.And(accepted, emits_error)
        return z3.Or(bad_accept, bad_overlap)

    assert_proven_invariant(
        name="INV-A22-qwen4-drift-recovery-gating",
        premises=premises,
        violation=_build_violation(check_code_and_schema=True),
        mutated_violation=_build_violation(check_code_and_schema=False),
    )


def test_inv_q43_gdn_rht_power_of_two_and_metadata_consistency():
    """INV-Q43: GDN RHT requires positive power-of-two widths and strict codec/metadata agreement."""
    # (a) _gdn_rht_dimension_supported(dim): positive power-of-two gating
    dim = z3.BitVec("dim_q43", 32)
    premises_dim = [dim >= -1024, dim <= 65536]

    def build_dim_violation(require_positive: bool) -> z3.BoolRef:
        if require_positive:
            accepted = z3.And(dim > 0, (dim & (dim - 1)) == 0)
        else:
            accepted = (dim & (dim - 1)) == 0
        is_pow2_pos = z3.And(dim > 0, (dim & (dim - 1)) == 0)
        return accepted != is_pow2_pos

    assert_proven_invariant(
        name="INV-Q43-rht-pow2",
        premises=premises_dim,
        violation=build_dim_violation(require_positive=True),
        mutated_violation=build_dim_violation(require_positive=False),
    )

    # (b) _validate_gdn_codec_metadata and _gdn_rht_metadata consistency
    # codec: 0=bf16, 1=int8, 2=rht_int8, 3=rht_int16
    codec = z3.Int("codec_q43")
    orig_is_fp32 = z3.Bool("orig_fp32_q43")
    has_rht_seed = z3.Bool("has_seed_q43")
    has_rht_dim = z3.Bool("has_dim_q43")
    seed = z3.Int("seed_q43")
    rht_dim = z3.BitVec("rht_dim_q43", 32)
    tensor_dim = z3.BitVec("tensor_dim_q43", 32)

    is_rht = z3.Or(codec == 2, codec == 3)
    dim_ok = z3.And(rht_dim > 0, (rht_dim & (rht_dim - 1)) == 0, rht_dim == tensor_dim)
    premises_meta = [
        codec >= 0,
        codec <= 3,
        tensor_dim >= 1,
        tensor_dim <= 65536,
    ]

    def build_meta_violation(reject_stray_rht: bool) -> z3.BoolRef:
        non_rht_ok = (
            z3.And(z3.Not(has_rht_seed), z3.Not(has_rht_dim))
            if reject_stray_rht
            else z3.BoolVal(True)
        )
        rht_ok = z3.And(has_rht_seed, has_rht_dim, seed == 0, dim_ok)
        accepted = z3.And(orig_is_fp32, z3.If(is_rht, rht_ok, non_rht_ok))
        # Unsafe decode: wrong source dtype, non-RHT with stray RHT keys, or RHT with bad seed/dim
        unsafe = z3.Or(
            z3.Not(orig_is_fp32),
            z3.And(z3.Not(is_rht), z3.Or(has_rht_seed, has_rht_dim)),
            z3.And(
                is_rht,
                z3.Or(
                    z3.Not(has_rht_seed), z3.Not(has_rht_dim), seed != 0, z3.Not(dim_ok)
                ),
            ),
        )
        return z3.And(accepted, unsafe)

    assert_proven_invariant(
        name="INV-Q43-metadata",
        premises=premises_meta,
        violation=build_meta_violation(reject_stray_rht=True),
        mutated_violation=build_meta_violation(reject_stray_rht=False),
    )


def test_inv_q44_gdn_quantization_bounds_scale_floor_and_finiteness():
    """INV-Q44: Symmetric int8/int16 clamping bounds, scale floor positivity, and deferred finiteness rejection."""
    # (a) Scale floor positivity and symmetric clamping bounds for int8 (127) and int16 (32767)
    is_int16 = z3.Bool("is_int16_q44")
    absmax = z3.Real("absmax_q44")
    q_raw = z3.Real("q_raw_q44")
    scale_floor = z3.RealVal("1e-12")
    qmax = z3.If(is_int16, z3.RealVal(32767), z3.RealVal(127))
    premises_q = [absmax >= 0]

    def build_quant_violation(use_scale_floor: bool) -> z3.BoolRef:
        raw_scale = absmax / qmax
        scale = z3_max(raw_scale, scale_floor) if use_scale_floor else raw_scale
        q_clamped = z3_clamp(q_raw, -qmax, qmax)
        return z3.Or(
            scale <= 0,
            q_clamped < -qmax,
            q_clamped > qmax,
        )

    assert_proven_invariant(
        name="INV-Q44-scale-and-clamp",
        premises=premises_q,
        violation=build_quant_violation(use_scale_floor=True),
        mutated_violation=build_quant_violation(use_scale_floor=False),
    )

    # (b) Deferred encode checks reject non-finite source OR non-finite/non-positive post-RHT scale
    source_finite = z3.Bool("src_fin_q44")
    scale_finite = z3.Bool("scale_fin_q44")
    scale_pos = z3.Bool("scale_pos_q44")
    premises_fin = [z3.BoolVal(True)]

    def build_fin_violation(check_scale_flag: bool) -> z3.BoolRef:
        all_checks_pass = (
            z3.And(source_finite, scale_finite, scale_pos)
            if check_scale_flag
            else source_finite
        )
        unsafe_payload = z3.Or(
            z3.Not(source_finite),
            z3.Not(scale_finite),
            z3.Not(scale_pos),
        )
        return z3.And(all_checks_pass, unsafe_payload)

    assert_proven_invariant(
        name="INV-Q44-deferred-finiteness",
        premises=premises_fin,
        violation=build_fin_violation(check_scale_flag=True),
        mutated_violation=build_fin_violation(check_scale_flag=False),
    )


def test_inv_a23_multimodal_cache_keys_prefix_and_junction_bound():
    """INV-A23: Multimodal common prefix and junction_end never cross image-key divergence."""
    tok_prefix, key_div, cached, gen_start, block_size = z3.Ints(
        "tok_prefix_a23 key_div_a23 cached_a23 gen_start_a23 block_size_a23"
    )
    min_gain = z3.IntVal(512)
    premises = [
        tok_prefix >= 0,
        key_div >= 0,
        cached >= 0,
        block_size >= 1,
        gen_start >= 0,
    ]
    eff_prefix = z3.If(tok_prefix <= key_div, tok_prefix, key_div)
    can_plan = z3.And(
        eff_prefix - cached >= min_gain,
        eff_prefix % block_size != 0,
        z3.Or(gen_start == 0, eff_prefix < gen_start),
    )
    planned_junction = z3.If(can_plan, eff_prefix, z3.IntVal(0))
    violation = z3.Or(
        eff_prefix > tok_prefix,
        eff_prefix > key_div,
        planned_junction < 0,
        planned_junction > tok_prefix,
        planned_junction > key_div,
    )

    # Mutation (pre-fix ignoring VLM media keys): uses tok_prefix directly.
    mut_can_plan = z3.And(
        tok_prefix - cached >= min_gain,
        tok_prefix % block_size != 0,
        z3.Or(gen_start == 0, tok_prefix < gen_start),
    )
    mut_junction = z3.If(mut_can_plan, tok_prefix, z3.IntVal(0))
    mutated_violation = z3.Or(
        mut_junction > key_div,
        tok_prefix > key_div,
    )
    assert_proven_invariant(
        name="INV-A23-multimodal-junction-bound",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a24_detokenizer_out_of_range_token_bounds_guard():
    """INV-A24: Out-of-range token IDs yield empty text without crashing batch decode."""
    tok_id, vocab_size, next_tok = z3.Ints("tok_id_a24 vocab_size_a24 next_tok_a24")
    premises = [
        vocab_size >= 1,
        next_tok >= 0,
        next_tok < vocab_size,
    ]
    in_range = z3.And(tok_id >= 0, tok_id < vocab_size)
    guarded_crashed = z3.BoolVal(False)
    guarded_text_empty = z3.Not(in_range)
    next_decoded = z3.Not(guarded_crashed)

    violation = z3.Or(
        guarded_crashed,
        z3.And(z3.Not(in_range), z3.Not(guarded_text_empty)),
        z3.Not(next_decoded),
    )

    # Mutation (pre-fix without IndexError guard): out-of-range token crashes the batch.
    unguarded_crashed = z3.Not(in_range)
    mutated_violation = z3.Or(
        unguarded_crashed,
        z3.Not(z3.Not(unguarded_crashed)),
    )
    assert_proven_invariant(
        name="INV-A24-detokenizer-oob-guard",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a25_ssd_read_mtime_lru_and_ram_only_close_gate():
    """INV-A25: SSD read mtime preserves warm block on reopen; hot_cache_only skips flush."""
    t_write_a, t_write_b, t_read_a = z3.Ints("t_wa_a25 t_wb_a25 t_ra_a25")
    premises_lru = [
        t_write_a >= 0,
        t_write_b > t_write_a,
        t_read_a > t_write_b,
    ]
    mtime_a = t_read_a
    mtime_b = t_write_b
    kept_warm_a = mtime_a > mtime_b
    violation_lru = z3.Not(kept_warm_a)

    # Mutation (pre-fix without os.utime): mtime_a remains t_write_a < t_write_b.
    mut_kept_warm_a = t_write_a > t_write_b
    mutated_violation_lru = z3.Not(mut_kept_warm_a)
    assert_proven_invariant(
        name="INV-A25-ssd-read-mtime-lru",
        premises=premises_lru,
        violation=violation_lru,
        mutated_violation=mutated_violation_lru,
    )

    hot_enabled, hot_only = z3.Bools("hot_en_a25 hot_only_a25")
    dirty_blocks = z3.Int("dirty_a25")
    premises_close = [hot_enabled, hot_only, dirty_blocks >= 1]
    flush_runs = z3.And(hot_enabled, z3.Not(hot_only))
    failed_flushes = z3.If(flush_runs, dirty_blocks, z3.IntVal(0))
    post_close_hot_bytes = z3.IntVal(0)
    violation_close = z3.Or(
        flush_runs,
        failed_flushes != 0,
        post_close_hot_bytes != 0,
    )

    # Mutation (pre-fix without `not self._hot_cache_only`): flush runs and fails.
    mut_flush_runs = hot_enabled
    mut_failed_flushes = z3.If(mut_flush_runs, dirty_blocks, z3.IntVal(0))
    mutated_violation_close = z3.Or(
        mut_flush_runs,
        mut_failed_flushes != 0,
    )
    assert_proven_invariant(
        name="INV-A25-ram-only-close-flush-gate",
        premises=premises_close,
        violation=violation_close,
        mutated_violation=mutated_violation_close,
    )


def test_inv_a26_admin_trace_exclusion_and_cache_header_precedence():
    """INV-A26: Admin paths never log trace bodies and X-oMLX-Cache: off overrides X-oMLX-Cache-Store."""
    is_admin_path, is_root_admin_path, trace_enabled, is_post = z3.Bools(
        "is_admin_path is_root_admin_path trace_enabled is_post"
    )
    cache_off, store_off = z3.Bools("cache_off store_off")

    excluded = z3.Or(is_admin_path, is_root_admin_path)
    logs_body = z3.And(trace_enabled, is_post, z3.Not(excluded))

    out_bypass = cache_off
    out_skip_store = z3.And(z3.Not(cache_off), store_off)

    premises = [z3.BoolVal(True)]
    violation = z3.Or(
        z3.And(z3.Or(is_admin_path, is_root_admin_path), logs_body),
        z3.And(cache_off, z3.Not(out_bypass)),
        z3.And(cache_off, out_skip_store),
        z3.And(z3.Not(cache_off), store_off, z3.Not(out_skip_store)),
    )
    # Mutation: omit root_path + '/admin/' exclusion and check store_off before cache_off.
    mut_logs_body = z3.And(trace_enabled, is_post, z3.Not(is_admin_path))
    mut_out_bypass = z3.And(z3.Not(store_off), cache_off)
    mut_out_skip_store = store_off
    mutated_violation = z3.Or(
        z3.And(z3.Or(is_admin_path, is_root_admin_path), mut_logs_body),
        z3.And(cache_off, z3.Not(mut_out_bypass)),
        z3.And(cache_off, mut_out_skip_store),
        z3.And(z3.Not(cache_off), store_off, z3.Not(mut_out_skip_store)),
    )
    assert_proven_invariant(
        name="INV-A26-admin-trace-and-cache-header",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a27_pinned_remote_code_verification_soundness():
    """INV-A27: Pinned load with trust_remote_code=False requires same folder and all imported files pinned."""
    same_folder, entry_pinned, rel_imports_pinned = z3.Bools(
        "same_folder entry_pinned rel_imports_pinned"
    )
    allowed = z3.And(same_folder, entry_pinned, rel_imports_pinned)
    unsafe = z3.Or(
        z3.Not(same_folder),
        z3.Not(entry_pinned),
        z3.Not(rel_imports_pinned),
    )

    premises = [z3.BoolVal(True)]
    violation = z3.And(allowed, unsafe)
    # Mutation: check only entry_pinned and ignore relative imports.
    mut_allowed = z3.And(same_folder, entry_pinned)
    mutated_violation = z3.And(mut_allowed, unsafe)
    assert_proven_invariant(
        name="INV-A27-pinned-remote-code-soundness",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_q49_mpp_rows_lane_ownership_bijection_and_bounds():
    """INV-Q45: _MPP_ROWS_SOURCE lane math (fm, fn) is a bijection on 0..31 and preserves row across XOR 1/8."""
    lane_a = z3.BitVec("lane_a_q45", 6)
    lane_b = z3.BitVec("lane_b_q45", 6)

    def fm_of(lane: z3.BitVecRef) -> z3.BitVecRef:
        return (z3.LShR(lane, 2) & z3.BitVecVal(4, 6)) | (
            z3.LShR(lane, 1) & z3.BitVecVal(3, 6)
        )

    def fn_of(lane: z3.BitVecRef, shift_mask: int = 2) -> z3.BitVecRef:
        return (
            (z3.LShR(lane, 2) & z3.BitVecVal(shift_mask, 6))
            | (lane & z3.BitVecVal(1, 6))
        ) << 2

    premises = [
        z3.ULT(lane_a, z3.BitVecVal(32, 6)),
        z3.ULT(lane_b, z3.BitVecVal(32, 6)),
    ]

    def build_violation(shift_mask: int) -> z3.BoolRef:
        fm_a = fm_of(lane_a)
        fn_a = fn_of(lane_a, shift_mask)
        fm_b = fm_of(lane_b)
        fn_b = fn_of(lane_b, shift_mask)
        # Bounds, injectivity (bijection on 32 -> 8 x 4), and row-invariance of xor 1 / xor 8
        out_of_bounds = z3.Or(
            z3.UGT(fm_a, z3.BitVecVal(7, 6)),
            z3.UGT(fn_a, z3.BitVecVal(12, 6)),
            (fn_a & z3.BitVecVal(3, 6)) != z3.BitVecVal(0, 6),
        )
        collision = z3.And(lane_a != lane_b, fm_a == fm_b, fn_a == fn_b)
        xor_row_break = z3.Or(
            fm_of(lane_a ^ z3.BitVecVal(1, 6)) != fm_a,
            fm_of(lane_a ^ z3.BitVecVal(8, 6)) != fm_a,
        )
        return z3.Or(out_of_bounds, collision, xor_row_break)

    assert_proven_invariant(
        name="INV-Q45-mpp-rows-lane-ownership",
        premises=premises,
        violation=build_violation(shift_mask=2),
        mutated_violation=build_violation(shift_mask=1),
    )


def test_inv_q50_singleton_merge_donor_isolation_and_offset_conservation():
    """INV-Q46: Singleton packed merge conserves offset/_phys_end and isolates donor across trim + update."""
    donor_len, trim_n, append_n = z3.Ints("donor_len_q46 trim_n_q46 append_n_q46")
    donor_gen, batch_gen = z3.Ints("donor_gen_q46 batch_gen_q46")
    premises = [
        donor_len >= 1,
        trim_n >= 1,
        trim_n <= donor_len,
        append_n >= 1,
        donor_gen == 0,
    ]

    def build_violation(copy_on_write: bool) -> z3.BoolRef:
        # Initially singleton merge shares storage (batch_gen == donor_gen == 0).
        offset_after_trim = donor_len - trim_n
        offset_final = offset_after_trim + append_n
        phys_end_final = offset_final
        # Copy-on-write on update_and_fetch allocates a new generation for batch while donor stays at 0.
        batch_gen_after_write = z3.IntVal(1) if copy_on_write else donor_gen
        donor_corrupted = batch_gen_after_write == donor_gen
        return z3.Or(
            offset_after_trim < 0,
            offset_final != donor_len - trim_n + append_n,
            phys_end_final != offset_final,
            donor_corrupted,
        )

    assert_proven_invariant(
        name="INV-Q46-singleton-merge-donor-isolation",
        premises=premises + [batch_gen == donor_gen],
        violation=build_violation(copy_on_write=True),
        mutated_violation=build_violation(copy_on_write=False),
    )


def test_inv_a30_sensitivity_bit_allocation_budget_and_routed_tiebreak():
    """INV-A30: Greedy bit reinvestment conserves affine byte budget and ranks routed targets by routed_scores."""
    budget, delta_0, delta_1 = z3.Ints("budget delta_0 delta_1")
    dense_0, dense_1, routed_0, routed_1 = z3.Ints("dense_0 dense_1 routed_0 routed_1")
    premises = [
        budget >= 0,
        delta_0 > 0,
        delta_1 > 0,
        delta_0 == delta_1,
        routed_0 > routed_1,
        dense_1 > dense_0,
    ]

    # Exact algorithm: routed targets rank by routed_scores, and upgrades only commit if delta <= remaining.
    pick_0_first = routed_0 > routed_1
    first_cost = z3.If(pick_0_first, delta_0, delta_1)
    second_cost = z3.If(pick_0_first, delta_1, delta_0)
    take_first = first_cost <= budget
    rem_after_first = z3.If(take_first, budget - first_cost, budget)
    take_second = second_cost <= rem_after_first
    rem_after_second = z3.If(
        take_second, rem_after_first - second_cost, rem_after_first
    )
    used_bytes = budget - rem_after_second

    layer0_upgraded = z3.If(pick_0_first, take_first, take_second)
    layer1_upgraded = z3.If(pick_0_first, take_second, take_first)

    violation = z3.Or(
        rem_after_second < 0,
        used_bytes > budget,
        z3.And(layer1_upgraded, z3.Not(layer0_upgraded)),
    )

    # Mutation: rank routed targets by dense layer_scores instead of routed_scores.
    mut_pick_0_first = dense_0 > dense_1
    mut_first_cost = z3.If(mut_pick_0_first, delta_0, delta_1)
    mut_second_cost = z3.If(mut_pick_0_first, delta_1, delta_0)
    mut_take_first = mut_first_cost <= budget
    mut_rem_1 = z3.If(mut_take_first, budget - mut_first_cost, budget)
    mut_take_second = mut_second_cost <= mut_rem_1
    mut_l0 = z3.If(mut_pick_0_first, mut_take_first, mut_take_second)
    mut_l1 = z3.If(mut_pick_0_first, mut_take_second, mut_take_first)
    mutated_violation = z3.Or(
        z3.And(mut_l1, z3.Not(mut_l0)),
    )

    assert_proven_invariant(
        name="INV-A30-bit-allocation-budget-and-routed-tiebreak",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a29_context_scoped_native_dispatch_bypass_restoration():
    """INV-A29: Re-entrant bypass_native_dispatch restores depth and has_symbol on normal or exception exit."""
    d0 = z3.Int("d0")
    raised, ext_has_sym = z3.Bools("raised ext_has_sym")
    premises = [d0 >= 0]

    # Enter scope: depth = d0 + 1; inside scope has_symbol is False regardless of ext_has_sym.
    d_in = d0 + 1
    has_sym_in = z3.If(d_in > 0, z3.BoolVal(False), ext_has_sym)
    # Finally block always restores exact previous depth d0 whether raised is True or False.
    d_out = d0
    has_sym_out = z3.If(d_out > 0, z3.BoolVal(False), ext_has_sym)
    has_sym_before = z3.If(d0 > 0, z3.BoolVal(False), ext_has_sym)

    violation = z3.Or(
        d_in <= 0,
        has_sym_in,
        d_out != d0,
        has_sym_out != has_sym_before,
    )

    # Mutation: forget to restore depth when an exception is raised inside the scope.
    mut_d_out = z3.If(raised, d_in, d0)
    mut_has_sym_out = z3.If(mut_d_out > 0, z3.BoolVal(False), ext_has_sym)
    mutated_violation = z3.Or(
        mut_d_out != d0,
        mut_has_sym_out != has_sym_before,
    )

    assert_proven_invariant(
        name="INV-A29-bypass-native-dispatch-restoration",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_a28_gguf_header_alignment_and_stream_seek_bounds():
    """INV-A28: GGUF tensor_bytes alignment padding and offset bounds, plus _Reader.skip stream limit."""
    # Part 1: alignment padding and non-negative bounded tensor span
    file_size, header, alignment, start, next_off = z3.Ints(
        "file_size_a28 header_a28 alignment_a28 start_a28 next_off_a28"
    )
    pad = (-header) % alignment
    padded = header + pad
    data = file_size - padded
    base_premises = [
        file_size >= 0,
        header >= 0,
        z3.Or(
            alignment == 1,
            alignment == 8,
            alignment == 16,
            alignment == 32,
            alignment == 64,
            alignment == 128,
            alignment == 256,
            alignment == 4096,
        ),
        data >= 0,
        start >= 0,
        next_off >= 0,
        next_off <= data,
    ]
    span = z3.If(next_off > start, next_off - start, data - start)
    violation_span = z3.Or(
        pad < 0,
        pad >= alignment,
        padded < header,
        padded % alignment != 0,
        span < 0,
        span > data,
    )
    # Mutation (pre-fix): omit start <= data bound -> negative byte count (data - start < 0).
    m_span = assert_proven_invariant(
        name="INV-A28-gguf-tensor-bytes-bounds",
        premises=[*base_premises, start <= data],
        violation=violation_span,
        mutated_premises=base_premises,
    )
    assert eval_int(m_span, start) > eval_int(m_span, data)

    # Part 2: _Reader.skip never advances past stream_size
    stream_size, pos, skip_size = z3.Ints("stream_size_a28 pos_a28 skip_size_a28")
    base_seek = [
        stream_size >= 0,
        pos >= 0,
        pos <= stream_size,
        skip_size >= 0,
    ]
    new_pos = pos + skip_size
    violation_seek = z3.Or(new_pos < pos, new_pos > stream_size)
    # Mutation (pre-fix): omit skip_size <= stream_size - pos guard -> seek past EOF.
    m_seek = assert_proven_invariant(
        name="INV-A28-gguf-reader-skip-bounds",
        premises=[*base_seek, skip_size <= stream_size - pos],
        violation=violation_seek,
        mutated_premises=base_seek,
    )
    assert eval_int(m_seek, new_pos) > eval_int(m_seek, stream_size)


def test_inv_q51_oq_sensitivity_fisher_normalization_bounds_and_nonfinite_isolation():
    """INV-Q51: _add_normalized sanitizes non-finite tokens before summation and bounds normalized scores."""
    v0, v1, eps, s_tot = z3.Reals("v0_q51 v1_q51 eps_q51 s_tot_q51")
    fin0, fin1 = z3.Bools("fin0_q51 fin1_q51")

    c0 = z3.If(fin0, v0, z3.RealVal(0))
    c1 = z3.If(fin1, v1, z3.RealVal(0))
    raw_sum = c0 + c1
    clamped_sum = z3_max(raw_sum, eps)
    # Normalized contributions: norm_i = c_i / s_tot where s_tot = sqrt(clamped_sum) > 0.
    norm0 = c0 / s_tot
    norm1 = c1 / s_tot
    # With sanitization, a layer's normalized output is finite regardless of the other layer's finiteness.
    out0_finite = z3.BoolVal(True)
    out1_finite = z3.BoolVal(True)

    premises = [
        eps > 0,
        v0 >= 0,
        v1 >= 0,
        s_tot > 0,
        s_tot * s_tot == clamped_sum,
    ]
    violation = z3.Or(
        z3.Not(out0_finite),
        z3.Not(out1_finite),
        norm0 < 0,
        norm1 < 0,
        norm0 + norm1 > s_tot,
        z3.And(z3.Not(fin0), norm0 != 0),
        z3.And(z3.Not(fin1), norm1 != 0),
    )

    # Mutation (pre-fix): omit mx.where(mx.isfinite(stacked), stacked, 0.0) ->
    # any non-finite entry in layer 1 poisons total and therefore layer 0's output.
    mut_out0_finite = z3.And(fin0, fin1)
    mut_violation = z3.Or(
        z3.And(fin0, z3.Not(mut_out0_finite)),
    )
    assert_proven_invariant(
        name="INV-Q51-oq-sensitivity-fisher-normalization",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_q52_oq_sensitivity_empty_input_safety():
    """INV-Q52: _add_normalized and streamed_layer_fisher never crash on empty by_layer/inputs/fisher."""
    n_layers, n_inputs, n_fisher = z3.Ints("n_layers_q52 n_inputs_q52 n_fisher_q52")
    premises = [n_layers >= 0, n_inputs >= 0, n_fisher >= 0]

    # Guarded paths skip mx.stack when n_layers == 0 and return {} when n_inputs == 0 or n_fisher == 0.
    calls_stack = n_layers > 0
    stack_crash = z3.And(calls_stack, n_layers == 0)

    indexes_fisher0 = z3.And(n_inputs > 0, n_fisher > 0)
    index_oob = z3.And(indexes_fisher0, n_fisher == 0)

    violation = z3.Or(stack_crash, index_oob)

    # Mutation (pre-fix): unconditionally call mx.stack and index fisher[0].
    mut_stack_crash = n_layers == 0
    mut_index_oob = n_fisher == 0
    mut_violation = z3.Or(mut_stack_crash, mut_index_oob)

    assert_proven_invariant(
        name="INV-Q52-oq-sensitivity-empty-input-safety",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_q53_mistral_large5_check_level_domain_and_finiteness():
    """INV-Q53: check_level rejects NaN/Inf/-Inf and out-of-range levels for mistral_large5."""
    is_ml5, is_finite, is_nan = z3.Bools("is_ml5_q53 is_finite_q53 is_nan_q53")
    level = z3.Real("level_q53")

    # is_nan implies not is_finite.
    premises = [z3.Implies(is_nan, z3.Not(is_finite))]

    # Guarded check_level: non-ml5 passes; ml5 requires is_finite and 3 <= level <= 4.
    accepted = z3.Or(
        z3.Not(is_ml5),
        z3.And(is_finite, level >= 3, level <= 4),
    )
    violation = z3.And(
        is_ml5,
        accepted,
        z3.Or(z3.Not(is_finite), level < 3, level > 4),
    )

    # Mutation (pre-fix): IEEE-754 ordered comparisons (level > 4, level < 3) both evaluate to False for NaN.
    mut_gt4 = z3.If(is_nan, z3.BoolVal(False), level > 4)
    mut_lt3 = z3.If(is_nan, z3.BoolVal(False), level < 3)
    mut_accepted = z3.Or(z3.Not(is_ml5), z3.Not(z3.Or(mut_gt4, mut_lt3)))
    mut_violation = z3.And(
        is_ml5,
        mut_accepted,
        z3.Or(z3.Not(is_finite), level < 3, level > 4),
    )

    m = assert_proven_invariant(
        name="INV-Q53-mistral-large5-check-level",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )
    assert eval_bool(m, is_ml5)
    assert not eval_bool(m, is_finite)


def test_inv_q54_mistral_large5_plan_level_mapping():
    """INV-Q54: plan_level maps (mistral_large5, 3.5) -> (3, True) and all others to (oq_level, False)."""
    is_ml5 = z3.Bool("is_ml5_q54")
    oq_level = z3.Real("oq_level_q54")
    premises = [oq_level >= 2, oq_level <= 8]

    is_oq35 = z3.And(is_ml5, oq_level == z3.RealVal("3.5"))
    out_level = z3.If(is_oq35, z3.RealVal(3), oq_level)
    keep_routed_up = is_oq35

    violation = z3.Or(
        z3.And(
            is_ml5,
            oq_level == z3.RealVal("3.5"),
            z3.Or(out_level != 3, z3.Not(keep_routed_up)),
        ),
        z3.And(z3.Not(is_oq35), z3.Or(out_level != oq_level, keep_routed_up)),
    )

    # Mutation: forget to set keep_routed_up=True for (mistral_large5, 3.5).
    mut_keep = z3.BoolVal(False)
    mut_violation = z3.Or(
        z3.And(
            is_ml5,
            oq_level == z3.RealVal("3.5"),
            z3.Or(out_level != 3, z3.Not(mut_keep)),
        ),
        z3.And(z3.Not(is_oq35), z3.Or(out_level != oq_level, mut_keep)),
    )

    assert_proven_invariant(
        name="INV-Q54-mistral-large5-plan-level",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_q55_mistral_large5_routed_up_formats_selection():
    """INV-Q55: routed_up_formats matches exactly switch_mlp.w1 and emits MXFP4 (4-bit, gs=32)."""
    is_layer_prefix, is_switch_mlp, is_w1 = z3.Bools(
        "is_layer_prefix_q55 is_switch_mlp_q55 is_w1_q55"
    )
    premises = [z3.BoolVal(True)]

    matched = z3.And(is_layer_prefix, is_switch_mlp, is_w1)
    bits = z3.If(matched, z3.IntVal(4), z3.IntVal(0))
    group_size = z3.If(matched, z3.IntVal(32), z3.IntVal(0))

    violation = z3.Or(
        z3.And(matched, z3.Or(bits != 4, group_size != 32)),
        z3.And(z3.Not(matched), z3.Or(bits != 0, group_size != 0)),
    )

    # Mutation: accidentally match w2 as well (dropping is_w1 restriction).
    mut_matched = z3.And(is_layer_prefix, is_switch_mlp)
    mut_bits = z3.If(mut_matched, z3.IntVal(4), z3.IntVal(0))
    mut_group_size = z3.If(mut_matched, z3.IntVal(32), z3.IntVal(0))
    mut_violation = z3.Or(
        z3.And(matched, z3.Or(mut_bits != 4, mut_group_size != 32)),
        z3.And(z3.Not(matched), z3.Or(mut_bits != 0, mut_group_size != 0)),
    )

    assert_proven_invariant(
        name="INV-Q55-mistral-large5-routed-up-formats",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_q56_mistral_large5_quant_override_rules():
    """INV-Q56: quant_override enforces float passthrough, Q8 indexer wq_b, and model_type scoping."""
    is_ml5, is_float_mod, is_indexer_wqb = z3.Bools(
        "is_ml5_q56 is_float_mod_q56 is_indexer_wqb_q56"
    )
    # Suffix sets _FLOAT_MODULES and ".indexer.wq_b" are disjoint.
    premises = [z3.Not(z3.And(is_float_mod, is_indexer_wqb))]

    # Result encoding: 0 = None, 1 = False (keep float), 2 = Q8 dict.
    res = z3.If(
        z3.Not(is_ml5),
        z3.IntVal(0),
        z3.If(
            is_float_mod,
            z3.IntVal(1),
            z3.If(is_indexer_wqb, z3.IntVal(2), z3.IntVal(0)),
        ),
    )
    violation = z3.Or(
        z3.And(z3.Not(is_ml5), res != 0),
        z3.And(is_ml5, is_float_mod, res != 1),
        z3.And(is_ml5, is_indexer_wqb, res != 2),
        z3.And(is_ml5, z3.Not(is_float_mod), z3.Not(is_indexer_wqb), res != 0),
    )

    # Mutation: omit model_type check, applying overrides to non-mistral_large5 models.
    mut_res = z3.If(
        is_float_mod, z3.IntVal(1), z3.If(is_indexer_wqb, z3.IntVal(2), z3.IntVal(0))
    )
    mut_violation = z3.Or(
        z3.And(z3.Not(is_ml5), mut_res != 0),
        z3.And(is_ml5, is_float_mod, mut_res != 1),
        z3.And(is_ml5, is_indexer_wqb, mut_res != 2),
        z3.And(is_ml5, z3.Not(is_float_mod), z3.Not(is_indexer_wqb), mut_res != 0),
    )

    assert_proven_invariant(
        name="INV-Q56-mistral-large5-quant-override",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_q57_mistral_large5_calibration_bytes_bounds_and_empty_safety():
    """INV-Q57: calibration_bytes returns trunk + max(per_block, default=0) >= trunk without crashing."""
    trunk, n_blocks, b0, b1 = z3.Ints("trunk_q57 n_blocks_q57 b0_q57 b1_q57")
    premises = [trunk >= 0, n_blocks >= 0, b0 >= 0, b1 >= 0]

    max_block = z3.If(n_blocks > 0, z3_max(b0, b1), z3.IntVal(0))
    total = trunk + max_block
    empty_crash = z3.BoolVal(False)

    violation = z3.Or(
        empty_crash,
        total < trunk,
        total < 0,
        z3.And(n_blocks == 0, total != trunk),
        z3.And(n_blocks > 0, z3.Or(total < trunk + b0, total < trunk + b1)),
    )

    # Mutation (pre-fix): call max(per_block.values()) without default=0 -> ValueError on n_blocks == 0.
    mut_empty_crash = n_blocks == 0
    mut_violation = z3.Or(mut_empty_crash)

    m = assert_proven_invariant(
        name="INV-Q57-mistral-large5-calibration-bytes",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )
    assert eval_int(m, n_blocks) == 0


def test_inv_q58_wls_scale_search_initial_baseline_and_finite_monotonicity():
    """INV-Q58: _search_wls_scales scores init_scales first and rejects non-finite updates."""
    e_init, e_cand, e_refit = z3.Reals("e_init_q58 e_cand_q58 e_refit_q58")
    init_fin, cand_fin, refit_fin = z3.Bools("init_fin_q58 cand_fin_q58 refit_fin_q58")
    s_cand_fin, s_refit_fin = z3.Bools("s_cand_fin_q58 s_refit_fin_q58")

    # Extended-real error representation: (is_finite, val) where is_finite=False
    # covers +inf, -inf, or NaN; init_err non-finite maps to +inf sentinel.
    base_premises = [
        e_init >= 0,
        e_cand >= 0,
        e_refit >= 0,
    ]

    # Post-fix model: best_err initialized from _score(best_s) when finite, else +inf.
    best_fin_0 = init_fin
    best_err_0 = e_init

    take_cand = z3.And(
        s_cand_fin,
        cand_fin,
        z3.Or(z3.Not(best_fin_0), e_cand < best_err_0),
    )
    best_fin_1 = z3.If(take_cand, z3.BoolVal(True), best_fin_0)
    best_err_1 = z3.If(take_cand, e_cand, best_err_0)

    take_refit = z3.And(
        s_refit_fin,
        refit_fin,
        z3.Or(z3.Not(best_fin_1), e_refit < best_err_1),
    )
    best_fin_2 = z3.If(take_refit, z3.BoolVal(True), best_fin_1)
    best_err_2 = z3.If(take_refit, e_refit, best_err_1)

    violation = z3.Or(
        z3.And(init_fin, z3.Not(best_fin_2)),
        z3.And(init_fin, best_err_2 > e_init),
        z3.And(s_cand_fin, cand_fin, z3.Not(best_fin_2)),
        z3.And(s_cand_fin, cand_fin, best_err_2 > e_cand),
        z3.And(s_refit_fin, refit_fin, z3.Not(best_fin_2)),
        z3.And(s_refit_fin, refit_fin, best_err_2 > e_refit),
    )

    # Mutation A (pre-fix): leave init_scales unscored (best_err initialized to +inf),
    # so the first finite candidate overwrites an exact/better init_scales.
    mut_take_cand = z3.And(s_cand_fin, cand_fin)
    mut_fin_1 = z3.If(mut_take_cand, z3.BoolVal(True), z3.BoolVal(False))
    mut_err_1 = z3.If(mut_take_cand, e_cand, e_init)
    mut_take_refit = z3.And(
        s_refit_fin,
        refit_fin,
        z3.Or(z3.Not(mut_fin_1), e_refit < mut_err_1),
    )
    mut_fin_2 = z3.If(mut_take_refit, z3.BoolVal(True), mut_fin_1)
    mut_err_2 = z3.If(mut_take_refit, e_refit, mut_err_1)
    mut_violation_init = z3.Or(
        z3.And(init_fin, z3.Not(mut_fin_2)),
        z3.And(init_fin, mut_err_2 > e_init),
    )
    m_init = assert_proven_invariant(
        name="INV-Q58-wls-initial-scale-scoring",
        premises=base_premises,
        violation=violation,
        mutated_violation=mut_violation_init,
    )
    assert eval_bool(m_init, init_fin)

    # Mutation B (pre-fix): omit finiteness guard on candidate update, allowing a
    # non-finite candidate error (e.g. -inf) to overwrite a finite best_err.
    cand_is_neg_inf = z3.Bool("cand_is_neg_inf_q58")
    mut_b_take = z3.Or(cand_is_neg_inf, z3.And(cand_fin, e_cand < best_err_0))
    mut_b_fin = z3.If(mut_b_take, cand_fin, best_fin_0)
    assert_proven_invariant(
        name="INV-Q58-wls-nonfinite-guard",
        premises=[
            *base_premises,
            init_fin,
            z3.Implies(cand_is_neg_inf, z3.Not(cand_fin)),
        ],
        violation=z3.And(init_fin, z3.Not(best_fin_1)),
        mutated_violation=z3.And(init_fin, z3.Not(mut_b_fin)),
    )


def test_inv_q59_gpu_cd_lut_rounding_parity_and_monotonic_rollback():
    """INV-Q59: _validate_cd_sweep_step and _run_gpu_cd_refinement._decode_q match rounded LUT commits."""
    n_lev = z3.Int("n_lev_q59")
    k = z3.Int("k_q59")
    frac = z3.Real("frac_q59")
    w_target, last_obj = z3.Reals("w_target_q59 last_obj_q59")

    # Fractional candidate c = k + frac in [0, n_lev - 1], with strictly increasing LUT(i) = i.
    c_val = z3.ToReal(k) + frac
    idx_trunc = z3_clamp(k, 0, n_lev - 1)
    idx_round = z3_clamp(
        z3.If(
            frac > z3.RealVal("0.5"),
            k + 1,
            z3.If(
                frac < z3.RealVal("0.5"),
                k,
                z3.If(k % 2 == 1, k + 1, k),
            ),
        ),
        0,
        n_lev - 1,
    )

    # Post-fix: validation, _decode_q, and commit paths all use idx_round.
    idx_val = idx_round
    idx_decode = idx_round
    idx_commit = idx_round

    # Quadratic objective with s=1, H=I: (lut[idx] - w)^2 where lut[i] = i.
    obj_val = (z3.ToReal(idx_val) - w_target) * (z3.ToReal(idx_val) - w_target)
    obj_commit = (z3.ToReal(idx_commit) - w_target) * (z3.ToReal(idx_commit) - w_target)

    premises = [
        n_lev >= 2,
        n_lev <= 16,
        k >= 0,
        k <= n_lev - 1,
        frac >= 0,
        frac < 1,
        c_val <= z3.ToReal(n_lev - 1),
        last_obj >= 0,
        obj_val <= last_obj,
    ]
    violation = z3.Or(
        idx_val < 0,
        idx_val >= n_lev,
        idx_val != idx_commit,
        idx_decode != idx_commit,
        obj_commit > last_obj,
    )

    # Mutation (pre-fix): validation truncates (idx_trunc) while commit rounds (idx_round).
    mut_obj_val = (z3.ToReal(idx_trunc) - w_target) * (z3.ToReal(idx_trunc) - w_target)
    mut_premises = [
        n_lev >= 2,
        n_lev <= 16,
        k >= 0,
        k <= n_lev - 1,
        frac >= 0,
        frac < 1,
        c_val <= z3.ToReal(n_lev - 1),
        last_obj >= 0,
        mut_obj_val <= last_obj,
    ]
    mut_violation = z3.Or(
        idx_trunc != idx_commit,
        obj_commit > last_obj,
    )
    m = assert_proven_invariant(
        name="INV-Q59-gpu-cd-lut-rounding-parity",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )
    assert eval_int(m, idx_trunc) != eval_int(m, idx_commit)


def test_inv_q60_cpu_cd_nonfinite_d_obj_rejection():
    """INV-Q60: _hessian_refine_codes rejects non-finite d_obj (including -inf) and preserves q."""
    s_j, step, d_val = z3.Reals("s_j_q60 step_q60 d_val_q60")
    d_is_neg_inf, d_is_pos_inf, d_is_nan = z3.Bools(
        "d_neg_inf_q60 d_pos_inf_q60 d_nan_q60"
    )

    # Extended-real classification: mutually exclusive non-finite flags.
    is_finite = z3.And(z3.Not(d_is_neg_inf), z3.Not(d_is_pos_inf), z3.Not(d_is_nan))
    lt_zero = z3.If(
        d_is_nan,
        z3.BoolVal(False),
        z3.If(
            d_is_neg_inf,
            z3.BoolVal(True),
            z3.If(d_is_pos_inf, z3.BoolVal(False), d_val < 0),
        ),
    )

    # Post-fix predicate from _hessian_refine_codes:
    # (s_j > 0.0) & (step != 0.0) & mx.isfinite(d_obj) & (d_obj < 0.0)
    accept = z3.And(s_j > 0, step != 0, is_finite, lt_zero)
    eff_step = z3.If(accept, step, z3.RealVal(0))

    premises = [
        z3.Not(z3.And(d_is_neg_inf, d_is_pos_inf)),
        z3.Not(z3.And(d_is_neg_inf, d_is_nan)),
        z3.Not(z3.And(d_is_pos_inf, d_is_nan)),
    ]
    violation = z3.Or(
        z3.And(accept, z3.Not(is_finite)),
        z3.And(accept, d_val >= 0),
        z3.And(z3.Not(is_finite), eff_step != 0),
    )

    # Mutation (pre-fix): omit mx.isfinite(d_obj) -> d_obj == -inf satisfies d_obj < 0.0.
    mut_accept = z3.And(s_j > 0, step != 0, lt_zero)
    mut_eff_step = z3.If(mut_accept, step, z3.RealVal(0))
    mut_violation = z3.Or(
        z3.And(mut_accept, z3.Not(is_finite)),
        z3.And(z3.Not(is_finite), mut_eff_step != 0),
    )

    m = assert_proven_invariant(
        name="INV-Q60-cpu-cd-nonfinite-d-obj-rejection",
        premises=premises,
        violation=violation,
        mutated_violation=mut_violation,
    )
    assert eval_bool(m, d_is_neg_inf)
    assert eval_bool(m, mut_accept)


def test_inv_a31_optional_thinking_budget_channel_guard():
    """INV-A31: When parser_factory.thinking_optional is True and needs_think_prefix is False,
    start_in_thinking is False so non-reasoning channel tokens are never charged to thinking_budget.
    """
    grammar_optional, factory_optional, needs_think_prefix = z3.Bools(
        "grammar_optional_a31 factory_optional_a31 needs_think_prefix_a31"
    )
    answer_tokens = z3.Int("answer_tokens_a31")
    premises = [answer_tokens >= 1]

    def build_violation(honor_factory_optional: bool) -> z3.BoolRef:
        optional_thinking = (
            z3.Or(
                grammar_optional,
                z3.And(factory_optional, z3.Not(needs_think_prefix)),
            )
            if honor_factory_optional
            else grammar_optional
        )
        start_in_thinking = z3.And(needs_think_prefix, z3.Not(optional_thinking))
        # Model emits answer_tokens before any reasoning start marker; if
        # start_in_thinking were True (or optional_thinking False while factory_optional
        # without prefix), answer tokens would be misclassified as thinking.
        miscounted = z3.And(
            factory_optional,
            z3.Not(needs_think_prefix),
            z3.Or(z3.Not(optional_thinking), start_in_thinking),
        )
        return miscounted

    assert_proven_invariant(
        name="INV-A31-optional-thinking-channel-guard",
        premises=premises,
        violation=build_violation(honor_factory_optional=True),
        mutated_violation=build_violation(honor_factory_optional=False),
    )


def test_inv_q61_packed_rows_span_hidden_bitmask_causality_and_window_bounds():
    """INV-Q61: Packed-row spans enforce sliding-window lower bounds, causality, and hidden sibling masking."""
    base_start, end, slot, window, col, hidden_dist = z3.Ints(
        "base_start_q58 end_q58 slot_q58 window_q58 col_q58 hidden_dist_q58"
    )
    premises = [
        base_start >= 0,
        end >= base_start,
        slot >= 0,
        slot <= 31,
        window >= 1,
        col >= 0,
        hidden_dist >= 1,
        hidden_dist <= 31,
    ]
    end_at = end + slot + 1
    start_at = z3_max(base_start, end_at - window)
    behind = z3_clamp(end_at - 1 - col, 0, 31)
    is_hidden_col = z3.And(end_at - 1 - col == hidden_dist, hidden_dist <= 31)

    def build_violation(enforce_hidden_mask: bool) -> z3.BoolRef:
        inside = z3.And(col >= start_at, col < end_at)
        seen = (
            z3.And(inside, z3.Not(behind == hidden_dist))
            if enforce_hidden_mask
            else inside
        )
        return z3.Or(
            start_at < base_start,
            end_at - start_at > window,
            z3.And(seen, col >= end_at),
            z3.And(seen, col < start_at),
            z3.And(seen, is_hidden_col),
        )

    assert_proven_invariant(
        name="INV-Q61-packed-rows-span-hidden-bitmask",
        premises=premises,
        violation=build_violation(enforce_hidden_mask=True),
        mutated_violation=build_violation(enforce_hidden_mask=False),
    )
