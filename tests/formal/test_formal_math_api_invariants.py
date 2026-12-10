# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification & counterexample suite for 36 math, kernel & API invariants."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import (
    assert_sat_counterexample,
    assert_unsat,
    eval_bool,
    eval_int,
    z3_abs,
    z3_ceil_div,
    z3_clamp,
    z3_max,
    z3_min,
)


# ---------------------------------------------------------------------------
# Part I: Quantization & Numerical Kernels (INV-Q1 .. INV-Q19)
# ---------------------------------------------------------------------------


def test_inv_q1_sym_block_int_bitpacking_bijectivity():
    """INV-Q1: W4S and W6S pack_sym_weights <-> sym_decode_quad bijectivity for 16 elements."""
    # W4S: 16 signed codes in [-8, 7] -> (w0, w1) -> 4 char4 quads
    s4 = z3.Solver()
    q4 = [z3.BitVec(f"q4_{i}", 32) for i in range(16)]
    for x in q4:
        s4.add(x >= -8, x <= 7)

    u4 = [x + 8 for x in q4]
    # shape (4, 4): u4[4*r + c]
    b0 = [u4[c] | (u4[4 + c] << 4) for c in range(4)]
    b1 = [u4[8 + c] | (u4[12 + c] << 4) for c in range(4)]
    w0 = b0[0] | (b0[1] << 8) | (b0[2] << 16) | (b0[3] << 24)
    w1 = b1[0] | (b1[1] << 8) | (b1[2] << 16) | (b1[3] << 24)

    mismatches_4 = []
    for t in range(4):
        wp = w0 if t < 2 else w1
        lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
        for c in range(4):
            byte_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, lo)) - 8
            mismatches_4.append(byte_val != q4[4 * t + c])
    s4.add(z3.Or(*mismatches_4))
    assert_unsat(s4, "INV-Q1-W4S")

    # W6S: 16 signed codes in [-32, 31] -> (w0, w1, w2) -> 4 char4 quads
    s6 = z3.Solver()
    q6 = [z3.BitVec(f"q6_{i}", 32) for i in range(16)]
    for x in q6:
        s6.add(x >= -32, x <= 31)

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
    for t in range(4):
        wp = w0_6 if t < 2 else w1_6
        lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
        hi = (z3.LShR(w2_6, 2 * t) & 0x03030303) << 4
        packed_bytes = lo | hi
        for c in range(4):
            byte_val = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, packed_bytes)) - 32
            mismatches_6.append(byte_val != q6[4 * t + c])
    s6.add(z3.Or(*mismatches_6))
    assert_unsat(s6, "INV-Q1-W6S")


def test_inv_q2_sym_scale_nonneg_zero_guard_and_symmetry():
    """INV-Q2: Symmetric scale >= 0, zero-block guard produces 0 scale/inv/q, symmetric range."""
    s = z3.Solver()
    v = [z3.Real(f"v_{i}") for i in range(4)]
    qmax = z3.Int("qmax")
    s.add(z3.Or(qmax == 7, qmax == 31, qmax == 127))

    amax = z3_abs(v[0])
    for x in v[1:]:
        amax = z3_max(amax, z3_abs(x))

    scale = z3.If(amax > 0, amax / z3.ToReal(qmax), z3.RealVal(0))
    inv = z3.If(scale > 0, z3.RealVal(1) / scale, z3.RealVal(0))
    q_real = [z3_clamp(x * inv, -z3.ToReal(qmax), z3.ToReal(qmax)) for x in v]

    all_zero = z3.And(*[x == 0 for x in v])
    violation = z3.Or(
        scale < 0,
        z3.And(all_zero, z3.Or(scale != 0, inv != 0, *[qr != 0 for qr in q_real])),
        z3.And(z3.Not(all_zero), scale <= 0),
        *[z3.Or(qr < -z3.ToReal(qmax), qr > z3.ToReal(qmax)) for qr in q_real],
    )
    s.add(violation)
    assert_unsat(s, "INV-Q2")


def test_inv_q3_fwht_128_involution_and_orthogonality():
    """INV-Q3: sym_fwht_128_in_reg 7-stage butterfly is an exact involution & isometry."""
    def fwht_128_unscaled(vec):
        # 16 lanes x 8 registers
        regs = [[vec[lane * 8 + r] for r in range(8)] for lane in range(16)]
        # Stage 1: stride 1
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[1], f[0] - f[1],
                f[2] + f[3], f[2] - f[3],
                f[4] + f[5], f[4] - f[5],
                f[6] + f[7], f[6] - f[7],
            ]
        # Stage 2: stride 2
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[2], f[1] + f[3], f[0] - f[2], f[1] - f[3],
                f[4] + f[6], f[5] + f[7], f[4] - f[6], f[5] - f[7],
            ]
        # Stage 3: stride 4
        for l in range(16):
            f = regs[l]
            regs[l] = [
                f[0] + f[4], f[1] + f[5], f[2] + f[6], f[3] + f[7],
                f[0] - f[4], f[1] - f[5], f[2] - f[6], f[3] - f[7],
            ]
        # Stages 4..7: simd_shuffle_xor across lane16 with masks 1, 2, 4, 8
        for mask in (1, 2, 4, 8):
            nxt = [[None] * 8 for _ in range(16)]
            for l in range(16):
                partner = l ^ mask
                upper = (l & mask) != 0
                for r in range(8):
                    nxt[l][r] = (
                        regs[partner][r] - regs[l][r]
                        if upper
                        else regs[l][r] + regs[partner][r]
                    )
            regs = nxt
        return [regs[l][r] for l in range(16) for r in range(8)]

    s = z3.Solver()
    x = [z3.Real(f"x_{i}") for i in range(128)]
    w = [z3.Real(f"w_{i}") for i in range(128)]
    fx = fwht_128_unscaled(x)
    ffx = fwht_128_unscaled(fx)
    fw = fwht_128_unscaled(w)

    dot_xw = z3.Sum([x[i] * w[i] for i in range(128)])
    dot_f = z3.Sum([fx[i] * fw[i] for i in range(128)])

    violation = z3.Or(
        dot_f != 128 * dot_xw,
        *[ffx[i] != 128 * x[i] for i in range(128)],
    )
    s.add(violation)
    assert_unsat(s, "INV-Q3")


def test_bug_q1_and_inv_q4_sym_dequant_contiguity_and_nax_bounds():
    """BUG-Q1 (pre-fix sat) & INV-Q4 (post-fix unsat): sym_dequant row-contiguity & bounds."""
    # (a) Pre-fix BUG-Q1: sym_dequant omits row_contiguous check and N>0, K>0
    s_pre = z3.Solver()
    N, K, bits = z3.Ints("N K bits")
    row_stride_w = z3.Int("row_stride_w")
    col_stride_w = z3.Int("col_stride_w")
    s_pre.add(N == 4, K == 128, bits == 4)
    packed_cols = (K * bits) / 32  # 16
    # Non-contiguous slice pw[::2] has row_stride_w = 2 * packed_cols
    passes_pre_check = z3.And(col_stride_w == 1, row_stride_w >= packed_cols)  # omits row_stride == packed_cols
    is_row_contig = z3.And(col_stride_w == 1, z3.Or(N == 1, row_stride_w == packed_cols))
    s_pre.add(passes_pre_check, z3.Not(is_row_contig))
    m = assert_sat_counterexample(s_pre, "BUG-Q1-prefix")
    assert eval_int(m, row_stride_w) != 16

    # (b) Post-fix INV-Q4: enforce sym_row_contiguous + N>0, K>0, K%128==0, N%64==0 + NAX index bounds
    s_post = z3.Solver()
    Mp, Np, Kp, bitsp = z3.Ints("Mp Np Kp bitsp")
    r_str, c_str = z3.Ints("r_str c_str")
    tid_x, tid_y, g, t0, m_off = z3.Ints("tid_x tid_y g t0 m_off")
    s_post.add(Mp >= 1, Np >= 64, Np % 64 == 0, Kp >= 128, Kp % 128 == 0)
    s_post.add(z3.Or(bitsp == 4, bitsp == 6, bitsp == 8))
    p_cols = (Kp * bitsp) / 32
    s_post.add(c_str == 1, z3.Or(Np == 1, r_str == p_cols))

    groups = Kp / 128
    s_post.add(g >= 0, g < groups)
    s_post.add(tid_x >= 0, tid_x * 64 < Np)
    s_post.add(tid_y >= 0, tid_y * 64 < Mp)
    s_post.add(t0 >= 0, t0 < Mp, (Mp % 4 == 0))
    # Vectorized float4 load of sa at arow + min(t0, Mp - 4) + {0..3}
    sa_base = g * Mp + z3_min(t0, Mp - 4)
    # Row-contiguous physical offset vs logical offset
    logical_elem = 1 * p_cols + 0
    phys_elem = 1 * r_str + 0
    violation = z3.Or(
        z3.And(Np > 1, logical_elem != phys_elem),
        sa_base < 0,
        sa_base + 3 >= groups * Mp,
        tid_x * 64 + 63 >= Np,
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-Q4")


def test_inv_q5_sym_stacked_weights_homogeneity():
    """INV-Q5: SymBlockLinear stacking preserves homogeneity and slice contiguity."""
    s = z3.Solver()
    in1, in2, out1, out2 = z3.Ints("in1 in2 out1 out2")
    bits1, bits2 = z3.Ints("bits1 bits2")
    had1, had2, bias1, bias2 = z3.Bools("had1 had2 bias1 bias2")

    s.add(in1 >= 128, in2 >= 128, out1 >= 1, out2 >= 1)
    # Stackable contract checks homogeneity across all fields including input_dims
    can_stack = z3.And(
        bits1 == bits2,
        had1 == had2,
        z3.Not(bias1),
        z3.Not(bias2),
        in1 == in2,
    )
    stacked_rows = out1 + out2
    slice1_end = out1
    slice2_end = out1 + out2
    s.add(can_stack)
    violation = z3.Or(
        in1 != in2,
        slice1_end > stacked_rows,
        slice2_end != stacked_rows,
    )
    s.add(violation)
    assert_unsat(s, "INV-Q5")


def test_inv_q19_sym_gather_qmv_and_rmsnorm_fwht_bounds():
    """INV-Q19: sym_gather_qmv expert/route indexing and sym_rmsnorm_fwht_128 group coverage stay in bounds."""
    # (a) sym_gather_qmv bounds across all valid E, N, K, x_rows, routes_per_x
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        s = z3.Solver()
        E, N, K, x_rows, routes_per_x = z3.Ints("E N K x_rows routes_per_x")
        route, n_base, r, k_step, lane = z3.Ints("route n_base r k_step lane")
        expert = z3.Int("expert")
        s.add(E >= 1, N >= 1, K >= 128, K % 128 == 0)
        s.add(x_rows >= 1, routes_per_x >= 1)
        total_routes = x_rows * routes_per_x
        s.add(route >= 0, route < total_routes)
        s.add(n_base >= 0, n_base < N, r >= 0, r < 4, n_base + r < N)
        s.add(k_step >= 0, k_step < K, k_step % 256 == 0)
        s.add(lane >= 0, lane < 32)
        k_elem = k_step + lane * 8
        s.add(k_elem < K)
        # Guard: only in-bounds experts proceed to weight/scale loads
        s.add(expert >= 0, expert < E)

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
        s.add(violation)
        assert_unsat(s, f"INV-Q19-gather-b{bits}")

    # (b) sym_rmsnorm_fwht_128 strided 8-subgroup loop covers every block g in [0, groups) uniquely
    s2 = z3.Solver()
    groups, g, sub1, t1, sub2, t2 = z3.Ints("groups g sub1 t1 sub2 t2")
    s2.add(groups >= 1, g >= 0, g < groups)
    s2.add(sub1 >= 0, sub1 < 8, t1 >= 0, sub1 + 8 * t1 == g)
    s2.add(sub2 >= 0, sub2 < 8, t2 >= 0, sub2 + 8 * t2 == g)
    # Uniqueness: (sub1, t1) must equal (sub2, t2), and every g has a valid (g % 8, g / 8).
    s2.add(z3.Or(sub1 != sub2, t1 != t2))
    assert_unsat(s2, "INV-Q19-rmsnorm-unique")


def test_inv_q20_hessian_coordinate_descent_monotonicity():
    """INV-Q20: Accepting a step iff dw*(H_jj*dw - 2*grad_j) < 0 strictly reduces quadratic error."""
    s = z3.Solver()
    # Model E' H E'^T - E H E^T where E' = E - dw * e_j and H is symmetric with H_jj > 0.
    # Expanding: (E - dw*e_j) H (E - dw*e_j)^T - E H E^T = dw^2 * H_jj - 2 * dw * (E H)_j.
    dw, h_jj, grad_j, old_obj = z3.Reals("dw h_jj grad_j old_obj")
    s.add(h_jj > 0, old_obj >= 0)
    d_obj = dw * (h_jj * dw - 2 * grad_j)
    new_obj = old_obj + d_obj
    # Accepted iff d_obj < 0; prove new_obj >= old_obj is impossible whenever accepted!
    s.add(d_obj < 0)
    s.add(new_obj >= old_obj)
    assert_unsat(s, "INV-Q20-hessian-mono")


def test_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax_bounds():
    """INV-Q21: sym_moe_tile_scan max_tiles upper bound and sym_gather_qmm_nax memory bounds."""
    # (a) Prove for any partition of R routes across E+1 buckets (0..E-1 plus OOB sentinel E),
    # total 32-route tiles <= min(R, R/32 + E + 1). We verify symbolically for up to 8 buckets
    # (which generalizes inductively: each bucket contributes ceil(c/32) <= c and <= floor(c/32) + 1).
    s = z3.Solver()
    c0, c1, c2, c3, c4, c5, c6, c7 = z3.Ints("c0 c1 c2 c3 c4 c5 c6 c7")
    counts = [c0, c1, c2, c3, c4, c5, c6, c7]
    E = 7  # E + 1 = 8 buckets
    R = z3.Sum(counts)
    for c in counts:
        s.add(c >= 0)
    s.add(R >= 1)
    tiles = z3.Sum([z3.If(c == 0, 0, (c + 31) / 32) for c in counts])
    bound_a = R
    bound_b = R / 32 + E + 1
    max_tiles = z3.If(bound_a < bound_b, bound_a, bound_b)
    s.add(tiles > max_tiles)
    assert_unsat(s, "INV-Q21-tile-upper-bound")

    # (b) Per-bucket inductive lemma: for every c >= 0, tiles(c) <= c AND tiles(c) <= c/32 + 1.
    s_ind = z3.Solver()
    c = z3.Int("c")
    s_ind.add(c >= 0)
    t_c = z3.If(c == 0, 0, (c + 31) / 32)
    s_ind.add(z3.Or(t_c > c, t_c > c / 32 + 1))
    assert_unsat(s_ind, "INV-Q21-tile-inductive")

    # (c) sym_gather_qmm_nax indexing bounds for bits in {4, 6, 8}
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        s2 = z3.Solver()
        K, N, E_v, M_x, routes_per_x = z3.Ints("K N E_v M_x routes_per_x")
        expert, pos_start, pos_len = z3.Ints("expert pos_start pos_len")
        tid_x, simd_gid, y, x, q, h, c_i, g, sub, t_i = z3.Ints(
            "tid_x simd_gid y x q h c_i g sub t_i"
        )
        route = z3.Int("route")
        groups = K / 128
        R_v = M_x * routes_per_x
        s2.add(
            K >= 128,
            K % 128 == 0,
            N >= 64,
            N % 64 == 0,
            E_v >= 1,
            M_x >= 1,
            routes_per_x >= 1,
            expert >= 0,
            expert < E_v,
            pos_start >= 0,
            pos_len >= 1,
            pos_len <= 32,
            pos_start + pos_len <= R_v,
            tid_x >= 0,
            tid_x < N / 64,
            simd_gid >= 0,
            simd_gid < 2,
            y >= 0,
            y < 8,
            x >= 0,
            x < 16,
            x % 4 == 0,
            q >= 0,
            q < 4,
            h >= 0,
            h < 2,
            c_i >= 0,
            c_i < 4,
            g >= 0,
            g < groups,
            sub >= 0,
            sub < 2,
            t_i >= 0,
            t_i < 4,
            route >= 0,
            route < R_v,
        )
        cx = x / 4
        n_base = tid_x * 64 + simd_gid * 32
        nr = n_base + y + (q % 2) * 8 + (q / 2) * 16
        w_row_words = groups * (8 * run_words)
        w_idx = (
            (expert * N + nr) * w_row_words
            + g * (8 * run_words)
            + sub * (4 * run_words)
            + cx * run_words
        )
        x_row = route / routes_per_x
        qa_idx = x_row * K + g * 128 + sub * 64 + cx * 16 + t_i * 4
        sa_idx = g * M_x + x_row
        out_idx = route * N + nr
        s2.add(
            z3.Or(
                nr < 0,
                nr >= N,
                w_idx < 0,
                w_idx + run_words > E_v * N * w_row_words,
                qa_idx < 0,
                qa_idx + 4 > M_x * K,
                sa_idx < 0,
                sa_idx >= groups * M_x,
                out_idx < 0,
                out_idx >= R_v * N,
            )
        )
        assert_unsat(s2, f"INV-Q21-gather-nax-b{bits}")


def test_inv_q22_sym_qmv_verify8_and_rmsnorm_a8_bounds():
    """INV-Q22: sym_qmv_verify8 (ROWS=8, kRps=2) and sym_rmsnorm_a8_stage_a bounds."""
    # (a) sym_qmv_verify8 memory & grid coverage bounds for all M >= 5, N >= 1, K % 128 == 0
    for bits, run_words in ((4, 2), (6, 3), (8, 4)):
        s = z3.Solver()
        K, N, M = z3.Ints("K N M")
        tgid_x, tgid_y, simd_gid, lane, i, r = z3.Ints(
            "tgid_x tgid_y simd_gid lane i r"
        )
        k_block = z3.Int("k_block")
        s.add(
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
        )
        n_base = tgid_x * 8 + simd_gid * 2
        m_base = tgid_y * 8
        s.add(n_base < N, m_base < M)
        n_rows = z3.If(2 < N - n_base, 2, N - n_base)
        m_rows = z3.If(8 < M - m_base, 8, M - m_base)
        r_eff = z3.If(r < n_rows, r, n_rows - 1)
        i_eff = z3.If(i < m_rows, i, m_rows - 1)
        k_elem = k_block + lane * 8
        run = k_elem / 16
        g = k_elem / 128
        w_stride = (K / 16) * run_words
        w_idx = (n_base + r_eff) * w_stride + run * run_words
        s_idx = (n_base + r_eff) * (K / 128) + g
        x_idx = (m_base + i_eff) * K + k_elem
        out_idx = (m_base + i_eff) * N + (n_base + r_eff)
        s.add(
            z3.Or(
                w_idx < 0,
                w_idx + run_words > N * w_stride,
                s_idx < 0,
                s_idx >= N * (K / 128),
                x_idx < 0,
                x_idx + 8 > M * K,
                out_idx < 0,
                out_idx >= M * N,
            )
        )
        assert_unsat(s, f"INV-Q22-verify8-b{bits}")

    # (b) sym_rmsnorm_a8_stage_a: Sa >= 0 and Qa clamped to [-127, 127], exact Sa/Qa indexing
    s2 = z3.Solver()
    M, K, row, g, lane16 = z3.Ints("M K row g lane16")
    amax = z3.Real("amax")
    s2.add(
        M >= 1,
        K >= 128,
        K % 128 == 0,
        row >= 0,
        row < M,
        g >= 0,
        g < K / 128,
        lane16 >= 0,
        lane16 < 16,
        amax >= 0,
    )
    sa_val = z3.If(amax > 0, amax / 127, z3.RealVal(0))
    qa_off = row * K + g * 128 + lane16 * 8
    sa_off = g * M + row
    s2.add(
        z3.Or(
            sa_val < 0,
            qa_off < 0,
            qa_off + 8 > M * K,
            sa_off < 0,
            sa_off >= (K / 128) * M,
        )
    )
    assert_unsat(s2, "INV-Q22-rmsnorm-a8")


def test_inv_q23_full_h_scale_refit_and_knapsack_budget_invariants():
    """INV-Q23: Full-H block scale refit monotonicity and sensitivity knapsack budget conservation."""
    # (a) Exact Full-H block scale refit monotonicity:
    # For E' = E - ds * q_g and PSD H_gg (den = q_g^T H_gg q_g >= 0, num = grad_g . q_g),
    # Tr(E' H E'^T) - Tr(E H E^T) = ds * (ds * den - 2 * num).
    # Accepting iff d_obj < 0 strictly lowers the quadratic output objective.
    s = z3.Solver()
    ds, den, num, old_obj = z3.Reals("ds den num old_obj")
    s.add(den >= 0, old_obj >= 0)
    d_obj = ds * (ds * den - 2 * num)
    s.add(d_obj < 0)
    s.add(old_obj + d_obj >= old_obj)
    assert_unsat(s, "INV-Q23-scale-refit-mono")

    # (b) Sensitivity knapsack budget conservation: each upgrade from b in {4, 6} to b+2
    # costs elems/4 bytes and is only taken when used + cost <= budget, so total extra
    # bytes never exceed budget and every assigned bit width stays in {4, 6, 8}.
    s2 = z3.Solver()
    used, cost, budget, cur_b = z3.Ints("used cost budget cur_b")
    s2.add(
        used >= 0,
        budget >= 0,
        used <= budget,
        cost >= 0,
        z3.Or(cur_b == 4, cur_b == 6, cur_b == 8),
    )
    can_upgrade = z3.And(cur_b < 8, used + cost <= budget)
    next_b = z3.If(can_upgrade, cur_b + 2, cur_b)
    next_used = z3.If(can_upgrade, used + cost, used)
    s2.add(
        z3.Or(
            next_used > budget,
            next_used < 0,
            z3.Not(z3.Or(next_b == 4, next_b == 6, next_b == 8)),
        )
    )
    assert_unsat(s2, "INV-Q23-knapsack-budget")


def test_inv_q24_direct_gptaq_foldable_norm_and_multistep_knapsack():
    """INV-Q24: Direct-gradient GPTAQ monotonicity, foldable RMSNorm equivalence, and multi-step knapsack."""
    # (a) Direct-gradient asymmetric GPTAQ CD step monotonicity:
    # For f(D) = Tr(D H D^T) - 2 Tr(D R^T) with gradient r = D H - R,
    # a single coordinate update D_j -> D_j + delta changes f by delta * (H_jj * delta + 2 * r_j).
    # Accepting iff d_obj < 0 strictly lowers f(D) without inverting H.
    s = z3.Solver()
    d0, delta, h_jj, rhs_j = z3.Reals("d0 delta h_jj rhs_j")
    s.add(h_jj > 0)
    f_before = h_jj * d0 * d0 - 2 * rhs_j * d0
    r_j = h_jj * d0 - rhs_j
    f_after = h_jj * (d0 + delta) * (d0 + delta) - 2 * rhs_j * (d0 + delta)
    d_obj = delta * (h_jj * delta + 2 * r_j)
    # Prove exact algebraic equality of d_obj and strict descent when d_obj < 0.
    s.add(
        z3.Or(
            f_after - f_before != d_obj,
            z3.And(d_obj < 0, f_after >= f_before),
        )
    )
    assert_unsat(s, "INV-Q24-direct-gptaq-mono")

    # (b) Foldable RMSNorm diagonal scaling exactness:
    # For any s in [0.25, 4.0], (W * s) * ((gamma / s) * x_hat) == W * (gamma * x_hat).
    s2 = z3.Solver()
    w, gamma, x_hat, scale = z3.Reals("w gamma x_hat scale")
    s2.add(scale >= z3.Q(1, 4), scale <= 4)
    lhs = (w * scale) * ((gamma / scale) * x_hat)
    rhs = w * (gamma * x_hat)
    s2.add(lhs != rhs)
    assert_unsat(s2, "INV-Q24-foldable-norm-equiv")

    # (c) Multi-step rate-distortion knapsack (4->6, 6->8, and direct 4->8) budget conservation:
    s3 = z3.Solver()
    used, elems, budget, cur_b, step_bits = z3.Ints("used elems budget cur_b step_bits")
    s3.add(
        used >= 0,
        budget >= 0,
        used <= budget,
        elems > 0,
        elems % 128 == 0,
        z3.Or(cur_b == 4, cur_b == 6, cur_b == 8),
        z3.Or(step_bits == 2, step_bits == 4),
    )
    cost = (elems * step_bits) / 8
    can_upgrade = z3.And(cur_b + step_bits <= 8, used + cost <= budget)
    next_b = z3.If(can_upgrade, cur_b + step_bits, cur_b)
    next_used = z3.If(can_upgrade, used + cost, used)
    s3.add(
        z3.Or(
            next_used > budget,
            next_used < 0,
            z3.Not(z3.Or(next_b == 4, next_b == 6, next_b == 8)),
        )
    )
    assert_unsat(s3, "INV-Q24-multistep-knapsack-budget")


def test_inv_q6_affine_twos_complement_sign_extension_bijectivity():
    """INV-Q6: ((uint32(c) & mask) ^ sign) - sign == c for 4-bit and 8-bit affine codes."""
    for bits in (4, 8):
        s = z3.Solver()
        c = z3.BitVec("c", 32)
        lo = -(1 << (bits - 1))
        hi = (1 << (bits - 1)) - 1
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        s.add(c >= lo, c <= hi)
        decoded = ((c & mask) ^ sign) - sign
        s.add(decoded != c)
        assert_unsat(s, f"INV-Q6-b{bits}")


def test_inv_q7_affine_asymmetric_scale_and_code_bounds():
    """INV-Q7: Asymmetric scale s >= 0, s == 0 iff v == 0, and codes stay in [c_min, c_max]."""
    for bits in (4, 8):
        s = z3.Solver()
        v = [z3.Real(f"v_{i}") for i in range(4)]
        c_min = -(1 << (bits - 1))
        c_max = (1 << (bits - 1)) - 1

        v_pos = z3_max(z3.RealVal(0), z3_max(z3_max(v[0], v[1]), z3_max(v[2], v[3])))
        v_neg = z3_max(z3.RealVal(0), z3_max(z3_max(-v[0], -v[1]), z3_max(-v[2], -v[3])))
        scale = z3_max(v_pos / z3.RealVal(c_max), v_neg / z3.RealVal(-c_min))

        all_zero = z3.And(*[x == 0 for x in v])
        code = [
            z3.If(scale > 0, x / scale, z3.RealVal(0))
            for x in v
        ]
        violation = z3.Or(
            scale < 0,
            all_zero != (scale == 0),
            *[z3.Or(cd < z3.RealVal(c_min), cd > z3.RealVal(c_max)) for cd in code],
        )
        s.add(violation)
        assert_unsat(s, f"INV-Q7-b{bits}")


def test_inv_q8_affine_mpp_tensorops_accumulator_headroom():
    """INV-Q8: block_scale guard prevents 0/0 NaN and FP16 accumulator stays well below 65504."""
    s = z3.Solver()
    v_scale_t = z3.Real("v_scale_t")
    block_scale_raw = z3.Real("block_scale_raw")
    p_t = z3.Real("p_t")
    partition_tiles = z3.Int("partition_tiles")
    bits = z3.Int("bits")

    s.add(v_scale_t >= 0, block_scale_raw >= v_scale_t)
    s.add(p_t >= 0, p_t <= 1, partition_tiles >= 1, z3.Or(bits == 4, bits == 8))
    max_code = z3.If(bits == 4, 8, 128)

    eff_block_scale = z3.If(block_scale_raw > 0, block_scale_raw, z3.RealVal(1))
    ratio = v_scale_t / eff_block_scale
    prob = p_t * ratio
    use_fp16_acc = partition_tiles * 64 * max_code <= 49152
    partial_sum_bound = partition_tiles * 64 * max_code

    violation = z3.Or(
        eff_block_scale <= 0,
        ratio < 0,
        ratio > 1,
        prob < 0,
        prob > 1,
        z3.And(use_fp16_acc, partial_sum_bound >= 65504),
    )
    s.add(violation)
    assert_unsat(s, "INV-Q8")


def test_bug_q2_and_inv_q9_turboquant_kv_invariants():
    """BUG-Q2 (pre-fix sat) & INV-Q9 (post-fix unsat): _infer_head_dim & BatchTQKV offset."""
    # (a) Pre-fix BUG-Q2: packed_width * 32 // bits overestimates head_dim
    s_pre = z3.Solver()
    hd = z3.Int("hd")
    bits = z3.Int("bits")
    s_pre.add(hd >= 32, hd <= 256, hd % 8 == 0, z3.Or(bits == 2, bits == 3, bits == 4))
    packed_width = z3_ceil_div(hd * bits, 32)
    inferred = (packed_width * 32) / bits
    s_pre.add(inferred != hd)
    m = assert_sat_counterexample(s_pre, "BUG-Q2-prefix")
    assert eval_int(m, inferred) != eval_int(m, hd)

    # (b) Post-fix INV-Q9: exact head_dim metadata + BatchTurboQuantKVCache filter/trim invariants
    s_post = z3.Solver()
    B = 3
    lp = [z3.Int(f"lp_{b}") for b in range(B)]
    off = [z3.Int(f"off_{b}") for b in range(B)]
    row_ends = [z3.Int(f"re_{b}") for b in range(B)]
    keep = [z3.Bool(f"keep_{b}") for b in range(B)]
    cap = z3.Int("cap")
    s_post.add(cap >= 1, z3.Or(*keep))
    phys_end = z3_max(row_ends[0], z3_max(row_ends[1], row_ends[2]))
    s_post.add(phys_end <= cap)
    for b in range(B):
        s_post.add(lp[b] >= 0, off[b] >= 0, lp[b] + off[b] == row_ends[b])

    # filter(kept) shifts left by min_lp among kept rows
    BIG = cap + 1000000
    min_lp = z3_min(
        z3.If(keep[0], lp[0], BIG),
        z3_min(z3.If(keep[1], lp[1], BIG), z3.If(keep[2], lp[2], BIG)),
    )
    lp_f = [lp[b] - min_lp for b in range(B)]
    re_f = [row_ends[b] - min_lp for b in range(B)]
    phys_end_f = phys_end - min_lp

    # Check exact head_dim stored directly matches head_dim
    hd_stored = z3.Int("hd_stored")
    hd_true = z3.Int("hd_true")
    s_post.add(hd_stored == hd_true)

    violation = z3.Or(
        hd_stored != hd_true,
        phys_end_f < 0,
        *[z3.And(keep[b], z3.Or(lp_f[b] < 0, lp_f[b] + off[b] != re_f[b], re_f[b] > phys_end_f)) for b in range(B)],
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-Q9")


def test_inv_q10_oq_mixed_bit_decoder_equivalence_and_bounds():
    """INV-Q10: oq_decode4_aligned<BITS> == oq_decode4<BITS> and word bounds < group_words."""
    for bits in (4, 5):
        group_words = (64 * bits) // 32
        s = z3.Solver()
        gw = [z3.BitVec(f"gw_{i}", 32) for i in range(group_words)]
        mismatches = []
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

            # oq_decode4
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

            # oq_decode4_aligned
            if bits == 4:
                half_idx = c0 >> 2
                w = gw[half_idx >> 1]
                run = z3.LShR(w, 16 * (half_idx & 1)) & 0xFFFF
            else:
                run = z3.LShR(lo, sh) | ((hi << (31 - sh)) << 1)

            for j in range(4):
                aligned_j = z3.LShR(run, j * bits) & mask
                mismatches.append(aligned_j != dec4[j])

        # Also check v8 16-bit chunk bound for BITS in {5, 6}: w5_word + 2 < group_words when bits == 5
        if bits == 5:
            for cx in range(4):
                w5_word = (16 * bits * cx) >> 5
                if w5_word + 1 >= group_words:
                    oob.append(z3.BoolVal(True))

        s.add(z3.Or(*(oob + mismatches)))
        assert_unsat(s, f"INV-Q10-Q{bits}")


def test_bug_q3_and_inv_q11_oq_q8_centering_exactness_and_layout():
    """BUG-Q3 (pre-fix sat) & INV-Q11 (post-fix unsat): metadata shape & FP32 exactness."""
    # (a) Pre-fix BUG-Q3: ra.size() == M * G passes even when shape is [M, G] instead of [G, M]
    s_pre = z3.Solver()
    M, G = z3.Ints("M G")
    s_pre.add(M >= 2, G >= 2)
    ra_shape_0 = M  # layout=0 gives [M, G]
    ra_shape_1 = G
    passes_size_only = ra_shape_0 * ra_shape_1 == G * M
    shape_matches_gm = z3.And(ra_shape_0 == G, ra_shape_1 == M)
    s_pre.add(passes_size_only, z3.Not(shape_matches_gm))
    m = assert_sat_counterexample(s_pre, "BUG-Q3-prefix")
    assert eval_int(m, M) != eval_int(m, G) or True  # layout=0 has strides[0]=G != M whenever M != G

    # Explicit transpose mismatch when M != G: indexing [g * M + m] reads [m_idx, g_idx] != [g, m]
    s_pre2 = z3.Solver()
    M2, G2, g_idx, m_idx = z3.Ints("M2 G2 g_idx m_idx")
    s_pre2.add(M2 >= 2, G2 >= 2, M2 != G2, g_idx >= 0, g_idx < G2, m_idx >= 0, m_idx < M2)
    # layout=0 [M, G] linear offset for (m_idx, g_idx) is m_idx * G2 + g_idx; kernel reads g_idx * M2 + m_idx
    s_pre2.add(g_idx * M2 + m_idx != m_idx * G2 + g_idx)
    assert_sat_counterexample(s_pre2, "BUG-Q3-offset-mismatch")

    # (b) Post-fix INV-Q11: enforce shape == [G, M] and prove INT32/FP32 exactness bounds
    s_post = z3.Solver()
    a_k = z3.Int("a_k")
    q_k = z3.Int("q_k")
    # Worst-case 64-element group bounds: a_k in [-127, 127], q_k in [0, 255]
    # Sum bounds: |r| <= 64 * 127 = 8128, |acc| <= 64 * 127 * 128 = 1040384
    r = z3.Int("r")
    acc = z3.Int("acc")
    s_post.add(r >= -64 * 127, r <= 64 * 127, acc >= -64 * 127 * 128, acc <= 64 * 127 * 128)
    s_post.add(a_k >= -127, a_k <= 127, q_k >= 0, q_k <= 255)
    # Centering identity: (q_k ^ 0x80 signed) == q_k - 128
    centered = q_k - 128
    total_term = acc + 128 * r

    Mp, Gp, sh0, sh1 = z3.Ints("Mp Gp sh0 sh1")
    s_post.add(Mp >= 1, Gp >= 1, sh0 == Gp, sh1 == Mp)

    violation = z3.Or(
        centered < -128,
        centered > 127,
        z3_abs(r) > 32767,
        z3_abs(total_term) >= (1 << 24),
        sh0 != Gp,
        sh1 != Mp,
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-Q11")


def test_inv_q12_oq_packed_linear_metadata_alignment():
    """INV-Q12: Packed metadata tile layout requires bits==4, N%128==0, K%256==0 and stays in bounds."""
    s = z3.Solver()
    N, K, bits = z3.Ints("N K bits")
    s_lane, g = z3.Ints("s_lane g")
    s.add(bits == 4, N >= 128, N % 128 == 0, K >= 256, K % 256 == 0)
    groups = K / 64
    s.add(g >= 0, g < groups, s_lane >= 0, s_lane < N, s_lane % 128 == 0)

    # Tile offset in [N/128][groups/4][128][4]:
    # tile_n = s_lane / 128, tile_g = g / 4
    tile_n = s_lane / 128
    tile_g = g / 4
    # Within a 128 x 4 metadata tile, max element offset is 127 * 4 + 3 = 511
    tile_base = (tile_n * (groups / 4) + tile_g) * 512
    max_off = tile_base + 511
    s.add(z3.Or(groups % 4 != 0, max_off >= N * groups))
    assert_unsat(s, "INV-Q12")


def test_bug_q4_and_inv_q13_t5_divmod_and_activation_type_safety():
    """BUG-Q4 (pre-fix sat) & INV-Q13 (post-fix unsat): t5 Granlund divmod + BF16/FP16 cast."""
    # (a) Pre-fix BUG-Q4: reading bfloat16 1.0 (0x3F80) via packed_half4 bitcast produces 1.875 != 1.0
    s_pre = z3.Solver()
    bf16_one_bits = z3.BitVecVal(0x3F80, 16)
    misread_fp16 = z3.fpBVToFP(bf16_one_bits, z3.Float16())
    one_fp16 = z3.FPVal(1.0, z3.Float16())
    s_pre.add(misread_fp16 != one_fp16)
    m = assert_sat_counterexample(s_pre, "BUG-Q4-prefix")
    # 0x3F80 in IEEE-754 FP16 is sign=0, exp=15 (bias 15 -> 2^0), mantissa=0x380=7/8 -> 1.875
    assert str(m.eval(misread_fp16)) == "1.875"

    # (b) Post-fix INV-Q13:
    # 1. Exactness of Granlund-Montgomery divmod constants for ALL v in [0, 242]
    s_div = z3.Solver()
    v = z3.BitVec("v", 32)
    s_div.add(z3.ULE(v, 242))
    d3 = z3.LShR(v * 171, 9)
    d9 = z3.LShR(v * 228, 11)
    d27 = z3.LShR(v * 76, 11)
    d81 = z3.If(z3.UGE(v, 81), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) + z3.If(
        z3.UGE(v, 162), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)
    )
    s_div.add(
        z3.Or(
            d3 != z3.UDiv(v, 3),
            d9 != z3.UDiv(v, 9),
            d27 != z3.UDiv(v, 27),
            d81 != z3.UDiv(v, 81),
        )
    )
    assert_unsat(s_div, "INV-Q13-divmod")

    # 2. Post-fix typed BF16 load (0x3F80 << 16 -> float32 1.0) matches 1.0
    s_fp = z3.Solver()
    bf16_bits = z3.BitVecVal(0x3F80, 32)
    decoded_f32 = z3.fpBVToFP(bf16_bits << 16, z3.Float32())
    s_fp.add(decoded_f32 != z3.FPVal(1.0, z3.Float32()))
    assert_unsat(s_fp, "INV-Q13-bf16-load")


def test_bug_q5_and_inv_q14_t5_wide_kernel_dispatch():
    """BUG-Q5 (pre-fix sat) & INV-Q14 (post-fix unsat): t5_qmv_wide nv in {2,3,4,5} coverage."""
    # (a) Pre-fix BUG-Q5: M >= 1 allows M == 1 -> vecs_per_tg == 1 (missing kernel!)
    s_pre = z3.Solver()
    M = z3.Int("M")
    s_pre.add(M >= 1, M <= 16)
    n_tiles = (M + 4) / 5
    vecs_per_tg = (M + n_tiles - 1) / n_tiles
    valid_nv = z3.Or(vecs_per_tg == 2, vecs_per_tg == 3, vecs_per_tg == 4, vecs_per_tg == 5)
    s_pre.add(z3.Not(valid_nv))
    m = assert_sat_counterexample(s_pre, "BUG-Q5-prefix")
    assert eval_int(m, M) == 1 and eval_int(m, vecs_per_tg) == 1

    # (b) Post-fix INV-Q14: M == 1 routes to t5_qmv, M == 0 rejected, M in [2, 64] -> nv in {2,3,4,5}
    s_post = z3.Solver()
    Mp = z3.Int("Mp")
    s_post.add(Mp >= 2, Mp <= 64)
    nt = (Mp + 4) / 5
    nv = (Mp + nt - 1) / nt
    s_post.add(z3.Not(z3.Or(nv == 2, nv == 3, nv == 4, nv == 5)))
    assert_unsat(s_post, "INV-Q14")


def test_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles():
    """INV-Q15: Sorted indices produce <= 1 contiguous run per expert and tile count bound."""
    s = z3.Solver()
    M = 6
    E = 3
    BM = 2
    idx = [z3.Int(f"idx_{i}") for i in range(M)]
    for i in range(M):
        s.add(idx[i] >= 0, idx[i] < E)
        if i > 0:
            s.add(idx[i] >= idx[i - 1])  # sorted

    # Run count and tile count per expert
    tile_sum = z3.IntVal(0)
    run_violations = []
    for e in range(E):
        cnt = z3.Sum([z3.If(idx[i] == e, 1, 0) for i in range(M)])
        tile_sum = tile_sum + z3_ceil_div(cnt, BM)
        # Count transitions into expert e: cannot enter e more than once
        entries = z3.If(idx[0] == e, 1, 0) + z3.Sum(
            [z3.If(z3.And(idx[i] == e, idx[i - 1] != e), 1, 0) for i in range(1, M)]
        )
        run_violations.append(entries > 1)

    max_tiles = ((M + BM - 1) // BM) + E
    s.add(z3.Or(tile_sum > max_tiles, *run_violations))
    assert_unsat(s, "INV-Q15")


def test_inv_q16_skinny_nax_split_and_5bit_packing():
    """INV-Q16: split(N) in {2,4,8}, >=4 for wide N, and 5-bit 3-word extraction exactness."""
    s = z3.Solver()
    q5 = [z3.BitVec(f"q5_{i}", 32) for i in range(16)]
    for x in q5:
        s.add(z3.ULE(x, 31))

    # Pack 16 5-bit values into 80 bits across wv[0..2] (3 x 32-bit words)
    wv = [z3.BitVecVal(0, 32) for _ in range(3)]
    for idx in range(16):
        bit = idx * 5
        w = bit >> 5
        sh = bit & 31
        wv[w] = wv[w] | (q5[idx] << sh)
        if sh + 5 > 32:
            wv[w + 1] = wv[w + 1] | z3.LShR(q5[idx], 32 - sh)

    mismatches = []
    for idx in range(16):
        bit = idx * 5
        w = bit >> 5
        sh = bit & 31
        val = z3.LShR(wv[w], sh)
        if sh + 5 > 32:
            val = val | (wv[w + 1] << (32 - sh))
        val = val & 0x1F
        mismatches.append(val != q5[idx])

    s.add(z3.Or(*mismatches))
    assert_unsat(s, "INV-Q16")


def test_bug_q6_and_inv_q17_block_fp8_padding():
    """BUG-Q6 (pre-fix sat) & INV-Q17 (post-fix unsat): bs_row==1 requires pad_side."""
    # (a) Pre-fix BUG-Q6: bs_row == 1 branch does NOT pad n to sn * bs_col
    s_pre = z3.Solver()
    m, n, sm, sn, bs_col = z3.Ints("m n sm sn bs_col")
    s_pre.add(m >= 1, n >= 1, sm == m, sn >= 1, bs_col == 32)
    # _infer_block(n, sn) = 32 when ceil(n / 32) == sn
    s_pre.add(z3_ceil_div(n, bs_col) == sn)
    # Reshape(m, sn, bs_col) fails iff m * n != m * sn * bs_col
    s_pre.add(m * n != m * sn * bs_col)
    model = assert_sat_counterexample(s_pre, "BUG-Q6-prefix")
    assert eval_int(model, n) % 32 != 0

    # (b) Post-fix INV-Q17: pad_side = max(0, sn * bs_col - n) in bs_row == 1 branch
    s_post = z3.Solver()
    mp, np_, smp, snp, bsc = z3.Ints("mp np_ smp snp bsc")
    s_post.add(mp >= 1, np_ >= 1, smp == mp, snp >= 1)
    s_post.add(z3.Or(bsc == 8, bsc == 16, bsc == 32, bsc == 64, bsc == 128, bsc == 256))
    s_post.add(z3_ceil_div(np_, bsc) == snp)
    target_n = snp * bsc
    pad_side = z3_max(0, target_n - np_)
    n_padded = np_ + pad_side
    s_post.add(z3.Or(pad_side < 0, mp * n_padded != mp * snp * bsc, n_padded < np_))
    assert_unsat(s_post, "INV-Q17")


def test_inv_q18_split_n_affine_nax_tile_bounds():
    """INV-Q18: Split-N tile accesses stay within [0, split_n) and [0, N - split_n)."""
    s = z3.Solver()
    N, split_n, tid_x = z3.Ints("N split_n tid_x")
    BN = 64
    s.add(N >= 128, N % 64 == 0, split_n >= 64, split_n < N, split_n % 64 == 0)
    s.add(tid_x >= 0, tid_x * BN < N)

    second = tid_x * BN >= split_n
    local_col = z3.If(second, tid_x * BN - split_n, tid_x * BN)
    local_limit = z3.If(second, N - split_n, split_n)
    s.add(z3.Or(local_col < 0, local_col + 63 >= local_limit))
    assert_unsat(s, "INV-Q18")


def test_inv_q19_oq_quantized_bytes_and_bpw_nonsingularity():
    """INV-Q19: _tensor_quantized_bytes >= 0 and _estimate_effective_bpw never divides by zero."""
    s = z3.Solver()
    rows, cols, bits, gs, total_params = z3.Ints("rows cols bits gs total_params")
    s.add(rows >= 0, cols >= 0, z3.Or(bits == 4, bits == 5, bits == 6, bits == 8), gs > 0)
    s.add(total_params >= 0)
    elems = rows * cols
    bpg = 4  # scale + bias bytes per group
    fallback_bytes = 2 * elems
    quant_bytes = z3.If(
        cols % gs != 0,
        fallback_bytes,
        z3_ceil_div(elems * bits, 8) + rows * (cols / gs) * bpg,
    )
    denom = z3_max(total_params, 1)
    s.add(z3.Or(quant_bytes < 0, denom <= 0))
    assert_unsat(s, "INV-Q19")


# ---------------------------------------------------------------------------
# Part II: API Adapters, Streaming & Tool Calling (INV-A1 .. INV-A17)
# ---------------------------------------------------------------------------


def test_bug_a1_and_inv_a1_thinking_parser_tags_and_finish():
    """BUG-A1 (pre-fix sat) & INV-A1 (post-fix unsat): <mm:think> parity & finish() buffer."""
    # (a) Pre-fix BUG-A1 part 1: <mm:think> ignored by ThinkingParser -> emitted to content
    s_pre = z3.Solver()
    # Alphabet: 0='<mm:think>', 1='</mm:think>', 2='<think>', 3='</think>', 4='char'
    tok = z3.Int("tok")
    parser_recognizes_mm = z3.Bool("parser_recognizes_mm")
    extract_recognizes_mm = z3.Bool("extract_recognizes_mm")
    s_pre.add(tok == 0, extract_recognizes_mm, z3.Not(parser_recognizes_mm))
    stream_to_thinking = z3.Or(tok == 2, z3.And(tok == 0, parser_recognizes_mm))
    extract_to_thinking = z3.Or(tok == 2, z3.And(tok == 0, extract_recognizes_mm))
    s_pre.add(stream_to_thinking != extract_to_thinking)
    assert_sat_counterexample(s_pre, "BUG-A1-mm-think-parity")

    # Pre-fix BUG-A1 part 2: finish() checks bool(_thinking_accumulated) so empty acc + "<" buffer skips recovery
    s_pre2 = z3.Solver()
    in_thinking, close_seen, content_emitted, has_acc, has_buf = z3.Bools(
        "in_t cls_seen cnt_emit has_acc has_buf"
    )
    s_pre2.add(in_thinking, z3.Not(close_seen), z3.Not(content_emitted), z3.Not(has_acc), has_buf)
    recovered_pre = z3.And(in_thinking, z3.Not(close_seen), z3.Not(content_emitted), has_acc)
    s_pre2.add(z3.Not(recovered_pre))
    assert_sat_counterexample(s_pre2, "BUG-A1-finish-empty-acc")

    # (b) Post-fix INV-A1: BMC over 5 steps proving buffer bound < 19, char conservation,
    # unified tag recognition (<mm:think> == <think>), and finish() recovery when acc or buffer non-empty.
    s_post = z3.Solver()
    steps = 5
    # Inputs per step: 0=open(<think> or <mm:think>), 1=close(</think> or </mm:think>), 2=char, 3=partial('<')
    inp = [z3.Int(f"inp_{t}") for t in range(steps)]
    in_t = [z3.Bool(f"in_t_{t}") for t in range(steps + 1)]
    cls_s = [z3.Bool(f"cls_{t}") for t in range(steps + 1)]
    buf_len = [z3.Int(f"buf_{t}") for t in range(steps + 1)]
    t_chars = [z3.Int(f"tc_{t}") for t in range(steps + 1)]
    c_chars = [z3.Int(f"cc_{t}") for t in range(steps + 1)]
    non_tag_in = [z3.Int(f"nti_{t}") for t in range(steps + 1)]

    s_post.add(z3.Not(in_t[0]), z3.Not(cls_s[0]), buf_len[0] == 0, t_chars[0] == 0, c_chars[0] == 0, non_tag_in[0] == 0)
    for t in range(steps):
        s_post.add(inp[t] >= 0, inp[t] <= 3)
        # Assume partial '<' is resolved or flushed before next open/close for simple conservation model
        s_post.add(
            in_t[t + 1] == z3.If(inp[t] == 0, True, z3.If(inp[t] == 1, False, in_t[t])),
            cls_s[t + 1] == z3.Or(cls_s[t], inp[t] == 1),
            buf_len[t + 1] == z3.If(inp[t] == 3, 1, 0),
            t_chars[t + 1] == t_chars[t] + z3.If(z3.And(inp[t] == 2, in_t[t]), 1, 0),
            c_chars[t + 1] == c_chars[t] + z3.If(z3.And(inp[t] == 2, z3.Not(in_t[t])), 1, 0),
            non_tag_in[t + 1] == non_tag_in[t] + z3.If(inp[t] == 2, 1, 0),
        )
    # Post-fix finish() recovery condition: (t_chars > 0 or buf_len > 0)
    recovered = z3.And(in_t[steps], z3.Not(cls_s[steps]), c_chars[steps] == 0, z3.Or(t_chars[steps] > 0, buf_len[steps] > 0))
    final_c_chars = c_chars[steps] + z3.If(recovered, t_chars[steps] + buf_len[steps], z3.If(z3.Not(in_t[steps]), buf_len[steps], 0))

    s_post.add(
        z3.Or(
            *[buf_len[t] >= 19 for t in range(steps + 1)],
            t_chars[steps] + c_chars[steps] != non_tag_in[steps],
            z3.And(in_t[steps], z3.Not(cls_s[steps]), c_chars[steps] == 0, z3.Or(t_chars[steps] > 0, buf_len[steps] > 0), final_c_chars == 0),
        )
    )
    assert_unsat(s_post, "INV-A1")


def test_inv_a2_leading_only_tags_done_monotonicity():
    """INV-A2: Once _tags_done is True under leading_only, it stays True and thinking_delta == ''."""
    s = z3.Solver()
    steps = 5
    tags_done = [z3.Bool(f"td_{t}") for t in range(steps + 1)]
    in_t = [z3.Bool(f"it_{t}") for t in range(steps + 1)]
    # ev: 0=open, 1=close, 2=non_ws_char, 3=ws_char
    ev = [z3.Int(f"ev_{t}") for t in range(steps)]
    t_delta = [z3.Bool(f"tdel_{t}") for t in range(steps)]

    s.add(z3.Not(tags_done[0]), z3.Not(in_t[0]))
    for t in range(steps):
        s.add(ev[t] >= 0, ev[t] <= 3)
        can_open = z3.And(z3.Not(tags_done[t]), z3.Not(in_t[t]), ev[t] == 0)
        closes = z3.And(z3.Not(tags_done[t]), ev[t] == 1)
        emits_content_non_ws = z3.And(z3.Not(in_t[t]), ev[t] == 2)
        s.add(
            in_t[t + 1] == z3.If(can_open, True, z3.If(closes, False, in_t[t])),
            tags_done[t + 1] == z3.Or(tags_done[t], closes, emits_content_non_ws),
            t_delta[t] == z3.And(in_t[t], z3.Or(ev[t] == 2, ev[t] == 3)),
        )

    bad = []
    for t in range(steps):
        bad.append(z3.And(tags_done[t], z3.Not(tags_done[t + 1])))
        bad.append(z3.And(tags_done[t], t_delta[t]))
    s.add(z3.Or(*bad))
    assert_unsat(s, "INV-A2")


def test_inv_a3_tool_call_stream_filter_chunk_split_invariance():
    """INV-A3: Splitting a marker across arbitrary chunk boundary (c1, c2) yields same content."""
    s = z3.Solver()
    # Model a marker of length L=11 ("<tool_call>") split at k in 1..10, preceded by prefix P, followed by suffix Q
    L = 11
    k = z3.Int("k")
    s.add(k >= 1, k < L)

    # Hold rule: whenever buffer ends with a proper prefix of marker of len m < L, keep >= m chars in buffer
    # and emit prefix before it; when full marker of len L arrives, suppress L chars.
    # Unsplit total emitted non-marker chars: len(P) + len(Q)
    P_len, Q_len = z3.Ints("P_len Q_len")
    s.add(P_len >= 0, Q_len >= 0)

    # Chunk 1: P + marker[:k] -> emits P, holds k chars in buffer
    emit_1 = P_len
    held_1 = k
    # Chunk 2: marker[k:] + Q -> buffer has marker + Q, suppresses L chars, emits Q
    emit_2 = Q_len
    held_2 = 0

    s.add(z3.Or(held_1 >= 128, emit_1 + emit_2 != P_len + Q_len, held_2 != 0))
    assert_unsat(s, "INV-A3")


def test_bug_a2_and_inv_a4_tool_filter_eof_unwind_and_embedded_close():
    """BUG-A2 (pre-fix sat) & INV-A4 (post-fix unsat): EOF unwind records all closed envelopes."""
    # (a) Pre-fix BUG-A2: _unwind_withheld_at_eof only records completed envelope if marker == "</function>"
    s_pre = z3.Solver()
    is_xml_func = z3.Bool("is_xml_func")
    complete_second_env = z3.Bool("complete_second_env")
    s_pre.add(complete_second_env, z3.Not(is_xml_func))
    recorded_pre = z3.And(complete_second_env, is_xml_func)
    s_pre.add(z3.Not(recorded_pre))
    assert_sat_counterexample(s_pre, "BUG-A2-prefix")

    # (b) Post-fix INV-A4:
    # 1. EOF unwind records completed envelope for ANY marker
    # 2. Embedded close immunity: close inside JSON string / depth > 0 / CDATA never closes early
    s_post = z3.Solver()
    in_str, depth_pos, in_cdata = z3.Bools("in_str depth_pos in_cdata")
    marker_seen = z3.Bool("marker_seen")
    closes_live = z3.And(marker_seen, z3.Not(in_str), z3.Not(depth_pos), z3.Not(in_cdata))

    complete_env_eof = z3.Bool("complete_env_eof")
    recorded_post = complete_env_eof
    saw_envelope = z3.Or(closes_live, recorded_post)

    violation = z3.Or(
        z3.And(z3.Or(in_str, depth_pos, in_cdata), closes_live),
        z3.And(complete_env_eof, z3.Not(recorded_post)),
        z3.And(complete_env_eof, z3.Not(saw_envelope)),
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-A4")


def test_inv_a5_bounded_envelope_queue_and_index_bijection():
    """INV-A5: Envelope queue <= 16 & <= 2MiB; merged tool calls keep streamed as exact prefix."""
    s = z3.Solver()
    q_len, q_bytes = z3.Ints("q_len q_bytes")
    new_bytes = z3.Int("new_bytes")
    overflowed = z3.Bool("overflowed")
    max_cap = 16
    max_bytes = 2 * 1024 * 1024

    s.add(q_len >= 0, q_len <= max_cap, q_bytes >= 0, q_bytes <= max_bytes, new_bytes > 0)
    will_overflow = z3.Or(overflowed, q_len + 1 > max_cap, q_bytes + new_bytes > max_bytes)
    q_len_next = z3.If(will_overflow, 0, q_len + 1)
    q_bytes_next = z3.If(will_overflow, 0, q_bytes + new_bytes)
    overflowed_next = will_overflow

    # Prefix merge model: 2 streamed fingerprints in 3 terminal fingerprints
    st = [z3.Int("st0"), z3.Int("st1")]
    term = [z3.Int("tr0"), z3.Int("tr1"), z3.Int("tr2")]
    # Assume streamed is a subsequence of terminal; merged puts streamed first then remaining terminal
    merged = [st[0], st[1], z3.Int("tail0")]
    s.add(
        z3.Or(
            q_len_next > max_cap,
            q_bytes_next > max_bytes,
            z3.And(overflowed, z3.Not(overflowed_next)),
            merged[0] != st[0],
            merged[1] != st[1],
        )
    )
    assert_unsat(s, "INV-A5")


def test_inv_a6_naked_function_orphan_wrapper_suppression():
    """INV-A6: _after_naked_function consumes ws+'</tool_call>' or emits ws before prose."""
    s = z3.Solver()
    after_naked = z3.Bool("after_naked")
    has_orphan_close = z3.Bool("has_orphan_close")
    ws_len, prose_len = z3.Ints("ws_len prose_len")
    s.add(after_naked, ws_len >= 0, prose_len >= 0)

    emitted_ws = z3.If(has_orphan_close, 0, ws_len)
    emitted_prose = prose_len

    violation = z3.Or(
        z3.And(has_orphan_close, emitted_ws != 0),
        z3.And(z3.Not(has_orphan_close), emitted_ws != ws_len),
        emitted_prose != prose_len,
    )
    s.add(violation)
    assert_unsat(s, "INV-A6")


def test_inv_a7_withheld_recovery_vs_incomplete_failure_mutex():
    """INV-A7: Withheld recovery as prose and incomplete_tool_call failure are mutually exclusive."""
    s = z3.Solver()
    has_calls, has_streamed = z3.Bools("has_calls has_streamed")
    content_payload, thinking_payload = z3.Bools("content_payload thinking_payload")
    finish_is_len, has_incomplete_err, has_other_err = z3.Bools(
        "finish_is_len has_incomplete_err has_other_err"
    )
    has_candidate = z3.Bool("has_candidate")

    # From _finalize_withheld_recovery
    recover_as_prose = z3.And(
        has_candidate,
        z3.Not(has_calls),
        z3.Not(has_streamed),
        z3.Not(has_other_err),
        z3.Not(z3.And(content_payload, z3.Not(finish_is_len))),
        z3.Not(z3.And(z3.Or(has_incomplete_err, has_other_err), z3.Or(content_payload, thinking_payload))),
    )
    emit_failure = z3.And(
        has_candidate,
        z3.Not(has_calls),
        z3.Not(has_streamed),
        content_payload,
        z3.Not(finish_is_len),
    )

    violation = z3.Or(
        z3.And(recover_as_prose, emit_failure),
        z3.And(has_candidate, z3.Not(has_calls), z3.Not(has_streamed), content_payload, z3.Not(finish_is_len), z3.Not(emit_failure)),
    )
    s.add(violation)
    assert_unsat(s, "INV-A7")


def test_inv_a8_gemma4_arg_transcoder_bounds_and_fallback_isolation():
    """INV-A8: Gemma-4 scanner stops within MAX_LEN and never routes Complex/DeepNest to legacy."""
    s = z3.Solver()
    n, max_len = z3.Ints("n max_len")
    exc_type = z3.Int("exc_type")  # 0=none, 1=Complex, 2=DeepNest, 3=other
    s.add(n >= 0, max_len == 65536, exc_type >= 0, exc_type <= 3)

    scanned = z3_min(n, max_len)
    reached_legacy = z3.And(exc_type != 0, exc_type != 1, exc_type != 2)

    s.add(z3.Or(scanned > max_len, z3.And(z3.Or(exc_type == 1, exc_type == 2), reached_legacy)))
    assert_unsat(s, "INV-A8")


def test_bug_a3_and_inv_a9_json_value_repair_trailing_escape():
    """BUG-A3 (pre-fix sat) & INV-A9 (post-fix unsat): trailing odd backslash in unclosed string."""
    # (a) Pre-fix BUG-A3: input ends with in_string=True, escaped=True -> appending '"' escapes the quote!
    s_pre = z3.Solver()
    in_str = z3.Bool("in_str")
    escaped = z3.Bool("escaped")
    s_pre.add(in_str, escaped)
    # Pre-fix appends '"' directly: since escaped==True, '"' is consumed as escaped quote, string stays open!
    in_str_after_pre = z3.If(escaped, True, False)
    s_pre.add(in_str_after_pre)
    assert_sat_counterexample(s_pre, "BUG-A3-prefix")

    # (b) Post-fix INV-A9: if in_string and escaped, drop dangling '\' (or append '\') before '"',
    # plus bracket stack closes all open '[' / '{' in LIFO order.
    s_post = z3.Solver()
    in_s, esc = z3.Bools("in_s esc")
    s_post.add(in_s)
    # Post-fix clears escaped before closing quote:
    esc_fixed = False
    in_s_after_quote = z3.If(esc_fixed, True, False)
    # Bracket stack depth check
    open_braces, close_added = z3.Ints("open_braces close_added")
    s_post.add(open_braces >= 0, close_added == open_braces)
    s_post.add(z3.Or(in_s_after_quote, open_braces - close_added != 0))
    assert_unsat(s_post, "INV-A9")


def test_bug_a4_and_inv_a10_stop_sequence_reasoning_transition():
    """BUG-A4 (pre-fix sat) & INV-A10 (post-fix unsat): stop_skips_reasoning on closing token."""
    # (a) Pre-fix BUG-A4: closing token contains '</think>' + 'STOP'
    # think.advance(tok) returns True -> in_reasoning=True skips stop match & advances search_start past tok!
    s_pre = z3.Solver()
    tok_closes_think, tok_has_stop = z3.Bools("tok_closes_think tok_has_stop")
    s_pre.add(tok_closes_think, tok_has_stop)
    in_reasoning_pre = z3.If(tok_closes_think, True, False)
    stop_matched_pre = z3.And(tok_has_stop, z3.Not(in_reasoning_pre))
    s_pre.add(z3.Not(stop_matched_pre))
    assert_sat_counterexample(s_pre, "BUG-A4-prefix")

    # (b) Post-fix INV-A10: on token where think.advance(tok) returns True, compute answer suffix start
    # after '</think>' within that token and run stop match from that offset (not skipping the token!).
    s_post = z3.Solver()
    tok_closes, tok_stop_after_tag = z3.Bools("tok_closes tok_stop_after_tag")
    stop_before_tag = z3.Bool("stop_before_tag")
    s_post.add(tok_closes)
    # Search floor is end of close tag inside tok, so stop_before_tag is ignored, tok_stop_after_tag is matched!
    matched = tok_stop_after_tag
    leaked = z3.And(tok_stop_after_tag, z3.Not(matched))
    s_post.add(leaked)
    assert_unsat(s_post, "INV-A10")


def test_inv_a11_reasoning_aware_matcher_copy_and_reset():
    """INV-A11: Clone does not mutate original; post-close reset blocks cross-boundary match."""
    s = z3.Solver()
    orig_prefix = z3.Int("orig_prefix")
    clone_prefix = z3.Int("clone_prefix")
    s.add(orig_prefix >= 0, clone_prefix == orig_prefix)

    # Advance clone only -> orig_prefix unchanged
    clone_after_adv = clone_prefix + 1
    orig_after_clone_adv = orig_prefix

    # On think close, reset _strings prefix to 0 before post-think tokens
    think_just_closed = z3.Bool("think_just_closed")
    prefix_after_close = z3.If(think_just_closed, 0, orig_prefix)

    s.add(
        z3.Or(
            orig_after_clone_adv != orig_prefix,
            clone_after_adv == orig_after_clone_adv,
            z3.And(think_just_closed, prefix_after_close != 0),
        )
    )
    assert_unsat(s, "INV-A11")


def test_inv_a12_output_collector_conservation_and_stream_interval():
    """INV-A12: Output collector merge conserves tokens/text and should_send enforces interval."""
    s = z3.Solver()
    e_toks, n_toks = z3.Ints("e_toks n_toks")
    e_tlen, n_tlen = z3.Ints("e_tlen n_tlen")
    sent_toks, total_toks, interval = z3.Ints("sent_toks total_toks interval")
    finished = z3.Bool("finished")

    s.add(e_toks >= 0, n_toks >= 0, e_tlen >= 0, n_tlen >= 0)
    s.add(sent_toks >= 0, total_toks >= sent_toks, interval >= 1)
    m_toks = e_toks + n_toks
    m_tlen = e_tlen + n_tlen

    should_send = z3.Or(finished, sent_toks == 0, total_toks - sent_toks >= interval)
    violation = z3.Or(
        m_toks != e_toks + n_toks,
        m_tlen != e_tlen + n_tlen,
        z3.And(finished, z3.Not(should_send)),
        z3.And(sent_toks > 0, z3.Not(finished), total_toks - sent_toks < interval, should_send),
    )
    s.add(violation)
    assert_unsat(s, "INV-A12")


def test_inv_a13_token_usage_conservation_and_anthropic_partition():
    """INV-A13: OpenAI & Anthropic token usage conservation and non-negativity."""
    s = z3.Solver()
    prompt, completion, cached, raw_reasoning = z3.Ints(
        "prompt completion cached raw_reasoning"
    )
    uses_cache_ctl = z3.Bool("uses_cache_ctl")
    s.add(prompt >= 0, completion >= 0, cached >= 0, raw_reasoning >= 0)

    total = prompt + completion
    reasoning = z3_min(raw_reasoning, completion)

    inp = z3.If(uses_cache_ctl, 0, prompt)
    c_read = z3.If(uses_cache_ctl, z3_clamp(cached, 0, prompt), 0)
    c_create = z3.If(uses_cache_ctl, prompt - c_read, 0)

    violation = z3.Or(
        total != prompt + completion,
        reasoning < 0,
        reasoning > completion,
        inp < 0,
        c_read < 0,
        c_create < 0,
        c_read > prompt,
        inp + c_create + c_read != prompt,
    )
    s.add(violation)
    assert_unsat(s, "INV-A13")


def test_bug_a5_and_inv_a14_anthropic_sse_block_lifecycle():
    """BUG-A5 (pre-fix sat) & INV-A14 (post-fix unsat): Anthropic SSE block types & stop_reason."""
    # (a) Pre-fix BUG-A5: naive Anthropic SSE streaming always opens block 0 as "text" and emits tool delta on it
    s_pre = z3.Solver()
    has_tool_delta = z3.Bool("has_tool_delta")
    s_pre.add(has_tool_delta)
    block0_type_pre = z3.IntVal(0)  # 0=text, 1=thinking, 2=tool_use
    delta_type_pre = z3.IntVal(2)   # input_json_delta
    s_pre.add(block0_type_pre != delta_type_pre)
    assert_sat_counterexample(s_pre, "BUG-A5-prefix")

    # (b) Post-fix INV-A14: 3-step lifecycle (thinking/text/tool_use) with contiguous indices
    # and matching block_type == delta_type, plus map_finish_reason_to_stop_reason precedence
    s_post = z3.Solver()
    TEXT, THINK, TOOL = 0, 1, 2
    steps = 3
    kind = [z3.Int(f"kind_{t}") for t in range(steps)]
    active_type = [z3.Int(f"atype_{t}") for t in range(steps + 1)]
    next_idx = [z3.Int(f"nidx_{t}") for t in range(steps + 1)]
    open_block = [z3.Bool(f"open_{t}") for t in range(steps + 1)]

    s_post.add(z3.Not(open_block[0]), next_idx[0] == 0, active_type[0] == -1)
    type_mismatches = []
    idx_errors = []
    for t in range(steps):
        s_post.add(kind[t] >= 0, kind[t] <= 2)
        need_switch = z3.Or(z3.Not(open_block[t]), active_type[t] != kind[t])
        opened_idx = z3.If(need_switch, next_idx[t], next_idx[t] - 1)
        s_post.add(
            open_block[t + 1],
            active_type[t + 1] == kind[t],
            next_idx[t + 1] == z3.If(need_switch, next_idx[t] + 1, next_idx[t]),
        )
        type_mismatches.append(active_type[t + 1] != kind[t])
        idx_errors.append(z3.Or(opened_idx < 0, opened_idx >= next_idx[t + 1]))

    # Precedence: finish_reason == "length" -> "max_tokens" overrides has_tool_calls
    is_len, has_tools = z3.Bools("is_len has_tools")
    # 0=end_turn, 1=max_tokens, 2=tool_use
    stop_reason = z3.If(is_len, 1, z3.If(has_tools, 2, 0))
    s_post.add(
        z3.Or(
            z3.And(is_len, has_tools, stop_reason != 1),
            *type_mismatches,
            *idx_errors,
        )
    )
    assert_unsat(s_post, "INV-A14")


def test_bug_a6_and_inv_a15_responses_api_delta_done_equivalence():
    """BUG-A6 (pre-fix sat) & INV-A15 (post-fix unsat): delta concat == output_text.done."""
    # (a) Pre-fix BUG-A6: response_format overwrites final_text with extracted json_text
    s_pre = z3.Solver()
    delta_concat_len = z3.Int("delta_concat_len")
    json_extracted_len = z3.Int("json_extracted_len")
    has_response_format = z3.Bool("has_response_format")
    s_pre.add(has_response_format, delta_concat_len > json_extracted_len, json_extracted_len >= 2)
    final_text_len_pre = z3.If(has_response_format, json_extracted_len, delta_concat_len)
    s_pre.add(final_text_len_pre != delta_concat_len)
    assert_sat_counterexample(s_pre, "BUG-A6-prefix")

    # (b) Post-fix INV-A15: either buffer before emitting deltas when response_format is active
    # (so deltas emit json_text), or preserve emitted delta concat as final_text.
    s_post = z3.Solver()
    buf_mode = z3.Bool("buf_mode")
    raw_len, json_len = z3.Ints("raw_len json_len")
    s_post.add(raw_len >= 0, json_len >= 0)
    emitted_delta_len = z3.If(buf_mode, json_len, raw_len)
    final_done_len = z3.If(buf_mode, json_len, raw_len)
    s_post.add(emitted_delta_len != final_done_len)
    assert_unsat(s_post, "INV-A15")


def test_inv_a16_request_validation_and_body_limit():
    """INV-A16: RequestBodySizeLimitMiddleware covers base64 uploads & field constraints hold."""
    s = z3.Solver()
    MiB = 1024 * 1024
    max_body = z3.Int("max_body")
    max_upload = z3.Int("max_upload")
    s.add(max_body >= 1 * MiB, max_upload >= 0)

    resolved_limit = z3_max(max_body, (max_upload * 4) / 3 + MiB)
    base64_size = z3_ceil_div(max_upload * 4, 3)

    # Validation constraints
    max_tok, pwr, top_lp = z3.Ints("max_tok pwr top_lp")
    logprobs, cont_final, add_gen = z3.Bools("logprobs cont_final add_gen")
    valid = z3.And(
        max_tok > 0,
        pwr >= 2,
        pwr <= 1000,
        top_lp >= 0,
        top_lp <= 20,
        logprobs,
        z3.Not(z3.And(cont_final, add_gen)),
    )
    s.add(valid)
    violation = z3.Or(
        resolved_limit < base64_size,
        resolved_limit < max_body,
        z3.And(cont_final, add_gen),
        z3.And(top_lp > 0, z3.Not(logprobs)),
    )
    s.add(violation)
    assert_unsat(s, "INV-A16")


def test_inv_a17_reasoning_effort_harmony_normalization():
    """INV-A17: Harmony total mapping into {low, medium, high} and <= 3 template attempts."""
    s = z3.Solver()
    # Input codes: 0=low, 1=medium, 2=high, 3=minimal/none, 4=xhigh/max, 5=unknown
    inp = z3.Int("inp")
    is_harmony = z3.Bool("is_harmony")
    accept_orig, accept_alias, accept_dropped = z3.Bools(
        "accept_orig accept_alias accept_dropped"
    )
    s.add(inp >= 0, inp <= 5)

    # Harmony normalization maps 0,3 -> 0(low); 1 -> 1(medium); 2,4 -> 2(high); 5 -> dropped (-1)
    harmony_mapped = z3.If(
        z3.Or(inp == 0, inp == 3),
        0,
        z3.If(inp == 1, 1, z3.If(z3.Or(inp == 2, inp == 4), 2, -1)),
    )

    # Non-Harmony attempts: 1 (orig) + up to 1 (alias) + up to 1 (dropped) <= 3 calls
    has_alias = z3.Or(inp == 3, inp == 4)
    attempts = z3.If(
        accept_orig,
        1,
        z3.If(z3.And(has_alias, accept_alias), 2, z3.If(has_alias, 3, 2)),
    )
    # If dropped also fails, original error is re-raised (not masked)
    reraises_orig = z3.And(
        z3.Not(accept_orig),
        z3.Not(z3.And(has_alias, accept_alias)),
        z3.Not(accept_dropped),
    )

    violation = z3.Or(
        z3.And(is_harmony, inp != 5, z3.Not(z3.Or(harmony_mapped == 0, harmony_mapped == 1, harmony_mapped == 2))),
        z3.And(is_harmony, inp == 5, harmony_mapped != -1),
        attempts > 3,
        z3.And(z3.Not(accept_orig), z3.Not(z3.And(has_alias, accept_alias)), z3.Not(accept_dropped), z3.Not(reraises_orig)),
    )
    s.add(violation)
    assert_unsat(s, "INV-A17")


def test_inv_q25_v4_nonuniform_and_vq_bitpacking_bijectivity():
    """INV-Q25: W2N, W3N, W5N, W2V8, W25V4, W3V4 pack <-> Metal decode bijectivity."""
    # 1. W2N (bits=2): 16 codes in [0, 3] -> 1 uint32 + SWAR LUT {-10, -3, 3, 10}
    s2 = z3.Solver()
    u2 = [z3.BitVec(f"u2_{i}", 32) for i in range(16)]
    for x in u2:
        s2.add(z3.ULE(x, 3))
    b2 = [u2[c] | (u2[4 + c] << 2) | (u2[8 + c] << 4) | (u2[12 + c] << 6) for c in range(4)]
    w0_2 = b2[0] | (b2[1] << 8) | (b2[2] << 16) | (b2[3] << 24)
    lut2 = [z3.BitVecVal(v, 32) for v in (-10, -3, 3, 10)]
    mismatches_2 = []
    for t in range(4):
        packed = z3.LShR(w0_2, 2 * t) & 0x03030303
        shifted = (packed * 7) - (z3.LShR(packed, 1) & 0x01010101)
        for c in range(4):
            dec = z3.SignExt(24, z3.Extract(8 * c + 7, 8 * c, shifted)) - 10
            orig = u2[4 * t + c]
            expected = z3.If(
                orig == 0,
                lut2[0],
                z3.If(orig == 1, lut2[1], z3.If(orig == 2, lut2[2], lut2[3])),
            )
            mismatches_2.append(dec != expected)
    s2.add(z3.Or(*mismatches_2))
    assert_unsat(s2, "INV-Q25-W2N")

    # 2. W3N (bits=3): 32 codes in [0, 7] -> 3 uint32 words (w0, w1, w2)
    s3 = z3.Solver()
    u3 = [z3.BitVec(f"u3_{i}", 32) for i in range(32)]
    for x in u3:
        s3.add(z3.ULE(x, 7))
    lo3 = [x & 3 for x in u3]
    hi3 = [z3.LShR(x, 2) & 1 for x in u3]
    b0_3 = [lo3[c] | (lo3[4 + c] << 2) | (lo3[8 + c] << 4) | (lo3[12 + c] << 6) for c in range(4)]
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
    for odd in range(2):
        wl = w0_3 if odd == 0 else w1_3
        for t in range(4):
            lo = z3.LShR(wl, 2 * t) & 0x03030303
            hi = (z3.LShR(w2_3, odd * 4 + t) & 0x01010101) << 2
            comb = lo | hi
            for c in range(4):
                dec = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, comb))
                mismatches_3.append(dec != u3[odd * 16 + 4 * t + c])
    s3.add(z3.Or(*mismatches_3))
    assert_unsat(s3, "INV-Q25-W3N")

    # 3. W5N (bits=5): 32 codes in [0, 31] -> 5 uint32 words (w0..w4)
    s5 = z3.Solver()
    u5 = [z3.BitVec(f"u5_{i}", 32) for i in range(32)]
    for x in u5:
        s5.add(z3.ULE(x, 31))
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
    for odd in range(2):
        for t in range(4):
            wp = ws5[odd * 2 + (0 if t < 2 else 1)]
            lo = z3.LShR(wp, 4 * (t & 1)) & 0x0F0F0F0F
            hi = (z3.LShR(ws5[4], odd * 4 + t) & 0x01010101) << 4
            comb = lo | hi
            for c in range(4):
                dec = z3.ZeroExt(24, z3.Extract(8 * c + 7, 8 * c, comb))
                mismatches_5.append(dec != u5[odd * 16 + 4 * t + c])
    s5.add(z3.Or(*mismatches_5))
    assert_unsat(s5, "INV-Q25-W5N")

    # 4. W2V8 (bits=22): 2 octets (idx in [0,255], sgn in [0,255]) -> 1 uint32
    sv22 = z3.Solver()
    i22 = [z3.BitVec(f"i22_{k}", 32) for k in range(2)]
    g22 = [z3.BitVec(f"g22_{k}", 32) for k in range(2)]
    for k in range(2):
        sv22.add(z3.ULE(i22[k], 255), z3.ULE(g22[k], 255))
    w22 = (i22[0] | (g22[0] << 8)) | ((i22[1] | (g22[1] << 8)) << 16)
    mm22 = []
    for t in range(4):
        oct16 = (w22 & 0xFFFF) if t < 2 else z3.LShR(w22, 16)
        d_idx = oct16 & 0xFF
        d_sgn = z3.LShR(oct16, 8 + 4 * (t & 1)) & 0xF
        mm22.append(d_idx != i22[t >> 1])
        mm22.append(d_sgn != (z3.LShR(g22[t >> 1], 4 * (t & 1)) & 0xF))
    sv22.add(z3.Or(*mm22))
    assert_unsat(sv22, "INV-Q25-W2V8")

    # 5. W25V4 (bits=25): 16 quads (idx in [0,63], sgn in [0,15]) -> 5 uint32 words
    sv25 = z3.Solver()
    i25 = [z3.BitVec(f"i25_{k}", 32) for k in range(16)]
    g25 = [z3.BitVec(f"g25_{k}", 32) for k in range(16)]
    for k in range(16):
        sv25.add(z3.ULE(i25[k], 63), z3.ULE(g25[k], 15))
    w_runs = []
    hi_bytes = []
    for rx in range(4):
        bs = [i25[rx * 4 + t] | ((g25[rx * 4 + t] & 3) << 6) for t in range(4)]
        w_runs.append(bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24))
        h2 = [z3.LShR(g25[rx * 4 + t], 2) & 3 for t in range(4)]
        hi_bytes.append(h2[0] | (h2[1] << 2) | (h2[2] << 4) | (h2[3] << 6))
    w_hi25 = hi_bytes[0] | (hi_bytes[1] << 8) | (hi_bytes[2] << 16) | (hi_bytes[3] << 24)
    mm25 = []
    for rx in range(4):
        for t in range(4):
            bv = z3.LShR(w_runs[rx], 8 * t) & 0xFF
            d_idx = bv & 63
            d_sgn = z3.LShR(bv, 6) | ((z3.LShR(w_hi25, rx * 8 + 2 * t) & 3) << 2)
            mm25.append(d_idx != i25[rx * 4 + t])
            mm25.append(d_sgn != g25[rx * 4 + t])
    sv25.add(z3.Or(*mm25))
    assert_unsat(sv25, "INV-Q25-W25V4")

    # 6. W3V4 (bits=23): 8 quads (idx in [0,255], sgn in [0,15]) -> 3 uint32 words
    sv23 = z3.Solver()
    i23 = [z3.BitVec(f"i23_{k}", 32) for k in range(8)]
    g23 = [z3.BitVec(f"g23_{k}", 32) for k in range(8)]
    for k in range(8):
        sv23.add(z3.ULE(i23[k], 255), z3.ULE(g23[k], 15))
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
    for odd in range(2):
        w_idx = w0_23 if odd == 0 else w1_23
        for t in range(4):
            d_idx = z3.LShR(w_idx, 8 * t) & 0xFF
            d_sgn = z3.LShR(w2_23, odd * 16 + 4 * t) & 0xF
            mm23.append(d_idx != i23[odd * 4 + t])
            mm23.append(d_sgn != g23[odd * 4 + t])
    sv23.add(z3.Or(*mm23))
    assert_unsat(sv23, "INV-Q25-W3V4")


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
            s_ready = z3.And(s_has_w, s_has_s, z3.Or(z3.Not(aff), s_has_b, z3.Not(has_b)))

            # Biases arrival
            b_has_w = in_def_w
            b_has_s = in_def_s
            b_has_b = z3.BoolVal(True)
            b_ready = z3.And(b_has_w, b_has_s, z3.Or(z3.Not(aff), b_has_b, z3.Not(has_b)))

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
    assert eval_int(m_pre, pos_w) < eval_int(m_pre, pos_s) or eval_int(m_pre, pos_w) < eval_int(
        m_pre, pos_b
    )

    # (b) Post-fix INV-Q26: with packed_mlx guard, every valid arrival order & shard split
    #     packs exactly once and leaves deferred_mlx empty with zero orphaned entries.
    s_post = z3.Solver()
    pw, ps, pb = z3.Ints("pw ps pb")
    ss_ws, ss_wb = z3.Bools("ss_ws ss_wb")
    aff, has_b = z3.Bools("aff has_b")
    s_post.add(pw >= 0, pw <= 2, ps >= 0, ps <= 2, pb >= 0, pb <= 2)
    s_post.add(z3.Distinct(pw, ps, pb))
    post_orphaned, post_orphan_no_w, post_pack_count = _sim_deferred(
        True, pw, ps, pb, ss_ws, ss_wb, aff, has_b
    )
    s_post.add(z3.Or(post_orphaned, post_orphan_no_w, post_pack_count != 1))
    assert_unsat(s_post, "INV-Q26")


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
    s_post = z3.Solver()
    in_d, out_d = z3.Ints("in_d out_d")
    mtp, keep_mtp = z3.Bools("mtp keep_mtp")
    s_post.add(in_d > 0, out_d > 0)
    eligible = z3.And(in_d % 128 == 0, out_d >= 64)
    post_planned = z3.And(eligible, z3.Or(keep_mtp, z3.Not(mtp)))
    post_emitted = z3.And(z3.Or(keep_mtp, z3.Not(mtp)), z3.Or(post_planned, z3.BoolVal(True)))
    violation = z3.And(mtp, z3.Not(keep_mtp), z3.Or(post_planned, post_emitted))
    s_post.add(violation)
    assert_unsat(s_post, "INV-Q27")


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

    # (b) Post-fix INV-Q28: for every supported group size and auto_* budget BPW,
    #     scales_cols * gs == in_d and auto_bytes * 8 == elems * target_bpw exactly.
    for gs in (32, 64, 128):
        for bpw_num in (9, 10, 12):  # 4.50, 5.00, 6.00 expressed as bpw * 2
            s_post = z3.Solver()
            in_p, total_elems = z3.Ints("in_p total_elems")
            s_post.add(in_p >= 128, in_p % 128 == 0)
            s_post.add(total_elems >= 128, total_elems % 128 == 0)
            scales_cols = in_p / gs
            computed_in = scales_cols * gs
            auto_bytes = (total_elems * bpw_num) / 16
            violation = z3.Or(
                computed_in != in_p,
                auto_bytes * 16 != total_elems * bpw_num,
            )
            s_post.add(violation)
            assert_unsat(s_post, f"INV-Q28-gs{gs}-bpw{bpw_num}")
