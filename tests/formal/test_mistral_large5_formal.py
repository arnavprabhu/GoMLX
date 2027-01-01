# SPDX-License-Identifier: Apache-2.0
"""Z3 formal invariant proofs for Mistral Large 5 runtime, KV quantization, and MTP."""

from __future__ import annotations

import z3

from ._z3_helpers import assert_proven_invariant


def test_inv_ml5_01_open_think_respects_turn_boundary() -> None:
    """INV-ML5-01: Open [THINK] detection considers only markers after the final turn boundary."""
    turn_pos = z3.Int("turn_pos")
    last_open = z3.Int("last_open")
    last_close = z3.Int("last_close")
    seq_len = z3.Int("seq_len")

    # Guarded logic: only opens strictly after turn_pos count; closed if last_close > last_open.
    open_after_turn = last_open > turn_pos
    unclosed_after_turn = z3.And(open_after_turn, last_close < last_open)

    # Mutated (pre-fix) logic: ignores turn boundary completely.
    mutated_open = z3.And(last_open >= 0, last_close < last_open)

    premises = [
        seq_len >= 4,
        turn_pos >= 0,
        turn_pos < seq_len,
        last_open >= -1,
        last_open < seq_len,
        last_close >= -1,
        last_close < seq_len,
        # Prior turn had an unclosed [THINK], current turn has none.
        last_open < turn_pos,
        last_close < last_open,
    ]
    # Invariant: when last_open < turn_pos, prompt must NOT report open thinking.
    violation = unclosed_after_turn
    mutated_violation = mutated_open

    assert_proven_invariant(
        name="INV-ML5-01",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_ml5_02_kv_affine8_row_width_alignment_and_compression() -> None:
    """INV-ML5-02: Affine8 K/V rows (GROUP=64) strictly compress BF16 rows and preserve exact byte width."""
    group = 64
    head_dim = z3.Int("head_dim")
    n_groups = z3.Int("n_groups")
    bf16_bytes = 2 * head_dim
    # Each group of 64 elements stores 64 uint8 bytes + 2 bf16 (4 bytes) scale/bias.
    packed_bytes = head_dim + 4 * n_groups

    premises = [
        n_groups >= 1,
        head_dim == n_groups * group,
    ]
    # Invariant: packed_bytes == 68 * n_groups < 128 * n_groups == bf16_bytes.
    violation = z3.Or(packed_bytes >= bf16_bytes, packed_bytes != 68 * n_groups)

    # Mutated (wrong overhead: 64 bytes of metadata per group instead of 4).
    mutated_packed = head_dim + 64 * n_groups
    mutated_violation = z3.Or(
        mutated_packed >= bf16_bytes, mutated_packed != 68 * n_groups
    )

    assert_proven_invariant(
        name="INV-ML5-02",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_ml5_03_compact_restore_workspace_gating() -> None:
    """INV-ML5-03: Compact expert restore workspace is charged iff chunk rows reach RESTORE_MIN_TOKENS."""
    restore_min_tokens = 29960
    chunk_rows = z3.Int("chunk_rows")
    workspace_bytes = z3.Int("workspace_bytes")
    charged_bytes = z3.If(chunk_rows >= restore_min_tokens, workspace_bytes, 0)

    premises = [
        chunk_rows >= 1,
        chunk_rows < restore_min_tokens,
        workspace_bytes > 0,
    ]
    # Invariant: short chunks (< RESTORE_MIN_TOKENS) never pay restore workspace.
    violation = charged_bytes > 0
    # Mutated (pre-fix): unconditionally charges workspace_bytes.
    mutated_violation = workspace_bytes > 0

    assert_proven_invariant(
        name="INV-ML5-03",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_ml5_04_mtp_verify_window_and_copy_budget_bound() -> None:
    """INV-ML5-04: Mistral 5 wide context-copy verify proposals stay within [0, min(room, cap - 1)]."""
    cap = 256
    room = z3.Int("room")
    match_len = z3.Int("match_len")
    max_drafts = cap - 1
    proposed = z3.If(
        match_len <= room,
        z3.If(match_len <= max_drafts, match_len, max_drafts),
        z3.If(room <= max_drafts, room, max_drafts),
    )

    premises = [
        room >= 0,
        match_len >= 0,
    ]
    # Invariant: 0 <= proposed <= room AND proposed + 1 <= cap.
    violation = z3.Or(proposed < 0, proposed > room, proposed + 1 > cap)

    # Mutated (unbounded copy ignoring cap): proposes min(match_len, room).
    mutated_proposed = z3.If(match_len <= room, match_len, room)
    mutated_violation = z3.Or(
        mutated_proposed < 0,
        mutated_proposed > room,
        mutated_proposed + 1 > cap,
    )

    assert_proven_invariant(
        name="INV-ML5-04",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )
