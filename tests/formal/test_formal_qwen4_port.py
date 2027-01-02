# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT proofs for the Qwen4 phased upstream port (INV-Q4-01 .. INV-Q4-08)."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import (
    assert_proven_invariant,
    z3_max,
    z3_min,
)


def test_inv_q4_01_affine_gather_dequant_bitpacking_bounds() -> None:
    """INV-Q4-01: 4-bit/8-bit affine KV gather-dequant bit-packing covers all 256 dims without shift or group overflow."""
    bits = z3.Int("bits")
    word_idx = z3.Int("word_idx")
    lane_i = z3.Int("lane_i")
    word_idx2 = z3.Int("word_idx2")
    lane_i2 = z3.Int("lane_i2")

    head_dim = 256
    group_size = 64
    num_groups = head_dim // group_size  # 4
    words = 8 * bits
    per_word = z3.If(bits == 4, 8, 4)

    def build_premises(require_bits_4_or_8: bool) -> list[z3.BoolRef]:
        bits_guard = (
            z3.Or(bits == 4, bits == 8)
            if require_bits_4_or_8
            else z3.And(bits >= 2, bits <= 16)
        )
        return [
            bits_guard,
            word_idx >= 0,
            word_idx < words,
            lane_i >= 0,
            lane_i < per_word,
            word_idx2 >= 0,
            word_idx2 < words,
            lane_i2 >= 0,
            lane_i2 < per_word,
        ]

    group_idx = word_idx / (2 * bits)
    shift = bits * lane_i
    out_offset = word_idx * per_word + lane_i
    out_offset2 = word_idx2 * per_word + lane_i2

    violation = z3.Or(
        words * per_word != head_dim,
        group_idx < 0,
        group_idx >= num_groups,
        shift < 0,
        shift >= 32,
        out_offset < 0,
        out_offset >= head_dim,
        z3.And(
            out_offset == out_offset2,
            z3.Or(word_idx != word_idx2, lane_i != lane_i2),
        ),
    )

    assert_proven_invariant(
        name="INV-Q4-01",
        premises=build_premises(require_bits_4_or_8=True),
        violation=violation,
        mutated_premises=build_premises(require_bits_4_or_8=False),
    )


def test_inv_q4_02_batch_qsa_to_singleton_preservation() -> None:
    """INV-Q4-02: BatchQSAKVCache.to_singleton preserves KV offset, indexer offset, and bounded pooled blocks."""
    offset = z3.Int("offset")
    index_offset = z3.Int("index_offset")
    ratio = z3.Int("ratio")
    bank_blocks = z3.Int("bank_blocks")
    has_bank = z3.Bool("has_bank")

    base_premises = [
        offset >= 0,
        index_offset >= 0,
        ratio >= 1,
        bank_blocks >= 0,
        bank_blocks * ratio <= index_offset,
    ]

    def build_violation(preserve_bank_blocks: bool) -> z3.BoolRef:
        singleton_offset = offset
        singleton_index_offset = index_offset
        singleton_pooled = z3.If(
            has_bank,
            bank_blocks if preserve_bank_blocks else bank_blocks + 1,
            0,
        )
        return z3.Or(
            singleton_offset != offset,
            singleton_index_offset != index_offset,
            singleton_pooled < 0,
            singleton_pooled * ratio > singleton_index_offset,
        )

    assert_proven_invariant(
        name="INV-Q4-02",
        premises=base_premises,
        violation=build_violation(preserve_bank_blocks=True),
        mutated_violation=build_violation(preserve_bank_blocks=False),
    )


def test_inv_q4_03_weakref_pooled_index_tag_identity_isolation() -> None:
    """INV-Q4-03: Weakref _pooled_index_tag never matches a collected or distinct indexer tag."""
    tag_present = z3.Bool("tag_present")
    tag_alive = z3.Bool("tag_alive")
    query_present = z3.Bool("query_present")
    tag_id = z3.Int("tag_id")
    query_id = z3.Int("query_id")

    premises = [
        tag_id >= 1,
        query_id >= 1,
        z3.Implies(z3.Not(tag_present), z3.Not(tag_alive)),
    ]

    def same_tag_expr(check_alive: bool) -> z3.BoolRef:
        non_none_match = (
            z3.And(tag_present, tag_alive, tag_id == query_id)
            if check_alive
            else z3.And(tag_present, tag_id == query_id)
        )
        return z3.If(z3.Not(query_present), z3.Not(tag_present), non_none_match)

    def build_violation(check_alive: bool) -> z3.BoolRef:
        same = same_tag_expr(check_alive)
        # Violation: matched when query is present but tag is dead or different id.
        return z3.And(
            query_present,
            same,
            z3.Or(z3.Not(tag_present), z3.Not(tag_alive), tag_id != query_id),
        )

    assert_proven_invariant(
        name="INV-Q4-03",
        premises=premises,
        violation=build_violation(check_alive=True),
        mutated_violation=build_violation(check_alive=False),
    )


def test_inv_q4_04_wide_window_copy_alignment_bounds() -> None:
    """INV-Q4-04: _widest_copy enforces MAX_COPY floor and never exceeds commit alignment remainder when above floor."""
    max_copy = 15
    shared_cap = 64

    rows = z3.Int("rows")
    batch_rows = z3.Int("batch_rows")
    align = z3.Int("align")
    q_blocks = z3.Int("q_blocks")
    rem_mod = z3.Int("rem_mod")
    greedy = z3.Bool("greedy")

    premises = [
        rows >= 16,
        rows <= 512,
        batch_rows >= 1,
        batch_rows <= 8,
        align >= 0,
        align <= 256,
        q_blocks >= 0,
        rem_mod >= 0,
        z3.Implies(align > 0, rem_mod < align),
    ]

    rem = align - rem_mod

    def build_violation(apply_align_cap: bool) -> z3.BoolRef:
        rows_eff = z3.If(batch_rows > 1, z3_min(shared_cap, rows / batch_rows), rows)
        rows_aligned = (
            z3.If(align > 0, z3_min(rows_eff, rem), rows_eff)
            if apply_align_cap
            else rows_eff
        )
        widest = z3.If(
            z3.And(batch_rows == 1, greedy),
            max_copy,
            z3_max(max_copy, rows_aligned - 1),
        )
        return z3.Or(
            widest < max_copy,
            z3.And(batch_rows == 1, greedy, widest != max_copy),
            z3.And(
                align > 0,
                rem >= max_copy + 1,
                z3.Not(z3.And(batch_rows == 1, greedy)),
                widest + 1 > rem,
            ),
        )

    assert_proven_invariant(
        name="INV-Q4-04",
        premises=premises,
        violation=build_violation(apply_align_cap=True),
        mutated_violation=build_violation(apply_align_cap=False),
    )


def test_inv_q4_05_qsa_prefill_sample_rank_bounds() -> None:
    """INV-Q4-05: qsa_prefill_select._sample_rank stays within [1, SAMPLES] for all blocks >= MIN_BLOCKS."""
    samples = 2048
    topk = 512
    cap = 3072
    min_blocks = 16384

    blocks = z3.Int("blocks")

    def build_premises(enforce_min_blocks: bool) -> list[z3.BoolRef]:
        return [
            blocks >= (min_blocks if enforce_min_blocks else 1),
            blocks <= 1_048_576,
        ]

    # Exact scaled integer form of:
    # expected = SAMPLES * TOPK / blocks
    # rank = max(1, int(min(expected * 1.6 + 8, SAMPLES * CAP / blocks * 0.7)))
    # Multiply by 10 to stay in exact integer arithmetic:
    # term1 = floor((16 * SAMPLES * TOPK) / (10 * blocks)) + 8
    # term2 = floor((7 * SAMPLES * CAP) / (10 * blocks))
    term1 = (16 * samples * topk) / (10 * blocks) + 8
    term2 = (7 * samples * cap) / (10 * blocks)
    rank = z3_max(1, z3_min(term1, term2))

    violation = z3.Or(rank < 1, rank > samples)

    assert_proven_invariant(
        name="INV-Q4-05",
        premises=build_premises(enforce_min_blocks=True),
        violation=violation,
        mutated_premises=build_premises(enforce_min_blocks=False),
    )


def test_inv_q4_06_mtp_lazy_verify_front_resume_and_commit_ordering() -> None:
    """INV-Q4-06: _VerifyFront.resumes requires matching rows, longer cache, empty records, and identical pre-arrays; keep = accepted + 1 stays in [1, k + 1]."""
    front_rows = z3.Int("front_rows")
    query_rows = z3.Int("query_rows")
    cache_len = z3.Int("cache_len")
    pre_len = z3.Int("pre_len")
    accepted = z3.Int("accepted")
    draft_k = z3.Int("draft_k")
    is_arrays_cache = z3.Bool("is_arrays_cache")
    has_tx = z3.Bool("has_tx")
    records_empty = z3.Bool("records_empty")
    arr_same_id = z3.Bool("arr_same_id")

    premises = [
        front_rows >= 2,
        query_rows >= 2,
        pre_len >= 1,
        cache_len >= 1,
        draft_k >= 1,
        draft_k <= 15,
        accepted >= 0,
        accepted <= draft_k,
    ]

    keep = accepted + 1

    def build_violation(require_empty_records: bool) -> z3.BoolRef:
        resumes = z3.And(
            query_rows == front_rows,
            cache_len > pre_len,
            is_arrays_cache,
            has_tx,
            records_empty if require_empty_records else z3.BoolVal(True),
            arr_same_id,
        )
        return z3.Or(
            keep < 1,
            keep > draft_k + 1,
            z3.And(
                resumes,
                z3.Or(
                    query_rows != front_rows,
                    cache_len <= pre_len,
                    z3.Not(is_arrays_cache),
                    z3.Not(has_tx),
                    z3.Not(records_empty),
                    z3.Not(arr_same_id),
                ),
            ),
        )

    assert_proven_invariant(
        name="INV-Q4-06",
        premises=premises,
        violation=build_violation(require_empty_records=True),
        mutated_violation=build_violation(require_empty_records=False),
    )


def test_inv_q4_07_qwen4_exp_grammar_reasoning_parser_dispatch() -> None:
    """INV-Q4-07: _grammar_reasoning_parser maps qwen4_exp to qwen_3_5 when unset and preserves explicit overrides."""
    # Model type codes: 0=other, 1=gpt_oss, 2=qwen4_exp
    # Parser codes: 0=None, 1=harmony, 2=qwen_3_5, 3=custom
    model_type = z3.Int("model_type")
    explicit_parser = z3.Int("explicit_parser")

    premises = [
        model_type >= 0,
        model_type <= 2,
        explicit_parser >= 0,
        explicit_parser <= 3,
    ]

    def build_violation(dispatch_qwen4: bool) -> z3.BoolRef:
        resolved = z3.If(
            explicit_parser != 0,
            explicit_parser,
            z3.If(
                model_type == 1,
                1,
                z3.If(
                    z3.And(z3.BoolVal(dispatch_qwen4), model_type == 2),
                    2,
                    0,
                ),
            ),
        )
        return z3.Or(
            z3.And(explicit_parser == 0, model_type == 2, resolved != 2),
            z3.And(explicit_parser != 0, resolved != explicit_parser),
            z3.And(explicit_parser == 0, model_type == 0, resolved != 0),
        )

    assert_proven_invariant(
        name="INV-Q4-07",
        premises=premises,
        violation=build_violation(dispatch_qwen4=True),
        mutated_violation=build_violation(dispatch_qwen4=False),
    )


def test_inv_q4_08_non_affine_offload_switch_glu_fallback() -> None:
    """INV-Q4-08: OffloadSwitchGLU.can_use_affine_verify is False for all non-affine modes and unsupported dtypes."""
    # Mode codes: 0=affine, 1=mxfp4, 2=nvfp4, 3=mxfp8
    mode = z3.Int("mode")
    quantized = z3.Bool("quantized")
    dtype_ok = z3.Bool("dtype_ok")

    premises = [
        mode >= 0,
        mode <= 3,
    ]

    def build_violation(require_affine: bool) -> z3.BoolRef:
        allowed = z3.And(
            quantized,
            (mode == 0) if require_affine else z3.BoolVal(True),
            dtype_ok,
        )
        return z3.Or(
            z3.And(mode != 0, allowed),
            z3.And(z3.Not(dtype_ok), allowed),
            z3.And(z3.Not(quantized), allowed),
        )

    assert_proven_invariant(
        name="INV-Q4-08",
        premises=premises,
        violation=build_violation(require_affine=True),
        mutated_violation=build_violation(require_affine=False),
    )
