# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the Qwen4 phased upstream port (Waves A, B, and C)."""

from __future__ import annotations

import copy
import gc
import importlib
import json
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from safetensors.numpy import save_file

from omlx.patches import moe_expert_offload
from omlx.patches.mlx_lm_mtp import batch_generator, context_copy
from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    apply_mlx_vlm_qwen4_exp_compat_patch,
    qsa_fast,
    qsa_prefill_select,
)
from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    chat as qwen4_chat,
)
from omlx.server import _grammar_reasoning_parser

apply_mlx_vlm_qwen4_exp_compat_patch()
_qwen4_lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")


class _DummyIndexerTag:
    pass


# ---------------------------------------------------------------------------
# 1. 4-bit / 8-bit Affine Gather-Dequant Bit-Packing & Fallback
# ---------------------------------------------------------------------------


@given(
    bits=st.sampled_from([4, 8]),
    seq_len=st.integers(min_value=4, max_value=24),
    n_indices=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_qwen4_affine_gather_dequant_bitpacking_and_fallback(
    bits: int,
    seq_len: int,
    n_indices: int,
    seed: int,
) -> None:
    """Affine 4-bit/8-bit KV gather-dequant preserves bit-packing invariants and matches dense dequant."""
    rng = np.random.default_rng(seed)
    group_size = 64
    head_dim = 256
    kv_heads = 2

    raw = mx.array(
        rng.standard_normal((1, kv_heads, seq_len, head_dim)).astype(np.float32),
        dtype=mx.bfloat16,
    )
    w, s, b = mx.quantize(raw, group_size=group_size, bits=bits, mode="affine")
    mx.eval(w, s, b)

    # Bit-packing invariants required by _gather_dequant_affine_kv_rows:
    expected_words = 8 * bits
    per_word = 32 // bits
    assert int(w.shape[-1]) == expected_words
    assert expected_words * per_word == head_dim
    assert int(s.shape[-1]) == head_dim // group_size
    assert all(
        0 <= word_idx // (2 * bits) < int(s.shape[-1])
        for word_idx in range(expected_words)
    )

    idx_np = rng.integers(0, seq_len, size=(1, n_indices), dtype=np.int32)
    indices = mx.array(idx_np)
    gathered = qsa_fast._gather_qsa_kv(
        (w, s, b),
        indices,
        quantized_kv=True,
        group_size=group_size,
        bits=bits,
        dtype=mx.bfloat16,
    )
    ref_full = mx.dequantize(
        w, s, b, group_size=group_size, bits=bits, dtype=mx.bfloat16
    )
    ref = mx.take(ref_full, indices[0], axis=2)
    mx.eval(gathered, ref)
    assert gathered.shape == (1, kv_heads, n_indices, head_dim)
    assert bool(mx.allclose(gathered, ref, atol=1e-2, rtol=1e-2).item())


# ---------------------------------------------------------------------------
# 2. BatchQSAKVCache.to_singleton Preservation & Weakref Tag Transfer
# ---------------------------------------------------------------------------


@given(
    seq_len=st.integers(min_value=4, max_value=16),
    keep_row=st.sampled_from([0, 1]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_qwen4_batch_qsa_to_singleton_preserves_state_and_weakref(
    seq_len: int,
    keep_row: int,
    seed: int,
) -> None:
    """Filtering a 2-row BatchQSAKVCache to 1 row and calling to_singleton preserves KV, indexer, and weakref tag."""
    rng = np.random.default_rng(seed)
    caches = []
    for _ in range(2):
        c = _qwen4_lang.QSAKVCache()
        k = mx.array(rng.standard_normal((1, 2, seq_len, 16)).astype(np.float32))
        v = mx.array(rng.standard_normal((1, 2, seq_len, 16)).astype(np.float32))
        c.update_and_fetch(k, v)
        ik = mx.array(rng.standard_normal((1, seq_len, 8)).astype(np.float32))
        ip = mx.arange(seq_len, dtype=mx.int32).reshape(1, seq_len)
        c.update_indexer(ik, ip)
        caches.append(c)

    batch = _qwen4_lang.BatchQSAKVCache.merge(caches)
    tag = _DummyIndexerTag()
    ratio = 4
    n_blocks = seq_len // ratio
    pooled_k = mx.array(rng.standard_normal((2, n_blocks, 8)).astype(np.float32))
    bank = _qwen4_lang._BatchPooledBank(rows=2, ratio=ratio, tag=tag)
    bank.keys = pooled_k
    bank.blocks = [n_blocks, n_blocks]
    batch._pooled_bank = bank

    expected_k, expected_v, expected_ik, expected_ip = caches[keep_row].state
    mx.eval(expected_k, expected_v, expected_ik, expected_ip)

    batch.filter(mx.array([keep_row], dtype=mx.int32))
    singleton = batch.to_singleton()
    assert isinstance(singleton, _qwen4_lang.QSAKVCache)
    assert singleton.offset == seq_len
    assert singleton._index_offset == seq_len
    assert isinstance(singleton._pooled_index_tag, weakref.ref)
    assert singleton._pooled_index_tag() is tag

    got_k, got_v, got_ik, got_ip = singleton.state
    mx.eval(got_k, got_v, got_ik, got_ip)
    assert bool(mx.allclose(got_k, expected_k, atol=1e-5).item())
    assert bool(mx.allclose(got_v, expected_v, atol=1e-5).item())
    assert bool(mx.allclose(got_ik, expected_ik, atol=1e-5).item())
    assert bool(mx.array_equal(got_ip, expected_ip).item())

    del tag
    gc.collect()
    assert singleton._pooled_index_tag() is None


# ---------------------------------------------------------------------------
# 3. Weakref _pooled_index_tag Identity Across copy.deepcopy & GC
# ---------------------------------------------------------------------------


@given(
    n_tokens=st.integers(min_value=4, max_value=20),
    ratio=st.sampled_from([2, 4]),
)
def test_qwen4_pooled_indexer_tag_weakref_survives_deepcopy(
    n_tokens: int,
    ratio: int,
) -> None:
    """QSAKVCache stores pooled indexer tag as a weakref that does not pin the indexer and survives deepcopy."""
    cache = _qwen4_lang.QSAKVCache()
    ik = mx.ones((1, n_tokens, 8), dtype=mx.float32)
    ip = mx.arange(n_tokens, dtype=mx.int32).reshape(1, n_tokens)
    cache.update_indexer(ik, ip)

    tag = _DummyIndexerTag()
    pooled = cache.pooled_indexer_keys(
        compress_ratio=ratio,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, pos: x,
        cache_tag=tag,
    )
    mx.eval(pooled)
    assert isinstance(cache._pooled_index_tag, weakref.ref)
    assert cache._pooled_index_tag() is tag
    assert int(pooled.shape[1]) == n_tokens // ratio

    # Weakref must survive copy.deepcopy(cache) without TypeError.
    cloned = copy.deepcopy(cache)
    assert isinstance(cloned._pooled_index_tag, weakref.ref)
    assert cloned._pooled_index_tag() is tag

    # Dropping strong reference to tag clears both weakrefs.
    del tag
    gc.collect()
    assert cache._pooled_index_tag() is None
    assert cloned._pooled_index_tag() is None


# ---------------------------------------------------------------------------
# 4. Pooled Index Bank Evaluated With Cache State
# ---------------------------------------------------------------------------


@given(
    n_tokens=st.integers(min_value=4, max_value=16),
    ratio=st.sampled_from([2, 4]),
)
def test_qwen4_pooled_index_bank_evaluated_with_cache_state(
    n_tokens: int,
    ratio: int,
) -> None:
    """QSAKVCache._indexer_state depends on _pooled_index_keys so cache.state evaluates the pooled bank."""
    cache = _qwen4_lang.QSAKVCache()
    k = mx.ones((1, 2, n_tokens, 8), dtype=mx.float32)
    v = mx.ones((1, 2, n_tokens, 8), dtype=mx.float32)
    cache.update_and_fetch(k, v)
    ik = mx.arange(n_tokens * 8, dtype=mx.float32).reshape(1, n_tokens, 8)
    ip = mx.arange(n_tokens, dtype=mx.int32).reshape(1, n_tokens)
    cache.update_indexer(ik, ip)

    tag = _DummyIndexerTag()
    pooled = cache.pooled_indexer_keys(
        compress_ratio=ratio,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, pos: x,
        cache_tag=tag,
    )
    state = cache.state
    assert len(state) == 4
    mx.eval(*state)
    assert cache._pooled_index_keys is not None
    assert int(pooled.shape[1]) == n_tokens // ratio
    assert bool(mx.array_equal(state[2], ik).item())
    assert bool(mx.array_equal(state[3], ip).item())


# ---------------------------------------------------------------------------
# 5. nvfp4 PLE SSD Shard Row Decode Parity
# ---------------------------------------------------------------------------


@given(
    vocab_size=st.sampled_from([8, 16]),
    embed_dim=st.sampled_from([32, 64]),
    indices=st.lists(
        st.integers(min_value=0, max_value=7),
        min_size=1,
        max_size=6,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_qwen4_nvfp4_ple_ssd_shard_row_decode_matches_dense(
    vocab_size: int,
    embed_dim: int,
    indices: list[int],
    seed: int,
) -> None:
    """DiskBackedShardedEmbedding reads nvfp4 PLE shards from SSD and matches dense mx.dequantize."""
    rng = np.random.default_rng(seed)
    dense = mx.array(
        rng.standard_normal((vocab_size, embed_dim)).astype(np.float32),
        dtype=mx.bfloat16,
    )
    w, s, *_ = mx.quantize(dense, group_size=16, bits=4, mode="nvfp4")
    mx.eval(w, s)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        shard_name = "ple-00001.safetensors"
        prefix = "model.embed_tokens_per_layer"
        save_file(
            {
                f"{prefix}.0.weight": np.array(w),
                f"{prefix}.0.scales": np.array(s),
            },
            str(tmp / shard_name),
        )
        (tmp / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        f"{prefix}.0.weight": shard_name,
                        f"{prefix}.0.scales": shard_name,
                    }
                }
            ),
            encoding="utf-8",
        )
        emb = _qwen4_lang.DiskBackedShardedEmbedding(
            model_path=tmp,
            prefix=prefix,
            shard_sizes=(vocab_size,),
            dims=embed_dim,
        )
        try:
            tok_ids = mx.array([indices], dtype=mx.int32)
            got = emb(tok_ids)
            ref_full = mx.dequantize(
                w, s, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16
            )
            ref = ref_full[tok_ids]
            mx.eval(got, ref)
            assert got.shape == ref.shape
            assert bool(mx.allclose(got, ref, atol=1e-2, rtol=1e-2).item())
        finally:
            emb.close()


# ---------------------------------------------------------------------------
# 6. chat.py Partial Assistant Message Suffix Stripping
# ---------------------------------------------------------------------------


@given(
    prefix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs")),
        min_size=1,
        max_size=24,
    ),
    tokenize=st.booleans(),
)
def test_qwen4_chat_continue_final_assistant_message_strips_turn_end(
    prefix: str,
    tokenize: bool,
) -> None:
    """install_segment_chat strips _TURN_END when continue_final_message=True on an assistant tail."""
    turn_end = qwen4_chat._TURN_END

    class _FakeTokenizer:
        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]

        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            return_dict=False,
            add_generation_prompt=True,
            **kwargs,
        ):
            assert add_generation_prompt is False
            rendered = f"<|im_start|>assistant\n{messages[-1]['content']}{turn_end}"
            if tokenize:
                return self.encode(rendered)
            return rendered

    tok = _FakeTokenizer()
    proc = SimpleNamespace(tokenizer=tok)
    qwen4_chat.install_segment_chat(proc)

    messages = [{"role": "assistant", "content": prefix}]
    out = tok.apply_chat_template(
        messages,
        tokenize=tokenize,
        continue_final_message=True,
        add_generation_prompt=True,
    )
    expected_text = f"<|im_start|>assistant\n{prefix}"
    expected_ids = [ord(c) for c in expected_text]
    if tokenize:
        assert out == expected_ids
    else:
        assert str(out) == expected_text
        assert list(out.token_ids) == expected_ids
        assert not str(out).endswith(turn_end)


# ---------------------------------------------------------------------------
# 7. qwen4_exp Grammar Reasoning Parser Dispatch
# ---------------------------------------------------------------------------


@given(
    explicit_parser=st.one_of(
        st.none(),
        st.sampled_from(["qwen_3_5", "deepseek_r1", "harmony", "custom_parser"]),
    ),
    other_model_type=st.sampled_from(["llama", "qwen3", "mistral", "gemma4"]),
)
def test_qwen4_grammar_reasoning_parser_and_partial_thinking_dispatch(
    explicit_parser: str | None,
    other_model_type: str,
) -> None:
    """_grammar_reasoning_parser maps qwen4_exp to qwen_3_5 when unset and preserves explicit overrides."""
    q4_engine = SimpleNamespace(model_type="qwen4_exp")
    other_engine = SimpleNamespace(model_type=other_model_type)

    if explicit_parser is None:
        assert _grammar_reasoning_parser(q4_engine, None) == "qwen_3_5"
        assert _grammar_reasoning_parser(other_engine, None) is None
    else:
        assert _grammar_reasoning_parser(q4_engine, explicit_parser) == explicit_parser
        assert (
            _grammar_reasoning_parser(other_engine, explicit_parser) == explicit_parser
        )


# ---------------------------------------------------------------------------
# 8. Non-Affine OffloadSwitchGLU Fallback
# ---------------------------------------------------------------------------


@given(
    mode=st.sampled_from(["affine", "mxfp4", "nvfp4", "mxfp8"]),
    bits=st.sampled_from([4, 8]),
    group_size=st.sampled_from([32, 64, 128]),
    dtype=st.sampled_from([mx.float16, mx.bfloat16, mx.float32]),
)
def test_moe_offload_non_affine_skips_affine_verify(
    mode: str,
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
) -> None:
    """OffloadSwitchGLU.can_use_affine_verify returns False whenever mode != 'affine' or dtype unsupported."""
    obj = moe_expert_offload.OffloadSwitchGLU.__new__(
        moe_expert_offload.OffloadSwitchGLU
    )
    obj._quantized = True
    obj._mode = mode
    obj._bits = bits
    obj._group_size = group_size
    obj._gate_is_resident = False
    obj._up_is_resident = False
    obj._down_is_resident = False
    obj._scales_dtype = mx.bfloat16

    allowed = obj.can_use_affine_verify(dtype)
    if mode != "affine":
        assert allowed is False
    if dtype not in (mx.float16, mx.bfloat16):
        assert allowed is False


# ---------------------------------------------------------------------------
# 9. Wide-Window Copy Progression & Commit Alignment Bounds
# ---------------------------------------------------------------------------


@given(
    max_rows=st.integers(min_value=16, max_value=512),
    align=st.integers(min_value=0, max_value=128),
    history_len=st.integers(min_value=0, max_value=512),
    committed_len=st.integers(min_value=0, max_value=32),
    batch_rows=st.integers(min_value=1, max_value=4),
    greedy=st.booleans(),
)
def test_mtp_wide_window_copy_progression_and_commit_alignment(
    max_rows: int,
    align: int,
    history_len: int,
    committed_len: int,
    batch_rows: int,
    greedy: bool,
) -> None:
    """_widest_copy enforces MAX_COPY floor, batch_rows division, and commit alignment ceiling."""
    sampler = None if greedy else SimpleNamespace(temp=0.7)
    model = SimpleNamespace(
        _omlx_mtp_wide_copy_rows=max_rows,
        _omlx_mtp_commit_align=align,
    )
    gen_batch = SimpleNamespace(
        model=model,
        tokens=[[0] * history_len],
        samplers=[sampler],
        fallback_sampler=sampler,
    )
    state = SimpleNamespace(batch_rows=batch_rows)
    committed_ids = [1] * committed_len

    widest = batch_generator._widest_copy(gen_batch, state, committed_ids)
    assert widest >= context_copy.MAX_COPY

    if batch_rows == 1 and greedy:
        assert widest == context_copy.MAX_COPY
    else:
        expected_rows = max_rows
        if batch_rows > 1:
            expected_rows = min(
                batch_generator._SHARED_COPY_ROWS, expected_rows // batch_rows
            )
        if align > 0:
            committed = history_len + committed_len
            rem = align - committed % align
            expected_rows = min(expected_rows, rem)
        assert widest == max(context_copy.MAX_COPY, expected_rows - 1)


# ---------------------------------------------------------------------------
# 10. MTP Lazy Verify Front Resume & QSA Prefill Block Selection Bounds
# ---------------------------------------------------------------------------


@given(
    rows=st.integers(min_value=2, max_value=16),
    query_rows=st.integers(min_value=2, max_value=16),
    has_records=st.booleans(),
    swap_array=st.booleans(),
    blocks=st.integers(min_value=qsa_prefill_select.MIN_BLOCKS, max_value=131_072),
)
def test_mtp_lazy_verify_front_resumes_and_qsa_block_selection_bounds(
    rows: int,
    query_rows: int,
    has_records: bool,
    swap_array: bool,
    blocks: int,
) -> None:
    """_VerifyFront.resumes requires exact row count, empty records, and array identity; _sample_rank stays bounded."""
    arr = mx.zeros((1, 2, 4), dtype=mx.float32)
    pre_cache = _qwen4_lang.ArraysCache(1)
    pre_cache.cache = [arr]
    pre_cache._speculation = {
        "length": query_rows,
        "records": [("dummy",)] if has_records else [],
    }
    if swap_array:
        pre_cache.cache = [mx.zeros((1, 2, 4), dtype=mx.float32)]

    front = _qwen4_lang._VerifyFront(
        rows=rows,
        pre=[[arr]],
        caches=[_qwen4_lang.ArraysCache(1)],
        hidden=mx.zeros((1, rows, 4)),
        write=None,
    )
    tail_cache = _qwen4_lang.ArraysCache(1)
    resumed = front.resumes([pre_cache, tail_cache], query_rows)
    expected_resume = (rows == query_rows) and (not has_records) and (not swap_array)
    assert resumed is expected_resume

    # Short cache (len <= len(pre)) must never resume.
    assert front.resumes([pre_cache], rows) is False

    # qsa_prefill_select._sample_rank always stays within [1, SAMPLES].
    rank = qsa_prefill_select._sample_rank(blocks)
    assert 1 <= rank <= qsa_prefill_select.SAMPLES
