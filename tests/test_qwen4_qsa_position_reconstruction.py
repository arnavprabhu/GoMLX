# SPDX-License-Identifier: Apache-2.0
"""Regression tests for mixed Qwen4 QSA text/MRoPE cache positions."""

import sys
import types

import mlx.core as mx
import pytest

from omlx.cache import type_handlers
from omlx.cache.type_handlers import Qwen4QSAKVCacheHandler


def _state(positions):
    batch = positions.shape[0]
    length = positions.shape[-1]
    return {
        "states": (
            mx.zeros((batch, 1, length, 1)),
            mx.zeros((batch, 1, length, 1)),
            mx.zeros((batch, length, 1)),
            positions,
        )
    }


def _text(value, length, batch=1):
    return mx.full((batch, 1, length), value, dtype=mx.int32)


def _mrope(values, length, batch=1):
    return mx.stack(
        [mx.full((batch, length), value, dtype=mx.int32) for value in values],
        axis=1,
    )


def _positions(*segments):
    result = Qwen4QSAKVCacheHandler().concatenate_states(
        [_state(segment) for segment in segments]
    )["index_position_ids"]
    mx.eval(result)
    return result


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        (
            (_text(7, 2), _mrope((10, 20, 30), 1)),
            [[[7, 7, 10], [7, 7, 20], [7, 7, 30]]],
        ),
        (
            (_mrope((10, 20, 30), 1), _text(7, 2)),
            [[[10, 7, 7], [20, 7, 7], [30, 7, 7]]],
        ),
        (
            (
                _text(1, 1),
                _mrope((2, 3, 4), 1),
                _text(5, 1),
                _mrope((6, 7, 8), 1),
            ),
            [[[1, 2, 5, 6], [1, 3, 5, 7], [1, 4, 5, 8]]],
        ),
    ],
)
def test_mixed_text_positions_promote_to_mrope(segments, expected):
    result = _positions(*segments)

    assert result.shape == (1, 3, len(expected[0][0]))
    assert result.tolist() == expected


def test_all_text_positions_keep_one_channel():
    result = _positions(_text(1, 2), _text(2, 3))

    assert result.shape == (1, 1, 5)
    assert result.tolist() == [[[1, 1, 2, 2, 2]]]


def test_all_mrope_positions_keep_three_channels():
    result = _positions(_mrope((1, 2, 3), 2), _mrope((4, 5, 6), 1))

    assert result.shape == (1, 3, 3)
    assert result.tolist() == [[[1, 1, 4], [2, 2, 5], [3, 3, 6]]]


@pytest.mark.parametrize(
    "segments",
    [
        (mx.zeros((1, 2, 4), dtype=mx.int32),),
        (_text(1, 2), mx.zeros((1, 2, 4), dtype=mx.int32)),
    ],
)
def test_unsupported_channel_count_is_rejected_in_every_state(segments):
    with pytest.raises(ValueError, match="require 1 text channel or 3 MRoPE channels"):
        _positions(*segments)


def test_incompatible_batch_shape_is_rejected():
    first = _state(_text(1, 2, batch=1))
    second = _state(_mrope((2, 3, 4), 2, batch=2))
    second["states"] = (
        mx.zeros((1, 1, 2, 1)),
        mx.zeros((1, 1, 2, 1)),
        mx.zeros((1, 2, 1)),
        second["states"][3],
    )

    with pytest.raises(ValueError, match="consistent batch dimension"):
        Qwen4QSAKVCacheHandler().concatenate_states([first, second])


@pytest.mark.parametrize(
    "segments",
    [
        (mx.zeros((1, 4), dtype=mx.int32),),
        (_mrope((1, 2, 3), 1), mx.zeros((1, 4), dtype=mx.int32)),
    ],
)
def test_non_serialized_position_shape_is_rejected_in_every_state(segments):
    with pytest.raises(ValueError, match=r"must be \[B, C, S\]"):
        _positions(*segments)


def test_partial_auxiliary_state_is_rejected():
    full = _state(_text(1, 4))
    missing_auxiliary = {
        "states": (
            mx.zeros((1, 1, 4, 1)),
            mx.zeros((1, 1, 4, 1)),
            None,
            None,
        )
    }

    with pytest.raises(ValueError, match="complete QSA auxiliary state"):
        Qwen4QSAKVCacheHandler().concatenate_states([full, missing_auxiliary])


def test_empty_cache_block_is_rejected_in_non_empty_prefix():
    with pytest.raises(ValueError, match="cannot contain empty cache blocks"):
        Qwen4QSAKVCacheHandler().concatenate_states(
            [_state(_text(1, 4)), {"states": (None, None, None, None)}]
        )


def test_direct_deserialize_rejects_unsupported_position_channels():
    state = _state(mx.zeros((1, 2, 4), dtype=mx.int32))["states"]

    with pytest.raises(ValueError, match="require 1 text channel or 3 MRoPE"):
        Qwen4QSAKVCacheHandler().deserialize_state(state)


def test_qwen4_single_extract_state_preserves_offset_without_is_full_state():
    keys = mx.zeros((1, 1, 4, 1))
    values = mx.zeros((1, 1, 4, 1))
    index_keys = mx.zeros((1, 4, 1))
    position_ids = mx.arange(4, dtype=mx.int32).reshape(1, 4)
    cache = types.SimpleNamespace(
        state=(keys, values, index_keys, position_ids),
        offset=4,
    )

    extracted = Qwen4QSAKVCacheHandler().extract_state(cache)

    assert extracted["offset"] == 4
    assert "is_full_state" not in extracted
    assert extracted["cache_type"] == "QSAKVCache"
    assert extracted["index_position_ids"].shape == (1, 1, 4)


def test_qwen4_batch_extract_and_reconstruct_cache():
    keys = mx.zeros((2, 1, 4, 1))
    values = mx.zeros((2, 1, 4, 1))
    offset = mx.array([4, 4], dtype=mx.int32)
    left_padding = mx.array([0, 1], dtype=mx.int32)
    index_keys = mx.zeros((2, 4, 1))
    position_ids = mx.zeros((2, 4), dtype=mx.int32)
    cache = types.SimpleNamespace(
        state=((keys, values, offset, left_padding), index_keys, position_ids)
    )

    handler = type_handlers.Qwen4BatchQSAKVCacheHandler()
    extracted = handler.extract_state(cache)

    assert extracted["keys"] is keys
    assert extracted["values"] is values
    assert extracted["offset"] is offset
    assert extracted["left_padding"] is left_padding
    assert extracted["index_keys"] is index_keys
    assert extracted["index_position_ids"].shape == (2, 1, 4)
    assert extracted["is_full_state"] is True
    assert extracted["cache_type"] == "BatchQSAKVCache"

    for state_input in (
        extracted,
        {k: v for k, v in extracted.items() if k != "states"},
    ):
        restored = handler.reconstruct_cache(state_input)
        assert restored is not None
        kv_state, restored_index_keys, restored_positions = restored.state
        assert kv_state[0].shape == keys.shape
        assert kv_state[1].shape == values.shape
        assert kv_state[2].tolist() == [4, 4]
        assert kv_state[3].tolist() == [0, 1]
        assert restored_index_keys.shape == index_keys.shape
        assert restored_positions.shape == (2, 4)


def test_missing_mlx_vlm_returns_none_for_qwen4_handlers(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_vlm", None)
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen4_exp.language", None)

    invalid_single_state = _state(mx.zeros((1, 2, 4), dtype=mx.int32))["states"]
    assert Qwen4QSAKVCacheHandler().deserialize_state(invalid_single_state) is None
    assert (
        type_handlers.Qwen4QSAQuantizedKVCacheHandler().deserialize_state(
            ("invalid",), meta_state=("invalid",)
        )
        is None
    )
    assert (
        type_handlers.Qwen4BatchQSAKVCacheHandler().deserialize_state(
            (None, None, None, None, None, None)
        )
        is None
    )
    assert (
        type_handlers.Qwen4BatchQSAQuantizedKVCacheHandler().deserialize_state(
            ("invalid",), meta_state=("invalid",)
        )
        is None
    )


def _quantized_kv_parts(
    *,
    batch: int = 1,
    heads: int = 2,
    seq_len: int = 4,
    group_size: int = 64,
    bits: int = 4,
    n_groups: int = 1,
):
    packed_width = (n_groups * group_size * bits) // 32
    k_w = mx.zeros((batch, heads, seq_len, packed_width), dtype=mx.uint32)
    k_s = mx.ones((batch, heads, seq_len, n_groups), dtype=mx.bfloat16)
    k_b = mx.zeros((batch, heads, seq_len, n_groups), dtype=mx.bfloat16)
    v_w = mx.ones((batch, heads, seq_len, packed_width), dtype=mx.uint32)
    v_s = mx.ones((batch, heads, seq_len, n_groups), dtype=mx.bfloat16)
    v_b = mx.zeros((batch, heads, seq_len, n_groups), dtype=mx.bfloat16)
    return (k_w, k_s, k_b), (v_w, v_s, v_b)


def test_qwen4_quantized_single_extract_meta_and_roundtrip():
    keys, values = _quantized_kv_parts(
        batch=1, heads=2, seq_len=4, group_size=64, bits=4
    )
    index_keys = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
    position_ids = mx.arange(4, dtype=mx.int32).reshape(1, 4)
    cache = types.SimpleNamespace(
        state=(keys, values, index_keys, position_ids),
        offset=4,
        group_size=64,
        bits=4,
    )

    handler = type_handlers.Qwen4QSAQuantizedKVCacheHandler()
    assert not hasattr(handler, "get_seq_len")
    assert handler.supports_block_slicing is True
    axis_info = handler.get_state_axis_info()
    assert [info.name for info in axis_info] == [
        "keys_packed",
        "keys_scales",
        "keys_biases",
        "values_packed",
        "values_scales",
        "values_biases",
        "index_keys",
        "index_position_ids",
    ]
    assert all(info.sliceable is True for info in axis_info)

    meta = handler.serialize_meta_state(cache)
    assert meta == ("4", "64", "4")

    extracted = handler.extract_state(cache)
    assert extracted["offset"] == 4
    assert extracted["meta_state"] == ("4", "64", "4")
    assert "is_full_state" not in extracted
    assert extracted["cache_type"] == "QSAQuantizedKVCache"
    assert len(extracted["states"]) == 8
    assert extracted["keys_packed"] is keys[0]
    assert extracted["values_packed"] is values[0]
    assert extracted["index_position_ids"].shape == (1, 1, 4)

    for state_input in (
        extracted,
        {k: v for k, v in extracted.items() if k != "states"},
    ):
        restored = handler.reconstruct_cache(state_input, meta_state=meta)
        assert restored is not None
        assert (restored.group_size, restored.bits) == (64, 4)
        r_keys, r_values, r_index_keys, r_positions = restored.state
        assert r_keys is not None and r_values is not None
        assert r_keys[0].shape == keys[0].shape
        assert r_values[0].shape == values[0].shape
        assert r_index_keys.shape == index_keys.shape
        assert r_positions.shape == (1, 4)

    empty_restored = handler.deserialize_state((None,) * 8, meta_state=("0", "64", "4"))
    assert empty_restored is not None
    assert empty_restored.state == (None, None, None, None)


@pytest.mark.parametrize(
    "bad_meta",
    [
        None,
        ("4", "64"),
        ("4", "0", "4"),
        ("4", "-64", "4"),
        ("4", "64", "3"),
    ],
)
def test_qwen4_quantized_single_deserialize_rejects_invalid_meta(bad_meta):
    handler = type_handlers.Qwen4QSAQuantizedKVCacheHandler()
    with pytest.raises(ValueError, match="QSAQuantizedKVCache"):
        handler.deserialize_state((None,) * 8, meta_state=bad_meta)


def test_qwen4_quantized_single_validates_packed_shapes():
    handler = type_handlers.Qwen4QSAQuantizedKVCacheHandler()
    keys, values = _quantized_kv_parts(
        batch=1, heads=2, seq_len=4, group_size=64, bits=4
    )
    index_keys = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
    position_ids = mx.arange(4, dtype=mx.int32).reshape(1, 4)
    meta = ("4", "64", "4")

    # Wrong tuple arity in keys
    bad_arity_cache = types.SimpleNamespace(
        state=(keys[:2], values, index_keys, position_ids),
        offset=4,
        group_size=64,
        bits=4,
    )
    with pytest.raises(ValueError, match="3-tuple"):
        handler.serialize_state(bad_arity_cache)

    # Wrong element count in deserialize_state
    with pytest.raises(ValueError, match="packed K/V parts"):
        handler.deserialize_state((*keys, *values), meta_state=meta)

    # Non-uint32 weights
    bad_dtype_keys = (keys[0].astype(mx.float32), keys[1], keys[2])
    with pytest.raises(ValueError, match="uint32"):
        handler.deserialize_state(
            (*bad_dtype_keys, *values, index_keys, _text(0, 4)),
            meta_state=meta,
        )

    # Mismatched scales/biases shape
    bad_biases = (keys[0], keys[1], mx.zeros((1, 2, 4, 2), dtype=mx.bfloat16))
    with pytest.raises(ValueError, match="scales/biases"):
        handler.deserialize_state(
            (*bad_biases, *values, index_keys, _text(0, 4)),
            meta_state=meta,
        )

    # Width disagrees with group_size/bits
    with pytest.raises(ValueError, match="tensor width disagrees"):
        handler.deserialize_state(
            (*keys, *values, index_keys, _text(0, 4)),
            meta_state=("4", "64", "8"),
        )


def test_qwen4_quantized_batch_extract_meta_and_reconstruct():
    keys, values = _quantized_kv_parts(
        batch=2, heads=2, seq_len=4, group_size=64, bits=4
    )
    offset = mx.array([4, 4], dtype=mx.int32)
    left_padding = mx.array([0, 1], dtype=mx.int32)
    index_keys = mx.zeros((2, 4, 8), dtype=mx.bfloat16)
    position_ids = mx.zeros((2, 4), dtype=mx.int32)
    cache = types.SimpleNamespace(
        state=((keys, values, offset, left_padding), index_keys, position_ids),
        kv_cache=types.SimpleNamespace(_idx=4),
        group_size=64,
        bits=4,
    )

    handler = type_handlers.Qwen4BatchQSAQuantizedKVCacheHandler()
    assert not hasattr(handler, "get_seq_len")
    assert handler.supports_block_slicing is False
    axis_info = handler.get_state_axis_info()
    assert [info.name for info in axis_info] == [
        "keys_packed",
        "keys_scales",
        "keys_biases",
        "values_packed",
        "values_scales",
        "values_biases",
        "offset",
        "left_padding",
        "index_keys",
        "index_position_ids",
    ]
    assert all(info.sliceable is False for info in axis_info)

    meta = handler.serialize_meta_state(cache)
    assert meta == ("4", "64", "4")

    extracted = handler.extract_state(cache)
    assert extracted["keys_packed"] is keys[0]
    assert extracted["values_packed"] is values[0]
    assert extracted["offset"] is offset
    assert extracted["left_padding"] is left_padding
    assert extracted["index_keys"] is index_keys
    assert extracted["index_position_ids"].shape == (2, 1, 4)
    assert extracted["is_full_state"] is True
    assert extracted["meta_state"] == ("4", "64", "4")
    assert extracted["cache_type"] == "BatchQSAQuantizedKVCache"

    for state_input in (
        extracted,
        {k: v for k, v in extracted.items() if k != "states"},
    ):
        restored = handler.reconstruct_cache(state_input, meta_state=meta)
        assert restored is not None
        assert (restored.group_size, restored.bits) == (64, 4)
        kv_state, r_index_keys, r_positions = restored.state
        assert kv_state[0][0].shape == keys[0].shape
        assert kv_state[1][0].shape == values[0].shape
        assert kv_state[2].tolist() == [4, 4]
        assert kv_state[3].tolist() == [0, 1]
        assert r_index_keys.shape == index_keys.shape
        assert r_positions.shape == (2, 4)


def test_qwen4_quantized_batch_serialize_validates_packed_kv_shapes():
    handler = type_handlers.Qwen4BatchQSAQuantizedKVCacheHandler()
    keys, values = _quantized_kv_parts(
        batch=2, heads=2, seq_len=4, group_size=64, bits=4
    )
    offset = mx.array([4, 4], dtype=mx.int32)
    left_padding = mx.array([0, 1], dtype=mx.int32)
    index_keys = mx.zeros((2, 4, 8), dtype=mx.bfloat16)
    position_ids = mx.zeros((2, 4), dtype=mx.int32)

    # Empty packed KV serializes cleanly
    empty_cache = types.SimpleNamespace(
        state=((None, None, offset, left_padding), None, None),
        kv_cache=types.SimpleNamespace(_idx=0),
        group_size=64,
        bits=4,
    )
    assert handler.serialize_state(empty_cache) == (
        None,
        None,
        None,
        None,
        None,
        None,
        offset,
        left_padding,
        None,
        None,
    )

    # Non-uint32 weights rejected in serialize_state
    bad_dtype_cache = types.SimpleNamespace(
        state=(
            (
                (keys[0].astype(mx.float32), keys[1], keys[2]),
                values,
                offset,
                left_padding,
            ),
            index_keys,
            position_ids,
        ),
        kv_cache=types.SimpleNamespace(_idx=4),
        group_size=64,
        bits=4,
    )
    with pytest.raises(ValueError, match="uint32"):
        handler.serialize_state(bad_dtype_cache)

    # Width mismatch with group_size/bits rejected in serialize_state
    bad_width_cache = types.SimpleNamespace(
        state=((keys, values, offset, left_padding), index_keys, position_ids),
        kv_cache=types.SimpleNamespace(_idx=4),
        group_size=64,
        bits=8,
    )
    with pytest.raises(ValueError, match="tensor width disagrees"):
        handler.serialize_state(bad_width_cache)


def test_qwen4_quantized_batch_deserialize_pads_short_tuples_and_validates():
    handler = type_handlers.Qwen4BatchQSAQuantizedKVCacheHandler()
    meta = ("0", "64", "4")

    # Empty and short all-None tuples pad safely with None instead of unpacking error
    for short_elements in ((), (None, None), (None,) * 6):
        restored = handler.deserialize_state(short_elements, meta_state=meta)
        assert restored is not None
        assert (restored.group_size, restored.bits) == (64, 4)
        kv_state, r_index_keys, r_positions = restored.state
        assert kv_state[0] is None
        assert kv_state[1] is None
        assert r_index_keys is None
        assert r_positions is None

    # Truncated non-empty packed KV raises a clear ValueError rather than unpack error
    keys, _ = _quantized_kv_parts(batch=2, heads=2, seq_len=4, group_size=64, bits=4)
    with pytest.raises(ValueError, match="tensor arrays"):
        handler.deserialize_state((keys[0],), meta_state=meta)

    # Invalid metadata raises ValueError
    with pytest.raises(ValueError, match="QSAQuantizedKVCache"):
        handler.deserialize_state((), meta_state=("0", "64"))


def test_card_572_fourteen_block_topology_reconstructs_exact_prefix():
    block_size = 2048
    segments = [_text(block, block_size) for block in range(14)]
    segments[9] = _mrope((90, 91, 92), block_size)

    result = _positions(*segments)

    assert result.shape == (1, 3, 28_672)
    # Text blocks on either side are duplicated into every MRoPE coordinate.
    expected_text_prefix = [block for block in range(9) for _ in range(block_size)]
    for channel in range(3):
        assert result[0, channel, : 9 * block_size].tolist() == expected_text_prefix
        assert result[0, channel, 10 * block_size : 11 * block_size].tolist() == (
            [10] * block_size
        )
    for channel, value in enumerate((90, 91, 92)):
        assert result[0, channel, 9 * block_size : 10 * block_size].tolist() == (
            [value] * block_size
        )
