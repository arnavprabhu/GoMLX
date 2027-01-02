from __future__ import annotations

import logging
import struct
from functools import cache, lru_cache
from typing import Any

import mlx.core as mx

from ._lazy import make_lazy_exports
from .patches._shared_metal import MPP_HEADER, get_or_compile_kernel, nax_available
from .utils.fatal import is_command_buffer_error

logger = logging.getLogger(__name__)

AFFINE4_SCHEME = "affine4"
AFFINE8_SCHEME = "affine8"

__all__ = [
    "AFFINE4_SCHEME",
    "AFFINE8_SCHEME",
    "Affine4Codec",
    "Affine8Codec",
    "Affine4KVCache",
    "Affine8KVCache",
    "BatchAffine4KVCache",
    "BatchAffine8KVCache",
]

_BITS = 4
_MIN_NATIVE_TOKENS = 256
# Query rows per threadgroup; a KV head with more rows runs as chunks in one launch.
# 16-row chunks were faster than 32 rows on M3 Ultra and M5 Max and 24 rows on M5 Pro.
# 16 rows at dim 512 use 23 KiB of the 32 KiB threadgroup memory.
_MAX_PADDED_ROWS = 16
_ROWS_SIMDGROUPS = 320
_ROWS_MAX_DIM = 128
_ROWS_MIN_TOTAL_ROWS = 2
# Longer query blocks keep the dequantized fused-SDPA route.
_MAX_NATIVE_QUERY_LENGTH = 39
_MAX_NATIVE_QUERY_LENGTH_SMALL_DIM = 48
# Bound each unfused float32 score matrix to 64 MiB, or one query row.
_MAX_SCORE_ELEMENTS = 16 * 1024 * 1024
_MAX_LAZY_UNPACKED_BYTES = 1024 * 1024
_KERNEL_CACHE: dict[str, object] = {}
_NATIVE_LAUNCHABLE = {}
_FUSED_QUANTIZE_LAUNCHABLE = {}
_DEQUANTIZE_LAUNCHABLE = {}


@cache
def _dequantize_rotated_kernel(bits: int = _BITS):
    if not mx.metal.is_available():
        return None
    values_per_word = 32 // bits
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    return mx.fast.metal_kernel(
        name=f"affine{bits}_dequantize_rotated",
        input_names=["packed", "scales"],
        output_names=["output"],
        ensure_row_contiguous=False,
        source=f"""
            uint index = thread_position_in_grid.x;
            uint size = Dim;
            for (int axis = 0; axis < Rank; ++axis) size *= scales_shape[axis];
            if (index >= size) return;
            uint row = index / Dim;
            uint dimension = index % Dim;
            long packed_offset = long(dimension / {values_per_word}) * long(packed_strides[Rank]);
            long scale_offset = 0;
            for (int axis = Rank - 1; axis >= 0; --axis) {{
                uint coordinate = row % scales_shape[axis];
                row /= scales_shape[axis];
                packed_offset += long(coordinate) * long(packed_strides[axis]);
                scale_offset += long(coordinate) * long(scales_strides[axis]);
            }}
            uint encoded = (packed[packed_offset] >> ({bits} * (dimension % {values_per_word}))) & {mask}u;
            int code = int(encoded ^ {sign}u) - {sign};
            output[index] = static_cast<Output>(float(code) * float(scales[scale_offset]));
        """,
    )


_FUSED_QUANTIZE_SOURCE = r"""
    constexpr int kBits = Bits;
    constexpr int kValuesPerWord = 32 / Bits;
    constexpr uint kCodeMask = (1u << Bits) - 1u;
    constexpr int kMinCode = -(1 << (Bits - 1));
    constexpr int kMaxCode = (1 << (Bits - 1)) - 1;
    uint d = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    uint is_value = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    float input_value = is_value
        ? static_cast<float>(values[row * Dim + d])
        : static_cast<float>(keys[row * Dim + d]);
    float sign = is_value ? value_signs[d] : key_signs[d];
    threadgroup float rotated[Dim];
    rotated[d] = sign * input_value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = 1; stride < Dim; stride *= 2) {
        int base = int(d) & ~stride;
        float low = rotated[base];
        float high = rotated[base | stride];
        float transformed = (int(d) & stride) ? low - high : low + high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rotated[d] = transformed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float value = rotated[d] * rsqrt(float(Dim));

    float sg_positive = simd_max(value);
    float sg_negative = simd_max(-value);
    threadgroup float extrema[2 * SimdGroups];
    if (lane == 0) {
        extrema[sg] = sg_positive;
        extrema[SimdGroups + sg] = sg_negative;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float positive = (sg == 0 && lane < SimdGroups) ? extrema[lane] : 0.0f;
    float negative =
        (sg == 0 && lane < SimdGroups) ? extrema[SimdGroups + lane] : 0.0f;
    positive = simd_max(positive);
    negative = simd_max(negative);
    if (sg == 0 && lane == 0)
        extrema[0] = max(positive / float(kMaxCode), negative / float(-kMinCode));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float quant_scale = extrema[0];
    if (d == 0) {
        if (is_value) value_scales[row] = quant_scale;
        else key_scales[row] = quant_scale;
    }
    float divisor = quant_scale;
    int code = divisor > 0.0f
        ? int(rint(clamp(value / divisor, float(kMinCode), float(kMaxCode))))
        : 0;
    threadgroup uint codes[Dim];
    codes[d] = uint(code) & kCodeMask;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < PackedWidth) {
        uint word = 0u;
        for (int i = 0; i < kValuesPerWord; ++i)
            word |= codes[d * kValuesPerWord + i] << (i * kBits);
        if (is_value) value_packed[row * PackedWidth + d] = word;
        else key_packed[row * PackedWidth + d] = word;
    }
"""


@cache
def _fused_quantize_kernel(dim: int, bits: int = _BITS):
    if (
        not mx.metal.is_available()
        or dim < 32
        or dim > 512
        or dim % 8
        or (dim & (dim - 1)) != 0
    ):
        return None
    return mx.fast.metal_kernel(
        name=f"affine{bits}_fused_kv_quantize_d{dim}",
        input_names=["keys", "values", "key_signs", "value_signs"],
        output_names=[
            "key_scales",
            "key_packed",
            "value_scales",
            "value_packed",
        ],
        source=_FUSED_QUANTIZE_SOURCE,
    )


_MPP_HEADER = MPP_HEADER + "using namespace metal;\n" + r"""
template <int Dim, int Repeats, int QueryLength, int ChunkRows, int Chunks,
          int PaddedRows, int Warps, int NumKvHeads, int Bits, int ValuesPerWord,
          typename Accumulator, bool HasMask, typename ScalePtr>
METAL_FUNC void affine_attention_impl(
    device uchar* keys,
    ScalePtr key_scales,
    device uchar* values,
    ScalePtr value_scales,
    device float* partials,
    device float* sums,
    device float* maxs,
    int tokens,
    int blocks,
    int valid_start,
    int valid_end,
    int key_token_stride,
    int value_token_stride,
    int key_scale_stride,
    int value_scale_stride,
    const device bool* mask,
    int mask_head_stride,
    int mask_query_stride,
    int mask_token_stride,
    int hidden,
    bool causal,
    float attention_scale,
    uint tid,
    uint sg,
    uint3 group,
    threadgroup half* q_tile,
    threadgroup float* scores,
    threadgroup half* probabilities,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup float* row_factor,
    threadgroup float* value_scale_max,
    threadgroup float* query_scales) {
    // A threadgroup scores ChunkRows consecutive rows of its KV head's
    // (repeat, position) rows; the last chunk may be partly padding.
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr int BK = 64;
    constexpr int OutDim = Dim / Warps;
    int row_base = (int(group.x) % Chunks) * ChunkRows;

    int bh = int(group.y) * NumKvHeads + int(group.x);
    int block = int(group.z);
    int ntiles = (tokens + BK - 1) / BK;
    int tiles_per_block = (ntiles + blocks - 1) / blocks;
    int tile_begin = block * tiles_per_block;
    int tile_end = min(ntiles, tile_begin + tiles_per_block);

    if (tile_begin >= tile_end) {
        for (int i = int(tid); i < ActiveRows * Dim; i += 32 * Warps) {
            int row = bh * ActiveRows + i / Dim;
            partials[(row * blocks + block) * Dim + i % Dim] = 0.0f;
        }
        for (int row = int(tid); row < ActiveRows; row += 32 * Warps) {
            int idx = (bh * ActiveRows + row) * blocks + block;
            sums[idx] = 0.0f;
            maxs[idx] = 0.0f;
        }
        return;
    }

    for (int row = int(tid); row < PaddedRows; row += 32 * Warps) {
        row_m[row] = -INFINITY;
        row_l[row] = 0.0f;
        row_factor[row] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using QTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using KVFormat = metal::conditional_t<Bits == 4, int4b_format, int8_t>;
    using KVStorage = metal::conditional_t<Bits == 4, uchar, int8_t>;
    using KVTensor = tensor<device KVFormat, dextents<int, 2>, tensor_inline>;
    using PTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    QTensor q_tensor(q_tile, dextents<int, 2>{Dim, PaddedRows});
    auto key_data = reinterpret_cast<device KVStorage*>(keys);
    auto value_data = reinterpret_cast<device KVStorage*>(values);
    KVTensor k_tensor(key_data, dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, key_token_stride * ValuesPerWord});
    KVTensor v_tensor(value_data, dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, value_token_stride * ValuesPerWord});
    PTensor p_tensor(probabilities, dextents<int, 2>{BK, PaddedRows});

    constexpr auto av_desc = matmul2d_descriptor(
        PaddedRows, OutDim, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<av_desc, execution_simdgroup> av_op;
    auto v_first = v_tensor.template slice<OutDim, BK>(
        int(sg) * OutDim, tile_begin * BK);
    auto output_tile = av_op.template get_destination_cooperative_tensor<
        decltype(p_tensor), decltype(v_first), Accumulator>();
    for (short i = 0; i < output_tile.get_capacity(); ++i)
        output_tile[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_scale = 0.0f;
    for (int t = tile_begin * BK + int(tid); t < min(tokens, tile_end * BK);
         t += 32 * Warps)
        local_scale = max(local_scale, float(value_scales[t * value_scale_stride]));
    local_scale = simd_max(local_scale);
    if (tid % 32 == 0) value_scale_max[sg] = local_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float block_scale = 0.0f;
    for (int w = 0; w < Warps; ++w)
        block_scale = max(block_scale, value_scale_max[w]);
    block_scale = block_scale > 0.0f ? block_scale : 1.0f;
    threadgroup float* tile_key_scales = value_scale_max + 8;
    threadgroup float* tile_value_scales = value_scale_max + 8 + BK;

    for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
        int token = tile_idx * BK;
        int tile_valid_start = max(token, valid_start);
        int tile_valid_end = min(min(token + BK, tokens), valid_end);
        if (tile_valid_start >= tile_valid_end)
            continue;
        // Stage the tile's scales once per token instead of once per element.
        for (int c = int(tid); c < BK; c += 32 * Warps) {
            int t = token + c;
            bool in_range = t < tokens;
            tile_key_scales[c] = in_range
                ? float(key_scales[t * key_scale_stride]) : 0.0f;
            tile_value_scales[c] = in_range
                ? float(value_scales[t * value_scale_stride]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Simdgroups score BK / QKWarps columns each; QKWarps is the largest of
        // Warps, 2, 1 that divides the tile (3 warps for dim 96 -> 2 score).
        constexpr int QKWarps = BK % Warps == 0 ? Warps : (Warps >= 2 ? 2 : 1);
        if (int(sg) < QKWarps) {
            constexpr int QKCols = BK / QKWarps;
            constexpr auto qk_desc = matmul2d_descriptor(
                PaddedRows, QKCols, Dim, false, true, false);
            matmul2d<qk_desc, execution_simdgroup> qk_op;
            auto q_slice = q_tensor.template slice<Dim, PaddedRows>(0, 0);
            auto k_slice = k_tensor.template slice<Dim, QKCols>(
                0, token + int(sg) * QKCols);
            auto score_tile = qk_op.template get_destination_cooperative_tensor<
                decltype(q_slice), decltype(k_slice), float>();
            qk_op.run(q_slice, k_slice, score_tile);
            for (short i = 0; i < score_tile.get_capacity(); ++i) {
                auto coord = score_tile.get_multidimensional_index(i);
                if (score_tile.is_valid_element(i)) {
                    int column = int(sg) * QKCols + coord[0];
                    int row = coord[1];
                    int absolute_token = token + column;
                    int global_row = row_base + row;
                    int position = global_row % QueryLength;
                    int row_valid_end = causal
                        ? valid_end - QueryLength + position + 1 : valid_end;
                    scores[row * BK + column] = row < ActiveRows &&
                            global_row < TotalRows &&
                            absolute_token >= tile_valid_start &&
                            absolute_token < tile_valid_end &&
                            absolute_token < row_valid_end &&
                            (!HasMask || mask[(global_row / QueryLength) * mask_head_stride +
                                 position * mask_query_stride +
                                 absolute_token * mask_token_stride]) &&
                            !((hidden >> clamp(valid_end - 1 - absolute_token, 0, 31)) & 1)
                        ? score_tile[i] * query_scales[row] * attention_scale *
                              tile_key_scales[column]
                        : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            // Online softmax with SoftmaxLanes threads per row (half a simdgroup); the
            // row max and sum are reduced with shuffles inside that half.
            constexpr int SoftmaxLanes = 16;
            constexpr int ColsPerLane = BK / SoftmaxLanes;
            constexpr int RowsPerPass = (32 * Warps) / SoftmaxLanes;
            static_assert(BK % SoftmaxLanes == 0, "tile width must split across lanes");
            int lane = int(tid) % SoftmaxLanes;
            int first_column = lane * ColsPerLane;
            for (int row = int(tid) / SoftmaxLanes; row < PaddedRows; row += RowsPerPass) {
                if (row >= ActiveRows) {
                    for (int c = 0; c < ColsPerLane; ++c)
                        probabilities[row * BK + first_column + c] = half(0.0f);
                    continue;
                }
                float tile_m = -INFINITY;
                for (int c = 0; c < ColsPerLane; ++c)
                    tile_m = max(tile_m, scores[row * BK + first_column + c]);
                for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                    tile_m = max(tile_m, simd_shuffle_xor(tile_m, offset));
                float old_m = row_m[row];
                if (isinf(tile_m)) {
                    for (int c = 0; c < ColsPerLane; ++c)
                        probabilities[row * BK + first_column + c] = half(0.0f);
                    if (lane == 0)
                        row_factor[row] = 1.0f;
                } else {
                    float new_m = max(old_m, tile_m);
                    float factor = isinf(old_m) ? 0.0f : fast::exp(old_m - new_m);
                    float part = 0.0f;
                    for (int c = 0; c < ColsPerLane; ++c) {
                        int column = first_column + c;
                        float score = scores[row * BK + column];
                        bool active = !isinf(score);
                        float weight = active ? fast::exp(score - new_m) : 0.0f;
                        part += weight;
                        probabilities[row * BK + column] = half(
                            weight * (active ? tile_value_scales[column] / block_scale : 0.0f));
                    }
                    for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                        part += simd_shuffle_xor(part, offset);
                    if (lane == 0) {
                        row_m[row] = new_m;
                        row_l[row] = row_l[row] * factor + part;
                        row_factor[row] = factor;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short i = 0; i < output_tile.get_capacity(); ++i) {
            auto coord = output_tile.get_multidimensional_index(i);
            if (output_tile.is_valid_element(i))
                output_tile[i] *= row_factor[coord[1]];
        }
        auto v_slice = v_tensor.template slice<OutDim, BK>(
            int(sg) * OutDim, token);
        av_op.run(p_tensor, v_slice, output_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < ActiveRows) {
        int idx = (bh * ActiveRows + int(tid)) * blocks + block;
        sums[idx] = row_l[tid];
        maxs[idx] = row_m[tid];
    }
    for (short i = 0; i < output_tile.get_capacity(); ++i) {
        auto coord = output_tile.get_multidimensional_index(i);
        if (output_tile.is_valid_element(i) && coord[1] < ActiveRows) {
            int row = bh * ActiveRows + coord[1];
            int dimension = int(sg) * OutDim + coord[0];
            partials[(row * blocks + block) * Dim + dimension] = output_tile[i] * block_scale;
        }
    }
}
"""


_MPP_ATTENTION_SOURCE = r"""
    uint tid = thread_index_in_threadgroup;
    uint3 group = threadgroup_position_in_grid;
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    threadgroup half q_tile[PaddedRows * Dim];
    threadgroup float scores[PaddedRows * 64];
    threadgroup half probabilities[PaddedRows * 64];
    threadgroup float row_m[PaddedRows];
    threadgroup float row_l[PaddedRows];
    threadgroup float row_factor[PaddedRows];
    // Per-warp scale maxima, then the tile's key and value scales.
    threadgroup float value_scale_max[8 + 2 * 64];
    threadgroup float query_scales[PaddedRows];

    int batch = int(group.y);
    int kv_head = int(group.x) / Chunks;
    int row_base = (int(group.x) % Chunks) * ChunkRows;
    if (int(tid) < PaddedRows) {
        int row = int(tid);
        float maximum = 0.0f;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            for (int d = 0; d < Dim; ++d)
                maximum = max(maximum, abs(float(queries[
                    batch * queries_strides[0] + head * queries_strides[1] +
                    position * queries_strides[2] + d])));
        }
        query_scales[row] = max(1.0f, maximum / 60000.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < PaddedRows * Dim; i += 32 * Warps) {
        int row = i / Dim;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            q_tile[i] = half(queries[
                batch * queries_strides[0] + head * queries_strides[1] +
                position * queries_strides[2] + i % Dim] / query_scales[row]);
        } else {
            q_tile[i] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tokens = int(params[0]);
    int blocks = int(params[1]);
    float attention_scale = as_type<float>(params[2]);
    int bank = int(banks[batch]);
    int key_word_offset = bank * int(keys_strides[0]) +
        kv_head * int(keys_strides[1]);
    int value_word_offset = bank * int(values_strides[0]) +
        kv_head * int(values_strides[1]);
    int key_scale_offset = bank * int(key_scales_strides[0]) +
        kv_head * int(key_scales_strides[1]);
    int value_scale_offset = bank * int(value_scales_strides[0]) +
        kv_head * int(value_scales_strides[1]);
    affine_attention_impl<
        Dim, Repeats, QueryLength, ChunkRows, Chunks, PaddedRows, Warps,
        NumKvHeads, Bits, ValuesPerWord, Accumulator, HasMask>(
        (device uchar*)(keys + key_word_offset),
        key_scales + key_scale_offset,
        (device uchar*)(values + value_word_offset),
        value_scales + value_scale_offset,
        partials,
        sums,
        maxs,
        tokens,
        blocks,
        int(valid_starts[batch]),
        int(valid_ends[batch]),
        int(keys_strides[2]),
        int(values_strides[2]),
        int(key_scales_strides[2]),
        int(value_scales_strides[2]),
        mask + batch * mask_strides[0] + kv_head * Repeats * mask_strides[1],
        int(mask_strides[1]),
        int(mask_strides[2]),
        int(mask_strides[3]),
        int(hidden[batch]),
        bool(params[3]),
        attention_scale,
        tid,
        simdgroup_index_in_threadgroup,
        group,
        q_tile,
        scores,
        probabilities,
        row_m,
        row_l,
        row_factor,
        value_scale_max,
        query_scales);
"""


_MPP_REDUCE_SOURCE = r"""
    uint dimension = thread_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.x;
    int blocks = int(params[1]);
    threadgroup float global_m;
    threadgroup float global_l;
    if (dimension == 0) {
        // A sink is one extra logit in the softmax denominator with no value.
        float maximum = HasSinks ? row_sinks[row] : -INFINITY;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                maximum = max(maximum, maxs[idx]);
        }
        float normalizer = HasSinks ? fast::exp(row_sinks[row] - maximum) : 0.0f;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                normalizer += sums[idx] * fast::exp(maxs[idx] - maximum);
        }
        global_m = maximum;
        global_l = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float value = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        int idx = int(row) * blocks + block;
        if (sums[idx] > 0.0f)
            value += partials[idx * Dim + int(dimension)] *
                fast::exp(maxs[idx] - global_m);
    }
    output[int(row) * Dim + int(dimension)] = global_l > 0.0f
        ? value / global_l : 0.0f;
"""


_MPP_ROWS_SOURCE = r"""
    // One simdgroup scores 16 of its KV head's (repeat, position) rows; scores and
    // value accumulators stay in its registers. On the tensor unit a lane owns rows
    // {fm, fm + 8} and columns fn..fn+3 of every 16 of a matmul2d destination.
    constexpr int BK = 64;
    constexpr int PD = Dim % 64 == 0 ? 64 : 32;
    constexpr int Slots = BK / 4;
    constexpr int OCap = PD / 2;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr float Masked = -3.0e38f;
    constexpr float Live = -1.0e38f;
    uint lane = thread_index_in_simdgroup;
    uint3 group = threadgroup_position_in_grid;
    int fm = int(((lane >> 2) & 4) | ((lane >> 1) & 3));
    int fn = int((((lane >> 2) & 2) | (lane & 1)) * 4);

    int batch = int(group.y);
    int bank = int(banks[batch]);
    int kv_head = int(group.x) / Chunks;
    int row_base = (int(group.x) % Chunks) * 16;
    int block = int(group.z);
    int tokens = int(params[0]);
    int blocks = int(params[1]);
    float attention_scale = as_type<float>(params[2]);
    bool causal = bool(params[3]);
    int valid_start = int(valid_starts[batch]);
    int valid_end = int(valid_ends[batch]);
    int ntiles = (tokens + BK - 1) / BK;
    int tiles_per_block = (ntiles + blocks - 1) / blocks;
    int tile_begin = block * tiles_per_block;
    int tile_end = min(ntiles, tile_begin + tiles_per_block);

    auto key_scale = key_scales + bank * int(key_scales_strides[0]) +
        kv_head * int(key_scales_strides[1]);
    auto value_scale = value_scales + bank * int(value_scales_strides[0]) +
        kv_head * int(value_scales_strides[1]);
    int key_scale_stride = int(key_scales_strides[2]);
    int value_scale_stride = int(value_scales_strides[2]);
    int mask_stride = int(mask_strides[3]);

    using KVFormat = metal::conditional_t<Bits == 4, int4b_format, int8_t>;
    using KVStorage = metal::conditional_t<Bits == 4, uchar, int8_t>;
    using KVTensor = tensor<device KVFormat, dextents<int, 2>, tensor_inline>;
    using RowTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    KVTensor k_tensor(
        reinterpret_cast<device KVStorage*>((device uchar*)(keys +
            bank * int(keys_strides[0]) + kv_head * int(keys_strides[1]))),
        dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, int(keys_strides[2]) * ValuesPerWord});
    KVTensor v_tensor(
        reinterpret_cast<device KVStorage*>((device uchar*)(values +
            bank * int(values_strides[0]) + kv_head * int(values_strides[1]))),
        dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, int(values_strides[2]) * ValuesPerWord});

    threadgroup half q_tile[16 * Dim];
    threadgroup half p_tile[16 * BK];
    threadgroup float query_scales[16];
    if (lane < 16) {
        int row = row_base + int(lane);
        float maximum = 0.0f;
        if (row < TotalRows) {
            int offset = batch * int(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * int(queries_strides[1]) +
                (row % QueryLength) * int(queries_strides[2]);
            for (int d = 0; d < Dim; ++d)
                maximum = max(maximum, abs(float(queries[offset + d])));
        }
        query_scales[lane] = max(1.0f, maximum / 60000.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(lane); i < 16 * Dim; i += 32) {
        int row = row_base + i / Dim;
        if (row < TotalRows) {
            int offset = batch * int(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * int(queries_strides[1]) +
                (row % QueryLength) * int(queries_strides[2]);
            q_tile[i] = half(float(queries[offset + i % Dim]) / query_scales[i / Dim]);
        } else {
            q_tile[i] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    RowTensor q_tensor(q_tile, dextents<int, 2>{Dim, 16});
    RowTensor p_tensor(p_tile, dextents<int, 2>{BK, 16});
    auto q_slice = q_tensor.template slice<Dim, 16>(0, 0);
    auto p_slice = p_tensor.template slice<BK, 16>(0, 0);

    float gain[2];
    int row_end[2];
    bool live[2];
    long mask_row[2];
    uint unread = uint(hidden[batch]);
    int unmasked_end = valid_end - 32 + int(clz(unread));
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        int row = row_base + fm + 8 * i;
        int position = row % QueryLength;
        live[i] = row < TotalRows;
        gain[i] = query_scales[fm + 8 * i] * attention_scale;
        row_end[i] = causal ? valid_end - QueryLength + position + 1 : valid_end;
        mask_row[i] = batch * long(mask_strides[0]) +
            (kv_head * Repeats + row / QueryLength) * long(mask_strides[1]) +
            position * long(mask_strides[2]);
        if (live[i])
            unmasked_end = min(unmasked_end, row_end[i]);
    }
    unmasked_end = HasMask ? 0 : simd_min(unmasked_end);

    constexpr auto qk_desc = matmul2d_descriptor(16, BK, Dim, false, true, false);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, PD, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto k_first = k_tensor.template slice<Dim, BK>(0, tile_begin * BK);
    auto v_first = v_tensor.template slice<PD, BK>(0, tile_begin * BK);
    using STile = decltype(qk_op.template get_destination_cooperative_tensor<
        decltype(q_slice), decltype(k_first), float>());
    using OTile = decltype(pv_op.template get_destination_cooperative_tensor<
        decltype(p_slice), decltype(v_first), float>());
    if (LaneLayout) {
        STile s_ct;
        OTile o_ct;
        #pragma clang loop unroll(full)
        for (short e = 0; e < BK / 2; ++e) {
            auto at = s_ct.get_multidimensional_index(e);
            partials[int(lane) * (BK / 2 + OCap) + e] = float(at[1] * BK + at[0]);
        }
        #pragma clang loop unroll(full)
        for (short e = 0; e < OCap; ++e) {
            auto at = o_ct.get_multidimensional_index(e);
            partials[int(lane) * (BK / 2 + OCap) + BK / 2 + e] =
                float(at[1] * BK + at[0]);
        }
        return;
    }
    float o[(Dim / PD) * OCap];
    #pragma clang loop unroll(full)
    for (short k = 0; k < (Dim / PD) * OCap; ++k) o[k] = 0.0f;

    // The partition's largest value scale keeps the FP16 probabilities <= 1.
    float block_scale = 0.0f;
    for (int t = tile_begin * BK + int(lane); t < min(tokens, tile_end * BK); t += 32)
        block_scale = max(block_scale, float(value_scale[t * value_scale_stride]));
    block_scale = simd_max(block_scale);
    block_scale = block_scale > 0.0f ? block_scale : 1.0f;

    float row_m[2] = {Masked, Masked};
    float row_l[2] = {0.0f, 0.0f};
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int token = tile * BK;
        if (token + BK <= valid_start || token >= valid_end)
            continue;

        STile s_ct;
        auto k_slice = k_tensor.template slice<Dim, BK>(0, token);
        qk_op.run(q_slice, k_slice, s_ct);
        float s[2][Slots];
        #pragma clang loop unroll(full)
        for (short e = 0; e < BK / 2; ++e) {
            auto at = s_ct.get_multidimensional_index(e);
            s[at[1] >> 3][(at[0] >> 4) * 4 + (at[0] & 3)] = s_ct[e];
        }

        float value_gain[Slots];
        float tile_m[2] = {Masked, Masked};
        if (token >= valid_start && token + BK <= unmasked_end) {
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                int t = token + (k / 4) * 16 + fn + k % 4;
                float ks = float(key_scale[t * key_scale_stride]);
                value_gain[k] = float(value_scale[t * value_scale_stride]) / block_scale;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    s[i][k] *= gain[i] * ks;
                    tile_m[i] = max(tile_m[i], s[i][k]);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                int t = token + (k / 4) * 16 + fn + k % 4;
                int stored = min(t, tokens - 1);
                float ks = float(key_scale[stored * key_scale_stride]);
                value_gain[k] =
                    float(value_scale[stored * value_scale_stride]) / block_scale;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    bool on = live[i] && t >= valid_start && t < row_end[i] &&
                        !((unread >> clamp(valid_end - 1 - t, 0, 31)) & 1);
                    if (HasMask)
                        on = on && mask[mask_row[i] + t * mask_stride];
                    s[i][k] = on ? s[i][k] * gain[i] * ks : Masked;
                    tile_m[i] = max(tile_m[i], s[i][k]);
                }
            }
        }

        // Online softmax; the four lanes of a row differ in lane bits 0 and 3.
        float factor[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            tile_m[i] = max(tile_m[i], simd_shuffle_xor(tile_m[i], ushort(1)));
            tile_m[i] = max(tile_m[i], simd_shuffle_xor(tile_m[i], ushort(8)));
            float new_m = max(row_m[i], tile_m[i]);
            factor[i] = row_m[i] > Live ? fast::exp(row_m[i] - new_m) : 0.0f;
            row_m[i] = new_m;
            float part = 0.0f;
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                float weight = s[i][k] > Live ? fast::exp(s[i][k] - new_m) : 0.0f;
                part += weight;
                p_tile[(fm + 8 * i) * BK + (k / 4) * 16 + fn + k % 4] =
                    half(weight * value_gain[k]);
            }
            part += simd_shuffle_xor(part, ushort(1));
            part += simd_shuffle_xor(part, ushort(8));
            row_l[i] = row_l[i] * factor[i] + part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short d = 0; d < Dim / PD; ++d) {
            OTile o_ct;
            #pragma clang loop unroll(full)
            for (short e = 0; e < OCap; ++e) {
                auto at = o_ct.get_multidimensional_index(e);
                o_ct[e] = o[d * OCap + e] * factor[at[1] >> 3];
            }
            auto v_slice = v_tensor.template slice<PD, BK>(PD * d, token);
            pv_op.run(p_slice, v_slice, o_ct);
            #pragma clang loop unroll(full)
            for (short e = 0; e < OCap; ++e) o[d * OCap + e] = o_ct[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int out_row = (int(group.y) * NumKvHeads + int(group.x)) * 16;
    OTile o_ct;
    #pragma clang loop unroll(full)
    for (short d = 0; d < Dim / PD; ++d) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < OCap; ++e) {
            auto at = o_ct.get_multidimensional_index(e);
            partials[((out_row + at[1]) * blocks + block) * Dim + PD * d + at[0]] =
                o[d * OCap + e] * block_scale;
        }
    }
    if (fn == 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            int idx = (out_row + fm + 8 * i) * blocks + block;
            sums[idx] = row_l[i];
            maxs[idx] = row_m[i];
        }
    }
"""


_SIMD_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;

inline uint4 load4(const device uint *p, int group, long stride) {
    p += 4 * group * stride;
    if (stride == 1)
        return uint4(*reinterpret_cast<const device packed_uint4*>(p));
    return uint4(p[0], p[stride], p[2 * stride], p[3 * stride]);
}
"""


@cache
def _simd_lanes_as_assumed() -> bool:
    try:
        probe: Any = mx.fast.metal_kernel(
            name="affine8_simd_matrix_layout",
            input_names=["tile"],
            output_names=["owned"],
            header="#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
            source="""
                simdgroup_float8x8 m;
                simdgroup_load(m, tile, 8);
                uint i = thread_index_in_simdgroup * 2;
                owned[i] = m.thread_elements()[0];
                owned[i + 1] = m.thread_elements()[1];
            """,
        )
        owned = probe(
            inputs=[mx.arange(64, dtype=mx.float32)],
            output_shapes=[(32, 2)],
            output_dtypes=[mx.float32],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
        )[0].tolist()
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        logger.debug("SIMD matrix probe failed", exc_info=True)
        return False
    for lane, pair in enumerate(owned):
        row = 4 * (lane >> 4) + ((lane >> 1) & 3)
        column = 4 * ((lane >> 3) & 1) + 2 * (lane & 1)
        start = 8 * row + column
        if pair != [start, start + 1]:
            return False
    return True


_SIMD_ATTENTION_SOURCE = r"""
    constexpr int D = 128;
    constexpr int TokFrags = 4;
    constexpr int SimdGroups = 2;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr int BT = 8 * TokFrags;
    constexpr float Masked = -3.0e38f;
    constexpr float Live = -1.0e38f;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint3 group = threadgroup_position_in_grid;
    // Apple's 8x8 simdgroup matrix layout: a lane owns (fm, fn) and (fm, fn + 1).
    const int fm = int(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
    const int fn = int(((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
    const int batch = int(group.y);
    const int bank = int(banks[batch]);
    const int kv_head = int(group.x) / Chunks;
    const int row_base = (int(group.x) % Chunks) * 16;
    const int block = int(group.z);
    const int tokens = int(params[0]);
    const int blocks = int(params[1]) / SimdGroups;
    // Scores use log2 units. The partial maxima return to natural units.
    const float qgain = as_type<float>(params[2]) * 1.4426950408889634f;
    const bool causal = bool(params[3]);
    const int valid_start = int(valid_starts[batch]);
    const int valid_end = int(valid_ends[batch]);

    threadgroup float qp[16 * 8 * 16];
    for (int i = int(sg * 32u + lane); i < 2048; i += 32 * SimdGroups) {
        int f = i >> 7;
        int k = (i >> 4) & 7;
        int n = i & 15;
        int row = row_base + n;
        float value = 0.0f;
        if (row < TotalRows) {
            int dim = 64 * (f >> 3) + 16 * (k >> 1) + 2 * (f & 7) + (k & 1);
            value = float(queries[
                batch * long(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * long(queries_strides[1]) +
                (row % QueryLength) * long(queries_strides[2]) +
                dim * long(queries_strides[3])]) * qgain;
        }
        qp[i] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row_end[2][2];
    bool live[2][2];
    long mask_row[2][2];
    const uint unread = uint(hidden[batch]);
    // RowLayout.seen clamps every distance past 31 to bit 31.
    int unmasked_end = (unread >> 31) ? 0 : valid_end - 32 + int(clz(unread));
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 2; ++e) {
            int row = row_base + 8 * j + fn + e;
            int position = row % QueryLength;
            live[j][e] = row < TotalRows;
            row_end[j][e] = causal ? valid_end - QueryLength + position + 1 : valid_end;
            mask_row[j][e] = batch * long(mask_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * long(mask_strides[1]) +
                position * long(mask_strides[2]);
            if (live[j][e])
                unmasked_end = min(unmasked_end, row_end[j][e]);
        }
    }
    // Tiles inside [valid_start, unmasked_end) skip the per-element tests.
    unmasked_end = HasMask ? 0 : simd_min(unmasked_end);

    const device uint* kbase = keys + bank * long(keys_strides[0]) +
        kv_head * long(keys_strides[1]);
    const device uint* vbase = values + bank * long(values_strides[0]) +
        kv_head * long(values_strides[1]);
    const long kstride = long(keys_strides[2]);
    const long vstride = long(values_strides[2]);
    auto kscale = key_scales + bank * long(key_scales_strides[0]) +
        kv_head * long(key_scales_strides[1]);
    auto vscale = value_scales + bank * long(value_scales_strides[0]) +
        kv_head * long(value_scales_strides[1]);
    const long kss = long(key_scales_strides[2]);
    const long vss = long(value_scales_strides[2]);
    const long mask_stride = long(mask_strides[3]);

    simdgroup_float8x8 o[16][2];
    #pragma clang loop unroll(full)
    for (short g = 0; g < 16; ++g) {
        o[g][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o[g][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m[2][2] = {{Masked, Masked}, {Masked, Masked}};
    float l[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    const int ntiles = (tokens + BT - 1) / BT;
    const int tiles_per_block = (ntiles + blocks - 1) / blocks;
    const int tile_begin = block * tiles_per_block;
    const int tile_end = min(ntiles, tile_begin + tiles_per_block);
    for (int tile = tile_begin + int(sg); tile < tile_end; tile += SimdGroups) {
        const int t0 = tile * BT;
        if (t0 + BT <= valid_start || t0 >= valid_end)
            continue;
        const bool full = t0 >= valid_start && t0 + BT <= unmasked_end;

        uint4 kw[TokFrags][2];
        float ks[TokFrags];
        float vs[TokFrags];
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int t = min(t0 + 8 * tf + fm, tokens - 1);
            auto kr = kbase + long(t) * kstride;
            kw[tf][0] = load4(kr, fn >> 1, keys_strides[3]);
            kw[tf][1] = load4(kr, (fn >> 1) + 4, keys_strides[3]);
            ks[tf] = float(kscale[long(t) * kss]);
            vs[tf] = float(vscale[long(t) * vss]);
        }

        simdgroup_float8x8 s[TokFrags][2];
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            s[tf][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s[tf][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (short f = 0; f < 16; ++f) {
            simdgroup_float8x8 qb0, qb1;
            simdgroup_load(qb0, qp + f * 128, 16);
            simdgroup_load(qb1, qp + f * 128 + 8, 16);
            #pragma clang loop unroll(full)
            for (short tf = 0; tf < TokFrags; ++tf) {
                char4 c = as_type<char4>(kw[tf][f >> 3][(f & 7) >> 1]);
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(c[(f & 1) * 2]);
                a.thread_elements()[1] = float(c[(f & 1) * 2 + 1]);
                simdgroup_multiply_accumulate(s[tf][0], a, qb0, s[tf][0]);
                simdgroup_multiply_accumulate(s[tf][1], a, qb1, s[tf][1]);
            }
        }

        float tile_m[2][2] = {{Masked, Masked}, {Masked, Masked}};
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int t = t0 + 8 * tf + fm;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 2; ++e) {
                    float x = s[tf][j].thread_elements()[e] * ks[tf];
                    if (!full) {
                        bool on = live[j][e] && t >= valid_start &&
                            t < row_end[j][e] && t < tokens &&
                            !((unread >> clamp(valid_end - 1 - t, 0, 31)) & 1u);
                        if (HasMask)
                            on = on && mask[mask_row[j][e] +
                                long(min(t, tokens - 1)) * mask_stride];
                        x = on ? x : Masked;
                    }
                    s[tf][j].thread_elements()[e] = x;
                    tile_m[j][e] = max(tile_m[j][e], x);
                }
            }
        }
        float factor[2][2];
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                float x = tile_m[j][e];
                x = max(x, simd_shuffle_xor(x, ushort(2)));
                x = max(x, simd_shuffle_xor(x, ushort(4)));
                x = max(x, simd_shuffle_xor(x, ushort(16)));
                float new_m = max(m[j][e], x);
                factor[j][e] = m[j][e] > Live ? fast::exp2(m[j][e] - new_m) : 0.0f;
                m[j][e] = new_m;
                l[j][e] *= factor[j][e];
            }
        }
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 2; ++e) {
                    float x = s[tf][j].thread_elements()[e];
                    float p = x > Live ? fast::exp2(x - m[j][e]) : 0.0f;
                    l[j][e] += p;
                    s[tf][j].thread_elements()[e] = p * vs[tf];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (short g = 0; g < 16; ++g) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                o[g][j].thread_elements()[0] *= factor[j][0];
                o[g][j].thread_elements()[1] *= factor[j][1];
            }
        }

        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int ta = min(t0 + 8 * tf + fn, tokens - 1);
            int tb = min(t0 + 8 * tf + fn + 1, tokens - 1);
            uint4 va = load4(vbase + long(ta) * vstride, fm, values_strides[3]);
            uint4 vb = load4(vbase + long(tb) * vstride, fm, values_strides[3]);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
                char4 ca = as_type<char4>(va[g >> 2]);
                char4 cb = as_type<char4>(vb[g >> 2]);
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(ca[g & 3]);
                a.thread_elements()[1] = float(cb[g & 3]);
                simdgroup_multiply_accumulate(o[g][0], a, s[tf][0], o[g][0]);
                simdgroup_multiply_accumulate(o[g][1], a, s[tf][1], o[g][1]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 2; ++e) {
            float x = l[j][e];
            x += simd_shuffle_xor(x, ushort(2));
            x += simd_shuffle_xor(x, ushort(4));
            x += simd_shuffle_xor(x, ushort(16));
            l[j][e] = x;
        }
    }
    const int total_blocks = blocks * SimdGroups;
    const int out_block = block * SimdGroups + int(sg);
    const long out_row = long(batch * NumKvHeads * Chunks + int(group.x)) * 16;
    #pragma clang loop unroll(full)
    for (short g = 0; g < 16; ++g) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                long row = out_row + 8 * j + fn + e;
                partials[(row * total_blocks + out_block) * D + 16 * fm + g] =
                    o[g][j].thread_elements()[e];
            }
        }
    }
    if ((lane & 22u) == 0u) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                long idx = (out_row + 8 * j + fn + e) * total_blocks + out_block;
                sums[idx] = l[j][e];
                maxs[idx] = m[j][e] * 0.6931471805599453f;
            }
        }
    }
"""


def _mpp_attention_kernel(
    dim: int,
    repeats: int,
    query_length: int,
    chunk_rows: int,
    chunks: int,
    padded_rows: int,
    warps: int,
    kv_heads: int,
    bits: int = _BITS,
    rows: bool = False,
    *,
    simd: bool = False,
):
    variant = "simd" if simd else "rows" if rows else "mpp"
    source = _MPP_ROWS_SOURCE if rows else _MPP_ATTENTION_SOURCE
    input_names = [
        "queries",
        "keys",
        "key_scales",
        "values",
        "value_scales",
        "valid_starts",
        "valid_ends",
        "mask",
        "params",
    ]
    if simd:
        input_names = [
            "queries",
            "keys",
            "key_scales",
            "values",
            "value_scales",
            "valid_starts",
            "valid_ends",
            "banks",
            "hidden",
            "mask",
            "params",
        ]
    return get_or_compile_kernel(
        _KERNEL_CACHE,
        name=(
            f"affine{bits}_{variant}_d{dim}_r{repeats}_"
            f"l{query_length}_c{chunk_rows}x{chunks}_m{padded_rows}_w{warps}_"
            f"h{kv_heads}"
        ),
        input_names=input_names,
        output_names=["partials", "sums", "maxs"],
        header=_SIMD_HEADER if simd else _MPP_HEADER,
        source=_SIMD_ATTENTION_SOURCE if simd else source,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


def _mpp_reduce_kernel(dim: int):
    return get_or_compile_kernel(
        _KERNEL_CACHE,
        name=f"affine_mpp_reduce_d{dim}",
        input_names=["partials", "sums", "maxs", "row_sinks", "params"],
        output_names=["output"],
        header="using namespace metal;\n",
        source=_MPP_REDUCE_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


def _rows_lane_ownership(lane: int, dim: int) -> tuple[int, int, list[int]]:
    """Return (fm, fn, owned_indices) for a SIMD lane in ``_MPP_ROWS_SOURCE``."""
    fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
    fn = (((lane >> 2) & 2) | (lane & 1)) * 4
    columns = 64 if dim % 64 == 0 else 32
    owned = [
        row * 64 + block + fn + column
        for width in (64, columns)
        for row in (fm, fm + 8)
        for block in range(0, width, 16)
        for column in range(4)
    ]
    return fm, fn, owned


def _use_rows_kernel(dim: int, total_rows: int, query_length: int, tokens: int) -> bool:
    """Static NAX + shape gate for ``_MPP_ROWS_SOURCE`` (zero GPU timing syncs)."""
    return bool(
        nax_available()
        and dim <= _ROWS_MAX_DIM
        and dim % 32 == 0
        and tokens >= _MIN_NATIVE_TOKENS
        and 1 <= query_length <= _MAX_NATIVE_QUERY_LENGTH_SMALL_DIM
        and total_rows >= _ROWS_MIN_TOTAL_ROWS
    )


def _float_bits(value: float) -> int:
    return struct.unpack("I", struct.pack("f", value))[0]


@lru_cache(maxsize=1)
def _tensor_ops_available() -> bool:
    # Systems without Metal TensorOps fail the first launch and use the portable path.
    return bool(mx.metal.is_available())


def _padded_rows(active_rows: int) -> int:
    return max(8, ((active_rows + 7) // 8) * 8)


def _attention_blocks(tokens: int, kv_heads: int, dim: int) -> int:
    token_tiles = (tokens + 63) // 64
    target_groups = 256 if dim <= 64 else 168
    return min(token_tiles, max(1, (target_groups + kv_heads - 1) // kv_heads))


def _attention_warps(dim: int) -> int:
    if dim <= 64:
        return 1
    if dim == 96:
        return 3
    return 4


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Affine4Codec": ("._affine4_impl", "Affine4Codec"),
    "Affine8Codec": ("._affine4_impl", "Affine8Codec"),
    "Affine4KVCache": ("._affine4_impl", "Affine4KVCache"),
    "Affine8KVCache": ("._affine4_impl", "Affine8KVCache"),
    "BatchAffine4KVCache": ("._affine4_impl", "BatchAffine4KVCache"),
    "BatchAffine8KVCache": ("._affine4_impl", "BatchAffine8KVCache"),
    "_native_attention": ("._affine4_impl", "_native_attention"),
}


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY_EXPORTS, package=__package__, extra_dir=__all__
)
