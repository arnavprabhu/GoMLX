#pragma once

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "attn_params.h"
#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/utils.h"

namespace omlx::attention {

inline int64_t bcast_stride(const mlx::core::array& a, int axis) {
  return a.shape(axis) == 1 ? 0 : a.strides(axis);
}

inline bool last_dim_contiguous(const mlx::core::array& arr) {
  return arr.strides(-1) == 1;
}

inline void allocate_contiguous_4d_output(mlx::core::array& o) {
  int64_t str_oD = 1;
  int64_t str_oL = o.shape(3);
  int64_t str_oH = o.shape(2) * str_oL;
  int64_t str_oB = o.shape(1) * str_oH;
  size_t data_size = o.shape(0) * str_oB;
  mlx::core::array::Flags flags{
      /* bool contiguous = */ 1,
      /* bool row_contiguous = */ 1,
      /* bool col_contiguous = */ 0,
  };
  o.set_data(
      mlx::core::allocator::malloc(o.nbytes()),
      data_size,
      {str_oB, str_oH, str_oL, str_oD},
      flags);
}

inline bool deepseek_v4_sparse_ranks_valid(
    const mlx::core::array& q,
    const mlx::core::array& local_kv,
    const mlx::core::array& pooled,
    const mlx::core::array& topk_indices,
    const mlx::core::array& sinks) {
  return q.ndim() == 4 && local_kv.ndim() == 4 && pooled.ndim() == 3 &&
      topk_indices.ndim() == 4 && sinks.ndim() == 1;
}

inline bool deepseek_v4_sparse_shapes_valid(
    const mlx::core::array& q,
    const mlx::core::array& local_kv,
    const mlx::core::array& pooled,
    const mlx::core::array& topk_indices,
    const mlx::core::array& sinks,
    int expected_local_dim,
    int expected_pooled_dim) {
  return q.shape(0) == local_kv.shape(0) && q.shape(0) == pooled.shape(0) &&
      q.shape(0) == topk_indices.shape(0) && q.shape(1) == 64 &&
      q.shape(3) == 512 && local_kv.shape(1) == 1 &&
      local_kv.shape(3) == expected_local_dim &&
      pooled.shape(2) == expected_pooled_dim && topk_indices.shape(1) == 1 &&
      topk_indices.shape(2) == q.shape(2) && sinks.shape(0) == q.shape(1);
}

inline bool deepseek_v4_sparse_common_unsupported(
    const mlx::core::array& q,
    const mlx::core::array& local_kv,
    const mlx::core::array& pooled,
    const mlx::core::array& topk_indices,
    const mlx::core::array& sinks,
    int expected_local_dim,
    int expected_pooled_dim,
    bool require_nonempty_pooled_topk,
    int q_offset,
    int compress_ratio,
    int local_window,
    mlx::core::Stream s) {
  if (s.device == mlx::core::Device::cpu) {
    return true;
  }
  if (!deepseek_v4_sparse_ranks_valid(q, local_kv, pooled, topk_indices, sinks)) {
    return true;
  }
  if (!last_dim_contiguous(q) || !last_dim_contiguous(local_kv) ||
      !last_dim_contiguous(pooled) || !last_dim_contiguous(topk_indices) ||
      !last_dim_contiguous(sinks)) {
    return true;
  }
  if (!deepseek_v4_sparse_shapes_valid(
          q,
          local_kv,
          pooled,
          topk_indices,
          sinks,
          expected_local_dim,
          expected_pooled_dim)) {
    return true;
  }
  if (q.shape(2) <= 1 || local_kv.shape(2) < q.shape(2) ||
      topk_indices.dtype() != mlx::core::uint32) {
    return true;
  }
  if (require_nonempty_pooled_topk &&
      (pooled.shape(1) <= 0 || topk_indices.shape(3) <= 0)) {
    return true;
  }
  if (q_offset < 0 || compress_ratio <= 0 || local_window <= 0) {
    return true;
  }
  return false;
}

inline void validate_deepseek_v4_sparse_inputs(
    std::string_view op_name,
    const mlx::core::array& q,
    const mlx::core::array& local_kv,
    const mlx::core::array& pooled,
    const mlx::core::array& topk_indices,
    const mlx::core::array& sinks,
    int expected_local_dim,
    int expected_pooled_dim) {
  if (!deepseek_v4_sparse_ranks_valid(q, local_kv, pooled, topk_indices, sinks)) {
    std::ostringstream msg;
    msg << "[" << op_name << "] incompatible ranks: " << q.shape() << ", "
        << local_kv.shape() << ", " << pooled.shape() << ", "
        << topk_indices.shape() << ", " << sinks.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!deepseek_v4_sparse_shapes_valid(
          q,
          local_kv,
          pooled,
          topk_indices,
          sinks,
          expected_local_dim,
          expected_pooled_dim)) {
    std::ostringstream msg;
    msg << "[" << op_name << "] incompatible shapes: " << q.shape() << ", "
        << local_kv.shape() << ", " << pooled.shape() << ", "
        << topk_indices.shape() << ", " << sinks.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (topk_indices.dtype() != mlx::core::uint32) {
    std::ostringstream msg;
    msg << "[" << op_name << "] topk_indices must be uint32, got "
        << topk_indices.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
}

inline mlx::steel::DeepseekV4SparseAttentionParams
make_deepseek_v4_sparse_attention_params(
    const mlx::core::array& q,
    const mlx::core::array& local_kv,
    const mlx::core::array& pooled,
    const mlx::core::array& topk,
    const mlx::core::array& o,
    float scale,
    int q_offset,
    int compress_ratio,
    int local_window) {
  return mlx::steel::DeepseekV4SparseAttentionParams{
      /* int B = */ q.shape(0),
      /* int H = */ q.shape(1),
      /* int qL = */ q.shape(2),
      /* int localL = */ local_kv.shape(2),
      /* int pooledL = */ pooled.shape(1),
      /* int topk = */ topk.shape(3),
      /* int local_window = */ local_window,
      /* int compress_ratio = */ compress_ratio,
      /* int q_offset = */ q_offset,

      /* float scale = */ scale,

      /* int64_t Q_strides[3] = */ {
          q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t Local_strides[3] = */ {
          local_kv.strides(0),
          bcast_stride(local_kv, 1),
          local_kv.strides(2)},
      /* int64_t Pooled_strides[2] = */ {
          pooled.strides(0), pooled.strides(1)},
      /* int64_t Topk_strides[3] = */ {
          topk.strides(0), bcast_stride(topk, 1), topk.strides(2)},
      /* int64_t O_strides[3] = */ {
          o.strides(0), o.strides(1), o.strides(2)}};
}

template <typename ComputeEncoder, typename PipelineState>
inline void dispatch_deepseek_v4_sparse_attention(
    ComputeEncoder& compute_encoder,
    PipelineState kernel,
    const mlx::core::array& q,
    const mlx::core::array& local_input,
    const mlx::core::array& pooled_input,
    const mlx::core::array& topk,
    const mlx::core::array& sinks,
    mlx::core::array& o,
    const mlx::steel::DeepseekV4SparseAttentionParams& params,
    int wm) {
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(local_input, 1);
  compute_encoder.set_input_array(pooled_input, 2);
  compute_encoder.set_input_array(topk, 3);
  compute_encoder.set_input_array(sinks, 4);
  compute_encoder.set_output_array(o, 5);
  compute_encoder.set_bytes(params, 6);

  MTL::Size grid_dims = MTL::Size(params.qL, params.B, 1);
  MTL::Size group_dims = MTL::Size(32, wm, 1);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

} // namespace omlx::attention
