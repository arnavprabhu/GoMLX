#include "packed_sparse_attention.h"
#include "omlx/binary_dir.h"
#include "sparse_attention_common.h"

#include <algorithm>
#include <dlfcn.h>
#include <filesystem>
#include <sstream>

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "attn_params.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace omlx::attention {

namespace {

using namespace mlx::core;
using namespace mlx::steel;

class PackedSparseAttentionPrimitive : public Primitive {
 public:
  PackedSparseAttentionPrimitive(
      Stream stream,
      float scale,
      int q_offset,
      int compress_ratio,
      int local_window)
      : Primitive(stream),
        scale_(scale),
        q_offset_(q_offset),
        compress_ratio_(compress_ratio),
        local_window_(local_window) {}

  static bool unsupported(
      const array& q,
      const array& local_kv,
      const array& pooled,
      const array& topk_indices,
      const array& sinks,
      int q_offset,
      int compress_ratio,
      int local_window,
      Stream s) {
    if (local_kv.dtype() != uint8 || pooled.dtype() != uint8 ||
        sinks.dtype() != float32) {
      return true;
    }
    if (q.dtype() != bfloat16) {
      return true;
    }
    return deepseek_v4_sparse_common_unsupported(
        q,
        local_kv,
        pooled,
        topk_indices,
        sinks,
        /* expected_local_dim = */ 528,
        /* expected_pooled_dim = */ 288,
        /* require_nonempty_pooled_topk = */ false,
        q_offset,
        compress_ratio,
        local_window,
        s);
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "PackedSparseAttentionPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);

    const auto& q = inputs[0];
    const auto& local_kv = inputs[1];
    const auto& pooled = inputs[2];
    const auto& topk = inputs[3];
    const auto& sinks = inputs[4];
    auto& o = outputs[0];

    constexpr int bk = 64;
    constexpr int dc = 32;
    constexpr int h = 64;
    constexpr int dim = 512;
    constexpr int wm = 8;

    const int B = q.shape(0);
    const int qL = q.shape(2);
    const int localL = local_kv.shape(2);
    const int pooledL = pooled.shape(1);

    allocate_contiguous_4d_output(o);

    std::string base_name;
    concatenate(
        base_name,
        "deepseek_v41_packed_attention_",
        type_to_name(q),
        "_bk",
        bk,
        "_dc",
        dc,
        "_h",
        h,
        "_d",
        dim,
        "_wm",
        wm);

    // Prefill reads Q fragments directly into registers; short verification
    // blocks keep the staged kernel.
    if (qL > 8) {
      base_name += "_directq";
    }

    // Long prefill chunks decode each KV row once into temporary BF16 rows.
    // The scratch budget grows with the chunk (80 KiB per query, 80-512 MiB);
    // longer contexts keep reading packed rows.
    const size_t unpack_bytes =
        size_t(B) * (localL + std::max(pooledL, 1)) * dim * sizeof(uint16_t);
    const size_t unpack_budget = std::min(
        size_t(512 * 1024 * 1024),
        std::max(size_t(80 * 1024 * 1024), size_t(qL) * 80 * 1024));
    const bool unpack_kv = qL >= 256 && unpack_bytes <= unpack_budget;
    if (unpack_kv) {
      base_name += "_unpacked";
    }

    auto lib = d.get_library("omlx_attention_kernels", binary_dir());
    auto& compute_encoder = metal::get_command_encoder(s);
    auto kernel = d.get_kernel(base_name, lib);

    auto params = make_deepseek_v4_sparse_attention_params(
        q,
        local_kv,
        pooled,
        topk,
        o,
        scale_,
        q_offset_,
        compress_ratio_,
        local_window_);

    auto local_input = local_kv;
    auto pooled_input = pooled;
    if (unpack_kv) {
      local_input = array(Shape{B, localL, dim}, bfloat16, nullptr, {});
      pooled_input =
          array(Shape{B, std::max(pooledL, 1), dim}, bfloat16, nullptr, {});
      local_input.set_data(allocator::malloc(local_input.nbytes()));
      pooled_input.set_data(allocator::malloc(pooled_input.nbytes()));
      compute_encoder.add_temporary(local_input);
      compute_encoder.add_temporary(pooled_input);
      auto unpack_kernel = d.get_kernel("deepseek_v41_prefill_unpack_kv", lib);
      compute_encoder.set_compute_pipeline_state(unpack_kernel);
      compute_encoder.set_input_array(local_kv, 0);
      compute_encoder.set_input_array(pooled, 1);
      compute_encoder.set_output_array(local_input, 2);
      compute_encoder.set_output_array(pooled_input, 3);
      compute_encoder.set_bytes(params, 4);
      compute_encoder.dispatch_threads(
          MTL::Size(size_t(B) * (localL + pooledL) * dim, 1, 1),
          MTL::Size(256, 1, 1));
      // Attention receives byte pointers and strides, with the original shape
      // and masking metadata; only the row representation has changed.
      params.Local_strides[0] = int64_t(localL) * dim * sizeof(uint16_t);
      params.Local_strides[2] = dim * sizeof(uint16_t);
      params.Pooled_strides[0] = int64_t(pooledL) * dim * sizeof(uint16_t);
      params.Pooled_strides[1] = dim * sizeof(uint16_t);
    }
    dispatch_deepseek_v4_sparse_attention(
        compute_encoder,
        kernel,
        q,
        local_input,
        pooled_input,
        topk,
        sinks,
        o,
        params,
        wm);
  }

  DEFINE_NAME(OMLXPackedSparseAttention)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const PackedSparseAttentionPrimitive&>(other);
    return scale_ == rhs.scale_ && q_offset_ == rhs.q_offset_ &&
        compress_ratio_ == rhs.compress_ratio_ &&
        local_window_ == rhs.local_window_;
  }
  auto state() const {
    return std::make_tuple(
        nullptr, scale_, q_offset_, compress_ratio_, local_window_);
  }

 private:
  float scale_;
  int q_offset_;
  int compress_ratio_;
  int local_window_;
};

} // namespace

array packed_sparse_attention(
    const array& q,
    const array& local_kv,
    const array& pooled,
    const array& topk_indices,
    const array& sinks,
    float scale,
    int q_offset,
    int compress_ratio,
    int local_window,
    StreamOrDevice s) {
  validate_deepseek_v4_sparse_inputs(
      "attention.packed_sparse_attention",
      q,
      local_kv,
      pooled,
      topk_indices,
      sinks,
      /* expected_local_dim = */ 528,
      /* expected_pooled_dim = */ 288);

  auto final_type = q.dtype();
  if (final_type != bfloat16) {
    std::ostringstream msg;
    msg << "[attention.packed_sparse_attention] expected "
        << "bf16 queries, got " << final_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto stream = to_stream(s);
  auto q_cast = astype(q, final_type, stream);
  auto local_cast = local_kv;
  auto pooled_cast = pooled;
  auto sinks_cast = astype(sinks, float32, stream);

  if (PackedSparseAttentionPrimitive::unsupported(
          q_cast,
          local_cast,
          pooled_cast,
          topk_indices,
          sinks_cast,
          q_offset,
          compress_ratio,
          local_window,
          stream)) {
    throw std::invalid_argument(
        "[attention.packed_sparse_attention] unsupported DeepSeek V4.1 packed attention shape.");
  }

  Shape out_shape{q_cast.shape(0), q_cast.shape(1), q_cast.shape(2), q_cast.shape(3)};
  std::vector<array> inputs = {
      q_cast, local_cast, pooled_cast, topk_indices, sinks_cast};
  return array(
      std::move(out_shape),
      final_type,
      std::make_shared<PackedSparseAttentionPrimitive>(
          stream, scale, q_offset, compress_ratio, local_window),
      std::move(inputs));
}

} // namespace omlx::attention
