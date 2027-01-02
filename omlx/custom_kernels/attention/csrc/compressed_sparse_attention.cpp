#include "compressed_sparse_attention.h"
#include "omlx/binary_dir.h"
#include "sparse_attention_common.h"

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

class CompressedSparseAttentionPrimitive : public Primitive {
 public:
  CompressedSparseAttentionPrimitive(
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
    if (q.dtype() != local_kv.dtype() || q.dtype() != pooled.dtype() ||
        q.dtype() != sinks.dtype()) {
      return true;
    }
    if (q.dtype() != float16 && q.dtype() != bfloat16) {
      return true;
    }
    return deepseek_v4_sparse_common_unsupported(
        q,
        local_kv,
        pooled,
        topk_indices,
        sinks,
        /* expected_local_dim = */ 512,
        /* expected_pooled_dim = */ 512,
        /* require_nonempty_pooled_topk = */ true,
        q_offset,
        compress_ratio,
        local_window,
        s);
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "CompressedSparseAttentionPrimitive has no CPU path.");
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

    constexpr int bk = 256;
    constexpr int dc = 32;
    constexpr int h = 64;
    constexpr int dim = 512;
    constexpr int wm = 8;

    allocate_contiguous_4d_output(o);

    std::string base_name;
    concatenate(
        base_name,
        "deepseek_v4_sparse_attention_",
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

    dispatch_deepseek_v4_sparse_attention(
        compute_encoder, kernel, q, local_kv, pooled, topk, sinks, o, params, wm);
  }

  DEFINE_NAME(OMLXCompressedSparseAttention)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const CompressedSparseAttentionPrimitive&>(other);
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

array compressed_sparse_attention(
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
      "attention.compressed_sparse_attention",
      q,
      local_kv,
      pooled,
      topk_indices,
      sinks,
      /* expected_local_dim = */ 512,
      /* expected_pooled_dim = */ 512);

  auto final_type = result_type(std::vector<array>{q, local_kv, pooled});
  if (final_type != float16 && final_type != bfloat16) {
    std::ostringstream msg;
    msg << "[attention.compressed_sparse_attention] expected fp16 or "
        << "bf16 inputs, got " << final_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto stream = to_stream(s);
  auto q_cast = astype(q, final_type, stream);
  auto local_cast = astype(local_kv, final_type, stream);
  auto pooled_cast = astype(pooled, final_type, stream);
  auto sinks_cast = astype(sinks, final_type, stream);

  if (CompressedSparseAttentionPrimitive::unsupported(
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
        "[attention.compressed_sparse_attention] unsupported DeepSeek V4 sparse attention shape.");
  }

  Shape out_shape{q_cast.shape(0), q_cast.shape(1), q_cast.shape(2), q_cast.shape(3)};
  std::vector<array> inputs = {
      q_cast, local_cast, pooled_cast, topk_indices, sinks_cast};
  return array(
      std::move(out_shape),
      final_type,
      std::make_shared<CompressedSparseAttentionPrimitive>(
          stream, scale, q_offset, compress_ratio, local_window),
      std::move(inputs));
}

} // namespace omlx::attention
