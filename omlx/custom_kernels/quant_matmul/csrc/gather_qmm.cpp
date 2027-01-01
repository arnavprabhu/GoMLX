#include "gather_qmm.h"
#include "omlx/binary_dir.h"

#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <sstream>
#include <string>

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace omlx::quant_matmul {

namespace {

using namespace mlx::core;

bool row_contiguous(const array& arr) {
  return arr.flags().row_contiguous && arr.strides(-1) == 1;
}

struct GatherBlocksVariant {
  int bm;
  int bn;
  int bk;
  int wm;
  int wn;
};

GatherBlocksVariant mxfp4_blocks_variant(int variant) {
  switch (variant) {
    case 0:
      return {/* bm = */ 8, /* bn = */ 32, /* bk = */ 32, /* wm = */ 1, /* wn = */ 2};
    case 1:
      return {/* bm = */ 16, /* bn = */ 32, /* bk = */ 32, /* wm = */ 1, /* wn = */ 2};
    case 2:
      return {/* bm = */ 32, /* bn = */ 32, /* bk = */ 32, /* wm = */ 1, /* wn = */ 2};
    case 3:
      return {/* bm = */ 16, /* bn = */ 64, /* bk = */ 32, /* wm = */ 1, /* wn = */ 2};
    case 4:
      return {/* bm = */ 32, /* bn = */ 64, /* bk = */ 32, /* wm = */ 1, /* wn = */ 2};
    default: {
      std::ostringstream msg;
      msg << "Unsupported DeepSeek MXFP4 block-list variant " << variant << ".";
      throw std::invalid_argument(msg.str());
    }
  }
}

GatherBlocksVariant affine_blocks_variant(int variant) {
  switch (variant) {
    case 1:
    case 2:
      return mxfp4_blocks_variant(variant);
    default: {
      std::ostringstream msg;
      msg << "Unsupported DeepSeek affine block-list variant " << variant
          << " (supported: 1, 2).";
      throw std::invalid_argument(msg.str());
    }
  }
}

int affine_pack_factor(int bits) {
  switch (bits) {
    case 2:
      return 4;
    case 3:
      return 8;
    case 4:
      return 2;
    case 6:
      return 4;
    case 8:
      return 1;
    default:
      return 0;
  }
}

int affine_bytes_per_pack(int bits) {
  switch (bits) {
    case 2:
      return 1;
    case 3:
      return 3;
    case 4:
      return 1;
    case 6:
      return 3;
    case 8:
      return 1;
    default:
      return 0;
  }
}

bool supported_affine_gather(int group_size, int bits) {
  return group_size == 64 &&
      (bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8);
}

int affine_packed_row_bytes(int K, int bits) {
  const int pack_factor = affine_pack_factor(bits);
  const int bytes_per_pack = affine_bytes_per_pack(bits);
  if (pack_factor == 0 || bytes_per_pack == 0 || K % pack_factor != 0) {
    return -1;
  }
  return K * bytes_per_pack / pack_factor;
}

std::string metal_type_name(Dtype dtype) {
  if (dtype == float16) {
    return "float16_t";
  }
  if (dtype == bfloat16) {
    return "bfloat16_t";
  }
  std::ostringstream msg;
  msg << "Unsupported DeepSeek gather kernel dtype: " << dtype << ".";
  throw std::invalid_argument(msg.str());
}

std::string deepseek_gather_kernel_name(
    const char* prefix,
    Dtype dtype,
    const GatherBlocksVariant& cfg,
    int group_size = 0,
    int bits = 0) {
  std::string kname;
  if (group_size > 0) {
    concatenate(
        kname,
        prefix,
        metal_type_name(dtype),
        "_gs_",
        group_size,
        "_b_",
        bits,
        "_bm_",
        cfg.bm,
        "_bn_",
        cfg.bn,
        "_bk_",
        cfg.bk,
        "_wm_",
        cfg.wm,
        "_wn_",
        cfg.wn);
  } else {
    concatenate(
        kname,
        prefix,
        metal_type_name(dtype),
        "_bm_",
        cfg.bm,
        "_bn_",
        cfg.bn,
        "_bk_",
        cfg.bk,
        "_wm_",
        cfg.wm,
        "_wn_",
        cfg.wn);
  }
  return kname;
}

void dispatch_deepseek_gather_blocks(
    Stream s,
    const std::vector<array>& inputs,
    array& out,
    const std::string& kname,
    const GatherBlocksVariant& cfg,
    int grid_n,
    int grid_z) {
  auto& d = metal::device(s.device);
  const auto& x = inputs[0];
  const auto& weight = inputs[1];
  const auto& block_meta = inputs[inputs.size() - 2];

  out.set_data(allocator::malloc(out.nbytes()));

  const int max_blocks = block_meta.shape(0);
  const int M = x.shape(0);
  const int K = x.shape(2);
  const int N = weight.shape(1);

  auto lib = d.get_library("omlx_quant_matmul_kernels", binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  for (size_t i = 0; i < inputs.size(); ++i) {
    compute_encoder.set_input_array(inputs[i], static_cast<int>(i));
  }
  const int base = static_cast<int>(inputs.size());
  compute_encoder.set_output_array(out, base);
  compute_encoder.set_bytes(max_blocks, base + 1);
  compute_encoder.set_bytes(M, base + 2);
  compute_encoder.set_bytes(N, base + 3);
  compute_encoder.set_bytes(K, base + 4);

  MTL::Size grid_dims((grid_n + cfg.bn - 1) / cfg.bn, max_blocks, grid_z);
  MTL::Size group_dims(cfg.wm * cfg.wn * 32, 1, 1);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

struct DeepseekGatherValidation {
  const char* op_name;
  bool is_affine;
  bool is_pair;
  bool concat_output;
  int group_size;
  int bits;
  GatherBlocksVariant cfg;
};

int validate_deepseek_gather_inputs(
    const DeepseekGatherValidation& spec,
    const std::vector<array>& inputs,
    Stream stream) {
  if (stream.device == Device::cpu) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name << "] runs on the GPU only.";
    throw std::invalid_argument(msg.str());
  }

  if (spec.is_affine && !supported_affine_gather(spec.group_size, spec.bits)) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] unsupported affine quantization group_size=" << spec.group_size
        << " bits=" << spec.bits << ".";
    throw std::invalid_argument(msg.str());
  }

  const auto& x = inputs[0];
  const auto& weight0 = inputs[1];
  const auto& scales0 = inputs[2];
  const array* biases0 = spec.is_affine ? &inputs[3] : nullptr;
  const size_t pair_offset = spec.is_affine ? 4 : 3;
  const array* weight1 = spec.is_pair ? &inputs[pair_offset] : nullptr;
  const array* scales1 = spec.is_pair ? &inputs[pair_offset + 1] : nullptr;
  const array* biases1 =
      (spec.is_pair && spec.is_affine) ? &inputs[pair_offset + 2] : nullptr;
  const auto& block_meta = inputs[inputs.size() - 2];
  const auto& block_count = inputs[inputs.size() - 1];

  const bool ndims_ok = x.ndim() == 3 && x.shape(1) == 1 &&
      weight0.ndim() == 3 && scales0.ndim() == 3 &&
      (!biases0 || biases0->ndim() == 3) &&
      (!weight1 || weight1->ndim() == 3) &&
      (!scales1 || scales1->ndim() == 3) &&
      (!biases1 || biases1->ndim() == 3) && block_meta.ndim() == 2 &&
      block_meta.shape(1) == 3 && block_count.size() == 1;
  if (!ndims_ok) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] invalid input ranks/shapes: x=" << x.shape()
        << ", weight0=" << weight0.shape() << ", scales0=" << scales0.shape()
        << ", block_meta=" << block_meta.shape()
        << ", block_count=" << block_count.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  if (x.dtype() != float16 && x.dtype() != bfloat16) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] expected float16 or bfloat16 input, got " << x.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  const Dtype expected_scale_dtype = spec.is_affine ? x.dtype() : uint8;
  const bool dtypes_ok = weight0.dtype() == uint32 &&
      scales0.dtype() == expected_scale_dtype &&
      (!biases0 || biases0->dtype() == x.dtype()) &&
      (!weight1 || weight1->dtype() == uint32) &&
      (!scales1 || scales1->dtype() == expected_scale_dtype) &&
      (!biases1 || biases1->dtype() == x.dtype()) &&
      block_meta.dtype() == int32 && block_count.dtype() == int32;
  if (!dtypes_ok) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] unexpected input dtypes (expected uint32 weights, "
        << expected_scale_dtype << " scales, int32 block_meta/count).";
    throw std::invalid_argument(msg.str());
  }

  const int K = x.shape(2);
  const int E = weight0.shape(0);
  const int N = weight0.shape(1);
  bool shapes_ok = x.shape(0) > 0 && K > 0 && N > 0 && E > 0 &&
      block_meta.shape(0) > 0 && scales0.shape(0) == E &&
      scales0.shape(1) == N && scales0.shape(2) == K / spec.group_size;
  if (spec.is_affine) {
    const int packed_bytes = affine_packed_row_bytes(K, spec.bits);
    shapes_ok = shapes_ok && packed_bytes > 0 &&
        weight0.shape(2) * static_cast<int>(sizeof(uint32_t)) == packed_bytes &&
        biases0->shape() == scales0.shape();
  } else {
    constexpr int values_per_uint32 = 32 / 4;
    shapes_ok = shapes_ok && (weight0.shape(2) * values_per_uint32 == K);
  }
  if (spec.is_pair) {
    shapes_ok = shapes_ok && weight1->shape() == weight0.shape() &&
        scales1->shape() == scales0.shape() &&
        (!biases1 || biases1->shape() == biases0->shape());
  }
  if (!shapes_ok) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] incompatible shapes: x=" << x.shape()
        << ", weight0=" << weight0.shape() << ", scales0=" << scales0.shape()
        << ".";
    throw std::invalid_argument(msg.str());
  }

  for (const auto& arr : inputs) {
    if (!row_contiguous(arr)) {
      std::ostringstream msg;
      msg << "[quant_matmul." << spec.op_name
          << "] all inputs must be row-contiguous.";
      throw std::invalid_argument(msg.str());
    }
  }

  if (spec.concat_output && N % spec.cfg.bn != 0) {
    std::ostringstream msg;
    msg << "[quant_matmul." << spec.op_name
        << "] output dimension must be divisible by the block N.";
    throw std::invalid_argument(msg.str());
  }

  return N;
}

class Mxfp4GatherBlocksPrimitive : public Primitive {
 public:
  explicit Mxfp4GatherBlocksPrimitive(Stream stream, int variant)
      : Primitive(stream), variant_(variant) {
    (void)mxfp4_blocks_variant(variant_);
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "Mxfp4GatherBlocksPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const auto cfg = mxfp4_blocks_variant(variant_);
    const int N = inputs[1].shape(1);
    dispatch_deepseek_gather_blocks(
        stream(),
        inputs,
        outputs[0],
        deepseek_gather_kernel_name(
            "deepseek_mxfp4_gather_blocks_rhs_", inputs[0].dtype(), cfg),
        cfg,
        N,
        1);
  }

  DEFINE_NAME(Mxfp4GatherBlocksPrimitive)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const Mxfp4GatherBlocksPrimitive&>(other);
    return variant_ == rhs.variant_;
  }
  auto state() const {
    return std::make_tuple(variant_);
  }

 private:
  int variant_;
};

class Mxfp4GatherPairBlocksPrimitive : public Primitive {
 public:
  explicit Mxfp4GatherPairBlocksPrimitive(
      Stream stream,
      int variant,
      bool concat_output = false)
      : Primitive(stream), variant_(variant), concat_output_(concat_output) {
    (void)mxfp4_blocks_variant(variant_);
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "Mxfp4GatherPairBlocksPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const auto cfg = mxfp4_blocks_variant(variant_);
    const int N = inputs[1].shape(1);
    dispatch_deepseek_gather_blocks(
        stream(),
        inputs,
        outputs[0],
        deepseek_gather_kernel_name(
            concat_output_ ? "deepseek_mxfp4_gather_pair_concat_blocks_rhs_"
                           : "deepseek_mxfp4_gather_pair_blocks_rhs_",
            inputs[0].dtype(),
            cfg),
        cfg,
        concat_output_ ? 2 * N : N,
        concat_output_ ? 1 : 2);
  }

  DEFINE_NAME(Mxfp4GatherPairBlocksPrimitive)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const Mxfp4GatherPairBlocksPrimitive&>(other);
    return variant_ == rhs.variant_ && concat_output_ == rhs.concat_output_;
  }
  auto state() const {
    return std::make_tuple(variant_, concat_output_);
  }

 private:
  int variant_;
  bool concat_output_;
};

class AffineGatherBlocksPrimitive : public Primitive {
 public:
  explicit AffineGatherBlocksPrimitive(
      Stream stream,
      int group_size,
      int bits,
      int variant)
      : Primitive(stream),
        group_size_(group_size),
        bits_(bits),
        variant_(variant) {
    (void)affine_blocks_variant(variant_);
    if (!supported_affine_gather(group_size_, bits_)) {
      throw std::invalid_argument(
          "Unsupported DeepSeek affine block-list quantization.");
    }
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "AffineGatherBlocksPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const auto cfg = affine_blocks_variant(variant_);
    const int N = inputs[1].shape(1);
    dispatch_deepseek_gather_blocks(
        stream(),
        inputs,
        outputs[0],
        deepseek_gather_kernel_name(
            "deepseek_affine_gather_blocks_rhs_",
            inputs[0].dtype(),
            cfg,
            group_size_,
            bits_),
        cfg,
        N,
        1);
  }

  DEFINE_NAME(AffineGatherBlocksPrimitive)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const AffineGatherBlocksPrimitive&>(other);
    return group_size_ == rhs.group_size_ && bits_ == rhs.bits_ &&
        variant_ == rhs.variant_;
  }
  auto state() const {
    return std::make_tuple(group_size_, bits_, variant_);
  }

 private:
  int group_size_;
  int bits_;
  int variant_;
};

class AffineGatherPairBlocksPrimitive : public Primitive {
 public:
  explicit AffineGatherPairBlocksPrimitive(
      Stream stream,
      int group_size,
      int bits,
      int variant)
      : Primitive(stream),
        group_size_(group_size),
        bits_(bits),
        variant_(variant) {
    (void)affine_blocks_variant(variant_);
    if (!supported_affine_gather(group_size_, bits_)) {
      throw std::invalid_argument(
          "Unsupported DeepSeek affine pair block-list quantization.");
    }
  }

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error(
        "AffineGatherPairBlocksPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const auto cfg = affine_blocks_variant(variant_);
    const int N = inputs[1].shape(1);
    dispatch_deepseek_gather_blocks(
        stream(),
        inputs,
        outputs[0],
        deepseek_gather_kernel_name(
            "deepseek_affine_gather_pair_concat_blocks_rhs_",
            inputs[0].dtype(),
            cfg,
            group_size_,
            bits_),
        cfg,
        2 * N,
        1);
  }

  DEFINE_NAME(AffineGatherPairBlocksPrimitive)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs =
        static_cast<const AffineGatherPairBlocksPrimitive&>(other);
    return group_size_ == rhs.group_size_ && bits_ == rhs.bits_ &&
        variant_ == rhs.variant_;
  }
  auto state() const {
    return std::make_tuple(group_size_, bits_, variant_);
  }

 private:
  int group_size_;
  int bits_;
  int variant_;
};

class Nvfp4GatherRhsPrimitive : public Primitive {
 public:
  explicit Nvfp4GatherRhsPrimitive(Stream stream) : Primitive(stream) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("Nvfp4GatherRhsPrimitive has no CPU path.");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    constexpr int bm = 16;
    constexpr int bn = 32;
    constexpr int wm = 1;
    constexpr int wn = 2;
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& out = outputs[0];
    const auto& x = inputs[0];
    const auto& weight = inputs[1];
    const auto& scales = inputs[2];
    const auto& indices = inputs[3];

    out.set_data(allocator::malloc(out.nbytes()));
    const int M = x.shape(0);
    const int K = x.shape(2);
    const int E = weight.shape(0);
    const int N = weight.shape(1);

    array offsets({E}, int32, nullptr, {});
    offsets.set_data(allocator::malloc(offsets.nbytes()));

    auto lib = d.get_library("omlx_quant_matmul_kernels", binary_dir());
    auto& compute_encoder = metal::get_command_encoder(s);
    auto offsets_kernel = d.get_kernel("gather_mm_offsets");
    compute_encoder.set_compute_pipeline_state(offsets_kernel);
    compute_encoder.set_input_array(indices, 0);
    compute_encoder.set_output_array(offsets, 1);
    compute_encoder.set_bytes(M, 2);
    const size_t offsets_group = std::min<size_t>(
        E, offsets_kernel->maxTotalThreadsPerThreadgroup());
    compute_encoder.dispatch_threads(
        MTL::Size(E, 1, 1), MTL::Size(offsets_group, 1, 1));

    auto kernel = d.get_kernel("nvfp4_gather_qmm_rhs", lib);
    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(x, 0);
    compute_encoder.set_input_array(weight, 1);
    compute_encoder.set_input_array(scales, 2);
    compute_encoder.set_input_array(offsets, 3);
    compute_encoder.set_output_array(out, 4);
    compute_encoder.set_bytes(M, 5);
    compute_encoder.set_bytes(N, 6);
    compute_encoder.set_bytes(K, 7);
    compute_encoder.set_bytes(E, 8);
    MTL::Size group_dims(32, wn, wm);
    MTL::Size grid_dims(N / bn, std::min(M, (M + bm - 1) / bm + E - 1), 1);
    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    compute_encoder.add_temporary(offsets);
  }

  DEFINE_NAME(Nvfp4GatherRhsPrimitive)
};

} // namespace

array mxfp4_gather_qmm_blocks(
    const array& x,
    const array& weight,
    const array& scales,
    const array& block_meta,
    const array& block_count,
    int variant,
    StreamOrDevice s /* = {} */) {
  const auto cfg = mxfp4_blocks_variant(variant);
  auto stream = to_stream(s);
  std::vector<array> inputs = {x, weight, scales, block_meta, block_count};
  const int N = validate_deepseek_gather_inputs(
      {"mxfp4_gather_qmm_blocks", false, false, false, 32, 4, cfg},
      inputs,
      stream);

  Shape out_shape{x.shape(0), 1, N};
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<Mxfp4GatherBlocksPrimitive>(stream, variant),
      std::move(inputs));
}

array mxfp4_gather_qmm_pair_blocks(
    const array& x,
    const array& weight0,
    const array& scales0,
    const array& weight1,
    const array& scales1,
    const array& block_meta,
    const array& block_count,
    int variant,
    StreamOrDevice s /* = {} */) {
  const auto cfg = mxfp4_blocks_variant(variant);
  auto stream = to_stream(s);
  std::vector<array> inputs = {
      x, weight0, scales0, weight1, scales1, block_meta, block_count};
  const int N = validate_deepseek_gather_inputs(
      {"mxfp4_gather_qmm_pair_blocks", false, true, false, 32, 4, cfg},
      inputs,
      stream);

  Shape out_shape{2, x.shape(0), 1, N};
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<Mxfp4GatherPairBlocksPrimitive>(stream, variant),
      std::move(inputs));
}

array mxfp4_gather_qmm_pair_concat_blocks(
    const array& x,
    const array& weight0,
    const array& scales0,
    const array& weight1,
    const array& scales1,
    const array& block_meta,
    const array& block_count,
    int variant,
    StreamOrDevice s /* = {} */) {
  const auto cfg = mxfp4_blocks_variant(variant);
  auto stream = to_stream(s);
  std::vector<array> inputs = {
      x, weight0, scales0, weight1, scales1, block_meta, block_count};
  const int N = validate_deepseek_gather_inputs(
      {"mxfp4_gather_qmm_pair_concat_blocks", false, true, true, 32, 4, cfg},
      inputs,
      stream);

  Shape out_shape{x.shape(0), 1, 2 * N};
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<Mxfp4GatherPairBlocksPrimitive>(stream, variant, true),
      std::move(inputs));
}

array affine_gather_qmm_blocks(
    const array& x,
    const array& weight,
    const array& scales,
    const array& biases,
    const array& block_meta,
    const array& block_count,
    int group_size,
    int bits,
    int variant,
    StreamOrDevice s /* = {} */) {
  const auto cfg = affine_blocks_variant(variant);
  auto stream = to_stream(s);
  std::vector<array> inputs = {
      x, weight, scales, biases, block_meta, block_count};
  const int N = validate_deepseek_gather_inputs(
      {"affine_gather_qmm_blocks", true, false, false, group_size, bits, cfg},
      inputs,
      stream);

  Shape out_shape{x.shape(0), 1, N};
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<AffineGatherBlocksPrimitive>(
          stream, group_size, bits, variant),
      std::move(inputs));
}

array affine_gather_qmm_pair_concat_blocks(
    const array& x,
    const array& weight0,
    const array& scales0,
    const array& biases0,
    const array& weight1,
    const array& scales1,
    const array& biases1,
    const array& block_meta,
    const array& block_count,
    int group_size,
    int bits,
    int variant,
    StreamOrDevice s /* = {} */) {
  const auto cfg = affine_blocks_variant(variant);
  auto stream = to_stream(s);
  std::vector<array> inputs = {
      x,
      weight0,
      scales0,
      biases0,
      weight1,
      scales1,
      biases1,
      block_meta,
      block_count};
  const int N = validate_deepseek_gather_inputs(
      {"affine_gather_qmm_pair_concat_blocks",
       true,
       true,
       true,
       group_size,
       bits,
       cfg},
      inputs,
      stream);

  Shape out_shape{x.shape(0), 1, 2 * N};
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<AffineGatherPairBlocksPrimitive>(
          stream, group_size, bits, variant),
      std::move(inputs));
}


array nvfp4_gather_qmm_rhs(
    const array& x,
    const array& weight,
    const array& scales,
    const array& indices,
    StreamOrDevice s /* = {} */) {
  const bool shapes_ok = x.ndim() == 3 && x.shape(1) == 1 &&
      weight.ndim() == 3 && scales.ndim() == 3 && indices.ndim() == 1 &&
      indices.shape(0) == x.shape(0) && weight.shape(2) * 8 == x.shape(2) &&
      scales.shape(0) == weight.shape(0) &&
      scales.shape(1) == weight.shape(1) &&
      scales.shape(2) * 16 == x.shape(2) && x.shape(2) % 32 == 0 &&
      weight.shape(1) % 32 == 0 && x.shape(0) > 0 && weight.shape(0) > 0;
  if (!shapes_ok) {
    std::ostringstream msg;
    msg << "[quant_matmul.nvfp4_gather_qmm_rhs] expected x [B,1,K], "
        << "weight [E,N,K/8], scales [E,N,K/16], indices [B] with K and N "
        << "multiples of 32, got " << x.shape() << ", " << weight.shape()
        << ", " << scales.shape() << ", " << indices.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (x.dtype() != bfloat16 || weight.dtype() != uint32 ||
      scales.dtype() != uint8 || !issubdtype(indices.dtype(), integer)) {
    std::ostringstream msg;
    msg << "[quant_matmul.nvfp4_gather_qmm_rhs] expected bfloat16 x, "
        << "uint32 weight, uint8 scales and integer indices, got "
        << x.dtype() << ", " << weight.dtype() << ", " << scales.dtype()
        << ", " << indices.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  auto stream = to_stream(s);
  if (stream.device == Device::cpu) {
    throw std::invalid_argument(
        "[quant_matmul.nvfp4_gather_qmm_rhs] runs on the GPU only.");
  }
  std::vector<array> inputs = {
      contiguous(x, false, stream),
      contiguous(weight, false, stream),
      contiguous(scales, false, stream),
      contiguous(astype(indices, uint32, stream), false, stream)};
  Shape out_shape{x.shape(0), 1, weight.shape(1)};
  return array(
      std::move(out_shape),
      bfloat16,
      std::make_shared<Nvfp4GatherRhsPrimitive>(stream),
      std::move(inputs));
}

} // namespace omlx::quant_matmul
