// GoMLX Symmetric Block-Integer (GS=128, W8S / W6S / W4S) MLX primitives.

#include "sym_int.h"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include "affine_qmm.h"
#include "omlx/binary_dir.h"
#include "oq_a8.h"

namespace omlx::quant_matmul {

using namespace mlx::core;

namespace {

constexpr int kSymGroup = 128;
constexpr int kSymTileN = 64;
constexpr const char* kSymClassicMetallib = "omlx_quant_matmul_kernels";
constexpr const char* kSymNaxMetallib = "omlx_quant_matmul_kernels_nax";

bool sym_row_contiguous(const array& a) {
  return a.flags().row_contiguous && (a.strides(-1) == 1 || a.shape(-1) == 1);
}

const char* sym_type_name(Dtype dt) {
  if (dt == float16) {
    return "float16_t";
  }
  if (dt == bfloat16) {
    return "bfloat16_t";
  }
  throw std::invalid_argument(
      "[quant_matmul.sym_int] expected float16 or bfloat16.");
}

bool sym_bits_supported(int bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
      bits == 8 || bits == 14 || bits == 22 || bits == 23 || bits == 25;
}

int sym_packed_cols(int K, int bits) {
  if (bits == 22) {
    return (K * 2) / 32;
  }
  if (bits == 23) {
    return (K * 3) / 32;
  }
  if (bits == 25) {
    return (K * 5) / 64;
  }
  const int eff_bits = (bits == 14) ? 4 : bits;
  return (K * eff_bits) / 32;
}

Dtype sym_resolve_out_dtype(Dtype scales_dt, int out_dtype_mode) {
  if (out_dtype_mode < 0) {
    return scales_dt;
  }
  if (out_dtype_mode == 0) {
    return float16;
  }
  if (out_dtype_mode == 1) {
    return bfloat16;
  }
  throw std::invalid_argument(
      "[quant_matmul.sym_int] out_dtype_mode must be -1, 0 (fp16) or 1 (bf16).");
}

class SymFwht128Primitive : public Primitive {
 public:
  explicit SymFwht128Primitive(Stream stream) : Primitive(stream) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymFwht128Primitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    auto& y = outputs[0];
    y.set_data(allocator::malloc(y.nbytes()));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / K);
    const int groups = K / kSymGroup;

    std::string kname;
    concatenate(kname, "sym_fwht_128_", sym_type_name(x.dtype()));
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_output_array(y, 1);
    enc.set_bytes(K, 2);

    const int sg = groups <= 8 ? (groups + 1) / 2 : 4;
    const int g_blocks = groups <= 8 ? 1 : (groups + 7) / 8;
    enc.dispatch_threadgroups(
        MTL::Size(g_blocks, M, 1), MTL::Size(32 * sg, 1, 1));
  }

  DEFINE_NAME(SymFwht128Primitive)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive& /* other */) const override {
    return true;
  }
};

class SymA8StageAPrimitive : public Primitive {
 public:
  SymA8StageAPrimitive(Stream stream, bool hadamard)
      : Primitive(stream), hadamard_(hadamard) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymA8StageAPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    auto& qa = outputs[0];
    auto& sa = outputs[1];
    qa.set_data(allocator::malloc(qa.nbytes()));
    sa.set_data(allocator::malloc(sa.nbytes()));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / K);
    const int groups = K / kSymGroup;

    std::string kname;
    concatenate(
        kname,
        "sym_a8_stage_a_",
        sym_type_name(x.dtype()),
        "_h",
        hadamard_ ? 1 : 0);
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_output_array(qa, 1);
    enc.set_output_array(sa, 2);
    enc.set_bytes(K, 3);
    enc.set_bytes(M, 4);

    const int sg = groups <= 8 ? (groups + 1) / 2 : 4;
    const int g_blocks = groups <= 8 ? 1 : (groups + 7) / 8;
    enc.dispatch_threadgroups(
        MTL::Size(g_blocks, M, 1), MTL::Size(32 * sg, 1, 1));
  }

  DEFINE_NAME(SymA8StageAPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto qa_shape = inputs[0].shape();
    const int k = qa_shape.back();
    const int m = static_cast<int>(inputs[0].size() / k);
    return {std::move(qa_shape), Shape{k / kSymGroup, m}};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymA8StageAPrimitive&>(other);
    return hadamard_ == rhs.hadamard_;
  }
  auto state() const {
    return hadamard_;
  }

 private:
  bool hadamard_;
};

class SymQmmTNaxPrimitive : public Primitive {
 public:
  SymQmmTNaxPrimitive(Stream stream, int bits)
      : Primitive(stream), bits_(bits) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymQmmTNaxPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& qa = inputs[0];
    const auto& sa = inputs[1];
    const auto& weight = inputs[2];
    const auto& scales = inputs[3];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    const int K = qa.shape(-1);
    const int N = weight.shape(0);
    const int M = static_cast<int>(qa.size() / K);

    int wm = 1;
    if (bits_ == 8) {
      if (M >= 128 && (N >= 2048 || (M >= 512 && N >= 1024))) {
        if (M >= 256 && N <= 4096 && K <= 4096 &&
            (M >= 512 || N > 2048)) {
          wm = 4;
        } else {
          wm = 2;
        }
      }
    } else if (bits_ == 6) {
      if (N >= 2048 && (M >= 256 || (M >= 128 && N >= 8192))) {
        wm = 2;
      }
    }
    const int wn = 2;
    const int bm = 32 * wm;

    std::string kname;
    concatenate(
        kname,
        "sym_qmm_t_nax_q",
        bits_,
        "_",
        sym_type_name(out.dtype()),
        "_wm_",
        wm,
        "_wn_",
        wn);
    auto lib = d.get_library(kSymNaxMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    const int scale_fp16 = (scales.dtype() == float16) ? 1 : 0;
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(qa, 0);
    enc.set_input_array(sa, 1);
    enc.set_input_array(weight, 2);
    enc.set_input_array(scales, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(K, 5);
    enc.set_bytes(N, 6);
    enc.set_bytes(M, 7);
    enc.set_bytes(scale_fp16, 8);

    enc.dispatch_threadgroups(
        MTL::Size(N / kSymTileN, (M + bm - 1) / bm, 1),
        MTL::Size(32, wm, wn));
  }

  DEFINE_NAME(SymQmmTNaxPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[2].shape(0);
    return {std::move(shape)};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymQmmTNaxPrimitive&>(other);
    return bits_ == rhs.bits_;
  }
  auto state() const {
    return bits_;
  }

 private:
  int bits_;
};

class SymQmvPrimitive : public Primitive {
 public:
  SymQmvPrimitive(Stream stream, int bits, bool hadamard)
      : Primitive(stream), bits_(bits), hadamard_(hadamard) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymQmvPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    const auto& weight = inputs[1];
    const auto& scales = inputs[2];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    const int K = x.shape(-1);
    const int N = weight.shape(0);
    const int M = static_cast<int>(x.size() / K);
    const int hflag = hadamard_ ? 1 : 0;
    const bool use_verify8 = M >= 5;
    const int tile_rows = use_verify8 ? 8 : M;
    const int sg_y = use_verify8 ? 4 : 2;

    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto& enc = metal::get_command_encoder(s);
    std::string kname;
    concatenate(
        kname,
        "sym_qmv_q",
        bits_,
        "_",
        sym_type_name(out.dtype()),
        "_r",
        tile_rows,
        "_h",
        hflag);
    auto kernel = d.get_kernel(kname, lib);
    const int scale_fp16 = (scales.dtype() == float16) ? 1 : 0;
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(weight, 1);
    enc.set_input_array(scales, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(K, 4);
    enc.set_bytes(N, 5);
    enc.set_bytes(M, 6);
    enc.set_bytes(scale_fp16, 7);
    enc.dispatch_threadgroups(
        MTL::Size((N + 7) / 8, (M + tile_rows - 1) / tile_rows, 1),
        MTL::Size(32, sg_y, 1));
  }

  DEFINE_NAME(SymQmvPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymQmvPrimitive&>(other);
    return bits_ == rhs.bits_ && hadamard_ == rhs.hadamard_;
  }
  auto state() const {
    return std::make_pair(bits_, hadamard_);
  }

 private:
  int bits_;
  bool hadamard_;
};

class SymDequantPrimitive : public Primitive {
 public:
  SymDequantPrimitive(Stream stream, int bits, int k)
      : Primitive(stream), bits_(bits), k_(k) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymDequantPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& weight = inputs[0];
    const auto& scales = inputs[1];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    const int N = weight.shape(0);
    const int runs = k_ / 16;

    std::string kname;
    concatenate(kname, "sym_dequant_q", bits_, "_", sym_type_name(out.dtype()));
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(weight, 0);
    enc.set_input_array(scales, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(k_, 3);
    enc.set_bytes(N, 4);

    enc.dispatch_threads(MTL::Size(runs, N, 1), MTL::Size(16, 16, 1));
  }

  DEFINE_NAME(SymDequantPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), k_}};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymDequantPrimitive&>(other);
    return bits_ == rhs.bits_ && k_ == rhs.k_;
  }
  auto state() const {
    return std::make_pair(bits_, k_);
  }

 private:
  int bits_;
  int k_;
};

class SymRmsnormFwht128Primitive : public Primitive {
 public:
  SymRmsnormFwht128Primitive(Stream stream, float eps)
      : Primitive(stream), eps_(eps) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymRmsnormFwht128Primitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    const auto& weight = inputs[1];
    auto& rot = outputs[0];
    auto& plain = outputs[1];
    rot.set_data(allocator::malloc(rot.nbytes()));
    plain.set_data(allocator::malloc(plain.nbytes()));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / K);
    if (M <= 0) {
      return;
    }

    std::string kname;
    concatenate(kname, "sym_rmsnorm_fwht_128_", sym_type_name(x.dtype()));
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(weight, 1);
    enc.set_output_array(rot, 2);
    enc.set_output_array(plain, 3);
    enc.set_bytes(K, 4);
    enc.set_bytes(eps_, 5);

    enc.dispatch_threadgroups(MTL::Size(1, M, 1), MTL::Size(128, 1, 1));
  }

  DEFINE_NAME(SymRmsnormFwht128Primitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymRmsnormFwht128Primitive&>(other);
    return eps_ == rhs.eps_;
  }
  auto state() const {
    return eps_;
  }

 private:
  float eps_;
};

class SymGatherQmvPrimitive : public Primitive {
 public:
  SymGatherQmvPrimitive(Stream stream, int bits, bool hadamard)
      : Primitive(stream), bits_(bits), hadamard_(hadamard) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymGatherQmvPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    const auto& weight = inputs[1];
    const auto& scales = inputs[2];
    const auto& rhs_indices = inputs[3];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    const int K = x.shape(-1);
    const int E = weight.shape(0);
    const int N = weight.shape(1);
    const int total_routes = static_cast<int>(rhs_indices.size());
    const int x_rows = static_cast<int>(x.size() / K);
    if (total_routes <= 0 || x_rows <= 0) {
      return;
    }
    const int routes_per_x = total_routes / x_rows;

    std::string kname;
    concatenate(
        kname,
        "sym_gather_qmv_q",
        bits_,
        "_",
        sym_type_name(x.dtype()),
        "_h",
        hadamard_ ? 1 : 0);
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    const int scale_fp16 = (scales.dtype() == float16) ? 1 : 0;
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(weight, 1);
    enc.set_input_array(scales, 2);
    enc.set_input_array(rhs_indices, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(K, 5);
    enc.set_bytes(N, 6);
    enc.set_bytes(E, 7);
    enc.set_bytes(total_routes, 8);
    enc.set_bytes(routes_per_x, 9);
    enc.set_bytes(scale_fp16, 10);

    enc.dispatch_threadgroups(
        MTL::Size((N + 7) / 8, total_routes, 1), MTL::Size(32, 2, 1));
  }

  DEFINE_NAME(SymGatherQmvPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_shape = inputs[3].shape();
    out_shape.push_back(inputs[1].shape(1));
    return {std::move(out_shape)};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymGatherQmvPrimitive&>(other);
    return bits_ == rhs.bits_ && hadamard_ == rhs.hadamard_;
  }
  auto state() const {
    return std::make_pair(bits_, hadamard_);
  }

 private:
  int bits_;
  bool hadamard_;
};

class SymRmsnormA8StageAPrimitive : public Primitive {
 public:
  SymRmsnormA8StageAPrimitive(Stream stream, float eps, bool hadamard)
      : Primitive(stream), eps_(eps), hadamard_(hadamard) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymRmsnormA8StageAPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& x = inputs[0];
    const auto& weight = inputs[1];
    auto& plain = outputs[0];
    auto& qa = outputs[1];
    auto& sa = outputs[2];
    plain.set_data(allocator::malloc(plain.nbytes()));
    qa.set_data(allocator::malloc(qa.nbytes()));
    sa.set_data(allocator::malloc(sa.nbytes()));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / K);
    if (M <= 0) {
      return;
    }

    std::string kname;
    concatenate(
        kname,
        "sym_rmsnorm_a8_stage_a_",
        sym_type_name(x.dtype()),
        "_h",
        hadamard_ ? 1 : 0);
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(weight, 1);
    enc.set_output_array(plain, 2);
    enc.set_output_array(qa, 3);
    enc.set_output_array(sa, 4);
    enc.set_bytes(K, 5);
    enc.set_bytes(M, 6);
    enc.set_bytes(eps_, 7);
    enc.dispatch_threadgroups(MTL::Size(1, M, 1), MTL::Size(128, 1, 1));
  }

  DEFINE_NAME(SymRmsnormA8StageAPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    const int k = shape.back();
    const int m = static_cast<int>(inputs[0].size() / k);
    return {shape, shape, Shape{k / kSymGroup, m}};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymRmsnormA8StageAPrimitive&>(other);
    return eps_ == rhs.eps_ && hadamard_ == rhs.hadamard_;
  }
  auto state() const {
    return std::make_pair(eps_, hadamard_);
  }

 private:
  float eps_;
  bool hadamard_;
};

class SymMoeTileScanPrimitive : public Primitive {
 public:
  SymMoeTileScanPrimitive(Stream stream, int num_experts)
      : Primitive(stream), num_experts_(num_experts) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymMoeTileScanPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& sorted_experts = inputs[0];
    auto& tile_meta = outputs[0];
    auto& tile_count = outputs[1];
    tile_meta.set_data(allocator::malloc(tile_meta.nbytes()));
    tile_count.set_data(allocator::malloc(tile_count.nbytes()));

    const int R = static_cast<int>(sorted_experts.size());
    auto lib = d.get_library(kSymClassicMetallib, binary_dir());
    auto kernel = d.get_kernel("sym_moe_tile_scan", lib);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(sorted_experts, 0);
    enc.set_output_array(tile_meta, 1);
    enc.set_output_array(tile_count, 2);
    enc.set_bytes(R, 3);
    enc.set_bytes(num_experts_, 4);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
  }

  DEFINE_NAME(SymMoeTileScanPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int R = static_cast<int>(inputs[0].size());
    const int max_tiles = std::min(R, R / 32 + num_experts_ + 1);
    return {Shape{max_tiles, 4}, Shape{1}};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymMoeTileScanPrimitive&>(other);
    return num_experts_ == rhs.num_experts_;
  }
  auto state() const {
    return num_experts_;
  }

 private:
  int num_experts_;
};

class SymGatherQmmNaxPrimitive : public Primitive {
 public:
  SymGatherQmmNaxPrimitive(
      Stream stream,
      int bits,
      int routes_per_x,
      int order_mode)
      : Primitive(stream),
        bits_(bits),
        routes_per_x_(routes_per_x),
        order_mode_(order_mode) {}

  void eval_cpu(
      const std::vector<array>& /* inputs */,
      std::vector<array>& /* outputs */) override {
    throw std::runtime_error("SymGatherQmmNaxPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const auto& qa = inputs[0];
    const auto& sa = inputs[1];
    const auto& weight = inputs[2];
    const auto& scales = inputs[3];
    const auto& tile_meta = inputs[4];
    const auto& tile_count = inputs[5];
    const auto& row_order = inputs[6];
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    const int K = qa.shape(-1);
    const int M_x = static_cast<int>(qa.size() / K);
    const int E = weight.shape(0);
    const int N = weight.shape(1);
    const int max_tiles = tile_meta.shape(0);
    if (max_tiles <= 0 || M_x <= 0) {
      return;
    }

    std::string kname;
    concatenate(
        kname,
        "sym_gather_qmm_nax_q",
        bits_,
        "_",
        sym_type_name(out.dtype()),
        "_o",
        order_mode_);
    auto lib = d.get_library(kSymNaxMetallib, binary_dir());
    auto kernel = d.get_kernel(kname, lib);

    const int scale_fp16 = (scales.dtype() == float16) ? 1 : 0;
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(qa, 0);
    enc.set_input_array(sa, 1);
    enc.set_input_array(weight, 2);
    enc.set_input_array(scales, 3);
    enc.set_input_array(tile_meta, 4);
    enc.set_input_array(tile_count, 5);
    enc.set_input_array(row_order, 6);
    enc.set_output_array(out, 7);
    enc.set_bytes(K, 8);
    enc.set_bytes(N, 9);
    enc.set_bytes(E, 10);
    enc.set_bytes(M_x, 11);
    enc.set_bytes(routes_per_x_, 12);
    enc.set_bytes(scale_fp16, 13);

    enc.dispatch_threadgroups(
        MTL::Size(N / kSymTileN, max_tiles, 1), MTL::Size(32, 1, 2));
  }

  DEFINE_NAME(SymGatherQmmNaxPrimitive)
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int K = inputs[0].shape(-1);
    const int M_x = static_cast<int>(inputs[0].size() / K);
    const int R = M_x * routes_per_x_;
    const int N = inputs[2].shape(1);
    return {Shape{R, N}};
  }
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const SymGatherQmmNaxPrimitive&>(other);
    return bits_ == rhs.bits_ && routes_per_x_ == rhs.routes_per_x_ &&
        order_mode_ == rhs.order_mode_;
  }
  auto state() const {
    return std::make_tuple(bits_, routes_per_x_, order_mode_);
  }

 private:
  int bits_;
  int routes_per_x_;
  int order_mode_;
};

} // namespace

array sym_fwht_128(const array& x, StreamOrDevice s) {
  if (x.ndim() < 1 || (x.dtype() != float16 && x.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_fwht_128] expected float16 or bfloat16 input.");
  }
  if (!sym_row_contiguous(x)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_fwht_128] expected row-contiguous input.");
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % kSymGroup != 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_fwht_128] K must be a positive multiple of 128.");
  }
  auto stream = to_stream(s);
  return array(
      x.shape(),
      x.dtype(),
      std::make_shared<SymFwht128Primitive>(stream),
      {x});
}

std::vector<array> sym_a8_stage_a(
    const array& x,
    bool hadamard,
    StreamOrDevice s) {
  if (x.ndim() < 2 || (x.dtype() != float16 && x.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_a8_stage_a] expected rank>=2 float16/bfloat16.");
  }
  if (!sym_row_contiguous(x)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_a8_stage_a] expected row-contiguous input.");
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % kSymGroup != 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_a8_stage_a] K must be a positive multiple of 128.");
  }
  const int M = static_cast<int>(x.size() / K);
  auto stream = to_stream(s);
  return array::make_arrays(
      {x.shape(), Shape{K / kSymGroup, M}},
      {int8, float32},
      std::make_shared<SymA8StageAPrimitive>(stream, hadamard),
      {x});
}

array sym_qmm_t_nax(
    const array& qa,
    const array& sa,
    const array& weight,
    const array& scales,
    int bits,
    int out_dtype_mode,
    StreamOrDevice s) {
  if (!sym_bits_supported(bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmm_t_nax] bits must be 2, 3, 4, 14, 6 or 8.");
  }
  if (qa.dtype() != int8 || sa.dtype() != float32 ||
      weight.dtype() != uint32 ||
      (scales.dtype() != float16 && scales.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmm_t_nax] unexpected input dtypes.");
  }
  if (qa.ndim() < 2 || weight.ndim() != 2 || scales.ndim() != 2) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmm_t_nax] unexpected input ranks.");
  }
  for (const auto& t : {qa, sa, weight, scales}) {
    if (!sym_row_contiguous(t)) {
      throw std::invalid_argument(
          "[quant_matmul.sym_qmm_t_nax] all inputs must be row-contiguous.");
    }
  }
  const int K = qa.shape(-1);
  const int N = weight.shape(0);
  const int M = static_cast<int>(qa.size() / K);
  const int groups = K / kSymGroup;
  if (K <= 0 || K % kSymGroup != 0 || N <= 0 || N % kSymTileN != 0 || M <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmm_t_nax] require K%128==0, N%64==0, M>0.");
  }
  if (weight.shape(1) != sym_packed_cols(K, bits) ||
      scales.shape(0) != N || scales.shape(1) != groups ||
      sa.size() != static_cast<size_t>(groups) * static_cast<size_t>(M)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmm_t_nax] mismatched weight/scales/sa shapes.");
  }
  if (!oq_a8_kernels_available()) {
    throw std::runtime_error(
        "[quant_matmul.sym_qmm_t_nax] M5 NAX kernels unavailable.");
  }
  auto stream = to_stream(s);
  const Dtype out_dt = sym_resolve_out_dtype(scales.dtype(), out_dtype_mode);
  Shape out_shape = qa.shape();
  out_shape.back() = N;
  return array(
      std::move(out_shape),
      out_dt,
      std::make_shared<SymQmmTNaxPrimitive>(stream, bits),
      {qa, sa, weight, scales});
}

array sym_qmv(
    const array& x,
    const array& weight,
    const array& scales,
    int bits,
    bool hadamard,
    StreamOrDevice s) {
  if (!sym_bits_supported(bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmv] bits must be 2, 3, 4, 14, 6 or 8.");
  }
  if ((x.dtype() != float16 && x.dtype() != bfloat16) ||
      weight.dtype() != uint32 ||
      (scales.dtype() != float16 && scales.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmv] expected float16/bfloat16 x and scales, uint32 weight.");
  }
  if (x.ndim() < 2 || weight.ndim() != 2 || scales.ndim() != 2) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmv] unexpected input ranks.");
  }
  for (const auto& t : {x, weight, scales}) {
    if (!sym_row_contiguous(t)) {
      throw std::invalid_argument(
          "[quant_matmul.sym_qmv] all inputs must be row-contiguous.");
    }
  }
  const int K = x.shape(-1);
  const int N = weight.shape(0);
  const int groups = K / kSymGroup;
  if (K <= 0 || K % kSymGroup != 0 || N <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmv] require K%128==0 and N>0.");
  }
  if (weight.shape(1) != sym_packed_cols(K, bits) ||
      scales.shape(0) != N || scales.shape(1) != groups) {
    throw std::invalid_argument(
        "[quant_matmul.sym_qmv] mismatched weight/scales shapes.");
  }
  auto stream = to_stream(s);
  Shape out_shape = x.shape();
  out_shape.back() = N;
  return array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<SymQmvPrimitive>(stream, bits, hadamard),
      {x, weight, scales});
}

array sym_dequant(
    const array& weight,
    const array& scales,
    int bits,
    StreamOrDevice s) {
  if (!sym_bits_supported(bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_dequant] bits must be 4, 6 or 8.");
  }
  if (weight.dtype() != uint32 ||
      (scales.dtype() != float16 && scales.dtype() != bfloat16) ||
      weight.ndim() != 2 || scales.ndim() != 2) {
    throw std::invalid_argument(
        "[quant_matmul.sym_dequant] unexpected input dtypes or ranks.");
  }
  const int N = weight.shape(0);
  const int groups = scales.shape(1);
  const int K = groups * kSymGroup;
  if (N <= 0 || K <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_dequant] require N>0 and K>0.");
  }
  if (scales.shape(0) != N || weight.shape(1) != sym_packed_cols(K, bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_dequant] mismatched weight/scales shapes.");
  }
  auto stream = to_stream(s);
  const array w = contiguous(weight, /*allow_col_major=*/false, stream);
  const array sc = contiguous(scales, /*allow_col_major=*/false, stream);
  return array(
      Shape{N, K},
      sc.dtype(),
      std::make_shared<SymDequantPrimitive>(stream, bits, K),
      {w, sc});
}

std::vector<array> sym_rmsnorm_fwht_128(
    const array& x,
    const array& weight,
    float eps,
    StreamOrDevice s) {
  if ((x.dtype() != float16 && x.dtype() != bfloat16) ||
      weight.dtype() != x.dtype()) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_fwht_128] expected matching float16 or bfloat16 x and weight.");
  }
  if (x.ndim() < 1 || weight.ndim() != 1) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_fwht_128] expected x.ndim >= 1 and 1D weight.");
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % kSymGroup != 0 || weight.shape(0) != K) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_fwht_128] K must be a positive multiple of 128 matching weight.");
  }
  if (eps < 0.0f) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_fwht_128] eps must be non-negative.");
  }
  auto stream = to_stream(s);
  const array xc = contiguous(x, /*allow_col_major=*/false, stream);
  const array wc = contiguous(weight, /*allow_col_major=*/false, stream);
  return array::make_arrays(
      {xc.shape(), xc.shape()},
      {xc.dtype(), xc.dtype()},
      std::make_shared<SymRmsnormFwht128Primitive>(stream, eps),
      {xc, wc});
}

array sym_gather_qmv(
    const array& x,
    const array& weight,
    const array& scales,
    const array& rhs_indices,
    int bits,
    bool hadamard,
    StreamOrDevice s) {
  if (!sym_bits_supported(bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] bits must be 2, 3, 4, 14, 6 or 8.");
  }
  if ((x.dtype() != float16 && x.dtype() != bfloat16) ||
      weight.dtype() != uint32 ||
      (scales.dtype() != float16 && scales.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] expected float16/bfloat16 x and scales, uint32 weight.");
  }
  if (rhs_indices.dtype() != uint32 && rhs_indices.dtype() != int32) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] rhs_indices must be uint32 or int32.");
  }
  if (x.ndim() < 2 || weight.ndim() != 3 || scales.ndim() != 3 ||
      rhs_indices.ndim() < 1) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] unexpected input ranks.");
  }
  const int K = x.shape(-1);
  const int E = weight.shape(0);
  const int N = weight.shape(1);
  const int groups = K / kSymGroup;
  if (K <= 0 || K % kSymGroup != 0 || N <= 0 || E <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] require K%128==0, N>0, E>0.");
  }
  if (weight.shape(2) != sym_packed_cols(K, bits) ||
      scales.shape(0) != E || scales.shape(1) != N || scales.shape(2) != groups) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] mismatched weight/scales shapes.");
  }
  const int x_rows = static_cast<int>(x.size() / K);
  const int total_routes = static_cast<int>(rhs_indices.size());
  if (total_routes > 0 && (x_rows <= 0 || total_routes % x_rows != 0)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmv] rhs_indices.size must be a multiple of x_rows.");
  }
  auto stream = to_stream(s);
  const array xc = contiguous(x, /*allow_col_major=*/false, stream);
  const array wc = contiguous(weight, /*allow_col_major=*/false, stream);
  const array sc = contiguous(scales, /*allow_col_major=*/false, stream);
  array ic = rhs_indices.dtype() == uint32
      ? rhs_indices
      : astype(rhs_indices, uint32, stream);
  ic = contiguous(ic, /*allow_col_major=*/false, stream);

  Shape out_shape = ic.shape();
  out_shape.push_back(N);
  return array(
      std::move(out_shape),
      xc.dtype(),
      std::make_shared<SymGatherQmvPrimitive>(stream, bits, hadamard),
      {xc, wc, sc, ic});
}

std::vector<array> sym_rmsnorm_a8_stage_a(
    const array& x,
    const array& weight,
    float eps,
    bool hadamard,
    StreamOrDevice s) {
  if ((x.dtype() != float16 && x.dtype() != bfloat16) ||
      weight.dtype() != x.dtype()) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_a8_stage_a] expected matching float16/bfloat16 x and weight.");
  }
  if (x.ndim() < 2 || weight.ndim() != 1) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_a8_stage_a] expected x.ndim >= 2 and 1D weight.");
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % kSymGroup != 0 || weight.shape(0) != K) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_a8_stage_a] K must be a positive multiple of 128 matching weight.");
  }
  if (eps < 0.0f) {
    throw std::invalid_argument(
        "[quant_matmul.sym_rmsnorm_a8_stage_a] eps must be non-negative.");
  }
  const int M = static_cast<int>(x.size() / K);
  auto stream = to_stream(s);
  const array xc = contiguous(x, /*allow_col_major=*/false, stream);
  const array wc = contiguous(weight, /*allow_col_major=*/false, stream);
  return array::make_arrays(
      {xc.shape(), xc.shape(), Shape{K / kSymGroup, M}},
      {xc.dtype(), int8, float32},
      std::make_shared<SymRmsnormA8StageAPrimitive>(stream, eps, hadamard),
      {xc, wc});
}

std::vector<array> sym_moe_tile_scan(
    const array& sorted_experts,
    int num_experts,
    StreamOrDevice s) {
  if (sorted_experts.dtype() != uint32 && sorted_experts.dtype() != int32) {
    throw std::invalid_argument(
        "[quant_matmul.sym_moe_tile_scan] sorted_experts must be uint32 or int32.");
  }
  if (num_experts <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_moe_tile_scan] num_experts must be positive.");
  }
  auto stream = to_stream(s);
  array ic = sorted_experts.dtype() == uint32
      ? sorted_experts
      : astype(sorted_experts, uint32, stream);
  ic = contiguous(ic, /*allow_col_major=*/false, stream);
  const int R = static_cast<int>(ic.size());
  const int max_tiles = std::min(R, R / 32 + num_experts + 1);
  return array::make_arrays(
      {Shape{max_tiles, 4}, Shape{1}},
      {uint32, uint32},
      std::make_shared<SymMoeTileScanPrimitive>(stream, num_experts),
      {ic});
}

array sym_gather_qmm_nax(
    const array& qa,
    const array& sa,
    const array& weight,
    const array& scales,
    const array& tile_meta,
    const array& tile_count,
    const array& row_order,
    int bits,
    int routes_per_x,
    int order_mode,
    int out_dtype_mode,
    StreamOrDevice s) {
  if (!sym_bits_supported(bits)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] bits must be 2, 3, 4, 14, 6 or 8.");
  }
  if (order_mode < 0 || order_mode > 3) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] order_mode must be 0, 1, 2 or 3.");
  }
  if (qa.dtype() != int8 || sa.dtype() != float32 ||
      weight.dtype() != uint32 ||
      (scales.dtype() != float16 && scales.dtype() != bfloat16) ||
      tile_meta.dtype() != uint32 || tile_count.dtype() != uint32 ||
      (row_order.dtype() != uint32 && row_order.dtype() != int32)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] unexpected input dtypes.");
  }
  if (qa.ndim() < 2 || weight.ndim() != 3 || scales.ndim() != 3 ||
      tile_meta.ndim() != 2 || tile_meta.shape(1) != 4 ||
      tile_count.size() != 1) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] unexpected input ranks or tile shapes.");
  }
  const int K = qa.shape(-1);
  const int M_x = static_cast<int>(qa.size() / K);
  const int E = weight.shape(0);
  const int N = weight.shape(1);
  const int groups = K / kSymGroup;
  if (K <= 0 || K % kSymGroup != 0 || N <= 0 || N % kSymTileN != 0 ||
      E <= 0 || M_x <= 0 || routes_per_x <= 0) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] require K%128==0, N%64==0, E>0, M_x>0, routes_per_x>0.");
  }
  if (weight.shape(2) != sym_packed_cols(K, bits) ||
      scales.shape(0) != E || scales.shape(1) != N ||
      scales.shape(2) != groups ||
      sa.size() != static_cast<size_t>(groups) * static_cast<size_t>(M_x)) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] mismatched weight/scales/sa shapes.");
  }
  const int R = M_x * routes_per_x;
  if (order_mode != 0 && static_cast<int>(row_order.size()) != R) {
    throw std::invalid_argument(
        "[quant_matmul.sym_gather_qmm_nax] row_order.size must equal M_x * routes_per_x.");
  }
  if (!oq_a8_kernels_available()) {
    throw std::runtime_error(
        "[quant_matmul.sym_gather_qmm_nax] M5 NAX kernels unavailable.");
  }
  auto stream = to_stream(s);
  const array qac = contiguous(qa, /*allow_col_major=*/false, stream);
  const array sac = contiguous(sa, /*allow_col_major=*/false, stream);
  const array wc = contiguous(weight, /*allow_col_major=*/false, stream);
  const array sc = contiguous(scales, /*allow_col_major=*/false, stream);
  const array tmc = contiguous(tile_meta, /*allow_col_major=*/false, stream);
  const array tcc = contiguous(tile_count, /*allow_col_major=*/false, stream);
  array roc = row_order.dtype() == uint32
      ? row_order
      : astype(row_order, uint32, stream);
  roc = contiguous(roc, /*allow_col_major=*/false, stream);

  const Dtype out_dt = sym_resolve_out_dtype(sc.dtype(), out_dtype_mode);
  return array(
      Shape{R, N},
      out_dt,
      std::make_shared<SymGatherQmmNaxPrimitive>(
          stream, bits, routes_per_x, order_mode),
      {qac, sac, wc, sc, tmc, tcc, roc});
}

} // namespace omlx::quant_matmul
