# GoMLX Symmetric Block-Integer (`W8S` / `W6S` / `W4S`, `GS=128`)

GoMLX introduces a custom **Apple Silicon (M5 & M6 Metal 4 NAX) Symmetric Block-Integer** quantization format (`gomlx_sym_block_int`) designed for Apple Silicon's integer tensor units (with classic Metal decode GEMV running on M1-M6), built on top of [jundot/omlx](https://github.com/jundot/omlx).

## Why Block-Integer Instead of FP8 on Apple M5 & M6?

- **Apple M5:** M5's NAX matrix accelerator has no native FP8xFP8 tensor instruction, so FP8/MXFP8 weights dequantize to BF16 (`30.5 TFLOPS` ceiling on a 20-core M5 Pro) while still paying full 8-bit memory bandwidth during decode.
- **Apple M6:** M6 adds native hardware FP8 on its per-core Neural Accelerators (narrowing the prefill gap vs FP8), while automatically enabling GoMLX's INT8 NAX kernels (`gen >= 17`). Even on M6, GoMLX `W8S` retains higher accuracy than FP8 (`99.3%` vs `97.3%` Top-1, `8.3x` lower KL), and `W6S` / `Hybrid W6/W4` retain faster bandwidth-bound decode and `19-32%` lower memory footprint.

GoMLX's symmetric block-integer format eliminates zero-points, weight biases, and activation code sums (`Ra`), accumulating exact `INT32` products across full `GS=128` blocks (8 NAX steps) before a single FP32 scale epilogue:

- **Unified `GS=128` natural K-order layout:** `W8S` (`8.125 bpw`), `W6S` (`6.125 bpw`), and `W4S` (`4.125 bpw`) all share one fused Stage-A activation pass (`sym_a8_stage_a`), even across mixed bit widths in the same layer.
- **Fused in-register block-Hadamard (`FWHT-128`):** Orthonormal 128-point Walsh-Hadamard rotation runs in registers inside Stage A (`0.305 ms` on `[8192, 2048]`, zero extra DRAM passes) and in `6.0 us` on decode (`sym_fwht_128`), attenuating outlier channels across every 128-element block before quantization.
- **Lossless BF16/FP16 decode GEMV (`sym_qmv`):** Single-token decode and small batches never quantize activations — weights dequantize directly in registers (`scale * float(q)`, 1 FMA per weight, zero bias).
- **Per-block MSE-optimal clipping:** Offline quantization grid-searches the clipping threshold per 128-element block for `W6S` and `W4S`.

## M5 Pro (20-Core GPU) Measured Kernel Ceilings

| Kernel (`8192x8192x2048`) | Prefill Compute | Decode GEMV (`M=1`, pipelined) |
|---|---:|---:|
| BF16 / FP8-dequant (no native FP8 NAX) | 30.5 TFLOPS | — |
| Stock Affine Q8-A8 (`GS=64`) | 44.2 TOPS | 41.1 us (MLX Q8) |
| GoMLX Affine Q8-A8 (`cb`-folded) | 46.9 TOPS | — |
| **GoMLX Sym `W8S` (`GS=128`, no bias/`Ra`)** | **51.0 TOPS** (`52.0` raw ceiling) | **44.7 us** |
| **GoMLX Sym `W6S` (`GS=128`, split 4+2)** | **42.2 TOPS** | **37.0 us** (`-17%` vs W8S) |
| **GoMLX Sym `W4S` (`GS=128`)** | **45.7 TOPS** | **27.6 us** (`-38%` vs W8S) |

## End-to-End Validation: `LFM3-1.7B` (BF16 vs Native MXFP8 vs GoMLX)

Measured on a 64 GB Apple M5 Pro (`powermode=2`, AC power). `W6S` and `Hybrid W6/W4` were saved to safetensors via `quantize_checkpoint` and reloaded through `maybe_load_custom_quantization`:

| Format | PPL | KL vs BF16 | Top-1 Agreement | Prefill 4K | Decode `c1` | Weight Size |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (reference) | 2.154 | 0.00000 | 100.0% | 7,455 tok/s | 74.7 tok/s | 3.46 GB |
| Native MLX `MXFP8` (E4M3, `GS=32`) | 2.170 | 0.00842 | 97.3% | 6,992 tok/s | 112.7 tok/s | 2.04 GB |
| **GoMLX `W8S` (`GS=128 + FWHT-128`)** | **2.148** | **0.00102** (`8.3x` lower) | **99.3%** | **9,570 tok/s** (`+36.9%`) | 112.1 tok/s | 2.01 GB |
| **GoMLX `W6S` (`GS=128 + FWHT-128 + Clip`)** | **2.173** | **0.00530** (`1.6x` lower) | **98.1%** | **8,727 tok/s** (`+24.8%`) | **129.3 tok/s** (`+14.7%`) | **1.65 GB** (`-19%`) |
| **GoMLX `Hybrid W8/W4` (`FWHT-128 + Clip`)** | 2.194 | 0.03509 | 96.1% | **9,373 tok/s** (`+34.1%`) | **140.3 tok/s** (`+24.5%`) | 1.50 GB (`-26%`) |
| **GoMLX `Hybrid W6/W4` (`FWHT-128 + Clip`)** | 2.203 | 0.03553 | 96.0% | **9,079 tok/s** (`+29.9%`) | **146.2 tok/s** (`+29.7%`) | 1.39 GB (`-32%`) |
| MLX Affine Q4 (`GS=64`) | 2.200 | 0.06885 | 94.0% | 7,409 tok/s | 161.3 tok/s | 1.35 GB |
| GoMLX `W4S` (`GS=128 + FWHT-128 + Clip`) | 2.254 | 0.06547 | 93.7% | 9,227 tok/s (`+24.5%` vs Q4) | 156.6 tok/s | 1.28 GB |
| *GoMLX `W4S` (no Hadamard ablation)* | *3.154* | *0.43687* | *85.1%* | *9,228 tok/s* | *160.5 tok/s* | *1.28 GB* |

## Quickstart CLI

```bash
# Quantize any local BF16/FP16 MLX/HF model into GoMLX Symmetric Block-Integer
omlx quantize /path/to/bf16-model /path/to/out-w6s --preset w6s

# Available presets:
#   w8s          - Uniform W8S (GS=128, FWHT-128): >FP8 quality, max prefill
#   w6s          - Uniform W6S (GS=128, FWHT-128 + MSE clip): beats FP8 on quality, prefill, decode & RAM
#   hybrid_w8_w4 - W8S attention/dense/first+last + W4S MLP body
#   hybrid_w6_w4 - W6S attention/dense/first+last + W4S MLP body
#   moe_w8_w4    - W8S dense + W4S routed MoE experts (SymSwitchLinear + sym_gather_qmv)
#   moe_w6_w4    - W6S dense + W4S routed MoE experts (SymSwitchLinear + sym_gather_qmv)
#   w4s          - Uniform W4S (GS=128, FWHT-128 + MSE clip)
#   dense_w8s    - Hybrid MoE: convert dense Q8 layers to W8S, preserve Q4 routed MoE/PLE/vision
#   dense_w6s    - Hybrid MoE: convert dense Q8 layers to W6S, preserve Q4 routed MoE/PLE/vision

# Optional flags:
#   --streaming         Stream safetensors shards directly without full-model RAM
#   --quantize-experts  Convert 3D SwitchLinear MoE experts to SymSwitchLinear
#   --hessian-refine    Collect per-block rotated Hessians and run coordinate-descent rounding refinement

# Also available in the Admin Web UI under Models > Quantizer -> "GoMLX SymBlock (M5/M6 NAX)".

# Serve transparently with omlx (auto-detected via quantization_config.quant_method == "gomlx_sym_block_int")
omlx serve --model-dir /path/to/models
```

## Runtime Capabilities

- **Routed MoE (`SymSwitchLinear` + `sym_gather_qmv`):** Converts 3D `SwitchLinear` / `QuantizedSwitchLinear` experts into packed `W4S`/`W6S`/`W8S` with a dedicated Metal gathered GEMV kernel, sharing a single `FWHT-128` rotation across all `top_k` routed experts per token and guarding out-of-bounds expert indices.
- **Producer Norm Fusion (`sym_rmsnorm_fwht_128` + `install_sym_runtime`):** Automatically rebases eligible decoder `nn.RMSNorm` instances to emit both `plain` and `FWHT-128`-rotated activations in a single Metal pass, skipping redundant `sym_fwht_128` launches on downstream `SymBlockLinear` / `SymSwitchLinear` readers while preserving `plain` for routers and residual paths.
- **Imatrix & Hessian Coordinate-Descent Refinement (`compute_block_hessian` + `pack_sym_weights`):** Supports diagonal imatrix weighting and per-128-block rotated Gram matrix coordinate descent (`_hessian_refine_codes`), monotonically lowering quadratic output error `Tr((W - Wq) H (W - Wq)^T)`.
- **Streaming Conversion, Strict Loading & LoRA:** `quantize_checkpoint_streaming` converts BF16/FP16 and MLX-quantized checkpoints shard-by-shard with live progress and cooperative cancellation; `load_sym_block_int_model` validates parameter keys strictly (`strict=True`); `lora_adapters.apply_adapter` attaches PEFT/MLX LoRA adapters directly to `SymBlockLinear` (automatically releasing producer norm fusion via `release_wrapped`) and cleanly refuses `SymSwitchLinear`.

## Formal Verification

`tests/formal/test_formal_math_api_invariants.py` and `tests/formal/test_formal_live_conformance.py` verify the symmetric block-integer format and kernel contracts with Z3:

- **BitVec32 pack/unpack bijectivity (`INV-Q1`):** Proves exact 32-bit `BitVec` `pack_sym_weights <-> sym_decode_quad` (`sym_int.metal`) bijectivity across 16-element blocks for `W4S` (`[-8, 7]` in `(w0, w1)`) and `W6S` (`[-32, 31]` split 4+2 in `(w0, w1, w2)`), alongside `W8S`'s direct `int8` byte layout (`as_type<char4>`).
- **128-variable Real `FWHT-128` involution and isometry (`INV-Q3`):** Models all 7 butterfly stages of `sym_fwht_128_in_reg` (3 intra-lane register stages plus 4 `simd_shuffle_xor` stages across `lane16` with masks `1, 2, 4, 8`) over 128 Z3 `Real` variables, proving `fwht(fwht(x)) == 128 * x` and `dot(fwht(x), fwht(w)) == 128 * dot(x, w)`.
- **`sym_dequant` strided-input contiguity (`BUG-Q1`, `INV-Q4`):** Exhibits the pre-fix counterexample on non-contiguous slices (`pw[::2]`) and proves that enforcing `contiguous(..., allow_col_major=false, stream)` in `sym_dequant` (`sym_int.cpp`) together with `sym_row_contiguous` and `N % 64 == 0, K % 128 == 0` keeps weight indexing and NAX `float4` `sa` loads strictly in bounds.
- **`sym_gather_qmv` & `sym_rmsnorm_fwht_128` bounds (`INV-Q19`):** Proves in-bounds expert/route/output indexing across all `bits in {4, 6, 8}`, safe OOB expert zeroing, and unique full coverage of every 128-element block in `sym_rmsnorm_fwht_128`.
- **Hessian coordinate-descent monotonicity (`INV-Q20`):** Proves every accepted code step `dw * (H_jj * dw - 2 * grad_j) < 0` with `H_jj > 0` strictly lowers the quadratic output objective.

## Implementation Files

- Metal kernels: `omlx/custom_kernels/quant_matmul/csrc/sym_int.metal`, `omlx/custom_kernels/quant_matmul/csrc/sym_int_nax.metal`
- C++ MLX primitives & bindings: `omlx/custom_kernels/quant_matmul/csrc/sym_int.h`, `omlx/custom_kernels/quant_matmul/csrc/sym_int.cpp`, `omlx/custom_kernels/quant_matmul/csrc/bindings.cpp`
- Python runtime, packer, checkpoint saver/loader: `omlx/sym_block_int.py`
- Loader & CLI integration: `omlx/utils/model_loading.py`, `omlx/cli.py`
- Tests: `tests/test_sym_block_int.py`
- Formal verification: `tests/formal/test_formal_math_api_invariants.py`, `tests/formal/test_formal_live_conformance.py`
