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

## Held-Out Multi-Domain V3 Validation (`LFM3-1.7B`, M5 Pro)

Measured on a 64 GB Apple M5 Pro (`20-core GPU`, Metal 4 NAX) against exact BF16 teacher logits across a strictly external 4,088-token 8-domain held-out benchmark (`prose_en`, `code_python`, `code_mixed`, `ja`, `ko`, `eu`, `math_reason`, `tool_json`) and a separate 3,066-token 6-domain dev split. GoMLX V3 combines **4-stage topological direct-gradient Asymmetric GPTAQ/QEP** (zero matrix inversion, 100% Metal GPU), **W4-only exact foldable RMSNorm channel scaling** before `FWHT-128`, and **YAQA 1-backward-pass Fisher rate-distortion knapsack** — all with **zero checkpoint format change and zero runtime overhead**:

| Format | Weight Size | DEV KL (↓) | HELD KL (↓) | HELD P99 KL (↓) | HELD PPL (↓) | HELD Top-1 (Hi-Margin) | HELD Top-5 | Prefill 2K | Decode `c1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (reference) | 3.46 GB | 0.00000 | 0.00000 | 0.0000 | 27.65 | 100.00% (100.00%) | 100.00% | — | — |
| V2 `W4S` (Sym Full-K CD) | 1.28 GB | 0.25976 | 0.19952 | 1.6638 | 31.62 | 77.86% (97.96%) | 96.48% | 9,301 tok/s | 127.9 tok/s |
| **V3 `W4S` (4-Stage GPTAQ + W4 Norm Fold)** | **1.28 GB** | **0.14554** (`-44.0%`) | **0.17373** (`-12.9%`) | **1.3089** (`-21.3%`) | **28.79** (`-2.83`) | **78.72%** (`98.22%`) | **96.82%** | **9,301 tok/s** | **140.5 tok/s** |
| V2 `auto_45` (Local-H Knapsack) | 1.35 GB | 0.21498 | 0.14293 | 1.1852 | 30.29 | 81.19% (98.55%) | 97.80% | 8,715 tok/s | 134.9 tok/s |
| **V3 `auto_45` (YAQA Fisher + Bit-Aware V3)** | **1.35 GB** | **0.10421** (`-51.5%`) | **0.07283** (`-49.0%`) | **0.5145** (`-56.6%`) | **29.12** | **84.64%** (`99.67%`) | **99.12%** | **9,409 tok/s** | **140.0 tok/s** |
| V2 `Hybrid W6/W4` (Static Heuristic) | 1.39 GB | 0.19055 | 0.10484 | 0.8478 | 29.20 | 82.78% (99.34%) | 98.21% | 8,421 tok/s | 131.6 tok/s |
| **V3 `auto_47` (YAQA Fisher + Bit-Aware V3)** | **1.39 GB** | **0.09179** (`-51.8%`) | **0.05413** (`-48.4%`) | **0.4176** (`-50.7%`) | **28.76** | **87.38%** (`99.60%`) | **99.39%** | **9,070 tok/s** | **137.2 tok/s** |
| V2 `W6S` (Sym Full-K CD) | 1.65 GB | 0.03844 | 0.01995 | 0.2120 | 28.08 | 92.12% (100.00%) | 99.85% | 8,433 tok/s | 115.3 tok/s |
| **V3 `W6S` (Bit-Aware GPTAQ `a=0.2, sh=3`)** | **1.65 GB** | **0.02769** (`-28.0%`) | **0.01877** (`-5.9%`) | **0.1668** (`-21.3%`) | **28.16** | **92.88%** (`100.00%`) | **99.88%** | **8,824 tok/s** | **121.5 tok/s** |

## Held-Out Quality & Speed vs Real `oQe`, `MXFP8`, and Stock MLX (`LFM3-1.7B`)

Measured on a 64 GB Apple M5 Pro against true BF16 ground truth on a held-out 1,024-token multi-domain code + prose benchmark (48-sample multi-domain calibration from `oqe_calibration_data.json` for `oQe` and GoMLX Full-`K×K` GPU Hessian CD + Refit):

| Format | PPL (↓) | KL vs BF16 (↓) | Top-1 (↑) | In Top-5 (↑) | Weight Size | Prefill 4K | Decode `c1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 (reference) | 32.42 | 0.00000 | 100.0% | 100.0% | 3.46 GB | 7,270 tok/s | 71.0 tok/s |
| MLX `MXFP8` (`E4M3, GS=32`) | 30.23 | 0.04142 | 90.7% | 99.7% | 2.04 GB | 6,818 tok/s | 105.6 tok/s |
| MLX Affine `Q8` (`GS=64`) | 33.34 | 0.00947 | 94.6% | 100.0% | 2.08 GB | 7,264 tok/s | 111.7 tok/s |
| **GoMLX `W8S` (Full-K CD+Refit)** | **32.45** | **0.00551** (`7.5x` < FP8, `1.7x` < Q8) | **95.8%** | **100.0%** | **2.01 GB** | **9,456 tok/s** (`+30%`) | **109.7 tok/s** |
| **GoMLX `W6S` (Full-K CD+Refit)** | **32.42** | **0.02304** (`1.8x` < FP8) | **93.9%** | **100.0%** | **1.65 GB** (`-19%`) | **8,640 tok/s** (`+27%`) | **124.3 tok/s** (`+18%`) |
| Real `oQe` Hybrid `Q6/Q4` (`GS=64`) | 35.62 | 0.10427 | 84.6% | 99.2% | 1.46 GB | ~7,250 tok/s | — |
| **GoMLX `auto_50` (Sensitivity Knapsack + CD)** | **32.85** | **0.09994** (`-4.2%` vs `oQe` Hybrid) | **85.4%** | **99.0%** | **1.46 GB** | **~8,850 tok/s** | — |
| Real `oQe` Uniform `Q4` (`GS=64`) | 35.65 | 0.18252 | 79.0% | 97.9% | 1.35 GB | ~7,250 tok/s | — |
| **GoMLX `auto_45` (Sensitivity Knapsack + CD)** | **33.29** | **0.12421** (`-31.9%` vs `oQe Q4`) | **84.4%** (`+5.4%`) | **98.5%** | **1.35 GB** | **~9,000 tok/s** (`+24%`) | — |
| **GoMLX `Hybrid W6/W4` (Full-K CD+Refit)** | **36.38** | **0.12053** (`-34.0%` vs `oQe Q4`) | **84.1%** | **98.3%** | **1.39 GB** | **8,990 tok/s** | **136.4 tok/s** |
| MLX Affine `Q4` (`GS=64`) | 38.11 | 0.28803 | 74.5% | 95.9% | 1.35 GB | 7,248 tok/s | 155.2 tok/s |
| **GoMLX `W4S` (Full-K CD+Refit)** | **40.59** | **0.26419** (beats MLX Q4) | **75.8%** | **96.0%** | **1.28 GB** | **9,118 tok/s** (`+26%`) | **149.9 tok/s** |

## End-to-End Validation: `Qwen4-35B-A3B` MoE (256 Experts, Top-8)

Measured on a 64 GB Apple M5 Pro (`20-core GPU`, Metal 4 NAX), comparing stock MLX `Qwen4-35B-A3B-oQ4e-mtp` against GoMLX `moe_w6_w4` (`W6S` dense + `W4S` routed `SymSwitchLinear` across 547 dense + 120 switch layers, 40 fused `_SymSwitchGLU` blocks):

| Runtime | Prefill 1K | Prefill 4K | Verify `M=4` | Verify `M=8` | Decode `c1` |
|---|---:|---:|---:|---:|---:|
| Stock MLX `oQ4e` (4-bit dense + 4-bit MoE) | 2,127.0 tok/s | 2,286.1 tok/s | 37.16 ms | 31.24 ms | 63.8 tok/s |
| GoMLX `moe_w6_w4` (prior `sym_gather_qmv` prefill) | 393.1 tok/s | — | 60.99 ms | 37.02 ms | 57.7 tok/s |
| **GoMLX `moe_w6_w4` (`sym_gather_qmm_nax` + `_SymSwitchGLU`)** | **2,053.7 tok/s** (`5.22x`) | **1,932.3 tok/s** (`+57.7%` vs `order_mode=1`) | **39.89 ms** | **34.83 ms** | **58.3 tok/s** |

On raw MoE kernel ceilings (`E=256, N=512, K=2048, top_k=8, W4S, M=4096 / R=32,768`), `sym_gather_qmm_nax` reaches **`29.36 TOPS`** (`2.34 ms` vs `43.87 ms` for `sym_gather_qmv`, **`18.7x` faster**), with an empirical M5 Pro crossover of `total_routes >= max(64, 2 * num_experts)`.

## Quickstart CLI

```bash
# Quantize any local BF16/FP16 MLX/HF model into GoMLX Symmetric Block-Integer
omlx quantize /path/to/bf16-model /path/to/out-w6s --preset w6s

# Available presets:
#   w8s          - Uniform W8S (GS=128, FWHT-128): >FP8 quality, max prefill
#   w6s          - Uniform W6S (GS=128, FWHT-128 + MSE clip): beats FP8 on quality, prefill, decode & RAM
#   hybrid_w8_w4 - W8S attention/dense/first+last + W4S MLP body
#   hybrid_w6_w4 - W6S attention/dense/first+last + W4S MLP body
#   moe_w8_w4    - W8S dense + W4S routed MoE experts (SymSwitchLinear + sym_gather_qmm_nax / sym_gather_qmv)
#   moe_w6_w4    - W6S dense + W4S routed MoE experts (SymSwitchLinear + sym_gather_qmm_nax / sym_gather_qmv)
#   w4s          - Uniform W4S (GS=128, FWHT-128 + MSE clip)
#   dense_w8s    - Hybrid MoE: convert dense Q8 layers to W8S, preserve Q4 routed MoE/PLE/vision
#   dense_w6s    - Hybrid MoE: convert dense Q8 layers to W6S, preserve Q4 routed MoE/PLE/vision
#   auto_45      - YAQA Fisher W4S/W6S/W8S knapsack + bit-aware GPTAQ (~4.5 bpw, 1.35 GB on LFM3)
#   auto_47      - YAQA Fisher W4S/W6S/W8S knapsack + bit-aware GPTAQ (~4.71 bpw, 1.39 GB Hybrid size)
#   auto_50      - YAQA Fisher W4S/W6S/W8S knapsack + bit-aware GPTAQ (~5.0 bpw)
#   auto_60      - YAQA Fisher W4S/W6S/W8S knapsack + bit-aware GPTAQ (~6.0 bpw)

# Optional flags:
#   --streaming         Stream safetensors shards directly without full-model RAM
#   --quantize-experts  Convert 3D SwitchLinear MoE experts to SymSwitchLinear
#   --hessian-refine    Run 4-stage direct-gradient GPTAQ + W4 foldable RMSNorm scaling + GPU CD/refit
#   --target-bpw 4.85   Adaptive YAQA Fisher bit-budget target in bits-per-weight
#   --no-preserve-mtp   Drop source MTP speculative head weights instead of preserving them

# Also available in the Admin Web UI under Models > Quantizer -> "GoMLX SymBlock (M5/M6 NAX)".

# Serve transparently with omlx (auto-detected via quantization_config.quant_method == "gomlx_sym_block_int")
omlx serve --model-dir /path/to/models
```

## Runtime Capabilities

- **Routed MoE Prefill & Decode (`SymSwitchLinear` + `_SymSwitchGLU` + `sym_gather_qmm_nax` / `sym_gather_qmv`):** Converts 3D `SwitchLinear` / `QuantizedSwitchLinear` experts into packed `W4S`/`W6S`/`W8S`. Decode/small-batch routes run `sym_gather_qmv`; prefill routes (`total_routes >= max(64, 2 * E)`) run a zero-host-sync GPU tile scheduler (`sym_moe_tile_scan`) feeding M5 Metal 4 NAX `INT8 x INT8 -> INT32` (`sym_gather_qmm_nax`). `_SymSwitchGLU` uses `order_mode=2` (gather-in, contiguous sorted-out for `up`/`gate`) and `order_mode=3` (contiguous-in, scatter-out for `down`) to eliminate `_gather_sort`/`_scatter_unsort` activation copies and run token-level Stage A once.
- **Producer Norm + Stage-A Fusion (`sym_rmsnorm_fwht_128`, `sym_rmsnorm_a8_stage_a`, `_SymRotMemo`):** Automatically rebases eligible decoder `nn.RMSNorm` instances to emit `(rot, plain)` on decode (`M < 9`) or `(plain, qa, sa)` directly in one Metal pass on prefill (`M >= 9`, `1.41x` faster than unfused on `[4096, 2048]`), while memoizing `(qa, sa)` across sibling projections (`q/k/v`, `gate/up`, shared+routed MoE) and memoizing GPU MoE tile schedules across `up`/`gate`/`down`.
- **Speculative Verify (`M = 1..15`) Tuning:** `M = 1..4` uses branchless vectorized `sym_qmv_tile` (`ROWS = M`), `M = 5..8` uses single-pass lossless A16 `sym_qmv_verify8` (`ROWS = 8, kRps = 2`), and `M >= 9` switches to single-pass M5 NAX `sym_qmm_t_nax` (`LFM3-1.7B W8S`: `V4 = 9.67 ms`, `V8 = 10.70 ms`, `V12 = 10.72 ms`).
- **Imatrix & Hessian Coordinate-Descent Refinement (`compute_block_hessian` + `pack_sym_weights`):** Supports diagonal imatrix weighting and per-128-block rotated Gram matrix coordinate descent (`_hessian_refine_codes`), monotonically lowering quadratic output error `Tr((W - Wq) H (W - Wq)^T)`.
- **Streaming Conversion, MTP Preservation, Strict Loading & LoRA:** `quantize_checkpoint_streaming` converts BF16/FP16 and MLX-quantized checkpoints shard-by-shard with live progress and cooperative cancellation; `preserve_mtp=True` preserves source `mtp.*` speculative head weights across both streaming and in-memory saves; `load_sym_block_int_model` validates parameter keys strictly (`strict=True`); `lora_adapters.apply_adapter` attaches PEFT/MLX LoRA adapters directly to `SymBlockLinear` (automatically releasing producer norm/`SwitchGLU` fusion via `release_wrapped`) and cleanly refuses `SymSwitchLinear`.

## Formal Verification

`tests/formal/test_formal_math_api_invariants.py` and `tests/formal/test_formal_live_conformance.py` verify the symmetric block-integer format and kernel contracts with Z3:

- **BitVec32 pack/unpack bijectivity (`INV-Q1`):** Proves exact 32-bit `BitVec` `pack_sym_weights <-> sym_decode_quad` (`sym_int.metal`) bijectivity across 16-element blocks for `W4S` (`[-8, 7]` in `(w0, w1)`) and `W6S` (`[-32, 31]` split 4+2 in `(w0, w1, w2)`), alongside `W8S`'s direct `int8` byte layout (`as_type<char4>`).
- **128-variable Real `FWHT-128` involution and isometry (`INV-Q3`):** Models all 7 butterfly stages of `sym_fwht_128_in_reg` (3 intra-lane register stages plus 4 `simd_shuffle_xor` stages across `lane16` with masks `1, 2, 4, 8`) over 128 Z3 `Real` variables, proving `fwht(fwht(x)) == 128 * x` and `dot(fwht(x), fwht(w)) == 128 * dot(x, w)`.
- **`sym_dequant` strided-input contiguity (`BUG-Q1`, `INV-Q4`):** Exhibits the pre-fix counterexample on non-contiguous slices (`pw[::2]`) and proves that enforcing `contiguous(..., allow_col_major=false, stream)` in `sym_dequant` (`sym_int.cpp`) together with `sym_row_contiguous` and `N % 64 == 0, K % 128 == 0` keeps weight indexing and NAX `float4` `sa` loads strictly in bounds.
- **`sym_gather_qmv` & `sym_rmsnorm_fwht_128` bounds (`INV-Q19`):** Proves in-bounds expert/route/output indexing across all `bits in {4, 6, 8}`, safe OOB expert zeroing, and unique full coverage of every 128-element block in `sym_rmsnorm_fwht_128`.
- **Hessian coordinate-descent monotonicity (`INV-Q20`):** Proves every accepted code step `dw * (H_jj * dw - 2 * grad_j) < 0` with `H_jj > 0` strictly lowers the quadratic output objective.
- **`sym_moe_tile_scan` & `sym_gather_qmm_nax` bounds (`INV-Q21`):** Proves the inductive `max_tiles <= min(R, R/32 + E + 1)` upper bound across all `E + 1` expert/OOB buckets and proves in-bounds weight, `qa`, `sa`, and output indexing for all `bits in {4, 6, 8}`.
- **`sym_qmv_verify8` & `sym_rmsnorm_a8_stage_a` bounds (`INV-Q22`):** Proves in-bounds weight/scale/activation/output indexing for `ROWS=8, kRps=2` speculative verify tiles across arbitrary `M >= 5, N >= 1, K % 128 == 0`, plus non-negative `sa` and exact `qa`/`sa` bounds for fused RMSNorm+Stage-A.
- **Full-`H` scale refit & knapsack budget (`INV-Q23`):** Proves every accepted block scale update `ds * (ds * den - 2 * num) < 0` with PSD `H_gg` strictly reduces `Tr(E H E^T)` and proves greedy sensitivity-knapsack upgrades never exceed the target byte budget or escape `{4, 6, 8}` bits.
- **Direct-gradient GPTAQ, foldable RMSNorm & multi-step knapsack (`INV-Q24`):** Proves exact algebraic descent of direct-gradient asymmetric coordinate steps `delta * (H_jj * delta + 2 * r_j) < 0` without inverting `H`, proves exact equivalence `(W * s) * ((gamma / s) * x_hat) == W * (gamma * x_hat)` for `s in [0.25, 4.0]`, and proves budget conservation across `+2`-bit (`4->6`, `6->8`) and direct `+4`-bit (`4->8`) rate-distortion knapsack upgrades.

## Implementation Files

- Metal kernels: `omlx/custom_kernels/quant_matmul/csrc/sym_int.metal`, `omlx/custom_kernels/quant_matmul/csrc/sym_int_nax.metal`
- C++ MLX primitives & bindings: `omlx/custom_kernels/quant_matmul/csrc/sym_int.h`, `omlx/custom_kernels/quant_matmul/csrc/sym_int.cpp`, `omlx/custom_kernels/quant_matmul/csrc/bindings.cpp`
- Python runtime, packer, checkpoint saver/loader: `omlx/sym_block_int.py`
- Loader & CLI integration: `omlx/utils/model_loading.py`, `omlx/cli.py`
- Tests: `tests/test_sym_block_int.py`
- Formal verification: `tests/formal/test_formal_math_api_invariants.py`, `tests/formal/test_formal_live_conformance.py`
