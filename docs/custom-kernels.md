# Custom kernels

oMLX has optional native Metal kernels in `omlx/custom_kernels`. They make some models faster. If a kernel is not built, the model uses the normal MLX path instead. That path works but can be much slower and use more memory.

## Which installs have them

| Install | Kernels |
|---|---|
| macOS app (DMG) | included |
| Homebrew | only with `--with-custom-kernel` |
| `make install`, `make dev` | built |
| `make install-no-kernels`, `pip install -e .` | not built |

Building them needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

## Layout

Kernels are grouped by what they do, not by model.

```
omlx/custom_kernels/
  attention/       attention kernels
  sparse_index/    indexer and top-k kernels
  quant_matmul/    quantized matmul kernels, ANE offload
  lowbit/          T5 ternary kernels
  oqh/             oQh rotated row-scale weights
  moe_staging/     MoE offload read buffers (native part is in quant_matmul)
  include/omlx/    shared C++ helpers
  _loader.py       loads each extension
  nax.py           M5 tensor unit (NAX) check
```

| Package | What goes here | Used by |
|---|---|---|
| `attention` | attention over KV (sparse, block-mask, FA-256, decode SDPA) | GLM, DeepSeek V4/V4.1, Qwen3.5/3.6, Qwen4, Hy4 |
| `sparse_index` | choosing which KV blocks to attend to (indexer scores, top-k) | GLM, DeepSeek V4, Qwen4, MiniMax M3, Hy4 |
| `quant_matmul` | matmuls on quantized weights (`affine_qmm`, `oq_a8` single-pass vectorized Stage A & `cb`-folded Q8 `GS=64/128` NAX, GoMLX symmetric block-integer `sym_int` / `sym_int_nax` `W8S`/`W6S`/`W4S` `GS=128` with fused `FWHT-128` & `sym_qmv`), MoE combine, ANE offload | Qwen3.5/3.6, Qwen4, LFM3, GLM, DeepSeek V4/V4.1, MiMo, K2, MiniMax M3, Hy4, any `gomlx_sym_block_int` checkpoint |
| `lowbit` | T5 (base-3 ternary) weights; 1-bit and 2-bit affine run on stock MLX | Bonsai T5 checkpoints |
| `oqh` | oQh weights: row-scale GEMV and gather GEMV, and the norm / activation kernels that also write the Hadamard-rotated input | oQh checkpoints (Qwen3.5/3.6/3.8, Flash-Next, GLM-5.3, DeepSeek V4.1, Hy4, ERNIE 5.5) |

Each package has:

- `fast.py`: the Python functions to call.
- `csrc/`: the C++ and Metal source.
- `_ext*.so` and `omlx_<package>_kernels.metallib`: the build output.

ANE offload is off by default. See [Qwen ANE/GPU prefill](experimental/qwen35_ane_prefill.md).

Some kernels are not in this directory. Small JIT kernels (`mx.fast.metal_kernel`) live next to the model code in `omlx/patches`. They compile at runtime and need no build. Common Metal header expansion, kernel compilation caching, NAX/SDPA hooks, and shared attention/top-k MSL builders (`read_mlx_headers`, `read_quantized_primitives`, `get_or_compile_kernel`, `build_nax_sparse_mla_512`, `build_nax_dsplit_attention`, `build_sdpa_pass2_source`, `TOPK_ARGMAX_MSL`, `install_sdpa_hook`) are consolidated in `omlx/patches/_shared_metal.py`. In `omlx/patches/m5_gather_qmm.py`, `_nax_rows_ok` sets the sorted-RHS NAX gather crossover to `rows > 128` (with `rows // E >= 4`), keeping `M=16..128` on MLX's single-kernel path for up to `2.9x` faster execution on M5 Pro.

## Build

```bash
make kernels
```

This removes old builds, builds every package and checks that each one loads.

- Build output is not in git. A new checkout or worktree needs its own `make kernels`.
- Run `make kernels` again after you change anything in `csrc/`.
- The M5 (NAX) kernels are built only with macOS SDK 26.2 or newer.

## Check what loaded

```bash
python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
```

The same data is in `GET /api/status` under `custom_kernels`.

## How loading works

- If a package is not built, its kernels are skipped and the model uses MLX.
- If a build fails to load, the server log shows a warning.
- Code checks `fast.has_symbol(name)` before it uses a kernel.

## Adding a kernel

1. Put it in the package that matches what it does.
2. Name it after what it does, not after a model.
3. Add the source to `csrc/`, bind it in `csrc/bindings.cpp` and list it in `setup.py`.
4. Add a wrapper in `fast.py`.
5. Call it from the model patch only when `has_symbol()` is true.
6. Add a test that compares it with MLX and skips when the kernel is missing.

A wrapper in `fast.py` and its caller look like this:

```python
# quant_matmul/fast.py
def my_qmm(x, w, *, stream=None):
    if _ext is None or not hasattr(_ext, "my_qmm"):
        raise RuntimeError("my_qmm native kernel is unavailable")
    return _ext.my_qmm(x, w, **_native_stream_kwargs(stream))


# model patch
from omlx.custom_kernels.quant_matmul import fast

if fast.has_symbol("my_qmm"):
    y = fast.my_qmm(x, w)
else:
    y = mx.matmul(x, w)
```

## Testing

CI does not build the kernels, so kernel tests skip there. Run them on a Mac after `make kernels`. Test NAX paths on an M5.

## Verified invariants and fixes

Formal Z3 SMT proofs and live conformance checks in `tests/formal/test_formal_math_api_invariants.py` and `tests/formal/test_formal_live_conformance.py` verify the following kernel fixes and bounds:

- `omlx/custom_kernels/lowbit/csrc/t5_quantized.h` (`t5_qmv` / `qmv_fast_t5_impl`): templated `T5Vec4Load<T>` activation loads (`half`, `bfloat16_t`, `float`) fix `bfloat16`/`float32` corruption from the prior unconditional `packed_half4` bitcast (which misread `bfloat16` `1.0` `0x3F80` as FP16 `1.875`; `BUG-Q4`, `INV-Q13`).
- `omlx/custom_kernels/lowbit/csrc/lowbit_qmv.cpp` (`t5_qmv_wide` / `dispatch_qmv_t5`): `M <= 0 || N <= 0` guards prevent `M == 0` division-by-zero / empty-batch dispatch, and `M == 1` routes to `dispatch_qmv_fast_t5` so `t5_qmv_wide` only selects valid `nv in {2, 3, 4, 5}` kernels (`BUG-Q5`, `INV-Q14`), alongside `validate_t5_inputs` and row-contiguous weight/scale enforcement.
- `omlx/custom_kernels/quant_matmul/csrc/sym_int.cpp` (`sym_dequant`): enforces `N > 0 && K > 0` and row-contiguity via `contiguous(..., allow_col_major=false, stream)` for strided slices such as `pw[::2]`, matching the `sym_row_contiguous` checks on `sym_fwht_128`, `sym_a8_stage_a`, `sym_qmm_t_nax`, and `sym_qmv` (`BUG-Q1`, `INV-Q4`).
- `omlx/custom_kernels/quant_matmul/csrc/oq_a8.cpp` (`oq_a8_qmm_t`): enforces exact `[K/64, M]` (`[G, M]`) 2D shape checks for `Ra` (and `Sa` when `act_mode != 0`), rejecting `layout=0` `[M, G]` metadata when `M != G` (`BUG-Q3`, `INV-Q11`).

## Troubleshooting

- After the kernel files move, run `make clean-kernels` and then `make kernels`.
- If a package shows `available: False`, read its `import_error`.
