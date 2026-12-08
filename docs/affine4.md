# Affine4 KV cache

Affine4 is an optional signed 4-bit cache format for standard full-attention
layers. It maximizes context capacity while retaining native cache types for
recurrent and sliding-window layers. Affine4 decode uses a packed Metal TensorOps
attention kernel, with a portable MLX attention path on systems without TensorOps
and for unsupported shapes. No custom extension build or environment variable is
required.

Enable **KV cache compression** under **Model settings → Memory Saving**, then
select **Affine4 (4-bit)** under **Format**. The
setting takes effect after engine reload:

```json
{
  "turboquant_kv_enabled": true,
  "turboquant_kv_scheme": "affine4",
  "turboquant_kv_bits": 4
}
```

Existing setting names are retained for configuration compatibility. Affine4,
[Affine8](affine8.md), and TurboQuant are distinct formats; changing format
reloads the engine and invalidates incompatible cached prefixes.

## Coverage and lifecycle

Cache conversion depends on attention and cache interfaces, without a model-name
allowlist or fixed query/KV head counts. Standard MHA, MQA, and GQA layers use
Affine4. Recurrent and sliding-window layers in hybrid models retain native
caches. MLA and composite caches that expose tensors directly remain ineligible,
matching existing quantized-cache restrictions.

TensorOps attention covers decode and verification queries of up to 24 rows,
head dimensions divisible by 32 through 512, and attention sinks. Grouped query
rows that do not fit one launch run as several launches. Other dimensions and
longer queries use portable MLX attention. Boolean and additive masks retain
their meaning.

New full-attention KV is compressed during each layer's prefill update, so cold
prefill never requires complete native KV history. Portable attention evaluates
the layer output once when the unpacked K/V workspace reaches 4 MiB, bounding
unpacked KV lifetime across layers while avoiding syncs on small decode calls.
Long portable queries also run in bounded query blocks. The last full-attention
layer remains native by default under `turboquant_skip_last`.

Snapshots record format, seed, and original K/V dimensions. Prefix and SSD
restores preserve packed state without requantization. Restored prefixes, normal
prefill, SpecPrefill sparse continuation, and decode all retain selected format.
Malformed metadata or incompatible block chains cause a cache miss.

Keys and values use independent deterministic orthogonal rotations. Signed 4-bit
codes are packed into `uint32` words with one float32 scale per token/head vector.
For head dimension 256, one Affine4 K or V vector occupies 132 bytes, compared
with 512 bytes in float16. Retained native layers reduce whole-model compression.
Affine4 is lossy: generated text can differ from native KV, TurboQuant, or
Affine8, and prefill chunk size can affect output.

## Format comparison

Apple M5 Pro, 48 GiB; Qwen3.8-27B-oQ4e-mtp; 8,192 prompt tokens; 128
generated tokens; 2,048-token cold-prefill chunks; greedy decode with termination
tokens suppressed; speculation and ANE disabled. Identical model weights and
prompts were used. Each format ran twice in forward/reverse order; throughput is
arithmetic mean and memory is maximum active MLX allocation.

| KV format | Prefill tok/s | Decode tok/s | Peak active MLX GiB | K/V storage at head dim 256 |
|---|---:|---:|---:|---:|
| Native BF16 | 467.0 | 16.0 | 18.692 | 512 B/vector |
| TurboQuant4 | 465.8 | 15.5 | 18.692 | format-dependent packed codebook |
| Affine4 | 456.1 | 16.1 | 18.345 | 132 B/vector |
| Affine8 | 459.8 | 15.9 | 18.462 | 260 B/vector |

Peak memory includes model weights and prefill transients, not only KV storage.
These focused local measurements show representative tradeoffs, not confidence
intervals or universal speedups.

Qwen3.8-27B-oQ4e-mtp with a 32,767-token prompt, 2,048-token chunks and 128 greedy tokens, every full-attention layer compressed, one run per format starting below 45 °C. Throughput is tok/s. Peak is MLX active memory above the weights during prefill.

| KV format | M3 Ultra prefill | M3 Ultra decode | M5 Max prefill | M5 Max decode | Prefill peak | Full-attention KV |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 | 407.2 | 28.7 | 729.8 | 26.1 | 4.66 GiB | 2.00 GiB |
| Affine4 | 397.9 | 25.7 | 699.0 | 25.5 | 3.19 GiB | 0.52 GiB |
| Affine8 | 398.1 | 26.1 | 696.7 | 25.6 | 3.68 GiB | 1.02 GiB |

## Long-context quality check

A paired 13,235-token passkey retrieval check used same Qwen3.8 weights, prompt,
greedy decoding, and cold incremental prefill for every format. Chunk sizes 512
and 2,048 were tested in forward and reverse format order. Native BF16,
TurboQuant4, Affine4, and Affine8 all returned `ZXQJ-4827` exactly: 8/8 successful
runs. This focused check exercises information near prompt start across long
filler; it does not establish general semantic quality or long-context accuracy.

## Performance and verified invariants

- **Fallback single-`mx.eval` (`omlx/affine4.py`):** `Affine4KVCache.attention` drops the unconditional double-eval `mx.array(output)` leaf copy in favor of a single `mx.eval(output)` when `rotated_keys.nbytes + rotated_values.nbytes >= 4 * 1024 * 1024`, reducing fallback attention latency on M5 Pro from `12.53 ms` to `1.14 ms` (**11.0x**).
- **Host-mirrored batch metadata and lazy imports (`omlx/turboquant_kv.py`, `omlx/affine4.py`):** `BatchTurboQuantKVCache` and `BatchAffine4KVCache` mirror `_left_padding_host`, `_offset_host`, `_right_padding_host`, and `_phys_end` on the host to eliminate GPU syncs on control paths, alongside lazy module imports in `omlx/turboquant_kv.py` (`_ensure_deps`). Measured speedups: **56.5x** faster `extract()`, **143.3x** faster `make_mask()`, and **53.1x** faster cold import.
- **Z3 sign-extension proof (`INV-Q6`):** `tests/formal/test_formal_math_api_invariants.py` proves `((uint32(c) & mask) ^ sign) - sign == c` over 32-bit `BitVec` for all signed 4-bit (`[-8, 7]`) and 8-bit (`[-128, 127]`) affine codes (alongside `INV-Q7` scale/code bounds and `INV-Q8` TensorOps `block_scale` zero guard and FP16 accumulator headroom `< 65504`).
- **`_infer_packed_head_dim` fix (`BUG-Q2`, `INV-Q9`):** `_infer_packed_head_dim` in `omlx/turboquant_kv.py` corrects `(packed_width * 32) // bits` overestimation for non-divisible packed widths (e.g., `bits=2, head_dim=72` with `packed_width=5` now returns `72` instead of `80`), and `meta_state` stores explicit `_head_dim` directly.
- **Non-negative `_phys_end` in `filter()` (`INV-Q9`):** When `BatchTurboQuantKVCache.filter()` strips shared `min_left_pad > 0`, it clamps `self._phys_end = max(0, self._phys_end - min_left_pad)`. Z3 proves `phys_end_f >= 0` and `lp_f[b] + off[b] == re_f[b] <= phys_end_f` for all kept rows.
