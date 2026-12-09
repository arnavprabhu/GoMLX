<p align="center">
  <img alt="GoMLX" src="docs/images/gomlx-logo.png" width="140">
</p>

<h1 align="center">GoMLX</h1>
<p align="center"><b>Faster, smaller, sharper local AI on Apple Silicon (M1–M6, built for M5 &amp; M6 NAX).</b><br>A speed-focused fork of <a href="https://github.com/jundot/omlx"><b>jundot/omlx</b></a> with custom Metal 4 NAX integer kernels, Hadamard block-integer models, and Qwen4/DFlash2 optimizations.</p>

<p align="center">
  <a href="https://huggingface.co/arnavprabhu"><img src="https://img.shields.io/badge/🤗%20Models-arnavprabhu%2FGoMLX-f59e0b?style=for-the-badge" alt="HuggingFace Models"></a>
  <a href="#which-model-should-i-download"><img src="https://img.shields.io/badge/Up%20to-37%25%20Faster%20Prompts-10b981?style=for-the-badge" alt="37% Faster Prompts"></a>
  <a href="docs/SYM_BLOCK_INT.md"><img src="https://img.shields.io/badge/Deep%20Dive-Technical%20Spec-0ea5e9?style=for-the-badge" alt="Technical Spec"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon%20(M1--M6)-black?logo=apple" alt="Apple Silicon">
  <a href="https://github.com/jundot/omlx"><img src="https://img.shields.io/badge/forked%20from-jundot%2Fomlx-informational" alt="Forked from jundot/omlx"></a>
</p>

<p align="center">
  <a href="#why-gomlx">Why GoMLX</a> ·
  <a href="#which-model-should-i-download">Download Models</a> ·
  <a href="#what-do-the-format-names-mean">Formats Explained</a> ·
  <a href="#what-do-the-numbers-actually-mean">Metrics Explained</a> ·
  <a href="#install">Install</a> ·
  <a href="#acknowledgments">Credits</a>
</p>

---

> **Credit to upstream oMLX:** GoMLX is built on top of **[jundot/omlx](https://github.com/jundot/omlx)** (Apache 2.0) by [Jun Kim](https://omlx.ai/me) and contributors. All of the core server, admin dashboard, macOS menu-bar app, and hot/SSD KV caching come from `jundot/omlx`.

## Why GoMLX?

Most compressed AI models on Mac today use **FP8** or **standard 4-bit** formats that leave speed, memory, or accuracy on the table:
- **On Apple M5**, there is no native FP8 hardware, so FP8 models have to unpack back to 16-bit math on the fly — slowing down prompt processing while still using 8-bit memory.
- **On Apple M6**, native FP8 hardware narrows the prompt-speed gap, but **typing speed (decode) is still memory-bandwidth bound** and **symmetric block-integer + Hadamard rotation still delivers sharper accuracy** (`99.3%` vs `97.3%`) and **19–32% less RAM** (`W6S` / `Hybrid`).
- **Standard 4-bit models shrink memory**, but often lose accuracy on code, reasoning, and long documents.

**GoMLX fixes this across M1–M6** (with automatic Metal 4 NAX hardware acceleration on **M5 and M6**). What you actually feel when using it:
- **Way less waiting on long prompts:** Pasting a codebase, PDF, or huge chat history processes **25–37% faster**.
- **Faster typing speed:** Responses stream noticeably faster — up to **149 words/tokens per second** on a 35B model.
- **Less RAM, higher quality:** Our 6-bit models take **19% less memory** than Apple/MLX's own FP8 *while being both faster and more accurate*.

---

## Which Model Should I Download?

All models are ready to drop straight into `omlx serve` — no manual config needed:

| Model | Best For | Size | What It Feels Like (64 GB M5 Pro) |
|---|---|---:|---|
| [**`Qwen4-35B-A3B-GoMLX-W8S-Q4`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-W8S-Q4) | Heavy coding, vision & 128K-token docs (64 GB Mac) | **35.1 GB** | Reads 32K tokens in **8.9 sec**, types up to **149 tok/s**, **100% recall** at 128K |
| [**`LFM3-1.7B-GoMLX-W6S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W6S) | **Best everyday small model** (beats FP8 at everything) | **1.65 GB** | **+25% faster reading**, **+15% faster typing** (`129 tok/s`), **19% less RAM**, sharper than FP8 |
| [**`LFM3-1.7B-GoMLX-W8S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W8S) | Maximum accuracy (virtually identical to uncompressed) | **2.01 GB** | **99.3% identical** to full-size model, **+37% faster reading** (`9,570 tok/s`) |
| [**`LFM3-1.7B-GoMLX-Hybrid-W6-W4`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-Hybrid-W6-W4) | Smallest footprint & snappiest typing | **1.39 GB** | **32% less RAM** than FP8, **146 tok/s** typing, much smarter than standard 4-bit |

---

## What Do the Numbers Actually Mean?

AI benchmark tables throw around a lot of jargon. Here is what each metric means in plain English — and why it matters to you:

- **Reading Speed (Prefill / `tok/s`)** — How fast the model digests what you send it (your prompt, pasted files, or conversation history) *before* it writes the first word.
  - *Why you care:* If you use local AI with coding tools like Claude Code or paste big documents, slow reading speed means staring at a blank screen. At **3,600 tok/s**, a 32,000-token codebase finishes loading in **under 9 seconds** (and follow-up messages hit cache in **0.34 seconds**).
- **Typing Speed (Decode / `tok/s`)** — How fast the answer streams onto your screen.
  - *Why you care:* Most people read at ~5–8 tokens/sec. At **100–150 tok/s**, full files and multi-paragraph answers appear almost instantly.
- **Exact Word Match (Top-1 Agreement %)** — How often the compressed model picks the *exact same next word* as the huge uncompressed original.
  - *Why you care:* Higher means the model keeps its original intelligence, coding accuracy, and tone instead of getting "sloppy" from compression. **98–99%+** feels virtually indistinguishable from the full-size model.
- **Long-Context Recall (Needle Test)** — We hide 3 random secret codes at the start, middle, and end of a massive 128,000-token document and ask the model to retrieve all three.
  - *Why you care:* Bad quantization breaks long memory first. **3/3 exact recall at 128K** proves the model stays sharp even with huge codebases or long chats.
- **Weight Size & Peak RAM (GB)** — How much disk space and unified Mac memory the model needs.
  - *Why you care:* Every gigabyte saved stays free for your browser, IDE, and longer chat context without macOS swapping to SSD.

---

## What Do the Format Names Mean?

GoMLX checkpoints are built from a family of zero-point-free, block-Hadamard (`FWHT-128`, `GS=128`) integer formats that all decode straight into `int8` on Apple Silicon (and run natively on M5/M6 Metal 4 NAX `INT8 × INT8 -> INT32` tensor units).

Each name follows a simple pattern: **`W<bits><type>`**, where **`W<bits>`** is the payload bit width per weight (all formats add `+0.125 bpw` for one FP16 scale per 128 weights, with no zero-point/bias overhead):

- **`S` — Symmetric Uniform:** evenly spaced signed integers (fastest at 4/6/8-bit where uniform steps are already fine-grained).
- **`N` — Non-Uniform (Lloyd-Max):** Gaussian-optimal lookup levels. Because `FWHT-128` rotation turns every 128-weight block into a near-exact bell curve, placing more levels near zero and fewer in the tails dramatically reduces quantization error at 2–5 bits for the exact same file size.
- **`V<d>` — `d`-Dimensional Vector Quantization (VQ):** encodes `d` rotated weights together as one L0-cached half-normal `int8` magnitude vector plus `d` sign bits, beating scalar quantization at ultra-low bit widths (2–3 bpw) while staying hardware-friendly.

| Format | Effective Size (`bpw`) | Encoding | Gaussian SQNR ↑ | Typical Role |
|---|---:|---|---:|---|
| **`W2N`** | `2.125` | 2-bit scalar, 4-level Lloyd-Max (`{-10,-3,3,10}`, SWAR decode) | `9.2 dB` | Ultra-low-bit baseline |
| **`W2V8`** | `2.125` | 2-bit **8D VQ** (`256` 8D centroids + 8 sign bits) | `10.3 dB` | Least-sensitive MLP/expert tensors in `v4_2bpw` |
| **`W25V4`** | `2.625` | 2.5-bit **4D VQ** (`64` 4D centroids + 4 sign bits) | `13.0 dB` | Mid-sensitivity tensors in `v4_2bpw` |
| **`W3N`** | `3.125` | 3-bit scalar, 8-level Lloyd-Max | `15.0 dB` | Scalar 3-bit fallback |
| **`W3V4`** | `3.125` | 3-bit **4D VQ** (`256` 4D centroids + 4 sign bits, 1 KB L0 LUT) | `16.1 dB` | Workhorse 3-bit tier in `v4_2bpw` (beats `W3N` at identical size) |
| **`W4S`** | `4.125` | 4-bit symmetric uniform (`-8..+7`) | `19.8 dB` | Fastest 4-bit uniform kernel |
| **`W4N`** | `4.125` | 4-bit scalar, 16-level Lloyd-Max | `21.0 dB` | Lower-sensitivity tensors in `v4_4bpw` / sensitive tensors in `v4_2bpw` |
| **`W5N`** | `5.125` | 5-bit scalar, 32-level Lloyd-Max (`int8` in `[-127..127]`) | `27.2 dB` | **Workhorse tier in `v4_4bpw`** (4× lower MSE than `W4N`, matches Q5 at `5.125 bpw`) |
| **`W6S`** | `6.125` | 6-bit symmetric uniform (`-32..+31`) | `31.9 dB` | High-sensitivity attention, shared experts, `lm_head` & standalone `w6s` |
| **`W8S`** | `8.125` | 8-bit symmetric uniform (`-128..+127`) | `43.8 dB` | Near-lossless `v4_8bpw` and most-sensitive attention projections |

> **Mixed-precision presets (`v4_2bpw`, `v4_4bpw`, `v4_8bpw`):** You do not have to pick these per layer by hand. GoMLX's YAQA KL-Fisher profiler measures each layer's true output-distribution sensitivity and automatically mixes these formats under a fixed byte budget, then refines every layer with 4-stage asymmetric GPTAQ + GPU coordinate descent. See [docs/SYM_BLOCK_INT.md](docs/SYM_BLOCK_INT.md) for the full specification.

---

## Quick Comparison (Apple M5 Pro, 64 GB)

### Small Model (`LFM3-1.7B`) — GoMLX vs Standard MLX Formats

| Model | Accuracy (Exact Match) ↑ | Reading Speed (4K) ↑ | Typing Speed ↑ | Size ↓ |
|---|---:|---:|---:|---:|
| Uncompressed Original (`BF16`) | 100.0% | 7,455 tok/s | 74.7 tok/s | 3.46 GB |
| Standard MLX `MXFP8` | 97.3% | 6,992 tok/s | 112.7 tok/s | 2.04 GB |
| [**GoMLX `W6S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W6S) *(Recommended)* | **98.1%** | **8,727 tok/s** (`+25%`) | **129.3 tok/s** (`+15%`) | **1.65 GB** (`-19%`) |
| [**GoMLX `W8S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W8S) *(Near-Lossless)* | **99.3%** | **9,570 tok/s** (`+37%`) | 112.1 tok/s | 2.01 GB |
| [**GoMLX `Hybrid W6/W4`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-Hybrid-W6-W4) *(Smallest)* | **96.0%** | **9,079 tok/s** (`+30%`) | **146.2 tok/s** (`+30%`) | **1.39 GB** (`-32%`) |
| Standard MLX 4-bit (`Q4`) | 94.0% | 7,409 tok/s | 161.3 tok/s | 1.35 GB |

### Big Coding / Vision Model (`Qwen4-35B-A3B`) — Live Server Speed

| Setup | Typing Speed (1 user) ↑ | Reading 32K Tokens ↑ | 128K Memory Recall | Cold Startup ↓ |
|---|---:|---:|---|---:|
| Stock Baseline (no custom kernels) | 78.6 tok/s | 2,656 tok/s (`12.0 s`) | — | 11.1 s |
| [**`Qwen4-35B-A3B-GoMLX-W8S-Q4`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-W8S-Q4) + DFlash2 | **106–149 tok/s** | **3,600 tok/s** (`8.9 s`) | **3/3 exact** (`47.2 GB` peak RAM) | **10.2 s** |

<details>
<summary><b>Under the Hood: Full Technical Benchmarks, Kernel &amp; Runtime Optimizations (for developers)</b></summary>

### How It Works
- **Symmetric Block-Integer (`W8S` / `W6S` / `W4S`, `GS=128`):** Zero bias metadata, zero activation code sums (`Ra`), exact `INT32` accumulation across 8 Metal 4 NAX steps (`51.0 TOPS` `W8S`, `45.7 TOPS` `W4S`, `42.2 TOPS` `W6S` vs `30.5 TFLOPS` BF16/FP8-dequant ceiling on a 20-core M5 Pro).
- **Fused in-register `FWHT-128`:** Orthonormal 128-point Fast Walsh-Hadamard rotation runs directly in registers inside Stage A (`0.305 ms` on `[8192, 2048]`) and inside the multi-row lossless A16 decode GEMV (`sym_qmv_tile`), smearing outliers across each 128-element block (cutting `W4S` KL-divergence by `6.7×`).
- **Qwen4 & DFlash2 engine optimizations:** Single-pass vectorized `oq_a8` Stage A (`0.73 -> 0.17 ms`), `cb`-folded Q8-A8 (`46.9 TOPS`) + `GS=128` support, zero-copy stacked projection launches across GDN/QSA/`shared_expert`, language-adaptive pruned DFlash2 draft `lm_head`, and QSA KV cache reserve fix.
- **Quantize your own models:** `omlx quantize <model> <out> --preset w6s|w8s|hybrid_w6_w4|hybrid_w8_w4|w4s|dense_w8s|dense_w6s` (see [docs/SYM_BLOCK_INT.md](docs/SYM_BLOCK_INT.md)).

### Full `LFM3-1.7B` Metrics (PPL & KL-Divergence vs BF16)

| Format | PPL ↓ | KL vs BF16 ↓ | Top-1 Match ↑ | Prefill 4K ↑ | Decode `c1` ↑ | Size ↓ |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (reference) | 2.154 | 0.00000 | 100.0% | 7,455 tok/s | 74.7 tok/s | 3.46 GB |
| Native MLX `MXFP8` (E4M3, `GS=32`) | 2.170 | 0.00842 | 97.3% | 6,992 tok/s | 112.7 tok/s | 2.04 GB |
| GoMLX `W8S` (`GS=128 + FWHT-128`) | **2.148** | **0.00102** (`8.3×` lower) | **99.3%** | **9,570 tok/s** | 112.1 tok/s | 2.01 GB |
| GoMLX `W6S` (`GS=128 + FWHT-128 + Clip`) | **2.173** | **0.00530** (`1.6×` lower) | **98.1%** | **8,727 tok/s** | **129.3 tok/s** | **1.65 GB** |
| GoMLX `Hybrid W8/W4` (`FWHT-128 + Clip`) | 2.194 | 0.03509 | 96.1% | **9,373 tok/s** | **140.3 tok/s** | 1.50 GB |
| GoMLX `Hybrid W6/W4` (`FWHT-128 + Clip`) | 2.203 | 0.03553 | 96.0% | **9,079 tok/s** | **146.2 tok/s** | **1.39 GB** |
| MLX Affine Q4 (`GS=64`) | 2.200 | 0.06885 | 94.0% | 7,409 tok/s | 161.3 tok/s | 1.35 GB |

### Full `Qwen4-35B-A3B` Server Metrics (64 GB M5 Pro, `powermode=2`)

| Configuration | `c1` Decode | `c4` Agg. | Prefill 4K | Prefill 32K | 64K / 128K Needles | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`oQ4e-mtp`, no kernels / no DFlash2) | 78.6 tok/s | 150.2 tok/s | 2,658 tok/s | 2,656 tok/s | — | 40.8 GB |
| GoMLX Lossless (`oQ4e-mtp` + DFlash2 + QSA fix) | 111.4 (greedy) | 168.4 tok/s | 3,096 tok/s | 3,085 tok/s | 3/3 @ 2,657 tok/s (`48.0s`) | 40.8 / 46.2 GB |
| GoMLX M5 INT8 NAX (`oQ4e-mtp` + A8 prefill) | 113.8 (142.2 peak) | 175.2 tok/s | 3,568 tok/s | 3,577 tok/s | 3/3 @ 3,051 tok/s (`41.8s`) | 40.8 / 46.2 GB |
| `Qwen4-35B-A3B-GoMLX-W8S-Q4` (`260 W8S + Q4 MoE`) | 106.3 (**149.0 peak**) | 163.7 tok/s | **3,581 tok/s** | **3,600 tok/s** | 3/3 @ **3,303** (64K) / 2,993 (128K, `41.6s`) | 40.8 / 47.2 GB |

### Runtime, Cache &amp; Startup Optimizations (Apple M5 Pro)

| Area / Symbol | Before → After | Speedup |
|---|---|---:|
| SSD cache LRU scan (`omlx/cache/paged_ssd_cache.py`) | `85.56 ms -> 0.070 ms` | **1,222.3x** |
| `BatchTurboQuantKVCache.make_mask` (`omlx/turboquant_kv.py`) | `1.29 ms -> 0.009 ms` | **143.3x** |
| `BatchTurboQuantKVCache.extract` (`omlx/turboquant_kv.py`) | `11.25 ms -> 0.199 ms` | **56.5x** |
| Cold import: `import omlx.turboquant_kv` | `1,863.6 ms -> 35.08 ms` | **53.1x** |
| Cold import: `import omlx.engine.tts` | `3,658 ms -> 89.5 ms` | **40.9x** |
| Cold import: `import omlx.scheduler` | `1,540 ms -> 117.1 ms` | **13.2x** |
| Prefix cache 128K cold miss | — | **27.3x** |
| Prefix index build ($O(B^2) \to O(B)$, `B=8192`) | — | **26.4x** |
| Batched SSD save/restore | — | **3.1x–4.9x** |
| `ToolCallStreamFilter.feed` code/prose fast-path | — | **22.3x** |
| `Affine4KVCache.attention` fallback | — | **11.0x** |
| `scheduler._reserve_prefill_capacity` | — | **9.0x** |
| Per-token SSE chunk encoders | — | **4.5x–6.1x** |
| `model_discovery._register_model` | — | **6.0x** fewer JSON parses |
| `m5_gather_qmm` NAX crossover above `M=128` | — | **up to 2.9x** at `M=16..128` |
| `settings._scan_safetensors_bytes` | — | **2.1x** |

### Codebase Streamlining

- **-27,572 net production LOC deleted** (**-52,600 gross lines** removed across **254 files**) by extracting shared Metal, layer, engine, eval, and web helpers with zero regressions across the test suite.

</details>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source (GoMLX)

```bash
git clone https://github.com/arnavprabhu/GoMLX.git
cd GoMLX
make install                # Editable install with the web UI and native M5 NAX custom kernels (requires full Xcode)
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it

# Quantize any local BF16/FP16 model into GoMLX Symmetric Block-Integer (W6S beats FP8 on quality, prefill, decode & RAM)
omlx quantize /path/to/bf16-model ~/.omlx/models/my-model-w6s --preset w6s
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 and Inkling 2). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2 |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless

# Quantize a local BF16/FP16 model into GoMLX Symmetric Block-Integer (W8S/W6S/W4S, GS=128, FWHT-128)
omlx quantize /path/to/bf16-model ~/models/my-model-w6s --preset w6s
omlx quantize /path/to/bf16-model ~/models/my-model-hybrid --preset hybrid_w6_w4
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Testing &amp; Verification

See [docs/TESTING.md](docs/TESTING.md) for the full test layout and targeted suites, including:

- **Formal verification (`tests/formal/`)**: **70 Z3 SMT invariants** across runtime/cache/memory/cluster (`tests/formal/test_formal_runtime_invariants.py`, 34 invariants) and quantization/kernels/API/streaming (`tests/formal/test_formal_math_api_invariants.py`, 36 invariants), plus **18 live conformance tests** (`tests/formal/test_formal_live_conformance.py`) covering 18 fixed production bugs (including 4 rebuilt Metal/C++ kernel fixes: `t5_qmv` bf16/f32 loads, `t5_qmv_wide` `M=0/1`, `sym_dequant` contiguity, and `oq_a8` layout-0 shape).
  ```bash
  python -m pytest tests/formal/   # requires z3-solver
  ```
- **Historical bug property-based testing (`tests/property/`)**: **80 Hypothesis property tests and `RuleBasedStateMachine`s** across 10 modules mapping **100% of 2,732 historical bug-fix commits** across **13 subsystems / 59 families** via `tests/property/bug_catalog_manifest.json` (enforced by `tests/property/test_catalog_coverage.py`). Covers 3 newly uncovered and fixed bugs (`apply_min_p(0.0)`, `RealtimeTranscriptionSession.feed_pcm16` odd-byte chunks, and `BatchTurboQuantKVCache.filter` negative `_phys_end`).
  ```bash
  python -m pytest tests/property/ # requires hypothesis
  ```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- **[oMLX](https://github.com/jundot/omlx)** by [Jun Kim](https://omlx.ai/me) and contributors - GoMLX is forked from `jundot/omlx` and inherits its serving engine, continuous batching, tiered hot/SSD KV cache, admin dashboard, and macOS menu-bar app
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
