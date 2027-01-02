<p align="center">
  <img alt="GoMLX" src="docs/images/gomlx-logo.png" width="130">
</p>

<h1 align="center">GoMLX</h1>
<p align="center"><b>Faster, smaller, sharper local AI on Apple Silicon (M1–M6, tuned for M5 &amp; M6 NAX).</b><br>A performance-focused fork of <a href="https://github.com/jundot/omlx"><b>jundot/omlx</b></a> with custom Metal 4 NAX kernels and GoMLX block-integer quantization.</p>

<p align="center">
  <a href="https://huggingface.co/arnavprabhu"><img src="https://img.shields.io/badge/🤗%20Models-arnavprabhu%2FGoMLX-f59e0b?style=for-the-badge" alt="HuggingFace Models"></a>
  <a href="#benchmarks-apple-m5-pro-64-gb"><img src="https://img.shields.io/badge/Up%20to-72%25%20Faster%20Prompts-10b981?style=for-the-badge" alt="Faster Prompts"></a>
  <a href="docs/SYM_BLOCK_INT.md"><img src="https://img.shields.io/badge/Deep%20Dive-Technical%20Spec-0ea5e9?style=for-the-badge" alt="Technical Spec"></a>
</p>

<p align="center">
  <a href="#why-gomlx">Why GoMLX</a> ·
  <a href="#formats-explained">Formats</a> ·
  <a href="#install--quickstart">Install</a> ·
  <a href="#benchmarks-apple-m5-pro-64-gb">Benchmarks</a> ·
  <a href="#features--api">Features</a> ·
  <a href="#acknowledgments">Credits</a>
</p>

> Built on **[jundot/omlx](https://github.com/jundot/omlx)** (Apache 2.0) by [Jun Kim](https://omlx.ai/me) and contributors — the server, admin UI, macOS menubar app, and hot/SSD KV cache come from upstream oMLX.

---

## Why GoMLX?

- **Faster prompt reading:** Custom Metal 4 NAX integer kernels process long prompts and codebases **25–72% faster** than FP8 or GGUF on M5/M6.
- **Smaller without getting blurry:** Block-Hadamard rotation + smart per-layer bit allocation beat FP8 and standard 4-bit/2-bit quants at the same or smaller file size.
- **Drop-in local server:** OpenAI & Anthropic APIs, vision/video/OCR, hot RAM + cold SSD prefix caching, and a native macOS menubar app.

### Ready-to-Run Models

| Model | Best For | Size | Speed (64 GB M5 Pro) |
|---|---|---:|---|
| [**`Qwen4-35B-A3B-GoMLX-V4-4bpw`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-V4-4bpw) | Recommended 4-bpw MoE (beats `oQ4h` & Unsloth, VLM+MTP) | **35.16 GB** | **2,146 tok/s** read (`1.72×` vs GGUF), **58.7 tok/s** decode |
| [**`Qwen4-35B-A3B-GoMLX-V4-2bpw`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-V4-2bpw) | Compact 2-bpw MoE (36 GB+ Mac, VLM) | **27.49 GB** | **2,298 tok/s** read (`2.34×` vs GGUF), **64.4 tok/s** decode |
| [**`Qwen4-35B-A3B-GoMLX-V4-8bpw`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-V4-8bpw) | Near-lossless 8-bpw MoE (96 GB+ Mac, VLM+MTP) | **59.95 GB** | **1,767 tok/s** read (`1.42×` vs GGUF), **47.1 tok/s** decode |
| [**`Qwen3.8-27B-GoMLX-V4-4bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-4bpw) | Recommended 4-bpw Dense (`-38%` KLD vs `oQ4e`, VLM+MTP) | **17.58 GB** | **511 tok/s** read (`1.48×` vs GGUF), **14.8 tok/s** decode |
| [**`Qwen3.8-27B-GoMLX-V4-2bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-2bpw) | Ultra-compact 2-bpw Dense (`5×` lower KLD vs `oQ2`, VLM) | **10.08 GB** | **535 tok/s** read (`1.41×` vs GGUF), **18.6 tok/s** decode |
| [**`Qwen3.8-27B-GoMLX-V4-8bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-8bpw) | Near-lossless 8-bpw Dense (`99.55%` top-1, VLM+MTP) | **28.39 GB** | **708 tok/s** read (`1.78×` vs GGUF), **9.8 tok/s** decode |
| [**`Qwen4-35B-A3B-GoMLX-W8S-Q4`**](https://huggingface.co/arnavprabhu/Qwen4-35B-A3B-GoMLX-W8S-Q4) | Legacy hybrid W8S/Q4 + DFlash2 | **35.1 GB** | 32K prompt in **8.9 s**, up to **149 tok/s** decode |
| [**`LFM3-1.7B-GoMLX-W6S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W6S) | Everyday small model (beats FP8) | **1.65 GB** | **8,727 tok/s** read, **129 tok/s** decode |
| [**`LFM3-1.7B-GoMLX-W8S`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-W8S) | Near-uncompressed accuracy (`99.3%`) | **2.01 GB** | **9,570 tok/s** read, **112 tok/s** decode |
| [**`LFM3-1.7B-GoMLX-Hybrid-W6-W4`**](https://huggingface.co/arnavprabhu/LFM3-1.7B-GoMLX-Hybrid-W6-W4) | Smallest footprint & fastest typing | **1.39 GB** | **9,079 tok/s** read, **146 tok/s** decode |

---

## Formats Explained

GoMLX format names follow one simple pattern: **`W<bits><type>`**.

- **`W<bits>`** = average weight precision (each adds `0.125` bits for one shared scale per 128 weights, with zero extra bias metadata).
- **`S` (Symmetric Uniform)** = evenly spaced integer steps. Fast and clean at higher bit widths.
- **`N` (Non-Uniform)** = curved spacing matched to a bell curve. Gives sharper quality than uniform steps at 2–5 bits for the exact same size.
- **`V<d>` (Vector Quantized)** = compresses `d` neighboring weights together as one pattern instead of one-by-one. Big quality jump at 2–3 bits.

| Format | Bits/Weight | Plain-English Summary | Typical Role |
|---|---:|---|---|
| **`W2N`** | `2.125` | 2-bit bell-curve steps (4 levels) | Simple 2-bit baseline |
| **`W2V8`** | `2.125` | 2-bit, groups of **8** weights compressed together | Least-sensitive layers in `v4_2bpw` |
| **`W25V4`** | `2.625` | 2.5-bit, groups of **4** weights compressed together | Mid-priority layers in `v4_2bpw` |
| **`W3N`** | `3.125` | 3-bit bell-curve steps (8 levels) | Scalar 3-bit option |
| **`W3V4`** | `3.125` | 3-bit, groups of **4** weights compressed together | Main 3-bit workhorse in `v4_2bpw` |
| **`W4S`** | `4.125` | 4-bit even steps (16 levels) | Fastest uniform 4-bit kernel |
| **`W4N`** | `4.125` | 4-bit bell-curve steps (16 levels) | Compact layers in `v4_4bpw` |
| **`W5N`** | `5.125` | 5-bit bell-curve steps (32 levels) | Main workhorse in `v4_4bpw` (4× cleaner than 4-bit) |
| **`W6S`** | `6.125` | 6-bit even steps (64 levels) | Sensitive layers & standalone `w6s` (beats FP8) |
| **`W8S`** | `8.125` | 8-bit even steps (256 levels) | Near-lossless `v4_8bpw` & top attention layers |

> **You don't need to pick these by hand:** presets like **`v4_2bpw`**, **`v4_4bpw`**, and **`v4_8bpw`** automatically measure which layers matter most and mix formats to hit your target size. Full math in [docs/SYM_BLOCK_INT.md](docs/SYM_BLOCK_INT.md).

---

## Install & Quickstart

Requires **macOS 15.0+**, **Python 3.11–3.13**, and **Apple Silicon (M1–M6)**.

### From Source (Recommended for GoMLX)

```bash
git clone https://github.com/arnavprabhu/GoMLX.git
cd GoMLX
make install                # Installs server + web UI + native M5 NAX kernels (needs full Xcode)
# No full Xcode? Run: make install-no-kernels

# Start the server (OpenAI & Anthropic APIs on http://localhost:8000, Web UI at /admin)
omlx serve --model-dir ~/.omlx/models

# Run a model directly (auto-pulls if not yet downloaded) and list local models
omlx run mlx-community/Qwen3-8B-4bit "Hello!"
omlx ls

# Quantize any local BF16/FP16 model into GoMLX format
omlx quantize /path/to/model ~/.omlx/models/my-model-4bpw --preset v4_4bpw --hessian-refine
```

### Homebrew

```bash
brew tap arnavprabhu/GoMLX https://github.com/arnavprabhu/GoMLX
brew install --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? Run: brew install --HEAD arnavprabhu/GoMLX/omlx
omlx start
```

### macOS App (Build from Source)

Build the GoMLX macOS menu-bar app directly from source with `make app`, or check [GoMLX Releases](https://github.com/arnavprabhu/GoMLX/releases) for GoMLX release artifacts.

> **Tip:** Native kernels require full Xcode with Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`). Check status anytime with `omlx diagnose kernels`.

---

## Benchmarks (Apple M5 Pro, 64 GB)

<p align="center">
  <img src="docs/images/pareto_qwen4_35b_a3b_size.png" alt="Qwen4-35B-A3B Quality vs Size Pareto Frontier" width="100%">
</p>
<p align="center">
  <img src="docs/images/pareto_qwen4_35b_a3b_speed.png" alt="Qwen4-35B-A3B Quality vs Prompt Speed Pareto Frontier" width="100%">
</p>
<p align="center">
  <img src="docs/images/pareto_qwen38_27b_size.png" alt="Qwen3.8-27B Quality vs Size Pareto Frontier" width="100%">
</p>
<p align="center">
  <img src="docs/images/pareto_qwen38_27b_speed.png" alt="Qwen3.8-27B Quality vs Prompt Speed Pareto Frontier" width="100%">
</p>

<details>
<summary><b>Full Benchmark Tables &amp; Engine Speedups (Server, 128K Recall, Runtime &amp; Cache)</b></summary>

#### `LFM3-1.7B` — GoMLX vs MLX Formats

| Model | Match ↑ | Read (4K) ↑ | Type ↑ | Size ↓ |
|---|---:|---:|---:|---:|
| Uncompressed (`BF16`) | 100.0% | 7,455 tok/s | 74.7 tok/s | 3.46 GB |
| MLX `MXFP8` | 97.3% | 6,992 tok/s | 112.7 tok/s | 2.04 GB |
| **GoMLX `W6S`** *(Recommended)* | **98.1%** | **8,727 tok/s** (`+25%`) | **129.3 tok/s** (`+15%`) | **1.65 GB** (`-19%`) |
| **GoMLX `W8S`** *(Near-Lossless)* | **99.3%** | **9,570 tok/s** (`+37%`) | 112.1 tok/s | 2.01 GB |
| **GoMLX `Hybrid W6/W4`** | **96.0%** | **9,079 tok/s** (`+30%`) | **146.2 tok/s** (`+30%`) | **1.39 GB** (`-32%`) |
| MLX `Q4` (`GS=64`) | 94.0% | 7,409 tok/s | 161.3 tok/s | 1.35 GB |

#### `Qwen4-35B-A3B` — 4-bpw Quality & Speed (2,040 held-out tokens)

| Model | Size ↓ | KL ↓ | Match ↑ | Read ↑ | Type ↑ |
|---|---:|---:|---:|---:|---:|
| **GoMLX `V4-4bpw` (`W5N/W6S/W8S`)** | **35.16 GB** | **0.0333** *(A16: **0.0320**)* | **93.1%** *(A16: **93.4%**)* | **2,146 tok/s** | 58.7 tok/s |
| Unsloth `UD-Q4_K_XL` (GGUF) | 36.24 GB | 0.0346 | 92.7% | 1,250 tok/s | 57.4 tok/s |
| `oQ4h-fp16-mtp` | 36.08 GB | 0.0433 | 92.2% | 2,001 tok/s | 62.8 tok/s |
| `oQ4e-mtp` | 35.22 GB | 0.0508 | 91.5% | 2,003 tok/s | 62.6 tok/s |
| MLX `Q4` (`GS=64`) | 33.79 GB | 0.1229 | 85.9% | 1,761 tok/s | 66.3 tok/s |

#### `Qwen4-35B-A3B` Live Server (64 GB M5 Pro)

| Setup | Decode `c1` | Decode `c4` | Read 32K | 128K Needle Recall | Peak RAM |
|---|---:|---:|---:|---|---:|
| Stock Baseline (no kernels / no DFlash2) | 78.6 tok/s | 150.2 tok/s | 2,656 tok/s | — | 40.8 GB |
| `Qwen4-35B-A3B-GoMLX-W8S-Q4` + DFlash2 | **106–149 tok/s** | **163.7 tok/s** | **3,600 tok/s** (`8.9 s`) | **3/3 exact** (`41.6 s`) | 47.2 GB |

#### Runtime, Cache &amp; Startup Wins

- SSD cache LRU scan: `85.56 ms -> 0.070 ms` (**1,222×**)
- `BatchTurboQuantKVCache.make_mask` / `extract`: **143×** / **56.5×**
- Cold imports (`turboquant_kv`, `tts`, `scheduler`): **53×**, **41×**, **13×**
- Prefix cache 128K cold miss / index build: **27.3×** / **26.4×**
- Per-token SSE encoders & tool-call stream filter: **4.5–22.3×**
- **-27,572 net LOC deleted** across 254 files with full test coverage.

</details>

---

## Features & API

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="760">
</p>

- **Models:** LLMs (`mlx-lm`), VLMs & video/OCR (`mlx-vlm`), embeddings, rerankers, speech transcription, decision models, and GGUF via [Splash](docs/Splash.md).
- **Tiered KV Cache (RAM + SSD):** Prefix sharing and Copy-on-Write persist KV blocks to SSD across restarts, plus optional [Affine4](docs/affine4.md) / [Affine8](docs/affine8.md) KV compression. While the cache is enabled, decision models (Clef, OpenJev) also reuse repeated `/v1/systemone` prompt prefixes in memory (up to 1 GB per model).
- **Multi-Model & Memory Guard:** Continuous batching, LRU eviction, pinning, per-model TTL/profiles, and hard RAM ceilings.
- **Admin Dashboard & Menubar App:** Offline web UI at `/admin` (chat, PDF/DOCX attachments, HuggingFace downloader, benchmark tool) + native SwiftUI macOS menubar app.
- **One-Click Tool Integrations:** Claude Code, Codex (`omlx launch codex`), Copilot CLI (`omlx launch copilot`), Mistral Vibe (`omlx launch vibe`), OpenCode, OpenClaw, and MCP tools.
- **Multi-Mac & Prefill Offload (Experimental):** [Distributed Cluster](docs/experimental/distributed-cluster.md) over Thunderbolt/Ring and [Prefill Accelerator](docs/experimental/prefill-accelerator.md) (Mac or Linux/CUDA via [omlx-cuda-helper](apps/omlx-cuda-helper/README.md)).

### OpenAI & Anthropic Compatible Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI chat & text streaming (vision, video, tools, structured JSON) |
| `POST /v1/messages` | Anthropic Messages API (adaptive thinking, Claude Code ready) |
| `POST /v1/embeddings`, `/v1/rerank` | Embeddings & document reranking |
| `POST /v1/audio/transcriptions` | Speech-to-text & speaker diarization |
| `GET /v1/models`, `POST /tokenize`, `/detokenize` | Model catalog & tokenizer utilities |

See [docs/admin-api.md](docs/admin-api.md) for headless management endpoints.

<details>
<summary><b>CLI Flags, Build Commands &amp; Testing</b></summary>

### Common CLI Flags

```bash
omlx start | stop | restart                                  # Managed background service
omlx serve --model-dir ~/models --memory-guard-gb 48         # RAM ceiling
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key SECRET
omlx serve --model-dir ~/models --mcp-config mcp.json        # MCP tools
omlx quantize /src /dst --preset v4_4bpw --hessian-refine    # GoMLX V4 quantization

# Model management over the running server API (all accept --host, --port, --api-key)
omlx ls                                                      # List discovered models (--json)
omlx ps                                                      # Show loaded models & active requests (--json)
omlx pull mlx-community/Qwen3-8B-4bit                        # Download from HuggingFace (--source ms for ModelScope)
omlx load Qwen3-8B-4bit                                      # Load a model into memory
omlx unload Qwen3-8B-4bit                                    # Unload a model from memory
omlx rm Qwen3-8B-4bit --yes                                  # Delete a model from disk via the server
omlx run Qwen3-8B-4bit                                       # Interactive streaming chat (/clear, /exit)
omlx run Qwen3-8B-4bit "Summarize this"                      # One-shot prompt (also supports piped stdin)
```

> **Local browser auth:** Unauthenticated loopback access only allows non-browser local requests (no `Origin` header) and same-origin requests from the server's own host and port; third-party browser UIs running on a different origin or local port (such as `http://localhost:3000`) must configure and send an API key. Even when keyless inference is enabled, web pages from other sites still need an API key for MCP tools, web search, and realtime audio.

### Build & Test (`make`)

| Command | Action |
|---|---|
| `make install` / `make dev` | Editable install + web UI + native Metal kernels (`-no-kernels` without Xcode) |
| `make kernels` | Rebuild native custom kernels in place and verify loading |
| `make web` / `make app` | Rebuild web UI CSS/i18n or stage `oMLX.app` |

```bash
python -m pytest                 # Full default suite
python -m pytest tests/formal/   # 71 Z3 SMT formal proofs + live kernel conformance
python -m pytest tests/property/ # 81 Hypothesis property tests (100% bug catalog coverage)
```

See [docs/TESTING.md](docs/TESTING.md) and [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

</details>

---

## License & Acknowledgments

Licensed under **[Apache 2.0](LICENSE)**.

- **[oMLX](https://github.com/jundot/omlx)** by [Jun Kim](https://omlx.ai/me) and contributors — upstream server, continuous batching, tiered hot/SSD KV cache, admin dashboard, and macOS menubar app
- [MLX](https://github.com/ml-explore/mlx), [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm), [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings), [vllm-mlx](https://github.com/waybarrios/vllm-mlx), [venvstacks](https://venvstacks.lmstudio.ai)
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx), [MTPLX](https://github.com/youssofal/mtplx), [mlx-serve](https://github.com/ddalcu/mlx-serve), [TensorFold](https://github.com/ashhart/TensorFold), [Splash](https://github.com/incoai/splash), [SiliconScope](https://github.com/kennss/SiliconScope), [m5gpu](https://github.com/beamivalice/m5gpu), [ming-tts-serve](https://github.com/sbusso/ming-tts-serve)
- [Wikipedia](https://www.wikipedia.org) — calibration text excerpts ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))
