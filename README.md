<a name="top"></a>
<p align="center"><img src=".github/hero.svg" alt="Hanzo Engine" width="880"></p>

<h1 align="center">Hanzo Engine</h1>

[![Open in Hanzo](https://hanzo.app/badges/open-in-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/engine&ref=main&action=open) [![Edit with Hanzo](https://hanzo.app/badges/edit-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/engine&ref=main&action=edit) [![Deploy with Hanzo](https://hanzo.app/badges/deploy-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/engine&ref=main&action=deploy)

<h3 align="center">
The native, multimodal inference engine — text, vision, audio, speech, image, and embeddings in one fast Rust binary.
</h3>

<p align="center">
  | <a href="https://hanzoai.github.io/engine/"><b>Documentation</b></a> | <a href="https://crates.io/crates/hanzo"><b>Rust SDK</b></a> | <a href="https://hanzoai.github.io/engine/tutorials/03-python-sdk/"><b>Python SDK</b></a> | <a href="https://discord.gg/SZrecqK8qw"><b>Discord</b></a> |
</p>

<p align="center">
  <a href="https://github.com/hanzoai/engine/stargazers">
    <img src="https://img.shields.io/github/stars/hanzoai/engine?style=social&label=Star" alt="GitHub stars">
  </a>
</p>

Hanzo Engine runs any Hugging Face model with zero config, quantizes it for your hardware, and serves it over the OpenAI and Anthropic wire formats plus a built-in web UI — one binary, from your laptop to a GPU cluster. It is the native inference layer of the [Open AI Cloud](https://hanzo.ai).

## Latest

- **Multi-backend GPU stack (CUDA · Metal · ROCm · Vulkan)**: native acceleration on NVIDIA (incl. Blackwell `sm_121` / GB10 & CUDA 13.x), Apple Silicon Metal (plus iOS FFI), AMD ROCm 7.1, and Vulkan Wave64 via [hanzoai/ml](https://github.com/hanzoai/ml) and the `hanzo-kernel` portable GPU DSL.
- **Extreme quantization — Bonsai-2, NVFP4, MXFP4 & KIVI KV cache**: native 1-bit/ternary Bonsai-2 (`PQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`) with fused RMSNorm-FWHT-IqQ8, register-resident NVFP4 E2M1 GEMM, MXFP4 ISQ, and KIVI 2-bit/4-bit asymmetric KV cache quantization (`hanzo-paged-attn`). [Quantization docs](https://hanzoai.github.io/engine/reference/quantization-types/)
- **Adaptive speculative decoding & fast tokenization**: DFlash2 + built-in MTP + `O(1)` Suffix Automaton (`SA_SPEC`) draft bypass + `GuardedDraft` acceptance cooldowns, paired with pure-Rust SWAR tokenization (`hanzo-tokenizer`) and a self-bypassing `PromptTokenCache`.
- **KV cache fabric & intelligent routing**: `hanzo-kv-fabric` (non-prefix RAG CacheBlend composition, S-LoRA multi-tenant adapter paging, disk-first cross-restart KV persistence) and `hanzo-router` (Bidaw KV-residency-aware scheduling + per-org prefix cache salting).
- **Frontier & omni-modal models**: **Hunyuan v1** (Dense & MoE), **Zen-6**, **DeepSeek-V4 / V3.2**, **GLM-5 MoE**, **MiniMax-M2**, **Qwen3-Omni** (text/image/video/audio in → text + 24kHz speech out), **Qwen3.5**, **Gemma 4**, and **Kimi-K2**. [Supported models](https://hanzoai.github.io/engine/reference/supported-models/)
- **Anthropic Messages, OpenAI & Active Inference Worlds APIs**: `hanzo-engine serve` exposes OpenAI `/v1` (Chat, Responses, Embeddings, Audio, Images), Anthropic `POST /v1/messages` (streaming, tool use, Claude Code), and `hanzo-worlds` `/v1/worlds/{world}/inference` from one binary. [Examples](examples/server/)
- **Hardened agentic runtime**: sandboxed local Python execution (`hanzo-sandbox`, `hanzo-code-exec`), MCP integration (`hanzo-llm-mcp`), SSRF-guarded remote fetch (`remote_fetch` blocking private/NAT64/6to4/link-local ranges across media, video, and web search), bounded GIF/audio decoding, and validated web-UI session paths. [Guide](https://hanzoai.github.io/engine/tutorials/05-build-an-agent/)
- **Continuous Learning Alpha (Hierarchical Memory (HMEM), Kai Governance, `.hmempkg`, Adaptive Recovery)**: default-off, local-private-by-default native Rust learning engine (`ENGINE_CONTINUOUS_LEARNING` / `ENGINE_LEARNING_CONSENT`, `ENGINE_ADAPTIVE_RECOVERY`) with 4-scope HMEM memory & proof-verified skills (`Project > User > Organization > Semantic`), Kai selective retrieval & conflict quarantine, AES-256-GCM `.hmempkg` (`HMEMPKG2`) checkpoints, Immutable Safety Boundary, and `/v1/learning/*` control-plane routes in `hanzo-server-core`.

## Why Hanzo Engine?

- **Any Hugging Face model, zero config**: Just `hanzo-engine run -m user/model`. Architecture, quantization format, and chat template are auto-detected.
- **True multimodality**: Text, vision, video, and audio, speech generation, image generation, and embeddings in one engine.
- **Smart quantization**: `--quant` automatically selects the best quantization format at that level: using a prebuilt UQFF if one is published, otherwise applying ISQ. [Docs](https://hanzoai.github.io/engine/tutorials/06-quantize-a-model/)
- **OpenAI + Anthropic wire formats**: The same `hanzo-engine serve` process exposes OpenAI-compatible `/v1` endpoints and an Anthropic-compatible Messages endpoint.
- **Built-in web UI**: Served at `/ui` by default. Shows reasoning, code execution, plots, and files inline. Edit any message and the new branch runs with its own Python state. Pass `--no-ui` to disable.
- **Hardware-aware**: `hanzo-engine tune` benchmarks your system and picks optimal quantization + device mapping.
- **Flexible SDKs**: Python package and Rust crate to build your projects.
- **Native agentic support**: built-in [agentic loop](https://hanzoai.github.io/engine/guides/agents/) with web search, local Python code execution with model feedback, session management, and custom tool hooks.

## Quick Start

### Quick install

```bash
npm i -g hanzo                    # any OS; or, on macOS/Linux: curl -fsSL https://hanzo.sh | sh
hanzo engine serve <model>        # e.g. hanzo engine serve zenlm/zen-nano-0.6b
```

`npm i -g hanzo` installs the [Hanzo CLI](https://github.com/hanzoai/cli) launcher; the first
`hanzo engine` fetches the prebuilt `hanzo-engine` binary (linux amd64/arm64, macOS) and checks its
SHA-256. For a CUDA or ROCm build, or any other feature set, build from source as below.

### Binaries

This repository builds two programs, and neither is called `hanzo`:

| binary | crate | how to get it |
|---|---|---|
| `hanzoai` | `hanzo-server` | prebuilt, attached to each [release](https://github.com/hanzoai/engine/releases/latest) |
| `hanzo-engine` | `hanzo-cli` | prebuilt, fetched by `hanzo engine` on first use; or built from source by `install.sh` |

The `hanzo` on your PATH is the [Hanzo CLI](https://github.com/hanzoai/cli); its `hanzo engine serve MODEL` runs `hanzo-engine serve -m MODEL`. `hanzoai` logs a deprecation warning that names `hanzo serve` from hanzo-cli, which is the `hanzo-engine` binary.

Each release attaches `hanzoai-macos-arm64.tar.gz` and `hanzoai-macos-amd64.tar.gz` (Metal), and `hanzoai-linux-amd64.tar.gz` and `hanzoai-linux-arm64.tar.gz` (CPU only, with cosign `.sig` and `.pem`). Each tarball holds the one `hanzoai` binary.

`install.sh` needs Rust 1.88 or newer. It runs `cargo install --git https://github.com/hanzoai/engine --locked hanzo-cli` with the features it detects, which puts `hanzo-engine` in `~/.cargo/bin`:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://raw.githubusercontent.com/hanzoai/engine/main/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/hanzoai/engine/main/install.ps1 | iex
```

[Manual installation & other platforms](https://hanzoai.github.io/engine/guides/install/)

### Serve a model

```bash
curl -L https://github.com/hanzoai/engine/releases/latest/download/hanzoai-macos-arm64.tar.gz | tar xz
./hanzoai --serve-ip 127.0.0.1 --port 1234 run -m zenlm/zen-nano-0.6b
```

From another shell:

```bash
curl 127.0.0.1:1234/v1/models
```

`hanzoai` has no default port: give it `--port`, or `-i` for an interactive session. `--serve-ip` defaults to `0.0.0.0`, every interface. OpenAI-compatible clients use `http://127.0.0.1:1234/v1`.

`hanzo-engine serve -m <model>` listens on `0.0.0.0:1234` unless given `-p` and `--host`, serves a web UI at `/ui`, and advertises itself over mDNS unless given `--no-advertise`. `hanzo-engine tune -m <model> --emit-config config.toml` recommends a quantization and device map for the machine, and `hanzo-engine from-config -f config.toml` runs it.

### Blackwell NVFP4 (RTX PRO 6000 / RTX 5090 & DGX Spark GB10)

`hanzo-engine` compiles native Blackwell CUTLASS block-scaled FP4 (`E2M1` + `FP8 E4M3` block-16 scales) GEMM and 6-stage fused MoE kernels for both **`sm_120a`** (RTX PRO 6000 Blackwell, RTX 5090 — CUDA >= 12.8) and **`sm_121a`** (DGX Spark GB10 — CUDA >= 13.0). NVIDIA ModelOpt (including `0.48.0` and sibling `hf_quant_config.json`) and `compressed-tensors` (`nvfp4-pack-quantized`) checkpoints auto-detect with **zero manual quant flags** (do not pass `--isq`).

**Build for RTX PRO 6000 Blackwell / RTX 5090 (`sm_120a`):**
```bash
CUDA_COMPUTE_CAP=120 cargo build --release --locked --features cuda -p hanzo-cli
```

**Build for NVIDIA DGX Spark GB10 (`sm_121a`):**
```bash
# If using CUDA 13.5+, also set CUDARC_CUDA_VERSION=13000
CUDA_COMPUTE_CAP=121 cargo build --release --locked --features cuda -p hanzo-cli
```

**Serve Zen 7 NVFP4 (or any ModelOpt / `compressed-tensors` NVFP4 model):**
```bash
# Zen 7 35B-A3B Flagship / Coder / Cyber NVFP4 (auto-detects NVFP4 + multi-shard FP8 PLE)
target/release/hanzo-engine serve -m zenlm/zen7-35b-a3b-nvfp4 --host 0.0.0.0 -p 8000

# Optional: enable CUDA decode graphs for Zen 7 single-stream decode
ENGINE_ZEN6_CUDA_GRAPHS=1 target/release/hanzo-engine serve -m zenlm/zen7-35b-a3b-nvfp4 -p 8000

# Unified single-process 4-model Zen 7 fleet (zen7/coder/cyber NVFP4 + zen7-mini PQ2_0,
# sharing one mmap'd PLE table & deduplicated NVFP4 expert banks with per-model prefix caches):
ENGINE_ZEN6_CUDA_GRAPHS=1 target/release/hanzo-engine from-config -f examples/zen7/zen7-fleet-blackwell-nvfp4.toml
```

Supported Zen 7 NVFP4 checkpoints: `zenlm/zen7-35b-a3b-nvfp4`, `zenlm/zen7-coder-35b-a3b-nvfp4`, `zenlm/zen7-cyber-35b-a3b-nvfp4` (with `zen7-mini` served as compact `2.125 bpw` `PQ2_0` GGUF). On non-SM12x CUDA GPUs (Hopper/Ada/Ampere/SM100), `hanzo-engine` falls back cleanly to its CUDA WMMA/vecmat NVFP4 kernels.

### Chat and embeddings on one port

`multi-model` serves several models on one port, and each request names one by `alias`. With this `models.json`:

```json
{
  "chat": { "alias": "chat", "Plain": { "model_id": "zenlm/zen-nano-0.6b" } },
  "embed": { "alias": "embed", "Embedding": { "model_id": "zenlm/zen-embedding-0.6B" } }
}
```

```bash
./hanzoai --serve-ip 127.0.0.1 --port 1234 multi-model --config models.json
```

```bash
curl 127.0.0.1:1234/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"embed","input":"hello"}'
curl 127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"hello"}]}'
```

### Verify Zen Nano locally

Run the smoke test against the CLI server for OpenAI chat, Anthropic Messages
streaming, model discovery and the web UI. Start a second instance with the Zen
embedding model for the embeddings check. These commands force CPU inference
and keep both servers on loopback.

```bash
cargo build --locked -p hanzo-cli
target/debug/hanzo-engine serve --host 127.0.0.1 -p 1234 --no-advertise \
  --served-model-name zen-nano -m zenlm/zen-nano-0.6b --cpu --dtype f32
```

With the Hanzo CLI installed, you can pull and serve the chat model by alias:

```bash
hanzo pull zen-nano
HANZO_ENGINE_BIN="$PWD/target/debug/hanzo-engine" hanzo engine serve zen-nano -- \
  --host 127.0.0.1 -p 1234 --no-advertise --served-model-name zen-nano --cpu --dtype f32
```

If the native downloader reports `UnknownIssuer` behind a proxy with a trusted
system CA, install the Hugging Face CLI. `hanzo pull` uses `hf` when it is on
`PATH`.

In a second terminal:

```bash
target/debug/hanzo-engine serve --host 127.0.0.1 -p 1235 --no-advertise --no-ui \
  --served-model-name zenlm/zen-embedding-0.6B embedding -m zenlm/zen-embedding-0.6B --cpu --dtype f32
```

Once both servers are listening, run:

```bash
python3 scripts/smoke_zen_nano.py
```

The script checks the UI entry page, its JavaScript bundle and the capabilities
route. For the browser step, open <http://127.0.0.1:1234/ui>, select
`zen-nano` and send a short message. Confirm that the assistant reply renders.

The first run downloads the model weights. If the weights are already on disk,
pass each model directory to `-m` and keep the `--served-model-name` values
shown above. The script also accepts custom loopback ports and model IDs with
`--help` listing the options.

### Memory

Weights take about their file size in memory. Weight files of Zen models in GB (10^9 bytes), as the Hugging Face API lists them (`/api/models/<repo>?blobs=true`). The 16-bit column is the safetensors release; Q8_0 and Q4_K_M are GGUF files, from the `-GGUF` repos for the embedding models.

| model | parameters | 16-bit | Q8_0 | Q4_K_M |
|---|---|---|---|---|
| `zenlm/zen-nano-0.6b` | 0.60 B | 1.19 | 0.64 | 0.40 |
| `zenlm/zen-embedding-0.6B` | 0.60 B | 1.19 | 0.64 | |
| `zenlm/zen-eco-4b-instruct` | 4.02 B | 8.04 | | |
| `zenlm/zen-embedding-8B` | 7.57 B | 15.13 | | 4.68 |
| `zenlm/zen-vl-8b-instruct` | 8.77 B | 17.53 | | |

That is about 2.0 GB per billion parameters at 16 bits, 1.07 GB at Q8_0 and 0.62 GB at Q4_K_M, so a 14B model needs roughly 28, 15 or 8.7 GB for weights. `hanzoai --isq q8_0` or `--isq q4k` quantizes a 16-bit model as it loads.

The KV cache comes on top: 2 × layers × KV heads × head dim × 2 bytes per token at 16 bits. With the values in each `config.json`, `zen-nano-0.6b` (28 × 8 × 128) takes 0.11 MB per token and `zen-eco-4b-instruct` (36 × 8 × 128) 0.15 MB, so a 32,768-token context adds 3.8 or 4.8 GB. The automatic device map plans for `--max-seq-len`, 4096 tokens unless set.

Measured on a 64 GB M1 Max with `vmmap -summary`: `zen-nano-0.6b` at 16 bits served with a 2.0 GB physical footprint, and 3.6 GB with `zen-embedding-0.6B` loaded beside it.

On Apple Silicon the GPU budget is the larger of Metal's recommended working set and 2/3 of RAM (3/4 above 36 GB), or `sysctl iogpu.wired_limit_mb` when that is set (`hanzo-engine/src/utils/memory_usage.rs`). For the 64 GB M1 Max above the device map reported 52 GB. On a 24 GB Mac the budget starts at 16 GB, about what a 14B model at Q8_0 needs for weights alone.

### Hardware Profiles, Memory Tiers & Extreme Low-Memory Streaming

Hanzo Engine auto-configures KV quantization, speculative decoding, paged attention, and unified-memory safeguards out of the box with zero required environment variables:

| Deployment Tier | Typical Memory | Recommended Command / Flags | Key Automatic Optimizations |
|---|---|---|---|
| **Datacenter / Workstation GPU** (CUDA Blackwell/Hopper, ROCm Instinct/RDNA3.5, Apple Silicon ≥ 32 GB) | 32–192 GB | `hanzo serve -m zenlm/zen7-35b-a3b-nvfp4` | NVFP4/FP8 Tensor Cores, CUDA/HIP decode graphs, multi-shard FP8 PLE mmap dedup, DFlash 2 adaptive speculative decode (`PlainProbe` speed-verified) |
| **Compact APU / Handheld** (24 GB RDNA 3.5 / Xe2 UMA, Windows & Linux) | 16–24 GB | `hanzo serve --pa-cache-type auto -m zenlm/zen7-mini-35b-a3b-GGUF` | Native 17-word `PQ2_0` + CSR-grouped Vulkan MoE, demand-paged `MADV_RANDOM` PLE with batched `MADV_WILLNEED` NVMe prefetch, post-upload GPU weight `MADV_DONTNEED` page-cache hygiene, persistent `VkPipelineCache`, Windows display-wake TDP guard |
| **Console / 16 GB UMA** (RDNA 2 `GFX1013` 16 GB GDDR6, 12–16 GB laptops) | 12–16 GB | `hanzo serve -m zenlm/zen7-mini-35b-a3b-GGUF` | Auto `Int8` KV cache on `<= 16.5 GiB` Vulkan devices, `GFX1013` scalar-dot8/WMMA guard, 1024-token watchdog-safe prefill chunking, ACE compute-queue selection, ~11–13 GiB resident weights + ~0.5 GiB host RSS |
| **Extreme Low-Memory Streaming** (2–8 GB RAM devices, constrained VMs, edge) | 2–8 GB | `hanzo serve --mem-budget 512M --no-page-cache -m <model.gguf>` | Concurrent lock-free disk-streaming routed MoE experts (`--mem-budget 256M\|512M\|2G\|4G`), post-prefill union demotion, `F_NOCACHE`/`MADV_DONTNEED` page-cache bypass on experts and PLE, bounded admission lease |

#### Low-Memory Presets & Streaming Flags (`hanzo serve`, `hanzo run`, `hanzo bench`, `hanzo-server`)

- `--low-mem <auto|ultra|mobile|laptop|console|handheld|desktop>`: One-flag device/memory preset:
  - `ultra`: 2–4 GB RAM (mobile / iOS / edge) — 256 MiB NVMe expert LRU + page-cache bypass (`F_NOCACHE` / `DONTNEED`).
  - `mobile`: 4–8 GB RAM — 1 GiB NVMe expert LRU + page-cache bypass.
  - `laptop`: 8–16 GB RAM (macOS / Linux / Windows notebooks) — 2 GiB NVMe expert LRU.
  - `console`: 12–16 GB UMA consoles (`GFX1013`) — resident weights, `Int8` KV, 1024-tok prefill chunk, post-upload `MADV_DONTNEED`.
  - `handheld`: 16–24 GB UMA handhelds / mobile APUs — resident weights, `Int8` KV, 2048-tok prefill chunk, Windows display-wake TDP guard.
  - `desktop` / `auto`: automatic hardware probe.
- `--mem-budget <SIZE>` (e.g. `256M`, `512M`, `2G`, `4G`): Overrides the preset with an exact LRU expert-cache byte budget (auto-enables `--stream-experts`).

#### Native Swift / iOS / macOS / C Embedding (`hanzo-engine-ffi`)

`hanzo-engine-ffi` compiles to a static or dynamic library (`--features metal` on Apple Silicon/iOS, `--features vulkan` or `--features cuda` elsewhere) exposing `hanzo_ffi_set_low_memory(profile, budget_bytes, no_page_cache)` and `hanzo_ffi_stream_stats(...)` in `hanzo-engine-ffi/include/hanzo_engine_ffi.h`:

```swift
// Swift (iOS / macOS): configure 256 MiB SSD streaming + F_NOCACHE before model load
hanzo_ffi_set_low_memory(1 /* Ultra */, 0, 1)
```
- `--stream-experts`: Streams stacked `[E, N, K]` routed-expert banks from NVMe on demand while sizing the LRU automatically from live OS available memory.
- `--no-page-cache`: Sets `F_NOCACHE` (macOS/iOS) or `POSIX_FADV_DONTNEED` / `MADV_DONTNEED` (Linux) on streamed expert and PLE reads for deterministic low-RAM operation and reproducible cold-cache benchmarks.
- `--pa-cache-type <auto|int8|q4|q3|f8e4m3>`: Controls KV cache quantization (`auto` promotes to `Int8` on tight unified-memory GPUs).
- `--no-dflash`: Opt out of opportunistic DFlash 2 speculative drafter auto-discovery (otherwise auto-enabled only when memory headroom exceeds the drafter footprint + 4 GiB margin, and runtime-verified via `PlainProbe`).

- `--evict-page-cache`: Evicts only the target model files from the OS page cache before load (`posix_fadvise(DONTNEED)` on Linux, `msync(MS_INVALIDATE)` on macOS, rootless) for honest cold-cache benchmarking.

#### Pure-Rust Low-Memory Benchmarking

Run `hanzo bench` directly with `--mem-budget`, `--no-page-cache`, and `--evict-page-cache` to drop only the model files from the OS page cache (no root/sudo, zero external scripts) and report cache hit rate, bytes read, and peak `VmRSS` / `VmHWM` / `VmSwap`:

```bash
hanzo bench \
  --mem-budget 512M --no-page-cache --evict-page-cache \
  --json low-mem-512m.json \
  -m /path/to/model-dir -f "Zen7-Mini-35B-A3B.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf"
```

[Full CLI documentation](https://hanzoai.github.io/engine/reference/cli/)

<details open>
  <summary><b>UI Demo</b></summary>
  <br>
  <img src="https://raw.githubusercontent.com/hanzoai/engine/main/res/ui.gif" alt="Web Chat UI Demo" />
</details>

## What Makes It Fast

**Performance**
- Continuous batching support by default on all devices.
- CUDA with [FlashAttention](https://hanzoai.github.io/engine/guides/perf/use-flash-attention/) V2/V3, Metal, [multi-GPU tensor parallelism](https://hanzoai.github.io/engine/guides/perf/multi-gpu-tensor-parallel/)
- [PagedAttention](https://hanzoai.github.io/engine/guides/perf/use-paged-attention/) for high throughput continuous batching on CUDA, Metal, ROCm, and Vulkan (with automatic `Int8`/`Q4`/`FP8` KV quantization) and prefix caching (including multimodal)
- Adaptive speculative decoding: DFlash 2 (with mandatory `PlainProbe` speed verification so high-acceptance sequences never lock slower than plain decode) and adaptive-gamma prompt-lookup decoding
- Native Vulkan & DSL compute: 17-word packed `PQ2_0` decode/MoE/prefill with LDS lookup tables, persistent CSR-grouped `moe_grouped_pq2_0`, frequency-bucketed vocabulary head, persistent `VkPipelineCache`, and UMA page-cache hygiene
- Extreme low-memory MoE streaming (`--mem-budget`, `--stream-experts`, `--no-page-cache`) with concurrent positional reads, post-prefill union demotion, and demand-paged PLE

**Quantization** ([full docs](https://hanzoai.github.io/engine/reference/quantization-types/))
- [In-situ quantization (ISQ)](https://hanzoai.github.io/engine/guides/perf/pick-a-quantization/) of any Hugging Face model
- GGUF (2-8 bit), GPTQ, AWQ, HQQ, FP8, BNB support
- ⭐ [Per-layer topology](https://hanzoai.github.io/engine/guides/perf/topology/): Fine-tune quantization per layer for optimal quality/speed
- ⭐ Auto-select fastest quant method for your hardware

**Flexibility**
- [LoRA & X-LoRA](https://hanzoai.github.io/engine/guides/customize/lora-adapters/) with weight merging
- [AnyMoE](https://hanzoai.github.io/engine/guides/customize/anymoe/): Create mixture-of-experts on any base model
- [Multiple models](https://hanzoai.github.io/engine/guides/serve/multiple-models/): Load/unload at runtime

**Agentic Features**
- Integrated [tool calling](https://hanzoai.github.io/engine/guides/agents/tool-calling-basics/) with grammar enforcement and strict schema mode
- ⭐ Server-side [agentic loop](https://hanzoai.github.io/engine/guides/agents/configure-tool-loop/): auto-execute tools and feed results back
- ⭐ [Python code execution](https://hanzoai.github.io/engine/guides/agents/enable-code-execution/): persistent Jupyter-like sessions with matplotlib capture and multimodal feedback
- ⭐ [Web search integration](https://hanzoai.github.io/engine/guides/agents/web-search/) with embedding-based ranking
- ⭐ [Tool dispatch URL](https://hanzoai.github.io/engine/guides/agents/configure-tool-loop/): POST tool calls to your own endpoint
- ⭐ [MCP client](https://hanzoai.github.io/engine/guides/agents/connect-mcp-server/): Connect to external tools via Process, HTTP, or WebSocket
- Python/Rust [tool callbacks](https://hanzoai.github.io/engine/guides/agents/tool-calling-basics/) for custom execution

[Full feature documentation](https://hanzoai.github.io/engine/)

## Supported Models

<details>
<summary><b>Text Models</b></summary>

- Granite 4.0
- SmolLM 3
- DeepSeek V3
- GPT-OSS
- DeepSeek V2
- Qwen 3 Next
- Qwen 3 MoE
- Phi 3.5 MoE
- Qwen 3
- GLM 4
- GLM-4.7-Flash
- GLM-4.7 (MoE)
- Gemma 2
- Qwen 2
- Starcoder 2
- Phi 3
- Mixtral
- Phi 2
- Gemma
- Llama
- Mistral
</details>

<details>
<summary><b>Multimodal Models</b></summary>

- Qwen 3.5
- Qwen 3.5 MoE
- Qwen 3-VL
- Qwen 3-VL MoE
- Gemma 3n
- Llama 4
- Gemma 3
- Mistral 3
- Phi 4 multimodal
- Qwen 2.5-VL
- MiniCPM-O
- Llama 3.2 Vision
- Qwen 2-VL
- Idefics 3
- Idefics 2
- LLaVA Next
- LLaVA
- Phi 3V
</details>

<details>
<summary><b>Speech Models</b></summary>

- Voxtral (ASR/speech-to-text)
- Dia
</details>

<details>
<summary><b>Image Generation Models</b></summary>

- FLUX
</details>

<details>
<summary><b>Embedding Models</b></summary>

- Embedding Gemma
- Qwen 3 Embedding
</details>

[Request a new model](https://github.com/hanzoai/engine/issues/156) | [Full compatibility tables](https://hanzoai.github.io/engine/reference/supported-models/)

## Python SDK

```bash
pip install hanzo  # or hanzo-cuda, hanzo-metal, hanzo-mkl, hanzo-accelerate
```

```python
from hanzo import Runner, Which, ChatCompletionRequest

runner = Runner(
    which=Which.Plain(model_id="Qwen/Qwen3-4B"),
    in_situ_quant="4",
)

res = runner.send_chat_completion_request(
    ChatCompletionRequest(
        model="default",
        messages=[{"role": "user", "content": "Hello!"}],
        max_tokens=256,
    )
)
print(res.choices[0].message.content)
```

[Python SDK](https://hanzoai.github.io/engine/tutorials/03-python-sdk/) | [Installation](https://hanzoai.github.io/engine/guides/install/) | [Examples](examples/python) | [Cookbook](examples/python/cookbook.ipynb)

## Rust SDK

```bash
cargo add hanzo
```

```rust
use anyhow::Result;
use hanzo::{IsqType, TextMessageRole, TextMessages, MultimodalModelBuilder};

#[tokio::main]
async fn main() -> Result<()> {
    let model = MultimodalModelBuilder::new("google/gemma-4-E4B-it")
        .with_isq(IsqType::Q4K)
        .with_logging()
        .build()
        .await?;

    let messages = TextMessages::new().add_message(
        TextMessageRole::User,
        "Hello!",
    );

    let response = model.send_chat_request(messages).await?;

    println!("{:?}", response.choices[0].message.content);

    Ok(())
}
```

[API Docs](https://docs.rs/hanzo) | [Crate](https://crates.io/crates/hanzo) | [Examples](hanzo/examples)

## Docker

For quick containerized deployment:

```bash
docker pull ghcr.io/hanzoai/engine:latest
docker run --gpus all -p 1234:1234 ghcr.io/hanzoai/engine:latest \
  serve -m Qwen/Qwen3-4B
```

[Docker images](https://github.com/hanzoai/engine/pkgs/container/hanzo)

> For production use, we recommend installing the CLI directly for maximum flexibility.

## Documentation

For complete documentation, see the **[Documentation](https://hanzoai.github.io/engine/)**.

**Quick Links:**
- [CLI Reference](https://hanzoai.github.io/engine/reference/cli/) - All commands and options
- [HTTP API](https://hanzoai.github.io/engine/reference/http-api/) - OpenAI-compatible `/v1` endpoints
- [Quantization](https://hanzoai.github.io/engine/reference/quantization-types/) - ISQ, GGUF, GPTQ, and more
- [Device Mapping](https://hanzoai.github.io/engine/explanation/device-mapping/) - Multi-GPU and CPU offloading
- [MCP Integration](https://hanzoai.github.io/engine/guides/agents/connect-mcp-server/) - MCP integration documentation
- [Troubleshooting](https://hanzoai.github.io/engine/reference/troubleshooting/) - Common issues and solutions
- [Configuration](https://hanzoai.github.io/engine/reference/environment-variables/) - Environment variables for configuration

## Contributing

Contributions welcome! Please [open an issue](https://github.com/hanzoai/engine/issues) to discuss new features or report bugs. If you want to add a new model, please contact us via an issue and we can coordinate.

## Credits

Tensors, kernels, and autodiff come from [hanzoai/ml](https://github.com/hanzoai/ml), the Rust compute
core underneath this engine. Thank you to all [contributors](https://github.com/hanzoai/engine/graphs/contributors).

Hanzo Engine is MIT licensed. `LICENSE` carries the full text and every copyright line it names;
`NOTICE` carries the Apache-2.0 attributions that ship with the vendored GPU kernels, and both
travel with any binary or crate we distribute.

## Hanzo — the Open AI Cloud

Open source · every language · on-chain settlement. [hanzo.ai](https://hanzo.ai) · [docs.hanzo.ai](https://docs.hanzo.ai)

**SDKs in every language** — [Python](https://github.com/hanzoai/python-sdk) (flagship) · [TypeScript](https://github.com/hanzo-js/sdk) · [Go](https://github.com/hanzo-go/sdk) · [Rust](https://crates.io/crates/hanzo-client) · [C++](https://github.com/hanzo-cpp/sdk) · [Swift](https://github.com/hanzo-swift/sdk) · [Kotlin](https://github.com/hanzo-kt/sdk) · [umbrella](https://github.com/hanzoai/sdk)
