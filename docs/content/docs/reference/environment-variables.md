---
title: Environment variables
description: Environment variables read by hanzo at build time or runtime.
---

User-facing environment variables read by `hanzo` or its build scripts. Standard Cargo build variables such as `OUT_DIR` and `TARGET` are omitted.

## Hugging Face

| Variable | Purpose |
|---|---|
| `HF_HOME` | Root of the Hugging Face cache. Default `~/.cache/huggingface`. |
| `HF_HUB_CACHE` | Hugging Face hub cache location. |
| `HF_TOKEN` | Auth token. Overrides any token saved by `hanzo login` at `$HF_HOME/token`. |
| `HF_HUB_TOKEN` | Auth token fallback when `HF_TOKEN` is not set. |
| `HF_HUB_OFFLINE` | `HF_HUB_OFFLINE=1` (or `true`/`yes`/`on`) disables all network calls to the Hugging Face Hub. Files and repo listings are served from `$HF_HUB_CACHE`/`$HF_HOME/hub` only; missing files fail fast with a clear error. The `hanzo doctor` connectivity check is also skipped. |

If `--token-source env:NAME` is used, hanzo reads the environment variable named by `NAME` as the token source.

### Fully offline operation

Set `HF_HUB_OFFLINE=1` to guarantee no network calls are made to the Hugging Face Hub. hanzo will only resolve files from the local cache (`$HF_HUB_CACHE`, falling back to `$HF_HOME/hub`, falling back to `~/.cache/huggingface/hub`). Pre-download the model on a machine with network access (e.g. with `huggingface-cli download <repo>` or by running hanzo once online), then launch with `HF_HUB_OFFLINE=1`. A local model path (`-m /path/to/dir`) always reads from disk and never hits the network, so it works in offline mode without any cache lookup.

## Logging

| Variable | Purpose |
|---|---|
| `RUST_LOG` | Override the `tracing` log filter. Examples: `hanzo_engine=debug,tower_http=info`, `trace`. CLI users can usually use `-v` or `-vv` instead. |
| `DEBUG` | `DEBUG=1` enables extra debug-level engine tracing. |

## Quantization and loading

| Variable | Purpose |
|---|---|
| `NO_MMAP` | `NO_MMAP=1` loads safetensors without mmap. |
| `ISQ_SINGLETHREAD` | If set, runs ISQ quantization single-threaded. |

## Sandbox

| Variable | Purpose |
|---|---|
| `SANDBOX` | `auto`, `on`, or `off`. Overrides the sandbox only when the resolved mode is `auto`; `on` and `off` in CLI/TOML win. See [sandbox reference](/docs/reference/sandbox/). |

## Server and UI

| Variable | Purpose |
|---|---|
| `MCP_CONFIG_PATH` | MCP client configuration path used when `--mcp-config` is not passed. |
| `KEEP_ALIVE_INTERVAL` | SSE keep-alive interval in milliseconds. Falls back to the default if missing or invalid. |
| `XDG_CACHE_HOME` | Base cache directory for web UI state. The UI uses `$XDG_CACHE_HOME/hanzo`. |
| `HOME` | Fallback for web UI cache path when `XDG_CACHE_HOME` is not set. |

## CUDA and attention kernels

| Variable | Purpose |
|---|---|
| `NO_MLA` | `NO_MLA=1` disables the MLA-specific attention path for DeepSeek V2/V3. Generic attention is used instead. |

## Multi-GPU and multi-node

| Variable | Purpose |
|---|---|
| `ENGINE_NO_NCCL` | `ENGINE_NO_NCCL=1` disables NCCL. Falls back to the ring backend (`NO_NCCL` also accepted). |
| `ENGINE_MN_GLOBAL_WORLD_SIZE` | Total world size across nodes. Presence of this variable enables multi-node mode. |
| `ENGINE_MN_LOCAL_WORLD_SIZE` | Local TP size override on a single node. |
| `ENGINE_MN_HEAD_NUM_WORKERS` | Set on the head node: number of worker nodes. |
| `ENGINE_MN_HEAD_PORT` | Set on the head node: listening port for worker connections. |
| `ENGINE_MN_WORKER_SERVER_ADDR` | Set on worker nodes: address of the head node. |
| `ENGINE_MN_WORKER_ID` | Set on worker nodes: worker index (0-based). |
| `RING_CONFIG` | Path to the ring backend JSON config. Presence of this variable enables the ring backend when built with the `ring` feature. |

## Engine runtime, KV cache, LSA, speculative, and router

| Variable | Purpose |
|---|---|
| `ENGINE_CUDA_GRAPHS` / `ENGINE_ROCM_GRAPHS` / `ENGINE_METAL_GRAPHS` / `ENGINE_VK_GRAPHS` | Per-backend decode graph toggle (`=0` forces eager). |
| `ENGINE_FLASHINFER_DECODE` / `ENGINE_FLASHINFER_PREFILL` | FlashInfer paged decode/prefill toggle (`=0` forces eager). |
| `ENGINE_FLASH_PREFILL` | CUDA dense flash-attention prefill toggle (`=0` forces eager). |
| `ENGINE_HYBRID_KV_ZERO_COPY` | Single-sequence zero-copy KV transfer (`=0` or `legacy` forces copy+clamp). |
| `ENGINE_KV_SPILL_DIR` / `ENGINE_KV_SPILL_BUDGET_MB` | Disk-backed KV prefix spill directory and MB budget. |
| `ENGINE_LSA` / `ENGINE_LSA_MIN_SEQ_LEN` / `ENGINE_LSA_TOP_P` / `ENGINE_LSA_TOP_K` | Latent Sparse Attention runtime configuration. |
| `IAM_JWKS_URL` / `IAM_URL` / `IAM_ISSUER` / `ENGINE_ADMIN_APPS` | Hanzo IAM (`hanzo.id`) JWKS verification and allowed IAM apps (default `admin/hanzo-cloud`) for live `/v1/lsa`, `/v1/memory/banks/*`, and `/v1/learning/*` admin routes. |
| `ENGINE_DFLASH_ADAPTIVE` / `ENGINE_DFLASH_PROFILE` | DFlash speculative block sizing and profiling toggles. |
| `ENGINE_ALLOW_LOCAL_MEDIA` | `=1` permits `file://` and local server media paths in multimodal requests. |
| `ENGINE_ROUTER_HEADS` / `ENGINE_ROUTER_FIELD` / `ENGINE_ROUTER_DEBUG` | Router learned-head path, congestion field gamma, and debug tracing. |
| `ENGINE_INSTANCE_ID` | Instance identifier recorded in ledger telemetry lines. |

ML framework kernel switches (`ML_DSL_POLICY`, `ML_{PQ2,PTQ1,GDN,FLASH,FWHT}_IMPL`, `ML_FLASH_SPLIT_KV`, `ML_QK_STATS`) use the `ML_` prefix in `hanzo-ml`.

See the [multi-machine ring guide](/docs/guides/perf/multi-machine-ring/) for use.

## Low-memory streaming & Vulkan caching

| Variable | Purpose |
|---|---|
| `HANZO_LOW_MEM` | Preset profile (`auto`, `ultra`, `mobile`, `laptop`/`2g`, `workstation`/`8g`, `console`, `handheld`, `desktop`). |
| `HANZO_STREAM_EXPERTS` | `=1` enables SSD-streamed MoE expert LRU cache. |
| `HANZO_MEM_BUDGET` | Explicit expert-cache byte budget (e.g. `2G`, `8G`). |
| `HANZO_NO_PAGE_CACHE` | `=1` enables OS page-cache bypass (`F_NOCACHE` / `DONTNEED`). |
| `HANZO_VK_PIPELINE_CACHE` | Override persistent Vulkan `VkPipelineCache` path (default `~/.cache/hanzo/vk_pipeline_cache.bin`). |

## GPU memory

| Variable | Purpose |
|---|---|
| `IGPU_MEMORY_FRACTION` | Fraction of integrated GPU memory usable on CUDA systems with iGPUs. Default 0.75. |

## Build-time

These are read by build scripts, not at runtime.

| Variable | Purpose |
|---|---|
| `METAL_PRECOMPILE` | `METAL_PRECOMPILE=0` skips Metal kernel precompilation at build time; kernels are compiled at runtime on first use. |
| `CUDA_NVCC_FLAGS` | Extra compiler options passed to CUDA builds. |
| `GIT_REVISION` | Git revision embedded in the binary by the build script. |

## Internal

Not intended for direct use.

| Variable | Purpose |
|---|---|
| `__DAEMON_INTERNAL` | Set by the engine on spawned worker processes. |
