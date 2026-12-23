---
title: Low-memory streaming and device profiles
description: Run Zen 7 and sparse MoE models on 2-24 GB RAM devices with SSD expert streaming, page-cache bypass, and console/handheld UMA presets.
---

Hanzo Engine supports bounded-RAM execution for large sparse MoE models across mobile/iOS, laptops, workstations, 16 GB RDNA 2 consoles (`GFX1013`), and 24 GB RDNA 3.5 handheld APUs.

## Quick start

```bash
# 2 GB expert cache (~3.9 GiB peak RAM)
hanzo serve -m zenlm/zen7-mini-35b-a3b-GGUF --low-mem laptop

# 8 GB expert cache (~9.9 GiB peak RAM)
hanzo serve -m zenlm/zen7-mini-35b-a3b-GGUF --low-mem pro --adaptive-memory

# Explicit budget + cold-cache pure-Rust benchmark
hanzo bench -m zenlm/zen7-mini-35b-a3b-GGUF --mem-budget 2G --no-page-cache --evict-page-cache
```

## Profile matrix

| Profile | Aliases | Expert Cache | Typical Peak RAM | Page-Cache Bypass | Prefill Chunk | Target |
|---|---|---|---|---|---|---|
| `nano` (`ultra`) | `ios`, `edge`, `256m` | 256 MiB | ~2.2 GiB | On | 256 | 2-4 GB RAM mobile / embedded |
| `mobile` | `phone`, `1g` | 1 GiB | ~2.9 GiB | On | 512 | 4-8 GB RAM mobile / thin client |
| `mini` (`laptop`) | `macos`, `2g` | 2 GiB | ~3.9 GiB | On | 1024 | 8-16 GB RAM notebooks |
| `pro` (`workstation`) | `8g`, `stream` | 8 GiB | ~9.9 GiB | On | 2048 | 16-24 GB RAM SSD streaming |
| `console` | - | Resident | ~11.5 GiB | Off | 1024 | 16 GB UMA RDNA 2 (`gfx1013`) |
| `handheld` | `apu` | Resident | ~11.5 GiB | Off | 2048 | 24 GB UMA RDNA 3.5 (`gfx1150`) |
| `desktop` | `resident`, `off` | Resident | Uncapped | Off | 4096 | 32 GB+ desktop / server GPUs |

## Native Swift / C FFI embedding

Call `hanzo_ffi_set_low_memory(profile_id, budget_bytes, no_page_cache)` before model load and inspect live cache hit-rate telemetry via `hanzo_ffi_stream_stats(&stats)`.

## AMD XDNA / XDNA2 NPU readiness

Run `hanzo doctor` on Linux hosts with `/dev/accel/accel0` to verify device permissions (`render` group), XRT runtime packages (`libxrt2`, `libxrt-npu2`, `libxrt-dev`, `libxrt-utils`, `libxrt-utils-npu`, `uuid-dev`), and `RLIMIT_MEMLOCK`.
