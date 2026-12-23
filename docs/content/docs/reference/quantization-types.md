---
title: Quantization types
description: Every runtime ISQ type hanzo supports, what hardware it works on, and how it compares.
---

ISQ types supported by hanzo. For normal CLI usage, use `--quant`; use `--isq` only when you want to force runtime ISQ and skip the UQFF lookup. For format selection guidance, see the [quantization decision guide](/docs/guides/perf/pick-a-quantization/). For underlying tradeoffs, see [the explanation page](/docs/explanation/quantization-tradeoffs/).

## Numeric shorthands

Pass `--quant N` for the normal CLI path. If it falls back to runtime ISQ, or if you pass `--isq N` directly, hanzo resolves N to a format based on the detected backend.

| Shorthand | Metal resolves to | CUDA / CPU resolves to |
|---|---|---|
| `2` | AFQ2 | Q2K |
| `3` | AFQ3 | Q3K |
| `4` | AFQ4 | Q4K |
| `5` | Q5K | Q5K |
| `6` | AFQ6 | Q6K |
| `8` | AFQ8 | Q8_0 |

## Format-specific types

### AFQ family (Metal-only)

Adaptive float quantization, Metal backend only.

| Type | Bits |
|---|---|
| `afq2` | 2 |
| `afq3` | 3 |
| `afq4` | 4 |
| `afq6` | 6 |
| `afq8` | 8 |

Loading AFQ on CUDA or CPU returns an error.

### Q*K family (CUDA and CPU)

GGML K-quant formats. Supported on all backends.

| Type | Bits |
|---|---|
| `q2k` | 2 |
| `q3k` | 3 |
| `q4k` | 4 |
| `q5k` | 5 |
| `q6k` | 6 |

### Legacy GGML types

Supported for GGUF compatibility:

| Type | Bits |
|---|---|
| `q4_0`, `q4_1` | 4 |
| `q5_0`, `q5_1` | 5 |
| `q8_0`, `q8_1` | 8 |

GGUF files using these types load correctly.

### ROCm native GGUF decode (RDNA3.5 APUs)

On AMD `gfx1151` (Strix Halo / Radeon 8060S) the **full GGUF quant zoo decodes resident** -- weights stay quantized, no dequant-to-f16 -- through a single unified compute core, every type bit-exact:

| Family | Types |
|---|---|
| K-quants | `q2k` `q3k` `q4k` `q5k` `q6k` |
| Legacy | `q4_0` `q4_1` `q5_0` `q5_1` `q8_0` `q8_1` |
| I-quants | `iq1_s` `iq1_m` `iq2_xxs` `iq2_xs` `iq2_s` `iq3_xxs` `iq3_s` `iq4_xs` `iq4_nl` |
| Ternary | `tq1_0` `tq2_0` |

Adding a format is one decode function + one traits row (no per-format kernel). See [ROCm GGUF decode on RDNA3.5 APUs](/docs/guides/perf/rocm-apu-gguf/) for the architecture and its measured performance.

### FP8

Native FP8 on NVIDIA GPUs with compute capability 8.9+.

| Type | Bits | Layout |
|---|---|---|
| `fp8` | 8 | E4M3 (4-bit exponent, 3-bit mantissa) |
| `f8q8` | 8 | FP8 weights, INT8 activations |

### NVFP4

Pre-quantized 4-bit FP4 (`E2M1` with per-16 `FP8 E4M3` block scales + FP32 global scales) in NVIDIA ModelOpt (including `0.48.0` and sibling `hf_quant_config.json`) or `compressed-tensors` (`nvfp4-pack-quantized`) format.

- **Blackwell (`sm_120a` RTX PRO 6000 / RTX 5090, `sm_121a` DGX Spark GB10)**: native CUTLASS block-scaled W4A4 GEMM (`DECODE_DP32` `128x32x256` for `M <= 32`, cooperative `128x128x128` for `M > 32`) and 6-stage CUTLASS fused MoE (`hanzo_quant::experts::nvfp4`).
- **Other CUDA GPUs (Ampere/Ada/Hopper/SM100)**: automatic fallback to CUDA WMMA/vecmat NVFP4 kernels.
- **Zero manual flags**: auto-detected from checkpoint metadata (passing `--isq` over NVFP4 is rejected).

```bash
# Build for RTX PRO 6000 Blackwell / RTX 5090 (sm_120a, CUDA >= 12.8)
CUDA_COMPUTE_CAP=120 cargo build --release --locked --features cuda -p hanzo-cli

# Build for DGX Spark GB10 (sm_121a, CUDA >= 13.0)
CUDA_COMPUTE_CAP=121 cargo build --release --locked --features cuda -p hanzo-cli

# Serve Zen 7 35B-A3B NVFP4
target/release/hanzo-engine serve -m zenlm/zen7-35b-a3b-nvfp4 -p 8000
```

### MXFP4

4-bit microscaling format. Native on Blackwell; emulated elsewhere.

| Type | Bits |
|---|---|
| `mxfp4` | 4 |

### HQQ

Half-quadratic quantization.

| Type | Bits |
|---|---|
| `hqq4` | 4 |
| `hqq8` | 8 |

## GPTQ and AWQ

Not ISQ types, pre-quantized formats. Load directly when a Hugging Face model is available as GPTQ or AWQ:

```bash
hanzo run --format plain -m <gptq-or-awq-repo>
```

hanzo detects the quantization from the model's config. No `--quant` or `--isq` required.

See the [pick-a-quantization guide](/docs/guides/perf/pick-a-quantization/) for format selection.

### Packed 2-bit ternary MoE (`PQ2_0`)

`PQ2_0` (2.125 bpw) stores sparse MoE expert banks in 2-bit packed ternary blocks. On Vulkan, CUDA, ROCm, and Metal, `hanzo-ml` executes `PQ2_0` natively without FP16/FP32 weight expansion:

- Single-token decode (`M = 1`) uses a 256-entry LDS ternary lookup table and coalesced 16-lane K-reduction.
- Batched prefill and speculative verification (`M > 1`) route through CSR-grouped `moe_grouped_pq2_0_dsl` so each active expert is streamed once across all routed tokens.
