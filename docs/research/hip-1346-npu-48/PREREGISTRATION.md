# Pre-registration — bounty #48: NPU-native low-bit inference for phones and AI PCs

- **Issue:** hanzoai/engine#48 (HIP-1346, tracked under #63)
- **Registered:** 2026-12-23 (before running the harness for the record)
- **Branch:** `bounty-48-npu-export`
- **Harness (planned, implemented in step 3):** `scripts/npu_export_prereg.py`
- **Raw data (written by the harness):** `docs/research/hip-1346-npu-48/raw_results.json`
- **Scorecard (written by the harness):** `docs/research/hip-1346-npu-48/scorecard.md`
- **Companion specifications (steps 2 and 4):** `EXPORT_PATH_SPEC.md`, `LICENSING_REVIEW.md` in this directory

This document fixes the hypotheses, workloads, metric definitions, thresholds and
decision rule **before** the run. Nothing below was tuned after seeing the numbers.

## Question

Can Hanzo Engine export its supported decoder operator set to **Core ML**
(iPhone Apple Neural Engine / GPU / CPU) and **Qualcomm QNN via ExecuTorch
delegates** so that:

1. a graph partitioner places a delegate boundary **only** where the avoided
   compute exceeds the transfer + synchronisation overhead;
2. the target NPU delegate executes **compressed ternary arithmetic** natively
   rather than silently dequantising weights to a larger representation
   (int8 / fp16 / bf16); and
3. the resulting end-to-end path improves cold load, sustained decode, memory or
   energy per token on iPhone and Snapdragon **without output-correctness or
   quality regression** on the shared 4B/9B/27B matrix and the 20-turn
   coding-agent benchmark?

T-MAN (arXiv 2511.11248) is a **study-only** reference (no licence for reuse):
any implementation of ternary-aware execution or probing is independent and
clean-room. Vendor SDKs (Core ML, Qualcomm QNN, ExecuTorch) require a separate
licensing review (step 4) before vendoring, linking or shipping.

## Scope of this run (declared before the run)

Host capabilities: CPU-only Windows machine, no GPU/NPU, no iPhone 17 Pro Max
attached, no Snapdragon device, no Core ML tools / QNN SDK / ExecuTorch
runtime, no 4B/9B/27B model weights and no Zen checkpoint. Rust GNU linking is
not available on this host (`cargo test` cannot run locally), and GitHub does
not run CI for fork pull requests. Python 3.12.8 (standard library only) is
available.

Therefore this run measures **only** CPU-side, synthetic/analytic artefacts:

1. **Operator export inventory** — a clean-room operator taxonomy derived from
   the operators actually present in `hanzo-engine/src/models/*`,
   `hanzo-engine/src/ops.rs`, `hanzo-engine/src/layers.rs`,
   `hanzo-paged-attn`, and `hanzo-quant` ternary/quantized linear formats
   (`TQ1_0`, `TQ2_0`, `PTQ1_0`, `PQ2_0`, `1.58-bit absmean`, `Q2K`–`Q8_0`,
   `AFQ2`–`AFQ8`, `NVFP4`, `MXFP4`), classified against the documented Core ML
   `mlprogram` and QNN/ExecuTorch delegate operator surfaces (direct / composite
   / unsupported-host-fallback).
2. **Graph-partitioning rule** — the avoided-compute vs transfer+sync rule
   implemented and tested on deterministic synthetic decoder DAGs
   (representative 4B/9B/27B block shapes) against a brute-force oracle.
3. **Ternary-semantics probe protocol** — the on-device probe specification and
   a synthetic-trace detector that distinguishes native packed ternary
   (1.75–2.125 bpw) from silent dequantisation (int8/fp16/bf16 expansion). The
   detector is validated on synthetic traces only; **real delegate behaviour is
   NOT_MEASURED**.
4. **Scorecard aggregation** — the scorecard schema, percentile/bootstrap
   statistics and acceptance-gate arithmetic validated on synthetic traces.

The end-to-end model scorecard on real hardware — cold/warm TTFT, p50/p95
inter-token latency, full 20-turn agent-loop wall time, peak memory, energy per
token, output correctness, quality regression on the shared 4B/9B/27B matrix
and the 20-turn coding-agent benchmark, on iPhone 17 Pro Max and Snapdragon —
is **NOT_MEASURED** on this host and the end-to-end gate is treated as
**FAILED (fail-closed)**.

### Where the user's iPhone 17 Pro Max participates

The user owns an iPhone 17 Pro Max. Step 3 therefore ships a standalone
on-device benchmark driver (Core ML path) that the user can run on the phone and
whose JSON output feeds the same scorecard schema (`raw_results.json` +
`scorecard.md`). Until that device JSON exists with the recorded architecture,
OS/driver version, quantization format and commit, every on-device metric stays
`NOT_MEASURED`. No Snapdragon device is currently declared available; its
metrics likewise stay `NOT_MEASURED` unless a device run is supplied.

## Hypotheses

- **H1 (operator export coverage):** a static lowering from Hanzo's supported
  decoder operators to Core ML `mlprogram` and to QNN/ExecuTorch delegate ops
  covers **≥ 95% of decoder FLOPs** on the declared operator inventory, with
  **100% of non-lowered operators explicitly listed as host fallback** (no
  silent truncation / no dropped op). Target: every unsupported op is named,
  costed and isolated to a boundary considered by the partitioner.
- **H2 (partitioning rule):** partitioning a graph only at boundaries where
  `avoided_compute > transfer + sync_overhead` yields zero boundaries with
  non-positive predicted saving on all synthetic DAGs and agrees with an
  exhaustive brute-force partition oracle on small graphs (exact match of
  selected boundary set / net benefit within `1e-9`). Over-partitioning work is
  strictly rejected even if a subgraph individually runs faster.
- **H3 (compressed ternary is executed, not silently dequantised):** on the
  target delegate, compressed ternary weights (`TQ1_0` 1.75 bpw, `PQ2_0`
  2.125 bpw, `1.58-bit absmean` ~1.585 bpw) are executed by the NPU without a
  hidden expansion to ≥ 8-bit / FP16. Falsifiable via the probe contract: (a)
  resident weight bytes ≤ 2.5 bpw; (b) no dequantisation kernel/copy to
  int8/fp16/bf16 in the traced execution path; (c) outputs match the
  compressed-ternary reference within tolerance. If any check fails, the
  delegate is classified as **silently dequantising or host-fallback**, which is
  a valid negative answer to the issue's research question.
- **H4 (end-to-end device benefit without regression):** on iPhone 17 Pro Max
  (Core ML) and Snapdragon (QNN/ExecuTorch), versus the Hanzo CPU/GPU baseline
  on the shared 4B/9B/27B matrix and 20-turn coding-agent benchmark, the NPU
  path achieves: cold-load time −≥ 15%, warm TTFT −≥ 10%, 5-minute sustained
  decode p50 inter-token latency −≥ 10% with p95 regression ≤ 5%, peak memory
  −≥ 10%, energy per token −≥ 10%, **and** no output-correctness regression and
  no quality regression.
- **H5 (end-to-end precedence):** any change that improves a microbenchmark but
  regresses end-to-end inference (cold/warm TTFT, p50/p95 ITL, agent-loop wall
  time, peak memory, energy per token, correctness or quality) is rejected,
  regardless of microbenchmark speedup.
- **H0 (null / expected negative on this host):** no Core ML/QNN/ExecuTorch
  runtime or target device is available on the measurement host, so the
  end-to-end gate cannot be satisfied and the fail-closed decision is a
  negative (insufficient device evidence) result; additionally, a delegate may
  silently dequantise compressed ternary weights, removing the NPU-native
  low-bit advantage.

## Workloads

All workloads in the host harness are deterministic and seeded
(`SEED = 1348`, `TRIALS = 5`, seeds `1348..1352`).

1. **`operator_inventory`** — the canonical operator list extracted from the
   repository (embedding lookup, RMSNorm, LayerNorm, quantized/unquantized
   linear/GEMM, RoPE, causal scaled dot-product attention with GQA, KV-cache
   read/write, SiLU/SwiGLU, GELU/GeGLU, residual add, softmax, top-k/top-p
   sampling, argmax, ternary pack/dequant primitives). Each op carries a
   symbolic FLOP/byte weight from a representative decoder block shape and a
   mapping status per backend: `direct`, `composite` (decomposed into supported
   ops), `host_fallback`.
2. **`synthetic_decoder_dag`** — synthetic decoder DAGs for 4B / 9B / 27B-style
   blocks (GQA attention + SwiGLU MLP + quantized linear nodes), with injected
   unsupported ops at varying frequencies to exercise partitioning. Three
   regimes per model size: `low_fallback` (5% unsupported nodes),
   `boundary` (avoided compute ≈ transfer+sync), `transfer_dominated` (tiny
   compute islands, high transfer cost).
3. **`partition_boundary_cases`** — small DAGs (≤ 12 nodes) covering profitable
   cut, unprofitable cut, chain of unsupported ops, multi-consumer fan-out,
   cyclical/invalid input, and exactly-equal cost (`avoided == transfer + sync`,
   must not cut) — compared against a brute-force partition oracle.
4. **`ternary_probe_traces`** — synthetic execution-trace/resident-memory
   records representing: native packed ternary (1.75 / 2.125 / 1.585 bpw),
   silent dequantisation to int8 / fp16 / bf16, and host fallback. The detector
   must classify each trace correctly; no real delegate trace exists on this
   host.
5. **`device_scorecard_protocol`** — pre-registered on-device measurement
   protocol for iPhone 17 Pro Max (Core ML) and Snapdragon (QNN/ExecuTorch):
   cold load, warm TTFT, 5-minute sustained decode, p50/p95 inter-token latency,
   full 20-turn coding-agent wall time, peak memory, energy per token, output
   correctness, quality regression, on the shared 4B/9B/27B matrix and the
   20-turn coding-agent benchmark. **NOT_MEASURED** on this host.

## Metric definitions

### Export / partitioning (measured on host, synthetic/analytic)

- **FLOP coverage** = FLOPs of ops with `direct` or `composite` mapping / total
  FLOPs of the operator inventory, per backend.
- **op coverage** = number of ops with `direct` or `composite` mapping / total
  ops, per backend.
- **unlisted fallback** = ops not mapped and not explicitly listed as host
  fallback (must be 0).
- **avoided_compute** = estimated execution time saved by moving the partition
  to the delegate: `flops_partition / effective_flops_per_sec_cpu_gpu -`
  `flops_partition / effective_flops_per_sec_delegate` (cost model uses
  declared synthetic device rates, recorded per trial; no claim they equal real
  iPhone/Snapdragon rates).
- **transfer_cost** = `bytes_boundary_inputs_outputs / effective_bandwidth` +
  boundary copy/pack overhead.
- **sync_overhead** = number of delegate transitions × fixed synchronisation
  latency (declared synthetic parameters, recorded per trial).
- **net_saving** = `avoided_compute - (transfer_cost + sync_overhead)`.
  A boundary is emitted only when `net_saving > 0` (strict).
- **partition oracle agreement** = fraction of small boundary cases where the
  rule's boundary set equals the brute-force optimal partition's boundary set
  (and net saving within `1e-9`).

### Ternary probe (host: detector on synthetic traces; device: NOT_MEASURED)

- **effective_bpw** = resident_weight_bytes × 8 / weight_count.
- **dequantised** = trace contains a weight-expansion/dequantise kernel to
  int8/fp16/bf16 OR `effective_bpw ≥ 4.0` OR weight bytes exceed the packed
  format ceiling.
- **native_compressed_ternary** = effective_bpw ≤ 2.5 AND no dequant kernel AND
  output matches compressed reference within tolerance.
- **probe accuracy** = correct classifications / synthetic traces.

### End-to-end device scorecard (NOT_MEASURED on this host)

- **cold load** = process start → model loaded and first token generated, with
  OS file/compiled-model caches purged and no warm process.
- **warm TTFT** = prompt submission → first generated token on a warm model.
- **p50/p95 inter-token latency** = per-token decode intervals over a 5-minute
  sustained decode window; percentiles by nearest-rank.
- **full agent-loop wall time** = end-to-end wall clock of the 20-turn
  coding-agent benchmark (all tool calls, edits, verifications included).
- **peak memory** = maximum resident/physical footprint (iOS physical footprint
  / QNN allocation counters as recorded by the device driver) during the run.
- **energy per token** = integrated device power over the decode window divided
  by generated tokens (J/token); measurement instrument recorded per run.
- **output correctness** = greedy/temperature-0 token match and normalized
  string agreement versus the baseline run on identical prompts/seeds.
- **quality regression** = pass-rate delta on the 20-turn coding-agent task
  suite and on the shared 4B/9B/27B validation prompts.
- Every run records **GPU/NPU/CPU architecture, driver/OS version,
  quantization format and git commit**.

## Thresholds and pre-registered gates

- **G1 export gate:** per backend FLOP coverage ≥ 0.95, unlisted fallback = 0
  on the declared operator inventory; real full-model graph capture is also
  required for the end-to-end gate (NOT_MEASURED here).
- **G2 partitioning gate:** zero emitted boundaries with `net_saving ≤ 0`;
  brute-force oracle agreement = 1.000 on boundary cases; net saving strictly
  positive on profitable regimes.
- **G3 ternary-native gate:** probe accuracy = 1.000 on synthetic traces (host
  validation only); on real devices, delegate must satisfy
  `native_compressed_ternary` (effective_bpw ≤ 2.5, no dequantisation trace,
  output match). A dequantising delegate yields the explicit finding
  `DELEGATE_DEQUANTISES_TERNARY`.
- **G4 end-to-end gate** (requires real devices + 4B/9B/27B + 20-turn coding
  agent): cold load reduction ≥ 15%, warm TTFT reduction ≥ 10%, sustained
  decode p50 ITL reduction ≥ 10%, p95 ITL regression ≤ 5%, peak memory
  reduction ≥ 10%, energy per token reduction ≥ 10%, zero output-correctness
  regression and no quality regression.
- **G5 anti-microbenchmark rule:** any microbenchmark win accompanied by a G4
  regression (beyond the p95 allowance or any correctness/quality drop) is
  rejected.

## Pre-registered decision rule

The study is **POSITIVE** (adopt an NPU-native low-bit export path) only if
**all** of G1–G5 are satisfied from measured data, including a real device
scorecard on iPhone 17 Pro Max and Snapdragon with the shared 4B/9B/27B matrix
and 20-turn coding-agent benchmark.

Otherwise the study is **NEGATIVE / FAIL-CLOSED** and records exactly why:

- If any host-measurable gate (G1 export coverage, G2 partitioning rule,
  G3-protocol detector) fails while the end-to-end device scorecard is absent,
  the decision records
  `NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE` with the exact
  failed gates; this is still a valid negative completion per triage.
- If host-side G1/G2/G3-protocol validation passes but no device scorecard
  exists (this host), the decision is
  `NEGATIVE_INSUFFICIENT_DEVICE_EVIDENCE` — valid completion per issue #48
  triage and a complete method + raw host numbers + device protocol for the
  follow-up iPhone/Snapdragon run.
- If a real device run shows the delegate dequantises ternary weights, the
  decision records `DELEGATE_DEQUANTISES_TERNARY` (a valid negative answer to
  that research question, per triage).
- If a real device run shows no end-to-end benefit or a quality regression, the
  decision records `NEGATIVE_NO_END_TO_END_BENEFIT` / `REJECTED_REGRESSION`.

The host-side harness below reports the measured host numbers; the fail-closed
device gate determines the final verdict for this host-only run.

## Exclusions / known deviations

- No Core ML, Qualcomm QNN or ExecuTorch SDK/runtime on this host; no actual
  `.mlpackage`, QNN context binary or ExecuTorch `.pte` is produced or executed.
- No iPhone 17 Pro Max, no Snapdragon device, no 4B/9B/27B weights, no Zen
  checkpoint; no device TTFT, p50/p95 ITL, agent-loop wall time, peak memory,
  energy per token, output correctness or quality-regression number is claimed.
- Synthetic decoder DAGs, device rate parameters and ternary traces are
  analytic fixtures, not captured models or hardware traces.
- T-MAN (arXiv 2511.11248) is study-only; no code, data or weights from it are
  used. Vendor SDK licensing is reviewed separately in `LICENSING_REVIEW.md`
  and is not claimed as cleared for redistribution.
- Rust toolchain on this host cannot link GNU (`dlltool.exe: CreateProcess`),
  so no crate is compiled or tested here; canonical source paths are used and
  all harness code is stdlib-only Python.
- GitHub does not run CI for fork PRs; checks are the local stdlib harness and
  `python -m py_compile`/test self-checks recorded in the PR body.

## Reproduce

```bash
python scripts/npu_export_prereg.py --write-docs
```

The harness has no third-party dependencies, seeds every workload and writes
`raw_results.json` and `scorecard.md` into this directory.
