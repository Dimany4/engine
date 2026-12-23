# Export path and graph-partitioning specification — bounty #48 (HIP-1346)

Status: **specification** (host-side CPU harness validates the operator inventory,
partition rule and probe protocol; no Core ML / QNN / ExecuTorch SDK or target
device is present on the measurement host). Pre-registration:
`PREREGISTRATION.md` in this directory.

## 1. Where this lives in the existing stack

This is an extension of the existing Hanzo stack, not a standalone project:

| Existing crate / path | Role in the export path |
|---|---|
| `hanzo-quant` (`src/lib.rs`, `src/gguf_export.rs`, `IsqType`, `GgufOutputType`, `QTensor`) | Canonical weight formats and `QTensor` layout. New `export` module owns the graph IR and backend lowering; never re-implements quant codecs. |
| `hanzo-quant` / `hanzo-ml::quantized::iq_quants` (`BlockTQ1_0`, `BlockTQ2_0`, `GgmlDType::{Q1_0,Q2_0,PQ2_0,PTQ1_0}`) | Compressed ternary codecs (`TQ1_0` 54 B / 256 = 1.69 bpw, `TQ2_0` 66 B / 256 = 2.06 bpw, `PTQ1_0` 28 B / 128 = 1.75 bpw, `PQ2_0` 34 B / 128 = 2.125 bpw). Export must carry the packed bytes; dequantising during export is a lossy fallback that the ternary probe must detect. |
| `hanzo-engine` (`src/models/*`, `src/layers.rs`, `src/ops.rs`, `src/paged_attention/*`) | Source of truth for the supported decoder operator surface (RMSNorm, RoPE, GQA/SDPA, SwiGLU/GeGLU, residual add, quantized linear, MoE routing, QSA/GDN on hybrid models). |
| `hanzo-paged-attn` (`src/kivi.rs`, `src/kv_quant.rs`, `src/quant.rs`) | KV-cache formats and page layout for the dynamic decode state; export binds paged KV as explicit state tensors or marks it host-managed. |
| `hanzo-bench` (`src/measure.rs`, `src/board.rs`) | Scorecard evidence schema; device JSON from the iOS/Snapdragon drivers is filed with the same fields. |
| `scripts/npu_export_prereg.py` (new, stdlib-only) | Runs the host-measurable checks (inventory, partition rule, synthetic ternary-probe detector, scorecard protocol/aggregation) and writes `raw_results.json` / `scorecard.md`. |
| `scripts/iphone_npu_bench.py` (new, host orchestrator) + `scripts/ios/` (new, Swift/Shorts driver) | On-device iPhone 17 Pro Max measurement driver the user runs to complete the `NOT_MEASURED` device cells. |

Rust placement (when the toolchain/SDKs are available):

```
hanzo-quant/src/export/
  mod.rs            # ExportTarget { CoreMl, QnnExecuTorch }, ExportOptions, ExportManifest
  ir.rs             # ExportGraph / Node / TensorType / QuantFormat / OpKind
  lowering.rs       # Hanzo operator inventory -> ExportGraph
  partition.rs      # net-saving partitioner (this document, section 4)
  coreml.rs         # ExportGraph -> ML Program (.mlpackage) via coremltools/MIL
  qnn.rs            # ExportGraph -> ExecuTorch edge program + QNN delegate partition
  ternary_probe.rs  # probe schema/verdict classifier shared with device scripts
  manifest.rs       # arch/driver/quant format/commit + SHA-256 receipts
```

CLI surface (planned, added to `hanzo-cli` alongside `quantize`/`bench`):

```
hanzo-engine export --target coreml|qnn-executorch \
  --model <path-or-repo> --quant <format> \
  --partition-cost <device-cost.json> --out <dir>
```

The command must emit `export_manifest.json` with: `commit`, source model hash,
quantization format per tensor, operator mapping table (direct/composite/host
fallback), partition decisions and predicted net saving, target arch/OS/driver
placeholder, and output artifacts (`.mlpackage`, `.pte`, QNN context binary).

## 2. Canonical intermediate representation (`ExportGraph`)

```
ExportGraph {
  nodes: Vec<Node>,            // topologically ordered, acyclic
  tensors: Vec<TensorType>,
  inputs: Vec<TensorId>,       // token_ids, positions, cache handles
  outputs: Vec<TensorId>,
  state: Vec<StateTensor>,     // KV / GDN / KV-cache page handles
}
Node { id, op: OpKind, inputs: Vec<TensorId>, outputs: Vec<TensorId>, attrs }
TensorType { shape: Vec<Dim>, dtype: DType, quant: Option<QuantFormat> }
Dim = Static(u32) | Dynamic(Batch | Seq | PastLen | Vocab)
```

### Supported operator taxonomy (from `hanzo-engine` + `hanzo-quant`)

| `OpKind` | Repo source | Core ML (`mlprogram`) | QNN / ExecuTorch delegate | Notes |
|---|---|---|---|---|
| `EmbeddingLookup` | `TokenEmbedding` in `models/quantized_zen6.rs`, `layers.rs` | `gather` on constant table | `Gather` / embedding op | Quantized tables travel packed; dequantisation is a fallback (probe). |
| `RmsNorm` / `LayerNorm` | `layers.rs::{RmsNorm, GemmaRmsNorm, layer_norm}` | composite `pow`/`reduce_mean`/`rsqrt`/`mul` (or fused if exported) | documented norm op or composite | Keep F32 accumulation. |
| `Linear` (dense) | `hanzo-quant::{UnquantLinear, Linear}`, `layers.rs::linear*` | `linear` / `matmul` (1x1 conv on ANE) | `MatMul`/`Linear` | Dense F16/BF16/F32. |
| `QuantLinear` | `hanzo-quant::IsqType` (`Q*K`, `Q4_0..Q8_0`, `AFQ2..AFQ8`, `HQQ4`, `F8E4M3`, `F8Q8`, `MXFP4`, `NVFP4`) | palettized/quantized const weights or explicit unpack | int8/int4 weight-only delegate path where SDK documents it | Any re-quantisation changes semantics; record in manifest. |
| `TernaryLinear` | `GgmlDType::{TQ1_0,TQ2_0,PQ2_0,PTQ1_0,Q1_0,Q2_0}`, `memory/solver.rs::QuantPrecision::{Ternary1_58,Ptq1_0,Pq2_0}` | **no documented native ternary dot op** -> host fallback or explicit unpack (flagged) | **no documented native ternary dot op** on standard QNN/ExecuTorch delegate -> host fallback or explicit unpack (flagged) | Subject of the ternary-semantics probe (section 5). |
| `MatMul` (QK^T, attn*V) | `ops.rs`, `models/*` attention | `matmul` | `MatMul` / `BatchMatMul` | Fuse SDPA where supported. |
| `CausalSDPA` / GQA | `models/*`, `paged_attention/*` | composite `matmul`+mask+`softmax`+`matmul`, or `scaled_dot_product_attention` when OS supports | fused attention op if delegate supports; else composite | Mask/causal semantics must be bit-for-bit explicit. |
| `RotaryEmbedding` (RoPE, YaRN) | `layers.rs::{PhiRotaryEmbedding, Llama3RotaryEmbedding}`, `models/quantized_zen6.rs` | composite slice/concat/mul/add | composite or rope op if documented | Positions as input tensor for decode graphs. |
| `Activation` (SiLU/SwiGLU/GELU/GeGLU) | `layers.rs::Activation`, `models/*` | `silu`/`gelu`/`sigmoid`/`mul` | activation ops / composite | |
| `Softmax` | `ops.rs`, `hanzo-ml` | `softmax` | `Softmax` | |
| `ResidualAdd` | `layers.rs::forward_residual*` | `add` | `Add` | |
| `KvCacheRead/Write` | `paged_attention/*`, `hanzo-paged-attn::{kivi,kv_quant,quant}` | state tensors (`MLState`) or explicit I/O buffers | delegate state / explicit I/O | Paged/KIVI dynamic gather may be host fallback. |
| `MoeRoute` (top-k gate) | `ops.rs::moe_router_topk`, `models/*` MoE | composite softmax/topk/gather; deterministic tie-break | topk/gather if supported else host boundary | Deterministic tie-break must match CPU. |
| `GdnRecurrence` (gated delta-net) | `models/gdn.rs` | host fallback (recurrence not native) | host fallback unless delegate supports scan | Hybrid models keep it on host and partition around it. |
| `HyperConnection` / QSA indexer | `models/quantized_zen6.rs` | host fallback | host fallback | Explicitly listed. |
| `Sampler` (top-k/top-p/argmax, temperature) | `hanzo-engine/src/sampler.rs` | host fallback | host fallback (outside graph) | Never inside delegate. |

Mapping statuses are exactly three: `direct`, `composite`, `host_fallback`.
No operator may be silently dropped: every node in the inventory carries an
explicit status and a host-fallback entry when not lowered.

## 3. Export pipeline (artifact + manifest)

1. **Capture**: load GGUF/safetensors via `hanzo-engine` loaders, emit
   `ExportGraph` with quantization formats preserved from `QTensor`/`GgmlDType`
   metadata (GGUF reader: `hanzo-engine/src/gguf/content.rs`).
2. **Validate**: shape/dtype/quant checks, dynamic-axis contract, causal mask
   check, deterministic tie-break check; fail closed on any unknown op.
3. **Partition** (section 4): decide delegate regions using the device cost
   model; emit host/delegate boundary table.
4. **Lower**:
   - Core ML: emit MIL program (`mlprogram`, iOS deployment target recorded),
     bind KV state as `MLState` or explicit buffers, write `.mlpackage`.
   - QNN/ExecuTorch: emit ExecuTorch edge IR (`.pte`) with the Qualcomm QNN
     backend partitioner configured from the same boundary table; offline
     compile QNN context binary on a machine with the Qualcomm SDK.
5. **Probe** (section 5): run the ternary-semantics probe on the target device
   before any performance claim.
6. **Manifest**: `export_manifest.json` + artifact hashes; every scorecard run
   records GPU/NPU/CPU arch, OS/driver, quantization format, commit.

## 4. Partitioning rule: avoided compute vs transfer + sync overhead

Definition (matches `PREREGISTRATION.md`):

For a candidate delegate region `R` (a connected subgraph of `ExportGraph`):

```
avoided_compute(R) = flops_eff(R) * (1 / rate_ref - 1 / rate_delegate)
transfer_bytes(R)  = sum over cut edges (producer inside R, consumer outside,
                     or vice versa) of tensor_bytes(edge)
transfer_cost(R)   = transfer_bytes(R) / bandwidth + pack_unpack_cost(R)
sync_overhead(R)   = transitions(R) * sync_latency
net_saving(R)      = avoided_compute(R) - transfer_cost(R) - sync_overhead(R)
```

- `flops_eff` counts actual matmul/attention/MLP work (host-fallback nodes have
  zero delegate FLOPs; unsupported ops break a region).
- `rate_ref`, `rate_delegate` (FLOP/s), `bandwidth` (B/s), `sync_latency` (s)
  and `pack_unpack_cost` are read from a **calibrated device cost file**
  (`partition-cost.json`) produced on the target device; the host harness uses
  declared synthetic rates and marks them as such.
- `transitions(R)` counts boundary crossings (one CPU→NPU entry and one
  NPU→CPU exit per contiguous region; isolated single-op regions are never
  emitted because they fail the strict inequality unless compute dominates).
- A boundary is emitted **only if `net_saving(R) > 0`** (strict). Equal cost
  (`net_saving == 0`) is not a cut. Multiple disjoint regions are evaluated
  independently; if two regions share a boundary, transfers are counted once
  per cut edge.
- Reject any region whose inclusion regresses p95 ITL or memory in the
  end-to-end scorecard (anti-microbenchmark rule G5) even if predicted net
  saving is positive.

### Algorithm

- Exact oracle for small graphs (`n <= 12`): enumerate all valid delegate
  subsets / cut configurations, compute total net saving with transfer+sync
  counted per cut edge/transition, select the maximum positive saving
  configuration (ties: fewer boundaries).
- Production greedy region grower for decoder DAGs: seed at the highest-FLOP
  supported op, expand across edges while marginal `net_saving > 0` and the
  region has no unsupported/cyclic dependency; repeat on remaining nodes;
  compare with oracle on boundary cases.
- On host the harness runs both and checks oracle agreement (pre-registered G2).

## 5. Ternary-semantics probe (does the delegate execute compressed ternary?)

The delegate may accept a tensor named "ternary" but internally expand to
int8/fp16. The probe classifies a device run from **multiple independent
signals**:

| Probe | Measurement | Native indication |
|---|---|---|
| P1 resident footprint | `resident_weight_bytes * 8 / weight_count` | ≤ 2.5 bpw (no expansion to ≥ 4 bpw / 8 bpw / 16 bpw) |
| P2 execution trace | Instruments/os_signpost (iOS), QNN/ExecuTorch profiler kernels | no dequantise/expand copy to int8/fp16/bf16; packed load + ternary/integer kernel |
| P3 arithmetic path | kernel/op names and intermediate dtypes if exposed | ternary/int dot with per-group f16 scale; no fp16 GEMM after unpack |
| P4 numeric agreement | output vs independent compressed-ternary reference | cosine ≥ 0.999, relative L2 ≤ 1e-3 (accumulation-order tolerance) |
| P5 decode scaling | tokens/s and J/token vs fp16/int8 baseline at same shapes | bandwidth tracks packed bytes (1.75–2.125 bpw), not 8/16 bpw |

Verdicts (pre-registered):

- `NATIVE_COMPRESSED_TERNARY`: P1 ≤ 2.5 bpw, P2/P3 show no dequantisation, P4
  agrees.
- `DELEGATE_DEQUANTISES_TERNARY`: P1 ≥ 4.0 bpw, or P2/P3 show dequantise to
  int8/fp16/bf16. Valid negative answer to issue #48's research question.
- `HOST_FALLBACK`: ternary node not delegated (runs on CPU/GPU reference).
- `INCONCLUSIVE`: missing trace/instrumentation; cannot support a native claim.

Host harness validates the verdict classifier on synthetic traces only; the
device driver records P1–P5 per run, and `raw_results.json` marks real-device
probe results `NOT_MEASURED` until the user runs it on iPhone / Snapdragon.

## 6. Performance measurement protocol (target devices)

- **iPhone 17 Pro Max (Core ML)**: `scripts/ios/` driver (Swift/Objective-C with
  Core ML + `os_signpost` + `Xcode Instruments`/`MetricKit` power/energy; cold
  run after reboot/cache purge; warm run; 5-minute sustained decode loop;
  physical footprint peak; record A19 Pro architecture, iOS/driver version,
  quant format, commit).
- **Snapdragon (QNN/ExecuTorch)**: equivalent QNN/ExecuTorch profiler run
  (cold/warm load, 5-minute sustained decode, QNN memory counters, energy via
  device power rail instrumentation, record SoC/Hexagon arch, driver, quant
  format, commit). No Snapdragon device is present on this host.
- **Shared matrix**: 4B/9B/27B models, deterministic prompts and seeds, cold and
  warm TTFT, p50/p95 inter-token latency, full 20-turn coding-agent wall time,
  peak memory, energy per token, greedy output match vs baseline, quality
  regression on the 20-turn coding-agent suite.
- Reject any change that wins a microbenchmark but regresses end-to-end.
