# Bounty #48 — NPU-native low-bit inference (HIP-1346)

Pre-registered, fail-closed host study for hanzoai/engine#48.

| file | purpose |
|---|---|
| `PREREGISTRATION.md` | hypotheses H1–H5 + H0, workloads, metric definitions, G1–G5 thresholds, decision rule, declared host scope/limitations |
| `EXPORT_PATH_SPEC.md` | export path and partitioning spec: `ExportGraph`, operator taxonomy for Core ML / QNN / ExecuTorch, `avoided_compute > transfer + sync_overhead`, ternary-semantics probe P1–P5 |
| `LICENSING_REVIEW.md` | licensing review of Apple Core ML / coremltools, Qualcomm QNN, ExecuTorch, T-MAN (study-only) and model weights |
| `raw_results.json` | raw host harness output (deterministic; seed 1348, 5 trials) |
| `scorecard.md` | host scorecard + verdict + `NOT_MEASURED` device matrix |

## Reproduce

```bash
python scripts/npu_export_prereg.py --write-docs
python scripts/npu_export_prereg_test.py
python scripts/iphone_npu_bench.py selftest
python -m py_compile scripts/npu_export_prereg.py scripts/iphone_npu_bench.py
```

## Current verdict

`NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE` (valid negative result per
issue #48 triage):

- **G1 export coverage — FAIL:** dense/Q4K decoder inventories cover 99.9–100% FLOPs on both
  Core ML and QNN surfaces, but compressed ternary linear (`TQ1_0`/`TQ2_0`/`PTQ1_0`/`PQ2_0`)
  has no documented native ternary dot op and is `host_fallback`; hybrid GDN recurrence is also
  `host_fallback`. Ternary/hybrid FLOP coverage is below 0.95.
- **G2 partitioning — PASS:** strict `avoided_compute > transfer + sync` emits zero
  non-positive boundaries; oracle agreement 1.000; equal-cost probe is not cut.
- **G3 ternary-probe protocol — PASS** on synthetic traces only (40/40); real delegate is
  `NOT_MEASURED`.
- **G4 end-to-end device scorecard — NOT_MEASURED:** no iPhone/Snapdragon/Core ML/QNN/
  ExecuTorch/4B-9B-27B weights on the host.
- **G5 anti-microbenchmark logic — PASS** (self-tests).

## Device follow-up (iPhone 17 Pro Max / Snapdragon)

See `scripts/ios/README.md` and `scripts/ios/NpuBench.swift`. The 20-turn coding-agent prompts
are exported verbatim from `hanzo-cli/examples/zen6_agent_20turn_bench.rs` into
`scripts/ios/prompts_20turn.json`. Feed the resulting device JSON into:

```bash
python scripts/iphone_npu_bench.py score --device-json <run.json> \
  --baseline-json <baseline.json> --out-dir <dir>
```

No speedup, memory, energy or quality claim is made until real device runs satisfy G1–G5.
