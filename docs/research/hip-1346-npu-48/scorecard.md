# Bounty #48 scorecard — NPU-native low-bit inference (host-side pre-registered run)

Pre-registration: `PREREGISTRATION.md` · spec: `EXPORT_PATH_SPEC.md` · harness: `scripts/npu_export_prereg.py` · raw data: `raw_results.json`

## Decision

**NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE**

| gate | status |
|---|---|
| G1 export coverage (≥ 0.95 FLOP, 0 unlisted fallback) | **FAIL** (min FLOP coverage 0.049; unlisted fallback 0) |
| G2 partitioning rule (0 non-positive cuts, oracle agreement 1.000) | **PASS** (oracle 1.000, greedy 1.000, non-positive emitted 0) |
| G3 ternary-probe protocol (synthetic detector accuracy 1.000) | **PASS** (accuracy 1.000 on 40 synthetic traces; real delegate **NOT_MEASURED**) |
| G4 end-to-end device scorecard (iPhone 17 Pro Max + Snapdragon, 4B/9B/27B, 20-turn) | **NOT_MEASURED** — no iPhone 17 Pro Max / Snapdragon / Core ML / QNN / ExecuTorch / 4B-9B-27B weights on host |
| G5 anti-microbenchmark gate logic | **PASS** (self-tests 6/6) |

Failed host gates: G1_export_coverage.

Key findings (host-measurable, synthetic/analytic):
- Dense and Q4K decoder operator inventories map at **100% FLOP coverage** on both
  Core ML and QNN/ExecuTorch (`direct` + `composite`), with zero unlisted fallbacks.
- Compressed ternary linear (`TQ1_0/TQ2_0/PTQ1_0/PQ2_0`) has **no documented native
  ternary dot op** in either backend surface and is classified `host_fallback`, so
  ternary-model FLOP coverage collapses below the 0.95 threshold. A delegate that
  accepts a "ternary" tensor must therefore be probed for silent dequantisation.
- Hybrid GDN models (KIVI/HIP-1346 ratio 9/27, 10/30, 16/48 attention/GDN layers)
  fall below 0.95 FLOP coverage because `GdnRecurrence` is host fallback.
- Partition rule `avoided_compute > transfer + sync_overhead` emits zero
  non-positive boundaries and matches the exhaustive oracle on all small DAGs;
  the exactly-equal-cost case is not cut (strict inequality).
- This is a valid **negative/fail-closed** result under issue #48 triage: no
  NPU/device claim is made; method, synthetic numbers and the device protocol are
  published for the follow-up iPhone 17 Pro Max / Snapdragon run.

## Environment

| field | value |
|---|---|
| backend | cpu-simulation |
| gpu / npu | none / none |
| devices | none (iPhone 17 Pro Max and Snapdragon NOT_MEASURED) |
| quantization | synthetic operator inventory; ternary formats from repo codecs (no model weights) |
| platform | Windows-10-10.0.19045-SP0 |
| machine | AMD64 |
| processor | Intel64 Family 6 Model 94 Stepping 3, GenuineIntel |
| python | 3.12.8 |
| commit | `03c9f45` (dirty=True) |
| seed / trials | 1348 / 5 |
| elapsed_ms | 36.666 |

## G1 — operator export inventory (synthetic representative 4B/9B/27B shapes)

| shape:scenario | CoreML op cov | CoreML FLOP cov | CoreML fallback ops | QNN op cov | QNN FLOP cov | QNN fallback ops |
|---|---|---|---|---|---|---|
| 4B:dense_f16_decoder | 0.950 | 0.999 | 1 | 0.950 | 0.999 | 1 |
| 4B:q4k_decoder | 0.950 | 0.999 | 1 | 0.950 | 0.999 | 1 |
| 4B:ternary_decoder | 0.600 | 0.109 | 8 | 0.600 | 0.109 | 8 |
| 4B:hybrid_q4k | 0.792 | 0.831 | 5 | 0.792 | 0.831 | 5 |
| 4B:hybrid_ternary | 0.500 | 0.091 | 12 | 0.500 | 0.091 | 12 |
| 9B:dense_f16_decoder | 0.950 | 1.000 | 1 | 0.950 | 1.000 | 1 |
| 9B:q4k_decoder | 0.950 | 1.000 | 1 | 0.950 | 1.000 | 1 |
| 9B:ternary_decoder | 0.600 | 0.072 | 8 | 0.600 | 0.072 | 8 |
| 9B:hybrid_q4k | 0.792 | 0.823 | 5 | 0.792 | 0.823 | 5 |
| 9B:hybrid_ternary | 0.500 | 0.060 | 12 | 0.500 | 0.060 | 12 |
| 27B:dense_f16_decoder | 0.950 | 1.000 | 1 | 0.950 | 1.000 | 1 |
| 27B:q4k_decoder | 0.950 | 1.000 | 1 | 0.950 | 1.000 | 1 |
| 27B:ternary_decoder | 0.600 | 0.061 | 8 | 0.600 | 0.061 | 8 |
| 27B:hybrid_q4k | 0.792 | 0.817 | 5 | 0.792 | 0.817 | 5 |
| 27B:hybrid_ternary | 0.500 | 0.049 | 12 | 0.500 | 0.049 | 12 |

Worst scenario per backend: CoreML `27B:hybrid_ternary` (0.049),
QNN `27B:hybrid_ternary` (0.049).

## G2 — partitioning boundary cases (rule vs exhaustive oracle)

Synthetic cost model (declared, not measured on hardware): `rate_ref=1.07374e+09` FLOP/s,
`rate_delegate=1.09951e+12` FLOP/s,
`bandwidth=1.07374e+09` B/s,
`sync=1.52588e-05` s/transition,
`pack=9.53674e-07` s/cut edge.

| case | selected | oracle | avoided_compute | transfer_cost | sync_overhead | net_saving | oracle match |
|---|---|---|---|---|---|---|---|
| profitable_cut | [0, 1, 2, 3, 4, 5] | [0, 1, 2, 3, 4, 5] | 95.9062 | 0 | 1.52588e-05 | 95.9062 | yes |
| unprofitable_cut | [] | [] | 0 | 0 | 0 | 0 | yes |
| equal_cost | [] | [] | 0 | 0 | 0 | 0 | yes |
| chain_of_unsupported | [] | [] | 0 | 0 | 0 | 0 | yes |
| multi_consumer_fanout | [0, 1] | [0, 1] | 31.9688 | 0.000979424 | 3.05176e-05 | 31.9677 | yes |

Oracle agreement: 1.000 · greedy agreement: 1.000 · non-positive emitted: 0.

Equal-cost boundary probe (subset `0`, must not cut): avoided_compute=1023.0, transfer_cost=1022.999969482422, sync_overhead=3.0517578e-05, net_saving=0.0, emitted=[].

### Synthetic decoder DAGs (`q4k` and `ternary` scenarios, 5 trials each)

| shape:scenario:regime | mean net saving | trials with region | mean supported runs | non-positive emitted |
|---|---|---|---|---|
| 4B:q4k:low_fallback | 0.180729 | 5/5 | 1.00 | 0 |
| 4B:q4k:boundary | 2.86828e-05 | 5/5 | 2.00 | 0 |
| 4B:q4k:transfer_dominated | 0 | 0/5 | 2.00 | 0 |
| 4B:ternary:low_fallback | 0.0196498 | 5/5 | 5.00 | 0 |
| 4B:ternary:boundary | 0 | 0/5 | 5.00 | 0 |
| 4B:ternary:transfer_dominated | 0 | 0/5 | 5.00 | 0 |
| 9B:q4k:low_fallback | 0.437506 | 5/5 | 1.00 | 0 |
| 9B:q4k:boundary | 0.000139591 | 5/5 | 2.00 | 0 |
| 9B:q4k:transfer_dominated | 0 | 0/5 | 2.00 | 0 |
| 9B:ternary:low_fallback | 0.031509 | 5/5 | 5.00 | 0 |
| 9B:ternary:boundary | 0 | 0/5 | 5.00 | 0 |
| 9B:ternary:transfer_dominated | 0 | 0/5 | 5.00 | 0 |
| 27B:q4k:low_fallback | 0.654206 | 5/5 | 1.00 | 0 |
| 27B:q4k:boundary | 0.000244124 | 5/5 | 2.00 | 0 |
| 27B:q4k:transfer_dominated | 0 | 0/5 | 2.00 | 0 |
| 27B:ternary:low_fallback | 0.0394025 | 5/5 | 5.00 | 0 |
| 27B:ternary:boundary | 0 | 0/5 | 5.00 | 0 |
| 27B:ternary:transfer_dominated | 0 | 0/5 | 5.00 | 0 |

## G3 — ternary-semantics probe (synthetic traces only)

Synthetic detector accuracy: **1.000** (40/40).
Classifications: `{"DELEGATE_DEQUANTISES_TERNARY": 10, "HOST_FALLBACK": 5, "INCONCLUSIVE": 5, "NATIVE_COMPRESSED_TERNARY": 20}`.
Formula bpw: `{"PQ2_0": 2.125, "PTQ1_0": 1.75, "TERNARY_ABSMEAN_1_58": 1.835, "TQ1_0": 1.6875, "TQ2_0": 2.0625}`.

Real device probe status: **NOT_MEASURED** — no Core ML/QNN/ExecuTorch delegate or target device on this host.
No claim is made that Core ML or QNN executes or dequantises ternary weights until
the probe in `EXPORT_PATH_SPEC.md` section 5 is run on the target device.

## G4 — end-to-end scorecard (all NOT_MEASURED on this host)

| dimension | metric | iPhone 17 Pro Max (Core ML) | Snapdragon (QNN/ExecuTorch) |
|---|---|---|---|
| Performance | cold load | NOT_MEASURED | NOT_MEASURED |
| Performance | warm TTFT | NOT_MEASURED | NOT_MEASURED |
| Performance | p50/p95 inter-token latency | NOT_MEASURED | NOT_MEASURED |
| Performance | full 20-turn agent-loop wall time | NOT_MEASURED | NOT_MEASURED |
| Performance | peak memory | NOT_MEASURED | NOT_MEASURED |
| Performance | energy per token | NOT_MEASURED | NOT_MEASURED |
| Correctness | output correctness | NOT_MEASURED | NOT_MEASURED |
| Quality | quality regression (4B/9B/27B + 20-turn) | NOT_MEASURED | NOT_MEASURED |

Required per-run metadata: GPU/NPU/CPU architecture, driver/OS version, quantization
format, commit, sustained decode window (300 s), shared matrix 4B/9B/27B, 20-turn
coding-agent benchmark (prompts from `hanzo-cli/examples/zen6_agent_20turn_bench.rs`).

## Scorecard / gate logic self-tests

| check | expected | got | result |
|---|---|---|---|
| percentile_p50_nearest_rank | 5.0 | 5 | PASS |
| percentile_p95_nearest_rank | 10.0 | 10 | PASS |
| percentile_p95_100 | 95.0 | 95 | PASS |
| gate_pass_case | ('PASS', 'OK') | ('PASS', 'OK') | PASS |
| microbench_win_e2e_regress_rejected | ('FAIL', 'REJECTED') | ('FAIL', 'REJECTED') | PASS |
| quality_regression_rejected | ('FAIL', 'REJECTED') | ('FAIL', 'REJECTED') | PASS |

## Limitations (declared in the pre-registration)

- All numbers above are CPU-only synthetic/analytic fixtures; no Core ML / QNN /
  ExecuTorch SDK, no iPhone 17 Pro Max, no Snapdragon, no 4B/9B/27B weights.
- Operator mapping status is a documented-surface classification to be verified
  against the installed SDK op sets and the on-device ternary probe.
- No microbenchmark or device speedup is claimed; a positive result requires G1–G5
  from real device measurements, including the 20-turn coding-agent benchmark.
