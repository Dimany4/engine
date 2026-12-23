# Bounty #52 scorecard — long-context cache selection

Pre-registration: `PREREGISTRATION.md` · harness: `scripts/cache_selection_prereg.py` · raw data: `raw_results.json`

## Decision

**NEGATIVE_NOT_SAFE_AS_UNIVERSAL_TRANSFORMATION**

Pre-registered classifier gate: **FAIL** (requires 0 false-streaming, retrieval recall ≥ 0.90, streaming precision ≥ 0.90).
End-to-end model gate: **NOT_MEASURED** — no GPU and no 4B/9B/27B model weights on this host.

A retrieval head whose distant reference is rare (1 in 512 queries: code edit / repo QA) is
misclassified as **streaming** by the cumulative `old_key_fraction ≤ 0.10 && avg_distance < 64`
rule: its old-key weight dilutes below the streaming threshold while the mean distance stays
below 64. Dropping old KV keys for that head would lose the very token it needs. The measured
false-streaming rate is 0.200, so the threshold rule is
**not a safe universal transformation** without per-model offline calibration on real attention
weights. Per issue #52 triage, a valid negative result completes the bounty.

## Environment

| field | value |
|---|---|
| backend | cpu-simulation |
| gpu | none |
| quantization | none (synthetic access telemetry, no model weights) |
| platform | Windows-10-10.0.19045-SP0 |
| machine | AMD64 |
| processor | Intel64 Family 6 Model 94 Stepping 3, GenuineIntel |
| python | 3.12.8 |
| commit | `6c6bc5e` (dirty=False) |
| seed / trials | 1346 / 5 |
| elapsed_ms | 110.313 |

## Classifier results (measured, synthetic telemetry)

| workload | truth retrieval/streaming | retrieval recall | retrieval precision | streaming precision | false-streaming | false-streaming rate | adaptive-on-retrieval |
|---|---|---|---|---|---|---|---|
| needle_in_haystack | 40 / 120 | 1.000 | 1.000 | 1.000 | 0 | 0.000 | 0 |
| rare_distant_reference | 40 / 120 | 0.000 | 0.000 | 1.000 | 40 | 1.000 | 0 |
| diluted_retrieval | 40 / 120 | 0.050 | 1.000 | 1.000 | 0 | 0.000 | 38 |
| threshold_cliff | 80 / 80 | 0.500 | 1.000 | 1.000 | 0 | 0.000 | 40 |

Pooled: retrieval recall 0.410, retrieval precision
1.000, streaming precision 1.000,
false-streaming 40 heads (rate 0.200).

## Issue #52 five-dimension scorecard

| dimension | metric | value | status |
|---|---|---|---|
| Cost | $ / 1M useful tokens incl. verification/settlement | — | NOT_MEASURED (no model run) |
| Performance | cold/warm TTFT | — | NOT_MEASURED (no GPU/model) |
| Performance | p50/p95 inter-token latency | — | NOT_MEASURED |
| Performance | full agent-loop wall time (20-turn coding agent) | — | NOT_MEASURED |
| Performance | peak memory | — | NOT_MEASURED |
| Performance | energy per token | — | NOT_MEASURED |
| Trust | head-classification false-streaming rate | 0.200 | MEASURED (synthetic telemetry) |
| Trust | retrieval recall / precision | 0.410 / 1.000 | MEASURED (synthetic telemetry) |
| Correctness | output correctness / quality regression | — | NOT_MEASURED (no model run) |
| Decentralization | share without Hanzo infra | n/a | not applicable to this research bounty |
| Sovereignty | export/migrate/fork | harness + JSON are standalone | reproducible offline |

## Limitations (declared in the pre-registration)

- Synthetic per-head access telemetry, not real attention weights from a Zen checkpoint.
- No 4B/9B/27B model matrix, no 20-turn coding-agent benchmark, no GPU/NPU timing, memory or energy.
- `cache_selection.rs` integration uses `context_lens` and a uniform old-key proxy, not measured head attention.
- Result is a **negative result** for the threshold heuristic as a universal rule; per-model offline
  calibration on train/held-out splits remains required before any production eviction path.
