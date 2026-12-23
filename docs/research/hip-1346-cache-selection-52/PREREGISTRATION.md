# Pre-registration — bounty #52: long-context cache selection (retrieval vs streaming heads)

- **Issue:** hanzoai/engine#52 (HIP-1346)
- **Registered:** 2026-12-23 (before running the harness for the record)
- **Branch:** `bounty-52-cache-selection`
- **Harness:** `scripts/cache_selection_prereg.py`
- **Raw data (written by the harness):** `docs/research/hip-1346-cache-selection-52/raw_results.json`
- **Scorecard (written by the harness):** `docs/research/hip-1346-cache-selection-52/scorecard.md`

This document fixes the hypotheses, workloads, metric definitions, thresholds and
decision rule **before** the run. Nothing below was tuned after seeing the numbers.

## Question

Can attention heads be classified as **retrieval** (need full context) vs
**streaming** (short history suffices) from online per-head access metrics alone,
using the fixed thresholds implemented in
`hanzo-kv-fabric/src/cache_strategy.rs` (`retrieval_threshold = 0.30`,
`streaming_threshold = 0.10`, `min_queries = 128`, `avg_distance < 64`), so that
streaming heads' old KV keys can be dropped/quantized while retrieval heads keep
the full KV window — with no end-to-end quality regression?

The issue notes: *"Needs offline calibration per model; not a safe universal
transformation."* This study tests the universal-threshold hypothesis and treats
the following pre-specified negative result as a valid completion.

## Scope of this run (declared before the run)

Host capabilities: CPU-only Windows machine, no GPU/NPU, no 4B/9B/27B model
weights, no Zen checkpoint. Therefore this run measures **only** the head
classifier on synthetic access telemetry. The end-to-end model scorecard
(cold/warm TTFT, p50/p95 inter-token latency, full 20-turn agent-loop wall time,
peak memory, energy per token, output correctness, quality regression on the
4B/9B/27B matrix and 20-turn coding-agent benchmark) is **NOT_MEASURED** and the
end-to-end gate is treated as **FAILED**.

## Hypotheses

- **H1 (safe separation):** the threshold rule classifies heads with
  `old_key_fraction ≥ 0.30` as Retrieval and `old_key_fraction ≤ 0.10 AND
  avg_distance < 64` as Streaming without classifying any ground-truth Retrieval
  head as Streaming (**false-streaming = 0**).
- **H2 (recall):** every ground-truth Retrieval head is classified Retrieval
  (**retrieval recall ≥ 0.90**).
- **H3 (streaming precision):** heads classified Streaming are ground-truth
  Streaming (**streaming precision ≥ 0.90**).
- **H0 (null / expected negative):** rare distant references dilute the
  cumulative old-key fraction below 0.10 while the mean distance stays below 64,
  producing **false-streaming > 0**; the threshold rule is not safe as a
  universal transformation.

## Workloads (synthetic access telemetry; deterministic, seeded)

All workloads use 32 heads per trial, 5 trials (seeds 1346..1350), queries per
head as listed. Ground truth is assigned per head before any telemetry is
generated.

1. **`needle_in_haystack`** — 8 Retrieval heads (every query attends a distant
   needle at distance ≈ 4096 with old-key weight ≈ 0.60), 24 Streaming heads
   (distance ≈ 12, old-key weight ≈ 0.02); 256 queries/head.
2. **`rare_distant_reference`** — models repository-level QA / code edits needing
   old context: 8 Retrieval heads where one query in 512 needs a distant key
   (distance 4096, weight 0.90) and the remaining queries are local (distance
   ≈ 4, weight ≈ 0.01); 24 Streaming heads (distance ≈ 8, weight ≈ 0.01);
   512 queries/head.
3. **`diluted_retrieval`** — 8 Retrieval heads where 30% of queries need distant
   context (distance 4096, weight 0.90) and 70% are local; 24 Streaming heads;
   600 queries/head.
4. **`threshold_cliff`** — 16 Retrieval heads fixed at old-key fraction 0.299 or
   0.301 (boundary probe), 16 Streaming heads; 200 queries/head.

## Metric definitions

Per trial, per head: accumulate `queries`, `total_attention_distance`,
`old_weight_sum`, `total_weight_sum`; at the end of the run apply the exact
classifier from `cache_strategy.rs`:

```
if queries < 128:                                  adaptive
elif old_weight_sum / total_weight_sum >= 0.30:    retrieval
elif old_weight_sum / total_weight_sum <= 0.10 and total_distance / queries < 64: streaming
else:                                              adaptive
```

- **false-streaming**: ground-truth Retrieval classified Streaming (old keys
  eligible for drop ⇒ potential quality regression).
- **false-retrieval**: ground-truth Streaming classified Retrieval (kept full ⇒
  only memory/latency cost, no correctness risk).
- **adaptive-on-retrieval / adaptive-on-streaming**: left unclassified (safe
  default: full retention; no quality risk, no KV savings).
- **retrieval recall** = TP(retrieval) / (TP(retrieval) + FN(retrieval));
  **retrieval precision** = TP(retrieval) / (TP(retrieval) + FP(retrieval));
  **streaming precision** = TP(streaming) / (TP(streaming) + FP(retrieval)).

## Pre-registered decision rule

The study is **POSITIVE** only if **all** of the following hold:

1. `false_streaming == 0` pooled across all workloads and trials;
2. `retrieval_recall ≥ 0.90`;
3. `streaming_precision ≥ 0.90`;
4. Empirical end-to-end scorecard on the 4B/9B/27B matrix + 20-turn coding-agent
   benchmark showing: no quality regression, no output-correctness regression,
   and ≥10% peak-KV-memory or cold/warm-TTFT improvement on at least one
   long-context workload with no significant p50/p95 inter-token latency
   regression, using a real Zen checkpoint. (Trust is reported as classification
   false-streaming rate; cryptographic proofs, hardware attestations and
   economic verification are not claimed.)

Otherwise the study is **NEGATIVE (not safe as universal transformation)**.
Per issue #52 triage, a pre-registered reproducible negative result is a valid
completion. A NEGATIVE result also fixes the production contract:
`select_cache_strategy` stays fail-closed (`NotCalibrated`) until a per-model
offline calibration on that model's own train/held-out split with real attention
weights is recorded.

## Exclusions / known deviations

- Synthetic telemetry is not derived from real attention weights; the wrapper in
  `hanzo-paged-attn/src/cache_integration.rs` uses `context_lens` and a uniform
  old-key proxy, so it is telemetry plumbing only.
- No 4B/9B/27B model run, no 20-turn coding-agent run, no GPU/NPU timing, memory
  or energy measurement on this host.
- No production eviction/scheduler wiring is claimed by this PR; the scheduler
  hook (`HeadStrategyRegistry::should_drop_old_keys`) defaults to false for
  unclassified heads.
- Changes to the classifier observed while reviewing the implementation (fixing
  the `AdaptiveSelector::new` head-count bug, guarding rotation at step 0,
  making overrides take `&self` safely, and making calibration fail-closed) were
  made **before** this run and are listed in `README.md`.

## Reproduce

```bash
python scripts/cache_selection_prereg.py --write-docs
```

The harness has no third-party dependencies, seeds every workload and writes
`raw_results.json` and `scorecard.md` into this directory.
