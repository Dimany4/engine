# Bounty #52 — long-context cache selection: retrieval heads vs streaming heads

Pre-registered, reproducible evaluation of the per-head cache-selection heuristic
in `hanzo-kv-fabric/src/cache_strategy.rs` and its paged-attention integration in
`hanzo-paged-attn/src/cache_selection.rs`.

| file | what it is |
|---|---|
| `PREREGISTRATION.md` | hypotheses, workloads, metric definitions, decision rule fixed before the run |
| `raw_results.json` | raw per-workload / per-trial summary data produced by the harness (full per-head trials are reproducible by running the harness) |
| `scorecard.md` | issue #52 five-dimension scorecard + classifier table (generated) |
| `../../../scripts/cache_selection_prereg.py` | stdlib-only reproducible harness (`--write-docs` regenerates the two files above) |

## Result (negative, valid completion per issue #52 triage)

**Decision: `NEGATIVE_NOT_SAFE_AS_UNIVERSAL_TRANSFORMATION`.**

The fixed threshold rule in `AdaptiveSelector` (`old_key_fraction ≥ 0.30` →
Retrieval; `old_key_fraction ≤ 0.10 AND avg_distance < 64` → Streaming;
`min_queries = 128`) is **not safe as a universal transformation**:

| workload (synthetic telemetry, 32 heads, 5 trials, seed 1346) | retrieval/streaming truth | retrieval recall | streaming precision | false-streaming | adaptive-on-retrieval |
|---|---|---|---|---|---|
| `needle_in_haystack` | 40 / 120 | 1.000 | 1.000 | 0 | 0 |
| `rare_distant_reference` (1 distant ref in 512 queries) | 40 / 120 | 0.000 | 0.750 | **40 (rate 1.000)** | 0 |
| `diluted_retrieval` (30% distant queries) | 40 / 120 | 0.050 | 1.000 | 0 | 38 |
| `threshold_cliff` (old fraction 0.299 / 0.301) | 80 / 80 | 0.500 | 1.000 | 0 | 40 |
| **pooled** | 200 / 440 | 0.410 | 0.917 | **40 (rate 0.200)** | 78 |

Metric correction after review (2026-12-24): `streaming_precision` is
`TP(streaming) / (TP(streaming) + FP(streaming))`, where false-streaming
retrieval heads classified Streaming are false positives for the Streaming
class. The previous harness omitted the `fp_stream` increment and used the
wrong denominator, reporting `1.000`; the corrected pooled value is `0.917`
(`0.750` on `rare_distant_reference`), and the decision is unchanged.

Mechanism: a retrieval head whose distant reference is **rare** (repository QA,
code edits needing an old line) dilutes its cumulative old-key fraction below
`0.10` while its mean attention distance stays below `64`, so the rule labels it
**streaming** — old KV keys would be dropped for the head that needs them. The
same cliff mislabels `0.299` old-weight retrieval heads as `adaptive` (no
savings) while `0.301` becomes retrieval. This matches the issue's warning:
*offline calibration per model is required; not a safe universal transformation*.

The end-to-end model gate (4B/9B/27B matrix, cold/warm TTFT, p50/p95
inter-token latency, 20-turn coding-agent wall time, peak memory, energy/token,
output correctness, quality regression on a real Zen checkpoint) is
**NOT_MEASURED**: this host has no GPU/NPU and no model weights. It is reported
as `NOT_MEASURED` in `scorecard.md`, not as a pass.

## Reproduce

```bash
python scripts/cache_selection_prereg.py --write-docs
```

The harness is deterministic (seed `1346`), uses only the Python standard
library, mirrors the Rust classifier exactly, and rewrites `raw_results.json` and
`scorecard.md`. It runs in ~0.1 s on CPU.

## What changed in the canonical crates

The PR integrates into existing crates (no standalone crate, MIT headers,
workspace deps) and fixes correctness issues found while preparing this run:

- `hanzo-kv-fabric/src/cache_strategy.rs`
  - `AdaptiveConfig` carries `num_heads` (default 32); `AdaptiveSelector::new`
    sizes its tables from it instead of accidentally using `min_queries`.
    Added `with_heads_and_config`.
  - Overrides are stored under a lock so `force_strategy` / `unforce_strategy`
    compile and are safe under `&self`; reclassification reads the live table.
  - Rotation no longer reclassifies at step 0.
  - `select_cache_strategy` is **fail-closed**: it returns
    `NotCalibrated` for any model id without a recorded real offline calibration
    (the previous placeholder matched every id via a self-referential hash).
- `hanzo-paged-attn/src/cache_selection.rs`
  - `HeadStrategyRegistry::with_config(head_count, cfg)` respects `head_count`.
  - Added scheduler-facing `page_tag_for(head_idx)` and
    `should_drop_old_keys(head_idx)`; unclassified/adaptive heads default to full
    retention (fail-safe), only definitively Streaming heads are droppable.
- `hanzo-paged-attn/src/cache_integration.rs`
  - Rewritten to call the canonical `crate::paged_attention` op instead of
    referencing a private struct that did not exist; module is compiled only
    under `cfg(all(feature = "cuda", target_family = "unix"))` where the op
    exists.
  - Uses `context_lens` as an attention-distance proxy and a uniform old-key
    proxy. This is telemetry plumbing, not measured attention weights — hence the
    negative result above; a real-attention-weight probe plus per-model offline
    calibration is the required next step before any eviction path is enabled.
- License: MIT (matches workspace); DuoAttention (arXiv:2410.10819) is a
  study-only reference — the implementation is independent, no code copied.

## Verification notes

- This host's Rust GNU toolchain has no `dlltool.exe`, so `cargo test` could
  not be linked/run locally here; `cargo check -p hanzo-kv-fabric
  --no-default-features` and `cargo check -p hanzo-paged-attn
  --no-default-features` pass after the fix, and CI for fork PRs is not
  executed on the forge (`hanzo/ci: a fork's pull request is not run on the
  forge`). The Python harness above is the reproducible receipt for the
  research result and runs on any host.
- Suggested CI commands for a runner with a working toolchain:

```bash
cargo fmt -p hanzo-kv-fabric -p hanzo-paged-attn -- --check
cargo test -p hanzo-kv-fabric --offline cache_strategy
cargo test -p hanzo-paged-attn --offline cache_selection
python scripts/cache_selection_prereg.py --write-docs
```
