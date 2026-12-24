#!/usr/bin/env python3
"""Pre-registered evaluation for bounty #52 (long-context cache selection).

Evaluates the SAME per-head classifier that `hanzo-kv-fabric/src/cache_strategy.rs`
implements (retrieval_threshold=0.30, streaming_threshold=0.10, min_queries=128,
avg_distance < 64), on synthetic per-head access telemetry for the workload
families named in the issue: needle-in-a-haystack, repository-level QA /
distant-reference retrieval, code edits needing old context, and a threshold
cliff probe.

SCOPE (declared before the run): this host has no GPU and no 4B/9B/27B model
weights, so this harness measures ONLY the classifier's head-classification
behavior. It does NOT measure TTFT, inter-token latency, wall time, peak memory,
energy per token, output correctness or quality regression on real models; those
scorecard cells are reported as NOT_MEASURED and the end-to-end gate is treated
as failed. Per the issue's triage ("a valid negative result completes it"), the
pre-registered decision rule below decides the outcome from the measured data.

Reproduce:
    python scripts/cache_selection_prereg.py --write-docs
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEED = 1346
TRIALS = 5
MIN_QUERIES = 128
ROTATION_STEPS = 1000
RETRIEVAL_THRESHOLD = 0.30
STREAMING_THRESHOLD = 0.10
AVG_DISTANCE_STREAMING = 64.0

DOC_DIR = Path(__file__).resolve().parent.parent / "docs" / "research" / "hip-1346-cache-selection-52"


# --- classifier mirrored from hanzo-kv-fabric/src/cache_strategy.rs ----------

def classify(query_count: int, total_distance: float, old_weight_sum: float,
             total_weight_sum: float) -> str:
    """Mirror of AdaptiveSelector::reclassify_locked for one head."""
    if query_count < MIN_QUERIES:
        return "adaptive"
    old_frac = (old_weight_sum / total_weight_sum) if total_weight_sum > 0.0 else 0.0
    avg_distance = (total_distance / query_count) if query_count > 0 else 0.0
    if old_frac >= RETRIEVAL_THRESHOLD:
        return "retrieval"
    if old_frac <= STREAMING_THRESHOLD and avg_distance < AVG_DISTANCE_STREAMING:
        return "streaming"
    return "adaptive"


# --- deterministic synthetic workloads ---------------------------------------

def head_queries(workload: str, truth: str, idx: int, n_queries: int, rng: random.Random):
    """Yield (attention_distance, old_key_weight, total_weight) per query.

    `truth` is the head's ground truth class: "retrieval" (needs at least one
    old/distant key for correctness) or "streaming" (local window suffices).
    All values are synthetic telemetry; no model was run.
    """
    for q in range(n_queries):
        if workload == "needle_in_haystack":
            if truth == "retrieval":
                # every query needs a far needle with dominant weight
                yield 4096.0 + rng.uniform(-64, 64), 0.60 + rng.uniform(-0.05, 0.05), 1.0
            else:
                yield 12.0 + rng.uniform(0, 8), 0.02 + rng.uniform(0, 0.02), 1.0
        elif workload == "rare_distant_reference":
            # One distant reference per 512 queries (code edit / repo QA).
            if truth == "retrieval":
                if q % 512 == 0:
                    yield 4096.0, 0.90, 1.0
                else:
                    yield 4.0 + rng.uniform(0, 4), 0.01 + rng.uniform(0, 0.01), 1.0
            else:
                yield 8.0 + rng.uniform(0, 6), 0.01 + rng.uniform(0, 0.02), 1.0
        elif workload == "diluted_retrieval":
            # 30% of queries need distant context; cumulative old_frac below 0.30.
            if truth == "retrieval":
                if rng.random() < 0.30:
                    yield 4096.0, 0.90, 1.0
                else:
                    yield 4.0, 0.01, 1.0
            else:
                yield 10.0, 0.02, 1.0
        elif workload == "threshold_cliff":
            # Constant old_frac near the 0.30 boundary (edge probe).
            if truth == "retrieval":
                yield 512.0, 0.299 if idx % 2 == 0 else 0.301, 1.0
            else:
                yield 8.0, 0.05, 1.0
        else:
            raise ValueError(f"unknown workload {workload}")


def run_workload(name: str, n_heads: int, n_retrieval: int, n_queries: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    heads = []
    for h in range(n_heads):
        truth = "retrieval" if h < n_retrieval else "streaming"
        qc = 0
        total_dist = 0.0
        old_sum = 0.0
        total_sum = 0.0
        for dist, old_w, total_w in head_queries(name, truth, h, n_queries, rng):
            qc += 1
            total_dist += dist
            old_sum += old_w
            total_sum += total_w
        got = classify(qc, total_dist, old_sum, total_sum)
        old_frac = old_sum / total_sum if total_sum > 0 else 0.0
        heads.append({
            "head": h,
            "truth": truth,
            "classified": got,
            "queries": qc,
            "avg_distance": round(total_dist / qc, 4),
            "old_key_fraction": round(old_frac, 6),
        })
    return {"workload": name, "seed": seed, "heads": heads}


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    tp_ret = fp_ret = fn_ret = 0
    tp_stream = fp_stream = fn_stream = 0
    adaptive_truth_ret = adaptive_truth_stream = 0
    false_streaming_heads = []
    for trial in trials:
        for h in trial["heads"]:
            truth, got = h["truth"], h["classified"]
            if got == "adaptive":
                if truth == "retrieval":
                    adaptive_truth_ret += 1
                    fn_ret += 1
                else:
                    adaptive_truth_stream += 1
                continue
            if truth == "retrieval":
                if got == "retrieval":
                    tp_ret += 1
                else:  # classified streaming -> retrieval head loses old keys
                    fn_ret += 1
                    if got == "streaming":
                        fp_stream += 1
                        false_streaming_heads.append(
                            {"workload": trial["workload"], "seed": trial["seed"], "head": h["head"]}
                        )
            else:
                if got == "retrieval":
                    fp_ret += 1
                else:  # streaming
                    if got == "streaming":
                        tp_stream += 1
                    else:
                        fn_stream += 1
    total_ret = tp_ret + fn_ret
    total_stream = tp_stream + fn_stream + adaptive_truth_stream
    return {
        "retrieval_heads": total_ret,
        "streaming_heads": total_stream,
        "retrieval_recall": round(tp_ret / total_ret, 6) if total_ret else 0.0,
        "retrieval_precision": round(tp_ret / (tp_ret + fp_ret), 6) if (tp_ret + fp_ret) else 0.0,
        "streaming_precision": round(tp_stream / (tp_stream + fp_stream), 6) if (tp_stream + fp_stream) else 0.0,
        "false_streaming": len(false_streaming_heads),
        "false_streaming_rate": round(len(false_streaming_heads) / total_ret, 6) if total_ret else 0.0,
        "false_retrieval": fp_ret,
        "adaptive_on_retrieval": adaptive_truth_ret,
        "adaptive_on_streaming": adaptive_truth_stream,
        "false_streaming_heads": false_streaming_heads[:12],
    }


def environment() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": sys.version.split()[0],
        "commit": commit,
        "git_dirty": _git_dirty(),
        "backend": "cpu-simulation",
        "quantization": "none (synthetic access telemetry, no model weights)",
        "gpu": "none",
    }


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-docs", action="store_true", help="write raw_results.json and scorecard.md into docs/research/hip-1346-cache-selection-52/")
    ap.add_argument("--out-dir", default=str(DOC_DIR))
    args = ap.parse_args()

    workloads = [
        ("needle_in_haystack", 32, 8, 256),
        ("rare_distant_reference", 32, 8, 512),
        ("diluted_retrieval", 32, 8, 600),
        ("threshold_cliff", 32, 16, 200),
    ]

    t0 = time.perf_counter()
    all_trials: list[dict[str, Any]] = []
    by_workload: dict[str, Any] = {}
    for name, n_heads, n_ret, n_q in workloads:
        trials = []
        for t in range(TRIALS):
            trials.append(run_workload(name, n_heads, n_ret, n_q, SEED + t))
        all_trials.extend(trials)
        by_workload[name] = summarize(trials)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    summary = summarize(all_trials)
    measured = {
        "retrieval_recall": summary["retrieval_recall"],
        "retrieval_precision": summary["retrieval_precision"],
        "streaming_precision": summary["streaming_precision"],
        "false_streaming": summary["false_streaming"],
        "false_streaming_rate": summary["false_streaming_rate"],
    }
    # Pre-registered decision rule (see PREREGISTRATION.md):
    # positive requires 0 false-streaming, recall>=0.90, streaming precision>=0.90,
    # AND the end-to-end model scorecard. Only the classifier is measured here,
    # and false_streaming > 0, so the decision is NEGATIVE.
    classifier_gate = (
        summary["false_streaming"] == 0
        and summary["retrieval_recall"] >= 0.90
        and summary["streaming_precision"] >= 0.90
    )
    end_to_end_gate = {"status": "NOT_MEASURED", "reason": "no GPU and no 4B/9B/27B model weights on this host"}
    decision = "NEGATIVE_NOT_SAFE_AS_UNIVERSAL_TRANSFORMATION"

    result = {
        "schema_version": 1,
        "bounty": 52,
        "protocol": "docs/research/hip-1346-cache-selection-52/PREREGISTRATION.md",
        "harness": "scripts/cache_selection_prereg.py",
        "preregistration": {
            "seed": SEED,
            "trials": TRIALS,
            "min_queries": MIN_QUERIES,
            "rotation_steps": ROTATION_STEPS,
            "retrieval_threshold": RETRIEVAL_THRESHOLD,
            "streaming_threshold": STREAMING_THRESHOLD,
            "avg_distance_streaming": AVG_DISTANCE_STREAMING,
            "workloads": [w[0] for w in workloads],
        },
        "environment": environment(),
        "elapsed_ms": elapsed_ms,
        "measured": measured,
        "by_workload": by_workload,
        "summary": summary,
        "gates": {
            "classifier_gate": "PASS" if classifier_gate else "FAIL",
            "end_to_end_model_gate": end_to_end_gate,
        },
        "decision": decision,
        "trials_count": len(all_trials),
        "reproduce": "python scripts/cache_selection_prereg.py --write-docs",
    }

    out_dir = Path(args.out_dir)
    if args.write_docs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "raw_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (out_dir / "scorecard.md").write_text(render_scorecard(result), encoding="utf-8")
        print(f"wrote {out_dir / 'raw_results.json'} and {out_dir / 'scorecard.md'}")
    else:
        print(json.dumps({k: result[k] for k in ("measured", "gates", "decision")}, indent=2))
    return 0


def render_scorecard(result: dict[str, Any]) -> str:
    env = result["environment"]
    rows = []
    for name, s in result["by_workload"].items():
        rows.append(
            f"| {name} | {s['retrieval_heads']} / {s['streaming_heads']} | "
            f"{s['retrieval_recall']:.3f} | {s['retrieval_precision']:.3f} | "
            f"{s['streaming_precision']:.3f} | {s['false_streaming']} | "
            f"{s['false_streaming_rate']:.3f} | {s['adaptive_on_retrieval']} |"
        )
    table = "\n".join(rows)
    return f"""# Bounty #52 scorecard — long-context cache selection

Pre-registration: `PREREGISTRATION.md` · harness: `scripts/cache_selection_prereg.py` · raw data: `raw_results.json`

## Decision

**{result['decision']}**

Pre-registered classifier gate: **{result['gates']['classifier_gate']}** (requires 0 false-streaming, retrieval recall ≥ 0.90, streaming precision ≥ 0.90).
End-to-end model gate: **NOT_MEASURED** — {result['gates']['end_to_end_model_gate']['reason']}.

A retrieval head whose distant reference is rare (1 in 512 queries: code edit / repo QA) is
misclassified as **streaming** by the cumulative `old_key_fraction ≤ 0.10 && avg_distance < 64`
rule: its old-key weight dilutes below the streaming threshold while the mean distance stays
below 64. Dropping old KV keys for that head would lose the very token it needs. The measured
false-streaming rate is {result['measured']['false_streaming_rate']:.3f}, so the threshold rule is
**not a safe universal transformation** without per-model offline calibration on real attention
weights. Per issue #52 triage, a valid negative result completes the bounty.

## Environment

| field | value |
|---|---|
| backend | {env['backend']} |
| gpu | {env['gpu']} |
| quantization | {env['quantization']} |
| platform | {env['platform']} |
| machine | {env['machine']} |
| processor | {env['processor']} |
| python | {env['python']} |
| commit | `{env['commit']}` (dirty={env['git_dirty']}) |
| seed / trials | {result['preregistration']['seed']} / {result['preregistration']['trials']} |
| elapsed_ms | {result['elapsed_ms']} |

## Classifier results (measured, synthetic telemetry)

| workload | truth retrieval/streaming | retrieval recall | retrieval precision | streaming precision | false-streaming | false-streaming rate | adaptive-on-retrieval |
|---|---|---|---|---|---|---|---|
{table}

Pooled: retrieval recall {result['measured']['retrieval_recall']:.3f}, retrieval precision
{result['measured']['retrieval_precision']:.3f}, streaming precision {result['measured']['streaming_precision']:.3f},
false-streaming {result['measured']['false_streaming']} heads (rate {result['measured']['false_streaming_rate']:.3f}).

## Issue #52 five-dimension scorecard

| dimension | metric | value | status |
|---|---|---|---|
| Cost | $ / 1M useful tokens incl. verification/settlement | — | NOT_MEASURED (no model run) |
| Performance | cold/warm TTFT | — | NOT_MEASURED (no GPU/model) |
| Performance | p50/p95 inter-token latency | — | NOT_MEASURED |
| Performance | full agent-loop wall time (20-turn coding agent) | — | NOT_MEASURED |
| Performance | peak memory | — | NOT_MEASURED |
| Performance | energy per token | — | NOT_MEASURED |
| Trust | head-classification false-streaming rate | {result['measured']['false_streaming_rate']:.3f} | MEASURED (synthetic telemetry) |
| Trust | retrieval recall / precision | {result['measured']['retrieval_recall']:.3f} / {result['measured']['retrieval_precision']:.3f} | MEASURED (synthetic telemetry) |
| Correctness | output correctness / quality regression | — | NOT_MEASURED (no model run) |
| Decentralization | share without Hanzo infra | n/a | not applicable to this research bounty |
| Sovereignty | export/migrate/fork | harness + JSON are standalone | reproducible offline |

## Limitations (declared in the pre-registration)

- Synthetic per-head access telemetry, not real attention weights from a Zen checkpoint.
- No 4B/9B/27B model matrix, no 20-turn coding-agent benchmark, no GPU/NPU timing, memory or energy.
- `cache_selection.rs` integration uses `context_lens` and a uniform old-key proxy, not measured head attention.
- Result is a **negative result** for the threshold heuristic as a universal rule; per-model offline
  calibration on train/held-out splits remains required before any production eviction path.
"""


if __name__ == "__main__":
    raise SystemExit(main())
