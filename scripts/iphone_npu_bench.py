#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""iPhone 17 Pro Max / Snapdragon NPU benchmark orchestrator (stdlib-only).

Subcommands:
  protocol   print the pre-registered on-device measurement protocol
  template   write a NOT_MEASURED device scorecard template
  selftest   validate percentile/gate logic on synthetic payloads
  score      ingest device + baseline JSON, compute scorecard and G4/G5 gates
  run-ios    launch the Core ML driver (scripts/ios/NpuBench.swift) on a
             physical iPhone via `xcrun devicectl` (macOS + Xcode required)

The host machine running this file has no iPhone/Snapdragon/Core ML/QNN/
ExecuTorch SDK, so any device metric stays NOT_MEASURED until a real device JSON
is produced by `run-ios` (or `score` is given a real device run).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DOC_DIR = Path(__file__).resolve().parent.parent / "docs" / "research" / "hip-1346-npu-48"
REQUIRED_METADATA = (
    "architecture",
    "os_version",
    "quantization_format",
    "commit",
    "backend",
)
REQUIRED_METRICS = (
    "cold_load_ms",
    "warm_ttft_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "agent_loop_wall_ms",
    "peak_memory_mb",
    "energy_per_token_j",
)


def nearest_rank_percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def protocol() -> dict[str, Any]:
    return {
        "bounty": 48,
        "hip": "HIP-1346",
        "devices": {
            "iphone_17_pro_max_coreml": {
                "driver": "scripts/ios/NpuBench.swift",
                "compute_units": "cpuAndNeuralEngine",
                "modes": ["cold", "warm", "sustained"],
                "sustained_decode_seconds": 300,
                "energy": "supply Xcode Instruments / MetricKit total_energy_j via --energy-json",
            },
            "snapdragon_qnn_executortorch": {
                "driver": "external QNN/ExecuTorch profiler run (no Snapdragon device on this host)",
                "modes": ["cold", "warm", "sustained"],
                "sustained_decode_seconds": 300,
            },
        },
        "shared_matrix": ["4B", "9B", "27B"],
        "coding_agent_benchmark": {
            "turns": 20,
            "prompts_file": "scripts/ios/prompts_20turn.json",
            "reference_prompts": "hanzo-cli/examples/zen6_agent_20turn_bench.rs::developer_turn_prompts",
        },
        "required_metadata": list(REQUIRED_METADATA),
        "required_metrics": list(REQUIRED_METRICS),
        "gates": {
            "G4": {
                "cold_load_reduction_min": 0.15,
                "warm_ttft_reduction_min": 0.10,
                "itl_p50_reduction_min": 0.10,
                "itl_p95_regression_max": 0.05,
                "peak_memory_reduction_min": 0.10,
                "energy_per_token_reduction_min": 0.10,
                "output_mismatches_max": 0,
                "quality_pass_rate_min_delta": 0.0,
            },
            "G5": "reject any microbenchmark win with a G4 regression",
        },
    }


def template() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "bounty": 48,
        "status": "NOT_MEASURED",
        "reason": "no iPhone 17 Pro Max / Snapdragon device run on measurement host",
        "metadata": {k: None for k in REQUIRED_METADATA},
        "metrics": {k: None for k in REQUIRED_METRICS},
        "notes": "fill via scripts/ios/NpuBench.swift (`run-ios`) + Instruments energy export",
    }


def _flatten_run(doc: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """Accept either a single driver run or a suite {metadata, cold, warm, sustained}."""
    out: dict[str, Any] = {}
    if not isinstance(doc, dict):
        return out
    if "metadata" in doc and isinstance(doc["metadata"], dict):
        out["metadata"] = dict(doc["metadata"])
    for key in ("architecture", "os_version", "quantization_format", "commit", "backend",
                "compute_units", "device", "driver_os_version"):
        if key in doc and key not in out.get("metadata", {}):
            out.setdefault("metadata", {})[key] = doc[key]
    if "runs" in doc and isinstance(doc["runs"], list):
        for run in doc["runs"]:
            if isinstance(run, dict):
                m = run.get("mode")
                if m:
                    out[m] = run
    for m in ("cold", "warm", "sustained"):
        if isinstance(doc.get(m), dict):
            out[m] = doc[m]
    if mode is None and doc.get("mode") in ("cold", "warm", "sustained"):
        out[doc["mode"]] = {**doc, **(out.get(doc["mode"]) or {})}
    if "metrics" in doc and isinstance(doc["metrics"], dict):
        out.setdefault("metrics", {}).update(doc["metrics"])
    # top-level metrics (single-run/baseline form)
    for key in list(REQUIRED_METRICS) + ["peak_memory_bytes", "itl_samples_ms", "decode_window_s",
                                         "output_token_ids", "quality_pass_rate", "output_mismatches"]:
        if key in doc:
            out.setdefault("metrics", {})[key] = doc[key]
    return out


def _extract_metrics(doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    flat = _flatten_run(doc)
    meta = flat.get("metadata", {})
    metrics = dict(flat.get("metrics", {}))
    cold = flat.get("cold", {})
    warm = flat.get("warm", {})
    sustained = flat.get("sustained", {})
    if cold.get("cold_load_ms") is not None:
        metrics["cold_load_ms"] = cold["cold_load_ms"]
    if warm.get("warm_ttft_ms") is not None:
        metrics["warm_ttft_ms"] = warm["warm_ttft_ms"]
    if metrics.get("warm_ttft_ms") is None and cold.get("warm_ttft_ms") is not None:
        metrics["warm_ttft_ms"] = cold["warm_ttft_ms"]
    samples = sustained.get("itl_samples_ms") or metrics.get("itl_samples_ms") or warm.get("itl_samples_ms")
    if isinstance(samples, list) and samples:
        p50 = nearest_rank_percentile([float(x) for x in samples], 0.50)
        p95 = nearest_rank_percentile([float(x) for x in samples], 0.95)
        if p50 is not None:
            metrics["itl_p50_ms"] = p50
        if p95 is not None:
            metrics["itl_p95_ms"] = p95
    peak_bytes = sustained.get("peak_memory_bytes") or warm.get("peak_memory_bytes") or metrics.get("peak_memory_bytes")
    if peak_bytes is not None and metrics.get("peak_memory_mb") is None:
        metrics["peak_memory_mb"] = float(peak_bytes) / (1024.0 * 1024.0)
    energy = sustained.get("energy_per_token_j")
    if energy is not None:
        metrics["energy_per_token_j"] = energy
    if metrics.get("energy_per_token_j") is None:
        total = sustained.get("energy_total_j")
        gen = sustained.get("generated_tokens")
        if total is not None and gen:
            metrics["energy_per_token_j"] = float(total) / float(gen)
    for key in ("agent_loop_wall_ms", "quality_pass_rate", "output_mismatches"):
        if key in sustained and key not in metrics:
            metrics[key] = sustained[key]
        if key in warm and key not in metrics:
            metrics[key] = warm[key]
    out_tokens = sustained.get("output_token_ids") or warm.get("output_token_ids") or metrics.get("output_token_ids")
    if out_tokens is not None:
        metrics["output_token_ids"] = out_tokens
    meta["energy_status"] = sustained.get("energy_status") or ("MEASURED" if metrics.get("energy_per_token_j") is not None else "NOT_MEASURED")
    meta["decode_window_s"] = sustained.get("decode_window_s", metrics.get("decode_window_s"))
    return meta, metrics


def score_run(device_doc: dict[str, Any], baseline_doc: dict[str, Any]) -> dict[str, Any]:
    dmeta, dm = _extract_metrics(device_doc)
    bmeta, bm = _extract_metrics(baseline_doc)
    missing_meta = [k for k in REQUIRED_METADATA if not dmeta.get(k) or str(dmeta.get(k)).lower() in ("unknown", "none")]
    missing_metrics = [k for k in REQUIRED_METRICS if dm.get(k) is None]

    def reduction(key: str) -> float | None:
        if bm.get(key) is None or dm.get(key) is None or bm[key] == 0:
            return None
        return (bm[key] - dm[key]) / bm[key]

    cold = reduction("cold_load_ms")
    warm = reduction("warm_ttft_ms")
    p50 = reduction("itl_p50_ms")
    p95_reg = None if reduction("itl_p95_ms") is None else -reduction("itl_p95_ms")
    mem = reduction("peak_memory_mb")
    energy = reduction("energy_per_token_j")

    mismatches: int | None = None
    if isinstance(bm.get("output_token_ids"), list) and isinstance(dm.get("output_token_ids"), list):
        a, b = bm["output_token_ids"], dm["output_token_ids"]
        mismatches = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    elif dm.get("output_mismatches") is not None:
        mismatches = int(dm["output_mismatches"])

    quality_ok: bool | None = None
    if bm.get("quality_pass_rate") is not None and dm.get("quality_pass_rate") is not None:
        quality_ok = float(dm["quality_pass_rate"]) >= float(bm["quality_pass_rate"])

    checks = {
        "cold_load_reduction>=0.15": cold is not None and cold >= 0.15,
        "warm_ttft_reduction>=0.10": warm is not None and warm >= 0.10,
        "itl_p50_reduction>=0.10": p50 is not None and p50 >= 0.10,
        "itl_p95_regression<=0.05": p95_reg is not None and p95_reg <= 0.05,
        "peak_memory_reduction>=0.10": mem is not None and mem >= 0.10,
        "energy_per_token_reduction>=0.10": energy is not None and energy >= 0.10,
        "output_mismatches==0": mismatches is not None and mismatches == 0,
        "quality_non_inferior": quality_ok is True,
    }
    complete = not missing_meta and not missing_metrics
    g4_pass = complete and all(checks.values())
    return {
        "schema_version": 1,
        "bounty": 48,
        "status": "MEASURED",
        "complete": complete,
        "missing_metadata": missing_meta,
        "missing_metrics": missing_metrics,
        "device_metadata": dmeta,
        "baseline_metadata": bmeta,
        "device_metrics": dm,
        "baseline_metrics": bm,
        "reductions": {
            "cold_load": cold, "warm_ttft": warm, "itl_p50": p50,
            "itl_p95_regression": p95_reg, "peak_memory": mem, "energy_per_token": energy,
        },
        "output_mismatches": mismatches,
        "quality_non_inferior": quality_ok,
        "gate_checks": checks,
        "gates": {
            "G4_end_to_end": "PASS" if g4_pass else "FAIL",
            "G5_anti_microbenchmark": "OK (no G4 regression)" if g4_pass else "REJECTED / NOT_ACCEPTED",
        },
        "decision": "POSITIVE_DEVICE_GATE_PASS" if g4_pass else "NEGATIVE_OR_INCOMPLETE",
    }


def render_device_scorecard(result: dict[str, Any]) -> str:
    dm = result.get("device_metadata", {})
    dmet = result.get("device_metrics", {})
    bmet = result.get("baseline_metrics", {})
    red = result.get("reductions", {})
    checks_rows = "\n".join(
        f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in result.get("gate_checks", {}).items()
    )

    def fmt(v: Any) -> str:
        if v is None:
            return "NOT_MEASURED"
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    return f"""# Bounty #48 device scorecard — {dm.get('device', 'device')}

Status: **{result['status']}** · complete: **{result['complete']}** · decision: **{result['decision']}**

## Metadata

| field | value |
|---|---|
| backend | {fmt(dm.get('backend'))} |
| architecture | {fmt(dm.get('architecture'))} |
| OS / driver | {fmt(dm.get('os_version'))} / {fmt(dm.get('driver_os_version'))} |
| quantization format | {fmt(dm.get('quantization_format'))} |
| commit | `{fmt(dm.get('commit'))}` |
| compute units | {fmt(dm.get('compute_units'))} |
| decode window (s) | {fmt(dm.get('decode_window_s'))} |
| energy status | {fmt(dm.get('energy_status'))} |

Missing metadata: {result['missing_metadata'] or 'none'}.
Missing metrics: {result['missing_metrics'] or 'none'}.

## Metrics (candidate vs baseline)

| metric | baseline | candidate | reduction / regression |
|---|---|---|---|
| cold load (ms) | {fmt(bmet.get('cold_load_ms'))} | {fmt(dmet.get('cold_load_ms'))} | {fmt(red.get('cold_load'))} |
| warm TTFT (ms) | {fmt(bmet.get('warm_ttft_ms'))} | {fmt(dmet.get('warm_ttft_ms'))} | {fmt(red.get('warm_ttft'))} |
| p50 ITL (ms) | {fmt(bmet.get('itl_p50_ms'))} | {fmt(dmet.get('itl_p50_ms'))} | {fmt(red.get('itl_p50'))} |
| p95 ITL (ms) | {fmt(bmet.get('itl_p95_ms'))} | {fmt(dmet.get('itl_p95_ms'))} | {fmt(red.get('itl_p95_regression'))} (regression) |
| agent-loop wall (ms) | {fmt(bmet.get('agent_loop_wall_ms'))} | {fmt(dmet.get('agent_loop_wall_ms'))} | — |
| peak memory (MiB) | {fmt(bmet.get('peak_memory_mb'))} | {fmt(dmet.get('peak_memory_mb'))} | {fmt(red.get('peak_memory'))} |
| energy / token (J) | {fmt(bmet.get('energy_per_token_j'))} | {fmt(dmet.get('energy_per_token_j'))} | {fmt(red.get('energy_per_token'))} |
| output mismatches | — | {fmt(result.get('output_mismatches'))} | — |
| quality non-inferior | — | {fmt(result.get('quality_non_inferior'))} | — |

## Gates

G4 end-to-end: **{result['gates']['G4_end_to_end']}** · G5: **{result['gates']['G5_anti_microbenchmark']}**

| check | result |
|---|---|
{checks_rows}
"""


def cmd_protocol() -> int:
    print(json.dumps(protocol(), indent=2))
    return 0


def cmd_template(args: argparse.Namespace) -> int:
    doc = template()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def cmd_selftest() -> int:
    checks = []
    p50 = nearest_rank_percentile(list(range(1, 11)), 0.50)
    p95 = nearest_rank_percentile(list(range(1, 11)), 0.95)
    checks.append(("p50", p50 == 5.0))
    checks.append(("p95", p95 == 10.0))
    base = {
        "metadata": {"architecture": "arm64", "os_version": "19.0", "quantization_format": "PQ2_0",
                     "commit": "abc1234", "backend": "coreml"},
        "cold": {"cold_load_ms": 1000.0},
        "warm": {"warm_ttft_ms": 500.0, "output_token_ids": [1, 2, 3]},
        "sustained": {"itl_samples_ms": [40.0] * 100, "peak_memory_bytes": 4 * 1024 * 1024 * 1024,
                      "energy_total_j": 100.0, "generated_tokens": 100,
                      "output_token_ids": [1, 2, 3], "agent_loop_wall_ms": 9000.0,
                      "quality_pass_rate": 0.9, "decode_window_s": 300.0},
    }
    cand_good = {
        "metadata": base["metadata"],
        "cold": {"cold_load_ms": 800.0},
        "warm": {"warm_ttft_ms": 430.0, "output_token_ids": [1, 2, 3]},
        "sustained": {"itl_samples_ms": [34.0] * 100, "peak_memory_bytes": 3.4 * 1024 * 1024 * 1024,
                      "energy_total_j": 80.0, "generated_tokens": 100,
                      "output_token_ids": [1, 2, 3], "agent_loop_wall_ms": 8000.0,
                      "quality_pass_rate": 0.9, "decode_window_s": 300.0},
    }
    r = score_run(cand_good, base)
    checks.append(("good_g4", r["gates"]["G4_end_to_end"] == "PASS"))
    cand_bad = json.loads(json.dumps(cand_good))
    cand_bad["sustained"]["itl_samples_ms"] = [70.0] * 100
    r2 = score_run(cand_bad, base)
    checks.append(("p95_regression_reject", r2["gates"]["G4_end_to_end"] == "FAIL"))
    cand_q = json.loads(json.dumps(cand_good))
    cand_q["sustained"]["quality_pass_rate"] = 0.85
    r3 = score_run(cand_q, base)
    checks.append(("quality_regression_reject", r3["gates"]["G4_end_to_end"] == "FAIL"))
    cand_e = json.loads(json.dumps(cand_good))
    cand_e["sustained"].pop("energy_total_j")
    r4 = score_run(cand_e, base)
    checks.append(("missing_energy_fail_closed", r4["gates"]["G4_end_to_end"] == "FAIL"))
    passed = sum(1 for _, ok in checks if ok)
    print(json.dumps({"checks": [{"name": n, "pass": ok} for n, ok in checks],
                      "passed": passed, "total": len(checks)}, indent=2))
    return 0 if passed == len(checks) else 1


def cmd_score(args: argparse.Namespace) -> int:
    device_doc = json.loads(Path(args.device_json).read_text(encoding="utf-8"))
    baseline_doc = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    result = score_run(device_doc, baseline_doc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw_device_scorecard.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "scorecard_device.md").write_text(render_device_scorecard(result), encoding="utf-8")
    print(json.dumps({"gates": result["gates"], "decision": result["decision"],
                      "complete": result["complete"], "out_dir": str(out_dir)}, indent=2))
    return 0


def _bundle_id(app_bundle: str) -> str | None:
    plist = Path(app_bundle) / "Info.plist"
    if not plist.is_file():
        return None
    try:
        with plist.open("rb") as f:
            return plistlib.load(f).get("CFBundleIdentifier")
    except Exception:
        return None


def cmd_run_ios(args: argparse.Namespace) -> int:
    if platform.system() != "Darwin":
        print(json.dumps({"status": "FAILED", "error": "run-ios requires macOS with Xcode (xcrun/devicectl) and a connected iPhone"},
                         indent=2))
        return 2
    xcrun = shutil.which("xcrun")
    if not xcrun:
        print(json.dumps({"status": "FAILED", "error": "xcrun not found; install Xcode command line tools"}))
        return 2
    bundle_id = args.bundle_id or _bundle_id(args.app_bundle)
    if not bundle_id:
        print(json.dumps({"status": "FAILED", "error": "cannot determine bundle id; pass --bundle-id"}))
        return 2
    driver_args = [
        "--mode", args.mode,
        "--model", args.model,
        "--prompt-ids-file", args.prompt_ids_file,
        "--device-label", args.device_label,
        "--quant-format", args.quant_format,
        "--commit", args.commit,
        "--max-seq", str(args.max_seq),
    ]
    if args.mode == "sustained":
        driver_args += ["--sustained-seconds", str(args.sustained_seconds)]
    if args.max_new_tokens:
        driver_args += ["--max-new-tokens", str(args.max_new_tokens)]
    if args.energy_json:
        driver_args += ["--energy-json", args.energy_json]
    cmd = [xcrun, "devicectl", "device", "process", "launch", "--console",
           "--device", args.device, bundle_id, "--"] + driver_args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(json.dumps({"status": "FAILED", "returncode": proc.returncode,
                          "stderr": proc.stderr[-2000:]}, indent=2))
        return proc.returncode or 1
    text = proc.stdout
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        print(json.dumps({"status": "FAILED", "error": "no JSON object in device console output",
                          "stdout_tail": text[-1000:]}, indent=2))
        return 1
    try:
        parsed = json.loads(text[start:end + 1])
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "error": f"invalid driver JSON: {exc}"}, indent=2))
        return 1
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(parsed, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("protocol")
    p_tpl = sub.add_parser("template")
    p_tpl.add_argument("--out", required=True)
    sub.add_parser("selftest")
    p_score = sub.add_parser("score")
    p_score.add_argument("--device-json", required=True)
    p_score.add_argument("--baseline-json", required=True)
    p_score.add_argument("--out-dir", default=str(DOC_DIR / "device_runs" / "latest"))
    p_run = sub.add_parser("run-ios")
    p_run.add_argument("--app-bundle", required=True)
    p_run.add_argument("--bundle-id", default="")
    p_run.add_argument("--device", required=True, help="devicectl UDID")
    p_run.add_argument("--mode", choices=("cold", "warm", "sustained", "warm_sustained", "suite"), default="sustained")
    p_run.add_argument("--model", required=True, help="model path inside app container/bundle")
    p_run.add_argument("--prompt-ids-file", required=True, help="prompt ids JSON path on device")
    p_run.add_argument("--device-label", default="iphone_17_pro_max")
    p_run.add_argument("--quant-format", default="unknown")
    p_run.add_argument("--commit", default="unknown")
    p_run.add_argument("--sustained-seconds", type=float, default=300.0)
    p_run.add_argument("--max-new-tokens", type=int, default=0)
    p_run.add_argument("--max-seq", type=int, default=2048)
    p_run.add_argument("--energy-json", default="")
    p_run.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "protocol":
        return cmd_protocol()
    if args.cmd == "template":
        return cmd_template(args)
    if args.cmd == "selftest":
        return cmd_selftest()
    if args.cmd == "score":
        return cmd_score(args)
    if args.cmd == "run-ios":
        return cmd_run_ios(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
