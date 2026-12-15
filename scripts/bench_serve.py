#!/usr/bin/env python3
"""The one serving benchmark: a quiet machine, a concurrency sweep on the live engine, one record.

Runs as a hanzod queue job (`hanzod queue submit ... -- python3 scripts/bench_serve.py ...`) or by
hand. It refuses to start until the box is quiet (GPU busy, load and memory under the floors, read
from the same sources on every box), warms the engine once, then measures each concurrency level
with `bench_http.py`'s streaming requests. Its last stdout line is the record hanzod files as a
research run and syncs to the cloud:

  {"measures": [{"category", "metric", "value", "lo", "hi", "n"}, ...], "answered": N}

With `--experiment` it also posts one experiment per concurrency level through `hanzo research
experiments create`, which is what the science overview tiles read.

Metric names are `<quantity>.c<concurrency>`: decode_tok_s is per stream, aggregate_tok_s is the
sum across streams, ttft_s and prefill_tok_s are medians over streams; lo/hi are the min and max
over repetitions and n is the repetition count. The quiet readings taken before the sweep are
recorded under category `quiet`, so a run can be rejected later on what the box was doing.
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
import types
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_http as bh  # noqa: E402

GiB = 1 << 30


# ---------------------------------------------------------------------------------------------
# Readings: one function per quantity, each answering None where the box has no such source.

def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _run(cmd, timeout=5):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def gpu_busy_pct():
    """amdgpu: sysfs gpu_busy_percent; NVIDIA: nvidia-smi; Apple: no public reading."""
    for card in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
        v = _read(f"/sys/class/drm/{card}/device/gpu_busy_percent")
        if v is not None:
            return float(v)
    v = _run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    if v:
        try:
            return float(v.splitlines()[0])
        except ValueError:
            return None
    return None


def gpu_mem_used_gb():
    """amdgpu GTT in use; NVIDIA used memory when the driver reports one; else None."""
    for card in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
        v = _read(f"/sys/class/drm/{card}/device/mem_info_gtt_used")
        if v is not None:
            return int(v) / GiB
    v = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if v:
        try:
            return float(v.splitlines()[0]) / 1024
        except ValueError:
            return None
    return None


def mem_avail_gb():
    txt = _read("/proc/meminfo")
    if txt:
        for line in txt.splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GiB
    v = _run(["vm_stat"])
    if v:
        page = 16384
        free = 0
        for line in v.splitlines():
            if line.startswith("page size of"):
                page = int(line.split()[3])
            for key in ("Pages free:", "Pages inactive:", "Pages speculative:"):
                if line.startswith(key):
                    free += int(line.split()[-1].rstrip("."))
        return free * page / GiB
    return None


def load1():
    try:
        return os.getloadavg()[0]
    except OSError:
        return None


def readings():
    return {
        "gpu_busy_pct": gpu_busy_pct(),
        "gpu_mem_used_gb": gpu_mem_used_gb(),
        "mem_avail_gb": mem_avail_gb(),
        "load1": load1(),
    }


def quiet(r, args):
    """Why the box is not quiet, or None."""
    if r["gpu_busy_pct"] is not None and r["gpu_busy_pct"] > args.quiet_gpu_pct:
        return f"gpu busy {r['gpu_busy_pct']:.0f}% > {args.quiet_gpu_pct}%"
    if r["load1"] is not None and r["load1"] > args.quiet_load1:
        return f"load1 {r['load1']:.1f} > {args.quiet_load1}"
    if r["mem_avail_gb"] is not None and r["mem_avail_gb"] < args.quiet_mem_gb:
        return f"mem avail {r['mem_avail_gb']:.1f} GB < {args.quiet_mem_gb} GB"
    return None


def wait_quiet(args):
    """Polls until the box is quiet; returns the readings that passed. Exits 2 on timeout."""
    deadline = time.monotonic() + args.max_wait
    while True:
        r = readings()
        why = quiet(r, args)
        if why is None:
            return r
        if time.monotonic() >= deadline:
            print(f"not quiet after {args.max_wait}s: {why}", file=sys.stderr)
            sys.exit(2)
        print(f"waiting: {why}", file=sys.stderr)
        time.sleep(args.poll)


# ---------------------------------------------------------------------------------------------
# The sweep.

def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if n == 0 else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def summarize(reps):
    """Folds the repetitions of one concurrency level into the four quantities.

    `reps` is a list of (ok_streams, aggregate_line_or_None). Each quantity is the median over
    streams within a repetition, then value = mean, lo = min, hi = max over repetitions."""
    per_rep = {"decode_tok_s": [], "aggregate_tok_s": [], "ttft_s": [], "prefill_tok_s": []}
    for ok, agg in reps:
        if not ok:
            continue
        per_rep["decode_tok_s"].append(median([r["decode_tps"] for r in ok if r["decode_tps"]]))
        per_rep["ttft_s"].append(median([r["ttft_s"] for r in ok]))
        per_rep["prefill_tok_s"].append(median([r["prefill_tps"] for r in ok]))
        if agg and agg.get("decode_tps"):
            per_rep["aggregate_tok_s"].append(agg["decode_tps"])
        elif len(ok) == 1 and ok[0]["decode_tps"]:
            per_rep["aggregate_tok_s"].append(ok[0]["decode_tps"])
    out = {}
    for k, xs in per_rep.items():
        xs = [x for x in xs if x is not None]
        if xs:
            out[k] = {"value": sum(xs) / len(xs), "lo": min(xs), "hi": max(xs), "n": len(xs)}
    return out


def measures_of(levels, pre, gpu_time_sec):
    """The run record's measures: one per quantity per level, the quiet readings, the GPU time."""
    out = []
    for c, q in levels.items():
        for k, s in q.items():
            out.append({"category": "serve", "metric": f"{k}.c{c}", "value": s["value"],
                        "lo": s["lo"], "hi": s["hi"], "n": s["n"]})
    for k, v in pre.items():
        if v is not None:
            out.append({"category": "quiet", "metric": k, "value": v})
    out.append({"category": "run", "metric": "gpu_time_sec", "value": gpu_time_sec})
    return out


def sweep(args, model):
    bh_args = types.SimpleNamespace(url=args.chat_url, gen=args.gen, timestamps=False,
                                    corpus=args.corpus)
    bh.run_batch(bh_args, model, args.size, 1, "warmup")  # fills nothing, exercises everything
    levels = {}
    t0 = time.monotonic()
    for c in args.concurrency:
        reps = []
        for i in range(args.reps):
            lines, ok, errors = bh.run_batch(bh_args, model, args.size, c, f"c{c}r{i}")
            agg = next((l for l in lines if l.get("aggregate")), None)
            for e in [e for e in errors if e]:
                print(f"c{c} r{i}: {e}", file=sys.stderr)
            reps.append((ok, agg))
        levels[c] = summarize(reps)
        s = levels[c]
        print(f"c{c}: decode {s.get('decode_tok_s', {}).get('value', 0):.1f} tok/s/stream, "
              f"aggregate {s.get('aggregate_tok_s', {}).get('value', 0):.1f} tok/s, "
              f"ttft {s.get('ttft_s', {}).get('value', 0):.2f} s", file=sys.stderr)
    return levels, time.monotonic() - t0


# ---------------------------------------------------------------------------------------------
# The experiment record (science overview), one per level.

def git_sha(path):
    return _run(["git", "-C", path, "rev-parse", "--short", "HEAD"]) or ""


def experiments(args, levels, pre, gpu_time_sec, model):
    host = socket.gethostname().split(".")[0]
    subject = f"{model}/{host}/{args.format}"
    base_meta = {
        "host": host, "backend": args.backend, "format": args.format, "model": model,
        "url": args.url, "gen": args.gen, "size": args.size, "reps": args.reps,
        "quiet": pre, "gpu_time_sec": gpu_time_sec, "run_id": os.environ.get("JOB_ID", ""),
        "harness_sha": git_sha(os.path.dirname(os.path.abspath(__file__))),
        "os": platform.system().lower(), "arch": platform.machine(),
    }
    out = []
    for c, q in levels.items():
        d = q.get("decode_tok_s")
        if not d:
            continue
        meta = dict(base_meta, concurrency=c,
                    ttft_s=q.get("ttft_s", {}).get("value"),
                    aggregate_tok_s=q.get("aggregate_tok_s", {}).get("value"),
                    prefill_tok_s=q.get("prefill_tok_s", {}).get("value"),
                    ci95=[d["lo"], d["hi"]])
        out.append({
            "id": f"benchmark:{subject}:serve-c{c}", "kind": "benchmark", "subject": subject,
            "task": f"serve-c{c}", "metric": "tok/s", "value": d["value"], "n": d["n"],
            "status": "done", "meta": meta, "tags": [model, "serve", args.format, host],
            "ts": int(time.time()),
        })
    return out


def post_experiments(exps):
    if not exps:
        return
    cmd = ["hanzo", "research", "experiments", "create", "--experiments", json.dumps(exps)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        print(f"experiments create failed: {out.stderr.strip()[:300]}", file=sys.stderr)
        sys.exit(3)
    print(f"experiments: {out.stdout.strip()[:200]}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:36900", help="engine base URL")
    ap.add_argument("--model", help="model id (default: the engine's first)")
    ap.add_argument("--format", required=True, help="weights format label: q4_k_m, q8_0, nvfp4, mlx-4bit")
    ap.add_argument("--backend", required=True, help="rocm, cuda, metal, vulkan, cpu")
    ap.add_argument("--concurrency", default="1,4", help="comma list of stream counts")
    ap.add_argument("--gen", type=int, default=256, help="tokens generated per request")
    ap.add_argument("--size", type=int, default=40, help="prompt size, bench_http units (40 ≈ 1.3k tokens)")
    ap.add_argument("--corpus", metavar="FILE", help="prompt body read in order from FILE, not WORDS")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quiet-gpu-pct", type=float, default=10.0)
    ap.add_argument("--quiet-load1", type=float, default=8.0)
    ap.add_argument("--quiet-mem-gb", type=float, default=8.0)
    ap.add_argument("--max-wait", type=float, default=1800, help="seconds to wait for quiet")
    ap.add_argument("--poll", type=float, default=30)
    ap.add_argument("--experiment", action="store_true", help="also post experiments to the science ledger")
    args = ap.parse_args(argv)
    args.concurrency = [int(c) for c in args.concurrency.split(",") if c]
    args.chat_url = args.url.rstrip("/") + "/v1/chat/completions"

    model = args.model or bh.first_model(args.chat_url)
    pre = wait_quiet(args)
    levels, gpu_time_sec = sweep(args, model)
    exps = experiments(args, levels, pre, gpu_time_sec, model)
    if args.experiment:
        post_experiments(exps)
    print(json.dumps({"measures": measures_of(levels, pre, gpu_time_sec), "answered": len(levels)}))


if __name__ == "__main__":
    main()
