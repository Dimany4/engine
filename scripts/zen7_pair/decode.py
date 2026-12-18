"""Loopback Zen 7 throughput trials with per-batch paging and pressure receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

from measure import stream


def counters(root=Path("/proc")):
    values = {}
    try:
        for line in (root / "vmstat").read_text().splitlines():
            name, value = line.split()
            if name in ("pswpin", "pswpout"):
                values[name] = int(value)
        for resource in ("io", "memory"):
            line = (root / "pressure" / resource).read_text().splitlines()[0]
            values[resource + "_stall_us"] = int(line.split("total=")[1])
    except (OSError, ValueError, IndexError):
        pass
    return values


def batch(port, count, passes, limit, trial):
    def request(index):
        loops = passes[index % len(passes)]
        args = SimpleNamespace(port=port, passes=loops)
        prompt = f"Example {index+1}. Give a detailed explanation of how a GPU schedules warps, in at least 600 words."
        row = stream(args, prompt, limit, f"decode-{trial}-{index}-{loops}-{count}")[0]
        if not 0 < row["generated"] <= limit:
            raise ValueError("invalid completion length")
        return dict(row, requested_passes=loops)

    before = counters()
    start = time.monotonic()
    with ThreadPoolExecutor(count) as workers:
        rows = list(workers.map(request, range(count)))
    elapsed = time.monotonic() - start
    after = counters()
    delta = {key: after[key]-before[key] for key in before.keys() & after.keys()}
    return dict(trial=trial, batch=count, passes=passes, cap=limit, wall_s=elapsed,
                aggregate=sum(row["generated"] for row in rows)/elapsed,
                visible=sum(bool(row["visible_chunks"]) for row in rows),
                host_delta=delta, records=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18987)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("positive trial count required")
    missing = 0
    with args.output.open("x") as out:
        for trial in range(args.trials + 1):
            for count, passes, limit in [(1, [1], 256), (8, [1], 128), (4, [1, 3], 48)]:
                row = batch(args.port, count, passes, limit, trial)
                print(json.dumps(dict(row, warmup=trial == 0)), file=out, flush=True)
                missing += count-row["visible"]
    if missing:
        raise SystemExit(f"{missing} streams had no visible content")


if __name__ == "__main__":
    main()
