"""Measure a local stream's longest output pause while a cold prompt starts.

Run on an isolated server before and after a change with the same GPU, model,
loop count, KV precision and context limit. Output includes reasoning chunks.
The word count is approximate. Use reported prompt_tokens for comparisons.
"""
import argparse
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from bench_http import stream


def overlap(short, long):
    times = short["chunk_times_s"]
    start = long["_first"] - long["ttft_s"]
    end = long["_first"]
    ticks = [short["_first"] + (t - times[0]) for t in times]
    gaps = [b - a for a, b in zip(ticks, ticks[1:]) if b > start and a < end]
    if not gaps:
        raise RuntimeError("no overlapping stream gap observed, increase --gen")
    return {
        "prompt_tokens": long["prompt_tokens"],
        "long_ttft_s": long["ttft_s"],
        "short_max_gap_s": max(gaps),
        "short_chunks_during_prefill": sum(start <= t < end for t in ticks),
        "short_completion_tokens": short["completion_tokens"],
    }


def run(args):
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    cold = f"{uuid.uuid4()}" + " apple" * args.words + "\nName the fruit."
    ready = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        short = pool.submit(stream, url, args.model, "Count from 1 to 10000.",
                            args.gen, timestamps=True, on_first=ready.set)
        while not ready.wait(0.1):
            if short.done():
                short.result()
                raise RuntimeError("short stream ended before overlap")
        time.sleep(0.2)
        if short.done():
            short.result()
            raise RuntimeError("short stream ended before cold prompt")
        long = stream(url, args.model, cold, 8)
        return overlap(short.result(), long)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="zen7")
    parser.add_argument("--words", type=int, default=16384)
    parser.add_argument("--gen", type=int, default=256)
    parser.add_argument("--max-gap-s", type=float)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result))
    if args.max_gap_s is not None and result["short_max_gap_s"] > args.max_gap_s:
        raise SystemExit(1)
