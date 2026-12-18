"""Local-only stress test for concurrent long and short Zen 7 prompts."""
import argparse
import concurrent.futures
import json
import random
import threading
from pathlib import Path

from tokenizers import Tokenizer
from measure import stream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--port", type=int, default=18987)
    p.add_argument("--passes", type=int, choices=[1, 3], default=1)
    p.add_argument("--long", type=int, choices=[1, 4], default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    words = "block warp memory compute attention cache shared register sequence context tile bandwidth".split()
    prompts = []
    for i in range(args.long):
        text = " ".join(random.Random(200+i).choices(words, k=80000))
        prompts.append(f"Long {i}: " + tokenizer.decode(tokenizer.encode(text).ids[:65000]) + "\nSummarize.")
    prompts.extend(f"Short {i}: explain GPU caching in one sentence." for i in range(16))
    gate = threading.Barrier(len(prompts), timeout=30)

    def request(i):
        try:
            gate.wait()
            result, _, _ = stream(args, prompts[i], 128, f"burst-{args.long}-{i}")
            if i < args.long and result["prompt"] < 64900:
                result["error"] = "shortened input"
            return result
        except Exception as exc:
            return {"error": str(exc)[:500]}

    with args.out.open("x") as out, concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(request, range(len(prompts))))
        json.dump(rows, out, indent=2)
    failures = sum("error" in r for r in rows)
    print(f"{failures} failures, {sum(bool(r.get('visible_chunks')) for r in rows)} visible replies / {len(rows)}")
    raise SystemExit(int(failures > 0))


if __name__ == "__main__":
    main()
