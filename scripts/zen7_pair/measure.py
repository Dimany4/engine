"""Compare single-stream generation with generation during a cold prefill."""
import argparse
import concurrent.futures
import http.client
import json
import random
import threading
import time
from pathlib import Path



def stream(args, prompt, limit, salt, event=None):
    body = json.dumps(dict(model="zen7", stream=True, temperature=0, passes=args.passes,
                           cache_salt=salt, max_tokens=limit, stream_options={"include_usage": True},
                           messages=[dict(role="user", content=prompt)]))
    con = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1800)
    ticks, visible, usage, reason = [], [], {}, None
    start = time.monotonic()
    try:
        con.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read(512)))
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            usage = obj.get("usage") or usage
            for choice in obj.get("choices") or []:
                reason = choice.get("finish_reason") or reason
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    ticks.append(time.monotonic())
                    if delta.get("content"):
                        visible.append(ticks[-1])
                    if event is not None:
                        event.set()
        else:
            raise RuntimeError("stream ended without DONE")
    finally:
        con.close()
    end = time.monotonic()
    if not ticks or not usage or reason not in ("length", "stop"):
        raise RuntimeError(("incomplete generation", reason, usage))
    n = usage["completion_tokens"]
    record = dict(prompt=usage["prompt_tokens"], generated=n, finish=reason,
                  cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  first_s=ticks[0]-start, total_s=end-start,
                  visible_s=visible[0]-start if visible else None,
                  visible_chunks=len(visible),
                  max_visible_gap_s=max((b-a for a,b in zip(visible,visible[1:])), default=None),
                  decode_tps=(n-1)/(ticks[-1]-ticks[0]) if len(ticks)>1 else None)
    return record, ticks, start


def run(args):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    stream(args, "Count from one to fifty.", 48, "warmup")
    trials = []
    for i in range(args.trials):
        # Different salts keep each request cold. Identical inputs across modes.
        short = f"Exercise {i}. Explain GPU warp scheduling and memory latency in detail, in at least 800 words."
        words = "block warp memory compute attention cache shared register sequence context tile bandwidth".split()
        raw = " ".join(random.Random(890+i).choices(words, k=args.tokens*2))
        long = f"Data {i}: " + tokenizer.decode(tokenizer.encode(raw).ids[:args.tokens]) + "\nSummarize."
        solo, _, _ = stream(args, short, 256, f"solo-{i}")
        ready = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(stream, args, short, 256, f"short-{i}", ready)
            while not ready.wait(.1):
                if future.done():
                    future.result()
                    raise RuntimeError("no short output")
            time.sleep(.2)
            if future.done():
                raise RuntimeError("no overlap")
            second, cold_ticks, start = stream(args, long, 16, f"long-{i}")
            first, ticks, _ = future.result()
        gaps = [b-a for a,b in zip(ticks,ticks[1:]) if b>start and a<cold_ticks[0]]
        if not gaps or second["prompt"] < args.tokens-64 or second["cached"] not in (0,None):
            raise RuntimeError(("missing overlap or unexpected cache reuse",second))
        if any(t["generated"] != 256 or not t["visible_chunks"] for t in (solo,first)):
            raise RuntimeError(("short output missing or below token budget",solo,first))
        trial = dict(solo=solo, mixed=first, long=second, gap_s=max(gaps),
                     during=sum(start <= t < cold_ticks[0] for t in ticks))
        trials.append(trial)
        print(json.dumps(trial),flush=True)
        Path(args.out+".partial").write_text(json.dumps(trials,indent=2))
    Path(args.out+".partial").replace(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--passes",type=int,choices=[1,3],default=1)
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--tokens",type=int,default=16384)
    run(p.parse_args())
