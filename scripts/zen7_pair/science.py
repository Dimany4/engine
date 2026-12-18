"""Strict, loopback-only science diagnostic. Uses caller-supplied data."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import re
import time
from pathlib import Path


def choice(text):
    boxes = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text, re.I)
    if boxes:
        return boxes[-1].upper()
    m = re.search(r"(?:^|\n)\s*(?:final answer\s*[:=]\s*)?\(?([A-D])\)?\.?\s*$", text, re.I)
    return m[1].upper() if m else None


def ask(a, question, seed):
    system = "You are a PhD scientist. Solve the multiple-choice question rigorously and put the single final option letter (A, B, C, or D) inside \\boxed{X}."
    body = dict(model=a.model, seed=seed, temperature=a.temperature, max_tokens=a.tokens, passes=a.passes,
                reasoning_effort=a.effort, chat_template_kwargs={"enable_thinking": True},
                messages=[dict(role="system", content=system), dict(role="user", content=question)])
    con = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
    try:
        con.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        data = json.load(response)
        c = data["choices"][0]
        n = data["usage"]["completion_tokens"]
        if data.get("error") or not n or c.get("finish_reason") not in ("stop", "length"):
            raise RuntimeError("incomplete response")
        return choice(c["message"].get("content") or ""), n, c["finish_reason"]
    finally:
        con.close()


def consensus(answers):
    # Unique plurality. Ties and abstentions never receive credit.
    top = Counter(x for x in answers if x).most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None
    return top[0][0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="zen7")
    p.add_argument("--port", type=int, default=18987)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--effort", default="low")
    p.add_argument("--passes", type=int, choices=[1, 3, 6, 9], default=1)
    p.add_argument("--samples", type=int, choices=[1, 8], default=1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--diamond", action="store_true")
    p.add_argument("--precision", choices=["bf16", "nvfp4"])
    p.add_argument("--weights-sha256")
    p.add_argument("--binary-sha256")
    a = p.parse_args()
    a.temperature = 0 if a.samples == 1 else 0.7
    if a.tokens < 1 or a.seed < 0 or a.seed > 2**63 - 8:
        p.error("invalid token budget or seed")
    raw = a.data.read_bytes()
    items = json.loads(raw)["items"]
    if not items or len({i["id"] for i in items}) != len(items):
        p.error("empty or duplicate items")
    if any(i["answer"].upper() not in list("ABCD") or not i["question"].strip() for i in items):
        p.error("invalid item")
    digest = hashlib.sha256(raw).hexdigest()
    if a.diamond and (len(items) != 198 or len({i["question"].strip() for i in items}) != 198
                      or not a.precision or not all(re.fullmatch("[a-f0-9]{64}", h or "")
                      for h in (a.weights_sha256, a.binary_sha256))):
        p.error("Diamond requires 198 unique items, precision and artifact hashes")
    config = dict(samples=a.samples, temperature=a.temperature, seed=a.seed,
                  declared_precision=a.precision, declared_weights=a.weights_sha256,
                  declared_binary=a.binary_sha256, runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model=a.model, requested_passes=a.passes, tokens=a.tokens, effort=a.effort,
                  sha256=digest, n=len(items))
    rows = []
    with a.out.open("x") as f:
        print(json.dumps(config), file=f, flush=True)
        for i in items:
            start = time.monotonic()
            try:
                with ThreadPoolExecutor(a.samples) as pool:
                    results = list(pool.map(lambda seed: ask(a, i["question"], seed),
                                            range(a.seed, a.seed + a.samples)))
                answer = consensus([r[0] for r in results])
                n = sum(r[1] for r in results)
                capped = sum(r[2] == "length" for r in results)
            except Exception as e:
                detail = str(e) if isinstance(e, RuntimeError) else type(e).__name__
                print(json.dumps(dict(id=i["id"], error=detail)), file=f)
                raise SystemExit(f"Unscored request failure after {len(rows)} completions")
            row = dict(id=i["id"], seconds=time.monotonic()-start, tokens=n, capped=capped, parsed_samples=sum(bool(r[0]) for r in results),
                       correct=answer == i["answer"].upper(), parsed=bool(answer))
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
        summary = {k: sum(r[k] for r in rows) for k in ("correct", "parsed", "tokens")}
        summary.update(completed=len(rows), capped=sum(r["capped"] for r in rows))
        print(json.dumps(summary), file=f)
        print(summary)


if __name__ == "__main__":
    main()
