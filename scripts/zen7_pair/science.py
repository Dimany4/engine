"""Strict, loopback-only science diagnostic. Uses caller-supplied data."""
import argparse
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


def ask(a, question):
    system = "You are a PhD scientist. Solve the multiple-choice question rigorously and put the single final option letter (A, B, C, or D) inside \\boxed{X}."
    body = dict(model=a.model, temperature=0, max_tokens=a.tokens, passes=a.passes,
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="zen7")
    p.add_argument("--port", type=int, default=18987)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--effort", default="low")
    p.add_argument("--passes", type=int, choices=[1, 3], default=1)
    a = p.parse_args()
    raw = a.data.read_bytes()
    items = json.loads(raw)["items"]
    if not items or len({i["id"] for i in items}) != len(items):
        p.error("empty or duplicate items")
    if any(i["answer"].upper() not in list("ABCD") or not i["question"].strip() for i in items):
        p.error("invalid item")
    config = dict(model=a.model, requested_passes=a.passes, tokens=a.tokens, effort=a.effort,
                  sha256=hashlib.sha256(raw).hexdigest(), n=len(items))
    rows = []
    with a.out.open("x") as f:
        print(json.dumps(config), file=f, flush=True)
        for i in items:
            start = time.monotonic()
            try:
                answer, n, finish = ask(a, i["question"])
            except Exception as e:
                detail = str(e) if isinstance(e, RuntimeError) else type(e).__name__
                print(json.dumps(dict(id=i["id"], error=detail)), file=f)
                raise SystemExit(f"Unscored request failure after {len(rows)} completions")
            row = dict(id=i["id"], seconds=time.monotonic()-start, tokens=n, finish=finish,
                       correct=answer == i["answer"].upper(), parsed=bool(answer))
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
        summary = {k: sum(r[k] for r in rows) for k in ("correct", "parsed", "tokens")}
        summary.update(completed=len(rows), capped=sum(r["finish"] == "length" for r in rows))
        print(json.dumps(summary), file=f)
        print(summary)


if __name__ == "__main__":
    main()
