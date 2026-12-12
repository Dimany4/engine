#!/usr/bin/env python3
"""Evaluate a mounted Zen7 `.hmem` semantic bank against a running `hanzo-engine` endpoint.

Measures generated factual recall (train prompts), held-out paraphrase recall,
unrelated factual control preservation, and per-request wall-clock latency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.request

from zen7_compile_semantic_bank import PRIVATE_CORPUS


def query(url: str, prompt: str, model: str = "zen7", max_tokens: int = 16) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    ms = (time.perf_counter() - t0) * 1e3
    txt = data["choices"][0]["message"]["content"].strip()
    return txt, round(ms, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1239/v1/chat/completions")
    ap.add_argument("--label", default="mounted")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    fact_rows = []
    para_rows = []
    ctrl_rows = []
    f_ok = p_ok = c_ok = 0

    for f in PRIVATE_CORPUS["facts"]:
        ans, ms = query(args.url, f["train_prompt"])
        hit = f["target_word"].lower() in ans.lower()
        f_ok += int(hit)
        fact_rows.append({"id": f["id"], "expected": f["target_word"], "got": ans, "hit": hit, "ms": ms})
        for idx, pp in enumerate(f["paraphrases"]):
            pans, pms = query(args.url, pp)
            phit = f["target_word"].lower() in pans.lower()
            p_ok += int(phit)
            para_rows.append({"id": f"{f['id']}#p{idx}", "expected": f["target_word"], "got": pans, "hit": phit, "ms": pms})

    for c in PRIVATE_CORPUS["controls"]:
        ans, ms = query(args.url, c["prompt"])
        expected_list = c["expected"] if isinstance(c["expected"], list) else [c["expected"]]
        hit = any(e.lower() in ans.lower() for e in expected_list)
        c_ok += int(hit)
        ctrl_rows.append({"id": c["id"], "expected": expected_list, "got": ans, "hit": hit, "ms": ms})

    latencies = [r["ms"] for r in fact_rows + para_rows + ctrl_rows]
    report = {
        "label": args.label,
        "url": args.url,
        "summary": {
            "facts_hit": f"{f_ok}/{len(fact_rows)}",
            "paraphrases_hit": f"{p_ok}/{len(para_rows)}",
            "controls_hit": f"{c_ok}/{len(ctrl_rows)}",
            "median_latency_ms": round(sorted(latencies)[len(latencies) // 2], 1),
        },
        "facts": fact_rows,
        "paraphrases": para_rows,
        "controls": ctrl_rows,
    }
    txt = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
