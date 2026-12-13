#!/usr/bin/env python3
"""Reproducible 4-mode benchmark matrix for Zen 7 (Issue #63).

Modes (CUDA / DGX qualification):
  1. baseline             : ENGINE_CUDA_GRAPHS=0, ENGINE_ZEN6_CUDA_GRAPHS=0, KV=bf16
  2. cuda_graphs          : ENGINE_CUDA_GRAPHS=1, ENGINE_ZEN6_CUDA_GRAPHS=1, KV=bf16
  3. fp8_kv               : ENGINE_CUDA_GRAPHS=0, ENGINE_ZEN6_CUDA_GRAPHS=0, KV=f8e4m3
  4. cuda_graphs_fp8_kv   : ENGINE_CUDA_GRAPHS=1, ENGINE_ZEN6_CUDA_GRAPHS=1, KV=f8e4m3

Also supports `--endpoint http://127.0.0.1:36900 --model Zen7-35B-A3B-3bit-text`
to benchmark an already-running local Metal or CUDA server (prefill, decode,
TTFT, ITL, RSS memory, 3/3 quality check, and 2-turn tool-call replay).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODES = {
    "baseline": {
        "env": {"ENGINE_CUDA_GRAPHS": "0", "ENGINE_ZEN6_CUDA_GRAPHS": "0"},
        "extra_args": [],
    },
    "cuda_graphs": {
        "env": {"ENGINE_CUDA_GRAPHS": "1", "ENGINE_ZEN6_CUDA_GRAPHS": "1"},
        "extra_args": [],
    },
    "fp8_kv": {
        "env": {"ENGINE_CUDA_GRAPHS": "0", "ENGINE_ZEN6_CUDA_GRAPHS": "0"},
        "extra_args": ["--paged-cache-type", "f8e4m3"],
    },
    "cuda_graphs_fp8_kv": {
        "env": {"ENGINE_CUDA_GRAPHS": "1", "ENGINE_ZEN6_CUDA_GRAPHS": "1"},
        "extra_args": ["--paged-cache-type", "f8e4m3"],
    },
}

QUALITY_PROMPTS = [
    ("arith", "Compute 37 * 43. Reply with just the number.", "1591"),
    ("capital", "What is the capital of Japan? Reply with one word.", "Tokyo"),
    ("code", "Write a 1-line Python lambda that squares x.", "lambda"),
]

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(base_url, payload, stream=False):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        resp = OPENER.open(req, timeout=180)
        status = resp.status
        if not stream:
            body = json.loads(resp.read().decode("utf-8"))
            return status, body, time.perf_counter() - t0
        first_tok_t = None
        chunks = []
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if first_tok_t is None:
                delta = (obj.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    first_tok_t = time.perf_counter()
            chunks.append(obj)
        return status, chunks, (t0, first_tok_t, time.perf_counter())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace"), time.perf_counter() - t0


def run_probe(base_url, model, pid=None):
    results = {"endpoint": base_url, "model": model, "quality": [], "decode_128": {}, "tool_2turn": {}}
    passed = 0
    for name, prompt, expected in QUALITY_PROMPTS:
        st, chunks, (t0, t_first, t_end) = post_json(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
                "temperature": 0.0,
                "enable_thinking": False,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
        )
        text = "".join(
            (c.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for c in chunks
        )
        usage = next((c.get("usage") for c in reversed(chunks) if c.get("usage")), {})
        comp = usage.get("completion_tokens", len(chunks))
        ttft_ms = ((t_first - t0) * 1000.0) if t_first else -1.0
        decode_s = max(t_end - (t_first or t0), 1e-6)
        ok = st == 200 and expected.lower() in text.lower()
        passed += int(ok)
        results["quality"].append(
            {
                "name": name,
                "status": st,
                "ok": ok,
                "ttft_ms": round(ttft_ms, 2),
                "itl_ms": round(decode_s * 1000.0 / max(comp - 1, 1), 2),
                "decode_tok_s": round(comp / decode_s, 2),
            }
        )

    st, chunks, (t0, t_first, t_end) = post_json(
        base_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Explain how paged attention works in 4 concise bullet points.",
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
    )
    usage = next((c.get("usage") for c in reversed(chunks) if c.get("usage")), {})
    comp = usage.get("completion_tokens", len(chunks))
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else -1.0
    decode_s = max(t_end - (t_first or t0), 1e-6)
    results["decode_128"] = {
        "status": st,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": comp,
        "ttft_ms": round(ttft_ms, 2),
        "itl_ms": round(decode_s * 1000.0 / max(comp - 1, 1), 2),
        "decode_tok_s": round(comp / decode_s, 2),
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    st1, b1, dt1 = post_json(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
            "tools": tools,
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    msg1 = b1["choices"][0]["message"] if isinstance(b1, dict) and "choices" in b1 else {}
    tc = msg1.get("tool_calls") or [
        {
            "id": "call_bench_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
        }
    ]
    st2, b2, dt2 = post_json(
        base_url,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Call get_weather for Tokyo."},
                {
                    "role": "assistant",
                    "content": msg1.get("content"),
                    "reasoning_content": msg1.get("reasoning_content"),
                    "tool_calls": tc,
                },
                {
                    "role": "tool",
                    "tool_call_id": tc[0].get("id") or "call_bench_1",
                    "name": "get_weather",
                    "content": '{"temp_c":22,"condition":"sunny"}',
                },
            ],
            "tools": tools,
            "max_tokens": 128,
            "temperature": 0.0,
        },
    )
    results["tool_2turn"] = {
        "turn1_status": st1,
        "turn1_sec": round(dt1, 2),
        "turn2_status": st2,
        "turn2_sec": round(dt2, 2),
        "turn2_usage": b2.get("usage", {}) if isinstance(b2, dict) else {},
    }
    results["quality_score"] = f"{passed}/{len(QUALITY_PROMPTS)}"
    if pid is not None:
        try:
            rss_kb = int(
                subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).decode().strip()
            )
            results["rss_mib"] = round(rss_kb / 1024.0, 1)
        except Exception:
            pass
    return results


def main():
    ap = argparse.ArgumentParser(description="Zen 7 4-mode CUDA + FP8 KV / Metal benchmark")
    ap.add_argument("--endpoint", help="Existing OpenAI-compatible endpoint (e.g. http://127.0.0.1:36900)")
    ap.add_argument("--binary", default="hanzo-engine", help="Path to hanzo-engine binary for 4-mode launch")
    ap.add_argument("--model", required=True, help="Model ID or GGUF path")
    ap.add_argument("--port", type=int, default=36910)
    ap.add_argument("--modes", nargs="+", default=list(MODES.keys()), choices=list(MODES.keys()))
    args = ap.parse_args()

    if args.endpoint:
        print(json.dumps(run_probe(args.endpoint, args.model), indent=2))
        return

    report = {}
    for mode in args.modes:
        spec = MODES[mode]
        env = os.environ.copy()
        env.update(spec["env"])
        cmd = [
            args.binary,
            "serve",
            "-m",
            args.model,
            "--host",
            "127.0.0.1",
            "-p",
            str(args.port),
            *spec["extra_args"],
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{args.port}"
        try:
            ready = False
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early in mode {mode}: {proc.returncode}")
                try:
                    with OPENER.open(base + "/v1/models", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1)
            if not ready:
                raise RuntimeError(f"server timed out starting in mode {mode}")
            report[mode] = run_probe(base, args.model, pid=proc.pid)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
