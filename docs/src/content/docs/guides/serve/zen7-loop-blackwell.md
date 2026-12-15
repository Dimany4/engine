---
title: Serve Zen 7 with the loop on NVIDIA Blackwell
description: Run the Zen 7 NVFP4 checkpoint with its 3-pass loop on RTX PRO 6000 / RTX 5090 (sm_120) and DGX Spark (sm_121), through the OpenAI API.
sidebar:
  order: 9
---

Zen 7 ships a loop: layers 12-27 re-run up to 3 passes, using `zen7_loop_weights.safetensors` from the
checkpoint. Engines that do not run it serve a single pass. Hanzo Engine runs it, and serves the NVFP4
checkpoint behind `/v1/chat/completions` with tool calls and reasoning parsing.

## Build (sm_120)

CUDA 12.8 or newer for `sm_120a`; CUDA 13.0 is what we build with. Pin the toolkit on `PATH` and
`CUDA_HOME` (the CUDA binding crate refuses a toolkit newer than it knows).

```bash
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
export CUDA_COMPUTE_CAP=120          # 121 on DGX Spark
cargo build --release -p hanzo-cli --features cuda --bin hanzo-engine
```

## Serve

Paged-attention, `--max-seq-len` and `--num-loops` go after `text`. Before it they are accepted and ignored,
and a unified-memory host (GB10) then sizes the KV cache for one 1M-token sequence (25.6 GB).

```bash
hanzo-engine serve --port 8000 --host 127.0.0.1 --served-model-name zen7 --max-seqs 24 \
  text -m /models/zen7-35b-a3b-nvfp4 \
  --paged-attn on --pa-cache-type f8e4m3 --pa-memory-mb 8192 --max-seq-len 262144 \
  --num-loops 3
```

The log must show `zen7 loop: 3 passes held of 3, span 12..28`. Without `--num-loops 3` the server runs one
pass and a request with `"passes": 3` is refused with HTTP 400.

`--num-loops N` is both the default and the cap. A request chooses with the `passes` field (1 to N), or `"auto"`
(resolves to the cap, and may halt early on prefill):

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"zen7","messages":[{"role":"user","content":"hi"}],"passes":1}'
```

`passes: 1` is bit-exact with the stock network.

Passes 1 to 3 are the trained range. Passes 4 to 9 are accepted when `--num-loops` allows them, but they reuse
the deepest trained pass and have no quality evidence yet; 10 is refused with HTTP 400. A request that sends no
`passes` takes it from `reasoning_effort` when the server holds more than one pass: `low` 1, `medium` 2, `high` 3
(clamped to the cap), `xhigh` the cap. Send `passes` explicitly when comparing loop on against loop off.

## Check it

`tools/zen7_loop_conformance.py` needs only Python 3:

```bash
python3 tools/zen7_loop_conformance.py --base http://127.0.0.1:8000 --model zen7 check --out out
python3 tools/zen7_loop_conformance.py --base http://127.0.0.1:8000 --model zen7 longctx --tokens 131072 --out out
```

`check` asserts: each of `passes=1` and `passes=3` is deterministic at temperature 0, the two differ,
`passes` above the cap is refused (`--cap` names the server's `--num-loops`, default 3), `"auto"` is accepted, tool calls parse with the loop on, and reasoning is split from the
answer. It writes per-token logprobs to `out/logprobs.json`; `compare A B --tol T` diffs two such files
(for example the served path against `--paged-attn off` with `ENGINE_ZEN6_CUDA_GRAPHS=0`).

## Cost

Each extra pass re-runs 16 of 40 layers: 56 layer evaluations per token at 2 passes and 72 at 3 (1.4x and
1.8x the compute of one pass). Each pass keeps its own KV and recurrent state.
