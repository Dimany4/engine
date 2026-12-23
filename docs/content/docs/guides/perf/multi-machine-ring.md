---
title: Run across multiple machines
description: Use the ring backend for distributed inference across hosts.
---

When a model exceeds one machine's GPU memory, hanzo can split it across multiple hosts via a ring backend.

## Build

The `ring` feature must be compiled in:

```bash
cargo install --path hanzo-cli --features "cuda flash-attn ring"
```

If the binary is also built with `nccl`, set `ENGINE_NO_NCCL=1` when launching so `Comm::from_device` selects the ring backend.

## Configuration

The ring backend reads its configuration from a JSON file pointed to by the `RING_CONFIG` environment variable. Each participant has its own `RING_CONFIG` with rank-specific values.

Config shape:

```json
{
  "master_ip": "10.0.0.1",
  "master_port": 9000,
  "port": 9001,
  "right_port": 9002,
  "right_ip": "10.0.0.2",
  "rank": 0,
  "world_size": 3
}
```

Non-master ranks (`rank != 0`) must specify `master_ip`. The master rank (`rank = 0`) is reachable via `master_ip`.

## Environment

Ring backend selection is controlled by `RING_CONFIG`:

| Variable | Purpose |
|---|---|
| `RING_CONFIG` | Path to the per-rank ring JSON config. |
| `MN_GLOBAL_WORLD_SIZE` | Total world size across nodes. |
| `MN_LOCAL_WORLD_SIZE` | Local TP size override on the node. |
| `MN_HEAD_NUM_WORKERS` | Number of worker nodes (set on head). |
| `MN_HEAD_PORT` | Head node port. |
| `MN_WORKER_SERVER_ADDR` | Head node address (set on workers). |
| `MN_WORKER_ID` | Worker node id. |
| `NO_NCCL=1` | Disable NCCL fallback. |

Full env var reference: [environment variables](/docs/reference/environment-variables/).

## Pipeline parallelism (GGUF / quantized models)

Quantized GGUF models run the ring as a **pipeline** rather than a tensor-parallel collective, allowing a model larger than any single node to fit across a cluster (including mixed vendors such as a ROCm head with a CUDA worker):

- Rank 0 (the head) owns tokenization, embeddings, `lm_head`, sampling, and streaming, running its own layer range and passing activations around the ring.
- Every other rank is a stateless layer executor loading only its own layer range from disk and forwarding canonical `f32` activations (use `--dtype f32` for heterogeneous clusters).
- Pipeline parallelism is the default when the `ring` feature is active and a GGUF model is loaded (currently wired for `qwen3` and `qwen3moe`). Set `RING_PP=0` to fall back to tensor-parallel behavior.

| Variable | Effect |
|---|---|
| `RING_LAYER_SPLIT="a,b,.."` | Exact per-rank block counts (must sum to the model's layer count, one entry per rank). |
| `RING_MEM_GIB="g0,g1,.."` | Per-rank GPU budget; layers are distributed proportionally. |

```bash
# Machine A, rank 0
RING_CONFIG=ring_0.json hanzo serve -p 1234 --dtype f32 --format gguf -m /models/M -f model.gguf

# Machine B, rank 1 (auto-enters the worker loop)
RING_CONFIG=ring_1.json hanzo serve --dtype f32 --format gguf -m /models/M -f model.gguf
```

## Notes

The ring backend is Linux-only. For single-machine multi-GPU, prefer NCCL-based [tensor parallelism](/docs/guides/perf/multi-gpu-tensor-parallel/).
