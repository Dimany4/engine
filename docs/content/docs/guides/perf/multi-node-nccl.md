---
title: Multi-node NCCL inference
description: Run tensor parallelism across machines while each node contributes local CUDA ranks.
---

Multi-node NCCL inference extends tensor parallelism across machines. Each node contributes one or more local CUDA ranks to one global NCCL communicator.

This is separate from the [ring backend](/docs/guides/perf/multi-machine-ring/). Multi-node NCCL uses `ENGINE_MN_*` variables and does not use `RING_CONFIG`.

## Build

Build the same CUDA+NCCL binary on every node:

```bash
cargo install --locked --git https://github.com/hanzoai/engine hanzo-cli --features "cuda nccl flash-attn cudnn"
```

Every node should use the same model, dtype, quantization, and runtime arguments. Use `CUDA_VISIBLE_DEVICES` on each node to choose the local GPUs that participate.

## Environment

Use the same local TP size on every node. The global world size should be:

```text
global world size = local TP size * number of nodes
```

The global tensor-parallel size must be compatible with the model:

- Attention heads must divide evenly across all ranks.
- KV heads must either divide evenly across all ranks or be replicated evenly when there are fewer KV heads than ranks.

Incompatible sizes fail at startup; Hanzo Engine does not automatically drop ranks.

Common variables:

| Variable | Where | Purpose |
|---|---|---|
| `ENGINE_MN_GLOBAL_WORLD_SIZE` | All nodes | Total NCCL ranks across all nodes. Presence of this variable enables multi-node mode. |
| `ENGINE_MN_LOCAL_WORLD_SIZE` | All nodes | Number of local CUDA ranks contributed by each node. |
| `ENGINE_MN_HEAD_NUM_WORKERS` | Head node | Number of worker nodes. |
| `ENGINE_MN_HEAD_PORT` | Head node | TCP port used to distribute the NCCL id to worker nodes. |
| `ENGINE_MN_WORKER_SERVER_ADDR` | Worker nodes | `host:port` of the head node. |
| `ENGINE_MN_WORKER_ID` | Worker nodes | Zero-based worker node id. |

Do not set `ENGINE_NO_NCCL`. Do not set `RING_CONFIG`.

## Example

Two nodes, four GPUs per node:

Head node:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENGINE_MN_GLOBAL_WORLD_SIZE=8 \
ENGINE_MN_LOCAL_WORLD_SIZE=4 \
ENGINE_MN_HEAD_NUM_WORKERS=1 \
ENGINE_MN_HEAD_PORT=9000 \
hanzo serve -m Qwen/Qwen3-32B --quant 4
```

Worker node:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENGINE_MN_GLOBAL_WORLD_SIZE=8 \
ENGINE_MN_LOCAL_WORLD_SIZE=4 \
ENGINE_MN_WORKER_SERVER_ADDR=10.0.0.1:9000 \
ENGINE_MN_WORKER_ID=0 \
hanzo serve -m Qwen/Qwen3-32B --quant 4
```

Send client requests to the head node.

## Notes

The head port must be reachable from every worker. NCCL must also be able to use the network interface between nodes; on multi-interface machines, set NCCL networking variables such as `NCCL_SOCKET_IFNAME` in the shell before launching.

Use the ring backend only when you intentionally want the `ring` transport. A binary built with both `nccl` and `ring` will prefer NCCL unless `ENGINE_NO_NCCL=1` is set.
