---
title: Run a pinned Zen model offline
description: Pick a Zen model for the machine, pull or import it verified by sha256, and run it with no network.
---

`hanzo-engine zen` installs a Zen model that this binary has pinned: an exact commit of a Zen release, and the size and sha256 of every file it uses (the weights, `LICENSE` and `NOTICE`). It chooses the largest pin that fits the machine's free memory, downloads it into the shared Hugging Face cache, checks every byte, and from then on runs it without a network.

## Quick start

```bash
hanzo-engine zen pull
```

```bash
hanzo-engine run -m zen:auto
```

`zen pull` with no argument picks the pin for this machine (see `zen select`), downloads it, verifies it, and makes it active. `-m zen:auto` loads the active pin; `-m zen:<pin>` loads a specific one. Both work with `run`, `serve`, `bench` and `from-config`; `tune`, `quantize`, `train` and `distill` refuse them. With `--cpu`, the memory check counts RAM only; pass `--cpu` to `zen select`, `zen pull`, `zen use` and `zen rollback` too when the model will run on the CPU, so they size the pin the same way. On unified memory (Apple Silicon and other integrated GPUs) the device can use no more than the RAM that is free, so that is what is counted.

## Commands

| Command | What it does |
|---|---|
| `zen list` | Every pin: size, memory it needs, whether it fits here, licence, and which is downloaded, active or previous. |
| `zen select [--json]` | Which pin this machine's free memory selects. Changes nothing. |
| `zen pull [PIN]` | Download a pin into the shared cache at its pinned commit, resuming a partial download, and keep only files whose sha256 matches. Activates it if it fits. |
| `zen verify [PIN]` | Re-hash every file of a pin (default: the active one). |
| `zen use PIN` | Make an installed pin active; the current one becomes the rollback target. |
| `zen rollback` | Go back to the previously active pin. Running it again undoes it. |
| `zen export PIN DIR` | Copy a verified pin and a manifest into a new directory. |
| `zen import DIR` | Install a directory written by `zen export`. Works offline. |

## What is checked, and when

- **On pull and import**, every file is hashed against the digest compiled into the binary. A bundle's manifest names only the pin and its commit and carries no digests, so nothing in a bundle can vouch for its own bytes. Bytes from a server that differ from the pin are refused and removed.
- **On every load** through `-m zen:...`, the engine checks that the machine has the memory the pin needs and re-hashes every file before loading. A missing file, a changed byte or too little memory stops the load with a message naming the fix.
- **Only pinned files are loaded.** The engine loads from `hanzo-zen/<pin>/` in the cache, which holds hard links to the verified files and nothing else, so files other tools put in the shared snapshot are never read.
- **Nothing falls back.** `-m zen:...` loads only the local, verified files. A missing model is an error; it is never downloaded on demand and never replaced with a hosted model. Once a `zen:` model is resolved, every Hugging Face access in that process is local-only, so adapters and other add-ons load only if they are already in the cache.
- **Before a download or import**, the free space on the cache volume must hold what is still missing plus 512 MiB.
- **Downloads write only to `blobs/<pinned sha256>.part`** and never read past the pinned size, whatever the server says. An interrupted pull resumes from that file when run again; a partial answer that starts at the wrong byte is not appended, and a resumed file that fails its check is fetched once more from the start. A link planted in place of the partial file, the import's temporary file or the load directory is removed, never written or deleted through.

`zen pull`, `use`, `rollback` and `import` take a lock beside the state file, so two at once run one after the other, and loads of one pin take a lock of their own. Two limits remain. Files are hashed just before the loader opens them, not while it reads them, so a process that can write to your cache in that moment could swap a file. And reloading a model through the HTTP API does not hash again; restart the server to re-verify.

Loading a `zen:` model reads only local files, but the server is still a server. `serve` listens on `0.0.0.0` and announces itself over mDNS by default; add `--host 127.0.0.1 --no-advertise` to keep it on this machine. Features that fetch on request still reach the network when used: web search (`--enable-search`), image URLs in requests, and MCP servers you configure.

## Offline machines

On a machine with a network:

```bash
hanzo-engine zen pull zen6-nano-4b-pq2
```

```bash
hanzo-engine zen export zen6-nano-4b-pq2 /media/usb/zen6-nano-4b-pq2
```

On the offline machine:

```bash
hanzo-engine zen import /media/usb/zen6-nano-4b-pq2
```

```bash
HF_HUB_OFFLINE=1 hanzo-engine run -m zen:auto
```

With `HF_HUB_OFFLINE=1` set, `zen pull` refuses to start and points to `zen import`.

## Where files live

Model files go in the Hugging Face hub cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), in the hub's own layout, so `hanzo-engine cache list` and other hub tools see them. Each load also refreshes `hanzo-zen/<pin>/` in that cache: hard links to the verified files, which take no extra space while the snapshot exists. Which pin is active, and the previous one, is kept in `~/.cache/hanzo/zen/state.json`. To undo an install, run `zen rollback` or `zen use` for another pin, then `hanzo-engine cache delete -m <repo>`, which removes the repo and its pins' `hanzo-zen/<pin>/` directories, so the space is freed.

## Pinned models

| Pin | Weights | Download | Needs |
|---|---|---|---|
| `zen6-nano-4b-pq2` | `zenlm/zen6-nano-4b` `PQ2_0` | 1.07 GiB | 3.00 GiB |
| `zen6-nano-9b-pq2` | `zenlm/zen6-nano-9b` `PQ2_0` | 2.25 GiB | 4.25 GiB |

Both are Apache-2.0. A variant is pinned only after it gives correct answers to known-answer prompts at temperature 0, offline. "Needs" is the highest peak memory measured on CPU (the benchmark below, and serving short prompts), times 1.25, rounded up to 256 MiB.

Measured on a 4-core Intel Xeon at 2.10 GHz, Linux, no GPU, with no network interface (`unshare -rn`):

| Pin | Prompt | Prefill | Decode | Peak memory |
|---|---|---|---|---|
| `zen6-nano-4b-pq2` | 2,048 tokens | 4.7 tokens/s | 3.3 tokens/s | 2,324 MiB |
| `zen6-nano-9b-pq2` | 512 tokens | 3.9 tokens/s | 2.6 tokens/s | 2,716 MiB |
| `zen6-nano-9b-pq2` | 2,048 tokens | not reported | not reported | 3,295 MiB |

These are CPU numbers from one machine; serving short prompts peaked at 1,856 MiB (4B) and 2,813 MiB (9B). The 9B 2,048-token run shared the CPU with other work, so only its memory is reported. Prefill on CPU is slow for this hybrid architecture: a 2,048-token prompt takes about 7 minutes on the 4B. Apple Silicon, CUDA and Windows have not been measured for these pins yet.
