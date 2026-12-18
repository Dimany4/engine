# Qualifying Zen 7 during learning

`track5_learning_perf` loads one isolated model and runs a fixed greedy workload. It compares base, scoped PLE, domain, project, ordered domain plus project, personal preference, authorized retrieval plus project, concurrent neural compilation, and two and four concurrent projects. Use a quiet benchmark host with a dedicated accelerator. Never point this process at the serving instance.

## Prepare the workload

Keep the checkpoint directory separate from the fixture directory. Put the GGUF weights, PLE shard, tokenizer and model configuration in the checkpoint directory. Prepare seven real compressed delta bundles with the same canonical `parent_base_sha256`. Stage two revisions of the first project as separate bundles. The private correction bank must have a compatible PLE fingerprint, a cue with a known effect, and an entry in `symbol_index` for the retrieval test.

Save a private JSON file using this structure. Replace the illustrative IDs, paths, key and digest placeholders. Paths are relative to the JSON file. Never check private prompts, weights or banks into source control.

```json
{
  "coder_bundle": "domain.safetensors",
  "personal_bundle": "personal.safetensors",
  "project_bundles": [
    "alpha-v1.safetensors",
    "beta.safetensors",
    "gamma.safetensors",
    "delta.safetensors"
  ],
  "next_revision_bundle": "alpha-v2.safetensors",
  "correction_bank": "verified.hmem",
  "correction_prompt": [3321, 8204, 19],
  "correction_target": [5287],
  "revision_prompt": [805, 649, 31],
  "revision_target": [1014],
  "retrieval_key": "fixture_symbol",
  "prompt": [2071, 1452, 32, 198],
  "reference_sha256": {
    "base": "<base hash>",
    "base_ple": "<scoped bank hash>",
    "coder": "<domain hash>",
    "personal": "<preference hash>",
    "project-alpha": "<alpha v1 hash>",
    "project-beta": "<beta hash>",
    "project-gamma": "<gamma hash>",
    "project-delta": "<delta hash>",
    "track5-combined": "<domain then alpha v1 hash>",
    "retrieval_project": "<retrieval and alpha v1 hash>"
  }
}
```

Choose the prompt and generate references on an independently verified engine with identical checkpoints, tokenizer, token IDs and generation budget. Disable EOS stopping and use greedy decoding. Each lowercase SHA-256 covers exactly `--n-gen` generated u32 token IDs in little-endian order. This function hashes an existing array of token IDs.

```python
import hashlib

def reference_sha256(token_ids):
    return hashlib.sha256(b"".join(t.to_bytes(4, "little") for t in token_ids)).hexdigest()
```

Each project must produce a distinguishable result on the same prompt. Domain, personal and combined outputs must differ from base. The ordered stack must also differ from each member. For retrieval, use the bank's namespace and alpha v1. Prepend the tokenizer's encoding of `key\nvalue\n` without special tokens to the prompt. Select a key that appears in the top eight scoped hits. The two shorter probe targets are exact generated sequences for their respective cues. Their lengths determine the number of generated tokens in those probes.

## Run on the qualification host

Run from the repository root. Unset inherited model and tokenizer SHA overrides so the engine measures the files. Start without preloaded adapters or memory banks. Size the total cache for four simultaneous prompt and completion pairs, including room for context alignment. Choose an even repetition count for balanced forward and reverse sweeps. Use unique receipt names.

```sh
export ENGINE_MODEL_DIR=/data/models/zen7-qualification
export ENGINE_TOKENIZER_PATH="$ENGINE_MODEL_DIR/tokenizer.json"
unset ENGINE_BASE_MODEL_SHA256 ENGINE_TOKENIZER_SHA256 HANZO_BASE_MODEL_SHA256 HANZO_TOKENIZER_SHA256
unset HANZO_MEMORY_BANKS
HANZO_ZEN7_PERSONALIZED_GRAPHS=1 cargo run --locked --release -p hanzo-bench \
  --bin track5_learning_perf --features cuda,flash-attn -- \
  --workload /data/private/workload.json --json ./track5-flash.json \
  --n-gen 128 --repetitions 20 --paged-ctxt-len 8192 \
  gguf --quantized-model-id "$ENGINE_MODEL_DIR" \
  --tok-model-id "$ENGINE_MODEL_DIR" \
  --quantized-filename 'base.gguf;ple.gguf' --max-batch-size 4
```

Use the actual shard names in loader order. Repeat with `--features cuda-full` and a different receipt path. For longer contexts, increase both the permitted context and cache budget after checking memory headroom. The personalized graph switch applies to the benchmark process only.

## Interpret the receipt

- A nonzero exit signals an incomplete run or a failed gate. Completed runs record raw repetitions and checks even on target failure. Reject contention, missing host observations, cached or incomplete samples, and mismatched references. Retain failed receipts.
- Decode overhead compares elapsed time per generated token after the first. Project and combined budgets are 5% and 10%. The graph gate requires full decode accounting and at least 99% steady-state personalized replay in every measured project and combined run.
- Visibility runs from mounting a precompiled bank through the complete verified response. Resident activation runs from selecting the warmed second revision through its verified response. These conservative measurements include inference. Neither covers training or the distribution of artifacts.
- The interference test starts a real in-process neural edit on the first generated token. Its temporary bundle is never mounted. Both pooled inter-token p95 and request p95 must degrade by at most 10%. The compiler can serialize work on the pipeline lock. The overlap check measures elapsed work during an outstanding request. GPU kernel overlap requires separate profiling.
- Shared weights are checked through the engine inventory, artifact identity, common dispatch channel, and resident delta accounting. This does not inspect every device allocation. Batch throughput includes prefill. A conservative bound on the intersection of all first-to-last token intervals must be positive. This checks overlapped decoding but cannot prove a particular fused kernel or shared GPU launch. Use batch telemetry for aggregate counts because per-stream snapshots overlap.
- Cross-scope checks compare all concurrent outputs against isolated references and test a second namespace against the mounted bank. Rollback requires exact generated token hashes and zero resident delta bytes. These checks do not certify logit-level equality, access-control coverage beyond the probes, or sustained performance on other workloads.
