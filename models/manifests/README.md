# Model manifests

Content-addressed provenance records for the published Zen 7 checkpoints and the base they
derive from. Each `<id>.json` carries per-file sha256 and size, source repository and revision,
lineage (the base and every transform), tokenizer, chat-template and config hashes, PLE and MTP
aggregate hashes, adapters, quantization, loop-weight hash, a per-class tensor diff against the
base, and the engine that serves it. `manifest_sha256` is the sha256 of the manifest's canonical
JSON (sorted keys, no whitespace) without that field; `index.json` lists every manifest with it.

`base.id` and `base.revision` name the base as it appears in its source repository; they are
provenance, not branding.

Tensor hashes and diffs come from `tools/zprov`:

```
cargo build --release --manifest-path tools/zprov/Cargo.toml
zprov scan  OUT DIR...                  file and per-tensor sha256, one sequential read, hardlinks once
zprov stream OUT SIZE NAME < shard      same, from a stream (curl -L url | zprov stream ...)
zprov diff  OUT A.files.json B.files.json
zprov agg   OUT X.files.json            per-class aggregate hashes over the tensors the index loads
zprov rowdiff A B TENSOR...             rows that differ between two 2-D tensors
```

`diff` and `agg` follow `model.safetensors.index.json`: a tensor counts from the shard the index
names, other copies are reported as `shadowed_copies`. Tensor classes: `routed_experts`,
`shared_expert`, `self_attn`, `linear_attn`, `hyper_connection`, `router`, `ple`, `visual`,
`mtp`, `embed_head`.

What the manifests establish about the public checkpoints:

- `zen7-35b-a3b-bf16` differs from `qwen4-35b-a3b-bf16` in exactly 76 tensors, all dense, all in
  layers 24 to 39. 29 of 33 shards are byte-identical; the other four are repacked and were
  compared tensor by tensor (1243 tensors, 1167 identical). PLE tables, routed experts, vision
  and MTP tensors are identical.
- `zen7-35b-a3b-nvfp4-v71` is what `zenlm/zen7-35b-a3b-nvfp4` serves. Its routed experts and
  PLE are another party's NVFP4 bytes except 65 layer 1 PLE tensors, which carry a sparse row
  overlay (479,223 of 81,251,820 rows).
