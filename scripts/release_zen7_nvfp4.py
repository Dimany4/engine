#!/usr/bin/env python3
"""Repair the public Zen 7 NVFP4 snapshot on a linked worker.

Run with --revision <reviewed HF commit prefix> to validate locally. Add
--publish to commit only the verified delta against that exact parent. Requires
huggingface_hub, safetensors, numpy and the worker's existing Hub login.
"""
import argparse
import json
import re
import tempfile
from pathlib import Path

from zen7_nvfp4 import INDEX, LOOP, LOOP_INDEX, chunks, finalize, layout

REPO = "zenlm/zen7-35b-a3b-nvfp4"
SHARD = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")
SCALE = re.compile(r"(?:.*\.)?layers\.1\..*ngram_embedding\.weight_scale")


def verify_delta(base, clean, owners, removed):
    if len(removed) != 1:
        raise ValueError(f"Expected one duplicate, found {len(removed)}")
    shard, name = removed[0]
    if not SCALE.fullmatch(name) or not shard.startswith("model-00006-") or not owners[name].startswith("model-00001-"):
        raise ValueError("Unexpected duplicate or shard ownership")
    metadata, before = layout(base, shard)
    updated, after = layout(clean, shard)
    if metadata != updated or set(after) != set(before) - {name}:
        raise ValueError("Repaired shard has unexpected keys or metadata")
    with (base / shard).open("rb") as src, (clean / shard).open("rb") as dst:
        for key, (info, offset, length) in after.items():
            original, pos, count = before[key]
            if (length != count or info["shape"] != original["shape"] or info["dtype"] != original["dtype"]
                    or any(a != b for a, b in zip(chunks(src, pos, count), chunks(dst, offset, length)))):
                raise ValueError(f"Retained tensor changed: {key}")
    return shard


def release(api, download, open_tensors, add, revision, publish):
    if not re.fullmatch(r"[a-f0-9]{12,40}", revision):
        raise ValueError("Provide a reviewed Hub commit prefix of at least 12 hex characters")
    head = api.model_info(REPO)
    if not head.sha.startswith(revision):
        raise ValueError(f"Hub main changed to {head.sha}. Review before proceeding.")
    files = {f.rfilename for f in head.siblings}
    if "SHA256SUMS" in files:
        raise ValueError("Release contains checksums requiring separate review")
    weights = {f for f in files if "/" not in f and f.endswith(".safetensors")}
    if LOOP not in weights or any(not SHARD.fullmatch(f) for f in weights - {LOOP}):
        raise ValueError("Unexpected weight inventory")
    manifests = files & {"zen7_nvfp4_manifest.json", "zen7_bake_manifest.json"}
    base = Path(download(repo_id=REPO, revision=head.sha, allow_patterns=sorted(weights | manifests | {INDEX})))
    owners = json.loads((base / INDEX).read_bytes())["weight_map"]
    if set(owners.values()) != weights - {LOOP}:
        raise ValueError("Base index does not match Hub weight inventory")
    with tempfile.TemporaryDirectory(prefix="zen7-repair-", dir=base.parent.parent) as temp:
        clean = Path(temp)
        for filename in weights:
            (clean / filename).symlink_to((base / filename).resolve())
        (clean / INDEX).write_bytes((base / INDEX).read_bytes())
        removed = finalize(clean)
        shard = verify_delta(base, clean, owners, removed)
        for manifest in manifests:
            raw = (base / manifest).read_text()
            if shard in raw or "artifact_digest" in raw or INDEX in raw:
                raise ValueError(f"Review integrity references in {manifest} before publication")
        loops = json.loads((clean / LOOP_INDEX).read_bytes())["weight_map"]
        for filename in sorted(weights):
            expected = set(loops) if filename == LOOP else {k for k, v in owners.items() if v == filename}
            with open_tensors(str(clean / filename), framework="np") as tensors:
                if set(tensors.keys()) != expected:
                    raise ValueError(f"Strict key check failed: {filename}")
        changes = [shard, INDEX, LOOP_INDEX]
        print("HANZO_RESULT:" + json.dumps({"parent": head.sha, "changes": changes, "removed": removed,
                          "base_keys": len(owners), "loop_keys": len(loops)}))
        if not publish:
            return
        result = api.create_commit(
            repo_id=REPO, revision="main", parent_commit=head.sha,
            operations=[add(path_in_repo=f, path_or_fileobj=str(clean / f)) for f in changes],
            commit_message="Remove redundant Zen 7 ngram scale and index native loop weights",
        )
        if api.model_info(REPO).sha != result.oid:
            raise RuntimeError("Published commit is no longer the Hub head. Inspect the revision.")
        print("HANZO_RESULT:" + json.dumps({"published": result.oid, "url": str(result.commit_url)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
    from safetensors import safe_open

    release(HfApi(), snapshot_download, safe_open, CommitOperationAdd, args.revision, args.publish)


if __name__ == "__main__":
    main()
