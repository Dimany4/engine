#!/usr/bin/env python3
"""Repair the public Zen 7 NVFP4 snapshot on a linked worker.

Run with --revision <reviewed HF commit prefix> to verify a Hub snapshot. Add
--publish to commit only the verified delta against that exact parent. Requires
huggingface_hub, safetensors, numpy and the worker's existing Hub login.
"""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from zen7_nvfp4 import INDEX, LOOP, LOOP_INDEX, chunks, finalize, layout

REPO = "zenlm/zen7-35b-a3b-nvfp4"
REPOS = (REPO, "zenlm/zen7-coder-35b-a3b-nvfp4", "zenlm/zen7-cyber-35b-a3b-nvfp4")
SUMS = "SHA256SUMS"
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(4 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def verify_blob(path, entry):
    """Check cache bytes against the Hub, including Git-managed metadata."""
    size = path.stat().st_size
    if size != entry.size:
        raise ValueError(f"Hub size disagreement for {path.name}")
    if entry.lfs is not None:
        digest = sha256(path)
        if entry.lfs.size != size or digest != entry.lfs.sha256:
            raise ValueError(f"Hub LFS disagreement for {path.name}")
        return digest
    if size > 32 << 20:
        raise ValueError(f"Unexpected non-LFS file size for {path.name}")
    raw = path.read_bytes()
    blob_id = hashlib.sha1(f"blob {size}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if blob_id != entry.blob_id:
        raise ValueError(f"Hub Git blob disagreement for {path.name}")
    return hashlib.sha256(raw).hexdigest()


def preflight(repo, head, download, reviewed_readme):
    entries = {f.rfilename: f for f in head.siblings}
    if len(entries) != len(head.siblings):
        raise ValueError("Duplicate Hub file entry")
    weights = {f for f in entries if f.endswith(".safetensors")}
    if LOOP not in weights or INDEX not in entries or any(not SHARD.fullmatch(f) for f in weights - {LOOP}):
        raise ValueError("Unexpected weight inventory")
    if "files.sha256" in entries or LOOP_INDEX in entries:
        raise ValueError("Review alternate checksums or an existing sidecar index before repair")
    manifests = entries.keys() & {"zen7_nvfp4_manifest.json", "zen7_bake_manifest.json"}
    for name in weights:
        f = entries[name]
        if not f.lfs or not f.size or f.size != f.lfs.size or not re.fullmatch(r"[a-f0-9]{64}", f.lfs.sha256):
            raise ValueError(f"Missing Hub LFS pin for {name}")
    sums = {}
    if SUMS in entries:
        path = Path(download(repo_id=repo, revision=head.sha, allow_patterns=[SUMS])) / SUMS
        verify_blob(path, entries[SUMS])
        for line in path.read_text().splitlines():
            m = re.fullmatch(r"([a-f0-9]{64}) [ *]([A-Za-z0-9_.-]+)", line)
            if not m or m[2] in sums or m[2] in {".", "..", SUMS} or m[2] not in entries:
                raise ValueError("Invalid, duplicate or unknown checksum entry")
            sums[m[2]] = m[1]
        if not (weights | {INDEX}) <= sums.keys():
            raise ValueError("Incomplete weight or index checksums")
        stale = sorted(f for f in weights if entries[f].lfs.sha256 != sums[f])
        if stale:
            raise ValueError(f"Stale weight checksums against Hub parent: {stale}")
    # Verify metadata before downloading any model shards. Updating an edited
    # model card requires the exact reviewed digest, never a blanket override.
    metadata = (sums.keys() | manifests | {INDEX}) - weights
    if sum(entries[f].size for f in metadata) > 128 << 20:
        raise ValueError("Unexpected metadata size")
    base = Path(download(repo_id=repo, revision=head.sha, allow_patterns=sorted(metadata)))
    for name in sorted(metadata):
        digest = verify_blob(base / name, entries[name])
        if name in sums and sums[name] != digest:
            if name != "README.md" or reviewed_readme != digest:
                raise ValueError(f"Checksum mismatch for {name}, Hub SHA-256 {digest}")
            sums[name] = digest
    owners = json.loads((base / INDEX).read_bytes())["weight_map"]
    if set(owners.values()) != weights - {LOOP}:
        raise ValueError("Base index does not match Hub weight inventory")
    return entries, weights, manifests, sums, owners


def release(api, download, open_tensors, add, revision, publish, *,
            repo=REPO, reviewed_readme=None, preflight_only=False):
    if repo not in REPOS or (publish and preflight_only):
        raise ValueError("Invalid repair target or mode")
    if not re.fullmatch(r"[a-f0-9]{12,40}", revision):
        raise ValueError("Provide a reviewed Hub commit prefix of at least 12 hex characters")
    head = api.model_info(repo, files_metadata=True)
    if not head.sha.startswith(revision):
        raise ValueError(f"Hub main changed to {head.sha}. Review before proceeding.")
    entries, weights, manifests, sums, owners = preflight(repo, head, download, reviewed_readme)
    if preflight_only:
        print("HANZO_RESULT:" + json.dumps({"repo": repo, "parent": head.sha, "metadata_only": True}))
        return
    base = Path(download(repo_id=repo, revision=head.sha, allow_patterns=sorted(weights | manifests | {INDEX})))
    for filename in sorted(weights | manifests | {INDEX}):
        verify_blob(base / filename, entries[filename])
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
        digests = {name: sha256(clean / name) for name in changes}
        if sums:
            sums.update(digests)
            (clean / SUMS).write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())))
            changes.append(SUMS)
            digests[SUMS] = sha256(clean / SUMS)
        print("HANZO_RESULT:" + json.dumps({"repo": repo, "parent": head.sha, "changes": changes,
                          "sha256": digests, "removed": removed,
                          "base_keys": len(owners), "loop_keys": len(loops)}))
        if not publish:
            return
        result = api.create_commit(
            repo_id=repo, revision="main", parent_commit=head.sha,
            operations=[add(path_in_repo=f, path_or_fileobj=str(clean / f)) for f in changes],
            commit_message="Remove redundant Zen 7 ngram scale and index native loop weights",
        )
        # Re-read small files by commit and verify the shard's new LFS pin.
        published = api.model_info(repo, revision=result.oid, files_metadata=True)
        remote = {f.rfilename: f for f in published.siblings}
        if published.sha != result.oid or set(remote) != set(entries) | {LOOP_INDEX}:
            raise RuntimeError("Unexpected published inventory")
        for name in entries.keys() - set(changes):
            if remote[name].blob_id != entries[name].blob_id:
                raise RuntimeError(f"Unexpected change to {name}")
        after = Path(download(repo_id=repo, revision=result.oid, allow_patterns=sorted(set(changes) - {shard})))
        for name in changes:
            data = clean / name if name == shard else after / name
            if verify_blob(data, remote[name]) != digests[name]:
                raise RuntimeError(f"Published digest mismatch for {name}")
        if api.model_info(repo).sha != result.oid:
            raise RuntimeError("Published commit is no longer the Hub head. Inspect the revision.")
        print("HANZO_RESULT:" + json.dumps({"published": result.oid, "url": str(result.commit_url)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repo", choices=REPOS, default=REPO)
    parser.add_argument("--reviewed-readme-sha256", help="Exact approved digest for a changed README.md only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true", help="Check pinned metadata without downloading weights")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
    safe_open = None
    if not args.preflight_only:
        from safetensors import safe_open

    release(HfApi(), snapshot_download, safe_open, CommitOperationAdd, args.revision, args.publish,
            repo=args.repo, reviewed_readme=args.reviewed_readme_sha256, preflight_only=args.preflight_only)


if __name__ == "__main__":
    main()
