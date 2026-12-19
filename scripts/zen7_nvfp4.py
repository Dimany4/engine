#!/usr/bin/env python3
"""Build a Zen7 NVFP4 checkpoint from a base NVFP4 checkpoint and a BF16 Zen7 (or any dense-only fine-tune).

The base keeps every dense layer in BF16, so a fine-tune that never touched the routed experts needs no
quantization: the dense tensors that differ are copied over byte for byte, the calibrated NVFP4 experts and
the FP8 n-gram table stay as they are. Shards with no change are hardlinked to the base.

    python3 scripts/zen7_nvfp4.py --base ~/models/base-35b-a3b-nvfp4 \
        --source zenlm/zen7-35b-a3b --out ~/models/zen7-35b-a3b-nvfp4

    python3 scripts/zen7_nvfp4.py --base ~/models/zen7-35b-a3b-nvfp4 --repair-only \\
        --out ~/models/zen7-35b-a3b-nvfp4-clean
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# Files that carry the fine-tune's identity; the base's quantization config stays.
OVERLAY = [
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "README.md",
    "LICENSE",
    "zen7_loop_weights.safetensors",
    "zen7_bake_manifest.json",
]
EXPERTS = ".mlp.experts."
NGRAM = "ngram_embedding"
INDEX = "model.safetensors.index.json"


class Local:
    def __init__(self, root):
        self.root = root

    def path(self, name):
        return os.path.join(self.root, name)

    def has(self, name):
        return os.path.exists(self.path(name))

    def read(self, name, start=0, length=None):
        with open(self.path(name), "rb") as f:
            f.seek(start)
            return f.read() if length is None else f.read(length)


class Hub:
    def __init__(self, repo):
        self.url = f"https://huggingface.co/{repo}/resolve/main/"

    def request(self, name, headers):
        req = urllib.request.Request(self.url + name, headers={"User-Agent": "zen7-nvfp4", **headers})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def has(self, name):
        try:
            self.request(name, {"Range": "bytes=0-0"})
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def read(self, name, start=0, length=None):
        if length is None:
            return self.request(name, {})
        data = self.request(name, {"Range": f"bytes={start}-{start + length - 1}"})
        if len(data) != length:
            raise IOError(f"{name}: asked {length} bytes, got {len(data)}")
        return data


def open_checkpoint(spec):
    spec_path = os.path.expanduser(spec)
    return Local(spec_path) if os.path.isdir(spec_path) else Hub(spec)


def header(ckpt, shard):
    size = struct.unpack("<Q", ckpt.read(shard, 0, 8))[0]
    entries = json.loads(ckpt.read(shard, 8, size))
    entries.pop("__metadata__", None)
    return entries, 8 + size


def tensors(ckpt, names):
    """name -> (shard, dtype, shape, absolute offset, length) for the wanted names."""
    weight_map = json.loads(ckpt.read(INDEX))["weight_map"]
    missing = [n for n in names if n not in weight_map]
    if missing:
        raise SystemExit(f"{len(missing)} tensors absent from the source, first: {missing[:3]}")
    out, headers = {}, {}
    for name in names:
        shard = weight_map[name]
        if shard not in headers:
            headers[shard] = header(ckpt, shard)
        entries, data_start = headers[shard]
        e = entries[name]
        lo, hi = e["data_offsets"]
        out[name] = (shard, e["dtype"], e["shape"], data_start + lo, hi - lo)
    return out


LOOP = "zen7_loop_weights.safetensors"
LOOP_INDEX = LOOP + ".index.json"
CHUNK = 4 * 1024 * 1024


def layout(root, filename):
    """Validate physical ranges, including tensors absent from the index."""
    with (root / filename).open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError(f"{filename}: oversized header")
        entries = json.loads(f.read(size))
        metadata = entries.pop("__metadata__", None)
        start = 8 + size
        cursor = 0
        spans = {}
        for name, info in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
            lo, hi = info["data_offsets"]
            if lo != cursor or hi < lo:
                raise ValueError(f"{filename}: invalid offsets for {name}")
            spans[name] = (info, start + lo, hi - lo)
            cursor = hi
        if f.seek(0, os.SEEK_END) != start + cursor:
            raise ValueError(f"{filename}: payload size mismatch")
    return metadata, spans


def chunks(f, offset, length):
    f.seek(offset)
    while length:
        data = f.read(min(length, CHUNK))
        if not data:
            raise EOFError(f.name)
        yield data
        length -= len(data)


def repack(root, filename, metadata, spans, owners):
    """Replace the output link, never write through it to the original shard."""
    kept = {k: v for k, v in spans.items() if owners[k] == filename}
    header = {} if metadata is None else {"__metadata__": metadata}
    cursor = 0
    for name, (info, _, length) in kept.items():
        header[name] = dict(info, data_offsets=[cursor, cursor + length])
        cursor += length
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path = root / filename
    tmp = path.with_suffix(".repacking")
    with path.open("rb") as src, tmp.open("xb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for _, offset, length in kept.values():
            dst.writelines(chunks(src, offset, length))
    tmp.replace(path)


def finalize(root):
    index = json.loads((root / INDEX).read_bytes())
    owners = index["weight_map"]
    files = set(owners.values())
    if not files or any(Path(f).name != f or not f.endswith(".safetensors") or f == LOOP for f in files):
        raise ValueError("expected local base model shards and a separate loop sidecar")
    layouts = {f: layout(root, f) for f in sorted(files)}
    for name, filename in owners.items():
        if name not in layouts[filename][1]:
            raise ValueError(f"{name}: missing from indexed shard {filename}")

    removed = []
    dirty = set()
    total = 0
    for filename, (_, spans) in layouts.items():
        for name, (info, offset, length) in spans.items():
            owner = owners.get(name)
            if owner is None:
                raise ValueError(f"{filename}: unindexed tensor {name}")
            if owner == filename:
                total += length
                continue
            canonical, pos, count = layouts[owner][1][name]
            with (root / owner).open("rb") as a, (root / filename).open("rb") as b:
                if (length != count or info["dtype"] != canonical["dtype"]
                        or info["shape"] != canonical["shape"]
                        or any(x != y for x, y in zip(chunks(a, pos, count), chunks(b, offset, length)))):
                    raise ValueError(f"{name}: conflicting duplicate in {filename} and {owner}")
            dirty.add(filename)
            removed.append((filename, name))

    for filename in sorted(dirty):
        repack(root, filename, *layouts[filename], owners)
        _, spans = layout(root, filename)
        if set(spans) != {k for k, v in owners.items() if v == filename}:
            raise ValueError(f"{filename}: repacked shard disagrees with index")

    index.setdefault("metadata", {})["total_size"] = total
    (root / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    # Native loop tensors are loaded independently of the single-pass model.
    if (root / LOOP).exists():
        _, spans = layout(root, LOOP)
        if not spans or spans.keys() & owners.keys():
            raise ValueError("empty or overlapping Zen 7 loop sidecar")
        loop_index = {
            "metadata": {"total_size": sum(v[2] for v in spans.values())},
            "weight_map": {k: LOOP for k in spans},
        }
        (root / LOOP_INDEX).write_text(json.dumps(loop_index, indent=2) + "\n")
    return removed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="base NVFP4 checkpoint directory (ModelOpt layout)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--repair-only", action="store_true", help="normalize an existing NVFP4 release")
    mode.add_argument("--source", help="BF16 fine-tune: directory or Hugging Face repo id")
    ap.add_argument("--out", required=True, help="output directory, on the same filesystem as --base")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    base = Local(os.path.expanduser(args.base))
    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; choose a new directory")

    parent = Path(out).parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        build(args, base, staged)
        removed = finalize(staged)
        if base.has("SHA256SUMS"):
            with (staged / "SHA256SUMS").open("w") as sums:
                for path in sorted(staged.iterdir()):
                    if path.name != "SHA256SUMS":
                        with path.open("rb") as f:
                            h = hashlib.sha256()
                            for data in iter(lambda: f.read(CHUNK), b""):
                                h.update(data)
                            digest = h.hexdigest()
                        print(f"{digest}  {path.name}", file=sums)
        staged.rename(out)
    print(f"{out}: removed {len(removed)} redundant tensors: {removed}")


def build(args, base, out):
    weight_map = json.loads(base.read(INDEX))["weight_map"]
    expected = set(weight_map.values())
    actual = {n for n in os.listdir(base.root) if n.endswith(".safetensors") and n != LOOP}
    if actual != expected or any(Path(n).name != n for n in expected):
        raise ValueError(f"index/shard mismatch: {actual ^ expected}")
    os.makedirs(out)
    built = Local(out)
    for name in os.listdir(base.root):
        path = base.path(name)
        if name in expected or name in (LOOP_INDEX, "SHA256SUMS"):
            continue
        if os.path.isfile(path) and (args.repair_only or name != LOOP):
            shutil.copyfile(path, built.path(name))
    if args.repair_only:
        # Do not ship a digest that authenticates the previous shard layout.
        manifest = out / "zen7_nvfp4_manifest.json"
        if manifest.exists():
            record = json.loads(manifest.read_bytes())
            if "artifact_digest" in record:
                record["source_nvfp4_artifact_digest"] = record.pop("artifact_digest")
                manifest.write_text(json.dumps(record, indent=2) + "\n")
        for shard in expected:
            os.link(os.path.realpath(base.path(shard)), built.path(shard))
        return

    source = open_checkpoint(args.source)
    dense = [n for n in weight_map if EXPERTS not in n and NGRAM not in n]
    ours, theirs = tensors(base, dense), tensors(source, dense)
    for name in dense:
        if ours[name][1:3] != theirs[name][1:3]:
            raise SystemExit(f"{name}: base is {ours[name][1:3]}, source is {theirs[name][1:3]}")

    def differs(name):
        _, _, _, offset, length = theirs[name]
        data = source.read(theirs[name][0], offset, length)
        mine = base.read(ours[name][0], ours[name][3], ours[name][4])
        return (name, data) if data != mine else None

    changed = {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for i, hit in enumerate(pool.map(differs, dense), 1):
            if hit:
                changed[hit[0]] = hit[1]
            if i % 200 == 0:
                print(f"compared {i}/{len(dense)}, {len(changed)} differ", file=sys.stderr)
    if not changed:
        raise SystemExit("the source matches the base: nothing to build")

    rewritten = {ours[n][0] for n in changed}
    for shard in sorted(set(weight_map.values())):
        src, dst = base.path(shard), os.path.join(out, shard)
        if shard in rewritten:
            shutil.copyfile(src, dst)  # a real copy: writing through a hardlink would corrupt the base
        else:
            os.link(os.path.realpath(src), dst)
    for name, data in changed.items():
        shard, _, _, offset, length = ours[name]
        assert len(data) == length
        with open(os.path.join(out, shard), "r+b") as f:
            f.seek(offset)
            f.write(data)

    for name, data in changed.items():
        shard, _, _, offset, length = ours[name]
        if built.read(shard, offset, length) != data:
            raise SystemExit(f"{name}: written bytes differ from the source")

    for name in OVERLAY:
        if source.has(name):
            with open(built.path(name), "wb") as f:
                f.write(source.read(name))

    record = {"base": args.base, "source": args.source, "changed": sorted(changed)}
    with open(built.path("zen7_nvfp4_manifest.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(f"{len(changed)} dense tensors swapped, {len(rewritten)} shards rewritten")


if __name__ == "__main__":
    main()
