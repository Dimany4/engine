#!/usr/bin/env python3
"""Build a Zen7 NVFP4 checkpoint from a base NVFP4 checkpoint and a BF16 Zen7 (or any dense-only fine-tune).

The base keeps every dense layer in BF16, so a fine-tune that never touched the routed experts needs no
quantization: the dense tensors that differ are copied over byte for byte, the calibrated NVFP4 experts and
the FP8 n-gram table stay as they are. Shards with no change are hardlinked to the base.

    python3 scripts/zen7_nvfp4.py --base ~/models/base-35b-a3b-nvfp4 \
        --source zenlm/zen7-35b-a3b --out ~/models/zen7-35b-a3b-nvfp4
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import sys
import urllib.error
import urllib.request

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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="base NVFP4 checkpoint directory (ModelOpt layout)")
    ap.add_argument("--source", required=True, help="BF16 fine-tune: directory or Hugging Face repo id")
    ap.add_argument("--out", required=True, help="output directory, on the same filesystem as --base")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    base = Local(os.path.expanduser(args.base))
    source = open_checkpoint(args.source)
    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; choose a new directory")

    weight_map = json.loads(base.read(INDEX))["weight_map"]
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

    os.makedirs(out)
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

    built = Local(out)
    for name, data in changed.items():
        shard, _, _, offset, length = ours[name]
        if built.read(shard, offset, length) != data:
            raise SystemExit(f"{name}: written bytes differ from the source")

    for name in os.listdir(base.root):
        path = base.path(name)
        if os.path.isfile(path) and not name.endswith(".safetensors"):
            shutil.copyfile(path, built.path(name))
    for name in OVERLAY:
        if source.has(name):
            with open(built.path(name), "wb") as f:
                f.write(source.read(name))

    record = {"base": args.base, "source": args.source, "changed": sorted(changed)}
    with open(built.path("zen7_nvfp4_manifest.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(f"{out}: {len(changed)} dense tensors swapped, {len(rewritten)} shards rewritten")


if __name__ == "__main__":
    main()
