"""Run with python3 -m unittest discover -s scripts -p test_zen7_nvfp4.py."""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import zen7_nvfp4 as z

FIRST = "model-00001-of-00011.safetensors"
SIXTH = "model-00006-of-00011.safetensors"
SCALE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"


def write(path, tensors):
    entries = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    for name, value in tensors.items():
        entries[name] = {"shape": [len(value)], "dtype": "U8",
                         "data_offsets": [len(data), len(data) + len(value)]}
        data.extend(value)
    header = json.dumps(entries).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


class TestRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "base"
        self.base.mkdir()
        self.out = self.base.parent / "out"
        write(self.base / FIRST, {SCALE: b"ab"})
        write(self.base / SIXTH, {"a": b"A", SCALE: b"ab", "b": b"BCD"})
        write(self.base / z.LOOP, {"loop": b"loop"})
        (self.base / z.INDEX).write_text(json.dumps({
            "weight_map": {SCALE: FIRST, "a": SIXTH, "b": SIXTH},
            "metadata": {"total_size": 8, "format": "test"},
        }))
        (self.base / "SHA256SUMS").write_text("stale")

    def build(self, *args):
        before = {p: p.read_bytes() for p in self.base.iterdir()}
        result = subprocess.run([sys.executable, z.__file__, "--base", self.base,
                                 "--out", self.out, *args], text=True, capture_output=True)
        self.assertEqual(before, {p: p.read_bytes() for p in self.base.iterdir()})
        if result.returncode:
            self.assertFalse(self.out.exists())
        return result

    def test_repair(self):
        result = self.build("--repair-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.out / FIRST).read_bytes(), (self.base / FIRST).read_bytes())
        metadata, entries = z.layout(self.out, SIXTH)
        self.assertEqual(metadata, {"format": "pt"})
        self.assertEqual(list(entries), ["a", "b"])
        self.assertEqual(entries["b"][0]["data_offsets"], [1, 4])
        self.assertTrue((self.out / SIXTH).read_bytes().endswith(b"ABCD"))
        index = json.loads((self.out / z.INDEX).read_text())
        self.assertEqual(index["metadata"], {"format": "test", "total_size": 6})
        self.assertEqual(index["weight_map"], {SCALE: FIRST, "a": SIXTH, "b": SIXTH})
        loop = json.loads((self.out / z.LOOP_INDEX).read_text())
        self.assertEqual(loop["weight_map"], {"loop": z.LOOP})
        self.assertEqual(loop["metadata"]["total_size"], 4)
        for line in (self.out / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ")
            self.assertEqual(digest, hashlib.sha256((self.out / name).read_bytes()).hexdigest())
        self.assertEqual(z.finalize(self.out), [])

    def test_dense_overlay(self):
        source = self.base.parent / "source"
        source.mkdir()
        (source / z.INDEX).write_bytes((self.base / z.INDEX).read_bytes())
        write(source / SIXTH, {"a": b"A", "b": b"XYZ"})
        write(source / z.LOOP, {"new_loop": b"changed"})
        result = self.build("--source", source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.out / SIXTH).read_bytes().endswith(b"AXYZ"))
        self.assertEqual(json.loads((self.out / z.LOOP_INDEX).read_text())["weight_map"],
                         {"new_loop": z.LOOP})

    def test_conflict(self):
        write(self.base / FIRST, {SCALE: b"ac"})
        self.assertIn("conflicting duplicate", self.build("--repair-only").stderr)

    def test_missing_owner(self):
        write(self.base / FIRST, {})
        self.assertIn("missing from indexed shard", self.build("--repair-only").stderr)

    def test_unindexed(self):
        write(self.base / FIRST, {SCALE: b"ab", "unexpected": b"!"})
        self.assertIn("unindexed tensor", self.build("--repair-only").stderr)

    def test_truncated(self):
        shard = self.base / SIXTH
        shard.write_bytes(shard.read_bytes()[:-1])
        self.assertIn("payload size mismatch", self.build("--repair-only").stderr)
