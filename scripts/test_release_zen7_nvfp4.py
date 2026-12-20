import contextlib
import hashlib
import shutil
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from release_zen7_nvfp4 import release, sha256, SUMS, REPOS
from test_zen7_nvfp4 import FIRST, SCALE, SIXTH, write, z


class ReleaseTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "snapshots" / "base"
        self.base.mkdir(parents=True)
        write(self.base / FIRST, {SCALE: b"ab"})
        write(self.base / SIXTH, {SCALE: b"ab", "dense": b"xyz"})
        write(self.base / z.LOOP, {"loop": b"abc"})
        (self.base / z.INDEX).write_text(json.dumps({"weight_map": {SCALE: FIRST, "dense": SIXTH}}))
        self.api = Mock()
        self.head = self.info(self.base, "a")
        self.api.model_info.return_value = self.head
        self.download = Mock(return_value=self.base)

    def info(self, root, letter):
        siblings = []
        for p in root.iterdir():
            raw = p.read_bytes()
            blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
            lfs = SimpleNamespace(size=len(raw), sha256=sha256(p)) if p.suffix == ".safetensors" else None
            siblings.append(SimpleNamespace(rfilename=p.name, size=len(raw), lfs=lfs, blob_id=blob))
        return SimpleNamespace(sha=letter * 40, siblings=siblings)

    def mock_publication(self, alter=False):
        def commit(**kwargs):
            target = self.base.parent / "after"
            shutil.copytree(self.base, target)
            for op in kwargs["operations"]:
                shutil.copyfile(op["path_or_fileobj"], target / op["path_in_repo"])
            if alter:
                (target / z.LOOP_INDEX).write_text("{}")
            self.api.model_info.return_value = self.info(target, "b")
            self.download.return_value = target
            return SimpleNamespace(oid="b" * 40, commit_url="mock")
        self.api.create_commit.side_effect = commit

    def checksums(self):
        text = "".join(f"{sha256(p)}  {p.name}\n" for p in self.base.iterdir() if p.name != SUMS)
        (self.base / SUMS).write_text(text)
        self.refresh()

    def refresh(self):
        self.head = self.info(self.base, "a")
        self.api.model_info.return_value = self.head

    def run_release(self, publish=False, **options):
        def reader(path, framework):
            p = Path(path)
            return contextlib.nullcontext(z.layout(p.parent, p.name)[1])

        release(self.api, self.download, reader, dict, "a" * 16, publish, **options)

    def test_dry_run_and_pinned_commit(self):
        original = (self.base / SIXTH).read_bytes()
        self.run_release()
        self.api.create_commit.assert_not_called()
        self.mock_publication()
        self.run_release(True)
        call = self.api.create_commit.call_args.kwargs
        self.assertEqual(call["parent_commit"], self.head.sha)
        self.assertEqual([o["path_in_repo"] for o in call["operations"]], [SIXTH, z.INDEX, z.LOOP_INDEX])
        self.assertEqual(original, (self.base / SIXTH).read_bytes())

    def test_stale_head(self):
        self.head.sha = "c" * 40
        with self.assertRaisesRegex(ValueError, "main changed"):
            self.run_release(True)
        self.download.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_conflict(self):
        write(self.base / FIRST, {SCALE: b"xy"})
        self.refresh()
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.run_release(True)
        self.api.create_commit.assert_not_called()

    def test_verified_manifest_in_same_commit(self):
        self.checksums()
        before = (self.base / SUMS).read_bytes()
        self.mock_publication()
        self.run_release(True)
        changes = self.api.create_commit.call_args.kwargs["operations"]
        self.assertEqual([o["path_in_repo"] for o in changes], [SIXTH, z.INDEX, z.LOOP_INDEX, SUMS])
        after = self.base.parent / "after"
        self.assertEqual((self.base / SUMS).read_bytes(), before)
        rows = (after / SUMS).read_text().splitlines()
        self.assertEqual(sorted(rows), sorted(f"{sha256(p)}  {p.name}" for p in after.iterdir() if p.name != SUMS))

    def test_stale_manifest_blocks_before_shard_download(self):
        self.checksums()
        write(self.base / FIRST, {SCALE: b"xy"})
        self.refresh()
        with self.assertRaisesRegex(ValueError, "Stale weight checksums"):
            self.run_release(True, repo=REPOS[1], reviewed_readme=sha256(self.base / FIRST))
        self.assertEqual(self.download.call_count, 1)
        self.assertEqual(self.download.call_args.kwargs["allow_patterns"], [SUMS])
        self.api.create_commit.assert_not_called()

    def test_bad_checksum_list(self):
        self.checksums()
        path = self.base / SUMS
        rows = path.read_text().splitlines(keepends=True)
        for bad in [rows + rows, rows[1:], rows + ["a" * 64 + "  ../escape\n"]]:
            path.write_text("".join(bad))
            self.refresh()
            with self.assertRaises(ValueError):
                self.run_release(True)
        self.api.create_commit.assert_not_called()

    def test_preflight_with_reviewed_readme_only(self):
        card = self.base / "README.md"
        card.write_text("earlier")
        self.checksums()
        card.write_text("updated")
        self.refresh()
        with self.assertRaisesRegex(ValueError, "Checksum mismatch for README"):
            self.run_release(preflight_only=True)
        self.run_release(preflight_only=True, reviewed_readme=sha256(card))
        self.assertFalse(any(FIRST in c.kwargs["allow_patterns"] for c in self.download.call_args_list))
        self.api.create_commit.assert_not_called()

    def test_corrupt_cached_shard(self):
        write(self.base / FIRST, {SCALE: b"xy"})
        with self.assertRaisesRegex(ValueError, "Hub LFS disagreement"):
            self.run_release(True)
        self.api.create_commit.assert_not_called()

    def test_remote_readback_mismatch(self):
        self.mock_publication(alter=True)
        with self.assertRaisesRegex(RuntimeError, "Published digest mismatch"):
            self.run_release(True)
