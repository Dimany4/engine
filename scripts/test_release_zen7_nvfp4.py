import contextlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from release_zen7_nvfp4 import release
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
        self.head = SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename=p.name)
                                                         for p in self.base.iterdir()])
        self.api.model_info.return_value = self.head
        self.download = Mock(return_value=self.base)

    def run_release(self, publish=False):
        def reader(path, framework):
            p = Path(path)
            return contextlib.nullcontext(z.layout(p.parent, p.name)[1])

        release(self.api, self.download, reader, dict, "a" * 16, publish)

    def test_dry_run_and_pinned_commit(self):
        original = (self.base / SIXTH).read_bytes()
        self.run_release()
        self.api.create_commit.assert_not_called()
        self.api.create_commit.return_value = SimpleNamespace(oid="b" * 40, commit_url="mock")
        self.api.model_info.side_effect = [self.head, SimpleNamespace(sha="b" * 40)]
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
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.run_release(True)
        self.api.create_commit.assert_not_called()
