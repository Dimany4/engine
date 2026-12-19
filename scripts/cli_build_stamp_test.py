"""Exercise the actual CLI build script offline in a minimal Cargo checkout."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD_RS = Path(__file__).resolve().parents[1] / "hanzo-cli" / "build.rs"


class Provenance(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("GIT_", "HANZO_ENGINE_", "CARGO_FEATURE_"))}
        self.env.update(CARGO_TARGET_DIR=str(self.root / "target"),
                        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        self.repo = self.root / "work"
        self.repo.mkdir()
        self.cmd("git", "init", "-q")
        subdir = self.repo / "cli"
        subdir.mkdir()
        shutil.copy(BUILD_RS, subdir)
        (subdir / "Cargo.toml").write_text(
            '[package]\nname="provenance"\nversion="1.0.0"\nedition="2021"\n'
            '[[bin]]\nname="provenance"\npath="main.rs"\n')
        (subdir / "main.rs").write_text(
            'fn main() { println!("{} {}", env!("HANZO_ENGINE_VERSION"), '
            'env!("HANZO_ENGINE_COMMIT")); }\n')
        self.cmd("git", "add", "cli")
        self.commit()

    def cmd(self, *args):
        return subprocess.check_output(args, cwd=self.repo, text=True, env=self.env).strip()

    def commit(self):
        self.cmd("git", "-c", "user.name=Test", "-c", "user.email=local@example.invalid",
                 "commit", "-q", "--allow-empty", "-m", "advance")

    def version(self, expected="1.0.0"):
        self.assertEqual(self.cmd("cargo", "run", "--offline", "--quiet", "--manifest-path",
                                  "cli/Cargo.toml"),
                         expected + " " + self.cmd("git", "rev-parse", "--short=12", "HEAD"))

    def test_advance_without_touching_sources(self):
        self.version()
        self.commit()
        self.version()

    def test_linked_worktree(self):
        sibling = self.root / "linked"
        self.cmd("git", "worktree", "add", "-q", "-b", "test/linked", str(sibling))
        self.repo = sibling
        self.version()
        self.commit()
        self.version()
        self.cmd("git", "tag", "v1.2.0")
        self.version("1.2.0")
        self.cmd("git", "pack-refs", "--all")
        self.version("1.2.0")
        self.commit()
        self.version("1.2.0")
        self.cmd("git", "checkout", "-q", "--detach", "HEAD~1")
        self.version("1.2.0")


if __name__ == "__main__":
    unittest.main()
