#!/usr/bin/env python3
"""Managed round regressions. All external commands are stubbed."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_zen7_harness as harness


class ManagedTurn(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(temp.name)
        self.src = "    let tile = 128;"
        (self.root / "kernel.rs").write_text("fn run() {\n" + self.src + "\n}\n")
        campaign = {"campaign": "inference", "objectives": [
            {"id": "protected", "protected": True}, {"id": "latency", "study": "tiling"}]}
        (self.root / "zen7_harness_campaign.json").write_text(json.dumps(campaign))
        self.env = {"ZEN7_WORKTREE": str(self.root), "ZEN7_CLOUD_SESSION_ID": "session",
                    "LEDGER_DIR": str(self.root)}
        self.calls, self.control, self.sync = [], [], []
        self.agent = {"path": "kernel.rs", "source_line": self.src.strip(),
                      "hypothesis": "Smaller tiles reduce memory pressure", "result": "observed"}
        self.error = (0, "")
        self.update_error = 0
        self.branch = "feature"
        self.paths = b""
        self.diff = b""
        self.job = {"id": "child-1", "status": "ACTIVITY_TASK_STATE_SCHEDULED"}

    def command(self, cmd, **kwargs):
        self.assertEqual(cmd[:2], ["timeout", "--kill-after=5s"])
        args = cmd[3:]
        self.calls.append(args)
        out, rc, err = "", 0, ""
        if args[0] == "git":
            if args[1] == "branch":
                out = self.branch
            if args[1] == "rev-parse":
                out = "a" * 40
            if args[1:3] == ["diff", "--binary"]:
                out = self.diff
            if args[1:3] == ["diff", "--name-only"]:
                out = self.paths
        elif args[:2] == ["hanzo", "dev"]:
            self.assertEqual(cmd[2], "420s")
            self.assertNotIn("ZEN7_VERIFY_COMMAND", kwargs["env"])
            self.assertNotIn("--no-sandbox", args)
            if self.env.get("ZEN7_SOURCE"):
                self.assertIn("--no-tools", args)
                self.assertIn("--no-mcp", args)
                self.assertIn(self.src, args[-1])
            else:
                self.assertNotIn("--no-tools", args)
            self.assertIn("latency", args[-1])
            rc, err = self.error
            out = json.dumps(self.agent, indent=2) + "\nhanzo --resume session"
        elif args[:2] == ["hanzo", "agent"]:
            if args[3] == "control":
                offset = int(args[args.index("--after") + 1])
                batch = self.control[offset:offset + 200]
                out = json.dumps({"commands": batch, "cursor": offset + len(batch)})
            elif args[3] == "update":
                rc = self.update_error
        elif args[:2] == ["hanzo-research", "dispatch"]:
            out = json.dumps(self.job)
        elif args[:2] == ["hanzo-research", "sync"]:
            out = json.dumps(self.sync)
        else:
            self.assertEqual(args[:3], ["hanzo-research", "controller", "validate"])
        return subprocess.CompletedProcess(cmd, rc, out if isinstance(out, bytes) else out.encode(), err.encode())

    def invoke(self, code):
        self.calls.clear()
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=True), patch.object(subprocess, "run", self.command), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            actual = harness.main()
        self.assertEqual(actual, code, stderr.getvalue())
        self.jobs = [a for a in self.calls if a[:2] == ["hanzo-research", "dispatch"]]
        if code:
            self.assertEqual(stdout.getvalue(), "")
            self.assertFalse(any("done" in a for a in self.calls))
            return json.loads(stderr.getvalue())["error"]
        marker, record = stdout.getvalue().splitlines()
        self.assertTrue(marker.startswith("HANZO_RESULT:"))
        self.assertLessEqual(len(marker.encode()), 4096)
        self.assertEqual(json.loads(marker.split(":", 1)[1])["verification"], json.loads(record)["verification"])
        return json.loads(record)

    def test_source_only_inspection_has_no_tools_or_verification(self):
        self.env["ZEN7_SOURCE"] = "kernel.rs"
        self.assertEqual(self.invoke(0)["line"], 2)
        self.env["ZEN7_VERIFY_COMMAND"] = "check-tiles"
        self.invoke(1)
        self.assertFalse(any("dev" in a for a in self.calls))
        self.assertEqual(self.jobs, [])

    def test_research_is_not_a_verification(self):
        result = self.invoke(0)
        self.assertEqual((result["line"], result["verification"]), (2, "not_run"))
        self.assertEqual(self.jobs, [])

    def test_learning_keeps_a_fresh_checkout_clean(self):
        self.invoke(0)
        self.assertIn("--no-learn", next(a for a in self.calls if a[:2] == ["hanzo", "dev"]))
        (self.root / ".hanzo").mkdir()
        for name in (".gitignore", "project.toml"):
            (self.root / ".hanzo" / name).touch()
        self.invoke(0)
        self.assertIn("--learn", next(a for a in self.calls if a[:2] == ["hanzo", "dev"]))
        self.env["ZEN7_SOURCE"] = "kernel.rs"
        self.invoke(0)
        self.assertIn("--no-learn", next(a for a in self.calls if a[:2] == ["hanzo", "dev"]))

    def test_only_a_resume_command_may_follow_the_observation(self):
        output = json.dumps(self.agent, indent=2)
        self.assertEqual(harness.final_observation(output + "\nhanzo --resume s-12"), self.agent)
        self.assertEqual(harness.final_observation(output), self.agent)
        for tail in ("\nError: failed", "\nhanzo --resume s-12 extra", "\n{}", "\n{"):
            with self.subTest(tail=tail), self.assertRaises(harness.Failure):
                harness.final_observation(output + tail)

    def test_verification_is_queued_once_without_waiting_or_executing_model_text(self):
        self.env["ZEN7_VERIFY_COMMAND"] = "check-tiles"
        self.agent.update(result="ready", hypothesis="untrusted model string")
        self.diff = b"@@ -1 +1 @@\n-before\n+after\n \n"
        result = self.invoke(0)
        self.assertEqual((result["verification"], result["job_id"]), ("queued", "child-1"))
        job, = self.jobs
        self.assertNotIn("--wait", job)
        payload = json.loads(job[-1])
        self.assertEqual(payload["sandbox"], "workspace")
        self.assertTrue(payload["command"].endswith("\ncheck-tiles"))
        self.assertIn(hashlib.sha256(self.diff).hexdigest(), payload["command"])
        self.assertNotIn(self.agent["hypothesis"], payload["command"])
        self.assertIn("paused", self.calls[-1])

    def test_reporting_failure_retains_accepted_child(self):
        self.env["ZEN7_VERIFY_COMMAND"] = "check-tiles"
        self.agent.update(result="ready")
        self.update_error = 1
        record = self.invoke(0)
        self.assertEqual(record["job_id"], "child-1")
        self.assertEqual(record["warning"], "session update failed")
        self.assertEqual(len(self.jobs), 1)

    def test_errors_are_terminal_without_retry_or_change_of_provider(self):
        for rc, diagnostic, reason in [(1, "active credit pool restrictions", "404"),
                                       (1, "step budget ceiling exceeded (33 > max_steps 32)", "step budget"),
                                       (124, "", "timed out")]:
            with self.subTest(diagnostic=diagnostic):
                self.error = (rc, diagnostic)
                self.assertIn(reason, self.invoke(rc))
                self.assertEqual(sum(a[:2] == ["hanzo", "dev"] for a in self.calls), 1)
                self.assertEqual(self.jobs, [])

    def test_stop_and_wrong_branch_prevent_inference(self):
        self.control = [{"command": "stop"}]
        self.invoke(130)
        self.assertFalse(any("dev" in a for a in self.calls))
        self.control, self.branch = [], "main"
        self.invoke(1)
        self.assertFalse(any("dev" in a for a in self.calls))

    def test_steering_after_the_first_page_reaches_the_worker(self):
        self.control = [{"command": "message"}] * 199 + [{"command": "pause"}, {"command": "resume"}]
        self.invoke(0)
        self.control.append({"command": "stop"})
        self.invoke(130)
        self.assertFalse(any("dev" in a for a in self.calls))

    def test_missing_or_untrusted_evidence_never_queues(self):
        self.env["ZEN7_VERIFY_COMMAND"] = "check-tiles"
        for change in ({"path": "../kernel.rs"}, {"source_line": "not in source"}, {"result": "blocked"}):
            with self.subTest(change=change), patch.dict(self.agent, dict({"result": "ready"}, **change)):
                self.invoke(1)
                self.assertEqual(self.jobs, [])

    def test_dirty_source_and_partial_sync_fail_closed(self):
        self.paths = b"a\0b\0"
        self.assertIn("one tracked path", self.invoke(1))
        self.paths = b""
        self.diff = b"unexpected edit"
        self.invoke(1)
        self.diff = b""
        self.sync = [{"status": "partial_sync", "readback_verified": False}]
        self.assertIn("sync", self.invoke(1))

    def test_terminal_dispatch_failure_cannot_be_reported_as_queued(self):
        self.env["ZEN7_VERIFY_COMMAND"] = "check-tiles"
        self.agent.update(result="ready")
        self.job["status"] = "ACTIVITY_TASK_STATE_FAILED"
        self.assertIn("dispatch", self.invoke(1))


if __name__ == "__main__":
    unittest.main()
