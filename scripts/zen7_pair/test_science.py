import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import science


class Science(unittest.TestCase):
    def test_consensus(self):
        self.assertEqual(science.consensus(list("AAABBCCD")), "A")
        self.assertIsNone(science.consensus(list("AAAABBBB")))
        self.assertIsNone(science.consensus([None] * 8))

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp)/"in", Path(tmp)/"out"
            data.write_text(json.dumps({"items": [
                {"id": j, "question": f"private-{j}", "answer": "A"} for j in range(198)]}))
            args = ["science", str(data), str(out), "--samples", "8", "--diamond",
                    "--precision", "nvfp4", "--binary-sha256", "a"*64,
                    "--weights-sha256", "b"*64, "--passes", "6"]
            with patch.object(sys, "argv", args), patch.object(
                    science, "ask", return_value=("A", 2, "stop")) as ask:
                science.main()
                self.assertEqual(ask.call_count, 198*8)
                self.assertEqual({x.args[2] for x in ask.call_args_list}, set(range(1234,1242)))
            self.assertNotIn("private-", out.read_text())
            result = json.loads(out.read_text().splitlines()[-1])
            self.assertEqual(result["tokens"], 3168)
            self.assertEqual(result["correct"], 198)

    def test_failed_run_is_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp)/"in", Path(tmp)/"out"
            data.write_text('{"items":[{"id":1,"question":"test","answer":"B"}]}')
            with patch.object(sys, "argv", ["science", str(data), str(out)]), patch.object(
                    science, "ask", side_effect=RuntimeError("HTTP 500")), self.assertRaises(SystemExit):
                science.main()
            self.assertNotIn("correct", out.read_text())
