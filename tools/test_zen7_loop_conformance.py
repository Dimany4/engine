#!/usr/bin/env python3
"""Unit tests for tools/zen7_loop_conformance.py (stdlib only)."""
import json
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zen7_loop_conformance as harness


def make_fake_post(accepted_max):
    """Return a fake `post(base, body)` enforcing `passes` in `1..=accepted_max`."""

    def fake_post(base, body, timeout=3600):
        passes = body.get("passes", 1)
        if passes != "auto" and (not isinstance(passes, int) or not (1 <= passes <= accepted_max)):
            return 400, {"error": f"passes={passes} outside 1..={accepted_max}"}

        prompt = body["messages"][0]["content"]
        tools = body.get("tools")
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", False)
        if tools:
            city = next(c for c in ("Paris", "Tokyo", "Austin") if c in prompt)
            choice = {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": json.dumps({"city": city, "unit": "c"})},
                        }
                    ],
                },
            }
        elif thinking:
            choice = {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "12 * 10 = 120, 12 * 3 = 36, sum = 156.",
                    "content": "156",
                },
            }
        else:
            lp = -0.1 if passes == 1 else -0.5
            choice = {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": f"ok-{passes}"},
                "logprobs": {"content": [{"token": f"tok{passes}", "logprob": lp}]},
            }

        return 200, {"choices": [choice], "usage": {"prompt_tokens": 8, "completion_tokens": 4}}

    return fake_post


class TestPassBoundsConformance(unittest.TestCase):
    def test_server_reserving_three_passes_must_reject_four(self):
        probed = []

        def strict_server(n):
            probed.append(n)
            if n == "auto":
                return 200
            return 200 if 1 <= n <= 3 else 400

        rep = harness.Report()
        harness.check_pass_bounds(rep, strict_server, server_max=3, engine_max=9)
        self.assertFalse(rep.failed(), rep.rows)
        self.assertIn(4, probed)
        self.assertIn(10, probed)
        self.assertIn("auto", probed)

    def test_server_accepting_four_when_configured_for_three_fails_conformance(self):
        # Buggy server enforces only the engine global ceiling (9) instead of its configured cap (3).
        def leaky_server(n):
            if n == "auto":
                return 200
            return 200 if 1 <= n <= 9 else 400

        rep = harness.Report()
        harness.check_pass_bounds(rep, leaky_server, server_max=3, engine_max=9)
        self.assertTrue(rep.failed())
        by_name = {r["check"]: r for r in rep.rows}
        self.assertFalse(by_name["passes=4 is refused"]["ok"])
        self.assertIn("HTTP 200", by_name["passes=4 is refused"]["detail"])
        self.assertTrue(by_name["passes=10 is refused"]["ok"])

    def test_server_at_global_ceiling_nine_accepts_nine_and_rejects_ten(self):
        probed = []

        def nine_pass_server(n):
            probed.append(n)
            if n == "auto":
                return 200
            return 200 if 1 <= n <= 9 else 400

        rep = harness.Report()
        harness.check_pass_bounds(rep, nine_pass_server, server_max=9, engine_max=9)
        self.assertFalse(rep.failed(), rep.rows)
        self.assertEqual(probed, [10, 9, "auto"])

    def test_server_with_intermediate_cap_five_rejects_six_and_ten(self):
        def five_pass_server(n):
            if n == "auto":
                return 200
            return 200 if 1 <= n <= 5 else 400

        rep = harness.Report()
        harness.check_pass_bounds(rep, five_pass_server, server_max=5, engine_max=9)
        self.assertFalse(rep.failed(), rep.rows)
        names = [r["check"] for r in rep.rows]
        self.assertIn("passes=6 is refused", names)
        self.assertIn("passes=10 is refused", names)
        self.assertIn("passes=5 (untrained extrapolation) is accepted", names)

    def test_resolve_server_max_validation(self):
        self.assertEqual(harness.resolve_server_max(3, None), 3)
        self.assertEqual(harness.resolve_server_max(3, 9), 9)
        with self.assertRaises(ValueError):
            harness.resolve_server_max(3, 0)
        with self.assertRaises(ValueError):
            harness.resolve_server_max(3, 10)
        with self.assertRaises(ValueError):
            harness.resolve_server_max(4, 3)

    def test_end_to_end_check_enforces_server_max_three_over_engine_ceiling_nine(self):
        args = types.SimpleNamespace(base="http://mock", model="zen7", passes=3, cap=3)
        with mock.patch.object(harness, "post", side_effect=make_fake_post(accepted_max=3)):
            rep, _ = harness.check(args)
        self.assertFalse(rep.failed(), rep.rows)

        with mock.patch.object(harness, "post", side_effect=make_fake_post(accepted_max=9)):
            rep, _ = harness.check(args)
        self.assertTrue(rep.failed())
        failed = [r["check"] for r in rep.rows if not r["ok"]]
        self.assertEqual(failed, ["passes=4 is refused"])


if __name__ == "__main__":
    unittest.main()
