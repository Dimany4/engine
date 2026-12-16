#!/usr/bin/env python3
"""bench_serve.py's folding and gating, with no engine."""
import json
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_serve as bs  # noqa: E402


def req(decode, ttft=0.5, prefill=800.0):
    return {"decode_tps": decode, "ttft_s": ttft, "prefill_tps": prefill}


class Summarize(unittest.TestCase):
    def test_single_stream_uses_its_own_rate_as_aggregate(self):
        s = bs.summarize([([req(40.0)], None), ([req(44.0)], None)])
        self.assertEqual(s["decode_tok_s"], {"value": 42.0, "lo": 40.0, "hi": 44.0, "n": 2})
        self.assertEqual(s["aggregate_tok_s"]["value"], 42.0)

    def test_concurrent_takes_median_per_stream_and_the_batch_aggregate(self):
        ok = [req(10.0), req(12.0), req(30.0)]
        s = bs.summarize([(ok, {"decode_tps": 50.0})])
        self.assertEqual(s["decode_tok_s"]["value"], 12.0)
        self.assertEqual(s["aggregate_tok_s"], {"value": 50.0, "lo": 50.0, "hi": 50.0, "n": 1})

    def test_failed_repetition_is_skipped_not_zeroed(self):
        s = bs.summarize([([], None), ([req(20.0)], None)])
        self.assertEqual(s["decode_tok_s"]["n"], 1)


class Measures(unittest.TestCase):
    def test_record_names_level_quiet_and_gpu_time(self):
        levels = {1: bs.summarize([([req(40.0)], None)])}
        pre = {"gpu_busy_pct": 3.0, "load1": 1.5, "mem_avail_gb": None, "gpu_mem_used_gb": 20.0}
        m = bs.measures_of(levels, pre, 12.5)
        names = {(x["category"], x["metric"]) for x in m}
        self.assertIn(("serve", "decode_tok_s.c1"), names)
        self.assertIn(("quiet", "gpu_busy_pct"), names)
        self.assertNotIn(("quiet", "mem_avail_gb"), names)
        self.assertIn(("run", "gpu_time_sec"), names)
        json.dumps(m)


class Quiet(unittest.TestCase):
    args = types.SimpleNamespace(quiet_gpu_pct=10.0, quiet_load1=8.0, quiet_mem_gb=8.0)

    def test_busy_gpu_is_named(self):
        r = {"gpu_busy_pct": 55.0, "load1": 1.0, "mem_avail_gb": 50.0}
        self.assertIn("gpu busy", bs.quiet(r, self.args))

    def test_unknown_readings_do_not_block(self):
        r = {"gpu_busy_pct": None, "load1": None, "mem_avail_gb": None}
        self.assertIsNone(bs.quiet(r, self.args))

    def test_quiet_box_passes(self):
        r = {"gpu_busy_pct": 2.0, "load1": 0.4, "mem_avail_gb": 90.0}
        self.assertIsNone(bs.quiet(r, self.args))


class Experiments(unittest.TestCase):
    def test_one_experiment_per_level_with_the_serve_tag(self):
        args = types.SimpleNamespace(format="q4_k_m", backend="rocm", url="http://x", gen=256,
                                     size=40, reps=3)
        levels = {1: bs.summarize([([req(40.0)], None)]), 4: bs.summarize([([req(9.0)] * 4, {"decode_tps": 34.0})])}
        exps = bs.experiments(args, levels, {"load1": 1.0}, 30.0, "zen7")
        self.assertEqual([e["task"] for e in exps], ["serve-c1", "serve-c4"])
        self.assertTrue(all(e["kind"] == "benchmark" and "serve" in e["tags"] for e in exps))
        self.assertEqual(exps[1]["meta"]["aggregate_tok_s"], 34.0)
        self.assertTrue(exps[0]["id"].startswith("benchmark:zen7/"))


if __name__ == "__main__":
    unittest.main()
