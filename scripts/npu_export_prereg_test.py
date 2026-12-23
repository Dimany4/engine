#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Stdlib tests for the bounty #48 host harness and device orchestrator."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


prereg = load_module("npu_export_prereg", SCRIPTS / "npu_export_prereg.py")
ios_bench = load_module("iphone_npu_bench", SCRIPTS / "iphone_npu_bench.py")


class NpuExportPreregTest(unittest.TestCase):
    def test_harness_cli_writes_docs_and_matches_committed_measured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS / "npu_export_prereg.py"), "--write-docs", "--out-dir", tmp],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            raw = json.loads((Path(tmp) / "raw_results.json").read_text(encoding="utf-8"))
            scorecard = (Path(tmp) / "scorecard.md").read_text(encoding="utf-8")
        self.assertEqual(raw["bounty"], 48)
        self.assertEqual(raw["decision"], "NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE")
        self.assertEqual(raw["measured"]["unlisted_fallback_total"], 0)
        self.assertEqual(raw["measured"]["partition_oracle_agreement"], 1.0)
        self.assertEqual(raw["measured"]["partition_nonpositive_emitted"], 0)
        self.assertEqual(raw["measured"]["ternary_probe_accuracy"], 1.0)
        self.assertEqual(raw["gates"]["G4_end_to_end_device"]["status"], "NOT_MEASURED")
        self.assertIn("NOT_MEASURED", scorecard)
        committed = json.loads((ROOT / "docs/research/hip-1346-npu-48/raw_results.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["measured"], committed["measured"])
        self.assertEqual(raw["decision"], committed["decision"])
        for dev in raw["device_scorecard"]["devices"].values():
            self.assertEqual(dev["status"], "NOT_MEASURED")

    def test_inventory_coverage_scenarios(self) -> None:
        inv = prereg.run_inventory()
        self.assertEqual(inv["unlisted_fallback_total"], 0)
        for shape in ("4B", "9B", "27B"):
            for scenario in ("dense_f16_decoder", "q4k_decoder"):
                res = inv["scenarios"][f"{shape}:{scenario}"]
                for backend in ("coreml", "qnn"):
                    self.assertGreaterEqual(res["backends"][backend]["flop_coverage"], 0.99)
            for scenario in ("ternary_decoder", "hybrid_ternary"):
                res = inv["scenarios"][f"{shape}:{scenario}"]
                for backend in ("coreml", "qnn"):
                    self.assertLess(res["backends"][backend]["flop_coverage"], 0.95)

    def test_partition_strict_inequality_and_oracle(self) -> None:
        for case in ("profitable_cut", "unprofitable_cut", "equal_cost",
                     "chain_of_unsupported", "multi_consumer_fanout"):
            nodes, edges = prereg.boundary_case(case)
            rule = prereg.partition_rule(nodes, edges)
            oracle = prereg.exact_rule(nodes, edges)
            greedy = prereg.greedy_rule(nodes, edges)
            self.assertEqual(rule["selected"], oracle["selected"], case)
            self.assertEqual(greedy["selected"], oracle["selected"], case)
            if rule["selected"]:
                self.assertGreater(rule["net_saving"], 0.0, case)

    def test_equal_cost_is_not_cut(self) -> None:
        nodes, edges = prereg.boundary_case("equal_cost")
        probe = prereg._net_saving({0}, nodes, edges)
        self.assertAlmostEqual(probe["avoided_compute"], 1023.0, places=9)
        self.assertAlmostEqual(probe["net_saving"], 0.0, places=9)
        rule = prereg.partition_rule(nodes, edges)
        self.assertEqual(rule["selected"], [])

    def test_ternary_probe_detector_on_synthetic_traces(self) -> None:
        traces = prereg.make_traces(2, 1348 + 200)
        for tr in traces:
            self.assertEqual(prereg.classify_trace(tr), tr["expected"], tr["format"])
        native = next(t for t in traces if t["format"] == "PQ2_0")
        dequant = next(t for t in traces if t["format"] == "INT8_DEQUANT")
        self.assertEqual(prereg.classify_trace(native), "NATIVE_COMPRESSED_TERNARY")
        self.assertEqual(prereg.classify_trace(dequant), "DELEGATE_DEQUANTISES_TERNARY")

    def test_device_orchestrator_selftest(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "iphone_npu_bench.py"), "selftest"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["passed"], res["total"])
        self.assertGreaterEqual(res["total"], 6)

    def test_20turn_prompts_file(self) -> None:
        prompts = json.loads((SCRIPTS / "ios/prompts_20turn.json").read_text(encoding="utf-8"))
        self.assertEqual(prompts["turns"], 20)
        self.assertEqual(len(prompts["prompts"]), 20)
        self.assertTrue(all(isinstance(p, str) and p.strip() for p in prompts["prompts"]))
        self.assertIn("developer_turn_prompts", prompts["source"])

    def test_ios_app_scaffold_and_workflow(self) -> None:
        ios = SCRIPTS / "ios"
        project_yml = (ios / "project.yml").read_text(encoding="utf-8")
        self.assertIn("NpuBench:", project_yml)
        self.assertIn("buildPhase: resources", project_yml)
        self.assertIn("model.mlpackage", project_yml)
        workflow = (ROOT / ".github/workflows/ios-npu-bench-build.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch", workflow)
        self.assertIn("NpuBench-unsigned.ipa", workflow)
        self.assertIn("xcodebuild", workflow)
        app = (ios / "NpuBenchApp/App/NpuBenchApp.swift").read_text(encoding="utf-8")
        self.assertIn("@main", app)
        self.assertIn("runBenchmark", app)
        driver = (ios / "NpuBench.swift").read_text(encoding="utf-8")
        self.assertIn("#if NPU_BENCH_CLI", driver)
        self.assertTrue((ios / "make_test_model.py").is_file())
        ids = json.loads((ios / "NpuBenchApp/Resources/prompt_ids.json").read_text(encoding="utf-8"))
        self.assertEqual(ids, [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
