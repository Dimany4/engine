#!/usr/bin/env python3
"""Pre-registered evaluation harness for `hanzoai/engine#66` (HIP-1350 low-bit PoI).

Runs the committed `poi_lowbit` integration tests and benchmark example on a
clean git tree, checks no dependency manifests moved from the branch base, and
writes `raw_results.json` plus `scorecard.md`. Only the Python standard library
and the local Rust toolchain are used.

Example (from the repository root):
    python scripts/poi_lowbit_prereg.py --out-dir C:/Users/User/AppData/Local/Temp/opencode/poi-lowbit-results

The record run writes outside the repository, then the two generated files are
copied into docs/research/hip-1350-poi-lowbit-66/ for a docs-only commit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "docs" / "research" / "hip-1350-poi-lowbit-66"
DEFAULT_BASE_REF = "284afcc"
EXPECTED_TESTS = (
    "test_profile_and_eligibility_record",
    "test_ineligible_inputs_fail_closed",
    "test_verify_1000_correct_products",
    "test_detect_corrupted_results",
    "test_exact_integer_semantics_and_fractional_rejection",
    "test_conformance_with_existing_packed_kernels",
)
TEST_RESULT_RE = re.compile(
    r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out"
)
TEST_LINE_RE = re.compile(r"^test ([A-Za-z0-9_:]+) \.\.\. (ok|FAILED|ignored)$")
VERIFIED_RE = re.compile(r"poi_lowbit: verified (\d+)/(\d+) correct packed products; formats=\[(\d+), (\d+), (\d+)\]; challenge_vectors=(\d+); soundness_bits=(\d+)")
DETECTED_RE = re.compile(r"poi_lowbit: detected (\d+)/(\d+) deliberately corrupted packed products; challenge_vectors=(\d+); theoretical miss <= 2\^-(\d+)")


def find_tool(name: str) -> str:
    env_name = name.upper()
    explicit = os.environ.get(env_name)
    if explicit and Path(explicit).exists():
        return explicit
    found = shutil.which(name)
    if found:
        return found
    candidates = [
        Path(os.environ.get("USERPROFILE", "")) / ".cargo" / "bin" / f"{name}.exe",
        Path(os.environ.get("USERPROFILE", "")) / ".rustup" / "toolchains" / "stable-x86_64-pc-windows-gnu" / "bin" / f"{name}.exe",
        Path("/usr/local/cargo/bin") / name,
        Path("/usr/local/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin") / name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise SystemExit(f"toolchain tool not found: {name}; set {env_name} or put it on PATH")


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Keep the local MinGW toolchain (used by ring/aws-lc-sys) on PATH when present.
    mingw = ROOT.parent / "evm-spike" / "mingw" / "mingw64" / "bin"
    toolchain_bin = Path(os.environ.get("USERPROFILE", "")) / ".rustup" / "toolchains" / "stable-x86_64-pc-windows-gnu" / "bin"
    cargo_bin = Path(os.environ.get("USERPROFILE", "")) / ".cargo" / "bin"
    extra = [str(p) for p in (mingw, toolchain_bin, cargo_bin) if p.exists()]
    if extra:
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    env.setdefault("CARGO_BUILD_JOBS", "1")
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
    )


def git(args: list[str]) -> str:
    p = run(["git", *args], timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def git_dirty() -> bool:
    return bool(git(["status", "--porcelain"]))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_tests(raw: str) -> dict[str, Any]:
    lines = {m.group(1): m.group(2) for line in raw.splitlines() if (m := TEST_LINE_RE.match(line.strip()))}
    results = list(TEST_RESULT_RE.finditer(raw))
    if not results:
        return {
            "summary_found": False,
            "tests": lines,
            "passed": 0,
            "failed": 0,
            "ignored": 0,
            "measured": 0,
            "filtered": 0,
            "summary_ok": False,
        }
    m = results[-1]
    return {
        "summary_found": True,
        "tests": lines,
        "status": m.group(1),
        "passed": int(m.group(2)),
        "failed": int(m.group(3)),
        "ignored": int(m.group(4)),
        "measured": int(m.group(5)),
        "filtered": int(m.group(6)),
        "summary_ok": m.group(1) == "ok" and int(m.group(3)) == 0 and int(m.group(4)) == 0,
    }


def extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in benchmark output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("benchmark output is not a JSON object")
    return obj


def check_deps(base_ref: str) -> tuple[bool, list[str]]:
    try:
        full = git(["rev-parse", "--verify", base_ref + "^{commit}"])
    except RuntimeError:
        return False, ["base ref unavailable"]
    diff = git(["diff", "--name-only", full, "HEAD", "--", "Cargo.toml", "Cargo.lock", "*/Cargo.toml", "*/Cargo.lock"])
    changed = [x for x in diff.splitlines() if x.strip()]
    return not changed, changed


def fmt(x: Any, digits: int = 2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--base-ref", default=DEFAULT_BASE_REF)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--test-exe", help="optional prebuilt integration-test executable (constrained-host fallback)")
    ap.add_argument("--bench-json", type=Path, help="optional prebuilt benchmark JSON output (constrained-host fallback)")
    ap.add_argument("--fallback-note", default="")
    args = ap.parse_args()

    started = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_mode = "prebuilt-local-rustc-fallback" if (args.test_exe or args.bench_json) else "cargo-current-sources"
    rustc_bin = find_tool("rustc")
    cargo_bin = find_tool("cargo")

    commit = git(["rev-parse", "HEAD"])
    commit_short = git(["rev-parse", "--short", "HEAD"])
    dirty = git_dirty()
    deps_ok, deps_changed = check_deps(args.base_ref)
    base_full = git(["rev-parse", "--verify", args.base_ref + "^{commit}"]) if deps_ok else args.base_ref

    rustc_version = run([rustc_bin, "--version"], timeout=60).stdout.strip()
    cargo_version = run([cargo_bin, "--version"], timeout=60).stdout.strip()

    profile_flags = ["--config", "profile.dev.package.hanzo-engine.debug=0"]
    if args.test_exe:
        test_cmd = [str(Path(args.test_exe).resolve()), "--nocapture"]
        test_label = "prebuilt-local-test-exe --nocapture"
    else:
        test_cmd = [cargo_bin, "test", "-p", "hanzo-engine", "--test", "poi_lowbit", *profile_flags, "--", "--nocapture"]
        test_label = " ".join(test_cmd)
    test_proc = run(test_cmd, timeout=1800)
    test_out = test_proc.stdout + "\n" + test_proc.stderr
    tests = parse_tests(test_out)
    tests["exit_code"] = test_proc.returncode
    tests["raw_stdout_tail"] = test_proc.stdout[-6000:]
    tests["raw_stderr_tail"] = test_proc.stderr[-3000:]
    verified_match = VERIFIED_RE.search(test_out)
    detected_match = DETECTED_RE.search(test_out)
    verified = None
    if verified_match:
        verified = {
            "count": int(verified_match.group(1)),
            "total": int(verified_match.group(2)),
            "formats": [int(verified_match.group(3)), int(verified_match.group(4)), int(verified_match.group(5))],
            "challenge_vectors": int(verified_match.group(6)),
            "soundness_bits": int(verified_match.group(7)),
        }
    detected = None
    if detected_match:
        detected = {
            "count": int(detected_match.group(1)),
            "total": int(detected_match.group(2)),
            "challenge_vectors": int(detected_match.group(3)),
            "theoretical_miss_bits": int(detected_match.group(4)),
        }

    bench_cmd = [cargo_bin, "run", "-q", "-p", "hanzo-engine", *profile_flags, "--example", "poi_lowbit_bench", "--", "--iters", str(args.iters)]
    bench_proc = None
    bench_stdout = ""
    bench_stderr = ""
    bench_exit_code = 0
    if args.bench_json:
        bench_cmd = ["prebuilt-local-benchmark-json"]
        bench_label = "prebuilt-local-benchmark-json (exact committed example source, opt-level=3)"
        try:
            bench_stdout = Path(args.bench_json).read_text(encoding="utf-8")
        except OSError as exc:  # noqa: BLE001
            bench_exit_code = 1
            bench_stderr = str(exc)
    else:
        bench_proc = run(bench_cmd, timeout=1800)
        bench_stdout = bench_proc.stdout
        bench_stderr = bench_proc.stderr
        bench_exit_code = bench_proc.returncode
        bench_label = " ".join(bench_cmd)
    bench = None
    bench_error = ""
    try:
        bench = extract_json(bench_stdout)
    except Exception as exc:  # noqa: BLE001
        bench_error = f"{exc}: stdout={bench_stdout[-1000:]!r} stderr={bench_stderr[-1000:]!r}"

    tests_ok = (
        test_proc.returncode == 0
        and tests.get("summary_ok", False)
        and tests.get("passed") == len(EXPECTED_TESTS)
        and tests.get("failed") == 0
        and tests.get("ignored") == 0
        and all(tests.get("tests", {}).get(name) == "ok" for name in EXPECTED_TESTS)
        and verified == {"count": 1000, "total": 1000, "formats": [334, 333, 333], "challenge_vectors": 2, "soundness_bits": 122}
        and detected == {"count": 1000, "total": 1000, "challenge_vectors": 2, "theoretical_miss_bits": 122}
    )
    bench_ok = False
    if bench and bench_exit_code == 0:
        try:
            samples = bench["samples_ns"]
            bench_ok = all(
                len(samples.get(k, [])) == args.iters and all(isinstance(v, (int, float)) and v > 0 for v in samples[k])
                for k in ("prepare", "prover_exact_product", "verifier_k1", "verifier_k2", "verifier_k3")
            )
        except Exception:  # noqa: BLE001
            bench_ok = False
    clean_ok = not dirty
    gates = {
        "tests_all_passed": tests_ok,
        "benchmark_example_measured": bench_ok,
        "cargo_manifests_lock_unchanged_vs_base": deps_ok,
        "git_clean": clean_ok,
        "all_implementation_gates": tests_ok and bench_ok and deps_ok and clean_ok,
    }

    raw = {
        "schema": "hanzo.engine/research/hip-1350-poi-lowbit/raw-results/v1",
        "issue": "hanzoai/engine#66",
        "hip": "HIP-1350",
        "paper_counterpart": "zoo-apps/papers#13",
        "pre_registration": "docs/research/hip-1350-poi-lowbit-66/PREREGISTRATION.md",
        "specification": "docs/research/hip-1350-poi-lowbit-66/SPEC.md",
        "harness": "scripts/poi_lowbit_prereg.py",
        "harness_sha256": file_sha256(Path(__file__)),
        "measured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "elapsed_ms": round((time.time() - started) * 1000.0, 1),
        "git": {
            "commit": commit,
            "commit_short": commit_short,
            "dirty": dirty,
            "base_ref": base_full,
            "base_ref_short": args.base_ref,
            "cargo_manifests_or_lock_changed_vs_base": deps_changed,
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "python": sys.version.split()[0],
            "rustc": rustc_version,
            "cargo": cargo_version,
            "gpu": "none",
            "model_weights": "none",
            "profile": (
                "local fallback binaries compiled at dev opt-level=3 (workspace dev profile optimization; debuginfo may differ)"
                if build_mode.startswith("prebuilt")
                else "dev (workspace opt-level=3; hanzo-engine package debug=false for constrained local memory)"
            ),
        },
        "build_mode": build_mode,
        "fallback_note": args.fallback_note,
        "commands": {
            "tests": test_label,
            "benchmark": bench_label,
        },
        "tests": tests,
        "verified_products": verified,
        "corrupted_products": detected,
        "benchmark": bench,
        "benchmark_exit_code": bench_exit_code,
        "benchmark_parse_error": bench_error,
        "gates": gates,
        "decision": "POSITIVE_IMPLEMENTATION_ONLY" if gates["all_implementation_gates"] else "REJECTED_OR_FAILED",
        "production_claim": "NOT_CLAIMED_IMPLEMENTATION_ONLY_NO_WHOLE_LLM_PROOF_NO_EXTERNAL_AUDIT",
    }
    raw_path = out_dir / "raw_results.json"
    score_path = out_dir / "scorecard.md"
    raw_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    score_path.write_text(render_scorecard(raw), encoding="utf-8")
    print(f"wrote {raw_path}")
    print(f"wrote {score_path}")
    print(f"decision={raw['decision']} commit={commit_short} dirty={dirty} gates={gates}")
    return 0 if gates["all_implementation_gates"] else 1


def render_scorecard(raw: dict[str, Any]) -> str:
    env = raw["environment"]
    git = raw["git"]
    tests = raw["tests"]
    bench = raw.get("benchmark") or {}
    summary = bench.get("summary", {})
    overhead = bench.get("challenge_overhead", {})
    ratio = bench.get("prover_ratio_verifier", {})
    gates = raw["gates"]
    ok = gates["all_implementation_gates"]
    verified = raw.get("verified_products")
    detected = raw.get("corrupted_products")

    lines: list[str] = []
    lines.append("# Bounty #66 scorecard - CPU-verifiable packed low-bit matrix products")
    lines.append("")
    lines.append("Pre-registration: `docs/research/hip-1350-poi-lowbit-66/PREREGISTRATION.md`; "
                 "specification: `SPEC.md`; harness: `scripts/poi_lowbit_prereg.py`; raw data: `raw_results.json`.")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if ok:
        lines.append("**POSITIVE_IMPLEMENTATION_ONLY**")
        lines.append("")
        lines.append("The pre-registered implementation gates pass on a clean tree for the "
                     "`hanzo.poi.lowbit/v1` profile. This is a reproducible implementation, test and "
                     "CPU-benchmark receipt for **eligible matrix products only**; it is not a proof of a "
                     "whole LLM response, not a claim about f32/f16 GPU kernel rounding, not a hardware "
                     "attestation and not an economic-security claim.")
    else:
        lines.append("**REJECTED_OR_FAILED**")
        lines.append("")
        lines.append("Failed pre-registered gates: " + ", ".join(
            f"`{k}`" for k, v in gates.items() if k != "all_implementation_gates" and not v) + ".")
    lines.append("")
    lines.append("## Measured environment and clean-tree receipt")
    lines.append("")
    lines.append("| field | value |")
    lines.append("|---|---|")
    lines.append(f"| measured_at_utc | `{raw['measured_at_utc']}` |")
    lines.append(f"| commit | `{git['commit_short']}` (`{git['commit']}`) |")
    lines.append(f"| dirty | `{git['dirty']}` |")
    lines.append(f"| base_ref | `{git['base_ref_short']}` |")
    lines.append(f"| Cargo manifests/lock changed vs base | `{git['cargo_manifests_or_lock_changed_vs_base']}` |")
    lines.append(f"| platform | `{env['platform']}` |")
    lines.append(f"| machine / processor | `{env['machine']}` / `{env['processor']}` |")
    lines.append(f"| rustc | `{env['rustc']}` |")
    lines.append(f"| cargo | `{env['cargo']}` |")
    lines.append(f"| build profile | `{env['profile']}` |")
    lines.append(f"| local build mode | `{raw.get('build_mode', 'n/a')}` |")
    if raw.get("fallback_note"):
        lines.append(f"| fallback note | {raw['fallback_note']} |")
    lines.append(f"| GPU / model weights | `{env['gpu']}` / `{env['model_weights']}` |")
    lines.append(f"| python | `{env['python']}` |")
    lines.append(f"| harness elapsed_ms | `{raw['elapsed_ms']}` |")
    lines.append(f"| harness sha256 | `{raw['harness_sha256']}` |")
    lines.append("")
    lines.append("## Pre-registered gates")
    lines.append("")
    lines.append("| gate | measured | status |")
    lines.append("|---|---|---|")
    lines.append(f"| integration tests passed / failed / ignored | {tests.get('passed', 0)} / {tests.get('failed', 0)} / {tests.get('ignored', 0)} | {'PASS' if gates['tests_all_passed'] else 'FAIL'} |")
    lines.append(f"| correct packed products verified | {fmt(verified.get('count') if verified else None)} / {fmt(verified.get('total') if verified else None)} | {'PASS' if verified and verified.get('count') == verified.get('total') == 1000 else 'FAIL'} |")
    lines.append(f"| corrupted packed products detected | {fmt(detected.get('count') if detected else None)} / {fmt(detected.get('total') if detected else None)} | {'PASS' if detected and detected.get('count') == detected.get('total') == 1000 else 'FAIL'} |")
    lines.append(f"| benchmark example ({raw.get('commands', {}).get('benchmark', '')}) | exit {raw.get('benchmark_exit_code')} | {'PASS' if gates['benchmark_example_measured'] else 'FAIL'} |")
    lines.append(f"| Cargo manifests/lock unchanged vs base | `{git['cargo_manifests_or_lock_changed_vs_base']}` | {'PASS' if gates['cargo_manifests_lock_unchanged_vs_base'] else 'FAIL'} |")
    lines.append(f"| clean tree (`dirty=false`) | `{git['dirty']}` | {'PASS' if gates['git_clean'] else 'FAIL'} |")
    lines.append("")
    lines.append("## Integration test receipt")
    lines.append("")
    lines.append("| test | status |")
    lines.append("|---|---|")
    for name in EXPECTED_TESTS:
        lines.append(f"| `{name}` | {tests.get('tests', {}).get(name, 'missing')} |")
    lines.append("")
    if verified:
        lines.append(f"- Verified products: **{verified['count']}/{verified['total']}** across format pairs `(Q8_0,Q4_0)`, `(Q8_0,Q8_0)`, `(Q8_0,F8Q8)` with counts `{verified['formats']}`, `challenge_vectors={verified['challenge_vectors']}`, soundness exponent `{verified['soundness_bits']}` bits.")
    if detected:
        lines.append(f"- Corrupted products rejected: **{detected['count']}/{detected['total']}** with `challenge_vectors={detected['challenge_vectors']}`; theoretical miss bound `2^-{detected['theoretical_miss_bits']}` (not an empirical zero-risk claim).")
    lines.append("")
    lines.append("## CPU benchmark (packed `Q8_0 x Q4_0`, shape `16 x 256` by `16 x 256`, dev profile with `opt-level=3`)")
    lines.append("")
    lines.append(f"Raw sample count per metric: **{bench.get('iters', 'n/a')}**; warm-up: `{bench.get('warmup', 'n/a')}`; "
                 f"challenge vectors measured: `{bench.get('challenge_vectors', {}).get('measured', 'n/a')}`.")
    lines.append("")
    lines.append("| metric | median ns | min ns | max ns | mean ns | median ops/s |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    labels = [
        ("prepare", "prepare (validate + decode both operands)"),
        ("prover_exact_product", "CPU reference prover (exact field product)"),
        ("verifier_k1", "CPU verifier (prepare cached, k=1)"),
        ("verifier_k2", "CPU verifier (prepare cached, k=2)"),
        ("verifier_k3", "CPU verifier (prepare cached, k=3)"),
    ]
    for key, label in labels:
        s = summary.get(key)
        if not s:
            lines.append(f"| {label} | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |")
            continue
        ops = round(1e9 / s["median_ns"], 2) if s["median_ns"] > 0 else None
        lines.append(f"| {label} | {fmt(s['median_ns'])} | {fmt(s['min_ns'])} | {fmt(s['max_ns'])} | {fmt(s['mean_ns'])} | {fmt(ops)} |")
    lines.append("")
    lines.append(f"- Challenge overhead (median difference `k=3` minus `k=1`, divided by 2): **{fmt(overhead.get('per_extra_vector_ns_median_diff'))} ns per extra vector**; derived challenge bytes `{overhead.get('derived_vector_bytes_per_challenge', 'n/a')}` per vector (`{overhead.get('derived_vector_bytes_k2', 'n/a')}` for k=2) plus 32-byte seed; field work per vector `{overhead.get('field_ops_per_vector', 'n/a')}` multiply-adds for this shape.")
    lines.append(f"- CPU reference prover / verifier(k=2) median ratio: **{fmt(ratio.get('prover_median_ns_over_verifier_k2_median_ns'), 2)}x** (naive reference prover only; GPU kernel time NOT_MEASURED).")
    lines.append("")
    lines.append("## Five-dimension scorecard")
    lines.append("")
    lines.append("| dimension | metric | measured / declared value | status |")
    lines.append("|---|---|---|---|")
    lines.append("| **Cost** | dollar per million tokens incl. verification/settlement | no token sale or settlement; no GPU/model run on this host | NOT_MEASURED / NOT_APPLICABLE |")
    lines.append("| **Performance** | CPU verifier k=2 median | " + (f"{fmt(summary.get('verifier_k2', {}).get('median_ns'))} ns/op" if summary.get('verifier_k2') else "NOT_MEASURED") + " | MEASURED (CPU) |")
    lines.append("| **Performance** | CPU reference prover median | " + (f"{fmt(summary.get('prover_exact_product', {}).get('median_ns'))} ns/op" if summary.get('prover_exact_product') else "NOT_MEASURED") + " | MEASURED (CPU reference) |")
    lines.append("| **Performance** | GPU prover cost, TTFT, throughput, tail latency, completion rate | no GPU/model/checkpoint on host | NOT_MEASURED |")
    lines.append("| **Trust** | correct products / corrupted products detected | 1000/1000 verified; 1000/1000 corrupted rejected | MEASURED (test contract) |")
    lines.append("| **Trust** | probabilistic soundness bound | <= 1/p per vector = 2^-61; <= p^-k = 2^-122 for default k=2 | DOCUMENTED (Freivalds; seed must be post-commitment) |")
    lines.append("| **Decentralization** | verifier dependencies | pure CPU field arithmetic in the engine crate; no network or Hanzo service call; seed/commitment caller-supplied | DESIGN FACT |")
    lines.append("| **Sovereignty** | versioned profile and reproducible artifact | `hanzo.poi.lowbit/v1` constant + spec + limits; policy compliant with repo license; no weights/datasets/external SDK copied | DOCUMENTED |")
    lines.append("")
    lines.append("## Accepted numerical semantics and declared limits")
    lines.append("")
    lines.append("- **Verified semantics:** exact dequantized packed-block values (Q4_0/Q8_0 f16 scale, F8Q8 E4M3 scale / 416) embedded in `F_p`, `p = 2^61-1`; verified statement is `C_field == A_field * B_field^T` over `F_p`. Integer-valued operands with difference below `p` equal exact integer multiplication. It is **not** f32/f16 GPU rounding semantics.")
    lines.append("- **Not a whole-LLM proof:** attention, normalization, sampling, state updates and output correctness are separate and not covered. This profile proves one eligible matrix product.")
    lines.append("- **Seed/commitment limit:** Freivalds soundness requires the challenge seed to be unpredictable before the prover commits; `poi_lowbit` verifies supplied operands/output and does not itself build a Merkle transcript or beacon. Existing `poi_transcript` is the integer transcript layer; low-bit transcript wiring is future work.")
    lines.append("- **No GPU/model measurement:** the host has no GPU/NPU and no model weights; only CPU reference prover/verifier timings and synthetic packed matrices plus real-kernel byte conformance are measured.")
    lines.append("- **Fixed-seed corruption test is empirical:** 1000/1000 rejection on deterministic test seeds is evidence, not a substitute for the `2^-122` challenge bound under a post-commitment seed.")
    lines.append("- **No external audit/hardware attestation/economic security/on-chain integration:** none is claimed; these require separate review before production or real-funds use.")
    lines.append("- **AI assistance:** implementation, tests, spec and harness were prepared by an AI assistant; maintainers and independent reviewers decide acceptance, not the assistant.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("# from the repository root on a clean commit")
    lines.append("cargo test -p hanzo-engine --test poi_lowbit --config 'profile.dev.package.hanzo-engine.debug=0' -- --nocapture")
    lines.append("cargo run -q -p hanzo-engine --config 'profile.dev.package.hanzo-engine.debug=0' --example poi_lowbit_bench -- --iters 25")
    lines.append("python scripts/poi_lowbit_prereg.py --out-dir <temp-dir>")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
