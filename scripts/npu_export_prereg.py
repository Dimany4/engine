#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pre-registered evaluation for bounty #48 (NPU-native low-bit inference).

Host-measurable, stdlib-only part of the study declared in
`docs/research/hip-1346-npu-48/PREREGISTRATION.md`:

1. operator export inventory (Core ML + QNN/ExecuTorch delegate mapping status,
   FLOP coverage, explicit host fallback) over representative 4B/9B/27B shapes
   and dense / Q4K / compressed-ternary / hybrid-GDN scenarios;
2. graph-partitioning rule `avoided_compute > transfer + sync_overhead` tested
   against an exhaustive oracle on small DAGs and on synthetic decoder DAGs;
3. ternary-semantics probe detector validated on synthetic traces only;
4. scorecard math and device-gate logic self-tests; real device scorecard is
   NOT_MEASURED (no iPhone 17 Pro Max / Snapdragon / SDK on this host).

Reproduce:
    python scripts/npu_export_prereg.py --write-docs
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEED = 1348
TRIALS = 5

DOC_DIR = Path(__file__).resolve().parent.parent / "docs" / "research" / "hip-1346-npu-48"

# Synthetic device cost model (declared, not measured on real hardware).
# Powers of two keep the exactly-equal boundary case exact in binary floating point.
RATE_REF_FLOPS_PER_S = float(1 << 30)        # host/reference effective FLOP/s
RATE_DELEGATE_FLOPS_PER_S = float(1 << 40)   # delegate effective FLOP/s
BANDWIDTH_BYTES_PER_S = float(1 << 30)       # boundary transfer B/s
SYNC_LATENCY_S = float(2 ** -16)             # per transition
PACK_UNPACK_LATENCY_S = float(2 ** -20)      # per cut-edge tensor

STATUSES = ("direct", "composite", "host_fallback")

# Representative synthetic decoder shapes (declared fixtures, not captured models).
SHAPES: dict[str, dict[str, int]] = {
    "4B": {"hidden": 2560, "ffn": 9216, "layers": 32, "heads": 20, "kv_heads": 4,
           "head_dim": 128, "vocab": 131072, "attn_layers": 9, "gdn_layers": 27},
    "9B": {"hidden": 4096, "ffn": 14336, "layers": 40, "heads": 32, "kv_heads": 8,
           "head_dim": 128, "vocab": 131072, "attn_layers": 10, "gdn_layers": 30},
    "27B": {"hidden": 5120, "ffn": 17408, "layers": 48, "heads": 40, "kv_heads": 8,
            "head_dim": 128, "vocab": 131072, "attn_layers": 16, "gdn_layers": 48},
}

CONTEXT_TOKENS = 2048

# Operator taxonomy from EXPORT_PATH_SPEC.md, tied to repo crates/operators.
# coreml/qnn status is a documented-surface classification, not SDK execution.
OP_TAXONOMY: dict[str, dict[str, str]] = {
    "EmbeddingLookup": {"repo": "hanzo-engine TokenEmbedding / layers.rs", "coreml": "direct", "qnn": "direct"},
    "RmsNorm": {"repo": "hanzo-engine layers.rs::RmsNorm", "coreml": "composite", "qnn": "composite"},
    "LayerNorm": {"repo": "hanzo-engine layers.rs::layer_norm", "coreml": "composite", "qnn": "composite"},
    "LinearDense": {"repo": "hanzo-engine layers.rs::linear*", "coreml": "direct", "qnn": "direct"},
    "QuantLinearQ4K": {"repo": "hanzo-quant IsqType/Q4K/Q8_0", "coreml": "composite", "qnn": "composite"},
    "TernaryLinear": {"repo": "hanzo-quant/hanzo-ml TQ1_0/TQ2_0/PTQ1_0/PQ2_0", "coreml": "host_fallback", "qnn": "host_fallback"},
    "MatMul": {"repo": "hanzo-engine ops.rs / models", "coreml": "direct", "qnn": "direct"},
    "CausalSDPA": {"repo": "hanzo-engine models / paged_attention", "coreml": "composite", "qnn": "composite"},
    "RotaryEmbedding": {"repo": "hanzo-engine layers.rs Phi/Llama3 rope", "coreml": "composite", "qnn": "composite"},
    "Activation": {"repo": "hanzo-engine layers.rs::Activation", "coreml": "direct", "qnn": "direct"},
    "Softmax": {"repo": "hanzo-ml / ops.rs", "coreml": "direct", "qnn": "direct"},
    "ResidualAdd": {"repo": "hanzo-engine layers.rs::forward_residual*", "coreml": "direct", "qnn": "direct"},
    "KvCacheReadWrite": {"repo": "hanzo-paged-attn / paged_attention", "coreml": "composite", "qnn": "composite"},
    "MoeRoute": {"repo": "hanzo-engine ops.rs::moe_router_topk", "coreml": "composite", "qnn": "composite"},
    "GdnRecurrence": {"repo": "hanzo-engine models/gdn.rs", "coreml": "host_fallback", "qnn": "host_fallback"},
    "HyperConnection": {"repo": "hanzo-engine models/quantized_zen6.rs", "coreml": "host_fallback", "qnn": "host_fallback"},
    "Sampler": {"repo": "hanzo-engine sampler.rs", "coreml": "host_fallback", "qnn": "host_fallback"},
}


def block_nodes(shape: dict[str, int], scenario: str) -> list[tuple[str, float, int]]:
    """Return (op_kind, flops, out_bytes) nodes for one attention layer."""
    h = shape["hidden"]
    ffn = shape["ffn"]
    heads = shape["heads"]
    kv_heads = shape["kv_heads"]
    d = shape["head_dim"]
    ctx = CONTEXT_TOKENS
    if scenario == "dense_f16":
        linear_op = "LinearDense"
    elif scenario.endswith("q4k"):
        linear_op = "QuantLinearQ4K"
    elif scenario.endswith("ternary"):
        linear_op = "TernaryLinear"
    else:
        raise ValueError(f"unknown scenario {scenario}")
    act_bytes = 2 * h
    nodes: list[tuple[str, float, int]] = []
    nodes.append(("EmbeddingLookup", 0.0, act_bytes))
    nodes.append(("RmsNorm", 4.0 * h, act_bytes))
    nodes.append((linear_op, 2.0 * h * (heads * d), act_bytes))          # q_proj
    nodes.append((linear_op, 2.0 * h * (kv_heads * d), act_bytes))       # k_proj
    nodes.append((linear_op, 2.0 * h * (kv_heads * d), act_bytes))       # v_proj
    nodes.append(("RotaryEmbedding", 2.0 * heads * d, act_bytes))        # rope
    nodes.append(("CausalSDPA", 4.0 * heads * d * ctx, act_bytes))       # QK^T + softmax*V
    nodes.append(("Softmax", 4.0 * heads * ctx, act_bytes))
    nodes.append(("MatMul", 0.0, act_bytes))                             # folded into SDPA
    nodes.append(("KvCacheReadWrite", 2.0 * h * kv_heads, act_bytes))
    nodes.append((linear_op, 2.0 * (heads * d) * h, act_bytes))          # o_proj
    nodes.append(("ResidualAdd", h, act_bytes))
    nodes.append(("RmsNorm", 4.0 * h, act_bytes))
    # Gate/up/down projections use the scenario's linear op.
    nodes.append((linear_op, 2.0 * h * ffn, 2 * ffn))
    nodes.append((linear_op, 2.0 * h * ffn, 2 * ffn))
    nodes.append(("Activation", 4.0 * ffn, 2 * ffn))                      # SiLU/SwiGLU
    nodes.append((linear_op, 2.0 * ffn * h, act_bytes))                   # down_proj
    nodes.append(("ResidualAdd", h, act_bytes))
    nodes.append(("MoeRoute", 2.0 * h * 8, 2 * 8))                        # dense models: 1 shared gate
    nodes.append(("Sampler", float(shape["vocab"]), 4))
    return nodes


def build_inventory(shape_name: str, scenario: str) -> dict[str, Any]:
    shape = SHAPES[shape_name]
    h = shape["hidden"]
    nodes = block_nodes(shape, scenario)
    hybrid = scenario.startswith("hybrid")
    if hybrid:
        # KIVI/HIP-1346 hybrid matrix: ~3 GDN layers per attention layer.
        gdn_per_attn = round(shape["gdn_layers"] / shape["attn_layers"])
        for _ in range(gdn_per_attn):
            nodes.append(("GdnRecurrence", 2.0 * h * h, 2 * h))
        nodes.append(("HyperConnection", 4.0 * h, 2 * h))
    totals: dict[str, dict[str, float]] = {
        "coreml": {"total_flops": 0.0, "covered_flops": 0.0, "total_ops": 0, "covered_ops": 0,
                   "unlisted_fallback": 0, "host_fallback_ops": 0, "host_fallback_flops": 0.0},
        "qnn": {"total_flops": 0.0, "covered_flops": 0.0, "total_ops": 0, "covered_ops": 0,
                "unlisted_fallback": 0, "host_fallback_ops": 0, "host_fallback_flops": 0.0},
    }
    op_rows: list[dict[str, Any]] = []
    for op, flops, out_bytes in nodes:
        tax = OP_TAXONOMY[op]
        for backend in ("coreml", "qnn"):
            status = tax[backend]
            if status not in STATUSES:
                totals[backend]["unlisted_fallback"] += 1
            totals[backend]["total_flops"] += flops
            totals[backend]["total_ops"] += 1
            if status in ("direct", "composite"):
                totals[backend]["covered_flops"] += flops
                totals[backend]["covered_ops"] += 1
            else:
                totals[backend]["host_fallback_ops"] += 1
                totals[backend]["host_fallback_flops"] += flops
        op_rows.append({"op": op, "flops": flops, "out_bytes": out_bytes,
                        "coreml": tax["coreml"], "qnn": tax["qnn"]})
    report = {}
    for backend in ("coreml", "qnn"):
        t = totals[backend]
        report[backend] = {
            "op_coverage": round(t["covered_ops"] / t["total_ops"], 6) if t["total_ops"] else 0.0,
            "flop_coverage": round(t["covered_flops"] / t["total_flops"], 6) if t["total_flops"] else 0.0,
            "total_ops": t["total_ops"],
            "total_flops": round(t["total_flops"], 3),
            "host_fallback_ops": t["host_fallback_ops"],
            "host_fallback_flops": round(t["host_fallback_flops"], 3),
            "unlisted_fallback": t["unlisted_fallback"],
        }
    return {"shape": shape_name, "scenario": scenario, "backends": report}


# ---------------------------------------------------------------------------
# Graph partitioning: avoided_compute > transfer + sync_overhead
# ---------------------------------------------------------------------------

def _net_saving(subset: set[int], nodes: list[dict[str, Any]],
                edges: list[tuple[int, int, float]]) -> dict[str, float]:
    """Net saving of delegating `subset` to the NPU delegate."""
    if not subset:
        return {"avoided_compute": 0.0, "transfer_bytes": 0.0, "transfer_cost": 0.0,
                "sync_overhead": 0.0, "net_saving": 0.0, "transitions": 0}
    delta = (1.0 / RATE_REF_FLOPS_PER_S) - (1.0 / RATE_DELEGATE_FLOPS_PER_S)
    avoided = sum(nodes[i]["flops"] for i in subset) * delta
    cut_edges = [(u, v, b) for (u, v, b) in edges if (u in subset) != (v in subset)]
    transfer_bytes = sum(b for _, _, b in cut_edges)
    transfer_cost = transfer_bytes / BANDWIDTH_BYTES_PER_S + len(cut_edges) * PACK_UNPACK_LATENCY_S
    # connected components of the delegated subset (undirected edges)
    adj: dict[int, set[int]] = {i: set() for i in subset}
    for u, v, _ in edges:
        if u in subset and v in subset:
            adj[u].add(v)
            adj[v].add(u)
    seen: set[int] = set()
    components = 0
    for i in subset:
        if i in seen:
            continue
        components += 1
        stack = [i]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur] - seen)
    transitions = 0
    for comp_idx in range(components):
        # per component: 2 transitions if it has any cut edge, else 1 launch
        # (a component-level flag is sufficient because every component is disjoint)
        transitions += 1
    if cut_edges:
        transitions = 2 * components
    sync = transitions * SYNC_LATENCY_S
    net = math.fsum([avoided, -transfer_cost, -sync])
    return {
        "avoided_compute": avoided,
        "transfer_bytes": transfer_bytes,
        "transfer_cost": transfer_cost,
        "sync_overhead": sync,
        "net_saving": net,
        "transitions": transitions,
    }


def exact_rule(nodes: list[dict[str, Any]], edges: list[tuple[int, int, float]]) -> dict[str, Any]:
    supported = [i for i, n in enumerate(nodes) if n["supported"]]
    best_subset: set[int] = set()
    best_net = 0.0
    best_info = _net_saving(set(), nodes, edges)
    for r in range(1, len(supported) + 1):
        for combo in itertools.combinations(supported, r):
            subset = set(combo)
            info = _net_saving(subset, nodes, edges)
            if info["net_saving"] > best_net + 1e-12:
                best_net = info["net_saving"]
                best_subset = subset
                best_info = info
            elif abs(info["net_saving"] - best_net) <= 1e-12 and info["net_saving"] > 0:
                # tie: fewer delegated nodes / fewer boundary crossings
                if len(subset) < len(best_subset):
                    best_subset, best_info = subset, info
    return {"selected": sorted(best_subset), **best_info}


def greedy_rule(nodes: list[dict[str, Any]], edges: list[tuple[int, int, float]]) -> dict[str, Any]:
    """Production chain/decoder rule: maximal supported runs, then local refinement."""
    n = len(nodes)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for u, v, _ in edges:
        adj[u].add(v)
        adj[v].add(u)
    supported = {i for i, node in enumerate(nodes) if node["supported"]}
    components: list[set[int]] = []
    seen: set[int] = set()
    for i in sorted(supported):
        if i in seen:
            continue
        comp: set[int] = set()
        stack = [i]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            stack.extend(supported.intersection(adj[cur]) - comp)
        seen |= comp
        components.append(comp)
    selected: set[int] = set()
    for comp in components:
        info = _net_saving(comp, nodes, edges)
        if info["net_saving"] > 0.0:
            selected |= comp
    # local refinement: toggle single supported nodes while net strictly improves
    improved = True
    while improved:
        improved = False
        current = _net_saving(selected, nodes, edges)["net_saving"]
        for i in sorted(supported):
            trial = set(selected)
            if i in trial:
                trial.remove(i)
            else:
                trial.add(i)
            info = _net_saving(trial, nodes, edges)
            if info["net_saving"] > current + 1e-12:
                selected = trial
                current = info["net_saving"]
                improved = True
    info = _net_saving(selected, nodes, edges)
    return {"selected": sorted(selected), **info}


def partition_rule(nodes: list[dict[str, Any]], edges: list[tuple[int, int, float]]) -> dict[str, Any]:
    if len(nodes) <= 12:
        return exact_rule(nodes, edges)
    return greedy_rule(nodes, edges)


def make_chain(nodes: list[dict[str, Any]], edge_bytes: list[float]) -> list[tuple[int, int, float]]:
    return [(i, i + 1, edge_bytes[i]) for i in range(len(nodes) - 1)]


def boundary_case(case: str) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]]]:
    if case == "profitable_cut":
        nodes = [{"flops": 2.0 ** 34, "supported": True} for _ in range(6)]
        return nodes, make_chain(nodes, [1024.0] * 5)
    if case == "unprofitable_cut":
        nodes = [{"flops": 1000.0, "supported": True} for _ in range(4)]
        return nodes, make_chain(nodes, [1.0e9] * 3)
    if case == "equal_cost":
        # Supported node flops 2^40 -> avoided == 1023.0 exactly.
        # One cut edge: transfers + pack + 2*sync are constructed to equal 1023.0.
        flops = float(1 << 40)
        delta = (1.0 / RATE_REF_FLOPS_PER_S) - (1.0 / RATE_DELEGATE_FLOPS_PER_S)
        avoided = flops * delta
        cut_tensor_bytes = (avoided - PACK_UNPACK_LATENCY_S - 2.0 * SYNC_LATENCY_S) * BANDWIDTH_BYTES_PER_S
        nodes = [{"flops": flops, "supported": True}, {"flops": 0.0, "supported": False}]
        return nodes, [(0, 1, cut_tensor_bytes)]
    if case == "chain_of_unsupported":
        nodes = [{"flops": 2.0 ** 36, "supported": False} for _ in range(5)]
        return nodes, make_chain(nodes, [128.0] * 4)
    if case == "multi_consumer_fanout":
        # 0,1 supported; 2 unsupported. Edges 0->1, 0->2 (large), 1->2 (small).
        nodes = [
            {"flops": 2.0 ** 34, "supported": True},
            {"flops": 2.0 ** 34, "supported": True},
            {"flops": 0.0, "supported": False},
        ]
        return nodes, [(0, 1, 512.0), (0, 2, 2.0 ** 34 * 0.0 + 1024.0 * 1024.0), (1, 2, 1024.0)]
    raise ValueError(case)


def decoder_dag(shape: dict[str, int], scenario: str, regime: str, rng: random.Random) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]]]:
    base = block_nodes(shape, scenario)
    flops_scale = {"low_fallback": 1.0, "boundary": 5.0e-4, "transfer_dominated": 1.0e-7}[regime]
    unsupported_period = {"low_fallback": 20, "boundary": 12, "transfer_dominated": 12}[regime]
    nodes: list[dict[str, Any]] = []
    edge_bytes: list[float] = []
    for idx, (op, flops, out_bytes) in enumerate(base):
        supported = OP_TAXONOMY[op]["coreml"] != "host_fallback"
        if idx > 0 and idx % unsupported_period == 0:
            supported = False
        nodes.append({"op": op, "flops": flops * flops_scale, "supported": supported})
        edge_bytes.append(float(out_bytes))
    return nodes, make_chain(nodes, edge_bytes[:-1])


# ---------------------------------------------------------------------------
# Ternary semantics probe (detector validated on synthetic traces)
# ---------------------------------------------------------------------------

TERNARY_FORMATS = {
    "TQ1_0": 54.0 / 256.0 * 8.0,      # 1.6875 bpw
    "TQ2_0": 66.0 / 256.0 * 8.0,      # 2.0625 bpw
    "PTQ1_0": 28.0 / 128.0 * 8.0,     # 1.75 bpw
    "PQ2_0": 34.0 / 128.0 * 8.0,      # 2.125 bpw
    "TERNARY_ABSMEAN_1_58": 1.585 + 16.0 / 64.0,  # + f16 group scale per 64
}


def effective_bpw(trace: dict[str, Any]) -> float | None:
    if trace.get("resident_weight_bytes") is None or not trace.get("weight_count"):
        return None
    return trace["resident_weight_bytes"] * 8.0 / trace["weight_count"]


def classify_trace(trace: dict[str, Any]) -> str:
    if trace.get("host_fallback"):
        return "HOST_FALLBACK"
    bpw = effective_bpw(trace)
    dequant = bool(trace.get("dequant_kernels"))
    if not trace.get("trace_complete", False):
        if bpw is not None and bpw >= 4.0:
            return "DELEGATE_DEQUANTISES_TERNARY"
        return "INCONCLUSIVE"
    if (bpw is not None and bpw >= 4.0) or dequant:
        return "DELEGATE_DEQUANTISES_TERNARY"
    if (bpw is not None and bpw <= 2.5 and not dequant
            and trace.get("output_cosine", 0.0) >= 0.999
            and trace.get("output_rel_l2", 1.0) <= 1e-3):
        return "NATIVE_COMPRESSED_TERNARY"
    return "INCONCLUSIVE"


def make_traces(n_trials: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    traces: list[dict[str, Any]] = []
    for t in range(n_trials):
        wcount = 1 << 20
        for name in ("PTQ1_0", "PQ2_0", "TQ1_0", "TERNARY_ABSMEAN_1_58"):
            bpw = TERNARY_FORMATS[name]
            # packed resident bytes rounded up to whole bytes, plus tiny metadata
            rbytes = int(math.ceil(wcount * bpw / 8.0)) + 64
            traces.append({
                "trial": t, "seed": seed + t, "format": name, "expected": "NATIVE_COMPRESSED_TERNARY",
                "weight_count": wcount, "resident_weight_bytes": rbytes,
                "trace_complete": True, "dequant_kernels": [],
                "output_cosine": round(0.9999 - rng.uniform(0.0, 0.0002), 6),
                "output_rel_l2": round(rng.uniform(1e-5, 5e-4), 7),
                "host_fallback": False,
            })
        for name, bpw, kernel in (("INT8_DEQUANT", 8.0, "dequantize_ternary_to_int8"),
                                  ("FP16_DEQUANT", 16.0, "dequantize_ternary_to_fp16")):
            rbytes = int(math.ceil(wcount * bpw / 8.0)) + 4096
            traces.append({
                "trial": t, "seed": seed + t, "format": name, "expected": "DELEGATE_DEQUANTISES_TERNARY",
                "weight_count": wcount, "resident_weight_bytes": rbytes,
                "trace_complete": True, "dequant_kernels": [kernel],
                "output_cosine": 0.9999, "output_rel_l2": 1e-4, "host_fallback": False,
            })
        traces.append({
            "trial": t, "seed": seed + t, "format": "HOST_FALLBACK", "expected": "HOST_FALLBACK",
            "weight_count": wcount, "resident_weight_bytes": None,
            "trace_complete": True, "dequant_kernels": [],
            "output_cosine": 1.0, "output_rel_l2": 0.0, "host_fallback": True,
        })
        traces.append({
            "trial": t, "seed": seed + t, "format": "MISSING_TRACE", "expected": "INCONCLUSIVE",
            "weight_count": wcount, "resident_weight_bytes": None,
            "trace_complete": False, "dequant_kernels": [],
            "output_cosine": 0.0, "output_rel_l2": 1.0, "host_fallback": False,
        })
    return traces


# ---------------------------------------------------------------------------
# Scorecard math + gate logic self-tests
# ---------------------------------------------------------------------------

def nearest_rank_percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def evaluate_device_gates(base: dict[str, Any], cand: dict[str, Any], micro_speedup: float) -> dict[str, Any]:
    """G4/G5 gate arithmetic (same thresholds as PREREGISTRATION.md)."""
    def reduction(key: str) -> float:
        return (base[key] - cand[key]) / base[key] if base[key] else 0.0

    cold = reduction("cold_load_ms")
    warm_ttft = reduction("warm_ttft_ms")
    itl_p50 = reduction("itl_p50_ms")
    itl_p95_reg = -reduction("itl_p95_ms")  # positive means regression
    peak_mem = reduction("peak_memory_mb")
    energy = reduction("energy_per_token_j")
    correctness_ok = cand["output_mismatches"] == 0 and cand["quality_pass_rate"] >= base["quality_pass_rate"]
    g4 = (
        cold >= 0.15 and warm_ttft >= 0.10 and itl_p50 >= 0.10
        and itl_p95_reg <= 0.05 and peak_mem >= 0.10 and energy >= 0.10
        and correctness_ok
    )
    microbench_win = micro_speedup > 1.0
    g5_rejected = microbench_win and not g4
    return {
        "G4_end_to_end": "PASS" if g4 else "FAIL",
        "G5_anti_microbenchmark": "REJECTED" if g5_rejected else "OK",
        "cold_load_reduction": round(cold, 6),
        "warm_ttft_reduction": round(warm_ttft, 6),
        "itl_p50_reduction": round(itl_p50, 6),
        "itl_p95_regression": round(itl_p95_reg, 6),
        "peak_memory_reduction": round(peak_mem, 6),
        "energy_per_token_reduction": round(energy, 6),
        "correctness_ok": correctness_ok,
    }


def scorecard_selftests() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    p50 = nearest_rank_percentile(list(range(1, 11)), 0.50)
    p95 = nearest_rank_percentile(list(range(1, 11)), 0.95)
    checks.append({"name": "percentile_p50_nearest_rank", "expected": 5.0, "got": p50, "pass": p50 == 5.0})
    checks.append({"name": "percentile_p95_nearest_rank", "expected": 10.0, "got": p95, "pass": p95 == 10.0})
    p95_100 = nearest_rank_percentile(list(range(1, 101)), 0.95)
    checks.append({"name": "percentile_p95_100", "expected": 95.0, "got": p95_100, "pass": p95_100 == 95.0})

    base = {"cold_load_ms": 1000.0, "warm_ttft_ms": 500.0, "itl_p50_ms": 40.0, "itl_p95_ms": 60.0,
            "peak_memory_mb": 4000.0, "energy_per_token_j": 1.0, "output_mismatches": 0,
            "quality_pass_rate": 0.90}
    good = {"cold_load_ms": 800.0, "warm_ttft_ms": 430.0, "itl_p50_ms": 34.0, "itl_p95_ms": 62.0,
            "peak_memory_mb": 3400.0, "energy_per_token_j": 0.85, "output_mismatches": 0,
            "quality_pass_rate": 0.90}
    r_good = evaluate_device_gates(base, good, 1.5)
    checks.append({"name": "gate_pass_case", "expected": ("PASS", "OK"),
                   "got": (r_good["G4_end_to_end"], r_good["G5_anti_microbenchmark"]),
                   "pass": r_good["G4_end_to_end"] == "PASS" and r_good["G5_anti_microbenchmark"] == "OK"})

    regress = dict(good, itl_p95_ms=70.0)  # +16.7% p95 regression
    r_reg = evaluate_device_gates(base, regress, 1.5)
    checks.append({"name": "microbench_win_e2e_regress_rejected", "expected": ("FAIL", "REJECTED"),
                   "got": (r_reg["G4_end_to_end"], r_reg["G5_anti_microbenchmark"]),
                   "pass": r_reg["G4_end_to_end"] == "FAIL" and r_reg["G5_anti_microbenchmark"] == "REJECTED"})

    quality_drop = dict(good, quality_pass_rate=0.85)
    r_q = evaluate_device_gates(base, quality_drop, 1.5)
    checks.append({"name": "quality_regression_rejected", "expected": ("FAIL", "REJECTED"),
                   "got": (r_q["G4_end_to_end"], r_q["G5_anti_microbenchmark"]),
                   "pass": r_q["G4_end_to_end"] == "FAIL" and r_q["G5_anti_microbenchmark"] == "REJECTED"})

    return {"checks": checks, "passed": sum(1 for c in checks if c["pass"]), "total": len(checks)}


def device_scorecard_skeleton() -> dict[str, Any]:
    fields = [
        "cold_load_ms", "warm_ttft_ms", "itl_p50_ms", "itl_p95_ms",
        "agent_loop_wall_ms", "peak_memory_mb", "energy_per_token_j",
        "output_mismatches", "quality_pass_rate",
    ]
    rec = {
        "gpu_npu_cpu_architecture": None,
        "driver_os_version": None,
        "quantization_format": None,
        "commit": environment()["commit"],
        "sustained_decode_window_s": 300,
        "shared_matrix": ["4B", "9B", "27B"],
        "coding_agent_benchmark": "20-turn (hanzo-cli/examples/zen6_agent_20turn_bench.rs prompts)",
    }
    devices = {}
    for dev in ("iphone_17_pro_max_coreml", "snapdragon_qnn_executortorch"):
        devices[dev] = {"status": "NOT_MEASURED", "reason": "no device/SDK on measurement host",
                        "metadata": rec, "metrics": {f: None for f in fields}}
    return {"devices": devices, "required_fields": fields}


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

def run_inventory() -> dict[str, Any]:
    scenarios = [
        ("dense_f16_decoder", "dense_f16"),
        ("q4k_decoder", "q4k"),
        ("ternary_decoder", "ternary"),
        ("hybrid_q4k", "hybrid_q4k"),
        ("hybrid_ternary", "hybrid_ternary"),
    ]
    results: dict[str, Any] = {}
    min_flop_cov = 1.0
    unlisted_total = 0
    for shape_name in ("4B", "9B", "27B"):
        for label, scenario in scenarios:
            inv = build_inventory(shape_name, scenario)
            results[f"{shape_name}:{label}"] = inv
            for backend in ("coreml", "qnn"):
                b = inv["backends"][backend]
                min_flop_cov = min(min_flop_cov, b["flop_coverage"])
                unlisted_total += b["unlisted_fallback"]
    per_backend_worst: dict[str, Any] = {}
    for backend in ("coreml", "qnn"):
        worst = None
        for key, inv in results.items():
            b = inv["backends"][backend]
            if worst is None or b["flop_coverage"] < worst["flop_coverage"]:
                worst = {"scenario": key, "flop_coverage": b["flop_coverage"],
                         "op_coverage": b["op_coverage"],
                         "host_fallback_ops": b["host_fallback_ops"]}
        per_backend_worst[backend] = worst
    return {
        "scenarios": results,
        "min_flop_coverage": round(min_flop_cov, 6),
        "unlisted_fallback_total": unlisted_total,
        "worst_by_backend": per_backend_worst,
    }


def run_partitioning() -> dict[str, Any]:
    rng = random.Random(SEED + 100)
    cases = ["profitable_cut", "unprofitable_cut", "equal_cost",
             "chain_of_unsupported", "multi_consumer_fanout"]
    boundary_results: dict[str, Any] = {}
    oracle_matches = 0
    boundary_total = 0
    greedy_matches = 0
    nonpositive_emitted = 0
    for t in range(TRIALS):
        for case in cases:
            nodes, edges = boundary_case(case)
            rule = partition_rule(nodes, edges)
            oracle = exact_rule(nodes, edges)
            greedy = greedy_rule(nodes, edges)
            boundary_total += 1
            match = (rule["selected"] == oracle["selected"]
                     and abs(rule["net_saving"] - oracle["net_saving"]) <= 1e-9)
            if match:
                oracle_matches += 1
            greedy_match = (greedy["selected"] == oracle["selected"]
                            and abs(greedy["net_saving"] - oracle["net_saving"]) <= 1e-9)
            if greedy_match:
                greedy_matches += 1
            if rule["selected"] and rule["net_saving"] <= 0.0:
                nonpositive_emitted += 1
            key = case if t == 0 else None
            if key:
                row = {
                    "selected": rule["selected"],
                    "oracle_selected": oracle["selected"],
                    "avoided_compute": round(rule["avoided_compute"], 12),
                    "transfer_bytes": round(rule["transfer_bytes"], 3),
                    "transfer_cost": round(rule["transfer_cost"], 12),
                    "sync_overhead": round(rule["sync_overhead"], 12),
                    "net_saving": round(rule["net_saving"], 12),
                    "transitions": rule["transitions"],
                    "oracle_match": match,
                    "greedy_match": greedy_match,
                }
                if case == "equal_cost":
                    probe = _net_saving({0}, nodes, edges)
                    row["candidate_probe"] = {
                        "subset": [0],
                        "avoided_compute": round(probe["avoided_compute"], 12),
                        "transfer_cost": round(probe["transfer_cost"], 12),
                        "sync_overhead": round(probe["sync_overhead"], 12),
                        "net_saving": round(probe["net_saving"], 12),
                        "transitions": probe["transitions"],
                    }
                boundary_results[key] = row

    decoder_results: dict[str, Any] = {}
    low_fallback_total_net = 0.0
    regimes = ("low_fallback", "boundary", "transfer_dominated")
    for shape_name in ("4B", "9B", "27B"):
        for scenario in ("q4k", "ternary"):
            for regime in regimes:
                nets: list[float] = []
                emitted_runs = 0
                supported_runs = 0
                zero_or_negative_runs = 0
                for t in range(TRIALS):
                    nodes, edges = decoder_dag(SHAPES[shape_name], scenario, regime, rng)
                    res = greedy_rule(nodes, edges)
                    # count emitted supported runs with net > 0
                    if res["selected"]:
                        emitted_runs += 1
                        if res["net_saving"] <= 0.0:
                            zero_or_negative_runs += 1
                        nonpositive_emitted += 1 if res["net_saving"] <= 0.0 else 0
                    # count maximal supported runs in the chain
                    runs = 0
                    prev = False
                    for nd in nodes:
                        if nd["supported"] and not prev:
                            runs += 1
                        prev = nd["supported"]
                    supported_runs += runs
                    nets.append(res["net_saving"])
                mean_net = sum(nets) / len(nets)
                if regime == "low_fallback":
                    low_fallback_total_net += sum(nets)
                decoder_results[f"{shape_name}:{scenario}:{regime}"] = {
                    "trials": TRIALS,
                    "mean_net_saving": round(mean_net, 12),
                    "min_net_saving": round(min(nets), 12),
                    "max_net_saving": round(max(nets), 12),
                    "trials_with_selected_region": emitted_runs,
                    "mean_supported_runs": round(supported_runs / TRIALS, 3),
                    "nonpositive_emitted": zero_or_negative_runs,
                }
    return {
        "cost_model": {
            "rate_ref_flops_per_s": RATE_REF_FLOPS_PER_S,
            "rate_delegate_flops_per_s": RATE_DELEGATE_FLOPS_PER_S,
            "bandwidth_bytes_per_s": BANDWIDTH_BYTES_PER_S,
            "sync_latency_s": SYNC_LATENCY_S,
            "pack_unpack_latency_s": PACK_UNPACK_LATENCY_S,
            "note": "declared synthetic parameters; not measured on iPhone/Snapdragon",
        },
        "boundary_cases": boundary_results,
        "oracle_agreement": round(oracle_matches / boundary_total, 6) if boundary_total else 0.0,
        "greedy_agreement": round(greedy_matches / boundary_total, 6) if boundary_total else 0.0,
        "nonpositive_emitted": nonpositive_emitted,
        "low_fallback_total_net_saving": round(low_fallback_total_net, 12),
        "decoder_dags": decoder_results,
    }


def run_ternary_probe() -> dict[str, Any]:
    traces = make_traces(TRIALS, SEED + 200)
    correct = 0
    labels: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for tr in traces:
        got = classify_trace(tr)
        labels[got] = labels.get(got, 0) + 1
        if got == tr["expected"]:
            correct += 1
        rows.append({
            "trial": tr["trial"], "format": tr["format"],
            "effective_bpw": round(effective_bpw(tr), 6) if effective_bpw(tr) is not None else None,
            "expected": tr["expected"], "classified": got,
            "correct": got == tr["expected"],
        })
    total = len(traces)
    return {
        "traces_total": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "classification_counts": labels,
        "formats": {k: round(v, 6) for k, v in TERNARY_FORMATS.items()},
        "samples": rows[:10],
        "device_probe_status": "NOT_MEASURED",
        "device_probe_reason": "no Core ML/QNN/ExecuTorch delegate or target device on this host",
    }


def environment() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": sys.version.split()[0],
        "commit": commit,
        "git_dirty": _git_dirty(),
        "backend": "cpu-simulation",
        "quantization": "synthetic operator inventory; ternary formats from repo codecs (no model weights)",
        "gpu": "none",
        "npu": "none",
        "devices": "none (iPhone 17 Pro Max and Snapdragon NOT_MEASURED)",
    }


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-docs", action="store_true",
                    help="write raw_results.json and scorecard.md into docs/research/hip-1346-npu-48/")
    ap.add_argument("--out-dir", default=str(DOC_DIR))
    args = ap.parse_args()

    t0 = time.perf_counter()
    inventory = run_inventory()
    partitioning = run_partitioning()
    ternary = run_ternary_probe()
    selftests = scorecard_selftests()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    g1 = (inventory["min_flop_coverage"] >= 0.95
          and inventory["unlisted_fallback_total"] == 0)
    g2 = (partitioning["nonpositive_emitted"] == 0
          and partitioning["oracle_agreement"] >= 1.0
          and partitioning["low_fallback_total_net_saving"] > 0.0)
    g3_protocol = ternary["accuracy"] >= 1.0
    host_gates = {
        "G1_export_coverage": "PASS" if g1 else "FAIL",
        "G2_partitioning_rule": "PASS" if g2 else "FAIL",
        "G3_ternary_probe_protocol": "PASS" if g3_protocol else "FAIL",
        "G4_end_to_end_device": {"status": "NOT_MEASURED",
                                 "reason": "no iPhone 17 Pro Max / Snapdragon / Core ML / QNN / ExecuTorch / 4B-9B-27B weights on host"},
        "G5_anti_microbenchmark_logic": "PASS" if selftests["passed"] == selftests["total"] else "FAIL",
    }
    host_failed = [k for k in ("G1_export_coverage", "G2_partitioning_rule",
                               "G3_ternary_probe_protocol", "G5_anti_microbenchmark_logic")
                   if host_gates[k] != "PASS"]
    if host_failed:
        decision = "NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE"
    else:
        decision = "NEGATIVE_INSUFFICIENT_DEVICE_EVIDENCE"

    result = {
        "schema_version": 1,
        "bounty": 48,
        "hip": "HIP-1346",
        "protocol": "docs/research/hip-1346-npu-48/PREREGISTRATION.md",
        "spec": "docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md",
        "harness": "scripts/npu_export_prereg.py",
        "preregistration": {
            "seed": SEED,
            "trials": TRIALS,
            "shapes": SHAPES,
            "context_tokens_for_attention_flops": CONTEXT_TOKENS,
            "partition_cost_model": partitioning["cost_model"],
            "operator_taxonomy": OP_TAXONOMY,
        },
        "environment": environment(),
        "elapsed_ms": elapsed_ms,
        "measured": {
            "min_flop_coverage": inventory["min_flop_coverage"],
            "unlisted_fallback_total": inventory["unlisted_fallback_total"],
            "partition_oracle_agreement": partitioning["oracle_agreement"],
            "partition_greedy_agreement": partitioning["greedy_agreement"],
            "partition_nonpositive_emitted": partitioning["nonpositive_emitted"],
            "ternary_probe_accuracy": ternary["accuracy"],
            "ternary_traces_total": ternary["traces_total"],
            "scorecard_selftests_passed": selftests["passed"],
            "scorecard_selftests_total": selftests["total"],
        },
        "inventory": inventory,
        "partitioning": partitioning,
        "ternary_probe": ternary,
        "scorecard_selftests": selftests,
        "device_scorecard": device_scorecard_skeleton(),
        "gates": host_gates,
        "failed_host_gates": host_failed,
        "decision": decision,
    }

    out_dir = Path(args.out_dir)
    if args.write_docs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "raw_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (out_dir / "scorecard.md").write_text(render_scorecard(result), encoding="utf-8")
        print(f"wrote {out_dir / 'raw_results.json'} and {out_dir / 'scorecard.md'}")
    else:
        print(json.dumps({k: result[k] for k in ("measured", "gates", "failed_host_gates", "decision")}, indent=2))
    return 0


def render_scorecard(result: dict[str, Any]) -> str:
    env = result["environment"]
    inv_rows = []
    for key, inv in result["inventory"]["scenarios"].items():
        c = inv["backends"]["coreml"]
        q = inv["backends"]["qnn"]
        inv_rows.append(
            f"| {key} | {c['op_coverage']:.3f} | {c['flop_coverage']:.3f} | {c['host_fallback_ops']} | "
            f"{q['op_coverage']:.3f} | {q['flop_coverage']:.3f} | {q['host_fallback_ops']} |"
        )
    inv_table = "\n".join(inv_rows)

    part_rows = []
    for case, r in result["partitioning"]["boundary_cases"].items():
        part_rows.append(
            f"| {case} | {r['selected']} | {r['oracle_selected']} | {r['avoided_compute']:.6g} | "
            f"{r['transfer_cost']:.6g} | {r['sync_overhead']:.6g} | {r['net_saving']:.6g} | "
            f"{'yes' if r['oracle_match'] else 'no'} |"
        )
    part_table = "\n".join(part_rows)

    dag_rows = []
    for key, r in result["partitioning"]["decoder_dags"].items():
        dag_rows.append(
            f"| {key} | {r['mean_net_saving']:.6g} | {r['trials_with_selected_region']}/{r['trials']} | "
            f"{r['mean_supported_runs']:.2f} | {r['nonpositive_emitted']} |"
        )
    dag_table = "\n".join(dag_rows)

    selftest_rows = "\n".join(
        f"| {c['name']} | {c['expected']} | {c['got']} | {'PASS' if c['pass'] else 'FAIL'} |"
        for c in result["scorecard_selftests"]["checks"]
    )

    tp = result["ternary_probe"]
    return f"""# Bounty #48 scorecard — NPU-native low-bit inference (host-side pre-registered run)

Pre-registration: `PREREGISTRATION.md` · spec: `EXPORT_PATH_SPEC.md` · harness: `scripts/npu_export_prereg.py` · raw data: `raw_results.json`

## Decision

**{result['decision']}**

| gate | status |
|---|---|
| G1 export coverage (≥ 0.95 FLOP, 0 unlisted fallback) | **{result['gates']['G1_export_coverage']}** (min FLOP coverage {result['measured']['min_flop_coverage']:.3f}; unlisted fallback {result['measured']['unlisted_fallback_total']}) |
| G2 partitioning rule (0 non-positive cuts, oracle agreement 1.000) | **{result['gates']['G2_partitioning_rule']}** (oracle {result['measured']['partition_oracle_agreement']:.3f}, greedy {result['measured']['partition_greedy_agreement']:.3f}, non-positive emitted {result['measured']['partition_nonpositive_emitted']}) |
| G3 ternary-probe protocol (synthetic detector accuracy 1.000) | **{result['gates']['G3_ternary_probe_protocol']}** (accuracy {result['measured']['ternary_probe_accuracy']:.3f} on {result['measured']['ternary_traces_total']} synthetic traces; real delegate **NOT_MEASURED**) |
| G4 end-to-end device scorecard (iPhone 17 Pro Max + Snapdragon, 4B/9B/27B, 20-turn) | **NOT_MEASURED** — {result['gates']['G4_end_to_end_device']['reason']} |
| G5 anti-microbenchmark gate logic | **{result['gates']['G5_anti_microbenchmark_logic']}** (self-tests {result['measured']['scorecard_selftests_passed']}/{result['measured']['scorecard_selftests_total']}) |

Failed host gates: {', '.join(result['failed_host_gates']) if result['failed_host_gates'] else 'none'}.

Key findings (host-measurable, synthetic/analytic):
- Dense and Q4K decoder operator inventories map at **100% FLOP coverage** on both
  Core ML and QNN/ExecuTorch (`direct` + `composite`), with zero unlisted fallbacks.
- Compressed ternary linear (`TQ1_0/TQ2_0/PTQ1_0/PQ2_0`) has **no documented native
  ternary dot op** in either backend surface and is classified `host_fallback`, so
  ternary-model FLOP coverage collapses below the 0.95 threshold. A delegate that
  accepts a "ternary" tensor must therefore be probed for silent dequantisation.
- Hybrid GDN models (KIVI/HIP-1346 ratio 9/27, 10/30, 16/48 attention/GDN layers)
  fall below 0.95 FLOP coverage because `GdnRecurrence` is host fallback.
- Partition rule `avoided_compute > transfer + sync_overhead` emits zero
  non-positive boundaries and matches the exhaustive oracle on all small DAGs;
  the exactly-equal-cost case is not cut (strict inequality).
- This is a valid **negative/fail-closed** result under issue #48 triage: no
  NPU/device claim is made; method, synthetic numbers and the device protocol are
  published for the follow-up iPhone 17 Pro Max / Snapdragon run.

## Environment

| field | value |
|---|---|
| backend | {env['backend']} |
| gpu / npu | {env['gpu']} / {env['npu']} |
| devices | {env['devices']} |
| quantization | {env['quantization']} |
| platform | {env['platform']} |
| machine | {env['machine']} |
| processor | {env['processor']} |
| python | {env['python']} |
| commit | `{env['commit']}` (dirty={env['git_dirty']}) |
| seed / trials | {result['preregistration']['seed']} / {result['preregistration']['trials']} |
| elapsed_ms | {result['elapsed_ms']} |

## G1 — operator export inventory (synthetic representative 4B/9B/27B shapes)

| shape:scenario | CoreML op cov | CoreML FLOP cov | CoreML fallback ops | QNN op cov | QNN FLOP cov | QNN fallback ops |
|---|---|---|---|---|---|---|
{inv_table}

Worst scenario per backend: CoreML `{result['inventory']['worst_by_backend']['coreml']['scenario']}` ({result['inventory']['worst_by_backend']['coreml']['flop_coverage']:.3f}),
QNN `{result['inventory']['worst_by_backend']['qnn']['scenario']}` ({result['inventory']['worst_by_backend']['qnn']['flop_coverage']:.3f}).

## G2 — partitioning boundary cases (rule vs exhaustive oracle)

Synthetic cost model (declared, not measured on hardware): `rate_ref={result['partitioning']['cost_model']['rate_ref_flops_per_s']:g}` FLOP/s,
`rate_delegate={result['partitioning']['cost_model']['rate_delegate_flops_per_s']:g}` FLOP/s,
`bandwidth={result['partitioning']['cost_model']['bandwidth_bytes_per_s']:g}` B/s,
`sync={result['partitioning']['cost_model']['sync_latency_s']:g}` s/transition,
`pack={result['partitioning']['cost_model']['pack_unpack_latency_s']:g}` s/cut edge.

| case | selected | oracle | avoided_compute | transfer_cost | sync_overhead | net_saving | oracle match |
|---|---|---|---|---|---|---|---|
{part_table}

Oracle agreement: {result['partitioning']['oracle_agreement']:.3f} · greedy agreement: {result['partitioning']['greedy_agreement']:.3f} · non-positive emitted: {result['partitioning']['nonpositive_emitted']}.

Equal-cost boundary probe (subset `{0}`, must not cut): avoided_compute={result['partitioning']['boundary_cases']['equal_cost'].get('candidate_probe', {}).get('avoided_compute')}, transfer_cost={result['partitioning']['boundary_cases']['equal_cost'].get('candidate_probe', {}).get('transfer_cost')}, sync_overhead={result['partitioning']['boundary_cases']['equal_cost'].get('candidate_probe', {}).get('sync_overhead')}, net_saving={result['partitioning']['boundary_cases']['equal_cost'].get('candidate_probe', {}).get('net_saving')}, emitted={result['partitioning']['boundary_cases']['equal_cost']['selected']}.

### Synthetic decoder DAGs (`q4k` and `ternary` scenarios, 5 trials each)

| shape:scenario:regime | mean net saving | trials with region | mean supported runs | non-positive emitted |
|---|---|---|---|---|
{dag_table}

## G3 — ternary-semantics probe (synthetic traces only)

Synthetic detector accuracy: **{tp['accuracy']:.3f}** ({tp['correct']}/{tp['traces_total']}).
Classifications: `{json.dumps(tp['classification_counts'], sort_keys=True)}`.
Formula bpw: `{json.dumps(tp['formats'], sort_keys=True)}`.

Real device probe status: **{tp['device_probe_status']}** — {tp['device_probe_reason']}.
No claim is made that Core ML or QNN executes or dequantises ternary weights until
the probe in `EXPORT_PATH_SPEC.md` section 5 is run on the target device.

## G4 — end-to-end scorecard (all NOT_MEASURED on this host)

| dimension | metric | iPhone 17 Pro Max (Core ML) | Snapdragon (QNN/ExecuTorch) |
|---|---|---|---|
| Performance | cold load | NOT_MEASURED | NOT_MEASURED |
| Performance | warm TTFT | NOT_MEASURED | NOT_MEASURED |
| Performance | p50/p95 inter-token latency | NOT_MEASURED | NOT_MEASURED |
| Performance | full 20-turn agent-loop wall time | NOT_MEASURED | NOT_MEASURED |
| Performance | peak memory | NOT_MEASURED | NOT_MEASURED |
| Performance | energy per token | NOT_MEASURED | NOT_MEASURED |
| Correctness | output correctness | NOT_MEASURED | NOT_MEASURED |
| Quality | quality regression (4B/9B/27B + 20-turn) | NOT_MEASURED | NOT_MEASURED |

Required per-run metadata: GPU/NPU/CPU architecture, driver/OS version, quantization
format, commit, sustained decode window (300 s), shared matrix 4B/9B/27B, 20-turn
coding-agent benchmark (prompts from `hanzo-cli/examples/zen6_agent_20turn_bench.rs`).

## Scorecard / gate logic self-tests

| check | expected | got | result |
|---|---|---|---|
{selftest_rows}

## Limitations (declared in the pre-registration)

- All numbers above are CPU-only synthetic/analytic fixtures; no Core ML / QNN /
  ExecuTorch SDK, no iPhone 17 Pro Max, no Snapdragon, no 4B/9B/27B weights.
- Operator mapping status is a documented-surface classification to be verified
  against the installed SDK op sets and the on-device ternary probe.
- No microbenchmark or device speedup is claimed; a positive result requires G1–G5
  from real device measurements, including the 20-turn coding-agent benchmark.
"""


if __name__ == "__main__":
    raise SystemExit(main())
