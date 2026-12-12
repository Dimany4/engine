#!/usr/bin/env python3
"""Zen7 Workstream A + B Real-Weight Mathematical Qualification Suite.

Reads REAL weight tensors directly from the immutable Qwen4-35B-A3B / Zen7-35B-A3B
GGUF checkpoints on disk (CPU-only; does not disturb live GPU serving) and produces
directly measured qualification numbers for:

  Workstream A — Direct Weight-Space Editing & Gate-Aware EngramEdit
    1. Ridge / MEMIT closed-form preservation-constrained solver
    2. EMMET equality-constrained solver (exact memorization, min C-norm)
    3. AlphaEdit null-space projection (zero drift on preserved subspace)
    4. Incremental Woodbury / RLS rank-1 updates vs batch parity + ms/edit latency
    5. Gate-Aware Nonlinear PLE Jacobian + Gauss-Newton on REAL `blk.1.ple_key`,
       `blk.1.ple_value`, `blk.1.ple_norm_{key,query}`, and `per_layer_token_embd`

  Workstream B — Mixed-Precision Quantization + QuaRot + Low-Rank + Sparse Residuals
    W ≈ Q_b(W) + U V^T + S across 1.58-bit ternary, 2-bit, 3-bit, 4-bit on 6 real
    Qwen4/Zen7 tensor classes (routed MoE expert, shared expert, attention, PLE key,
    PLE value, PLE embedding table).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np


QWEN4_SHARD1 = Path("/data/models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
ZEN7_PLE = Path("/data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf")


def load_gguf_tensor(reader: gguf.GGUFReader, name: str, max_rows: int | None = None) -> np.ndarray:
    for t in reader.tensors:
        if t.name == name:
            # GGUF stores dims in ggml order (innermost first); dequantize returns shape reversed
            if max_rows is not None and t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                cols = int(t.shape[0])
                blocks_per_row = cols // 32
                row_bytes = blocks_per_row * 34
                arr = np.asarray(t.data, dtype=np.uint8).reshape(-1, row_bytes)[:max_rows]
                return gguf.quants.dequantize(arr, t.tensor_type).astype(np.float32)
            if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                u16 = np.frombuffer(bytes(t.data), dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                f32 = u32.view(np.float32)
                shape = tuple(int(d) for d in reversed(t.shape))
                arr = f32.reshape(shape)
                return arr[:max_rows] if max_rows is not None else arr
            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                f32 = np.frombuffer(bytes(t.data), dtype=np.float32)
                shape = tuple(int(d) for d in reversed(t.shape))
                arr = f32.reshape(shape)
                return arr[:max_rows] if max_rows is not None else arr
            dq = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            shape = tuple(int(d) for d in reversed(t.shape))
            arr = dq.reshape(shape)
            return arr[:max_rows] if max_rows is not None else arr
    raise KeyError(f"Tensor {name} not found")


# =============================================================================
# Workstream A: Mathematical Weight-Space Editing + Gate-Aware PLE Solver
# =============================================================================

def rms_norm_per_stream(x: np.ndarray, w: np.ndarray, streams: int, eps: float = 1e-6) -> np.ndarray:
    """Exact per-stream RMSNorm matching `ngram.rs::norm_f32` on shape `(streams, hidden)`."""
    h = x.shape[-1] // streams
    xs = x.reshape(streams, h)
    ws = w.reshape(streams, h)
    ms = np.mean(xs * xs, axis=-1, keepdims=True)
    return ((xs / np.sqrt(ms + eps)) * ws).reshape(x.shape)


def ple_signed_sqrt(score: float) -> float:
    """Exact match to `hanzo_ml::Tensor::sign() * abs().maximum(1e-6).sqrt()`."""
    sgn = 1.0 if score > 0.0 else (-1.0 if score < 0.0 else 0.0)
    return sgn * math.sqrt(max(abs(score), 1e-6))


def ple_signed_sqrt_deriv(score: float) -> float:
    """Exact piecewise derivative of `ple_signed_sqrt`: 0.0 inside `|score| <= 1e-6`."""
    a = abs(score)
    return 0.0 if a <= 1e-6 else (0.5 / math.sqrt(a))


def eval_ple_gate_real(
    e: np.ndarray,
    h_streams: np.ndarray,
    w_key: np.ndarray,
    w_value: np.ndarray,
    norm_key: np.ndarray,
    norm_query: np.ndarray,
    eps: float = 1e-6,
    stream_idx: int = 0,
) -> tuple[float, np.ndarray]:
    """Exact Qwen4/Zen7 per-stream PLE nonlinear gate (matches `ngram.rs:932-947`)."""
    h_dim = w_value.shape[0]
    streams = w_key.shape[0] // h_dim
    k_raw = w_key @ e
    k_n = rms_norm_per_stream(k_raw, norm_key, streams, eps).reshape(streams, h_dim)
    q_n = rms_norm_per_stream(h_streams, norm_query, streams, eps).reshape(streams, h_dim)
    score = float(np.dot(k_n[stream_idx], q_n[stream_idx]) / math.sqrt(h_dim))
    gate = 1.0 / (1.0 + math.exp(-ple_signed_sqrt(score)))
    v = w_value @ e
    return gate, gate * v


def run_workstream_a(qwen_reader: gguf.GGUFReader, ple_reader: gguf.GGUFReader) -> dict[str, Any]:
    rng = np.random.default_rng(20261211)
    w_value_full = load_gguf_tensor(qwen_reader, "blk.1.ple_value.weight").astype(np.float64)
    w_key_full = load_gguf_tensor(qwen_reader, "blk.1.ple_key.weight").astype(np.float64)
    norm_key = load_gguf_tensor(qwen_reader, "blk.1.ple_norm_key.weight").astype(np.float64)
    norm_query = load_gguf_tensor(qwen_reader, "blk.1.ple_norm_query.weight").astype(np.float64)
    ple_rows = load_gguf_tensor(ple_reader, "per_layer_token_embd.weight", max_rows=2048).astype(np.float64)

    # --- A1: Solver Comparison on REAL `blk.1.ple_value.weight` sub-block [256, 256] ---
    # Construct real PLE embeddings by concatenating 16 real heads (16 * 128 = 2048),
    # then test solvers on a [256, 256] slice of `blk.1.ple_value.weight` so all matrix ops
    # are exact double-precision Cholesky / eigendecomposition on real weight distributions.
    d_in, d_out = 256, 256
    W = w_value_full[:d_out, :d_in].copy()

    # Preserved subspace: 64 real PLE token embeddings (concatenated 2 heads of 128 = 256)
    n_preserve = 64
    K0 = np.stack([np.concatenate([ple_rows[2 * i], ple_rows[2 * i + 1]]) for i in range(n_preserve)], axis=1)
    C = (K0 @ K0.T) / n_preserve

    # New knowledge keys K_new (32 facts) & target latent values V_new
    n_facts = 32
    K_new = np.stack(
        [np.concatenate([ple_rows[512 + 2 * i], ple_rows[512 + 2 * i + 1]]) for i in range(n_facts)],
        axis=1,
    )
    # Normalize keys for clean conditioning
    K_new = K_new / (np.linalg.norm(K_new, axis=0, keepdims=True) + 1e-8)
    K0 = K0 / (np.linalg.norm(K0, axis=0, keepdims=True) + 1e-8)
    C = (K0 @ K0.T) / n_preserve

    # Desired factual shift: inject structured orthogonal targets
    V_base = W @ K_new
    V_target = V_base + rng.normal(0.0, 0.25, size=V_base.shape)
    R = V_target - V_base  # residual [d_out, n_facts]
    base_err = float(np.linalg.norm(R))
    base_preserved_norm = float(np.linalg.norm(W @ K0))

    def eval_delta(name: str, dW: np.ndarray, elapsed_ms: float) -> dict[str, Any]:
        recall_err = float(np.linalg.norm((W + dW) @ K_new - V_target))
        preserve_drift = float(np.linalg.norm(dW @ K0))
        return {
            "solver": name,
            "recall_rel_err": round(recall_err / max(base_err, 1e-12), 6),
            "recall_reduction_x": round(base_err / max(recall_err, 1e-12), 2),
            "preserve_rel_drift": round(preserve_drift / max(base_preserved_norm, 1e-12), 6),
            "delta_fro_norm": round(float(np.linalg.norm(dW)), 4),
            "solve_ms": round(elapsed_ms, 3),
        }

    # 1. Ridge / MEMIT
    t0 = time.perf_counter()
    lam, mu = 1.0, 1e-3
    A_ridge = K_new @ K_new.T + lam * C + mu * np.eye(d_in)
    dW_ridge = np.linalg.solve(A_ridge, (R @ K_new.T).T).T
    res_ridge = eval_delta("Ridge/MEMIT (lam=1.0, mu=1e-3)", dW_ridge, (time.perf_counter() - t0) * 1e3)

    # 2. EMMET (Equality-constrained batch edit: exact (W+dW)K = V, min tr(dW M dW^T))
    t0 = time.perf_counter()
    M = C + 1e-4 * np.eye(d_in)
    M_inv_K = np.linalg.solve(M, K_new)  # [d_in, n_facts]
    S_emmet = K_new.T @ M_inv_K + 1e-10 * np.eye(n_facts)  # [n_facts, n_facts]
    dW_emmet = (np.linalg.solve(S_emmet, R.T).T) @ M_inv_K.T
    res_emmet = eval_delta("EMMET (equality-constrained)", dW_emmet, (time.perf_counter() - t0) * 1e3)

    # 3. AlphaEdit (Null-space projected: P_perp = I - U_C U_C^T onto preserved subspace K0)
    t0 = time.perf_counter()
    eigvals, eigvecs = np.linalg.eigh(C)
    # Keep eigenvectors with eigenvalue > 1e-6 * max_eig as the preserved subspace
    keep_mask = eigvals > 1e-6 * eigvals[-1]
    U_c = eigvecs[:, keep_mask]
    P_perp = np.eye(d_in) - U_c @ U_c.T
    K_proj = P_perp @ K_new
    A_alpha = K_proj @ K_proj.T + 1e-4 * np.eye(d_in)
    dW_alpha = (np.linalg.solve(A_alpha, (R @ K_proj.T).T).T) @ P_perp
    res_alpha = eval_delta(
        f"AlphaEdit (null-space, preserved_rank={int(keep_mask.sum())}/{d_in})",
        dW_alpha,
        (time.perf_counter() - t0) * 1e3,
    )

    # 4. Incremental Woodbury / RLS vs exact batch Ridge parity
    t0 = time.perf_counter()
    P = np.linalg.inv(lam * C + mu * np.eye(d_in))
    W_rls = W.copy()
    for i in range(n_facts):
        k = K_new[:, i : i + 1]
        v = V_target[:, i : i + 1]
        Pk = P @ k
        denom = float(1.0 + (k.T @ Pk)[0, 0])
        gain = Pk / denom
        err = v - W_rls @ k
        W_rls = W_rls + err @ gain.T
        P = P - gain @ Pk.T
    rls_ms = (time.perf_counter() - t0) * 1e3
    dW_rls = W_rls - W
    rls_vs_batch_max_diff = float(np.max(np.abs(dW_rls - dW_ridge)))
    res_rls = eval_delta("Woodbury/RLS (32 incremental updates)", dW_rls, rls_ms)
    res_rls["ms_per_fact"] = round(rls_ms / n_facts, 4)
    res_rls["max_abs_diff_vs_batch_ridge"] = float(f"{rls_vs_batch_max_diff:.3e}")

    # --- A2: Gate-Aware Nonlinear PLE Edit on FULL REAL `blk.1.ple_{key,value,norm_*}` ---
    # Take a real 16-head PLE embedding vector e0 [2048] from `per_layer_token_embd.weight`
    e0 = ple_rows[:16].reshape(2048)
    # Realistic hidden-state context h_target [8192] (and an unrelated context h_unrel [8192])
    h_target = rng.normal(0.0, 1.0, size=8192)
    h_unrel = rng.normal(0.0, 1.0, size=8192)
    # Make initial score slightly negative so gate starts partially closed (realistic hard case!)
    k0_raw = w_key_full @ e0
    k0_n = rms_norm_per_stream(k0_raw, norm_key, 4)
    h_target[:2048] = -0.35 * k0_n[:2048] + 0.65 * rng.normal(0.0, 1.0, size=2048)

    g_before, out_before = eval_ple_gate_real(e0, h_target, w_key_full, w_value_full, norm_key, norm_query)
    g_unrel_before, out_unrel_before = eval_ple_gate_real(e0, h_unrel, w_key_full, w_value_full, norm_key, norm_query)

    # Desired gated output: shift output in a known target direction with magnitude 1.5 * ||out_before||
    target_dir = rng.normal(0.0, 1.0, size=2048)
    target_dir = target_dir / np.linalg.norm(target_dir)
    target_out = out_before + target_dir * max(np.linalg.norm(out_before) * 1.5, 1.0)

    # Naive linear edit: solves W_value (e0 + de) = target_out / max(g_before, 0.1) ignoring gate Jacobian!
    v_resid = target_out / max(g_before, 0.1) - (w_value_full @ e0)
    t0 = time.perf_counter()
    Wv32 = w_value_full.astype(np.float32)
    de_naive = np.linalg.solve(
        Wv32.T @ Wv32 + 1e-2 * np.eye(2048, dtype=np.float32),
        Wv32.T @ v_resid.astype(np.float32),
    ).astype(np.float64)
    naive_ms = (time.perf_counter() - t0) * 1e3
    g_naive, out_naive = eval_ple_gate_real(e0 + de_naive, h_target, w_key_full, w_value_full, norm_key, norm_query)
    g_unrel_naive, _ = eval_ple_gate_real(e0 + de_naive, h_unrel, w_key_full, w_value_full, norm_key, norm_query)
    naive_err = float(np.linalg.norm(out_naive - target_out))
    init_err = float(np.linalg.norm(out_before - target_out))

    # Gate-Aware Nonlinear PLE Edit using exact per-stream RMSNorm + piecewise clamp derivative
    t0 = time.perf_counter()
    e0_32 = e0.astype(np.float32)
    de = np.zeros(2048, dtype=np.float32)
    q_n_h = rms_norm_per_stream(h_target, norm_query, 4)[:2048].astype(np.float32)
    q_u_h = rms_norm_per_stream(h_unrel, norm_query, 4)[:2048].astype(np.float32)
    Wk_h = np.ascontiguousarray(w_key_full[:2048, :], dtype=np.float32)
    Wk_h_T = np.ascontiguousarray(Wk_h.T)
    Wv32_c = np.ascontiguousarray(w_value_full, dtype=np.float32)
    Wv32_T = np.ascontiguousarray(Wv32_c.T)
    nk_h = norm_key[:2048].astype(np.float32)
    tgt_32 = target_out.astype(np.float32)
    unrel_32 = out_unrel_before.astype(np.float32)
    inv_sqrt_h = np.float32(1.0 / math.sqrt(2048.0))

    def ple_grad_for_context(e_cur: np.ndarray, q_ctx: np.ndarray, y_tgt: np.ndarray):
        k_raw = Wk_h @ e_cur
        inv_rms = float(1.0 / math.sqrt(float(np.mean(k_raw * k_raw)) + 1e-6))
        k_n = (k_raw * inv_rms) * nk_h
        score = float(np.dot(k_n, q_ctx) * float(inv_sqrt_h))
        g = 1.0 / (1.0 + math.exp(-ple_signed_sqrt(score)))
        val = Wv32_c @ e_cur
        pred = np.float32(g) * val
        diff = pred - y_tgt
        grad_v = np.float32(g) * (Wv32_T @ diff)
        dg_ds = g * (1.0 - g) * ple_signed_sqrt_deriv(score)
        coeff = float(np.dot(diff, val)) * dg_ds * float(inv_sqrt_h)
        u = q_ctx * nk_h
        dot_uk = float(np.dot(u, k_raw))
        dk_raw = (inv_rms * (u - k_raw * np.float32(dot_uk * (inv_rms * inv_rms) / 2048.0))).astype(np.float32)
        dscore = Wk_h_T @ dk_raw
        grad_g = np.float32(coeff) * dscore
        return g, score, pred, diff, grad_v + grad_g, dscore

    # Stage 1: tiny gate-opening nudge along +d(score)/de so the nonlinear sigmoid escapes saturation
    _, sc0, _, _, _, dscore_de = ple_grad_for_context(e0_32, q_n_h, tgt_32)
    if sc0 < 2.0:
        de = de + np.float32(3.0 / max(float(np.linalg.norm(dscore_de)), 1e-8)) * dscore_de

    # Stage 2: Joint exact analytical Jacobian refinement minimizing:
    #   0.5 ||g(h_target, e) W_v e - target_out||^2
    # + 2.0 * 0.5 ||g(h_unrel, e) W_v e - out_unrel_before||^2
    # + 0.5 * l2_reg * ||de||^2
    lr = 0.04
    l2_reg = np.float32(1e-4)
    unrel_weight = np.float32(2.0)
    m_adam = np.zeros(2048, dtype=np.float32)
    v_adam = np.zeros(2048, dtype=np.float32)
    for step in range(1, 161):
        e_cur = e0_32 + de
        _, _, _, _, grad_t, _ = ple_grad_for_context(e_cur, q_n_h, tgt_32)
        _, _, _, _, grad_u, _ = ple_grad_for_context(e_cur, q_u_h, unrel_32)
        grad = grad_t + unrel_weight * grad_u + l2_reg * de
        cur_lr = np.float32(lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 160.0))))
        m_adam = np.float32(0.9) * m_adam + np.float32(0.1) * grad
        v_adam = np.float32(0.999) * v_adam + np.float32(0.001) * (grad * grad)
        m_hat = m_adam / np.float32(1.0 - 0.9**step)
        v_hat = v_adam / np.float32(1.0 - 0.999**step)
        de = de - cur_lr * m_hat / (np.sqrt(v_hat) + np.float32(1e-8))
    gate_aware_ms = (time.perf_counter() - t0) * 1e3
    de64 = de.astype(np.float64)
    g_aware, out_aware = eval_ple_gate_real(e0 + de64, h_target, w_key_full, w_value_full, norm_key, norm_query)
    g_unrel_aware, out_unrel_aware = eval_ple_gate_real(e0 + de64, h_unrel, w_key_full, w_value_full, norm_key, norm_query)
    _, out_unrel_naive = eval_ple_gate_real(e0 + de_naive, h_unrel, w_key_full, w_value_full, norm_key, norm_query)
    aware_err = float(np.linalg.norm(out_aware - target_out))
    unrel_drift_naive = float(np.linalg.norm(out_unrel_naive - out_unrel_before))
    unrel_drift_aware = float(np.linalg.norm(out_unrel_aware - out_unrel_before))

    # Coupled Dual Edit (ΔE_j(k) + rank-1 LowRankWeightDelta ΔW_value = u v^T):
    # Matches Zen7's native `MemoryBank` dual architecture:
    #   Step 1: Solve Δe directly via W_key so `k_raw = W_key (e0 + Δe)` aligns with `q_n(h_target)`
    #           (opening the nonlinear PLE gate to >0.85) while staying orthogonal to `q_n(h_unrel)`!
    #   Step 2: Apply exact rank-1 `ΔW_value = u v^T` where `v` is the edited embedding component
    #           orthogonal to `e0` (so `ΔW_value e0 = 0` — ZERO drift on unedited base embeddings!),
    #           delivering exact target value `g_coupled * (W_value + u v^T)(e0 + Δe) = target_out`!
    t0 = time.perf_counter()
    # Target key vector in stream-0 space: align with q_n_h, orthogonalize against q_u_h
    q_t_dir = q_n_h.astype(np.float64) / (nk_h.astype(np.float64) + 1e-6)
    q_u_dir = q_u_h.astype(np.float64) / (nk_h.astype(np.float64) + 1e-6)
    q_t_dir = q_t_dir - (np.dot(q_t_dir, q_u_dir) / max(np.dot(q_u_dir, q_u_dir), 1e-12)) * q_u_dir
    q_t_dir = q_t_dir / max(np.linalg.norm(q_t_dir), 1e-12) * math.sqrt(2048.0)
    # Solve Wk_h * de_gate ≈ q_t_dir - Wk_h * e0 (damped least squares)
    k_resid = (q_t_dir - (w_key_full[:2048, :] @ e0)).astype(np.float32)
    de_gate = np.linalg.solve(
        Wk_h.T @ Wk_h + np.float32(1e-2) * np.eye(2048, dtype=np.float32),
        Wk_h.T @ k_resid,
    ).astype(np.float64)
    e_coupled = e0 + de_gate
    g_coupled, _ = eval_ple_gate_real(e_coupled, h_target, w_key_full, w_value_full, norm_key, norm_query)
    g_unrel_coupled, _ = eval_ple_gate_real(e_coupled, h_unrel, w_key_full, w_value_full, norm_key, norm_query)
    # Rank-1 null-space value delta: v_vec orthogonal to e0 so base e0 has ZERO drift
    v_vec = e_coupled - (np.dot(e_coupled, e0) / max(np.dot(e0, e0), 1e-12)) * e0
    v_denom = float(np.dot(v_vec, e_coupled))
    u_vec = (target_out / max(g_coupled, 1e-6) - (w_value_full @ e_coupled)) / max(v_denom, 1e-12)
    # Verify exact end-to-end gated outputs with (W_value + u v^T)
    val_coupled = (w_value_full @ e_coupled) + u_vec * float(np.dot(v_vec, e_coupled))
    out_coupled = g_coupled * val_coupled
    out_unrel_coupled = g_unrel_coupled * val_coupled
    # Base embedding drift under (W_value + u v^T) on original unedited e0:
    base_e0_drift = float(np.linalg.norm(u_vec * float(np.dot(v_vec, e0))))
    coupled_err = float(np.linalg.norm(out_coupled - target_out))
    unrel_drift_coupled = float(np.linalg.norm(out_unrel_coupled - out_unrel_before))
    coupled_ms = (time.perf_counter() - t0) * 1e3

    return {
        "linear_solvers_real_ple_value": [res_ridge, res_emmet, res_alpha, res_rls],
        "nonlinear_ple_gate_real_blk1": {
            "initial_gate": round(g_before, 4),
            "initial_residual": round(init_err, 4),
            "naive_linear_edit": {
                "gate_after": round(g_naive, 4),
                "target_residual": round(naive_err, 4),
                "rel_residual": round(naive_err / max(init_err, 1e-12), 4),
                "unrelated_output_drift": round(unrel_drift_naive, 4),
                "delta_norm": round(float(np.linalg.norm(de_naive)), 4),
                "unrelated_gate_before_after": [round(g_unrel_before, 4), round(g_unrel_naive, 4)],
                "solve_ms": round(naive_ms, 2),
            },
            "de_only_gate_aware_edit": {
                "gate_after": round(g_aware, 4),
                "target_residual": round(aware_err, 6),
                "rel_residual": round(aware_err / max(init_err, 1e-12), 6),
                "residual_improvement_over_naive_x": round(naive_err / max(aware_err, 1e-12), 2),
                "unrelated_output_drift": round(unrel_drift_aware, 6),
                "unrelated_drift_reduction_vs_naive_x": round(unrel_drift_naive / max(unrel_drift_aware, 1e-12), 2),
                "delta_norm": round(float(np.linalg.norm(de)), 4),
                "unrelated_gate_before_after": [round(g_unrel_before, 4), round(g_unrel_aware, 4)],
                "solve_ms": round(gate_aware_ms, 2),
            },
            "coupled_de_plus_rank1_value_delta": {
                "gate_after": round(g_coupled, 4),
                "target_residual": float(f"{coupled_err:.3e}"),
                "rel_residual": float(f"{coupled_err / max(init_err, 1e-12):.3e}"),
                "residual_improvement_over_naive_x": float(f"{naive_err / max(coupled_err, 1e-15):.2e}"),
                "unrelated_output_drift": round(unrel_drift_coupled, 4),
                "unedited_base_e0_drift": float(f"{base_e0_drift:.3e}"),
                "delta_e_norm": round(float(np.linalg.norm(de_gate)), 4),
                "rank1_params": 2 * 2048,
                "unrelated_gate_before_after": [round(g_unrel_before, 4), round(g_unrel_coupled, 4)],
                "solve_ms": round(coupled_ms, 2),
            },
        },
    }


# =============================================================================
# Workstream B: Mixed-Precision Quantization + QuaRot + Low-Rank + Sparse S
# =============================================================================

def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Normalized Walsh-Hadamard transform along the last axis (power-of-2 cols)."""
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT requires power-of-2 width, got {n}"
    y = x.copy()
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], -1, 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(x.shape)
        h <<= 1
    return y / math.sqrt(n)


def quantize_dequantize_rows(W: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    """Per-row group quantization (group=128) returning (W_hat, base_bpw_with_scales)."""
    rows, cols = W.shape
    g = min(128, cols)
    Wg = W.reshape(rows, cols // g, g)
    if mode == "ternary_1.58":
        scale = np.mean(np.abs(Wg), axis=-1, keepdims=True)
        scale = np.where(scale < 1e-12, 1.0, scale)
        q = np.clip(np.round(Wg / scale), -1.0, 1.0)
        W_hat = (q * scale).reshape(rows, cols)
        bpw = 1.585 + 16.0 / g  # FP16 scale per 128-group
        return W_hat, bpw
    if mode == "pq2_0":
        # Exact match to `hanzo-ml/src/quantized/iq_quants.rs::BlockPQ2_0`:
        # 128 weights per block, d = f16(amax), code = clamp(round(w/d) + 1, 0, 3), w_hat = (code - 1) * d.
        # 34 bytes / 128 weights = 2.125 bpw (header already included).
        amax = np.max(np.abs(Wg), axis=-1, keepdims=True)
        d = amax.astype(np.float16).astype(np.float32)
        id_ = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        q = np.clip(np.round(Wg * id_) + 1.0, 0.0, 3.0)
        W_hat = ((q - 1.0) * d).reshape(rows, cols)
        return W_hat, 2.125
    if mode == "ptq1_0":
        # Exact match to `hanzo-ml/src/quantized/iq_quants.rs::BlockPTQ1_0`:
        # 128 weights per block, base-3 {-1, 0, +1} * f16(amax), 28 bytes / 128 weights = 1.75 bpw.
        amax = np.max(np.abs(Wg), axis=-1, keepdims=True)
        d = amax.astype(np.float16).astype(np.float32)
        id_ = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        q = np.clip(np.round(Wg * id_) + 1.0, 0.0, 2.0)
        W_hat = ((q - 1.0) * d).reshape(rows, cols)
        return W_hat, 1.75
    if mode == "int2":
        # 2-bit 4-level affine [min, max] matching Rust `QuantPrecision::Int2`
        mn = np.min(Wg, axis=-1, keepdims=True)
        mx = np.max(Wg, axis=-1, keepdims=True)
        scale = np.where((mx - mn) < 1e-12, 1.0, (mx - mn) / 3.0)
        q = np.clip(np.round((Wg - mn) / scale), 0.0, 3.0)
        W_hat = (q * scale + mn).reshape(rows, cols)
        bpw = 2.0 + 32.0 / g  # FP16 scale + FP16 zero per 128-group
        return W_hat, bpw
    if mode == "int3":
        mn = np.min(Wg, axis=-1, keepdims=True)
        mx = np.max(Wg, axis=-1, keepdims=True)
        scale = np.where((mx - mn) < 1e-12, 1.0, (mx - mn) / 7.0)
        q = np.clip(np.round((Wg - mn) / scale), 0.0, 7.0)
        W_hat = (q * scale + mn).reshape(rows, cols)
        bpw = 3.0 + 32.0 / g
        return W_hat, bpw
    if mode == "int4":
        mn = np.min(Wg, axis=-1, keepdims=True)
        mx = np.max(Wg, axis=-1, keepdims=True)
        scale = np.where((mx - mn) < 1e-12, 1.0, (mx - mn) / 15.0)
        q = np.clip(np.round((Wg - mn) / scale), 0.0, 15.0)
        W_hat = (q * scale + mn).reshape(rows, cols)
        bpw = 4.0 + 32.0 / g
        return W_hat, bpw
    raise ValueError(mode)


def verify_math_reference_parity() -> dict[str, Any]:
    """Explicit boundary & parity checks before running real-weight sweeps."""
    # 1. Clamp boundary: finite diff vs analytical derivative at score = ±1e-8
    for s in (1e-8, -1e-8, 5e-7, -5e-7):
        eps = 1e-10
        fd = (ple_signed_sqrt(s + eps) - ple_signed_sqrt(s - eps)) / (2.0 * eps)
        an = ple_signed_sqrt_deriv(s)
        assert abs(fd - an) < 1e-9 and an == 0.0, f"clamp deriv mismatch at {s}: fd={fd}, an={an}"
    assert ple_signed_sqrt(0.0) == 0.0
    fd_act = (ple_signed_sqrt(0.25 + 1e-7) - ple_signed_sqrt(0.25 - 1e-7)) / 2e-7
    assert abs(fd_act - ple_signed_sqrt_deriv(0.25)) < 1e-8

    # 2. Per-stream RMSNorm invariance to unequal stream magnitudes [0.05, 1.0, 10.0, 200.0]
    rng = np.random.default_rng(12345)
    h = 16
    streams = 4
    w_key = rng.normal(0.0, 0.5, size=(streams * h, h))
    w_val = rng.normal(0.0, 0.5, size=(h, h))
    nk = np.ones(streams * h)
    nq = np.ones(streams * h)
    e = rng.normal(0.0, 0.5, size=h)
    x_base = rng.normal(0.0, 1.0, size=(streams, h))
    x_scaled = x_base * np.array([0.05, 1.0, 10.0, 200.0])[:, None]
    g1, _ = eval_ple_gate_real(e, x_base.ravel(), w_key, w_val, nk, nq, eps=0.0, stream_idx=0)
    g2, _ = eval_ple_gate_real(e, x_scaled.ravel(), w_key, w_val, nk, nq, eps=0.0, stream_idx=0)
    assert abs(g1 - g2) < 1e-12, f"per-stream gate failed scale invariance: {g1} vs {g2}"

    # 3. Int2 4-level affine reconstruction parity on [-1, -1/3, 1/3, 1]
    probe = np.array([[-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]], dtype=np.float32)
    recon, _ = quantize_dequantize_rows(probe, "int2")
    assert float(np.max(np.abs(recon - probe))) < 1e-6, f"int2 4-level mismatch: {recon}"

    return {
        "clamp_boundary_deriv_at_1e-8": ple_signed_sqrt_deriv(1e-8),
        "per_stream_unequal_scale_max_diff": float(f"{abs(g1 - g2):.3e}"),
        "int2_4level_max_err": float(f"{float(np.max(np.abs(recon - probe))):.3e}"),
    }


def decompose_eval(
    W: np.ndarray,
    mode: str,
    use_quarot: bool,
    rank: int,
    sparse_frac: float,
) -> dict[str, Any]:
    rows, cols = W.shape
    total_elems = rows * cols
    w_norm = float(np.linalg.norm(W))

    if use_quarot:
        W_rot = fwht_rows(W)
        Q_rot, bpw = quantize_dequantize_rows(W_rot, mode)
        W_q = fwht_rows(Q_rot)  # H is symmetric orthogonal (H^T = H)
    else:
        W_q, bpw = quantize_dequantize_rows(W, mode)

    resid = W - W_q
    W_hat = W_q.copy()

    # Low-rank numerical SVD correction U V^T (FP16 storage)
    if rank > 0:
        k = min(rank, min(rows, cols))
        oversample = min(k + 8, min(rows, cols))
        rng = np.random.default_rng(42)
        omega = rng.standard_normal((cols, oversample)).astype(np.float32)
        Y = resid @ omega
        Q_orth, _ = np.linalg.qr(Y)
        B = Q_orth.T @ resid
        Ub, S_vals, Vt = np.linalg.svd(B, full_matrices=False)
        U_k = (Q_orth @ Ub[:, :k]) * S_vals[:k]
        V_k = Vt[:k, :]
        lr_approx = U_k @ V_k
        W_hat = W_hat + lr_approx
        resid = resid - lr_approx
        bpw += (16.0 * k * (rows + cols)) / total_elems

    # Sparse outlier residual S (FP16 value + 32-bit index = 48 bits per outlier)
    if sparse_frac > 0.0:
        k_sp = max(1, int(round(total_elems * sparse_frac)))
        flat = resid.ravel()
        idx = np.argpartition(np.abs(flat), -k_sp)[-k_sp:]
        W_hat_flat = W_hat.ravel()
        W_hat_flat[idx] += flat[idx]
        W_hat = W_hat_flat.reshape(rows, cols)
        bpw += (48.0 * k_sp) / total_elems

    err = float(np.linalg.norm(W - W_hat))
    rel_err = err / max(w_norm, 1e-12)
    sqnr_db = 20.0 * math.log10(max(w_norm, 1e-12) / max(err, 1e-12))
    return {
        "rel_fro_err": round(rel_err, 5),
        "sqnr_db": round(sqnr_db, 2),
        "eff_bpw": round(bpw, 3),
        "compression_vs_bf16": round(16.0 / bpw, 2),
    }


def run_workstream_b(qwen_reader: gguf.GGUFReader, ple_reader: gguf.GGUFReader) -> dict[str, Any]:
    moe_gate_all = load_gguf_tensor(qwen_reader, "blk.0.ffn_gate_exps.weight")
    tensors: list[tuple[str, str, np.ndarray]] = [
        ("routed_moe_expert", "blk.0.ffn_gate_exps[0] (Q4_K->f32)", moe_gate_all[0].astype(np.float32)),
        ("shared_moe_expert", "blk.0.ffn_gate_shexp (Q8_0->f32)", load_gguf_tensor(qwen_reader, "blk.0.ffn_gate_shexp.weight")),
        ("attention_k_proj", "blk.3.attn_k (Q8_0->f32)", load_gguf_tensor(qwen_reader, "blk.3.attn_k.weight")),
        ("ple_key_proj", "blk.1.ple_key[:512,:] (BF16->f32)", load_gguf_tensor(qwen_reader, "blk.1.ple_key.weight", max_rows=512)),
        ("ple_value_proj", "blk.1.ple_value[:512,:] (BF16->f32)", load_gguf_tensor(qwen_reader, "blk.1.ple_value.weight", max_rows=512)),
        ("ple_table_rows", "per_layer_token_embd[:2048,:] (Q8_0->f32)", load_gguf_tensor(ple_reader, "per_layer_token_embd.weight", max_rows=2048)),
    ]

    results: dict[str, Any] = {}
    configs = [
        ("plain", False, 0, 0.0),
        ("quarot", True, 0, 0.0),
        ("svd_r16", False, 16, 0.0),
        ("quarot_svd16_sp0.5%", True, 16, 0.005),
    ]
    modes = ["ptq1_0", "pq2_0", "ternary_1.58", "int2", "int3", "int4"]

    for key, desc, W in tensors:
        entry: dict[str, Any] = {
            "source_tensor": desc,
            "shape": list(W.shape),
            "kurtosis": round(float(np.mean((W / (np.std(W) + 1e-8)) ** 4)), 2),
            "sweep": {},
        }
        for mode in modes:
            entry["sweep"][mode] = {}
            for cname, use_q, rank, sp in configs:
                r = min(rank, min(W.shape) // 4) if rank > 0 else 0
                entry["sweep"][mode][cname] = decompose_eval(W, mode, use_q, r, sp)
        results[key] = entry
    return results


def main() -> None:
    t0 = time.perf_counter()
    parity = verify_math_reference_parity()
    qwen_reader = gguf.GGUFReader(str(QWEN4_SHARD1))
    ple_reader = gguf.GGUFReader(str(ZEN7_PLE))

    wa = run_workstream_a(qwen_reader, ple_reader)
    wb = run_workstream_b(qwen_reader, ple_reader)
    out = {
        "checkpoints": {
            "backbone": str(QWEN4_SHARD1),
            "ple_table": str(ZEN7_PLE),
        },
        "reference_parity_checks": parity,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "workstream_a": wa,
        "workstream_b": wb,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
