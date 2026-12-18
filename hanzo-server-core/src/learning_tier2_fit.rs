// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

//! Closed-form Tier 2 constrained fitting (`AlphaEdit`, `EMMET`, `ridge_memit`) and verified
//! INT8 per-row `CompressedDeltaBundle` (`.safetensors`) serialization.

use std::collections::BTreeMap;
use std::path::Path;

use hanzo_engine::memory::solver::{
    solve_alpha_edit, solve_emmet, solve_ridge_memit, truncated_svd, EditDiagnostics, Mat,
};
use hanzo_engine::memory::LowRankWeightDelta;
use serde_json::{json, Value};

use crate::learning::{inspect_safetensors_tensors, sha256_file_hex, DELTA_SAFETENSORS_FILE};
use crate::learning_compiler::{Tier2FitArtifacts, Tier2FitInput, FORBIDDEN_FIT_MODULES};

/// Quantize a row-major `rows × cols` `f32` matrix into symmetric per-row INT8 (`i8` bytes + `f32` scales).
fn quantize_int8_per_row(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let mut q_bytes = Vec::with_capacity(rows * cols);
    let mut scale_bytes = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let scale = if max_abs > 0.0 {
            max_abs / 127.0
        } else {
            1e-12f32
        };
        scale_bytes.extend_from_slice(&scale.to_le_bytes());
        for &v in row {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            q_bytes.push(q as u8);
        }
    }
    (q_bytes, scale_bytes)
}

/// Write a real INT8 per-row quantized `CompressedDeltaBundle` `.safetensors` file readable by
/// `hanzo_quant::CompressedDeltaBundle::from_safetensors_bytes` and `CompressedDeltaSpec::from_path`.
fn write_compressed_delta_safetensors(
    out_path: &Path,
    target_module: &str,
    low_rank: &LowRankWeightDelta,
    metadata: BTreeMap<String, String>,
) -> Result<(), String> {
    // CompressedDeltaBundle expects U=[d_out, rank] and V=[rank, d_in].
    let (u_q, u_scale) = quantize_int8_per_row(&low_rank.u, low_rank.d_out, low_rank.rank);
    let mut v_rk = vec![0.0f32; low_rank.rank * low_rank.d_in];
    for i in 0..low_rank.d_in {
        for r in 0..low_rank.rank {
            v_rk[r * low_rank.d_in + i] = low_rank.v[i * low_rank.rank + r];
        }
    }
    let (v_q, v_scale) = quantize_int8_per_row(&v_rk, low_rank.rank, low_rank.d_in);

    let tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            format!("{target_module}.u.q"),
            "I8",
            vec![low_rank.d_out, low_rank.rank],
            u_q,
        ),
        (
            format!("{target_module}.u.scale"),
            "F32",
            vec![low_rank.d_out],
            u_scale,
        ),
        (
            format!("{target_module}.v.q"),
            "I8",
            vec![low_rank.rank, low_rank.d_in],
            v_q,
        ),
        (
            format!("{target_module}.v.scale"),
            "F32",
            vec![low_rank.rank],
            v_scale,
        ),
    ];

    let mut header_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (k, v) in metadata {
        meta_obj.insert(k, Value::String(v));
    }
    header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));

    let mut payload = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let start = payload.len();
        payload.extend_from_slice(&data);
        let end = payload.len();
        header_map.insert(
            name,
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| format!("serializing safetensors header: {e}"))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(out_path, &file_bytes)
        .map_err(|e| format!("writing {}: {e}", out_path.display()))?;
    Ok(())
}

/// Execute a REAL closed-form Tier 2 constrained fit using `hanzo_engine::memory::solver`,
/// factorize `ΔW` via `truncated_svd`, validate applied residual reduction, and export a verified
/// INT8 `CompressedDeltaBundle` (`delta.safetensors`).
pub(crate) fn run_tier2_constrained_fit(
    fit: &Tier2FitInput,
    out_dir: &Path,
    identity: &hanzo_engine::LearningModelIdentity,
    corpus_sha256: Option<&str>,
) -> Result<Tier2FitArtifacts, String> {
    let target = fit.target_module.trim();
    if target.is_empty() {
        return Err("tier2_fitted requires a non-empty target_module".to_string());
    }
    if FORBIDDEN_FIT_MODULES.contains(&target) {
        return Err(format!(
            "tier2_fitted refusing forbidden placeholder target_module '{target}'"
        ));
    }
    if fit.d_out == 0 || fit.d_in == 0 {
        return Err("tier2_fitted dimensions d_out and d_in must be > 0".to_string());
    }
    if fit.base_weight.len() != fit.d_out * fit.d_in {
        return Err(format!(
            "tier2_fitted base_weight len {} != d_out*d_in ({})",
            fit.base_weight.len(),
            fit.d_out * fit.d_in
        ));
    }
    if fit.keys.is_empty() || fit.keys.len() % fit.d_in != 0 {
        return Err(format!(
            "tier2_fitted keys len {} must be a positive multiple of d_in ({})",
            fit.keys.len(),
            fit.d_in
        ));
    }
    let n_edits = fit.keys.len() / fit.d_in;
    if fit.values.len() != fit.d_out * n_edits {
        return Err(format!(
            "tier2_fitted values len {} != d_out*n_edits ({})",
            fit.values.len(),
            fit.d_out * n_edits
        ));
    }
    if fit.base_weight.iter().any(|x| !x.is_finite())
        || fit.keys.iter().any(|x| !x.is_finite())
        || fit.values.iter().any(|x| !x.is_finite())
    {
        return Err("tier2_fitted input matrices contain non-finite values".to_string());
    }

    let w = Mat::from_vec(fit.d_out, fit.d_in, fit.base_weight.clone())
        .map_err(|e| format!("constructing W: {e}"))?;
    let k = Mat::from_vec(fit.d_in, n_edits, fit.keys.clone())
        .map_err(|e| format!("constructing K: {e}"))?;
    let v = Mat::from_vec(fit.d_out, n_edits, fit.values.clone())
        .map_err(|e| format!("constructing V: {e}"))?;

    let cov = match fit.protected_covariance.as_ref() {
        Some(c_vec) => {
            if c_vec.len() != fit.d_in * fit.d_in || c_vec.iter().any(|x| !x.is_finite()) {
                return Err(format!(
                    "tier2_fitted protected_covariance must be finite {}x{}",
                    fit.d_in, fit.d_in
                ));
            }
            Some(
                Mat::from_vec(fit.d_in, fit.d_in, c_vec.clone())
                    .map_err(|e| format!("constructing C: {e}"))?,
            )
        }
        None => None,
    };

    let lambda = fit.lambda.unwrap_or(1.0);
    let mu = fit.mu.unwrap_or(1e-3);
    let null_threshold = fit.null_threshold.unwrap_or(1e-4);
    let solver_name = fit
        .solver
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if cov.is_some() {
            "alpha_edit"
        } else {
            "ridge_memit"
        });

    let (dw, kept_protected_dims, diag) = match solver_name {
        "alpha_edit" => {
            let c = cov.as_ref().ok_or_else(|| {
                "tier2_fitted solver 'alpha_edit' requires protected_covariance".to_string()
            })?;
            solve_alpha_edit(&w, &k, &v, c, mu, null_threshold)
                .map_err(|e| format!("tier2_fitted solve_alpha_edit failed: {e}"))?
        }
        "emmet" => {
            let (dw, d) = solve_emmet(&w, &k, &v, cov.as_ref(), lambda, mu, 1e-8)
                .map_err(|e| format!("tier2_fitted solve_emmet failed: {e}"))?;
            (dw, 0, d)
        }
        "ridge_memit" => {
            let (dw, d) = solve_ridge_memit(&w, &k, &v, cov.as_ref(), lambda, mu)
                .map_err(|e| format!("tier2_fitted solve_ridge_memit failed: {e}"))?;
            (dw, 0, d)
        }
        other => {
            return Err(format!(
                "tier2_fitted unsupported solver '{other}' (expected alpha_edit, ridge_memit, or emmet)"
            ));
        }
    };

    // Fail closed if the solver did zero work (no weight change or no residual reduction).
    if !diag.delta_frobenius.is_finite() || diag.delta_frobenius <= 1e-12 {
        return Err(
            "tier2_fitted rejected: closed-form solver produced zero effective delta (did no work)"
                .to_string(),
        );
    }
    if diag.residual_before <= 1e-12
        || !diag.residual_after.is_finite()
        || diag.residual_after >= diag.residual_before * (1.0 - 1e-6)
    {
        return Err(format!(
            "tier2_fitted rejected: closed-form fit did not reduce residual (pre={:.6e}, post={:.6e})",
            diag.residual_before, diag.residual_after
        ));
    }

    let max_rank = fit.d_out.min(fit.d_in).min(n_edits).max(1);
    let rank = fit
        .rank
        .unwrap_or(max_rank)
        .clamp(1, fit.d_out.min(fit.d_in));
    let (u_mat, s_vals, v_mat) =
        truncated_svd(&dw, rank).map_err(|e| format!("tier2_fitted truncated_svd failed: {e}"))?;
    let eff_rank = s_vals.iter().filter(|&&s| s > 1e-12).count().max(1);

    let mut u_flat = Vec::with_capacity(fit.d_out * eff_rank);
    for i in 0..fit.d_out {
        for r in 0..eff_rank {
            u_flat.push((u_mat[(i, r)] * s_vals[r].sqrt()) as f32);
        }
    }
    let mut v_flat = Vec::with_capacity(fit.d_in * eff_rank);
    for j in 0..fit.d_in {
        for r in 0..eff_rank {
            v_flat.push((v_mat[(j, r)] * s_vals[r].sqrt()) as f32);
        }
    }
    let low_rank = LowRankWeightDelta {
        d_out: fit.d_out,
        d_in: fit.d_in,
        rank: eff_rank,
        u: u_flat,
        v: v_flat,
    };
    low_rank
        .validate()
        .map_err(|e| format!("tier2_fitted LowRankWeightDelta validation failed: {e}"))?;

    // Verify applied low-rank effect on actual keys K before accepting the fit.
    let mut approx_post_sq = 0.0f64;
    for col in 0..n_edits {
        let mut x = vec![0.0f32; fit.d_in];
        for i in 0..fit.d_in {
            x[i] = k[(i, col)] as f32;
        }
        let mut out = vec![0.0f32; fit.d_out];
        for o in 0..fit.d_out {
            let mut acc = 0.0f64;
            for i in 0..fit.d_in {
                acc += w[(o, i)] * k[(i, col)];
            }
            out[o] = acc as f32;
        }
        low_rank.add_matvec(&x, 1.0, &mut out);
        for o in 0..fit.d_out {
            let diff = f64::from(out[o]) - v[(o, col)];
            approx_post_sq += diff * diff;
        }
    }
    let approx_post_norm = approx_post_sq.sqrt();
    if approx_post_norm >= diag.residual_before {
        return Err(format!(
            "tier2_fitted rejected: low-rank rank={eff_rank} factor did not improve residual ({approx_post_norm:.6e} >= {:.6e})",
            diag.residual_before
        ));
    }

    let delta_out = out_dir.join(DELTA_SAFETENSORS_FILE);
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "zen7_compressed_delta_v1".to_string());
    meta.insert("encoding".to_string(), "int8_per_row".to_string());
    meta.insert("tier".to_string(), "tier2_fitted".to_string());
    meta.insert("solver".to_string(), solver_name.to_string());
    meta.insert("target_module".to_string(), target.to_string());
    meta.insert("rank".to_string(), eff_rank.to_string());
    meta.insert(
        "pre_residual_norm".to_string(),
        format!("{:.8}", diag.residual_before),
    );
    meta.insert(
        "post_residual_norm".to_string(),
        format!("{:.8}", approx_post_norm),
    );
    meta.insert(
        "control_drift_norm".to_string(),
        format!("{:.8}", diag.preservation_drift),
    );
    if let Some(base_sha) = identity.base_model_sha256.as_deref() {
        meta.insert(
            "parent_base_sha256".to_string(),
            base_sha.to_ascii_lowercase(),
        );
    }
    if let Some(tok_sha) = identity.tokenizer_sha256.as_deref() {
        meta.insert("tokenizer_sha256".to_string(), tok_sha.to_ascii_lowercase());
    }
    if let Some(csha) = corpus_sha256 {
        meta.insert("corpus_sha256".to_string(), csha.to_ascii_lowercase());
    }

    write_compressed_delta_safetensors(&delta_out, target, &low_rank, meta)?;
    hanzo_engine::zen7::CompressedDeltaSpec::from_path(format!("verify:{target}"), &delta_out)
        .map_err(|e| format!("tier2_fitted emitted invalid CompressedDeltaBundle: {e}"))?;
    let changed_tensors =
        inspect_safetensors_tensors(&delta_out, identity.base_model_sha256.as_deref())?;
    if changed_tensors.is_empty() {
        return Err("tier2_fitted emitted delta.safetensors with zero tensors".to_string());
    }
    let delta_sha256 = sha256_file_hex(&delta_out)?;
    let delta_bytes = std::fs::metadata(&delta_out)
        .map(|m| m.len())
        .map_err(|e| format!("stat delta.safetensors: {e}"))?;

    Ok(Tier2FitArtifacts {
        low_rank: Some(low_rank),
        delta_path: delta_out.display().to_string(),
        delta_sha256,
        delta_bytes,
        changed_tensors,
        diagnostics: EditDiagnostics {
            residual_after: approx_post_norm,
            ..diag
        },
        solver_used: solver_name.to_string(),
        kept_protected_dims,
        rank: eff_rank,
        optimization_steps: 0,
        target_final_ce: None,
        target_min_margin: None,
        applied_token_accuracy: None,
        applied_min_margin: None,
    })
}
