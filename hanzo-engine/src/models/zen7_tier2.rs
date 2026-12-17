//! Tier 2 Closed-Form Null-Space AlphaEdit Weight-Space Compiler for Zen 7.
//!
//! Compiles factual / project-specific associations directly into a zero-materialization
//! [`hanzo_quant::CompressedDeltaBundle`] targeting the final decoder layer's
//! `mlp.shared_expert.down_proj` with **zero backbone backpropagation**:
//!
//! 1. **Frozen forward capture**: runs `layers[0..N]` once per prompt/anchor in pure inference
//!    mode, capturing exact `(x_mid, inj, act_unrot, shared_gate, base_moe_out)` at `layers[last]`.
//! 2. **Causally exact last-layer target vector solve**: because `layers[last].mlp` sits after the
//!    final attention/GDN mixing block, editing `shared_expert.down_proj` has zero cross-token
//!    cascade. We solve for minimal-norm additive residuals `v_m = Δ(down_proj(k_m))` strictly
//!    through `combine + head + lm_head` (zero decoder layers in the backward graph) until every
//!    supervised token exceeds `target_margin`.
//! 3. **Dual-space AlphaEdit null-space projection**: computes
//!    `ΔW = Y K_p^T` where `K_p = (I - U_0 U_0^T) K_1` is strictly orthogonal to the anchor
//!    activation subspace `U_0`, and factors `ΔW ≈ B A` via exact Eckart-Young balanced thin SVD
//!    into an INT8/BF16 `CompressedDeltaBundle` mountable on `CompressedDeltaPool`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use hanzo_ml::{DType, Device, Result, Tensor, Var, D};
use hanzo_nn::optim::{adamw, Update};

use crate::memory::solver::{solve_alpha_edit_dual_low_rank, Mat};
use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_lora::{
    export_lora_to_compressed_delta_bundle, Adapter, CompressedDeltaExportOptions,
    CompressedDeltaExportReport, Factors, LoraSpec,
};
use crate::models::zen7_train::Example;

/// Detached last-layer MoE/head tail tensors captured by
/// [`ModelWeights::capture_last_layer_alphaedit_tail`].
#[derive(Clone, Debug)]
pub struct LastLayerAlphaEditTail {
    /// Final decoder layer index (`layers.len() - 1`).
    pub layer_idx: usize,
    /// Post-mixing, pre-MoE streams `[1, seq, streams, hidden]`.
    pub x_mid: Tensor,
    /// FFN hyper-connection injection logits `[1, seq, streams]`.
    pub inj: Tensor,
    /// Shared-expert `down_proj` unrotated input `[seq, shared_intermediate]`.
    pub act_unrot: Tensor,
    /// Post-sigmoid shared-expert scalar gate `[seq, 1]`.
    pub shared_gate: Tensor,
    /// Unmodified MoE block output `[1, seq, hidden]`.
    pub base_moe_out: Tensor,
    /// Unmodified base logits `[1, seq, vocab]`.
    pub base_logits: Tensor,
}

/// Configuration for [`solve_tier2_alphaedit_compressed_delta`].
#[derive(Clone, Debug)]
pub struct Tier2AlphaEditConfig {
    /// Maximum SVD rank exported into the `CompressedDeltaBundle`.
    pub max_rank: usize,
    /// Ridge regularization `μ` in `(K_p^T K_p + μ I) Y^T = V_1^T`.
    pub ridge_mu: f64,
    /// Eigenvalue cutoff fraction for the AlphaEdit anchor null-space projector (`0..=1`).
    pub null_threshold: f64,
    /// Maximum fraction of `shared_intermediate` dimensions reserved for anchor null-space
    /// protection (prevents over-constraining tiny hidden widths).
    pub max_anchor_subspace_fraction: f64,
    /// Maximum target-vector solve steps through `combine + head + lm_head` ONLY (zero backbone).
    pub target_opt_steps: usize,
    /// Adam learning rate for the tiny `[1, M, H]` target-vector solve.
    pub target_opt_lr: f64,
    /// L2 norm regularization on `delta_down` to keep edits compact and well-conditioned.
    pub target_l2_reg: f64,
    /// Early-stop target-vector solve once every supervised position has logit margin >= this.
    pub target_margin: f32,
}

impl Default for Tier2AlphaEditConfig {
    fn default() -> Self {
        Self {
            max_rank: 16,
            ridge_mu: 1e-3,
            null_threshold: 1e-3,
            max_anchor_subspace_fraction: 0.5,
            target_opt_steps: 45,
            target_opt_lr: 0.08,
            target_l2_reg: 1e-3,
            target_margin: 3.0,
        }
    }
}

/// Complete telemetry report from a Tier 2 closed-form AlphaEdit compilation.
#[derive(Clone, Debug)]
pub struct Tier2AlphaEditReport {
    /// Decoder layer modified (`layers.len() - 1`).
    pub layer_idx: usize,
    /// Canonical module name exported (e.g. `layers.3.mlp.shared_expert.down_proj`).
    pub module_key: String,
    /// Number of supervised edit token positions solved (`n_1`).
    pub num_edit_positions: usize,
    /// Number of anchor key columns captured (`n_0`).
    pub num_anchor_keys: usize,
    /// Number of protected anchor subspace directions orthogonalized (`r_0`).
    pub kept_protected_dims: usize,
    /// Exported low-rank SVD rank (`r <= max_rank`).
    pub effective_rank: usize,
    /// Number of tiny last-layer target-vector steps run (0 backbone backprop steps!).
    pub target_opt_steps_run: usize,
    /// Final cross-entropy of target vectors `V_1` before closed-form projection.
    pub target_final_ce: f64,
    /// Minimum target logit margin across all supervised positions after `V_1` solve.
    pub target_min_margin: f32,
    /// Edit residual `||V_1||_F` before applying `ΔW`.
    pub edit_residual_before: f64,
    /// Edit residual `||V_1 - (B A) K_1||_F` after AlphaEdit null-space solve + SVD truncation.
    pub edit_residual_after: f64,
    /// Relative closed-form residual `residual_after / residual_before.max(1e-12)`.
    pub edit_relative_error: f64,
    /// Anchor preservation drift `||(B A) K_0||_F` (exact `~0` along protected subspace).
    pub preservation_drift: f64,
    /// Frobenius norm `||B A||_F`.
    pub delta_frobenius: f64,
    /// Total elapsed wall-clock time in milliseconds (capture + target solve + AlphaEdit + export).
    pub elapsed_ms: f64,
    /// Export report for the written `.safetensors` `CompressedDeltaBundle`.
    pub export: CompressedDeltaExportReport,
}

fn mat_from_row_vectors(rows: &[Vec<f32>], dim: usize) -> Result<Mat> {
    let cols = rows.len();
    let mut m = Mat::zeros(dim, cols);
    for (c, v) in rows.iter().enumerate() {
        if v.len() != dim {
            hanzo_ml::bail!("key/value vector dim {} != expected {dim}", v.len());
        }
        for (r, &x) in v.iter().enumerate() {
            m[(r, c)] = f64::from(x);
        }
    }
    Ok(m)
}

fn mat_to_f32_tensor(m: &Mat, dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(m.to_f32_vec(), (m.rows, m.cols), dev)
}

fn compute_min_margin(logits_2d: &Tensor, targets: &[u32]) -> Result<(f32, usize)> {
    let logits_cpu = logits_2d.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let (m, vocab) = logits_cpu.dims2()?;
    let flat = logits_cpu.flatten_all()?.to_vec1::<f32>()?;
    let mut min_margin = f32::INFINITY;
    let mut exact_hits = 0usize;
    for (i, &tgt) in targets.iter().enumerate().take(m) {
        let row = &flat[i * vocab..(i + 1) * vocab];
        let tgt_idx = tgt as usize;
        if tgt_idx >= vocab {
            hanzo_ml::bail!("target token {tgt_idx} out of vocab bounds {vocab}");
        }
        let tgt_val = row[tgt_idx];
        let mut best_other = f32::NEG_INFINITY;
        for (v_idx, &val) in row.iter().enumerate() {
            if v_idx != tgt_idx && val > best_other {
                best_other = val;
            }
        }
        let margin = tgt_val - best_other;
        if margin > 0.0 {
            exact_hits += 1;
        }
        if margin < min_margin {
            min_margin = margin;
        }
    }
    Ok((min_margin, exact_hits))
}

/// Compiles `examples` into a zero-materialization [`hanzo_quant::CompressedDeltaBundle`] using
/// Tier 2 Closed-Form Null-Space AlphaEdit on `layers[last].mlp.shared_expert.down_proj`, with
/// **zero backbone backpropagation**.
pub fn solve_tier2_alphaedit_compressed_delta(
    model: &ModelWeights,
    examples: &[Example],
    anchor_sequences: &[Vec<u32>],
    out_path: &Path,
    export_opts: &CompressedDeltaExportOptions,
    cfg: &Tier2AlphaEditConfig,
) -> Result<Tier2AlphaEditReport> {
    let t0 = Instant::now();
    if examples.is_empty() {
        hanzo_ml::bail!("solve_tier2_alphaedit_compressed_delta requires at least one example");
    }

    let dev = model.device.clone();
    let mut layer_idx_opt: Option<usize> = None;
    let mut x_mid_slices: Vec<Tensor> = Vec::new();
    let mut inj_slices: Vec<Tensor> = Vec::new();
    let mut base_moe_slices: Vec<Tensor> = Vec::new();
    let mut gate_slices: Vec<Tensor> = Vec::new();
    let mut edit_keys: Vec<Vec<f32>> = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    let mut d_in_opt: Option<usize> = None;

    // 1. Frozen forward capture over all edit examples (zero backbone autograd).
    for ex in examples {
        let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
            .filter(|&t| ex.learn[t])
            .map(|t| (t - 1, ex.ids[t]))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
        layer_idx_opt = Some(tail.layer_idx);
        let act_cpu = tail.act_unrot.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let (_seq, sff) = act_cpu.dims2()?;
        d_in_opt = Some(sff);
        let act_flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;

        for (pos, target) in pairs {
            x_mid_slices.push(tail.x_mid.narrow(1, pos, 1)?);
            inj_slices.push(tail.inj.narrow(1, pos, 1)?);
            base_moe_slices.push(tail.base_moe_out.narrow(1, pos, 1)?);
            gate_slices.push(tail.shared_gate.narrow(0, pos, 1)?.unsqueeze(0)?);
            edit_keys.push(act_flat[pos * sff..(pos + 1) * sff].to_vec());
            targets.push(target);
        }
    }

    let m_edits = targets.len();
    if m_edits == 0 {
        hanzo_ml::bail!("solve_tier2_alphaedit_compressed_delta: examples contain zero learned tokens");
    }
    let layer_idx = layer_idx_opt.unwrap();
    let d_in = d_in_opt.unwrap();

    let x_mid_all = Tensor::cat(&x_mid_slices, 1)?.contiguous()?; // [1, M, streams, H]
    let inj_all = Tensor::cat(&inj_slices, 1)?.contiguous()?; // [1, M, streams]
    let base_moe_all = Tensor::cat(&base_moe_slices, 1)?.contiguous()?; // [1, M, H]
    let gate_all = Tensor::cat(&gate_slices, 1)?.contiguous()?; // [1, M, 1]
    let d_out = base_moe_all.dim(2)?;
    let tail_dev = base_moe_all.device().clone();

    // 2. Frozen forward capture over anchor prompts to build preservation subspace K_0.
    let mut anchor_keys: Vec<Vec<f32>> = Vec::new();
    let max_anchor_cols = ((d_in as f64) * cfg.max_anchor_subspace_fraction.clamp(0.0, 0.9))
        .floor() as usize;
    if max_anchor_cols > 0 {
        for seq in anchor_sequences {
            if seq.is_empty() {
                continue;
            }
            let ids_t = Tensor::new(seq.as_slice(), &dev)?.unsqueeze(0)?;
            let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
            let act_cpu = tail.act_unrot.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            let (s_len, sff) = act_cpu.dims2()?;
            if sff != d_in {
                continue;
            }
            let flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
            // Always prioritize the final next-token prediction position first, then interior tokens.
            let last_p = s_len - 1;
            anchor_keys.push(flat[last_p * sff..(last_p + 1) * sff].to_vec());
            if anchor_keys.len() >= max_anchor_cols {
                break;
            }
            for p in 0..last_p {
                if anchor_keys.len() >= max_anchor_cols {
                    break;
                }
                anchor_keys.push(flat[p * sff..(p + 1) * sff].to_vec());
            }
        }
    }

    // 3. Causally exact last-layer target vector solve for V_1 = delta_down [1, M, H]
    //    through ONLY combine + head + lm_head (zero decoder layers!).
    let delta_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let targets_t = Tensor::new(targets.as_slice(), &dev)?;
    let m_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let v_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let mut target_steps_run = 0usize;
    let mut target_final_ce = f64::INFINITY;
    let mut target_min_margin = f32::NEG_INFINITY;

    for step in 1..=cfg.target_opt_steps.max(1) {
        let logits = model.eval_last_layer_tail_logits(
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            delta_var.as_tensor(),
        )?;
        let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
        let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
        let nll = log_probs
            .gather(&targets_t.unsqueeze(1)?, 1)?
            .squeeze(1)?
            .neg()?
            .mean_all()?;
        target_final_ce = f64::from(nll.to_scalar::<f32>()?);
        let (min_margin, hits) = compute_min_margin(&logits_2d, &targets)?;
        target_min_margin = min_margin;
        target_steps_run = step;

        if hits == m_edits && min_margin >= cfg.target_margin {
            break;
        }

        let loss = if cfg.target_l2_reg > 0.0 {
            let reg = (delta_var.as_tensor().sqr()?.mean_all()? * cfg.target_l2_reg)?;
            let reg = if !reg.device().same_device(nll.device()) {
                reg.to_device(nll.device())?
            } else {
                reg
            };
            (nll + reg)?
        } else {
            nll
        };
        let grads = loss.backward()?;
        if let Some(g) = grads.get(delta_var.as_tensor()) {
            let g_f32 = g.to_dtype(DType::F32)?;
            let step_i32 = step as i32;
            let beta1 = 0.9f64;
            let beta2 = 0.999f64;
            let upd = Update {
                lr: cfg.target_opt_lr,
                beta1,
                beta2,
                eps: 1e-8,
                weight_decay: 0.0,
                scale_m: 1.0 / (1.0 - beta1.powi(step_i32)),
                scale_v: 1.0 / (1.0 - beta2.powi(step_i32)),
                grad_scale: 1.0,
            };
            adamw(&delta_var, &g_f32, &m_var, &v_var, &upd)?;
        }
    }

    // 4. Closed-form dual-space AlphaEdit null-space projection + exact Eckart-Young low-rank SVD.
    let v_flat = delta_var
        .as_tensor()
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut edit_vals: Vec<Vec<f32>> = Vec::with_capacity(m_edits);
    for i in 0..m_edits {
        edit_vals.push(v_flat[i * d_out..(i + 1) * d_out].to_vec());
    }

    let k_edit = mat_from_row_vectors(&edit_keys, d_in)?;
    let v_edit = mat_from_row_vectors(&edit_vals, d_out)?;
    let k_anchor = if anchor_keys.is_empty() {
        None
    } else {
        Some(mat_from_row_vectors(&anchor_keys, d_in)?)
    };

    let solved = solve_alpha_edit_dual_low_rank(
        &k_edit,
        &v_edit,
        k_anchor.as_ref(),
        cfg.max_rank,
        cfg.ridge_mu,
        cfg.null_threshold,
    )?;

    // 5. Export directly into zero-materialization `CompressedDeltaBundle` (`scale = 1.0`).
    let a_t = mat_to_f32_tensor(&solved.a, &Device::Cpu)?;
    let b_t = mat_to_f32_tensor(&solved.b, &Device::Cpu)?;
    let factors = Factors::from_tensors(&a_t, &b_t)?;
    let module_key = format!("layers.{layer_idx}.mlp.shared_expert.down_proj");
    let mut modules = BTreeMap::new();
    modules.insert(module_key.clone(), factors);
    let adapter = Adapter {
        spec: LoraSpec {
            rank: solved.rank,
            alpha: solved.rank as f64, // scale = alpha / rank = 1.0 exactly
            layers: layer_idx..=layer_idx,
            attention: false,
            shared: true,
            routed: false,
        },
        modules,
    };
    let export = export_lora_to_compressed_delta_bundle(&adapter, out_path, export_opts)?;

    let edit_relative_error = solved.residual_after / solved.residual_before.max(1e-12);
    Ok(Tier2AlphaEditReport {
        layer_idx,
        module_key,
        num_edit_positions: m_edits,
        num_anchor_keys: anchor_keys.len(),
        kept_protected_dims: solved.kept_protected,
        effective_rank: solved.rank,
        target_opt_steps_run: target_steps_run,
        target_final_ce,
        target_min_margin,
        edit_residual_before: solved.residual_before,
        edit_residual_after: solved.residual_after,
        edit_relative_error,
        preservation_drift: solved.preservation_drift,
        delta_frobenius: solved.delta_frobenius,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        export,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::quantized_zen6::tests::tiny_model;
    use crate::models::zen7_adapters::CompressedDeltaSpec;
    use hanzo_quant::FactorEncoding;

    fn argmax_last(logits: &Tensor) -> Result<u32> {
        let s = logits.dim(1)?;
        let last = logits
            .narrow(1, s - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in last.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Ok(best_i as u32)
    }

    #[test]
    fn tier2_closed_form_alphaedit_solves_and_mounts_in_compressed_delta_pool() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _cfg, dir) = tiny_model(&dev, DType::F32)?;
        model.set_base_dir(dir.path().to_path_buf());

        let prompt_ids = vec![1u32, 7, 13, 21];
        let anchor_ids = vec![2u32, 9, 14, 25];

        // Baseline logits before editing
        let p_t = Tensor::new(prompt_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let a_t = Tensor::new(anchor_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let base_prompt_logits = model.forward_train(&p_t)?;
        let base_anchor_logits = model.forward_train(&a_t)?;
        let base_pred = argmax_last(&base_prompt_logits)?;
        let target_tok = (base_pred + 17) % 100 + 3;
        assert_ne!(target_tok, base_pred);

        // Compile via Tier 2 Closed-Form AlphaEdit (zero backbone backprop!)
        let ex = Example::from_turns(&[(prompt_ids.clone(), false), (vec![target_tok], true)]);
        let out_bundle = dir.path().join("tier2_alphaedit_int8.safetensors");
        let export_opts = CompressedDeltaExportOptions {
            encoding: FactorEncoding::Int8PerRow,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-test".into()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let report = solve_tier2_alphaedit_compressed_delta(
            &model,
            &[ex],
            &[anchor_ids.clone()],
            &out_bundle,
            &export_opts,
            &Tier2AlphaEditConfig::default(),
        )?;

        assert_eq!(report.num_edit_positions, 1);
        assert!(report.kept_protected_dims >= 1);
        assert!(
            report.preservation_drift < 1e-6,
            "AlphaEdit anchor subspace drift should be ~0, got {:e}",
            report.preservation_drift
        );
        assert!(
            report.edit_relative_error < 1e-2,
            "edit relative error too high: {}",
            report.edit_relative_error
        );

        // Mount into live zero-materialization CompressedDeltaPool and verify:
        // 1. Edited SKU flips generated argmax to target_tok.
        // 2. Base SKU (None) remains bit-exact 0.0 while mounted.
        // 3. Anchor prompt logits under mounted SKU stay nearly identical to base (INT8 noise only).
        // 4. Unmount restores resident_bytes == 0 and bit-exact 0.0 logits.
        let cspec = CompressedDeltaSpec::from_path("tier2-sku", &out_bundle)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        model
            .register_compressed_delta_bundle(cspec)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

        let eval_seq = |m: &ModelWeights, ids: &[u32], sku: Option<&str>| -> Result<Tensor> {
            m.reset_single_slot_cache()?;
            let t = Tensor::new(ids, &dev)?.unsqueeze(0)?;
            let scopes = [crate::memory::RequestMemoryScope::none()];
            let snaps = [None];
            let adapters = [sku.map(str::to_string)];
            m.forward_with_batch_memory_and_adapters(
                &t,
                &[vec![]],
                &[0],
                vec![(0, ids.len())],
                None,
                &scopes,
                &snaps,
                &[],
                &adapters,
            )
        };

        let adapted_prompt_logits = eval_seq(&model, &prompt_ids, Some("tier2-sku"))?;
        assert_eq!(
            argmax_last(&adapted_prompt_logits)?,
            target_tok,
            "Tier 2 INT8 CompressedDeltaBundle failed to flip generated next token"
        );

        let base_while_mounted = eval_seq(&model, &prompt_ids, None)?;
        let base_diff = base_while_mounted
            .sub(&base_prompt_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(base_diff, 0.0, "base SKU must stay bit-exact 0.0 while mounted");

        let adapted_anchor_logits = eval_seq(&model, &anchor_ids, Some("tier2-sku"))?;
        let anchor_diff = adapted_anchor_logits
            .sub(&base_anchor_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            anchor_diff < 5e-2,
            "AlphaEdit null-space anchor logit drift too large after INT8 quantization: {anchor_diff}"
        );

        assert!(model.unmount_compressed_delta_bundle("tier2-sku"));
        assert_eq!(model.compressed_delta_resident_bytes(), 0);
        let rolled_back = eval_seq(&model, &prompt_ids, None)?;
        let rb_diff = rolled_back
            .sub(&base_prompt_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(rb_diff, 0.0, "rollback must be bit-exact 0.0");
        Ok(())
    }
}
