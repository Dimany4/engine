//! Native forward-pass hidden-state intervention kernel for request-scoped latent editing
//! (`hanzoai/engine#311`).

use std::sync::Arc;

use hanzo_ml::{DType, Device, Result as MlResult, Tensor};

use super::{
    now_unix_ms, LatentEditError, LatentEditOp, LatentEditPlan, LatentEditReceiptBuilder,
    LatentEditStage, LatentEditTargetSpec, LatentTokenPositions,
};

/// Fast-path check: true iff any sequence in the batch has a target matching `(layer, stage)`.
#[inline]
pub fn has_active_edit(
    plans: &[Option<Arc<LatentEditPlan>>],
    layer: Option<usize>,
    stage: LatentEditStage,
) -> bool {
    plans.iter().any(|p| {
        p.as_ref()
            .is_some_and(|plan| plan.matches_stage(layer, stage))
    })
}

fn position_selected(
    positions: &LatentTokenPositions,
    local_idx: usize,
    seq_len: usize,
    seq_offset: usize,
) -> bool {
    let abs_pos = seq_offset.saturating_add(local_idx);
    match positions {
        LatentTokenPositions::All => true,
        LatentTokenPositions::Last => local_idx + 1 == seq_len,
        LatentTokenPositions::Indices { indices } => indices.contains(&abs_pos),
        LatentTokenPositions::Range { start, end } => abs_pos >= *start && abs_pos < *end,
    }
}

fn apply_op_slice(slice: &mut [f32], op: &LatentEditOp) -> f64 {
    let mut delta_sq = 0.0f64;
    match op {
        LatentEditOp::AddVector { vector, scale } => {
            let s = f64::from(*scale);
            for (h, &v) in slice.iter_mut().zip(vector.iter()) {
                let d = s * f64::from(v);
                *h = (f64::from(*h) + d) as f32;
                delta_sq += d * d;
            }
        }
        LatentEditOp::ScaleShift { scale, shift } => {
            for ((h, &sc), &sh) in slice.iter_mut().zip(scale.iter()).zip(shift.iter()) {
                let old = f64::from(*h);
                let new = old * f64::from(sc) + f64::from(sh);
                let d = new - old;
                *h = new as f32;
                delta_sq += d * d;
            }
        }
        LatentEditOp::ProjectOutDirection {
            direction,
            strength,
        } => {
            let dir_norm_sq: f64 = direction
                .iter()
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            if dir_norm_sq <= 1e-18 {
                return 0.0;
            }
            let dot: f64 = slice
                .iter()
                .zip(direction.iter())
                .map(|(&h, &u)| f64::from(h) * f64::from(u))
                .sum();
            let coeff = f64::from(*strength) * (dot / dir_norm_sq);
            for (h, &u) in slice.iter_mut().zip(direction.iter()) {
                let d = -coeff * f64::from(u);
                *h = (f64::from(*h) + d) as f32;
                delta_sq += d * d;
            }
        }
        LatentEditOp::ClampNorm { max_norm } => {
            let norm_sq: f64 = slice
                .iter()
                .map(|&h| {
                    let f = f64::from(h);
                    f * f
                })
                .sum();
            let norm = norm_sq.sqrt();
            let cap = f64::from(*max_norm);
            if norm > cap && norm > 1e-12 {
                let factor = cap / norm;
                for h in slice.iter_mut() {
                    let old = f64::from(*h);
                    let new = old * factor;
                    let d = new - old;
                    *h = new as f32;
                    delta_sq += d * d;
                }
            }
        }
    }
    delta_sq
}

/// Apply request-scoped latent edits to a hidden-state tensor `[B, S, D]` or `[B, S, C, D]`.
///
/// Guarantees:
/// - Zero-overhead pass-through when no sequence in the batch matches `(layer, stage)`.
/// - Zero-edit identity: mathematically no-op edits never touch tensor bits.
/// - Strict per-row batch isolation: unedited rows in a mixed batch are bit-identical.
/// - Fail-closed runtime norm-budget and deadline enforcement.
pub fn apply_latent_edit_to_hidden(
    hidden: Tensor,
    plans: &[Option<Arc<LatentEditPlan>>],
    recorders: &[Option<Arc<LatentEditReceiptBuilder>>],
    layer: Option<usize>,
    stage: LatentEditStage,
    seqlen_offsets: &[usize],
) -> MlResult<Tensor> {
    if !has_active_edit(plans, layer, stage) {
        return Ok(hidden);
    }

    let orig_device = hidden.device().clone();
    let orig_dtype = hidden.dtype();
    let dims = hidden.dims().to_vec();
    let (batch, seq_len, streams, hidden_dim) = match dims.as_slice() {
        [b, s, d] => (*b, *s, 1usize, *d),
        [b, s, c, d] => (*b, *s, *c, *d),
        other => {
            hanzo_ml::bail!(
                "latent_edit expected hidden shape [B, S, D] or [B, S, C, D], got {other:?}"
            );
        }
    };

    let now_ms = now_unix_ms();
    let mut any_non_identity = false;
    for b in 0..batch {
        if let Some(Some(plan)) = plans.get(b) {
            if !plan.matches_stage(layer, stage) {
                continue;
            }
            plan.check_not_expired(now_ms)
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
            let seq_offset = seqlen_offsets.get(b).copied().unwrap_or(0);
            for target in plan
                .targets
                .iter()
                .filter(|t| t.stage == stage && t.layer == layer)
            {
                let mut pos_count = 0usize;
                for s in 0..seq_len {
                    if position_selected(&target.positions, s, seq_len, seq_offset) {
                        pos_count += 1;
                    }
                }
                if pos_count > 0 && !target.op.is_identity() {
                    any_non_identity = true;
                }
            }
        }
    }

    // Fast path for zero-edit / identity operations: record 0.0 delta and return original tensor
    // completely untouched so zero-edit == unedited bit-for-bit on every backend & dtype.
    if !any_non_identity {
        for b in 0..batch {
            if let Some(Some(plan)) = plans.get(b) {
                let seq_offset = seqlen_offsets.get(b).copied().unwrap_or(0);
                for target in plan
                    .targets
                    .iter()
                    .filter(|t| t.stage == stage && t.layer == layer)
                {
                    let pos_count = (0..seq_len)
                        .filter(|&s| position_selected(&target.positions, s, seq_len, seq_offset))
                        .count();
                    if pos_count > 0 {
                        if let Some(Some(rec)) = recorders.get(b) {
                            rec.record_application(
                                stage,
                                layer,
                                target.op.op_name(),
                                pos_count,
                                0.0,
                            )
                            .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
                        }
                    }
                }
            }
        }
        return Ok(hidden);
    }

    // Apply per-row edits cleanly while preserving unedited rows bit-for-bit on the original
    // device/dtype (only edited rows round-trip through F32 math).
    let mut row_tensors: Vec<Tensor> = Vec::with_capacity(batch);
    for b in 0..batch {
        let row = hidden.narrow(0, b, 1)?;
        let Some(Some(plan)) = plans.get(b) else {
            row_tensors.push(row);
            continue;
        };
        if !plan.matches_stage(layer, stage) {
            row_tensors.push(row);
            continue;
        }
        let seq_offset = seqlen_offsets.get(b).copied().unwrap_or(0);
        let matching: Vec<&LatentEditTargetSpec> = plan
            .targets
            .iter()
            .filter(|t| t.stage == stage && t.layer == layer)
            .collect();
        let row_has_non_identity = matching.iter().any(|target| {
            !target.op.is_identity()
                && (0..seq_len)
                    .any(|s| position_selected(&target.positions, s, seq_len, seq_offset))
        });
        if !row_has_non_identity {
            for target in matching {
                let pos_count = (0..seq_len)
                    .filter(|&s| position_selected(&target.positions, s, seq_len, seq_offset))
                    .count();
                if pos_count > 0 {
                    if let Some(Some(rec)) = recorders.get(b) {
                        rec.record_application(stage, layer, target.op.op_name(), pos_count, 0.0)
                            .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
                    }
                }
            }
            row_tensors.push(row);
            continue;
        }

        let mut data: Vec<f32> = row
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        for target in matching {
            let step_limit = f64::from(
                target
                    .max_delta_l2_norm
                    .unwrap_or(plan.default_step_norm_limit),
            );
            let mut pos_count = 0usize;
            let mut target_delta_sq = 0.0f64;
            for s in 0..seq_len {
                if !position_selected(&target.positions, s, seq_len, seq_offset) {
                    continue;
                }
                pos_count += 1;
                if target.op.is_identity() {
                    continue;
                }
                for c in 0..streams {
                    let start = (s * streams + c) * hidden_dim;
                    let end = start + hidden_dim;
                    let slice = &mut data[start..end];
                    let d_sq = apply_op_slice(slice, &target.op);
                    let token_delta = d_sq.sqrt();
                    if token_delta > step_limit + 1e-5 {
                        return Err(hanzo_ml::Error::Msg(
                            LatentEditError::NormLimitExceeded {
                                observed: token_delta,
                                limit: step_limit,
                                context: format!(
                                    "stage={} layer={:?} pos={}",
                                    stage.as_str(),
                                    layer,
                                    seq_offset + s
                                ),
                            }
                            .to_string(),
                        ));
                    }
                    target_delta_sq += d_sq;
                }
            }
            if pos_count > 0 {
                let delta_norm = target_delta_sq.sqrt();
                if let Some(Some(rec)) = recorders.get(b) {
                    rec.record_application(
                        stage,
                        layer,
                        target.op.op_name(),
                        pos_count,
                        delta_norm,
                    )
                    .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
                }
            }
        }

        let row_shape: Vec<usize> = if dims.len() == 3 {
            vec![1, seq_len, hidden_dim]
        } else {
            vec![1, seq_len, streams, hidden_dim]
        };
        let edited_row = Tensor::from_vec(data, row_shape.as_slice(), &Device::Cpu)?
            .to_device(&orig_device)?
            .to_dtype(orig_dtype)?;
        row_tensors.push(edited_row);
    }

    if batch == 1 {
        Ok(row_tensors.into_iter().next().expect("batch == 1"))
    } else {
        let refs: Vec<&Tensor> = row_tensors.iter().collect();
        Tensor::cat(&refs, 0)
    }
}
