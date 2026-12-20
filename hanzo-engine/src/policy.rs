//! Per-request and server-default [`InferencePolicy`] controls plus zero-decode log-prob scoring.
//!
//! All five controls default to `None` so requests that omit `inference_policy` execute the exact
//! baseline hot path with zero extra tensor allocations or kernel launches:
//!
//! - `loop_passes`: recurrent/loop pass count (`1..=9`)
//! - `early_halt_rms`: relative RMS state-delta threshold (`[0.0, 1.0]`) for early loop exit
//! - `qsa_top_k`: dynamic QSA/LSA sparse-attention top-k token budget (power of 2 in `256..=65536`)
//! - `router_temp`: MoE router logit temperature (`[0.5, 2.0]`; skipped at `1.0`)
//! - `effort_gate`: continuous reasoning-effort budget fraction (`[0.0, 1.0]`)

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

use hanzo_ml::{Result as MlResult, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Minimum allowed recurrent loop pass count.
pub const MIN_LOOP_PASSES: u8 = 1;
/// Maximum allowed recurrent loop pass count (matches Zen 7 fixed-point loop ceiling).
pub const MAX_LOOP_PASSES: u8 = 9;
/// Minimum allowed early-halt RMS delta threshold.
pub const MIN_EARLY_HALT_RMS: f32 = 0.0;
/// Maximum allowed early-halt RMS delta threshold.
pub const MAX_EARLY_HALT_RMS: f32 = 1.0;
/// Minimum allowed QSA/LSA top-k token budget (power of 2).
pub const MIN_QSA_TOP_K: usize = 256;
/// Maximum allowed QSA/LSA top-k token budget (power of 2).
pub const MAX_QSA_TOP_K: usize = 65_536;
/// Minimum allowed MoE router temperature.
pub const MIN_ROUTER_TEMP: f32 = 0.5;
/// Maximum allowed MoE router temperature.
pub const MAX_ROUTER_TEMP: f32 = 2.0;
/// Tolerance around `router_temp == 1.0` that takes the zero-overhead identity fast path.
pub const ROUTER_TEMP_IDENTITY_EPS: f32 = 1e-6;
/// Minimum allowed continuous reasoning effort gate.
pub const MIN_EFFORT_GATE: f32 = 0.0;
/// Maximum allowed continuous reasoning effort gate.
pub const MAX_EFFORT_GATE: f32 = 1.0;

const RMS_EPS: f64 = 1e-6;

/// Runtime inference policy governing adaptive recurrence, sparse attention budget, MoE router
/// sharpness, and continuous reasoning effort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(default)]
pub struct InferencePolicy {
    /// Adaptive recurrent/loop pass count (`1..=9`). `None` uses the model/server default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_passes: Option<u8>,
    /// Relative RMS state-delta threshold (`[0.0, 1.0]`) between consecutive loop passes.
    /// When `rms_delta(h_t, h_{t-1}) <= early_halt_rms` after pass `>= 1`, the loop halts early.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_halt_rms: Option<f32>,
    /// Dynamic QSA/LSA top-k sparse attention token budget (power of 2, `>= 256`, clamped to `<= kv_len`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_top_k: Option<usize>,
    /// MoE router logit temperature scaling (`logits / router_temp`, `[0.5, 2.0]`).
    /// `None` or `1.0` (within `1e-6`) takes the zero-overhead identity fast path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_temp: Option<f32>,
    /// Continuous reasoning-effort gate (`[0.0, 1.0]`) scaling dynamic reasoning token budgets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_gate: Option<f32>,
}

impl InferencePolicy {
    /// Validate every configured knob, rejecting `NaN`, `Inf`, and out-of-range values.
    pub fn validate(&self) -> Result<Self, String> {
        if let Some(passes) = self.loop_passes {
            if !(MIN_LOOP_PASSES..=MAX_LOOP_PASSES).contains(&passes) {
                return Err(format!(
                    "inference_policy.loop_passes must be in {MIN_LOOP_PASSES}..={MAX_LOOP_PASSES}, got {passes}"
                ));
            }
        }
        if let Some(rms) = self.early_halt_rms {
            if !rms.is_finite() || !(MIN_EARLY_HALT_RMS..=MAX_EARLY_HALT_RMS).contains(&rms) {
                return Err(format!(
                    "inference_policy.early_halt_rms must be finite in [{MIN_EARLY_HALT_RMS}, {MAX_EARLY_HALT_RMS}], got {rms}"
                ));
            }
        }
        if let Some(top_k) = self.qsa_top_k {
            if top_k < MIN_QSA_TOP_K || top_k > MAX_QSA_TOP_K || !top_k.is_power_of_two() {
                return Err(format!(
                    "inference_policy.qsa_top_k must be a power of 2 in {MIN_QSA_TOP_K}..={MAX_QSA_TOP_K}, got {top_k}"
                ));
            }
        }
        if let Some(temp) = self.router_temp {
            if !temp.is_finite() || !(MIN_ROUTER_TEMP..=MAX_ROUTER_TEMP).contains(&temp) {
                return Err(format!(
                    "inference_policy.router_temp must be finite in [{MIN_ROUTER_TEMP}, {MAX_ROUTER_TEMP}], got {temp}"
                ));
            }
        }
        if let Some(gate) = self.effort_gate {
            if !gate.is_finite() || !(MIN_EFFORT_GATE..=MAX_EFFORT_GATE).contains(&gate) {
                return Err(format!(
                    "inference_policy.effort_gate must be finite in [{MIN_EFFORT_GATE}, {MAX_EFFORT_GATE}], got {gate}"
                ));
            }
        }
        Ok(*self)
    }

    /// Merge this (request-level) policy with fallback `defaults`; explicit fields on `self` win.
    #[inline]
    pub const fn merge_with_default(&self, defaults: &Self) -> Self {
        Self {
            loop_passes: match self.loop_passes {
                Some(v) => Some(v),
                None => defaults.loop_passes,
            },
            early_halt_rms: match self.early_halt_rms {
                Some(v) => Some(v),
                None => defaults.early_halt_rms,
            },
            qsa_top_k: match self.qsa_top_k {
                Some(v) => Some(v),
                None => defaults.qsa_top_k,
            },
            router_temp: match self.router_temp {
                Some(v) => Some(v),
                None => defaults.router_temp,
            },
            effort_gate: match self.effort_gate {
                Some(v) => Some(v),
                None => defaults.effort_gate,
            },
        }
    }

    /// Return the active MoE router temperature only when scaling is actually required
    /// (`Some(t)` where `t` is finite, positive, and `|t - 1.0| >= 1e-6`).
    #[inline]
    pub fn active_router_temp(&self) -> Option<f32> {
        self.router_temp
            .filter(|&t| t.is_finite() && t > 0.0 && (t - 1.0).abs() >= ROUTER_TEMP_IDENTITY_EPS)
    }

    /// Fast-path zero-overhead guard: returns `true` when no non-identity policy knob is active.
    #[inline]
    pub fn is_default(&self) -> bool {
        self.loop_passes.is_none()
            && self.early_halt_rms.is_none()
            && self.qsa_top_k.is_none()
            && self.active_router_temp().is_none()
            && self.effort_gate.is_none()
    }

    /// Scale MoE router logits in place (`logits[i] /= router_temp`).
    /// Takes a zero-overhead immediate return when `router_temp` is `None` or `1.0`.
    #[inline]
    pub fn scale_router_logits(&self, logits: &mut [f32]) {
        let Some(temp) = self.active_router_temp() else {
            return;
        };
        let inv = 1.0f32 / temp;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }

    /// Scale a device/host router logits tensor (`logits / router_temp`).
    /// Skips kernel launch and allocation completely when `router_temp` is `None` or `1.0`.
    #[inline]
    pub fn scale_router_logits_tensor(&self, logits: &Tensor) -> MlResult<Tensor> {
        let Some(temp) = self.active_router_temp() else {
            return Ok(logits.clone());
        };
        logits.affine(1.0 / f64::from(temp), 0.0)
    }

    /// Returns `true` when `early_halt_rms` is configured and `prev_rms_diff <= early_halt_rms`.
    #[inline]
    pub fn should_early_halt(&self, prev_rms_diff: f32) -> bool {
        self.early_halt_rms
            .is_some_and(|threshold| prev_rms_diff.is_finite() && prev_rms_diff <= threshold)
    }

    /// Effective QSA/LSA top-k token budget given the layer/config `default_top_k`.
    #[inline]
    pub const fn effective_qsa_top_k(&self, default_top_k: usize) -> usize {
        match self.qsa_top_k {
            Some(k) => k,
            None => default_top_k,
        }
    }

    /// Effective QSA/LSA top-k token budget clamped to `kv_len` (when `kv_len > 0`).
    #[inline]
    pub fn effective_qsa_top_k_for_kv(&self, default_top_k: usize, kv_len: usize) -> usize {
        let k = self.effective_qsa_top_k(default_top_k);
        if kv_len == 0 {
            k
        } else {
            k.min(kv_len)
        }
    }

    /// Effective reasoning token budget derived from `effort_gate` (`[0.0, 1.0]`).
    /// Returns `max_tokens` unchanged when `effort_gate` is `None`.
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn effective_reasoning_budget(&self, max_tokens: usize) -> usize {
        let Some(gate) = self.effort_gate else {
            return max_tokens;
        };
        if !gate.is_finite() {
            return max_tokens;
        }
        let g = f64::from(gate.clamp(MIN_EFFORT_GATE, MAX_EFFORT_GATE));
        if g <= 0.0 {
            return 0;
        }
        if g >= 1.0 {
            return max_tokens;
        }
        ((max_tokens as f64) * g)
            .round()
            .clamp(0.0, max_tokens as f64) as usize
    }

    /// Deterministic prefix-cache partition tag for knobs that alter KV/hidden trajectories
    /// (`router_temp`, `qsa_top_k`, `early_halt_rms`). Returns `None` when none are active so
    /// default requests share prefix cache with zero change.
    pub fn cache_salt_tag(&self) -> Option<String> {
        let rt = self.active_router_temp();
        let qk = self.qsa_top_k;
        let eh = self.early_halt_rms;
        if rt.is_none() && qk.is_none() && eh.is_none() {
            return None;
        }
        let mut parts = Vec::with_capacity(3);
        if let Some(t) = rt {
            parts.push(format!("rt={}", t.to_bits()));
        }
        if let Some(k) = qk {
            parts.push(format!("qk={k}"));
        }
        if let Some(e) = eh {
            parts.push(format!("eh={}", e.to_bits()));
        }
        Some(format!("policy:{}", parts.join(",")))
    }
}

/// SIMD-friendly, zero-allocation relative RMS delta between two hidden-state slices:
///
/// ```text
/// rms_delta_f32(a, b) = ||a - b||_2 / (max(||a||_2, ||b||_2) + 1e-6)
/// ```
///
/// Symmetric, scale-invariant (`0.0` for identical states, bounded in `[0, 2]`), and directly
/// comparable to [`InferencePolicy::early_halt_rms`] (`[0.0, 1.0]`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn rms_delta_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let a = &a[..n];
    let b = &b[..n];

    // 4-way unrolled accumulators let LLVM auto-vectorize cleanly on NEON/AVX2/AVX-512.
    let mut diff0 = 0.0f64;
    let mut diff1 = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut diff3 = 0.0f64;
    let mut norm_a0 = 0.0f64;
    let mut norm_a1 = 0.0f64;
    let mut norm_b0 = 0.0f64;
    let mut norm_b1 = 0.0f64;

    let chunks = n / 4;
    let mut i = 0usize;
    while i < chunks * 4 {
        let a0 = f64::from(a[i]);
        let a1 = f64::from(a[i + 1]);
        let a2 = f64::from(a[i + 2]);
        let a3 = f64::from(a[i + 3]);
        let b0 = f64::from(b[i]);
        let b1 = f64::from(b[i + 1]);
        let b2 = f64::from(b[i + 2]);
        let b3 = f64::from(b[i + 3]);

        let d0 = a0 - b0;
        let d1 = a1 - b1;
        let d2 = a2 - b2;
        let d3 = a3 - b3;

        diff0 += d0 * d0;
        diff1 += d1 * d1;
        diff2 += d2 * d2;
        diff3 += d3 * d3;

        norm_a0 += a0 * a0 + a1 * a1;
        norm_a1 += a2 * a2 + a3 * a3;
        norm_b0 += b0 * b0 + b1 * b1;
        norm_b1 += b2 * b2 + b3 * b3;

        i += 4;
    }

    let mut diff_sq = (diff0 + diff1) + (diff2 + diff3);
    let mut norm_a_sq = norm_a0 + norm_a1;
    let mut norm_b_sq = norm_b0 + norm_b1;

    while i < n {
        let ai = f64::from(a[i]);
        let bi = f64::from(b[i]);
        let di = ai - bi;
        diff_sq += di * di;
        norm_a_sq += ai * ai;
        norm_b_sq += bi * bi;
        i += 1;
    }

    let ref_norm = norm_a_sq.max(norm_b_sq).max(0.0).sqrt();
    let delta = diff_sq.max(0.0).sqrt() / (ref_norm + RMS_EPS);
    delta as f32
}

/// Zero-allocation exact log-softmax margin and negative log-likelihood for a single token:
///
/// - `margin = log_p(target) - max_{j != target} log_p(j)`
/// - `nll = -log_p(target)`
///
/// Computed in two linear scans with `f64` log-sum-exp normalization so large logits (`±1e4`)
/// never overflow/underflow and ties with another index yield exact `margin == 0.0`.
/// Returns `(f32::NEG_INFINITY, f32::INFINITY)` when `logits` is empty or `target_id >= logits.len()`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn logprob_margin(logits: &[f32], target_id: usize) -> (f32, f32) {
    let n = logits.len();
    if n == 0 || target_id >= n {
        return (f32::NEG_INFINITY, f32::INFINITY);
    }
    let target_val = logits[target_id];
    if !target_val.is_finite() {
        if target_val.is_nan() {
            return (f32::NAN, f32::NAN);
        }
        return (f32::NEG_INFINITY, f32::INFINITY);
    }
    if n == 1 {
        return (f32::INFINITY, 0.0);
    }

    // Pass 1: find max_{j != target} and max_all across [0..target_id) and (target_id..n).
    // Splitting around `target_id` avoids a branch on every element so LLVM vectorizes the scan.
    let mut max_other = f32::NEG_INFINITY;
    for &v in &logits[..target_id] {
        if v > max_other {
            max_other = v;
        }
    }
    for &v in &logits[target_id + 1..] {
        if v > max_other {
            max_other = v;
        }
    }

    let max_all = if target_val > max_other {
        target_val
    } else {
        max_other
    };
    let max_all_f64 = f64::from(max_all);
    let target_f64 = f64::from(target_val);

    // Since log_p(j) = logits[j] - log_z, log_z cancels exactly in log_p(target) - log_p(j):
    // margin = logits[target] - max_{j != target} logits[j].
    let margin = if max_other == f32::NEG_INFINITY {
        f32::INFINITY
    } else {
        (target_f64 - f64::from(max_other)) as f32
    };

    // Pass 2: numerically stable log-sum-exp in f64 for exact NLL = log_z - target.
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut sum3 = 0.0f64;
    let chunks = n / 4;
    let mut i = 0usize;
    while i < chunks * 4 {
        let v0 = logits[i];
        let v1 = logits[i + 1];
        let v2 = logits[i + 2];
        let v3 = logits[i + 3];
        if v0.is_finite() {
            sum0 += (f64::from(v0) - max_all_f64).exp();
        }
        if v1.is_finite() {
            sum1 += (f64::from(v1) - max_all_f64).exp();
        }
        if v2.is_finite() {
            sum2 += (f64::from(v2) - max_all_f64).exp();
        }
        if v3.is_finite() {
            sum3 += (f64::from(v3) - max_all_f64).exp();
        }
        i += 4;
    }
    let mut sum_exp = (sum0 + sum1) + (sum2 + sum3);
    while i < n {
        let vi = logits[i];
        if vi.is_finite() {
            sum_exp += (f64::from(vi) - max_all_f64).exp();
        }
        i += 1;
    }

    let nll = ((max_all_f64 + sum_exp.ln()) - target_f64).max(0.0) as f32;
    (margin, nll)
}

/// Zero-allocation batch writer computing `(margin, nll)` for each `(row, target_id)`.
/// Uses Rayon parallelism automatically for larger batches (`target_ids.len() >= 16`).
pub fn logprob_margin_batch_into(
    logits: &[f32],
    vocab_size: usize,
    target_ids: &[usize],
    out: &mut [(f32, f32)],
) {
    assert!(vocab_size > 0, "vocab_size must be > 0");
    let count = target_ids.len().min(out.len());
    assert!(
        logits.len() >= count * vocab_size,
        "logits slice length {} is smaller than {} * {}",
        logits.len(),
        count,
        vocab_size
    );
    let out = &mut out[..count];
    let targets = &target_ids[..count];
    if count >= 16 {
        out.par_iter_mut().enumerate().for_each(|(row, slot)| {
            let start = row * vocab_size;
            *slot = logprob_margin(&logits[start..start + vocab_size], targets[row]);
        });
    } else {
        for (row, slot) in out.iter_mut().enumerate() {
            let start = row * vocab_size;
            *slot = logprob_margin(&logits[start..start + vocab_size], targets[row]);
        }
    }
}

/// Batch zero-decode scorer returning `(margin, nll)` for each `(row, target_id)`.
pub fn logprob_margin_batch(
    logits: &[f32],
    vocab_size: usize,
    target_ids: &[usize],
) -> Vec<(f32, f32)> {
    let mut out = vec![(0.0f32, 0.0f32); target_ids.len()];
    logprob_margin_batch_into(logits, vocab_size, target_ids, &mut out);
    out
}

/// Aggregate summary over a batch of `(margin, nll)` token scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LogprobMarginSummary {
    pub mean_margin: f32,
    pub mean_nll: f32,
    pub min_margin: f32,
    pub top1_accuracy: f32,
    pub count: usize,
}

/// Summarize a slice of `(margin, nll)` token scores.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn summarize_logprob_margins(scores: &[(f32, f32)]) -> LogprobMarginSummary {
    if scores.is_empty() {
        return LogprobMarginSummary::default();
    }
    let mut sum_margin = 0.0f64;
    let mut sum_nll = 0.0f64;
    let mut min_margin = f32::INFINITY;
    let mut top1_hits = 0usize;
    for &(margin, nll) in scores {
        sum_margin += f64::from(margin);
        sum_nll += f64::from(nll);
        if margin < min_margin {
            min_margin = margin;
        }
        if margin > 0.0 {
            top1_hits += 1;
        }
    }
    let denom = scores.len() as f64;
    LogprobMarginSummary {
        mean_margin: (sum_margin / denom) as f32,
        mean_nll: (sum_nll / denom) as f32,
        min_margin,
        top1_accuracy: (top1_hits as f64 / denom) as f32,
        count: scores.len(),
    }
}

// ============================================================================
// Process-wide server default & forward-step thread-local policy hooks
// ============================================================================

static HAS_DEFAULT_POLICY: AtomicBool = AtomicBool::new(false);

fn default_policy_slot() -> &'static RwLock<InferencePolicy> {
    static DEFAULT_POLICY: OnceLock<RwLock<InferencePolicy>> = OnceLock::new();
    DEFAULT_POLICY.get_or_init(|| RwLock::new(InferencePolicy::default()))
}

/// Install a validated server-wide default [`InferencePolicy`].
pub fn set_default_inference_policy(policy: InferencePolicy) -> Result<(), String> {
    let validated = policy.validate()?;
    if let Ok(mut guard) = default_policy_slot().write() {
        *guard = validated;
    }
    HAS_DEFAULT_POLICY.store(!validated.is_default(), Ordering::Release);
    Ok(())
}

/// Clear the server-wide default [`InferencePolicy`] back to all-`None`.
pub fn clear_default_inference_policy() {
    if let Ok(mut guard) = default_policy_slot().write() {
        *guard = InferencePolicy::default();
    }
    HAS_DEFAULT_POLICY.store(false, Ordering::Release);
}

/// Read the active server-wide default [`InferencePolicy`].
#[inline]
pub fn default_inference_policy() -> InferencePolicy {
    if !HAS_DEFAULT_POLICY.load(Ordering::Acquire) {
        return InferencePolicy::default();
    }
    default_policy_slot().read().map(|g| *g).unwrap_or_default()
}

thread_local! {
    static STEP_POLICY_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static STEP_POLICY: Cell<InferencePolicy> = const { Cell::new(InferencePolicy {
        loop_passes: None,
        early_halt_rms: None,
        qsa_top_k: None,
        router_temp: None,
        effort_gate: None,
    }) };
}

/// RAII guard restoring the previous thread-local step [`InferencePolicy`] on drop.
pub struct StepPolicyGuard {
    prev_active: bool,
    prev_policy: InferencePolicy,
}

impl Drop for StepPolicyGuard {
    fn drop(&mut self) {
        STEP_POLICY_ACTIVE.with(|a| a.set(self.prev_active));
        STEP_POLICY.with(|p| p.set(self.prev_policy));
    }
}

/// Enter a scoped thread-local [`InferencePolicy`] for the current forward step (or test).
pub fn enter_step_policy(policy: InferencePolicy) -> StepPolicyGuard {
    let prev_active = STEP_POLICY_ACTIVE.with(|a| a.replace(!policy.is_default()));
    let prev_policy = STEP_POLICY.with(|p| p.replace(policy));
    StepPolicyGuard {
        prev_active,
        prev_policy,
    }
}

/// Set the thread-local active [`InferencePolicy`] for a forward step (`announce_forward`).
#[inline]
pub(crate) fn set_step_policy(policy: InferencePolicy) {
    if policy.is_default() {
        STEP_POLICY_ACTIVE.with(|a| a.set(false));
        STEP_POLICY.with(|p| p.set(InferencePolicy::default()));
    } else {
        STEP_POLICY.with(|p| p.set(policy));
        STEP_POLICY_ACTIVE.with(|a| a.set(true));
    }
}

/// Clear the thread-local active [`InferencePolicy`] at the end of a forward step (`finish_forward_step`).
#[inline]
pub(crate) fn clear_step_policy() {
    STEP_POLICY_ACTIVE.with(|a| a.set(false));
    STEP_POLICY.with(|p| p.set(InferencePolicy::default()));
}

/// Read the effective [`InferencePolicy`] for the current thread/forward step.
/// Falls back to the process-wide default when no per-step override is active.
#[inline]
pub fn active_step_policy() -> InferencePolicy {
    let active = STEP_POLICY_ACTIVE.with(Cell::get);
    if active {
        STEP_POLICY.with(Cell::get)
    } else {
        default_inference_policy()
    }
}

/// Fast-path lookup for active MoE `router_temp` (`None` when default / `1.0`).
#[inline]
pub fn active_router_temp() -> Option<f32> {
    if STEP_POLICY_ACTIVE.with(Cell::get) {
        return STEP_POLICY.with(Cell::get).active_router_temp();
    }
    if !HAS_DEFAULT_POLICY.load(Ordering::Acquire) {
        return None;
    }
    default_inference_policy().active_router_temp()
}

/// Fast-path lookup for active dynamic `qsa_top_k` override (`None` when default).
#[inline]
pub fn active_qsa_top_k() -> Option<usize> {
    if STEP_POLICY_ACTIVE.with(Cell::get) {
        return STEP_POLICY.with(Cell::get).qsa_top_k;
    }
    if !HAS_DEFAULT_POLICY.load(Ordering::Acquire) {
        return None;
    }
    default_inference_policy().qsa_top_k
}

/// Fast-path lookup for active `early_halt_rms` override (`None` when default).
#[inline]
pub fn active_early_halt_rms() -> Option<f32> {
    if STEP_POLICY_ACTIVE.with(Cell::get) {
        return STEP_POLICY.with(Cell::get).early_halt_rms;
    }
    if !HAS_DEFAULT_POLICY.load(Ordering::Acquire) {
        return None;
    }
    default_inference_policy().early_halt_rms
}

/// Fast-path tensor scaling using the currently active step/server `router_temp`.
/// Returns `None` when identity (`router_temp` is `None` or `1.0`), avoiding even cloning.
#[inline]
pub(crate) fn maybe_scale_active_router_logits(logits: &Tensor) -> MlResult<Option<Tensor>> {
    let Some(temp) = active_router_temp() else {
        return Ok(None);
    };
    Ok(Some(logits.affine(1.0 / f64::from(temp), 0.0)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn policy_validation_accepts_valid_and_rejects_bad_bounds() {
        let default = InferencePolicy::default();
        assert!(default.is_default());
        assert_eq!(default.validate().unwrap(), default);

        let full = InferencePolicy {
            loop_passes: Some(3),
            early_halt_rms: Some(0.05),
            qsa_top_k: Some(2048),
            router_temp: Some(0.85),
            effort_gate: Some(0.75),
        };
        assert!(!full.is_default());
        assert_eq!(full.validate().unwrap(), full);

        // Identity router_temp == 1.0 counts as default fast path.
        let id_temp = InferencePolicy {
            router_temp: Some(1.0),
            ..Default::default()
        };
        assert!(id_temp.validate().is_ok());
        assert!(id_temp.is_default());
        assert!(id_temp.active_router_temp().is_none());

        // Bounds & NaN/Inf rejections.
        assert!(InferencePolicy {
            loop_passes: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(InferencePolicy {
            loop_passes: Some(10),
            ..Default::default()
        }
        .validate()
        .is_err());

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            assert!(
                InferencePolicy {
                    early_halt_rms: Some(bad),
                    ..Default::default()
                }
                .validate()
                .is_err(),
                "expected early_halt_rms={bad} to fail"
            );
            assert!(
                InferencePolicy {
                    effort_gate: Some(bad),
                    ..Default::default()
                }
                .validate()
                .is_err(),
                "expected effort_gate={bad} to fail"
            );
        }

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.49, 2.01, 0.0] {
            assert!(
                InferencePolicy {
                    router_temp: Some(bad),
                    ..Default::default()
                }
                .validate()
                .is_err(),
                "expected router_temp={bad} to fail"
            );
        }

        for bad in [0, 128, 255, 300, 1000, 3072, 131_072] {
            assert!(
                InferencePolicy {
                    qsa_top_k: Some(bad),
                    ..Default::default()
                }
                .validate()
                .is_err(),
                "expected qsa_top_k={bad} to fail"
            );
        }
        for good in [256, 512, 1024, 2048, 4096, 8192, 16384, 65536] {
            assert!(InferencePolicy {
                qsa_top_k: Some(good),
                ..Default::default()
            }
            .validate()
            .is_ok());
        }
    }

    #[test]
    fn rms_delta_and_early_halt_exact_math() {
        let a = vec![1.0f32, 2.0, -3.0, 4.0, 0.5, -1.5, 2.5, -0.5];
        assert_eq!(rms_delta_f32(&a, &a), 0.0);
        assert_eq!(rms_delta_f32(&[], &[]), 0.0);

        // Small perturbation: converged state.
        let b: Vec<f32> = a.iter().map(|&v| v + 0.01).collect();
        let d_small = rms_delta_f32(&a, &b);
        let d_small_sym = rms_delta_f32(&b, &a);
        assert!((d_small - d_small_sym).abs() < 1e-7);

        // Verify against exact f64 formula.
        let diff_norm = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            .sqrt();
        let na = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let nb = b.iter().map(|&y| f64::from(y).powi(2)).sum::<f64>().sqrt();
        let expected = (diff_norm / (na.max(nb) + 1e-6)) as f32;
        assert!((d_small - expected).abs() < 1e-6);

        // Large perturbation: unconverged state.
        let c: Vec<f32> = a.iter().map(|&v| -v).collect();
        let d_large = rms_delta_f32(&a, &c);
        assert!(d_large > 1.9);

        let policy = InferencePolicy {
            early_halt_rms: Some(0.05),
            ..Default::default()
        };
        assert!(policy.should_early_halt(d_small));
        assert!(!policy.should_early_halt(d_large));
        assert!(!policy.should_early_halt(f32::NAN));
        assert!(!InferencePolicy::default().should_early_halt(0.0));
    }

    #[test]
    fn router_temp_sharpening_softening_and_identity_fast_path() {
        let base = vec![2.0f32, 1.0, 0.5, -0.5, -1.0, 0.0, 1.5, 0.25];

        // Identity (None and Some(1.0)): bit-identical.
        let mut s_none = base.clone();
        InferencePolicy::default().scale_router_logits(&mut s_none);
        assert_eq!(s_none, base);

        let mut s_one = base.clone();
        InferencePolicy {
            router_temp: Some(1.0),
            ..Default::default()
        }
        .scale_router_logits(&mut s_one);
        assert_eq!(s_one, base);

        let softmax_stats = |logits: &[f32]| -> (f32, f32) {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = logits.iter().map(|&v| f64::from(v - max_v).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let probs: Vec<f64> = exps.iter().map(|&e| e / sum).collect();
            let top1 = probs.iter().copied().fold(0.0f64, f64::max) as f32;
            let entropy = -probs
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|&p| p * p.ln())
                .sum::<f64>() as f32;
            (top1, entropy)
        };

        let (top1_base, ent_base) = softmax_stats(&base);

        // Sharpening (temp < 1.0) increases top-1 weight and lowers entropy.
        let mut sharp = base.clone();
        InferencePolicy {
            router_temp: Some(0.5),
            ..Default::default()
        }
        .scale_router_logits(&mut sharp);
        let (top1_sharp, ent_sharp) = softmax_stats(&sharp);
        assert!(top1_sharp > top1_base);
        assert!(ent_sharp < ent_base);

        // Softening (temp > 1.0) decreases top-1 weight and raises entropy.
        let mut soft = base.clone();
        InferencePolicy {
            router_temp: Some(2.0),
            ..Default::default()
        }
        .scale_router_logits(&mut soft);
        let (top1_soft, ent_soft) = softmax_stats(&soft);
        assert!(top1_soft < top1_base);
        assert!(ent_soft > ent_base);

        // Tensor helper matches slice helper exactly and preserves identity bit-for-bit.
        let t = Tensor::from_vec(base.clone(), (1, base.len()), &Device::Cpu).unwrap();
        let t_id = InferencePolicy {
            router_temp: Some(1.0),
            ..Default::default()
        }
        .scale_router_logits_tensor(&t)
        .unwrap();
        assert_eq!(t_id.flatten_all().unwrap().to_vec1::<f32>().unwrap(), base);

        let t_sharp = InferencePolicy {
            router_temp: Some(0.5),
            ..Default::default()
        }
        .scale_router_logits_tensor(&t)
        .unwrap();
        assert_eq!(
            t_sharp.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            sharp
        );
    }

    #[test]
    fn effort_gate_and_qsa_top_k_helpers() {
        let default = InferencePolicy::default();
        assert_eq!(default.effective_qsa_top_k(4096), 4096);
        assert_eq!(default.effective_qsa_top_k_for_kv(4096, 2048), 2048);
        assert_eq!(default.effective_reasoning_budget(8192), 8192);

        let low = InferencePolicy {
            qsa_top_k: Some(1024),
            effort_gate: Some(0.0),
            ..Default::default()
        };
        assert_eq!(low.effective_qsa_top_k(4096), 1024);
        assert_eq!(low.effective_qsa_top_k_for_kv(4096, 512), 512);
        assert_eq!(low.effective_qsa_top_k_for_kv(4096, 24_576), 1024);
        assert_eq!(low.effective_reasoning_budget(8192), 0);

        let mid = InferencePolicy {
            effort_gate: Some(0.25),
            ..Default::default()
        };
        assert_eq!(mid.effective_reasoning_budget(4000), 1000);

        let high = InferencePolicy {
            effort_gate: Some(1.0),
            ..Default::default()
        };
        assert_eq!(high.effective_reasoning_budget(4000), 4000);
    }

    #[test]
    fn logprob_margin_numerical_stability_ties_and_f64_reference() {
        // Exact f64 reference helper.
        let ref_f64 = |logits: &[f32], target: usize| -> (f64, f64) {
            let max_v = logits
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
            let log_z = max_v + sum_exp.ln();
            let log_p_target = f64::from(logits[target]) - log_z;
            let max_other_log_p = logits
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != target)
                .map(|(_, &v)| f64::from(v) - log_z)
                .fold(f64::NEG_INFINITY, f64::max);
            (log_p_target - max_other_log_p, -log_p_target)
        };

        // Case 1: Large logits (+10000 scale) — must not overflow to NaN/Inf.
        let large = vec![10_000.0f32, 10_002.5, 9_999.0, 10_001.0, 9_995.0];
        let (m, nll) = logprob_margin(&large, 1);
        let (rm, rnll) = ref_f64(&large, 1);
        assert!(m.is_finite() && nll.is_finite());
        assert!((f64::from(m) - rm).abs() < 1e-5);
        assert!((f64::from(nll) - rnll).abs() < 1e-5);
        assert!((m - 1.5).abs() < 1e-5);

        // Case 2: Large negative logits (-10000 scale) — must not underflow.
        let neg = vec![-10_000.0f32, -10_003.0, -9_998.5, -10_001.0];
        let (m_neg, nll_neg) = logprob_margin(&neg, 0);
        let (rm_neg, rnll_neg) = ref_f64(&neg, 0);
        assert!((f64::from(m_neg) - rm_neg).abs() < 1e-5);
        assert!((f64::from(nll_neg) - rnll_neg).abs() < 1e-5);
        assert!(m_neg < 0.0);

        // Case 3: Exact tie between target and another index -> margin == 0.0.
        let tied = vec![3.0f32, 5.0, 5.0, 1.0];
        let (m_tie, nll_tie) = logprob_margin(&tied, 1);
        let (rm_tie, rnll_tie) = ref_f64(&tied, 1);
        assert_eq!(m_tie, 0.0);
        assert!((f64::from(m_tie) - rm_tie).abs() < 1e-6);
        assert!((f64::from(nll_tie) - rnll_tie).abs() < 1e-6);

        // Case 4: Batch helper & summary.
        let vocab = 5;
        let mut batch_logits = Vec::new();
        batch_logits.extend_from_slice(&[1.0f32, 4.0, 0.0, -1.0, 2.0]);
        batch_logits.extend_from_slice(&[3.0f32, 1.0, 2.0, 0.0, -2.0]);
        batch_logits.extend_from_slice(&[0.5f32, 0.5, 2.0, 1.0, 0.0]);
        let targets = [1usize, 2, 2];
        let scores = logprob_margin_batch(&batch_logits, vocab, &targets);
        assert_eq!(scores.len(), 3);
        assert!(scores[0].0 > 0.0); // hit
        assert!(scores[1].0 < 0.0); // miss
        assert!(scores[2].0 > 0.0); // hit
        let summary = summarize_logprob_margins(&scores);
        assert_eq!(summary.count, 3);
        assert!((summary.top1_accuracy - (2.0 / 3.0)).abs() < 1e-5);
        assert_eq!(summary.min_margin, scores[1].0);
    }

    #[test]
    fn step_policy_guard_restores_previous_state() {
        clear_default_inference_policy();
        assert!(active_router_temp().is_none());
        assert!(active_qsa_top_k().is_none());
        assert!(active_early_halt_rms().is_none());

        {
            let _g1 = enter_step_policy(InferencePolicy {
                router_temp: Some(0.8),
                qsa_top_k: Some(2048),
                early_halt_rms: Some(0.04),
                ..Default::default()
            });
            assert_eq!(active_router_temp(), Some(0.8));
            assert_eq!(active_qsa_top_k(), Some(2048));
            assert_eq!(active_early_halt_rms(), Some(0.04));

            {
                let _g2 = enter_step_policy(InferencePolicy {
                    router_temp: Some(1.25),
                    ..Default::default()
                });
                assert_eq!(active_router_temp(), Some(1.25));
                assert!(active_qsa_top_k().is_none());
            }

            assert_eq!(active_router_temp(), Some(0.8));
            assert_eq!(active_qsa_top_k(), Some(2048));
        }

        assert!(active_router_temp().is_none());
        assert!(active_qsa_top_k().is_none());
        assert!(active_early_halt_rms().is_none());
    }

    #[test]
    fn moe_router_topk_honors_active_router_temp_and_preserves_identity_bits() {
        let logits_vec = vec![
            2.1f32, 1.4, 0.8, 0.2, -0.3, -1.1, 1.9, 0.5, 0.1, -0.7, 1.2, 0.9, -0.2, 0.4, 1.6, -0.9,
        ];
        let logits = Tensor::from_vec(logits_vec, (1, 16), &Device::Cpu).unwrap();
        let cfg = crate::ops::MoeRouterTopKConfig {
            top_k: 4,
            score_function: crate::ops::MoeRouterScoreFunction::Softmax,
            selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
            renormalize: true,
            norm_min: 0.0,
            output_scale: 1.0,
            logit_clip: None,
        };

        let out_default = {
            let _g = enter_step_policy(InferencePolicy::default());
            crate::ops::moe_router_topk(&logits, cfg, None, None).unwrap()
        };
        let out_one = {
            let _g = enter_step_policy(InferencePolicy {
                router_temp: Some(1.0),
                ..Default::default()
            });
            crate::ops::moe_router_topk(&logits, cfg, None, None).unwrap()
        };
        let w_def = out_default
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_one = out_one
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            w_def.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            w_one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "router_temp=1.0 must produce bit-identical MoE router weights"
        );

        let out_sharp = {
            let _g = enter_step_policy(InferencePolicy {
                router_temp: Some(0.5),
                ..Default::default()
            });
            crate::ops::moe_router_topk(&logits, cfg, None, None).unwrap()
        };
        let out_soft = {
            let _g = enter_step_policy(InferencePolicy {
                router_temp: Some(2.0),
                ..Default::default()
            });
            crate::ops::moe_router_topk(&logits, cfg, None, None).unwrap()
        };
        let w_sharp = out_sharp
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_soft = out_soft
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let max_w = |w: &[f32]| w.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_w(&w_sharp) > max_w(&w_def),
            "temp<1 sharpens top-1 MoE weight"
        );
        assert!(
            max_w(&w_soft) < max_w(&w_def),
            "temp>1 softens top-1 MoE weight"
        );
    }
}
