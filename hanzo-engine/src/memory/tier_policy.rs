//! Explicit optimization-minimal 4-tier memory compilation policy for Zen 7.
//!
//! This module governs **memory compilation escalation** strictly independently from
//! **inference recurrence policy** (multi-pass loop execution). Selecting or escalating
//! a memory compilation tier here has zero coupling to inference pass counts (`L = 1`
//! remains the inference default regardless of which compilation tier produced a memory
//! artifact).
//!
//! # Escalation Ladder (Optimization-Minimal)
//!
//! Evaluation ALWAYS starts at Tier 0 and advances at most one tier at a time, stopping
//! immediately as soon as all acceptance criteria succeed:
//!
//! 1. [`MemoryCompilationTier::Tier0EvidenceRetrieval`] — Default: record correction
//!    and provenance, retrieve into working context. Zero parametric writes, zero gradient
//!    steps. Escalate ONLY if required behavior still fails on development probes.
//! 2. [`MemoryCompilationTier::Tier1DirectMemoryUpdate`] — Default parametric path: direct
//!    sparse N-gram / EngramEdit writes into explicitly addressable slots. Zero gradient
//!    steps. Escalate ONLY if coverage/behavior remains insufficient on generated-answer probes.
//! 3. [`MemoryCompilationTier::Tier2ConstrainedLocalFit`] — Closed-form ridge / AlphaEdit /
//!    covariance-constrained local fitting over frozen representations with preservation
//!    constraints. Zero gradient steps. A **nonlinear generated-answer evaluation is
//!    mandatory** even when the closed-form residual reaches `0.0`. Escalate ONLY if
//!    residual failures remain AFTER the artifact passes structural checks and nonlinear
//!    generated-answer evaluation.
//! 4. [`MemoryCompilationTier::Tier3BoundedAutograd`] — Escalated fallback ONLY: trains
//!    the smallest declared parameter subset ([`TrainableVariableManifest`], with frozen
//!    base Zen 7 weights) under an explicit [`Tier3Budget`], stopping immediately when
//!    acceptance succeeds OR any step, memory, interference-norm, or preservation-KL budget
//!    is exhausted.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Explicit 4-tier memory programming ladder ordered from cheapest (non-parametric) to
/// most expensive (bounded autograd fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MemoryCompilationTier {
    /// Tier 0 (Default): record correction + provenance, retrieve into working context.
    /// Zero parametric writes and zero gradient steps.
    Tier0EvidenceRetrieval = 0,
    /// Tier 1 (Default parametric path): direct sparse N-gram / EngramEdit writes into
    /// explicitly addressable slots. Zero gradient steps.
    Tier1DirectMemoryUpdate = 1,
    /// Tier 2: closed-form ridge / AlphaEdit / covariance-constrained local fitting over
    /// frozen representations with preservation constraints. Zero gradient steps.
    Tier2ConstrainedLocalFit = 2,
    /// Tier 3 (Escalated fallback ONLY): bounded autograd over the smallest declared
    /// trainable parameter subset under explicit compute/memory/interference/KL budgets.
    Tier3BoundedAutograd = 3,
}

impl MemoryCompilationTier {
    /// Numeric tier level (`0..=3`).
    #[inline]
    pub const fn level(self) -> u8 {
        self as u8
    }

    /// Next more expressive tier in the ladder, or `None` at Tier 3.
    #[inline]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Tier0EvidenceRetrieval => Some(Self::Tier1DirectMemoryUpdate),
            Self::Tier1DirectMemoryUpdate => Some(Self::Tier2ConstrainedLocalFit),
            Self::Tier2ConstrainedLocalFit => Some(Self::Tier3BoundedAutograd),
            Self::Tier3BoundedAutograd => None,
        }
    }

    /// Whether this tier performs any parametric memory writes.
    #[inline]
    pub const fn is_parametric(self) -> bool {
        !matches!(self, Self::Tier0EvidenceRetrieval)
    }

    /// Whether this tier uses iterative gradient optimization.
    #[inline]
    pub const fn uses_gradient_optimization(self) -> bool {
        matches!(self, Self::Tier3BoundedAutograd)
    }

    /// Canonical machine-readable tier identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0EvidenceRetrieval => "tier0_evidence_retrieval",
            Self::Tier1DirectMemoryUpdate => "tier1_direct_memory_update",
            Self::Tier2ConstrainedLocalFit => "tier2_constrained_local_fit",
            Self::Tier3BoundedAutograd => "tier3_bounded_autograd",
        }
    }
}

impl fmt::Display for MemoryCompilationTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Measured end-to-end probe outcome for a candidate memory compilation tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierProbeOutcome {
    /// Recall measured on generated-answer development probes (`0.0..=1.0`).
    pub generated_answer_recall: f64,
    /// Retention measured on unrelated control probes (`0.0..=1.0`).
    pub control_retention: f64,
    /// Structural integrity checks (schema, tensor shapes, finite values, hash/manifest).
    pub structural_ok: bool,
    /// Tenant/namespace isolation verification passed.
    pub isolation_ok: bool,
    /// Clean rollback to previous MVCC snapshot verified.
    pub rollback_ok: bool,
}

impl TierProbeOutcome {
    /// Returns `true` when numerical metrics are finite and within `[0.0, 1.0]`.
    pub fn metrics_valid(&self) -> bool {
        self.generated_answer_recall.is_finite()
            && (0.0..=1.0).contains(&self.generated_answer_recall)
            && self.control_retention.is_finite()
            && (0.0..=1.0).contains(&self.control_retention)
    }
}

/// Acceptance thresholds that a tier's [`TierProbeOutcome`] must satisfy to stop escalation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierAcceptanceCriteria {
    /// Minimum required recall on generated-answer probes (`0.0..=1.0`).
    pub min_generated_answer_recall: f64,
    /// Minimum required retention on control probes (`0.0..=1.0`).
    pub min_control_retention: f64,
    /// Require `structural_ok == true`.
    pub require_structural_ok: bool,
    /// Require `isolation_ok == true`.
    pub require_isolation_ok: bool,
    /// Require `rollback_ok == true`.
    pub require_rollback_ok: bool,
}

impl Default for TierAcceptanceCriteria {
    fn default() -> Self {
        Self {
            min_generated_answer_recall: 0.95,
            min_control_retention: 0.98,
            require_structural_ok: true,
            require_isolation_ok: true,
            require_rollback_ok: true,
        }
    }
}

/// Result of checking a [`TierProbeOutcome`] against [`TierAcceptanceCriteria`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierProbeVerdict {
    pub passed: bool,
    pub failure_reasons: Vec<String>,
}

impl TierAcceptanceCriteria {
    /// Evaluate a probe outcome fail-closed against all configured acceptance criteria.
    pub fn evaluate(&self, outcome: &TierProbeOutcome) -> TierProbeVerdict {
        let mut failures = Vec::new();
        if !outcome.metrics_valid() {
            failures.push(format!(
                "invalid probe metrics (recall={}, retention={})",
                outcome.generated_answer_recall, outcome.control_retention
            ));
        } else {
            if outcome.generated_answer_recall < self.min_generated_answer_recall {
                failures.push(format!(
                    "generated_answer_recall {:.4} < required {:.4}",
                    outcome.generated_answer_recall, self.min_generated_answer_recall
                ));
            }
            if outcome.control_retention < self.min_control_retention {
                failures.push(format!(
                    "control_retention {:.4} < required {:.4}",
                    outcome.control_retention, self.min_control_retention
                ));
            }
        }
        if self.require_structural_ok && !outcome.structural_ok {
            failures.push("structural_ok is false".to_string());
        }
        if self.require_isolation_ok && !outcome.isolation_ok {
            failures.push("isolation_ok is false".to_string());
        }
        if self.require_rollback_ok && !outcome.rollback_ok {
            failures.push("rollback_ok is false".to_string());
        }
        TierProbeVerdict {
            passed: failures.is_empty(),
            failure_reasons: failures,
        }
    }
}

/// Allowed parameter subsets for Tier 3 bounded autograd. Pretrained base Zen 7 weights
/// are never part of this enum and must remain frozen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrainableVariableKind {
    /// Explicitly addressed sparse N-gram / PLE overlay slot delta.
    SparseMemorySlot,
    /// Low-rank `ple_value` projection delta.
    LowRankValueProjection,
    /// Contextual MoDE router gate vector/temperature/bias.
    ContextualRouterGate,
    /// Scoped memory-only residual adapter attached to frozen representations.
    ScopedMemoryAdapter,
}

/// Single declared trainable parameter tensor in a [`TrainableVariableManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainableVariableSpec {
    /// Canonical parameter name (must be non-empty).
    pub name: String,
    /// Restricted memory-subsystem parameter class.
    pub kind: TrainableVariableKind,
    /// Number of scalar trainable parameters in this tensor.
    pub param_count: u64,
    /// Resident parameter footprint in bytes.
    pub memory_bytes: u64,
    /// Optional layer index this memory variable attaches to.
    pub layer_index: Option<usize>,
}

/// Explicit declaration of the smallest parameter subset permitted to train under
/// [`MemoryCompilationTier::Tier3BoundedAutograd`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainableVariableManifest {
    /// Declared trainable tensors. Must be non-empty.
    pub variables: Vec<TrainableVariableSpec>,
    /// Hard safety invariant: pretrained Zen 7 base model weights MUST remain frozen.
    pub base_weights_frozen: bool,
    /// Declared optimizer + activation scratch memory footprint in bytes.
    pub optimizer_state_bytes: u64,
}

impl TrainableVariableManifest {
    /// Construct a manifest with `base_weights_frozen = true`.
    pub fn new(variables: Vec<TrainableVariableSpec>, optimizer_state_bytes: u64) -> Self {
        Self {
            variables,
            base_weights_frozen: true,
            optimizer_state_bytes,
        }
    }

    /// Total scalar trainable parameter count across all declared variables.
    pub fn total_params(&self) -> u64 {
        self.variables
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(v.param_count))
    }

    /// Total declared memory footprint (variables + optimizer/activation state).
    pub fn total_memory_bytes(&self) -> u64 {
        let param_bytes = self
            .variables
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(v.memory_bytes));
        param_bytes.saturating_add(self.optimizer_state_bytes)
    }

    /// Deterministic SHA-256 hex digest of this manifest for audit receipts.
    pub fn sha256_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"hanzo.zen7.tier3.manifest.v1\0");
        h.update([u8::from(self.base_weights_frozen)]);
        h.update(self.optimizer_state_bytes.to_le_bytes());
        h.update((self.variables.len() as u64).to_le_bytes());
        for var in &self.variables {
            h.update((var.name.len() as u64).to_le_bytes());
            h.update(var.name.as_bytes());
            let kind_tag: u8 = match var.kind {
                TrainableVariableKind::SparseMemorySlot => 1,
                TrainableVariableKind::LowRankValueProjection => 2,
                TrainableVariableKind::ContextualRouterGate => 3,
                TrainableVariableKind::ScopedMemoryAdapter => 4,
            };
            h.update([kind_tag]);
            h.update(var.param_count.to_le_bytes());
            h.update(var.memory_bytes.to_le_bytes());
            match var.layer_index {
                Some(idx) => {
                    h.update([1u8]);
                    h.update((idx as u64).to_le_bytes());
                }
                None => h.update([0u8]),
            }
        }
        let digest = h.finalize();
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Validate manifest invariants against a [`Tier3Budget`].
    pub fn validate(&self, budget: &Tier3Budget) -> std::result::Result<(), String> {
        if !self.base_weights_frozen {
            return Err("Tier 3 manifest must keep Zen 7 base weights frozen".to_string());
        }
        if self.variables.is_empty() {
            return Err("Tier 3 manifest must declare at least one trainable variable".to_string());
        }
        for var in &self.variables {
            if var.name.trim().is_empty() {
                return Err("Tier 3 manifest contains a variable with an empty name".to_string());
            }
            if var.param_count == 0 {
                return Err(format!(
                    "Tier 3 variable `{}` has param_count == 0",
                    var.name
                ));
            }
        }
        let declared_mem = self.total_memory_bytes();
        if declared_mem > budget.max_memory_bytes {
            return Err(format!(
                "Tier 3 manifest memory {declared_mem} bytes exceeds budget {} bytes",
                budget.max_memory_bytes
            ));
        }
        Ok(())
    }
}

/// Hard resource and preservation budget governing [`MemoryCompilationTier::Tier3BoundedAutograd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tier3Budget {
    /// Maximum gradient optimization steps permitted.
    pub max_steps: usize,
    /// Maximum resident memory in bytes (parameters + optimizer + scratch).
    pub max_memory_bytes: u64,
    /// Maximum allowed L2 interference norm against frozen preservation subspace.
    pub max_interference_norm: f64,
    /// Maximum allowed KL divergence on control preservation distribution.
    pub max_preservation_kl: f64,
}

impl Default for Tier3Budget {
    fn default() -> Self {
        Self {
            max_steps: 32,
            max_memory_bytes: 64 * 1024 * 1024, // 64 MiB
            max_interference_norm: 0.25,
            max_preservation_kl: 0.05,
        }
    }
}

impl Tier3Budget {
    /// Validate that all budget limits are finite and non-negative.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.max_interference_norm.is_finite() || self.max_interference_norm < 0.0 {
            return Err(format!(
                "invalid max_interference_norm: {}",
                self.max_interference_norm
            ));
        }
        if !self.max_preservation_kl.is_finite() || self.max_preservation_kl < 0.0 {
            return Err(format!(
                "invalid max_preservation_kl: {}",
                self.max_preservation_kl
            ));
        }
        Ok(())
    }

    /// Check whether a completed Tier 3 step breached any safety or memory budget.
    pub fn check_step_limits(
        &self,
        memory_bytes: u64,
        interference_norm: f64,
        preservation_kl: f64,
    ) -> Option<Tier3StopReason> {
        if memory_bytes > self.max_memory_bytes {
            return Some(Tier3StopReason::MemoryBudgetExhausted {
                memory_bytes,
                max_memory_bytes: self.max_memory_bytes,
            });
        }
        if !interference_norm.is_finite() || interference_norm > self.max_interference_norm {
            return Some(Tier3StopReason::InterferenceNormExceeded {
                norm: interference_norm,
                max_interference_norm: self.max_interference_norm,
            });
        }
        if !preservation_kl.is_finite() || preservation_kl > self.max_preservation_kl {
            return Some(Tier3StopReason::PreservationKlExceeded {
                kl: preservation_kl,
                max_preservation_kl: self.max_preservation_kl,
            });
        }
        None
    }
}

/// Structured stop reason for [`MemoryCompilationTier::Tier3BoundedAutograd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Tier3StopReason {
    /// Acceptance criteria succeeded before or at `max_steps`; training halted immediately.
    AcceptedEarly { step: usize },
    /// Reached `max_steps` without satisfying acceptance criteria.
    StepBudgetExhausted { steps_run: usize, max_steps: usize },
    /// Exceeded `max_memory_bytes`.
    MemoryBudgetExhausted {
        memory_bytes: u64,
        max_memory_bytes: u64,
    },
    /// Exceeded `max_interference_norm` (or produced non-finite norm).
    InterferenceNormExceeded {
        norm: f64,
        max_interference_norm: f64,
    },
    /// Exceeded `max_preservation_kl` (or produced non-finite KL).
    PreservationKlExceeded { kl: f64, max_preservation_kl: f64 },
    /// Manifest failed validation prior to running any step.
    InvalidManifest { reason: String },
    /// Budget failed validation prior to running any step.
    InvalidBudget { reason: String },
}

/// Cumulative or per-tier resource expenditure recorded in [`TierDecisionReceipt`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TierResourceSpend {
    /// Serialized/written artifact or evidence bytes.
    pub bytes_written: u64,
    /// Non-parametric evidence records written (Tier 0).
    pub evidence_records_written: u64,
    /// Direct or fitted parametric slot/delta writes (Tiers 1–3; always 0 at Tier 0).
    pub parametric_writes: u64,
    /// Closed-form ridge / AlphaEdit local solves performed (Tier 2).
    pub closed_form_solves: u64,
    /// Autograd optimization steps executed (Tier 3 ONLY; always 0 at Tiers 0–2).
    pub gradient_steps: usize,
    /// Peak resident memory observed during this tier in bytes.
    pub peak_memory_bytes: u64,
    /// Wall-clock time spent in milliseconds.
    pub wall_ms: f64,
}

impl TierResourceSpend {
    /// Accumulate another spend record into `self`.
    pub fn accumulate(&mut self, other: &Self) {
        self.bytes_written = self.bytes_written.saturating_add(other.bytes_written);
        self.evidence_records_written = self
            .evidence_records_written
            .saturating_add(other.evidence_records_written);
        self.parametric_writes = self
            .parametric_writes
            .saturating_add(other.parametric_writes);
        self.closed_form_solves = self
            .closed_form_solves
            .saturating_add(other.closed_form_solves);
        self.gradient_steps = self.gradient_steps.saturating_add(other.gradient_steps);
        self.peak_memory_bytes = self.peak_memory_bytes.max(other.peak_memory_bytes);
        self.wall_ms += other.wall_ms;
    }
}

/// Output produced by executing Tier 0 (evidence + provenance retrieval).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tier0StageOutput {
    /// Non-empty provenance record identifier for auditability.
    pub provenance_id: String,
    /// Number of evidence/correction entries recorded.
    pub evidence_records_written: u64,
    /// Evidence payload bytes recorded.
    pub bytes_written: u64,
    /// Wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Development probe evaluation after retrieving evidence into working context.
    pub probe: TierProbeOutcome,
}

/// Output produced by executing Tier 1 (direct sparse N-gram / EngramEdit slot write).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tier1StageOutput {
    /// Number of sparse N-gram / addressable memory slots written.
    pub slot_writes: u64,
    /// Delta bytes written.
    pub bytes_written: u64,
    /// Wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Generated-answer probe evaluation after direct slot update.
    pub probe: TierProbeOutcome,
}

/// Output produced by executing Tier 2 (closed-form constrained local fit).
///
/// Even when `closed_form_residual == 0.0`, `nonlinear_probe` is **mandatory**: linear
/// closed-form optimality over frozen features does not guarantee end-to-end generated-answer
/// recall through Zen 7's nonlinear PLE gate and attention layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tier2StageOutput {
    /// Linear / closed-form residual norm from ridge / AlphaEdit solve.
    pub closed_form_residual: f64,
    /// Parametric memory writes produced by the closed-form fit.
    pub parametric_writes: u64,
    /// Artifact bytes written.
    pub bytes_written: u64,
    /// Peak memory used during the closed-form solve in bytes.
    pub peak_memory_bytes: u64,
    /// Wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Mandatory end-to-end nonlinear generated-answer probe outcome.
    /// `None` indicates the nonlinear eval was omitted and MUST prevent acceptance.
    pub nonlinear_probe: Option<TierProbeOutcome>,
}

/// Output produced by one optimization step of Tier 3 (bounded autograd).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tier3StepOutput {
    /// 1-indexed step number just executed.
    pub step: usize,
    /// Observed peak memory in bytes during this step.
    pub memory_bytes: u64,
    /// Observed L2 interference norm against frozen preservation subspace.
    pub interference_norm: f64,
    /// Observed KL divergence on preservation control set.
    pub preservation_kl: f64,
    /// Bytes written / checkpointed by this step.
    pub bytes_written: u64,
    /// Parametric variable writes performed by this step.
    pub parametric_writes: u64,
    /// Wall-clock duration of this step in milliseconds.
    pub wall_ms: f64,
    /// End-to-end probe evaluation after this step.
    pub probe: TierProbeOutcome,
}

/// Structured audit record for a single tier attempted by [`TierEscalationEngine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierAttemptRecord {
    pub tier: MemoryCompilationTier,
    pub probe: Option<TierProbeOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closed_form_residual: Option<f64>,
    pub nonlinear_eval_executed: bool,
    pub accepted: bool,
    pub decision_reason: String,
    pub spend: TierResourceSpend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier3_stop_reason: Option<Tier3StopReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier3_manifest_digest: Option<String>,
}

/// Terminal status of a [`TierDecisionReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TierDecisionStatus {
    /// Selected tier satisfied all acceptance criteria.
    Accepted,
    /// Reached Tier 3 and exhausted step, memory, interference, or KL budget without acceptance.
    ExhaustedBudget,
    /// Stopped without acceptance due to policy cap, missing mandatory nonlinear check,
    /// failed structural check, or invalid Tier 3 manifest/budget.
    BlockedByPolicy,
}

/// Complete, auditable receipt emitted by [`TierEscalationEngine::evaluate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierDecisionReceipt {
    pub request_id: String,
    pub status: TierDecisionStatus,
    /// Accepted tier (`Some` iff `status == TierDecisionStatus::Accepted`).
    pub selected_tier: Option<MemoryCompilationTier>,
    /// Highest tier that was attempted before stopping.
    pub highest_tier_attempted: MemoryCompilationTier,
    /// Stage-by-stage audit trail in strict escalating order (`Tier0 -> ...`).
    pub attempts: Vec<TierAttemptRecord>,
    /// Aggregated bytes/compute spent across all attempted tiers.
    pub total_spend: TierResourceSpend,
    /// Human-readable explanation of why escalation stopped.
    pub final_reason: String,
    /// Explicit contract invariant: memory compilation tier escalation is strictly
    /// decoupled from inference recurrence policy (always `true`).
    pub decoupled_from_inference_recurrence: bool,
}

impl TierDecisionReceipt {
    /// Ordered list of tiers attempted during evaluation.
    pub fn tiers_attempted(&self) -> Vec<MemoryCompilationTier> {
        self.attempts.iter().map(|a| a.tier).collect()
    }

    /// Total parametric writes across all attempted tiers.
    #[inline]
    pub fn total_parametric_writes(&self) -> u64 {
        self.total_spend.parametric_writes
    }

    /// Total gradient optimization steps across all attempted tiers.
    #[inline]
    pub fn total_gradient_steps(&self) -> usize {
        self.total_spend.gradient_steps
    }

    /// Total bytes written across all attempted tiers.
    #[inline]
    pub fn total_bytes_written(&self) -> u64 {
        self.total_spend.bytes_written
    }
}

/// Configuration for [`TierEscalationEngine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierEscalationConfig {
    /// Acceptance thresholds evaluated after every stage.
    pub acceptance: TierAcceptanceCriteria,
    /// Upper cap on the highest tier permitted to run (defaults to Tier 3).
    pub max_tier: MemoryCompilationTier,
    /// Explicit hard resource & preservation budget for Tier 3 bounded autograd.
    pub tier3_budget: Tier3Budget,
}

impl Default for TierEscalationConfig {
    fn default() -> Self {
        Self {
            acceptance: TierAcceptanceCriteria::default(),
            max_tier: MemoryCompilationTier::Tier3BoundedAutograd,
            tier3_budget: Tier3Budget::default(),
        }
    }
}

/// Stage execution callbacks invoked lazily by [`TierEscalationEngine`].
///
/// Higher tiers are ONLY invoked if every cheaper tier failed acceptance, ensuring zero
/// wasted parametric writes or gradient steps whenever a cheaper tier suffices.
pub trait TierStageRunner {
    /// Execute Tier 0 (record correction + provenance, retrieve into context, run dev probes).
    fn run_tier0(&mut self) -> Tier0StageOutput;

    /// Execute Tier 1 (direct sparse N-gram / EngramEdit slot write + generated-answer probes).
    fn run_tier1(&mut self) -> Tier1StageOutput;

    /// Execute Tier 2 (closed-form constrained local fit + mandatory nonlinear generated-answer eval).
    fn run_tier2(&mut self) -> Tier2StageOutput;

    /// Return the declared smallest trainable parameter subset for Tier 3.
    fn tier3_manifest(&self) -> TrainableVariableManifest;

    /// Execute one bounded autograd step (`step` is 1-indexed in `1..=max_steps`).
    fn run_tier3_step(
        &mut self,
        step: usize,
        manifest: &TrainableVariableManifest,
    ) -> Tier3StepOutput;
}

/// Optimization-minimal tier escalation state machine.
///
/// Guarantees:
/// - Never skips a cheaper tier that already satisfies [`TierAcceptanceCriteria`].
/// - Always starts at [`MemoryCompilationTier::Tier0EvidenceRetrieval`].
/// - Enforces mandatory nonlinear generated-answer evaluation after Tier 2 even when
///   `closed_form_residual == 0.0`.
/// - Enforces [`TrainableVariableManifest`] validation and hard [`Tier3Budget`] bounds
///   at Tier 3, stopping immediately on acceptance or budget exhaustion.
/// - Maintains strict separation from inference recurrence policy.
#[derive(Clone, Debug)]
pub struct TierEscalationEngine {
    config: TierEscalationConfig,
}

impl TierEscalationEngine {
    pub fn new(config: TierEscalationConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &TierEscalationConfig {
        &self.config
    }

    /// Run optimization-minimal tier escalation from Tier 0 upward, emitting a
    /// [`TierDecisionReceipt`].
    pub fn evaluate<R: TierStageRunner>(
        &self,
        request_id: impl Into<String>,
        runner: &mut R,
    ) -> TierDecisionReceipt {
        let request_id = request_id.into();
        let mut attempts = Vec::new();
        let mut total_spend = TierResourceSpend::default();

        // ---------------------------------------------------------------------
        // Tier 0: Evidence + provenance retrieval (non-parametric, 0 grad steps)
        // ---------------------------------------------------------------------
        let t0 = runner.run_tier0();
        let t0_spend = TierResourceSpend {
            bytes_written: t0.bytes_written,
            evidence_records_written: t0.evidence_records_written,
            parametric_writes: 0,
            closed_form_solves: 0,
            gradient_steps: 0,
            peak_memory_bytes: t0.bytes_written,
            wall_ms: t0.wall_ms,
        };
        total_spend.accumulate(&t0_spend);

        let mut t0_verdict = self.config.acceptance.evaluate(&t0.probe);
        if t0.provenance_id.trim().is_empty() {
            t0_verdict.passed = false;
            t0_verdict
                .failure_reasons
                .push("Tier 0 provenance_id is empty".to_string());
        }
        if t0_verdict.passed {
            let reason = format!(
                "accepted at Tier 0 (provenance={}, recall={:.4}, retention={:.4}); 0 parametric writes, 0 gradient steps",
                t0.provenance_id, t0.probe.generated_answer_recall, t0.probe.control_retention
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier0EvidenceRetrieval,
                probe: Some(t0.probe),
                closed_form_residual: None,
                nonlinear_eval_executed: true,
                accepted: true,
                decision_reason: reason.clone(),
                spend: t0_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::Accepted,
                selected_tier: Some(MemoryCompilationTier::Tier0EvidenceRetrieval),
                highest_tier_attempted: MemoryCompilationTier::Tier0EvidenceRetrieval,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let t0_reason = format!(
            "Tier 0 failed acceptance ({}); escalating to Tier 1",
            t0_verdict.failure_reasons.join("; ")
        );
        attempts.push(TierAttemptRecord {
            tier: MemoryCompilationTier::Tier0EvidenceRetrieval,
            probe: Some(t0.probe),
            closed_form_residual: None,
            nonlinear_eval_executed: true,
            accepted: false,
            decision_reason: t0_reason.clone(),
            spend: t0_spend,
            tier3_stop_reason: None,
            tier3_manifest_digest: None,
        });

        if self.config.max_tier < MemoryCompilationTier::Tier1DirectMemoryUpdate {
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier0EvidenceRetrieval,
                attempts,
                total_spend,
                final_reason: format!(
                    "{t0_reason}, blocked because max_tier={}",
                    self.config.max_tier
                ),
                decoupled_from_inference_recurrence: true,
            };
        }

        // ---------------------------------------------------------------------
        // Tier 1: Direct sparse N-gram / EngramEdit memory update (0 grad steps)
        // ---------------------------------------------------------------------
        let t1 = runner.run_tier1();
        let t1_spend = TierResourceSpend {
            bytes_written: t1.bytes_written,
            evidence_records_written: 0,
            parametric_writes: t1.slot_writes,
            closed_form_solves: 0,
            gradient_steps: 0,
            peak_memory_bytes: t1.bytes_written,
            wall_ms: t1.wall_ms,
        };
        total_spend.accumulate(&t1_spend);

        let t1_verdict = self.config.acceptance.evaluate(&t1.probe);
        if t1_verdict.passed {
            let reason = format!(
                "accepted at Tier 1 (slot_writes={}, recall={:.4}, retention={:.4}); 0 gradient steps",
                t1.slot_writes, t1.probe.generated_answer_recall, t1.probe.control_retention
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier1DirectMemoryUpdate,
                probe: Some(t1.probe),
                closed_form_residual: None,
                nonlinear_eval_executed: true,
                accepted: true,
                decision_reason: reason.clone(),
                spend: t1_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::Accepted,
                selected_tier: Some(MemoryCompilationTier::Tier1DirectMemoryUpdate),
                highest_tier_attempted: MemoryCompilationTier::Tier1DirectMemoryUpdate,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let t1_reason = format!(
            "Tier 1 failed acceptance ({}); escalating to Tier 2",
            t1_verdict.failure_reasons.join("; ")
        );
        attempts.push(TierAttemptRecord {
            tier: MemoryCompilationTier::Tier1DirectMemoryUpdate,
            probe: Some(t1.probe),
            closed_form_residual: None,
            nonlinear_eval_executed: true,
            accepted: false,
            decision_reason: t1_reason.clone(),
            spend: t1_spend,
            tier3_stop_reason: None,
            tier3_manifest_digest: None,
        });

        if self.config.max_tier < MemoryCompilationTier::Tier2ConstrainedLocalFit {
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier1DirectMemoryUpdate,
                attempts,
                total_spend,
                final_reason: format!(
                    "{t1_reason}, blocked because max_tier={}",
                    self.config.max_tier
                ),
                decoupled_from_inference_recurrence: true,
            };
        }

        // ---------------------------------------------------------------------
        // Tier 2: Closed-form ridge / AlphaEdit constrained local fit (0 grad steps)
        // Mandatory structural check + nonlinear generated-answer eval even when
        // closed_form_residual == 0.0!
        // ---------------------------------------------------------------------
        let t2 = runner.run_tier2();
        let t2_spend = TierResourceSpend {
            bytes_written: t2.bytes_written,
            evidence_records_written: 0,
            parametric_writes: t2.parametric_writes,
            closed_form_solves: 1,
            gradient_steps: 0,
            peak_memory_bytes: t2.peak_memory_bytes.max(t2.bytes_written),
            wall_ms: t2.wall_ms,
        };
        total_spend.accumulate(&t2_spend);

        if !t2.closed_form_residual.is_finite() || t2.closed_form_residual < 0.0 {
            let reason = format!(
                "Tier 2 closed-form residual is invalid ({}); blocking escalation",
                t2.closed_form_residual
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                probe: t2.nonlinear_probe,
                closed_form_residual: Some(t2.closed_form_residual),
                nonlinear_eval_executed: false,
                accepted: false,
                decision_reason: reason.clone(),
                spend: t2_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let Some(t2_probe) = t2.nonlinear_probe else {
            let reason = format!(
                "Tier 2 nonlinear generated-answer eval is mandatory even with closed_form_residual={:.6}; refusing acceptance and blocking Tier 3 escalation",
                t2.closed_form_residual
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                probe: None,
                closed_form_residual: Some(t2.closed_form_residual),
                nonlinear_eval_executed: false,
                accepted: false,
                decision_reason: reason.clone(),
                spend: t2_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        };

        let t2_verdict = self.config.acceptance.evaluate(&t2_probe);
        if t2_verdict.passed {
            let reason = format!(
                "accepted at Tier 2 (closed_form_residual={:.6}, nonlinear recall={:.4}, retention={:.4}); 0 gradient steps",
                t2.closed_form_residual,
                t2_probe.generated_answer_recall,
                t2_probe.control_retention
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                probe: Some(t2_probe),
                closed_form_residual: Some(t2.closed_form_residual),
                nonlinear_eval_executed: true,
                accepted: true,
                decision_reason: reason.clone(),
                spend: t2_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::Accepted,
                selected_tier: Some(MemoryCompilationTier::Tier2ConstrainedLocalFit),
                highest_tier_attempted: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        // Tier 2 escalation invariant: escalate ONLY AFTER artifact passes structural checks
        // and nonlinear generated-answer eval still shows residual failures.
        if !t2_probe.structural_ok {
            let reason = format!(
                "Tier 2 artifact failed structural checks ({}); blocking escalation to Tier 3 until structural integrity passes",
                t2_verdict.failure_reasons.join("; ")
            );
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                probe: Some(t2_probe),
                closed_form_residual: Some(t2.closed_form_residual),
                nonlinear_eval_executed: true,
                accepted: false,
                decision_reason: reason.clone(),
                spend: t2_spend,
                tier3_stop_reason: None,
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let t2_reason = format!(
            "Tier 2 structural checks passed (closed_form_residual={:.6}) but nonlinear generated-answer eval failed ({}); escalating to Tier 3",
            t2.closed_form_residual,
            t2_verdict.failure_reasons.join("; ")
        );
        attempts.push(TierAttemptRecord {
            tier: MemoryCompilationTier::Tier2ConstrainedLocalFit,
            probe: Some(t2_probe),
            closed_form_residual: Some(t2.closed_form_residual),
            nonlinear_eval_executed: true,
            accepted: false,
            decision_reason: t2_reason.clone(),
            spend: t2_spend,
            tier3_stop_reason: None,
            tier3_manifest_digest: None,
        });

        if self.config.max_tier < MemoryCompilationTier::Tier3BoundedAutograd {
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier2ConstrainedLocalFit,
                attempts,
                total_spend,
                final_reason: format!(
                    "{t2_reason}, blocked because max_tier={}",
                    self.config.max_tier
                ),
                decoupled_from_inference_recurrence: true,
            };
        }

        // ---------------------------------------------------------------------
        // Tier 3: Bounded autograd fallback ONLY
        // ---------------------------------------------------------------------
        let budget = &self.config.tier3_budget;
        if let Err(err) = budget.validate() {
            let reason = format!("Tier 3 budget invalid: {err}");
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier3BoundedAutograd,
                probe: None,
                closed_form_residual: None,
                nonlinear_eval_executed: false,
                accepted: false,
                decision_reason: reason.clone(),
                spend: TierResourceSpend::default(),
                tier3_stop_reason: Some(Tier3StopReason::InvalidBudget { reason: err }),
                tier3_manifest_digest: None,
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let manifest = runner.tier3_manifest();
        let manifest_digest = manifest.sha256_hex();
        if let Err(err) = manifest.validate(budget) {
            let reason = format!("Tier 3 manifest rejected: {err}");
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier3BoundedAutograd,
                probe: None,
                closed_form_residual: None,
                nonlinear_eval_executed: false,
                accepted: false,
                decision_reason: reason.clone(),
                spend: TierResourceSpend::default(),
                tier3_stop_reason: Some(Tier3StopReason::InvalidManifest { reason: err }),
                tier3_manifest_digest: Some(manifest_digest),
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::BlockedByPolicy,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        if budget.max_steps == 0 {
            let stop = Tier3StopReason::StepBudgetExhausted {
                steps_run: 0,
                max_steps: 0,
            };
            let reason = "Tier 3 halted immediately: max_steps == 0".to_string();
            attempts.push(TierAttemptRecord {
                tier: MemoryCompilationTier::Tier3BoundedAutograd,
                probe: None,
                closed_form_residual: None,
                nonlinear_eval_executed: false,
                accepted: false,
                decision_reason: reason.clone(),
                spend: TierResourceSpend::default(),
                tier3_stop_reason: Some(stop),
                tier3_manifest_digest: Some(manifest_digest),
            });
            return TierDecisionReceipt {
                request_id,
                status: TierDecisionStatus::ExhaustedBudget,
                selected_tier: None,
                highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
                attempts,
                total_spend,
                final_reason: reason,
                decoupled_from_inference_recurrence: true,
            };
        }

        let mut t3_spend = TierResourceSpend {
            peak_memory_bytes: manifest.total_memory_bytes(),
            ..TierResourceSpend::default()
        };
        let mut last_probe: Option<TierProbeOutcome> = None;

        for step in 1..=budget.max_steps {
            let out = runner.run_tier3_step(step, &manifest);
            let step_spend = TierResourceSpend {
                bytes_written: out.bytes_written,
                evidence_records_written: 0,
                parametric_writes: out.parametric_writes,
                closed_form_solves: 0,
                gradient_steps: 1,
                peak_memory_bytes: out.memory_bytes.max(manifest.total_memory_bytes()),
                wall_ms: out.wall_ms,
            };
            t3_spend.accumulate(&step_spend);
            total_spend.accumulate(&step_spend);

            // Safety/budget limits are checked BEFORE acceptance: a step that violates
            // memory, interference-norm, or preservation-KL bounds is never accepted.
            if let Some(stop_reason) = budget.check_step_limits(
                step_spend.peak_memory_bytes,
                out.interference_norm,
                out.preservation_kl,
            ) {
                let reason = format!(
                    "Tier 3 hard-stopped at step {step}/{}: {stop_reason:?}",
                    budget.max_steps
                );
                attempts.push(TierAttemptRecord {
                    tier: MemoryCompilationTier::Tier3BoundedAutograd,
                    probe: Some(out.probe),
                    closed_form_residual: None,
                    nonlinear_eval_executed: true,
                    accepted: false,
                    decision_reason: reason.clone(),
                    spend: t3_spend,
                    tier3_stop_reason: Some(stop_reason),
                    tier3_manifest_digest: Some(manifest_digest),
                });
                return TierDecisionReceipt {
                    request_id,
                    status: TierDecisionStatus::ExhaustedBudget,
                    selected_tier: None,
                    highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
                    attempts,
                    total_spend,
                    final_reason: reason,
                    decoupled_from_inference_recurrence: true,
                };
            }

            let verdict = self.config.acceptance.evaluate(&out.probe);
            if verdict.passed {
                let reason = format!(
                    "accepted at Tier 3 on step {step}/{} (recall={:.4}, retention={:.4}, interference={:.4}, kl={:.4})",
                    budget.max_steps,
                    out.probe.generated_answer_recall,
                    out.probe.control_retention,
                    out.interference_norm,
                    out.preservation_kl
                );
                attempts.push(TierAttemptRecord {
                    tier: MemoryCompilationTier::Tier3BoundedAutograd,
                    probe: Some(out.probe),
                    closed_form_residual: None,
                    nonlinear_eval_executed: true,
                    accepted: true,
                    decision_reason: reason.clone(),
                    spend: t3_spend,
                    tier3_stop_reason: Some(Tier3StopReason::AcceptedEarly { step }),
                    tier3_manifest_digest: Some(manifest_digest),
                });
                return TierDecisionReceipt {
                    request_id,
                    status: TierDecisionStatus::Accepted,
                    selected_tier: Some(MemoryCompilationTier::Tier3BoundedAutograd),
                    highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
                    attempts,
                    total_spend,
                    final_reason: reason,
                    decoupled_from_inference_recurrence: true,
                };
            }

            last_probe = Some(out.probe);
        }

        let stop = Tier3StopReason::StepBudgetExhausted {
            steps_run: budget.max_steps,
            max_steps: budget.max_steps,
        };
        let reason = format!(
            "Tier 3 exhausted step budget ({} steps) without meeting acceptance criteria",
            budget.max_steps
        );
        attempts.push(TierAttemptRecord {
            tier: MemoryCompilationTier::Tier3BoundedAutograd,
            probe: last_probe,
            closed_form_residual: None,
            nonlinear_eval_executed: true,
            accepted: false,
            decision_reason: reason.clone(),
            spend: t3_spend,
            tier3_stop_reason: Some(stop),
            tier3_manifest_digest: Some(manifest_digest),
        });
        TierDecisionReceipt {
            request_id,
            status: TierDecisionStatus::ExhaustedBudget,
            selected_tier: None,
            highest_tier_attempted: MemoryCompilationTier::Tier3BoundedAutograd,
            attempts,
            total_spend,
            final_reason: reason,
            decoupled_from_inference_recurrence: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passing_probe() -> TierProbeOutcome {
        TierProbeOutcome {
            generated_answer_recall: 0.98,
            control_retention: 0.99,
            structural_ok: true,
            isolation_ok: true,
            rollback_ok: true,
        }
    }

    fn failing_recall_probe(recall: f64) -> TierProbeOutcome {
        TierProbeOutcome {
            generated_answer_recall: recall,
            control_retention: 0.99,
            structural_ok: true,
            isolation_ok: true,
            rollback_ok: true,
        }
    }

    fn small_manifest() -> TrainableVariableManifest {
        TrainableVariableManifest::new(
            vec![TrainableVariableSpec {
                name: "memory.bank0.ple_value_delta_u".to_string(),
                kind: TrainableVariableKind::LowRankValueProjection,
                param_count: 16_384,
                memory_bytes: 65_536,
                layer_index: Some(12),
            }],
            131_072,
        )
    }

    struct ScriptedRunner {
        tier0: Tier0StageOutput,
        tier1: Tier1StageOutput,
        tier2: Tier2StageOutput,
        manifest: TrainableVariableManifest,
        tier3_steps: Vec<Tier3StepOutput>,
        tier0_calls: usize,
        tier1_calls: usize,
        tier2_calls: usize,
        tier3_calls: usize,
    }

    impl TierStageRunner for ScriptedRunner {
        fn run_tier0(&mut self) -> Tier0StageOutput {
            self.tier0_calls += 1;
            self.tier0.clone()
        }

        fn run_tier1(&mut self) -> Tier1StageOutput {
            self.tier1_calls += 1;
            self.tier1.clone()
        }

        fn run_tier2(&mut self) -> Tier2StageOutput {
            self.tier2_calls += 1;
            self.tier2.clone()
        }

        fn tier3_manifest(&self) -> TrainableVariableManifest {
            self.manifest.clone()
        }

        fn run_tier3_step(
            &mut self,
            step: usize,
            _manifest: &TrainableVariableManifest,
        ) -> Tier3StepOutput {
            self.tier3_calls += 1;
            self.tier3_steps
                .get(step - 1)
                .cloned()
                .unwrap_or_else(|| Tier3StepOutput {
                    step,
                    memory_bytes: 256 * 1024,
                    interference_norm: 0.05,
                    preservation_kl: 0.01,
                    bytes_written: 4096,
                    parametric_writes: 1,
                    wall_ms: 5.0,
                    probe: failing_recall_probe(0.60),
                })
        }
    }

    fn base_runner() -> ScriptedRunner {
        ScriptedRunner {
            tier0: Tier0StageOutput {
                provenance_id: "prov-zen7-001".to_string(),
                evidence_records_written: 2,
                bytes_written: 512,
                wall_ms: 1.2,
                probe: failing_recall_probe(0.50),
            },
            tier1: Tier1StageOutput {
                slot_writes: 12,
                bytes_written: 4096,
                wall_ms: 2.5,
                probe: failing_recall_probe(0.70),
            },
            tier2: Tier2StageOutput {
                closed_form_residual: 0.02,
                parametric_writes: 4,
                bytes_written: 16_384,
                peak_memory_bytes: 1_048_576,
                wall_ms: 14.0,
                nonlinear_probe: Some(failing_recall_probe(0.82)),
            },
            manifest: small_manifest(),
            tier3_steps: Vec::new(),
            tier0_calls: 0,
            tier1_calls: 0,
            tier2_calls: 0,
            tier3_calls: 0,
        }
    }

    #[test]
    fn tier0_suffices_stops_immediately_with_zero_parametric_writes_and_zero_grad_steps() {
        let engine = TierEscalationEngine::new(TierEscalationConfig::default());
        let mut runner = base_runner();
        runner.tier0.probe = passing_probe();

        let receipt = engine.evaluate("req-tier0-ok", &mut runner);

        assert_eq!(receipt.status, TierDecisionStatus::Accepted);
        assert_eq!(
            receipt.selected_tier,
            Some(MemoryCompilationTier::Tier0EvidenceRetrieval)
        );
        assert_eq!(
            receipt.highest_tier_attempted,
            MemoryCompilationTier::Tier0EvidenceRetrieval
        );
        assert_eq!(
            receipt.tiers_attempted(),
            vec![MemoryCompilationTier::Tier0EvidenceRetrieval]
        );
        assert_eq!(receipt.total_parametric_writes(), 0);
        assert_eq!(receipt.total_gradient_steps(), 0);
        assert_eq!(receipt.total_bytes_written(), 512);
        assert_eq!(runner.tier0_calls, 1);
        assert_eq!(runner.tier1_calls, 0);
        assert_eq!(runner.tier2_calls, 0);
        assert_eq!(runner.tier3_calls, 0);
        assert!(receipt.decoupled_from_inference_recurrence);
    }

    #[test]
    fn tier0_fails_tier1_suffices_stops_at_tier1_with_zero_grad_steps() {
        let engine = TierEscalationEngine::new(TierEscalationConfig::default());
        let mut runner = base_runner();
        runner.tier1.probe = passing_probe();

        let receipt = engine.evaluate("req-tier1-ok", &mut runner);

        assert_eq!(receipt.status, TierDecisionStatus::Accepted);
        assert_eq!(
            receipt.selected_tier,
            Some(MemoryCompilationTier::Tier1DirectMemoryUpdate)
        );
        assert_eq!(
            receipt.tiers_attempted(),
            vec![
                MemoryCompilationTier::Tier0EvidenceRetrieval,
                MemoryCompilationTier::Tier1DirectMemoryUpdate,
            ]
        );
        assert_eq!(receipt.total_parametric_writes(), 12);
        assert_eq!(receipt.total_gradient_steps(), 0);
        assert_eq!(runner.tier0_calls, 1);
        assert_eq!(runner.tier1_calls, 1);
        assert_eq!(runner.tier2_calls, 0);
        assert_eq!(runner.tier3_calls, 0);
    }

    #[test]
    fn tier2_zero_closed_form_residual_still_requires_nonlinear_generated_answer_eval() {
        let engine = TierEscalationEngine::new(TierEscalationConfig::default());

        // Case A: closed_form_residual == 0.0, but nonlinear_probe was skipped (`None`).
        // Must NOT accept and must NOT silently escalate to Tier 3.
        let mut runner_missing = base_runner();
        runner_missing.tier2.closed_form_residual = 0.0;
        runner_missing.tier2.nonlinear_probe = None;

        let receipt_missing = engine.evaluate("req-t2-missing-nonlinear", &mut runner_missing);
        assert_eq!(receipt_missing.status, TierDecisionStatus::BlockedByPolicy);
        assert_eq!(receipt_missing.selected_tier, None);
        assert_eq!(
            receipt_missing.highest_tier_attempted,
            MemoryCompilationTier::Tier2ConstrainedLocalFit
        );
        assert_eq!(runner_missing.tier3_calls, 0);
        assert!(
            !receipt_missing
                .attempts
                .last()
                .unwrap()
                .nonlinear_eval_executed
        );
        assert!(
            receipt_missing.final_reason.contains("mandatory"),
            "{}",
            receipt_missing.final_reason
        );

        // Case B: closed_form_residual == 0.0, nonlinear eval ran and FAILED recall (e.g.
        // nonlinear PLE gate suppression). Must NOT accept at Tier 2; escalates to Tier 3.
        let mut runner_failed_nonlinear = base_runner();
        runner_failed_nonlinear.tier2.closed_form_residual = 0.0;
        runner_failed_nonlinear.tier2.nonlinear_probe = Some(failing_recall_probe(0.40));
        runner_failed_nonlinear.tier3_steps = vec![Tier3StepOutput {
            step: 1,
            memory_bytes: 512 * 1024,
            interference_norm: 0.04,
            preservation_kl: 0.008,
            bytes_written: 8192,
            parametric_writes: 2,
            wall_ms: 9.0,
            probe: passing_probe(),
        }];

        let receipt_escalated = engine.evaluate(
            "req-t2-zero-res-nonlinear-fail",
            &mut runner_failed_nonlinear,
        );
        assert_eq!(receipt_escalated.status, TierDecisionStatus::Accepted);
        assert_eq!(
            receipt_escalated.selected_tier,
            Some(MemoryCompilationTier::Tier3BoundedAutograd)
        );
        assert_eq!(
            receipt_escalated.tiers_attempted(),
            vec![
                MemoryCompilationTier::Tier0EvidenceRetrieval,
                MemoryCompilationTier::Tier1DirectMemoryUpdate,
                MemoryCompilationTier::Tier2ConstrainedLocalFit,
                MemoryCompilationTier::Tier3BoundedAutograd,
            ]
        );
        assert_eq!(receipt_escalated.total_gradient_steps(), 1);
        assert_eq!(runner_failed_nonlinear.tier3_calls, 1);
    }

    #[test]
    fn tier2_structural_failure_blocks_escalation_to_tier3() {
        let engine = TierEscalationEngine::new(TierEscalationConfig::default());
        let mut runner = base_runner();
        runner.tier2.nonlinear_probe = Some(TierProbeOutcome {
            generated_answer_recall: 0.40,
            control_retention: 0.99,
            structural_ok: false,
            isolation_ok: true,
            rollback_ok: true,
        });

        let receipt = engine.evaluate("req-t2-bad-struct", &mut runner);
        assert_eq!(receipt.status, TierDecisionStatus::BlockedByPolicy);
        assert_eq!(receipt.selected_tier, None);
        assert_eq!(runner.tier3_calls, 0);
        assert_eq!(receipt.total_gradient_steps(), 0);
    }

    #[test]
    fn tier3_stops_early_on_acceptance_before_exhausting_max_steps() {
        let cfg = TierEscalationConfig {
            tier3_budget: Tier3Budget {
                max_steps: 10,
                max_memory_bytes: 16 * 1024 * 1024,
                max_interference_norm: 0.20,
                max_preservation_kl: 0.05,
            },
            ..TierEscalationConfig::default()
        };
        let engine = TierEscalationEngine::new(cfg);
        let mut runner = base_runner();
        runner.tier3_steps = vec![
            Tier3StepOutput {
                step: 1,
                memory_bytes: 512 * 1024,
                interference_norm: 0.03,
                preservation_kl: 0.005,
                bytes_written: 2048,
                parametric_writes: 1,
                wall_ms: 4.0,
                probe: failing_recall_probe(0.85),
            },
            Tier3StepOutput {
                step: 2,
                memory_bytes: 512 * 1024,
                interference_norm: 0.06,
                preservation_kl: 0.010,
                bytes_written: 2048,
                parametric_writes: 1,
                wall_ms: 4.0,
                probe: passing_probe(),
            },
            // Step 3 must never execute because step 2 succeeded.
            Tier3StepOutput {
                step: 3,
                memory_bytes: 512 * 1024,
                interference_norm: 0.09,
                preservation_kl: 0.020,
                bytes_written: 2048,
                parametric_writes: 1,
                wall_ms: 4.0,
                probe: passing_probe(),
            },
        ];

        let receipt = engine.evaluate("req-t3-early-stop", &mut runner);
        assert_eq!(receipt.status, TierDecisionStatus::Accepted);
        assert_eq!(
            receipt.selected_tier,
            Some(MemoryCompilationTier::Tier3BoundedAutograd)
        );
        assert_eq!(runner.tier3_calls, 2);
        assert_eq!(receipt.total_gradient_steps(), 2);
        let t3 = receipt.attempts.last().unwrap();
        assert_eq!(
            t3.tier3_stop_reason,
            Some(Tier3StopReason::AcceptedEarly { step: 2 })
        );
        assert!(t3
            .tier3_manifest_digest
            .as_ref()
            .is_some_and(|d| d.len() == 64));
    }

    #[test]
    fn tier3_hard_stops_on_step_memory_interference_and_kl_budgets() {
        // 1. Step budget exhaustion.
        let cfg_steps = TierEscalationConfig {
            tier3_budget: Tier3Budget {
                max_steps: 3,
                max_memory_bytes: 16 * 1024 * 1024,
                max_interference_norm: 0.25,
                max_preservation_kl: 0.05,
            },
            ..TierEscalationConfig::default()
        };
        let mut runner_steps = base_runner();
        let receipt_steps =
            TierEscalationEngine::new(cfg_steps).evaluate("req-t3-steps", &mut runner_steps);
        assert_eq!(receipt_steps.status, TierDecisionStatus::ExhaustedBudget);
        assert_eq!(receipt_steps.selected_tier, None);
        assert_eq!(runner_steps.tier3_calls, 3);
        assert_eq!(
            receipt_steps.attempts.last().unwrap().tier3_stop_reason,
            Some(Tier3StopReason::StepBudgetExhausted {
                steps_run: 3,
                max_steps: 3,
            })
        );

        // 2. Memory budget exhaustion (even if probe would otherwise pass!).
        let cfg_mem = TierEscalationConfig {
            tier3_budget: Tier3Budget {
                max_steps: 5,
                max_memory_bytes: 1024 * 1024, // 1 MiB
                max_interference_norm: 0.25,
                max_preservation_kl: 0.05,
            },
            ..TierEscalationConfig::default()
        };
        let mut runner_mem = base_runner();
        runner_mem.tier3_steps = vec![Tier3StepOutput {
            step: 1,
            memory_bytes: 2 * 1024 * 1024, // exceeds 1 MiB
            interference_norm: 0.05,
            preservation_kl: 0.01,
            bytes_written: 1024,
            parametric_writes: 1,
            wall_ms: 3.0,
            probe: passing_probe(),
        }];
        let receipt_mem =
            TierEscalationEngine::new(cfg_mem).evaluate("req-t3-mem", &mut runner_mem);
        assert_eq!(receipt_mem.status, TierDecisionStatus::ExhaustedBudget);
        assert_eq!(receipt_mem.selected_tier, None);
        assert_eq!(runner_mem.tier3_calls, 1);
        assert_eq!(
            receipt_mem.attempts.last().unwrap().tier3_stop_reason,
            Some(Tier3StopReason::MemoryBudgetExhausted {
                memory_bytes: 2 * 1024 * 1024,
                max_memory_bytes: 1024 * 1024,
            })
        );

        // 3. Interference norm exhaustion.
        let cfg_interf = TierEscalationConfig {
            tier3_budget: Tier3Budget {
                max_steps: 5,
                max_memory_bytes: 16 * 1024 * 1024,
                max_interference_norm: 0.15,
                max_preservation_kl: 0.05,
            },
            ..TierEscalationConfig::default()
        };
        let mut runner_interf = base_runner();
        runner_interf.tier3_steps = vec![Tier3StepOutput {
            step: 1,
            memory_bytes: 512 * 1024,
            interference_norm: 0.22, // exceeds 0.15
            preservation_kl: 0.01,
            bytes_written: 1024,
            parametric_writes: 1,
            wall_ms: 3.0,
            probe: passing_probe(),
        }];
        let receipt_interf =
            TierEscalationEngine::new(cfg_interf).evaluate("req-t3-interf", &mut runner_interf);
        assert_eq!(receipt_interf.status, TierDecisionStatus::ExhaustedBudget);
        assert_eq!(receipt_interf.selected_tier, None);
        assert_eq!(runner_interf.tier3_calls, 1);
        assert_eq!(
            receipt_interf.attempts.last().unwrap().tier3_stop_reason,
            Some(Tier3StopReason::InterferenceNormExceeded {
                norm: 0.22,
                max_interference_norm: 0.15,
            })
        );

        // 4. Preservation KL exhaustion.
        let cfg_kl = TierEscalationConfig {
            tier3_budget: Tier3Budget {
                max_steps: 5,
                max_memory_bytes: 16 * 1024 * 1024,
                max_interference_norm: 0.25,
                max_preservation_kl: 0.03,
            },
            ..TierEscalationConfig::default()
        };
        let mut runner_kl = base_runner();
        runner_kl.tier3_steps = vec![Tier3StepOutput {
            step: 1,
            memory_bytes: 512 * 1024,
            interference_norm: 0.04,
            preservation_kl: 0.07, // exceeds 0.03
            bytes_written: 1024,
            parametric_writes: 1,
            wall_ms: 3.0,
            probe: passing_probe(),
        }];
        let receipt_kl = TierEscalationEngine::new(cfg_kl).evaluate("req-t3-kl", &mut runner_kl);
        assert_eq!(receipt_kl.status, TierDecisionStatus::ExhaustedBudget);
        assert_eq!(receipt_kl.selected_tier, None);
        assert_eq!(runner_kl.tier3_calls, 1);
        assert_eq!(
            receipt_kl.attempts.last().unwrap().tier3_stop_reason,
            Some(Tier3StopReason::PreservationKlExceeded {
                kl: 0.07,
                max_preservation_kl: 0.03,
            })
        );
    }

    #[test]
    fn tier3_rejects_unfrozen_base_weights_manifest() {
        let engine = TierEscalationEngine::new(TierEscalationConfig::default());
        let mut runner = base_runner();
        runner.manifest.base_weights_frozen = false;

        let receipt = engine.evaluate("req-t3-unfrozen-base", &mut runner);
        assert_eq!(receipt.status, TierDecisionStatus::BlockedByPolicy);
        assert_eq!(receipt.selected_tier, None);
        assert_eq!(runner.tier3_calls, 0);
        assert!(matches!(
            receipt.attempts.last().unwrap().tier3_stop_reason,
            Some(Tier3StopReason::InvalidManifest { .. })
        ));
    }
}
