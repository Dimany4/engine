#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Native Rust **Zen 8 / Satori** Persistent Cross-Turn Latent Workspace MVCC Store
//! (`LatentWorkspaceMvcc`) with Cryptographic SHA-256 Hash-Chained Commit Ledger,
//! Jin EMA Effective-Rank Telemetry, and Section 2 Audit [`ManifestGuard`].
//!
//! Unites all persistent cross-turn latent state for a tenant workspace under one atomic,
//! `<1 ms` CoW MVCC transaction boundary:
//!
//! 1. **GDN Recurrent Summary State ([`GdnRecurrentSummary`])**: compact recurrent + Conv1D
//!    state digests and latent summary vector across GDN layers.
//! 2. **Unlimited QSA-SW Cache Metadata & Digest ([`QsaCacheSnapshotMeta`])**: config, stream
//!    counters, and deterministic SHA-256 digest captured directly from [`UnlimitedQsaCache`].
//! 3. **TTT Fast-Weight CoW Snapshots ([`TttWeightsSnapshot`])**: per-layer `Arc<Vec<f32>>` CoW
//!    snapshots from [`TttEvictionAbsorber`] enabling sub-millisecond atomic rollback.
//! 4. **Jin EMA Latent Target & Effective-Rank Health Telemetry ([`JinLatentHealth`])**:
//!    causal exponential moving average latent target + exact Shannon effective-rank
//!    (`exp(H(lambda))`) monitoring to detect latent representation collapse.
//! 5. **Cryptographic SHA-256 Hash-Chained Commit Ledger ([`LatentCommitEntry`])**: tamper-evident
//!    lineage from genesis commit to HEAD with strict tenant isolation and dual serialization
//!    (`serde` JSON + framed binary wire format with SHA-256 integrity checksum).
//! 6. **Section 2 Audit Safety Invariants ([`ManifestGuard`])**: fail-closed enforcement blocking
//!    dense writes to `shared_expert.` / `ple.` / `safety.`, blocking cross-quantization raw
//!    merges, and requiring a valid [`ExternalVerificationReceipt`] before durable
//!    [`PromotionTier::FoundationDurable`] promotion.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::ttt_absorber::{TttEvictionAbsorber, TttFastWeights, TttWeightsSnapshot};
use crate::kv_cache::unlimited_qsa::{UnlimitedQsaCache, UnlimitedQsaConfig};

const BINARY_MAGIC: &[u8; 8] = b"HZLMVCC1";
const BINARY_VERSION: u32 = 1;
const GENESIS_PARENT_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Protected tensor name prefixes / segments forbidden for dense writes (Section 2 Audit).
pub const PROTECTED_DENSE_WRITE_PREFIXES: &[&str] = &[
    "shared_expert.",
    "shared_experts.",
    "ple.",
    "per_layer_embed.",
    "safety.",
    "safety_guard.",
    "immutable_safety.",
];

/// Untrusted autonomous/experimental verifier prefixes forbidden from self-certifying durable
/// Foundation promotions.
const FORBIDDEN_VERIFIER_PREFIXES: &[&str] = &[
    "exp_",
    "exp-",
    "experimental",
    "self:",
    "model:",
    "agent:",
    "rsi:",
];

/// Quantization format tag tracked per workspace to block unsafe cross-quantization raw merges.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormatTag {
    F32,
    BF16,
    F16,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Nvfp4,
    Mxfp4,
    Custom(String),
}

/// Target durability tier for a latent workspace commit or promotion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromotionTier {
    /// Ephemeral within-session adaptation (no durable cross-workspace promotion).
    #[default]
    SessionEphemeral,
    /// Persistent tenant-isolated workspace checkpoint across turns.
    WorkspacePersistent,
    /// Durable Foundation promotion (requires valid [`ExternalVerificationReceipt`]).
    FoundationDurable,
}

/// Errors returned by [`LatentWorkspaceMvcc`], [`LatentWorkspaceRegistry`], and [`ManifestGuard`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LatentMvccError {
    #[error("tenant isolation violation: expected tenant '{expected}', got '{actual}'")]
    TenantIsolationViolation { expected: String, actual: String },

    #[error("workspace id mismatch: expected '{expected}', got '{actual}'")]
    WorkspaceMismatch { expected: String, actual: String },

    #[error("invalid workspace identity: {0}")]
    InvalidIdentity(String),

    #[error("manifest guard violation: {0}")]
    ManifestGuard(#[from] ManifestGuardViolation),

    #[error("transaction error: {0}")]
    Transaction(String),

    #[error("ledger integrity violation at commit {commit_id}: {reason}")]
    LedgerIntegrity { commit_id: u64, reason: String },

    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Explicit fail-closed violations enforced by [`ManifestGuard`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ManifestGuardViolation {
    #[error("blocked dense write to protected layer '{target}' (matched rule '{matched_rule}')")]
    ProtectedLayerDenseWrite {
        target: String,
        matched_rule: String,
    },

    #[error(
        "blocked cross-quantization raw merge from '{source_quant:?}' into '{target_quant:?}'"
    )]
    CrossQuantizationRawMerge {
        source_quant: QuantFormatTag,
        target_quant: QuantFormatTag,
    },

    #[error("foundation promotion denied: {reason}")]
    MissingOrInvalidVerificationReceipt { reason: String },
}

/// Target tensor write specification checked by [`ManifestGuard`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteTargetSpec {
    pub tensor_name: String,
    pub is_dense_write: bool,
}

/// External verification receipt required before durable [`PromotionTier::FoundationDurable`] promotion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalVerificationReceipt {
    pub receipt_id: String,
    pub verifier_id: String,
    pub benchmark_suite: String,
    pub passed: bool,
    pub exit_code: i32,
    pub artifact_sha256: String,
    pub issued_at_ms: u64,
}

impl ExternalVerificationReceipt {
    /// Compute canonical SHA-256 digest of this receipt for ledger anchoring.
    pub fn digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        sha256_update_str(&mut h, &self.receipt_id);
        sha256_update_str(&mut h, &self.verifier_id);
        sha256_update_str(&mut h, &self.benchmark_suite);
        h.update([u8::from(self.passed)]);
        h.update(self.exit_code.to_le_bytes());
        sha256_update_str(&mut h, &self.artifact_sha256);
        h.update(self.issued_at_ms.to_le_bytes());
        hex::encode(h.finalize())
    }
}

/// Section 2 Audit fail-closed safety guard enforcing:
/// 1. Zero dense writes to protected `shared_expert.`, `ple.`, and `safety.` layers.
/// 2. Zero raw merges across mismatched quantization formats.
/// 3. Mandatory verified [`ExternalVerificationReceipt`] before durable Foundation promotion.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestGuard {
    /// Additional custom protected prefixes beyond the immutable Section 2 defaults.
    pub extra_protected_prefixes: Vec<String>,
}

impl ManifestGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_extra_protected_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.extra_protected_prefixes.push(prefix.into());
        self
    }

    /// Check whether `target_tensor_name` matches any protected prefix/segment (`shared_expert.`,
    /// `ple.`, `safety.`, etc.) and block dense writes fail-closed.
    pub fn validate_write_target(
        &self,
        target_tensor_name: &str,
        is_dense_write: bool,
    ) -> Result<(), ManifestGuardViolation> {
        if !is_dense_write {
            return Ok(());
        }
        let lower = target_tensor_name.trim().to_ascii_lowercase();
        for &rule in PROTECTED_DENSE_WRITE_PREFIXES {
            if matches_protected_segment(&lower, rule) {
                return Err(ManifestGuardViolation::ProtectedLayerDenseWrite {
                    target: target_tensor_name.to_string(),
                    matched_rule: rule.to_string(),
                });
            }
        }
        for custom in &self.extra_protected_prefixes {
            let rule_lower = custom.to_ascii_lowercase();
            if !rule_lower.is_empty() && matches_protected_segment(&lower, &rule_lower) {
                return Err(ManifestGuardViolation::ProtectedLayerDenseWrite {
                    target: target_tensor_name.to_string(),
                    matched_rule: custom.clone(),
                });
            }
        }
        Ok(())
    }

    /// Validate a batch of write targets atomically (fails on first violation).
    pub fn validate_write_manifest(
        &self,
        targets: &[WriteTargetSpec],
    ) -> Result<(), ManifestGuardViolation> {
        for spec in targets {
            self.validate_write_target(&spec.tensor_name, spec.is_dense_write)?;
        }
        Ok(())
    }

    /// Block raw merges between different quantization formats (e.g. Q4K into BF16 or NVFP4 into Q8_0).
    pub fn validate_merge_quantization(
        &self,
        source_quant: &QuantFormatTag,
        target_quant: &QuantFormatTag,
        raw_merge: bool,
    ) -> Result<(), ManifestGuardViolation> {
        if raw_merge && source_quant != target_quant {
            return Err(ManifestGuardViolation::CrossQuantizationRawMerge {
                source_quant: source_quant.clone(),
                target_quant: target_quant.clone(),
            });
        }
        Ok(())
    }

    /// Enforce that durable Foundation promotion carries a valid, passing, non-self-issued
    /// [`ExternalVerificationReceipt`] whose `artifact_sha256` matches `expected_state_hash`.
    pub fn validate_foundation_promotion(
        &self,
        expected_state_hash: &str,
        receipt: Option<&ExternalVerificationReceipt>,
    ) -> Result<(), ManifestGuardViolation> {
        let Some(r) = receipt else {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: "durable Foundation promotion requires an ExternalVerificationReceipt"
                        .to_string(),
                },
            );
        };
        if r.receipt_id.trim().is_empty() {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: "receipt_id must be non-empty".to_string(),
                },
            );
        }
        let verifier_lower = r.verifier_id.trim().to_ascii_lowercase();
        if verifier_lower.is_empty() {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: "verifier_id must be non-empty".to_string(),
                },
            );
        }
        for &forbidden in FORBIDDEN_VERIFIER_PREFIXES {
            if verifier_lower.starts_with(forbidden) {
                return Err(
                    ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                        reason: format!(
                            "verifier_id '{}' is forbidden from certifying Foundation promotion",
                            r.verifier_id
                        ),
                    },
                );
            }
        }
        if r.benchmark_suite.trim().is_empty() {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: "benchmark_suite must be non-empty".to_string(),
                },
            );
        }
        if !r.passed || r.exit_code != 0 {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: format!(
                        "verification receipt did not pass (passed={}, exit_code={})",
                        r.passed, r.exit_code
                    ),
                },
            );
        }
        if !is_valid_sha256_hex(&r.artifact_sha256) {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: format!(
                        "artifact_sha256 '{}' is not a valid 64-char lowercase hex SHA-256",
                        r.artifact_sha256
                    ),
                },
            );
        }
        if r.artifact_sha256 != expected_state_hash {
            return Err(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt {
                    reason: format!(
                        "artifact_sha256 mismatch (receipt={}, state_hash={})",
                        r.artifact_sha256, expected_state_hash
                    ),
                },
            );
        }
        Ok(())
    }
}

fn matches_protected_segment(lower_name: &str, rule: &str) -> bool {
    if lower_name.starts_with(rule) {
        return true;
    }
    let dotted = format!(".{rule}");
    if lower_name.contains(&dotted) {
        return true;
    }
    let slashed = format!("/{rule}");
    if lower_name.contains(&slashed) {
        return true;
    }
    let bare = rule.trim_end_matches('.');
    lower_name == bare
        || lower_name.ends_with(&format!(".{bare}"))
        || lower_name.ends_with(&format!("/{bare}"))
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Strictly isolated tenant + workspace + model + quantization identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TenantWorkspaceId {
    pub tenant_id: String,
    pub workspace_id: String,
    pub model_id: String,
    pub quant_format: QuantFormatTag,
}

impl TenantWorkspaceId {
    pub fn new(
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        model_id: impl Into<String>,
        quant_format: QuantFormatTag,
    ) -> Result<Self, LatentMvccError> {
        let tenant_id = tenant_id.into();
        let workspace_id = workspace_id.into();
        let model_id = model_id.into();
        if tenant_id.trim().is_empty()
            || workspace_id.trim().is_empty()
            || model_id.trim().is_empty()
        {
            return Err(LatentMvccError::InvalidIdentity(
                "tenant_id, workspace_id, and model_id must all be non-empty".to_string(),
            ));
        }
        Ok(Self {
            tenant_id,
            workspace_id,
            model_id,
            quant_format,
        })
    }
}

/// Persistent summary of GDN (Gated DeltaNet) recurrent & Conv1D states across turns.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GdnRecurrentSummary {
    pub layer_indices: Vec<usize>,
    pub conv_state_digest: String,
    pub recurrent_state_digest: String,
    pub summary_vector: Vec<f32>,
    pub tokens_processed: u64,
}

impl GdnRecurrentSummary {
    pub fn from_raw_states(
        layer_indices: Vec<usize>,
        conv_state: &[f32],
        recurrent_state: &[f32],
        summary_vector: Vec<f32>,
        tokens_processed: u64,
    ) -> Self {
        Self {
            layer_indices,
            conv_state_digest: sha256_f32_slice(conv_state),
            recurrent_state_digest: sha256_f32_slice(recurrent_state),
            summary_vector,
            tokens_processed,
        }
    }
}

/// Serializable config & deterministic state digest captured from [`UnlimitedQsaCache`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QsaCacheSnapshotMeta {
    pub config: UnlimitedQsaConfig,
    pub layer_idx: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub total_tokens_seen: usize,
    pub total_evicted_tokens: usize,
    pub sink_len: usize,
    pub window_len: usize,
    pub landmark_len: usize,
    pub state_digest_sha256: String,
}

impl QsaCacheSnapshotMeta {
    /// Capture a deterministic metadata & SHA-256 digest directly from a live [`UnlimitedQsaCache`].
    pub fn from_cache(cache: &UnlimitedQsaCache) -> Self {
        let mut h = Sha256::new();
        h.update((cache.layer_idx() as u64).to_le_bytes());
        h.update((cache.num_kv_heads() as u64).to_le_bytes());
        h.update((cache.head_dim() as u64).to_le_bytes());
        h.update((cache.total_tokens_seen() as u64).to_le_bytes());
        h.update((cache.total_evicted_tokens() as u64).to_le_bytes());
        h.update((cache.sink_len() as u64).to_le_bytes());
        h.update((cache.window_len() as u64).to_le_bytes());
        h.update((cache.landmark_len() as u64).to_le_bytes());
        for i in 0..cache.sink_len() {
            if let Some((sk, sv)) = cache.sink_token_kv(i) {
                for &x in sk {
                    h.update(x.to_bits().to_le_bytes());
                }
                for &x in sv {
                    h.update(x.to_bits().to_le_bytes());
                }
            }
        }
        for lm in cache.landmarks() {
            h.update((lm.start_pos as u64).to_le_bytes());
            h.update((lm.end_pos as u64).to_le_bytes());
            for &x in &lm.routing_key {
                h.update(x.to_bits().to_le_bytes());
            }
            for &x in &lm.value {
                h.update(x.to_bits().to_le_bytes());
            }
        }
        Self {
            config: cache.config().clone(),
            layer_idx: cache.layer_idx(),
            num_kv_heads: cache.num_kv_heads(),
            head_dim: cache.head_dim(),
            total_tokens_seen: cache.total_tokens_seen(),
            total_evicted_tokens: cache.total_evicted_tokens(),
            sink_len: cache.sink_len(),
            window_len: cache.window_len(),
            landmark_len: cache.landmark_len(),
            state_digest_sha256: hex::encode(h.finalize()),
        }
    }
}

/// Jin EMA latent target + Shannon effective-rank health telemetry for representation collapse detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JinLatentHealth {
    pub ema_decay: f64,
    pub ema_target: Vec<f32>,
    pub effective_rank: f64,
    pub min_effective_rank_threshold: f64,
    pub cosine_drift_from_ema: f64,
    pub nan_or_inf_events: u64,
    pub turns_observed: u64,
}

impl Default for JinLatentHealth {
    fn default() -> Self {
        Self {
            ema_decay: 0.95,
            ema_target: Vec::new(),
            effective_rank: 0.0,
            min_effective_rank_threshold: 1.5,
            cosine_drift_from_ema: 0.0,
            nan_or_inf_events: 0,
            turns_observed: 0,
        }
    }
}

impl JinLatentHealth {
    pub fn new(ema_decay: f64, min_effective_rank_threshold: f64) -> Self {
        Self {
            ema_decay: ema_decay.clamp(0.0, 0.9999),
            min_effective_rank_threshold: min_effective_rank_threshold.max(1.0),
            ..Self::default()
        }
    }

    /// Causally update the Jin EMA latent target with a new turn's latent summary vector.
    /// Measures pre-update cosine drift `1 - cos(latent, ema_target)` before blending.
    pub fn update_ema(&mut self, latent: &[f32]) {
        if latent.is_empty() || !latent.iter().all(|x| x.is_finite()) {
            self.nan_or_inf_events += 1;
            return;
        }
        if self.ema_target.len() != latent.len() {
            self.ema_target = latent.to_vec();
            self.cosine_drift_from_ema = 0.0;
            self.turns_observed += 1;
            return;
        }

        // Strict causal observation: compute drift against prior EMA target before updating.
        let mut dot = 0.0f64;
        let mut n_a = 0.0f64;
        let mut n_b = 0.0f64;
        for (&a, &b) in latent.iter().zip(self.ema_target.iter()) {
            let af = f64::from(a);
            let bf = f64::from(b);
            dot += af * bf;
            n_a += af * af;
            n_b += bf * bf;
        }
        let denom = (n_a * n_b).sqrt();
        let cos = if denom > 1e-12 {
            (dot / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.cosine_drift_from_ema = 1.0 - cos;

        let alpha = self.ema_decay;
        let one_minus = 1.0 - alpha;
        for (dst, &src) in self.ema_target.iter_mut().zip(latent.iter()) {
            *dst = (alpha * f64::from(*dst) + one_minus * f64::from(src)) as f32;
        }
        self.turns_observed += 1;
    }

    /// Recompute exact Shannon effective rank `exp(-sum_i p_i ln p_i)` over a batch of latent
    /// state probes (using pure-Rust `f64` Jacobi eigendecomposition of the centered Gram matrix).
    pub fn update_effective_rank(&mut self, probes: &[&[f32]]) -> f64 {
        let erank = compute_effective_rank(probes);
        if erank.is_finite() {
            self.effective_rank = erank;
        } else {
            self.nan_or_inf_events += 1;
        }
        self.effective_rank
    }

    /// Returns `true` iff no NaN/Inf events occurred and effective rank meets the health floor
    /// (once populated).
    pub fn is_healthy(&self) -> bool {
        self.nan_or_inf_events == 0
            && self.effective_rank.is_finite()
            && self.cosine_drift_from_ema.is_finite()
            && (self.effective_rank == 0.0
                || self.effective_rank >= self.min_effective_rank_threshold)
    }
}

/// Compute Shannon effective rank `erank(X) = exp(-sum_i p_i ln p_i)` from the positive singular
/// values (via Gram matrix eigenvalues `lambda_i = sigma_i^2`, `p_i = sigma_i / sum_j sigma_j`).
///
/// - Rank-1 collapsed matrix -> `erank = 1.0`.
/// - `k` mutually orthogonal equal-norm probes -> `erank = k as f64`.
pub fn compute_effective_rank(samples: &[&[f32]]) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let d = samples[0].len();
    if d == 0
        || samples
            .iter()
            .any(|s| s.len() != d || !s.iter().all(|x| x.is_finite()))
    {
        return 0.0;
    }

    // Build symmetric Gram matrix G = X X^T in f64 (n x n).
    let mut gram = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f64;
            for m in 0..d {
                acc += f64::from(samples[i][m]) * f64::from(samples[j][m]);
            }
            gram[i * n + j] = acc;
            gram[j * n + i] = acc;
        }
    }

    let eigvals = jacobi_symmetric_eigenvalues(&mut gram, n, 128);
    let mut sigmas: Vec<f64> = eigvals
        .into_iter()
        .filter(|&lam| lam > 1e-12)
        .map(f64::sqrt)
        .collect();
    if sigmas.is_empty() {
        return 0.0;
    }
    let sum_sigma: f64 = sigmas.iter().sum();
    if sum_sigma <= 1e-12 {
        return 0.0;
    }
    let mut entropy = 0.0f64;
    for s in sigmas.drain(..) {
        let p = s / sum_sigma;
        if p > 1e-15 {
            entropy -= p * p.ln();
        }
    }
    entropy.exp()
}

/// Pure-Rust classical Jacobi eigensolver for small-to-medium symmetric matrices (`n x n`).
fn jacobi_symmetric_eigenvalues(a: &mut [f64], n: usize, max_sweeps: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0]];
    }
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;

        for k in 0..n {
            if k != p && k != q {
                let akp = a[k * n + p];
                let akq = a[k * n + q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * n + p] = new_kp;
                a[p * n + k] = new_kp;
                a[k * n + q] = new_kq;
                a[q * n + k] = new_kq;
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

/// Complete united persistent cross-turn latent state for a single tenant workspace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentWorkspaceState {
    pub identity: TenantWorkspaceId,
    pub turn_index: u64,
    pub gdn_summary: GdnRecurrentSummary,
    pub qsa_layers: BTreeMap<usize, QsaCacheSnapshotMeta>,
    pub ttt_layers: BTreeMap<usize, TttWeightsSnapshot>,
    pub jin_health: JinLatentHealth,
}

impl LatentWorkspaceState {
    pub fn new(identity: TenantWorkspaceId) -> Self {
        Self {
            identity,
            turn_index: 0,
            gdn_summary: GdnRecurrentSummary::default(),
            qsa_layers: BTreeMap::new(),
            ttt_layers: BTreeMap::new(),
            jin_health: JinLatentHealth::default(),
        }
    }

    /// Compute canonical SHA-256 hex digest over all united latent components.
    pub fn compute_state_hash(&self) -> String {
        let mut h = Sha256::new();
        sha256_update_str(&mut h, &self.identity.tenant_id);
        sha256_update_str(&mut h, &self.identity.workspace_id);
        sha256_update_str(&mut h, &self.identity.model_id);
        let quant_json = serde_json::to_string(&self.identity.quant_format).unwrap_or_default();
        sha256_update_str(&mut h, &quant_json);
        h.update(self.turn_index.to_le_bytes());

        // GDN summary
        h.update((self.gdn_summary.layer_indices.len() as u64).to_le_bytes());
        for &l in &self.gdn_summary.layer_indices {
            h.update((l as u64).to_le_bytes());
        }
        sha256_update_str(&mut h, &self.gdn_summary.conv_state_digest);
        sha256_update_str(&mut h, &self.gdn_summary.recurrent_state_digest);
        h.update((self.gdn_summary.summary_vector.len() as u64).to_le_bytes());
        for &x in &self.gdn_summary.summary_vector {
            h.update(x.to_bits().to_le_bytes());
        }
        h.update(self.gdn_summary.tokens_processed.to_le_bytes());

        // QSA layers (sorted by BTreeMap key)
        h.update((self.qsa_layers.len() as u64).to_le_bytes());
        for (&layer_idx, meta) in &self.qsa_layers {
            h.update((layer_idx as u64).to_le_bytes());
            sha256_update_str(&mut h, &meta.state_digest_sha256);
            h.update((meta.total_tokens_seen as u64).to_le_bytes());
            h.update((meta.total_evicted_tokens as u64).to_le_bytes());
            h.update((meta.config.window_size as u64).to_le_bytes());
            h.update((meta.config.landmark_budget as u64).to_le_bytes());
        }

        // TTT layers (sorted by BTreeMap key; uses exact IEEE-754 weight SHA-256)
        h.update((self.ttt_layers.len() as u64).to_le_bytes());
        for (&layer_idx, snap) in &self.ttt_layers {
            h.update((layer_idx as u64).to_le_bytes());
            sha256_update_str(&mut h, &snap.weights.sha256_hex());
            h.update(snap.runtime.tokens_absorbed.to_le_bytes());
            h.update(snap.runtime.updates_applied.to_le_bytes());
            h.update(snap.runtime.surprise_ema.to_bits().to_le_bytes());
        }

        // Jin EMA health
        h.update(self.jin_health.ema_decay.to_bits().to_le_bytes());
        h.update((self.jin_health.ema_target.len() as u64).to_le_bytes());
        for &x in &self.jin_health.ema_target {
            h.update(x.to_bits().to_le_bytes());
        }
        h.update(self.jin_health.effective_rank.to_bits().to_le_bytes());
        h.update(
            self.jin_health
                .cosine_drift_from_ema
                .to_bits()
                .to_le_bytes(),
        );
        h.update(self.jin_health.nan_or_inf_events.to_le_bytes());
        h.update(self.jin_health.turns_observed.to_le_bytes());

        hex::encode(h.finalize())
    }
}

/// Cryptographic SHA-256 hash-chained entry in the MVCC commit ledger.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentCommitEntry {
    pub commit_id: u64,
    pub parent_hash: String,
    pub state_hash: String,
    pub commit_hash: String,
    pub turn_index: u64,
    pub timestamp_ms: u64,
    pub note: String,
    pub target_tier: PromotionTier,
    pub verification_receipt_sha256: Option<String>,
}

impl LatentCommitEntry {
    fn compute_commit_hash(
        commit_id: u64,
        parent_hash: &str,
        state_hash: &str,
        turn_index: u64,
        timestamp_ms: u64,
        note: &str,
        target_tier: PromotionTier,
        verification_receipt_sha256: Option<&str>,
    ) -> String {
        let mut h = Sha256::new();
        h.update(commit_id.to_le_bytes());
        sha256_update_str(&mut h, parent_hash);
        sha256_update_str(&mut h, state_hash);
        h.update(turn_index.to_le_bytes());
        h.update(timestamp_ms.to_le_bytes());
        sha256_update_str(&mut h, note);
        let tier_tag = match target_tier {
            PromotionTier::SessionEphemeral => 0u8,
            PromotionTier::WorkspacePersistent => 1u8,
            PromotionTier::FoundationDurable => 2u8,
        };
        h.update([tier_tag]);
        match verification_receipt_sha256 {
            Some(r) => {
                h.update([1u8]);
                sha256_update_str(&mut h, r);
            }
            None => h.update([0u8]),
        }
        hex::encode(h.finalize())
    }
}

/// Persistent Cross-Turn Latent State Store with CoW MVCC transactions, `<1 ms` atomic rollback,
/// cryptographic SHA-256 hash-chained commit ledger, tenant isolation, and [`ManifestGuard`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentWorkspaceMvcc {
    current: LatentWorkspaceState,
    ledger: Vec<LatentCommitEntry>,
    #[serde(default)]
    snapshots: BTreeMap<u64, LatentWorkspaceState>,
    guard: ManifestGuard,
    max_retained_snapshots: usize,
    #[serde(skip)]
    active_tx: Option<(u64, LatentWorkspaceState)>,
    next_tx_id: u64,
}

impl LatentWorkspaceMvcc {
    /// Initialize a new tenant-isolated [`LatentWorkspaceMvcc`] anchored at genesis commit `0`.
    pub fn new(identity: TenantWorkspaceId) -> Self {
        Self::with_guard(identity, ManifestGuard::new())
    }

    /// Initialize a new [`LatentWorkspaceMvcc`] with a custom [`ManifestGuard`].
    pub fn with_guard(identity: TenantWorkspaceId, guard: ManifestGuard) -> Self {
        let current = LatentWorkspaceState::new(identity);
        let state_hash = current.compute_state_hash();
        let timestamp_ms = now_unix_ms();
        let commit_hash = LatentCommitEntry::compute_commit_hash(
            0,
            GENESIS_PARENT_HASH,
            &state_hash,
            0,
            timestamp_ms,
            "genesis",
            PromotionTier::SessionEphemeral,
            None,
        );
        let genesis = LatentCommitEntry {
            commit_id: 0,
            parent_hash: GENESIS_PARENT_HASH.to_string(),
            state_hash,
            commit_hash,
            turn_index: 0,
            timestamp_ms,
            note: "genesis".to_string(),
            target_tier: PromotionTier::SessionEphemeral,
            verification_receipt_sha256: None,
        };
        let mut snapshots = BTreeMap::new();
        snapshots.insert(0, current.clone());
        Self {
            current,
            ledger: vec![genesis],
            snapshots,
            guard,
            max_retained_snapshots: 64,
            active_tx: None,
            next_tx_id: 1,
        }
    }

    #[inline]
    pub fn identity(&self) -> &TenantWorkspaceId {
        &self.current.identity
    }

    #[inline]
    pub fn state(&self) -> &LatentWorkspaceState {
        &self.current
    }

    #[inline]
    pub fn guard(&self) -> &ManifestGuard {
        &self.guard
    }

    #[inline]
    pub fn ledger(&self) -> &[LatentCommitEntry] {
        &self.ledger
    }

    #[inline]
    pub fn head_commit(&self) -> &LatentCommitEntry {
        self.ledger
            .last()
            .expect("LatentWorkspaceMvcc ledger always contains genesis commit")
    }

    #[inline]
    pub fn has_active_tx(&self) -> bool {
        self.active_tx.is_some()
    }

    /// Enforce strict tenant isolation before reading or mutating workspace state.
    pub fn assert_tenant(&self, caller_tenant_id: &str) -> Result<(), LatentMvccError> {
        if caller_tenant_id != self.current.identity.tenant_id {
            return Err(LatentMvccError::TenantIsolationViolation {
                expected: self.current.identity.tenant_id.clone(),
                actual: caller_tenant_id.to_string(),
            });
        }
        Ok(())
    }

    /// Begin a CoW MVCC transaction in `O(1)` (`<10 µs` for TTT `Arc` buffers).
    pub fn begin_tx(&mut self, caller_tenant_id: &str) -> Result<u64, LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        if self.active_tx.is_some() {
            return Err(LatentMvccError::Transaction(
                "transaction already active; commit or rollback first".to_string(),
            ));
        }
        let tx_id = self.next_tx_id;
        self.next_tx_id = self.next_tx_id.wrapping_add(1);
        self.active_tx = Some((tx_id, self.current.clone()));
        Ok(tx_id)
    }

    /// Atomically roll back the active uncommitted transaction in `<1 ms`, restoring bit-exact
    /// GDN, QSA, TTT CoW fast weights, and Jin EMA state.
    pub fn rollback_tx(&mut self, caller_tenant_id: &str) -> Result<u64, LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        let Some((tx_id, prev_state)) = self.active_tx.take() else {
            return Err(LatentMvccError::Transaction(
                "no active transaction to rollback".to_string(),
            ));
        };
        self.current = prev_state;
        Ok(tx_id)
    }

    /// Update GDN recurrent summary inside the current state (enforces tenant isolation).
    pub fn update_gdn_summary(
        &mut self,
        caller_tenant_id: &str,
        summary: GdnRecurrentSummary,
    ) -> Result<(), LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        self.current.gdn_summary = summary;
        Ok(())
    }

    /// Capture and attach live [`UnlimitedQsaCache`] config & digest (plus attached
    /// [`TttEvictionAbsorber`] snapshot if present!).
    pub fn capture_unlimited_qsa_layer(
        &mut self,
        caller_tenant_id: &str,
        cache: &UnlimitedQsaCache,
    ) -> Result<(), LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        let meta = QsaCacheSnapshotMeta::from_cache(cache);
        let layer_idx = meta.layer_idx;
        self.current.qsa_layers.insert(layer_idx, meta);
        if let Some(ttt) = cache.ttt_absorber() {
            self.current.ttt_layers.insert(layer_idx, ttt.snapshot());
        }
        Ok(())
    }

    /// Capture an `O(1)` CoW snapshot directly from a standalone [`TttEvictionAbsorber`].
    pub fn capture_ttt_layer(
        &mut self,
        caller_tenant_id: &str,
        absorber: &TttEvictionAbsorber,
    ) -> Result<(), LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        self.current
            .ttt_layers
            .insert(absorber.layer_idx(), absorber.snapshot());
        Ok(())
    }

    /// Record a turn's Jin EMA latent target and optional probe batch for effective-rank monitoring.
    pub fn record_jin_turn(
        &mut self,
        caller_tenant_id: &str,
        turn_latent: &[f32],
        rank_probes: Option<&[&[f32]]>,
    ) -> Result<f64, LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        self.current.jin_health.update_ema(turn_latent);
        if let Some(probes) = rank_probes {
            self.current.jin_health.update_effective_rank(probes);
        }
        self.current.turn_index += 1;
        Ok(self.current.jin_health.effective_rank)
    }

    /// Validate a manifest of proposed parameter writes against [`ManifestGuard`] (blocks dense
    /// writes to `shared_expert.`, `ple.`, and `safety.`).
    pub fn validate_write_manifest(
        &self,
        caller_tenant_id: &str,
        targets: &[WriteTargetSpec],
    ) -> Result<(), LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        self.guard.validate_write_manifest(targets)?;
        Ok(())
    }

    /// Validate and merge another workspace's TTT fast-weight snapshot into this workspace while
    /// strictly enforcing tenant isolation AND [`ManifestGuard`] cross-quantization raw-merge rules.
    pub fn merge_workspace_state(
        &mut self,
        caller_tenant_id: &str,
        source: &LatentWorkspaceState,
        raw_merge: bool,
        write_targets: &[WriteTargetSpec],
    ) -> Result<(), LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        if source.identity.tenant_id != self.current.identity.tenant_id {
            return Err(LatentMvccError::TenantIsolationViolation {
                expected: self.current.identity.tenant_id.clone(),
                actual: source.identity.tenant_id.clone(),
            });
        }
        self.guard.validate_write_manifest(write_targets)?;
        self.guard.validate_merge_quantization(
            &source.identity.quant_format,
            &self.current.identity.quant_format,
            raw_merge,
        )?;
        for (&layer_idx, snap) in &source.ttt_layers {
            self.current.ttt_layers.insert(layer_idx, snap.clone());
        }
        for (&layer_idx, meta) in &source.qsa_layers {
            self.current.qsa_layers.insert(layer_idx, meta.clone());
        }
        Ok(())
    }

    /// Compute the deterministic `state_hash` of the current (staged or committed) workspace state
    /// so external verifiers can sign an [`ExternalVerificationReceipt`] before Foundation promotion.
    pub fn preview_state_hash(&self) -> String {
        self.current.compute_state_hash()
    }

    /// Commit current state (ending any active transaction) into the cryptographic SHA-256
    /// hash-chained ledger.
    ///
    /// When `target_tier == PromotionTier::FoundationDurable`, [`ManifestGuard`] enforces that a
    /// valid [`ExternalVerificationReceipt`] matching `state_hash` is provided.
    pub fn commit(
        &mut self,
        caller_tenant_id: &str,
        note: impl Into<String>,
        target_tier: PromotionTier,
        receipt: Option<&ExternalVerificationReceipt>,
    ) -> Result<LatentCommitEntry, LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        let state_hash = self.current.compute_state_hash();
        if target_tier == PromotionTier::FoundationDurable {
            self.guard
                .validate_foundation_promotion(&state_hash, receipt)?;
        }

        let parent = self.head_commit();
        let commit_id = parent.commit_id + 1;
        let parent_hash = parent.commit_hash.clone();
        let timestamp_ms = now_unix_ms();
        let note_str = note.into();
        let receipt_digest = receipt.map(ExternalVerificationReceipt::digest_sha256);
        let commit_hash = LatentCommitEntry::compute_commit_hash(
            commit_id,
            &parent_hash,
            &state_hash,
            self.current.turn_index,
            timestamp_ms,
            &note_str,
            target_tier,
            receipt_digest.as_deref(),
        );

        let entry = LatentCommitEntry {
            commit_id,
            parent_hash,
            state_hash,
            commit_hash,
            turn_index: self.current.turn_index,
            timestamp_ms,
            note: note_str,
            target_tier,
            verification_receipt_sha256: receipt_digest,
        };

        self.ledger.push(entry.clone());
        self.snapshots.insert(commit_id, self.current.clone());
        while self.snapshots.len() > self.max_retained_snapshots {
            // Preserve genesis (commit 0) if possible; evict oldest non-genesis snapshot.
            let oldest_non_genesis = self.snapshots.keys().copied().find(|&k| k > 0);
            if let Some(k) = oldest_non_genesis {
                self.snapshots.remove(&k);
            } else {
                break;
            }
        }
        self.active_tx = None;
        Ok(entry)
    }

    /// Atomically roll back to a previously committed `commit_id` in `<1 ms`, restoring the exact
    /// CoW snapshot and appending a cryptographic rollback commit entry to preserve audit lineage.
    pub fn rollback_to_commit(
        &mut self,
        caller_tenant_id: &str,
        target_commit_id: u64,
    ) -> Result<LatentCommitEntry, LatentMvccError> {
        self.assert_tenant(caller_tenant_id)?;
        let Some(target_state) = self.snapshots.get(&target_commit_id).cloned() else {
            return Err(LatentMvccError::Transaction(format!(
                "commit {target_commit_id} snapshot not retained"
            )));
        };
        self.active_tx = None;
        self.current = target_state;
        self.commit(
            caller_tenant_id,
            format!("rollback_to_commit:{target_commit_id}"),
            PromotionTier::SessionEphemeral,
            None,
        )
    }

    /// Walk and cryptographically verify every SHA-256 link in the commit ledger from genesis to
    /// HEAD, plus verify that the current workspace state matches HEAD when no tx is active.
    pub fn verify_ledger_integrity(&self) -> Result<(), LatentMvccError> {
        if self.ledger.is_empty() {
            return Err(LatentMvccError::LedgerIntegrity {
                commit_id: 0,
                reason: "empty ledger (missing genesis)".to_string(),
            });
        }
        let mut expected_parent = GENESIS_PARENT_HASH;
        for (idx, entry) in self.ledger.iter().enumerate() {
            let expected_id = idx as u64;
            if entry.commit_id != expected_id {
                return Err(LatentMvccError::LedgerIntegrity {
                    commit_id: entry.commit_id,
                    reason: format!("non-contiguous commit_id (expected {expected_id})"),
                });
            }
            if entry.parent_hash != expected_parent {
                return Err(LatentMvccError::LedgerIntegrity {
                    commit_id: entry.commit_id,
                    reason: format!(
                        "parent_hash chain break (expected {expected_parent}, got {})",
                        entry.parent_hash
                    ),
                });
            }
            let recomputed = LatentCommitEntry::compute_commit_hash(
                entry.commit_id,
                &entry.parent_hash,
                &entry.state_hash,
                entry.turn_index,
                entry.timestamp_ms,
                &entry.note,
                entry.target_tier,
                entry.verification_receipt_sha256.as_deref(),
            );
            if recomputed != entry.commit_hash {
                return Err(LatentMvccError::LedgerIntegrity {
                    commit_id: entry.commit_id,
                    reason: format!(
                        "commit_hash mismatch (expected {recomputed}, got {})",
                        entry.commit_hash
                    ),
                });
            }
            expected_parent = &entry.commit_hash;
        }
        if self.active_tx.is_none() {
            let head = self.head_commit();
            let actual_state_hash = self.current.compute_state_hash();
            if actual_state_hash != head.state_hash {
                return Err(LatentMvccError::LedgerIntegrity {
                    commit_id: head.commit_id,
                    reason: format!(
                        "HEAD state_hash mismatch (ledger={}, current={})",
                        head.state_hash, actual_state_hash
                    ),
                });
            }
        }
        Ok(())
    }

    /// Serialize the entire MVCC workspace (including ledger and CoW TTT snapshots) to JSON bytes.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, LatentMvccError> {
        self.verify_ledger_integrity()?;
        serde_json::to_vec(self).map_err(|e| LatentMvccError::Serialization(e.to_string()))
    }

    /// Deserialize from JSON bytes, verifying tenant identity and cryptographic ledger integrity.
    pub fn from_json_bytes(
        bytes: &[u8],
        expected_tenant_id: &str,
    ) -> Result<Self, LatentMvccError> {
        let store: Self = serde_json::from_slice(bytes)
            .map_err(|e| LatentMvccError::Serialization(e.to_string()))?;
        store.assert_tenant(expected_tenant_id)?;
        store.verify_ledger_integrity()?;
        Ok(store)
    }

    /// Serialize to compact, bit-exact framed binary wire format:
    /// `[MAGIC 8B][VERSION 4B][PAYLOAD_SHA256 32B][HEADER_JSON_LEN 4B][HEADER_JSON][TTT_WEIGHT_BLOBS]`.
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>, LatentMvccError> {
        self.verify_ledger_integrity()?;

        // Separate bulky f32 TTT weight arrays into raw little-endian binary slabs while keeping
        // structured metadata, ledger, QSA digests, GDN summary, and Jin telemetry in the header.
        let mut raw_weights = Vec::<u8>::new();
        let mut blob_descriptors = Vec::<BinaryTttBlobDescriptor>::new();

        // Strip raw weights from the header clone (replaced by empty Arcs) so binary payload is compact.
        let mut header_store = self.clone();
        header_store.active_tx = None;

        for (&layer_idx, snap) in &mut header_store.current.ttt_layers {
            let desc = append_weights_blob(
                &mut raw_weights,
                BinaryBlobTarget::Current(layer_idx),
                &snap.weights,
            );
            blob_descriptors.push(desc);
            snap.weights = empty_ttt_weights();
        }
        for (&commit_id, state) in &mut header_store.snapshots {
            for (&layer_idx, snap) in &mut state.ttt_layers {
                let desc = append_weights_blob(
                    &mut raw_weights,
                    BinaryBlobTarget::Snapshot {
                        commit_id,
                        layer_idx,
                    },
                    &snap.weights,
                );
                blob_descriptors.push(desc);
                snap.weights = empty_ttt_weights();
            }
        }

        let header = BinaryWireHeader {
            store: header_store,
            blobs: blob_descriptors,
        };
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| LatentMvccError::Serialization(e.to_string()))?;

        let mut payload = Vec::with_capacity(4 + header_json.len() + raw_weights.len());
        payload.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        payload.extend_from_slice(&header_json);
        payload.extend_from_slice(&raw_weights);

        let payload_sha: [u8; 32] = Sha256::digest(&payload).into();
        let mut frame = Vec::with_capacity(8 + 4 + 32 + payload.len());
        frame.extend_from_slice(BINARY_MAGIC);
        frame.extend_from_slice(&BINARY_VERSION.to_le_bytes());
        frame.extend_from_slice(&payload_sha);
        frame.extend_from_slice(&payload);
        Ok(frame)
    }

    /// Deserialize from framed binary wire format with magic/version check, end-to-end SHA-256
    /// payload verification, tenant isolation check, and cryptographic ledger chain verification.
    pub fn from_binary_bytes(
        bytes: &[u8],
        expected_tenant_id: &str,
    ) -> Result<Self, LatentMvccError> {
        if bytes.len() < 8 + 4 + 32 + 4 {
            return Err(LatentMvccError::Serialization(
                "binary frame truncated".to_string(),
            ));
        }
        if &bytes[0..8] != BINARY_MAGIC {
            return Err(LatentMvccError::Serialization(
                "invalid binary magic header".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != BINARY_VERSION {
            return Err(LatentMvccError::Serialization(format!(
                "unsupported binary version {version}"
            )));
        }
        let expected_sha = &bytes[12..44];
        let payload = &bytes[44..];
        let actual_sha: [u8; 32] = Sha256::digest(payload).into();
        if actual_sha.as_slice() != expected_sha {
            return Err(LatentMvccError::Serialization(
                "binary frame SHA-256 checksum mismatch (corrupted payload)".to_string(),
            ));
        }

        let header_len =
            u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        if payload.len() < 4 + header_len {
            return Err(LatentMvccError::Serialization(
                "binary header length out of bounds".to_string(),
            ));
        }
        let header_json = &payload[4..4 + header_len];
        let raw_weights = &payload[4 + header_len..];

        let mut header: BinaryWireHeader = serde_json::from_slice(header_json)
            .map_err(|e| LatentMvccError::Serialization(e.to_string()))?;

        let mut cursor = 0usize;
        for desc in &header.blobs {
            let weights = read_weights_blob(raw_weights, &mut cursor, desc)?;
            match desc.target {
                BinaryBlobTarget::Current(layer_idx) => {
                    let Some(snap) = header.store.current.ttt_layers.get_mut(&layer_idx) else {
                        return Err(LatentMvccError::Serialization(format!(
                            "missing current TTT layer {layer_idx}"
                        )));
                    };
                    snap.weights = weights;
                }
                BinaryBlobTarget::Snapshot {
                    commit_id,
                    layer_idx,
                } => {
                    let Some(state) = header.store.snapshots.get_mut(&commit_id) else {
                        return Err(LatentMvccError::Serialization(format!(
                            "missing snapshot commit {commit_id}"
                        )));
                    };
                    let Some(snap) = state.ttt_layers.get_mut(&layer_idx) else {
                        return Err(LatentMvccError::Serialization(format!(
                            "missing snapshot TTT layer {layer_idx} at commit {commit_id}"
                        )));
                    };
                    snap.weights = weights;
                }
            }
        }

        header.store.assert_tenant(expected_tenant_id)?;
        header.store.verify_ledger_integrity()?;
        Ok(header.store)
    }
}

/// Multi-tenant registry enforcing strict per-tenant isolation across workspaces.
#[derive(Clone, Debug, Default)]
pub struct LatentWorkspaceRegistry {
    workspaces: BTreeMap<(String, String), LatentWorkspaceMvcc>,
}

impl LatentWorkspaceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create_workspace(
        &mut self,
        identity: TenantWorkspaceId,
    ) -> Result<&mut LatentWorkspaceMvcc, LatentMvccError> {
        let key = (identity.tenant_id.clone(), identity.workspace_id.clone());
        self.workspaces
            .entry(key.clone())
            .or_insert_with(|| LatentWorkspaceMvcc::new(identity));
        Ok(self.workspaces.get_mut(&key).unwrap())
    }

    pub fn get(
        &self,
        caller_tenant_id: &str,
        workspace_id: &str,
    ) -> Result<&LatentWorkspaceMvcc, LatentMvccError> {
        let key = (caller_tenant_id.to_string(), workspace_id.to_string());
        if let Some(ws) = self.workspaces.get(&key) {
            ws.assert_tenant(caller_tenant_id)?;
            return Ok(ws);
        }
        // Detect cross-tenant probing against an existing workspace_id owned by another tenant.
        if let Some((owner_tenant, _)) = self
            .workspaces
            .keys()
            .find(|(t, w)| w == workspace_id && t != caller_tenant_id)
        {
            return Err(LatentMvccError::TenantIsolationViolation {
                expected: owner_tenant.clone(),
                actual: caller_tenant_id.to_string(),
            });
        }
        Err(LatentMvccError::WorkspaceMismatch {
            expected: workspace_id.to_string(),
            actual: "<not_found>".to_string(),
        })
    }

    pub fn get_mut(
        &mut self,
        caller_tenant_id: &str,
        workspace_id: &str,
    ) -> Result<&mut LatentWorkspaceMvcc, LatentMvccError> {
        let key = (caller_tenant_id.to_string(), workspace_id.to_string());
        if self.workspaces.contains_key(&key) {
            let ws = self.workspaces.get_mut(&key).unwrap();
            ws.assert_tenant(caller_tenant_id)?;
            return Ok(ws);
        }
        if let Some((owner_tenant, _)) = self
            .workspaces
            .keys()
            .find(|(t, w)| w == workspace_id && t != caller_tenant_id)
        {
            return Err(LatentMvccError::TenantIsolationViolation {
                expected: owner_tenant.clone(),
                actual: caller_tenant_id.to_string(),
            });
        }
        Err(LatentMvccError::WorkspaceMismatch {
            expected: workspace_id.to_string(),
            actual: "<not_found>".to_string(),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum BinaryBlobTarget {
    Current(usize),
    Snapshot { commit_id: u64, layer_idx: usize },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BinaryTttBlobDescriptor {
    target: BinaryBlobTarget,
    w1_len: usize,
    b1_len: usize,
    w2_len: usize,
    b2_len: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BinaryWireHeader {
    store: LatentWorkspaceMvcc,
    blobs: Vec<BinaryTttBlobDescriptor>,
}

fn empty_ttt_weights() -> TttFastWeights {
    TttFastWeights {
        w1: Arc::new(Vec::new()),
        b1: Arc::new(Vec::new()),
        w2: Arc::new(Vec::new()),
        b2: Arc::new(Vec::new()),
    }
}

fn append_weights_blob(
    dst: &mut Vec<u8>,
    target: BinaryBlobTarget,
    weights: &TttFastWeights,
) -> BinaryTttBlobDescriptor {
    for slice in [
        weights.w1.as_slice(),
        weights.b1.as_slice(),
        weights.w2.as_slice(),
        weights.b2.as_slice(),
    ] {
        for &x in slice {
            dst.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    BinaryTttBlobDescriptor {
        target,
        w1_len: weights.w1.len(),
        b1_len: weights.b1.len(),
        w2_len: weights.w2.len(),
        b2_len: weights.b2.len(),
    }
}

fn read_f32_vec(
    src: &[u8],
    cursor: &mut usize,
    len: usize,
) -> Result<Arc<Vec<f32>>, LatentMvccError> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| LatentMvccError::Serialization("f32 blob size overflow".to_string()))?;
    if *cursor + byte_len > src.len() {
        return Err(LatentMvccError::Serialization(
            "binary weight blob truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(len);
    for chunk in src[*cursor..*cursor + byte_len].chunks_exact(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        out.push(f32::from_bits(bits));
    }
    *cursor += byte_len;
    Ok(Arc::new(out))
}

fn read_weights_blob(
    src: &[u8],
    cursor: &mut usize,
    desc: &BinaryTttBlobDescriptor,
) -> Result<TttFastWeights, LatentMvccError> {
    Ok(TttFastWeights {
        w1: read_f32_vec(src, cursor, desc.w1_len)?,
        b1: read_f32_vec(src, cursor, desc.b1_len)?,
        w2: read_f32_vec(src, cursor, desc.w2_len)?,
        b2: read_f32_vec(src, cursor, desc.b2_len)?,
    })
}

fn sha256_update_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn sha256_f32_slice(slice: &[f32]) -> String {
    let mut h = Sha256::new();
    h.update((slice.len() as u64).to_le_bytes());
    for &x in slice {
        h.update(x.to_bits().to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::ttt_absorber::TttAbsorberConfig;
    use std::time::Instant;

    fn sample_workspace(tenant: &str, ws: &str, quant: QuantFormatTag) -> LatentWorkspaceMvcc {
        let id = TenantWorkspaceId::new(tenant, ws, "zen8-satori-35b", quant).unwrap();
        LatentWorkspaceMvcc::new(id)
    }

    #[test]
    fn test_manifest_guard_blocks_protected_layer_dense_writes() {
        let guard = ManifestGuard::new();

        // Blocked dense writes to Section 2 Audit protected layers:
        for protected in [
            "shared_expert.down_proj.weight",
            "model.layers.12.mlp.shared_expert.gate_proj",
            "model.layers.0.shared_experts.up_proj",
            "ple.embedding.weight",
            "model.layers.4.ple.gate",
            "safety.classifier.weight",
            "model.safety.refusal_head",
            "immutable_safety.boundary",
        ] {
            let res = guard.validate_write_target(protected, true);
            assert!(
                matches!(
                    res,
                    Err(ManifestGuardViolation::ProtectedLayerDenseWrite { .. })
                ),
                "expected dense write to '{protected}' to be blocked, got {res:?}"
            );
        }

        // Allowed non-protected dense writes (e.g., TTT fast weights / routed expert adapters):
        assert!(guard
            .validate_write_target("model.layers.5.ttt_absorber.w1", true)
            .is_ok());
        assert!(guard
            .validate_write_target("model.layers.5.experts.17.down_proj", true)
            .is_ok());

        // Non-dense (read-only / sparse metadata) inspection does not trigger dense-write block:
        assert!(guard
            .validate_write_target("shared_expert.down_proj.weight", false)
            .is_ok());
    }

    #[test]
    fn test_manifest_guard_blocks_cross_quantization_raw_merge() {
        let guard = ManifestGuard::new();

        // Cross-quantization raw merges MUST be rejected:
        assert!(matches!(
            guard.validate_merge_quantization(&QuantFormatTag::Q4K, &QuantFormatTag::BF16, true),
            Err(ManifestGuardViolation::CrossQuantizationRawMerge { .. })
        ));
        assert!(matches!(
            guard.validate_merge_quantization(&QuantFormatTag::Nvfp4, &QuantFormatTag::Q8_0, true),
            Err(ManifestGuardViolation::CrossQuantizationRawMerge { .. })
        ));

        // Same-quantization raw merge is allowed:
        assert!(guard
            .validate_merge_quantization(&QuantFormatTag::BF16, &QuantFormatTag::BF16, true)
            .is_ok());
        // Non-raw (explicitly dequantized + re-quantized) merge is allowed:
        assert!(guard
            .validate_merge_quantization(&QuantFormatTag::Q4K, &QuantFormatTag::BF16, false)
            .is_ok());
    }

    #[test]
    fn test_manifest_guard_requires_external_verification_receipt_for_foundation_promotion() {
        let mut ws = sample_workspace("tenant-alpha", "ws-1", QuantFormatTag::BF16);
        ws.record_jin_turn("tenant-alpha", &[1.0, 0.5, 0.25, 0.1], None)
            .unwrap();

        // 1. Missing receipt -> denied!
        assert!(matches!(
            ws.commit(
                "tenant-alpha",
                "promote without receipt",
                PromotionTier::FoundationDurable,
                None
            ),
            Err(LatentMvccError::ManifestGuard(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt { .. }
            ))
        ));

        let state_hash = ws.preview_state_hash();

        // 2. Self-certified experimental verifier -> denied!
        let exp_receipt = ExternalVerificationReceipt {
            receipt_id: "rcpt-001".to_string(),
            verifier_id: "experimental-model-v8".to_string(),
            benchmark_suite: "zen8-eval-v1".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: state_hash.clone(),
            issued_at_ms: 1_770_000_000_000,
        };
        assert!(ws
            .commit(
                "tenant-alpha",
                "exp self-certify",
                PromotionTier::FoundationDurable,
                Some(&exp_receipt)
            )
            .is_err());

        // 3. Mismatched artifact_sha256 -> denied!
        let bad_hash_receipt = ExternalVerificationReceipt {
            receipt_id: "rcpt-002".to_string(),
            verifier_id: "ci-eval-harness".to_string(),
            benchmark_suite: "zen8-eval-v1".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: "a".repeat(64),
            issued_at_ms: 1_770_000_000_000,
        };
        assert!(ws
            .commit(
                "tenant-alpha",
                "wrong hash",
                PromotionTier::FoundationDurable,
                Some(&bad_hash_receipt)
            )
            .is_err());

        // 4. Valid external verification receipt -> succeeds and anchors receipt hash in ledger!
        let valid_receipt = ExternalVerificationReceipt {
            receipt_id: "rcpt-003".to_string(),
            verifier_id: "hanzo-ci-verifier-prod".to_string(),
            benchmark_suite: "zen8-satori-qual-v1".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: state_hash,
            issued_at_ms: 1_770_000_000_000,
        };
        let committed = ws
            .commit(
                "tenant-alpha",
                "verified foundation promotion",
                PromotionTier::FoundationDurable,
                Some(&valid_receipt),
            )
            .unwrap();
        assert_eq!(committed.target_tier, PromotionTier::FoundationDurable);
        assert_eq!(
            committed.verification_receipt_sha256.as_deref(),
            Some(valid_receipt.digest_sha256().as_str())
        );
        assert!(ws.verify_ledger_integrity().is_ok());
    }

    #[test]
    fn test_latent_mvcc_sub_1ms_atomic_rollback_bit_exact() {
        let mut ws = sample_workspace("tenant-zen", "ws-mvcc", QuantFormatTag::BF16);

        let qsa_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(2)
            .with_window_size(8)
            .with_block_size(4)
            .with_landmark_budget(4);
        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(16)
            .with_hidden_dim(32)
            .with_num_heads(1);
        let mut cache = UnlimitedQsaCache::with_ttt_absorber(qsa_cfg, 0, 1, 16, ttt_cfg).unwrap();

        for i in 0..16 {
            let k = vec![(i as f32) * 0.1 + 0.2; 16];
            let v = vec![(i as f32) * 0.05 - 0.1; 16];
            cache.append_token_slices(&k, &v).unwrap();
        }
        ws.capture_unlimited_qsa_layer("tenant-zen", &cache)
            .unwrap();
        ws.update_gdn_summary(
            "tenant-zen",
            GdnRecurrentSummary::from_raw_states(
                vec![0, 1, 2],
                &[0.1, 0.2, 0.3],
                &[0.4, 0.5, 0.6],
                vec![1.0, 2.0, 3.0, 4.0],
                16,
            ),
        )
        .unwrap();
        let c1 = ws
            .commit(
                "tenant-zen",
                "turn-1",
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();
        let committed_hash = ws.preview_state_hash();

        // Begin speculative transaction, mutate heavily, then rollback and measure latency.
        let tx_id = ws.begin_tx("tenant-zen").unwrap();
        for i in 16..32 {
            let k = vec![(i as f32) * 0.2; 16];
            let v = vec![-(i as f32) * 0.3; 16];
            cache.append_token_slices(&k, &v).unwrap();
        }
        ws.capture_unlimited_qsa_layer("tenant-zen", &cache)
            .unwrap();
        ws.record_jin_turn("tenant-zen", &[9.0, 8.0, 7.0, 6.0], None)
            .unwrap();
        assert_ne!(ws.preview_state_hash(), committed_hash);

        let t0 = Instant::now();
        let rolled_tx = ws.rollback_tx("tenant-zen").unwrap();
        let tx_rb_us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(rolled_tx, tx_id);
        assert_eq!(ws.preview_state_hash(), committed_hash);
        assert!(ws.verify_ledger_integrity().is_ok());

        // Also verify committed-revision rollback_to_commit in <1ms!
        ws.record_jin_turn("tenant-zen", &[0.5, 0.4, 0.3, 0.2], None)
            .unwrap();
        let c2 = ws
            .commit(
                "tenant-zen",
                "turn-2",
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();
        assert_ne!(c2.state_hash, c1.state_hash);

        let t1 = Instant::now();
        let rb_entry = ws.rollback_to_commit("tenant-zen", c1.commit_id).unwrap();
        let commit_rb_us = t1.elapsed().as_secs_f64() * 1e6;

        assert_eq!(rb_entry.state_hash, c1.state_hash);
        assert_eq!(ws.preview_state_hash(), c1.state_hash);
        assert!(ws.verify_ledger_integrity().is_ok());

        eprintln!(
            "[latent_mvcc::rollback] tx_rollback={tx_rb_us:.3}us commit_rollback={commit_rb_us:.3}us"
        );
        assert!(
            tx_rb_us < 1_000.0,
            "tx rollback exceeded 1ms: {tx_rb_us:.2}us"
        );
        assert!(
            commit_rb_us < 1_000.0,
            "commit rollback exceeded 1ms: {commit_rb_us:.2}us"
        );
    }

    #[test]
    fn test_latent_mvcc_json_and_binary_roundtrip_and_tamper_detection() {
        let mut ws = sample_workspace("tenant-persist", "ws-cross-turn", QuantFormatTag::Q4K);
        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(12)
            .with_hidden_dim(24)
            .with_num_heads(2);
        let mut absorber = TttEvictionAbsorber::new_for_layer(ttt_cfg, 3).unwrap();
        absorber.step_causal_head(0, &[0.5; 12], &[1.2; 12]);
        absorber.step_causal_head(1, &[-0.4; 12], &[0.8; 12]);

        ws.capture_ttt_layer("tenant-persist", &absorber).unwrap();
        ws.update_gdn_summary(
            "tenant-persist",
            GdnRecurrentSummary::from_raw_states(
                vec![0, 3, 6],
                &[1.0, -1.0],
                &[0.25, 0.75],
                vec![0.1, 0.2, 0.3],
                128,
            ),
        )
        .unwrap();
        let probes: [&[f32]; 3] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
        ];
        ws.record_jin_turn("tenant-persist", &[1.0, 0.0, 0.0, 0.0], Some(&probes))
            .unwrap();
        ws.commit(
            "tenant-persist",
            "turn-1-persist",
            PromotionTier::WorkspacePersistent,
            None,
        )
        .unwrap();

        // 1. JSON roundtrip (bit-exact state & ledger hash)
        let json_bytes = ws.to_json_bytes().unwrap();
        let restored_json =
            LatentWorkspaceMvcc::from_json_bytes(&json_bytes, "tenant-persist").unwrap();
        assert_eq!(restored_json.preview_state_hash(), ws.preview_state_hash());
        assert_eq!(restored_json.head_commit(), ws.head_commit());
        assert_eq!(
            restored_json.state().ttt_layers[&3].weights.sha256_hex(),
            absorber.weights_digest_sha256()
        );

        // 2. Binary wire roundtrip (bit-exact IEEE-754 weights & smaller size)
        let bin_bytes = ws.to_binary_bytes().unwrap();
        let restored_bin =
            LatentWorkspaceMvcc::from_binary_bytes(&bin_bytes, "tenant-persist").unwrap();
        assert_eq!(restored_bin.preview_state_hash(), ws.preview_state_hash());
        assert_eq!(restored_bin.head_commit(), ws.head_commit());
        assert_eq!(
            restored_bin.state().ttt_layers[&3].weights,
            ws.state().ttt_layers[&3].weights
        );

        // 3. Rehydrate live TttEvictionAbsorber from restored workspace and verify bit-exact query!
        let rehydrated =
            TttEvictionAbsorber::from_snapshot(&restored_bin.state().ttt_layers[&3]).unwrap();
        assert_eq!(
            rehydrated.query_fast_weights(&[0.5; 24]),
            absorber.query_fast_weights(&[0.5; 24])
        );

        // 4. Tenant isolation on deserialization (wrong tenant rejected!)
        assert!(matches!(
            LatentWorkspaceMvcc::from_binary_bytes(&bin_bytes, "tenant-attacker"),
            Err(LatentMvccError::TenantIsolationViolation { .. })
        ));
        assert!(matches!(
            LatentWorkspaceMvcc::from_json_bytes(&json_bytes, "tenant-attacker"),
            Err(LatentMvccError::TenantIsolationViolation { .. })
        ));

        // 5. Binary bit-flip tampering detected by SHA-256 frame checksum!
        let mut corrupted = bin_bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        assert!(LatentWorkspaceMvcc::from_binary_bytes(&corrupted, "tenant-persist").is_err());
    }

    #[test]
    fn test_tenant_isolation_and_cross_tenant_merge_blocked() {
        let mut registry = LatentWorkspaceRegistry::new();
        let id_a = TenantWorkspaceId::new("tenant-a", "shared-name", "zen8", QuantFormatTag::BF16)
            .unwrap();
        let id_b =
            TenantWorkspaceId::new("tenant-b", "only-b", "zen8", QuantFormatTag::BF16).unwrap();

        registry.create_workspace(id_a).unwrap();
        registry.create_workspace(id_b).unwrap();

        // Tenant A cannot read or mutate Tenant B's workspace:
        assert!(matches!(
            registry.get("tenant-a", "only-b"),
            Err(LatentMvccError::TenantIsolationViolation { .. })
        ));
        assert!(matches!(
            registry.get_mut("tenant-a", "only-b"),
            Err(LatentMvccError::TenantIsolationViolation { .. })
        ));

        // Cross-tenant state merge into Tenant A's workspace is rejected:
        let state_b = registry.get("tenant-b", "only-b").unwrap().state().clone();
        let ws_a = registry.get_mut("tenant-a", "shared-name").unwrap();
        assert!(matches!(
            ws_a.merge_workspace_state("tenant-a", &state_b, true, &[]),
            Err(LatentMvccError::TenantIsolationViolation { .. })
        ));
    }

    #[test]
    fn test_jin_ema_and_effective_rank_collapse_detection() {
        let mut health = JinLatentHealth::new(0.9, 1.8);

        // 4 mutually orthogonal equal-norm probes -> effective rank == 4.0 (healthy!)
        let healthy_probes: [&[f32]; 4] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
        ];
        let erank_healthy = health.update_effective_rank(&healthy_probes);
        assert!(
            (erank_healthy - 4.0).abs() < 1e-4,
            "orthogonal 4D probes should have effective rank 4.0, got {erank_healthy}"
        );
        assert!(health.is_healthy());

        // Rank-1 collapsed probes -> effective rank == 1.0 (unhealthy!)
        let collapsed_probes: [&[f32]; 4] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[2.0, 0.0, 0.0, 0.0],
            &[3.0, 0.0, 0.0, 0.0],
            &[4.0, 0.0, 0.0, 0.0],
        ];
        let erank_collapsed = health.update_effective_rank(&collapsed_probes);
        assert!(
            (erank_collapsed - 1.0).abs() < 1e-4,
            "rank-1 collapsed probes should have effective rank 1.0, got {erank_collapsed}"
        );
        assert!(!health.is_healthy());

        // Verify Jin EMA tracks causal drift smoothly:
        health.update_ema(&[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(health.cosine_drift_from_ema, 0.0);
        health.update_ema(&[0.0, 1.0, 0.0, 0.0]);
        assert!((health.cosine_drift_from_ema - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_ledger_tampering_detected_fail_closed() {
        let mut ws = sample_workspace("tenant-audit", "ws-ledger", QuantFormatTag::BF16);
        ws.record_jin_turn("tenant-audit", &[1.0, 2.0, 3.0], None)
            .unwrap();
        ws.commit(
            "tenant-audit",
            "c1",
            PromotionTier::WorkspacePersistent,
            None,
        )
        .unwrap();
        ws.record_jin_turn("tenant-audit", &[4.0, 5.0, 6.0], None)
            .unwrap();
        ws.commit(
            "tenant-audit",
            "c2",
            PromotionTier::WorkspacePersistent,
            None,
        )
        .unwrap();
        assert!(ws.verify_ledger_integrity().is_ok());

        // Tamper with historical commit note -> chain verification MUST fail!
        let mut tampered = ws.clone();
        tampered.ledger[1].note = "forged-note".to_string();
        assert!(matches!(
            tampered.verify_ledger_integrity(),
            Err(LatentMvccError::LedgerIntegrity { commit_id: 1, .. })
        ));
    }

    #[test]
    fn test_workspace_merge_enforces_manifest_guard_end_to_end() {
        let mut ws_target = sample_workspace("tenant-m", "target", QuantFormatTag::BF16);
        let ws_src_q4k = sample_workspace("tenant-m", "src-q4k", QuantFormatTag::Q4K);
        let ws_src_bf16 = sample_workspace("tenant-m", "src-bf16", QuantFormatTag::BF16);

        // Cross-quant raw merge blocked:
        assert!(matches!(
            ws_target.merge_workspace_state("tenant-m", ws_src_q4k.state(), true, &[]),
            Err(LatentMvccError::ManifestGuard(
                ManifestGuardViolation::CrossQuantizationRawMerge { .. }
            ))
        ));

        // Protected layer dense write blocked even for matching quantization:
        let bad_targets = vec![WriteTargetSpec {
            tensor_name: "model.layers.2.shared_expert.down_proj".to_string(),
            is_dense_write: true,
        }];
        assert!(matches!(
            ws_target.merge_workspace_state("tenant-m", ws_src_bf16.state(), true, &bad_targets),
            Err(LatentMvccError::ManifestGuard(
                ManifestGuardViolation::ProtectedLayerDenseWrite { .. }
            ))
        ));

        // Matching quantization + safe target succeeds:
        let ok_targets = vec![WriteTargetSpec {
            tensor_name: "model.layers.2.ttt_absorber.w2".to_string(),
            is_dense_write: true,
        }];
        assert!(ws_target
            .merge_workspace_state("tenant-m", ws_src_bf16.state(), true, &ok_targets)
            .is_ok());
    }

    #[test]
    fn test_latent_mvcc_multi_turn_cross_session_satori_lifecycle() {
        // Turn 1: stream tokens into UnlimitedQsaCache + TttEvictionAbsorber, capture into
        // LatentWorkspaceMvcc, persist to binary bytes.
        let id = TenantWorkspaceId::new(
            "tenant-satori",
            "session-01",
            "zen8-35b",
            QuantFormatTag::BF16,
        )
        .unwrap();
        let mut ws = LatentWorkspaceMvcc::new(id);

        let qsa_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(2)
            .with_window_size(8)
            .with_block_size(4)
            .with_landmark_budget(4)
            .with_rope_reindex(false);
        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(8)
            .with_hidden_dim(16)
            .with_num_heads(1);
        let mut cache = UnlimitedQsaCache::with_ttt_absorber(qsa_cfg, 2, 1, 8, ttt_cfg).unwrap();

        for i in 0..24 {
            let k: Vec<f32> = (0..8).map(|j| ((i + j) as f32 * 0.2).sin()).collect();
            let v: Vec<f32> = (0..8).map(|j| ((i + j) as f32 * 0.3).cos()).collect();
            cache.append_token_slices(&k, &v).unwrap();
        }
        assert!(cache.total_evicted_tokens() > 0);
        assert!(
            cache
                .ttt_absorber()
                .unwrap()
                .runtime_state()
                .tokens_absorbed
                > 0
        );

        ws.capture_unlimited_qsa_layer("tenant-satori", &cache)
            .unwrap();
        ws.update_gdn_summary(
            "tenant-satori",
            GdnRecurrentSummary::from_raw_states(
                vec![0, 1, 3],
                &[0.1, 0.2, 0.3, 0.4],
                &[0.5, 0.6, 0.7, 0.8],
                vec![0.25, 0.5, 0.75, 1.0],
                24,
            ),
        )
        .unwrap();
        let probes: [&[f32]; 3] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
        ];
        ws.record_jin_turn("tenant-satori", &[0.25, 0.5, 0.75, 1.0], Some(&probes))
            .unwrap();
        assert!(ws.state().jin_health.is_healthy());

        let c1 = ws
            .commit(
                "tenant-satori",
                "turn-1-checkpoint",
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();
        let persisted = ws.to_binary_bytes().unwrap();

        // Turn 2 (new process): deserialize workspace, verify ledger & rehydrate TTT fast weights,
        // then promote to FoundationDurable with external verification receipt.
        let mut ws2 = LatentWorkspaceMvcc::from_binary_bytes(&persisted, "tenant-satori").unwrap();
        assert_eq!(ws2.head_commit(), &c1);
        assert_eq!(ws2.state().qsa_layers[&2].total_tokens_seen, 24);
        assert_eq!(
            ws2.state().ttt_layers[&2].weights.sha256_hex(),
            cache.ttt_absorber().unwrap().weights_digest_sha256()
        );

        let receipt = ExternalVerificationReceipt {
            receipt_id: "satori-qual-001".to_string(),
            verifier_id: "hanzo-ci-evaluator".to_string(),
            benchmark_suite: "zen8-longctx-needle-v1".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: ws2.preview_state_hash(),
            issued_at_ms: 1_770_000_001_000,
        };
        let c2 = ws2
            .commit(
                "tenant-satori",
                "foundation-promote",
                PromotionTier::FoundationDurable,
                Some(&receipt),
            )
            .unwrap();
        assert_eq!(c2.commit_id, 2);
        assert_eq!(c2.parent_hash, c1.commit_hash);
        assert!(ws2.verify_ledger_integrity().is_ok());
    }
}
