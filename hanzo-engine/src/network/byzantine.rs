// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byzantine-Robust Decentralized Low-Rank Adapter Aggregation for Pillar III (Hanzo Network).
//!
//! Independent contributors connected over slow, untrusted global links train composable
//! low-rank `(A, B)` adapter deltas matching Zen 7's [`hanzo_quant::CompressedDeltaBundle`] /
//! LoRA representation rather than synchronizing dense weights every step.
//!
//! Defenses implemented in pure Rust `f64`/`f32`:
//! - [`AggregationRule::CoordinateTrimmedMean`]
//! - [`AggregationRule::MultiKrum`]
//! - [`AggregationRule::NormClippedCosineMedian`]
//! - [`PeerQuarantine`] automatic strike & quarantine registry (norm explosion, sign-flip /
//!   negative cosine against median, NaN/Inf injection, failed verification challenges).

use crate::network::verifiable_compute::FraudProof;
use hanzo_quant::CompressedDeltaTarget;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Errors returned during Byzantine-robust adapter aggregation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ByzantineError {
    #[error("no adapter delta submissions provided")]
    EmptySubmissions,
    #[error("no valid non-quarantined submissions survived screening")]
    NoSurvivingSubmissions,
    #[error("invalid aggregation rule configuration: {0}")]
    InvalidRuleConfig(String),
    #[error(
        "insufficient surviving peers ({surviving}) for rule requirements (need >= {required})"
    )]
    InsufficientPeers { surviving: usize, required: usize },
    #[error("adapter module `{module}` shape mismatch: {reason}")]
    InvalidModuleShape { module: String, reason: String },
    #[error("submission from peer `{peer_id}` has incompatible schema: {reason}")]
    SchemaMismatch { peer_id: String, reason: String },
}

/// Composable low-rank `(A, B)` adapter delta for a single Zen 7 projection module.
///
/// Mirrors Zen 7's `CompressedDeltaBundle` (`ΔW = (alpha / rank) * B @ A`) without ever
/// synchronizing dense `[n_out, k_in]` weights across slow global links.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankModuleDelta {
    /// Canonical module name (e.g. `"layers.24.linear_attn.out_proj"`).
    pub module_name: String,
    /// Output projection dimension `N`.
    pub n_out: usize,
    /// Input projection dimension `K`.
    pub k_in: usize,
    /// Low-rank bottleneck `r`.
    pub rank: usize,
    /// LoRA scaling coefficient `alpha`.
    pub alpha: f32,
    /// Factor `A` stored row-major as `[rank, k_in]`.
    pub factor_a: Vec<f32>,
    /// Factor `B` stored row-major as `[n_out, rank]`.
    pub factor_b: Vec<f32>,
}

impl LowRankModuleDelta {
    /// Constructs and validates a low-rank `(A, B)` module delta.
    pub fn new(
        module_name: impl Into<String>,
        n_out: usize,
        k_in: usize,
        rank: usize,
        alpha: f32,
        factor_a: Vec<f32>,
        factor_b: Vec<f32>,
    ) -> Result<Self, ByzantineError> {
        let delta = Self {
            module_name: module_name.into(),
            n_out,
            k_in,
            rank,
            alpha,
            factor_a,
            factor_b,
        };
        delta.validate_shapes()?;
        Ok(delta)
    }

    /// Resolves `(layer_idx, CompressedDeltaTarget)` when `module_name` matches a canonical Zen 7
    /// projection slot.
    pub fn compressed_delta_target(&self) -> Option<(usize, CompressedDeltaTarget)> {
        CompressedDeltaTarget::parse_module_name(&self.module_name)
    }

    /// Validates factor lengths and positive dimensions (does NOT reject NaN/Inf so the caller
    /// can quarantine non-finite poisoning peers cleanly).
    pub fn validate_shapes(&self) -> Result<(), ByzantineError> {
        if self.n_out == 0 || self.k_in == 0 || self.rank == 0 {
            return Err(ByzantineError::InvalidModuleShape {
                module: self.module_name.clone(),
                reason: "n_out, k_in, and rank must be > 0".to_string(),
            });
        }
        let expected_a = self.rank.saturating_mul(self.k_in);
        if self.factor_a.len() != expected_a {
            return Err(ByzantineError::InvalidModuleShape {
                module: self.module_name.clone(),
                reason: format!(
                    "factor_a length {} != rank*k_in ({expected_a})",
                    self.factor_a.len()
                ),
            });
        }
        let expected_b = self.n_out.saturating_mul(self.rank);
        if self.factor_b.len() != expected_b {
            return Err(ByzantineError::InvalidModuleShape {
                module: self.module_name.clone(),
                reason: format!(
                    "factor_b length {} != n_out*rank ({expected_b})",
                    self.factor_b.len()
                ),
            });
        }
        Ok(())
    }

    /// Returns `true` if `alpha` or any entry in `factor_a` / `factor_b` is NaN or Inf.
    pub fn has_non_finite(&self) -> bool {
        !self.alpha.is_finite()
            || self.factor_a.iter().any(|v| !v.is_finite())
            || self.factor_b.iter().any(|v| !v.is_finite())
    }

    /// Total number of scalar parameters across `(factor_a, factor_b)`.
    pub fn flat_len(&self) -> usize {
        self.factor_a.len() + self.factor_b.len()
    }

    /// Appends `(factor_a, factor_b)` as `f64` into `out`.
    pub fn write_flat_f64(&self, out: &mut Vec<f64>) {
        out.extend(self.factor_a.iter().map(|&v| f64::from(v)));
        out.extend(self.factor_b.iter().map(|&v| f64::from(v)));
    }

    /// Reconstructs a `LowRankModuleDelta` with this module's metadata from a flat `f64` slice.
    pub fn from_flat_f64(&self, flat: &[f64]) -> Self {
        let a_len = self.factor_a.len();
        let factor_a = flat[..a_len].iter().map(|&v| f64_to_f32(v)).collect();
        let factor_b = flat[a_len..a_len + self.factor_b.len()]
            .iter()
            .map(|&v| f64_to_f32(v))
            .collect();
        Self {
            module_name: self.module_name.clone(),
            n_out: self.n_out,
            k_in: self.k_in,
            rank: self.rank,
            alpha: self.alpha,
            factor_a,
            factor_b,
        }
    }

    /// Euclidean L2 norm over concatenated `(factor_a, factor_b)`.
    pub fn l2_norm(&self) -> f64 {
        let sum_sq: f64 = self
            .factor_a
            .iter()
            .chain(self.factor_b.iter())
            .map(|&v| {
                let x = f64::from(v);
                x * x
            })
            .sum();
        sum_sq.sqrt()
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

/// A single contributor's low-rank adapter update submitted for a decentralized training round.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdapterDeltaSubmission {
    pub peer_id: String,
    pub round_id: u64,
    pub base_model_sha256: String,
    /// Canonical ordered map from Zen 7 module name to low-rank `(A, B)` delta.
    pub modules: BTreeMap<String, LowRankModuleDelta>,
    /// Optional digest of a [`crate::network::VerifiedWorkReceipt`] backing this step.
    pub verification_receipt_digest: Option<String>,
}

impl AdapterDeltaSubmission {
    /// Returns `true` if any module contains NaN or Inf values.
    pub fn has_non_finite(&self) -> bool {
        self.modules
            .values()
            .any(LowRankModuleDelta::has_non_finite)
    }

    /// Flattens all modules in canonical `BTreeMap` key order into a single `f64` parameter vector.
    pub fn flatten_f64(&self) -> Vec<f64> {
        let total: usize = self
            .modules
            .values()
            .map(LowRankModuleDelta::flat_len)
            .sum();
        let mut out = Vec::with_capacity(total);
        for module in self.modules.values() {
            module.write_flat_f64(&mut out);
        }
        out
    }

    /// Euclidean L2 norm of the flattened adapter update.
    pub fn l2_norm(&self) -> f64 {
        vec_l2_norm(&self.flatten_f64())
    }

    /// Checks whether this submission's `base_model_sha256` and module shapes match `template`.
    pub fn matches_schema(&self, template: &Self) -> Result<(), String> {
        if self.base_model_sha256 != template.base_model_sha256 {
            return Err(format!(
                "base_model_sha256 `{}` != expected `{}`",
                self.base_model_sha256, template.base_model_sha256
            ));
        }
        if self.modules.len() != template.modules.len() {
            return Err(format!(
                "module count {} != expected {}",
                self.modules.len(),
                template.modules.len()
            ));
        }
        for (name, tmpl_mod) in &template.modules {
            let Some(cand_mod) = self.modules.get(name) else {
                return Err(format!("missing module `{name}`"));
            };
            if let Err(e) = cand_mod.validate_shapes() {
                return Err(e.to_string());
            }
            if cand_mod.n_out != tmpl_mod.n_out
                || cand_mod.k_in != tmpl_mod.k_in
                || cand_mod.rank != tmpl_mod.rank
            {
                return Err(format!(
                    "module `{name}` shape ({},{},{}) != expected ({},{},{})",
                    cand_mod.n_out,
                    cand_mod.k_in,
                    cand_mod.rank,
                    tmpl_mod.n_out,
                    tmpl_mod.k_in,
                    tmpl_mod.rank
                ));
            }
        }
        Ok(())
    }

    fn reconstruct_modules(&self, flat: &[f64]) -> BTreeMap<String, LowRankModuleDelta> {
        let mut out = BTreeMap::new();
        let mut offset = 0;
        for (name, tmpl_mod) in &self.modules {
            let len = tmpl_mod.flat_len();
            out.insert(
                name.clone(),
                tmpl_mod.from_flat_f64(&flat[offset..offset + len]),
            );
            offset += len;
        }
        out
    }
}

/// Provably Byzantine-robust aggregation rule applied to surviving low-rank adapter vectors.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AggregationRule {
    /// Coordinate-wise trimmed mean: drops `floor(n * trim_fraction)` lowest and highest values
    /// independently per coordinate before averaging.
    CoordinateTrimmedMean { trim_fraction: f64 },
    /// Multi-Krum (Blanchard et al., 2017): scores each peer by the sum of squared Euclidean
    /// distances to its `n - f - 2` nearest neighbors and averages the `select_m` lowest-score peers.
    MultiKrum {
        max_byzantine: usize,
        select_m: usize,
    },
    /// Norm-clipped cosine median: computes coordinate-wise median reference, drops peers with
    /// cosine similarity `< min_median_cosine`, clips remaining L2 norms to `max_l2_norm`, and
    /// aggregates via coordinate-wise median.
    NormClippedCosineMedian {
        max_l2_norm: f64,
        min_median_cosine: f64,
    },
}

impl AggregationRule {
    fn label(&self) -> String {
        match self {
            Self::CoordinateTrimmedMean { trim_fraction } => {
                format!("CoordinateTrimmedMean(trim={trim_fraction:.3})")
            }
            Self::MultiKrum {
                max_byzantine,
                select_m,
            } => format!("MultiKrum(f={max_byzantine}, m={select_m})"),
            Self::NormClippedCosineMedian {
                max_l2_norm,
                min_median_cosine,
            } => format!(
                "NormClippedCosineMedian(max_norm={max_l2_norm:.3}, min_cos={min_median_cosine:.3})"
            ),
        }
    }
}

// ============================================================================
// Automatic Peer Quarantine Registry
// ============================================================================

/// Categorized Byzantine anomaly detected on a contributor peer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AnomalyKind {
    /// Peer injected NaN or +/-Inf into low-rank adapter factors.
    NonFiniteInjection,
    /// Peer's update L2 norm exploded relative to median or hard cap.
    NormExplosion {
        observed_norm: f64,
        reference_norm: f64,
    },
    /// Peer's update direction contradicted the honest median (sign-flip or adversarial cosine).
    SignFlipOrCosineAnomaly {
        cosine_to_median: f64,
        threshold: f64,
    },
    /// Peer failed a Pillar III cryptographic verification challenge (verified [`FraudProof`]).
    FailedVerificationChallenge {
        job_id: String,
        proof_digest: String,
    },
    /// Peer submitted an incompatible adapter schema / model digest.
    SchemaMismatch { reason: String },
}

impl AnomalyKind {
    /// Returns `true` for severe Byzantine faults that warrant immediate quarantine when
    /// `QuarantinePolicy::severe_immediate_quarantine` is enabled.
    pub fn is_severe(&self) -> bool {
        matches!(
            self,
            Self::NonFiniteInjection
                | Self::NormExplosion { .. }
                | Self::SignFlipOrCosineAnomaly { .. }
                | Self::FailedVerificationChallenge { .. }
        )
    }
}

/// Recorded strike entry for auditability and governance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnomalyStrike {
    pub round_id: u64,
    pub kind: AnomalyKind,
    pub weight: u32,
}

/// Per-peer reputation and quarantine state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeerRecord {
    pub peer_id: String,
    pub total_strikes: u32,
    pub quarantined: bool,
    pub quarantined_at_round: Option<u64>,
    pub history: Vec<AnomalyStrike>,
}

/// Thresholds governing automatic Byzantine peer quarantine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuarantinePolicy {
    /// Cumulative strike count at which a peer is automatically quarantined.
    pub max_strikes_before_quarantine: u32,
    /// Flag `NormExplosion` if `peer_norm > norm_explosion_multiplier * median_norm`.
    pub norm_explosion_multiplier: f64,
    /// Optional absolute L2 norm ceiling above which `NormExplosion` is flagged.
    pub absolute_max_norm: Option<f64>,
    /// Flag `SignFlipOrCosineAnomaly` if `cosine(peer, median) < min_cosine_to_median`.
    pub min_cosine_to_median: f64,
    /// If `true`, severe anomalies (NaN/Inf, norm explosion, sign-flip, verified fraud proof)
    /// immediately quarantine the peer before the current round's aggregation.
    pub severe_immediate_quarantine: bool,
}

impl Default for QuarantinePolicy {
    fn default() -> Self {
        Self {
            max_strikes_before_quarantine: 1,
            norm_explosion_multiplier: 5.0,
            absolute_max_norm: None,
            min_cosine_to_median: 0.0,
            severe_immediate_quarantine: true,
        }
    }
}

/// Automatic Peer Quarantine Registry tracking Byzantine strikes across rounds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PeerQuarantine {
    policy: QuarantinePolicy,
    records: BTreeMap<String, PeerRecord>,
}

impl PeerQuarantine {
    pub fn new(policy: QuarantinePolicy) -> Self {
        Self {
            policy,
            records: BTreeMap::new(),
        }
    }

    pub fn policy(&self) -> &QuarantinePolicy {
        &self.policy
    }

    /// Records an anomaly strike against `peer_id` and returns `true` if the peer is quarantined.
    pub fn record_strike(&mut self, peer_id: &str, round_id: u64, kind: AnomalyKind) -> bool {
        let weight = if self.policy.severe_immediate_quarantine && kind.is_severe() {
            self.policy.max_strikes_before_quarantine.max(1)
        } else {
            1
        };

        let rec = self
            .records
            .entry(peer_id.to_string())
            .or_insert_with(|| PeerRecord {
                peer_id: peer_id.to_string(),
                total_strikes: 0,
                quarantined: false,
                quarantined_at_round: None,
                history: Vec::new(),
            });

        rec.total_strikes = rec.total_strikes.saturating_add(weight);
        rec.history.push(AnomalyStrike {
            round_id,
            kind,
            weight,
        });

        if !rec.quarantined && rec.total_strikes >= self.policy.max_strikes_before_quarantine {
            rec.quarantined = true;
            rec.quarantined_at_round = Some(round_id);
        }
        rec.quarantined
    }

    /// Quarantines a peer based on a verified cryptographic [`FraudProof`] from
    /// [`crate::network::verifiable_compute`].
    pub fn record_fraud_proof(&mut self, fraud: &FraudProof, round_id: u64) -> bool {
        self.record_strike(
            &fraud.commitment.provider_peer_id,
            round_id,
            AnomalyKind::FailedVerificationChallenge {
                job_id: fraud.commitment.job_id.clone(),
                proof_digest: fraud.proof_digest_sha256.clone(),
            },
        )
    }

    /// Returns `true` if `peer_id` is currently quarantined.
    pub fn is_quarantined(&self, peer_id: &str) -> bool {
        self.records.get(peer_id).is_some_and(|r| r.quarantined)
    }

    /// Returns all currently quarantined peer IDs in sorted order.
    pub fn quarantined_peers(&self) -> Vec<String> {
        self.records
            .values()
            .filter(|r| r.quarantined)
            .map(|r| r.peer_id.clone())
            .collect()
    }

    /// Inspects a peer's strike history and quarantine state.
    pub fn peer_record(&self, peer_id: &str) -> Option<&PeerRecord> {
        self.records.get(peer_id)
    }

    /// Reinstates a previously quarantined peer (explicit governance action).
    pub fn reinstate(&mut self, peer_id: &str) {
        if let Some(rec) = self.records.get_mut(peer_id) {
            rec.quarantined = false;
            rec.quarantined_at_round = None;
            rec.total_strikes = 0;
        }
    }
}

/// Output of a Byzantine-robust aggregation round.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AggregationResult {
    pub round_id: u64,
    pub base_model_sha256: String,
    pub aggregated_modules: BTreeMap<String, LowRankModuleDelta>,
    pub accepted_peers: Vec<String>,
    pub rejected_peers: Vec<(String, String)>,
    pub newly_quarantined_peers: Vec<String>,
    pub rule_used: String,
}

/// Decentralized Byzantine-robust aggregator for Zen 7 low-rank adapter updates.
#[derive(Clone, Debug)]
pub struct ByzantineAggregator {
    pub rule: AggregationRule,
    pub quarantine: PeerQuarantine,
}

impl ByzantineAggregator {
    pub fn new(rule: AggregationRule, quarantine: PeerQuarantine) -> Self {
        Self { rule, quarantine }
    }

    pub fn with_default_quarantine(rule: AggregationRule) -> Self {
        Self {
            rule,
            quarantine: PeerQuarantine::default(),
        }
    }

    /// Screens submissions through [`PeerQuarantine`] and aggregates surviving updates with
    /// [`Self::rule`].
    pub fn aggregate(
        &mut self,
        submissions: &[AdapterDeltaSubmission],
    ) -> Result<AggregationResult, ByzantineError> {
        if submissions.is_empty() {
            return Err(ByzantineError::EmptySubmissions);
        }
        validate_rule_config(self.rule)?;

        let mut rejected_peers: Vec<(String, String)> = Vec::new();
        let mut newly_quarantined_peers: Vec<String> = Vec::new();
        let mut rejected_in_batch: usize = 0;

        // Pass 1: Exclude already-quarantined peers and non-finite / malformed submissions.
        let mut finite_candidates: Vec<(&AdapterDeltaSubmission, Vec<f64>)> = Vec::new();
        let mut schema_template: Option<&AdapterDeltaSubmission> = None;

        for sub in submissions {
            if self.quarantine.is_quarantined(&sub.peer_id) {
                rejected_peers.push((sub.peer_id.clone(), "already quarantined".to_string()));
                rejected_in_batch += 1;
                continue;
            }
            if sub.modules.is_empty() {
                let q = self.quarantine.record_strike(
                    &sub.peer_id,
                    sub.round_id,
                    AnomalyKind::SchemaMismatch {
                        reason: "empty module map".to_string(),
                    },
                );
                if q {
                    newly_quarantined_peers.push(sub.peer_id.clone());
                }
                rejected_peers.push((sub.peer_id.clone(), "empty module map".to_string()));
                rejected_in_batch += 1;
                continue;
            }
            // Validate shapes before touching values.
            let mut shape_err: Option<String> = None;
            for m in sub.modules.values() {
                if let Err(e) = m.validate_shapes() {
                    shape_err = Some(e.to_string());
                    break;
                }
            }
            if let Some(reason) = shape_err {
                let q = self.quarantine.record_strike(
                    &sub.peer_id,
                    sub.round_id,
                    AnomalyKind::SchemaMismatch {
                        reason: reason.clone(),
                    },
                );
                if q {
                    newly_quarantined_peers.push(sub.peer_id.clone());
                }
                rejected_peers.push((sub.peer_id.clone(), reason));
                rejected_in_batch += 1;
                continue;
            }

            if sub.has_non_finite() {
                let q = self.quarantine.record_strike(
                    &sub.peer_id,
                    sub.round_id,
                    AnomalyKind::NonFiniteInjection,
                );
                if q {
                    newly_quarantined_peers.push(sub.peer_id.clone());
                }
                rejected_peers.push((sub.peer_id.clone(), "NaN/Inf injection".to_string()));
                rejected_in_batch += 1;
                continue;
            }

            if let Some(tmpl) = schema_template {
                if let Err(reason) = sub.matches_schema(tmpl) {
                    let q = self.quarantine.record_strike(
                        &sub.peer_id,
                        sub.round_id,
                        AnomalyKind::SchemaMismatch {
                            reason: reason.clone(),
                        },
                    );
                    if q {
                        newly_quarantined_peers.push(sub.peer_id.clone());
                    }
                    rejected_peers.push((sub.peer_id.clone(), reason));
                    rejected_in_batch += 1;
                    continue;
                }
            } else {
                schema_template = Some(sub);
            }

            finite_candidates.push((sub, sub.flatten_f64()));
        }

        let Some(template) = schema_template else {
            return Err(ByzantineError::NoSurvivingSubmissions);
        };
        if finite_candidates.is_empty() {
            return Err(ByzantineError::NoSurvivingSubmissions);
        }

        // Pass 2: Robust median-based statistical anomaly detection (norm explosion & sign-flip).
        let raw_vecs: Vec<&[f64]> = finite_candidates
            .iter()
            .map(|(_, v)| v.as_slice())
            .collect();
        let median_vec = coordinate_wise_median(&raw_vecs);
        let median_vec_norm = vec_l2_norm(&median_vec);
        let norms: Vec<f64> = raw_vecs.iter().map(|v| vec_l2_norm(v)).collect();
        let median_norm = scalar_median(&norms);

        let policy = self.quarantine.policy().clone();
        let mut surviving: Vec<(&AdapterDeltaSubmission, Vec<f64>)> = Vec::new();

        for ((sub, vec), &norm) in finite_candidates.into_iter().zip(norms.iter()) {
            let mut quarantined_now = false;
            let mut rejection_reason: Option<String> = None;

            let exploded_rel =
                median_norm > 1e-12 && norm > policy.norm_explosion_multiplier * median_norm;
            let exploded_abs = policy.absolute_max_norm.is_some_and(|cap| norm > cap);
            if exploded_rel || exploded_abs {
                let ref_norm = if exploded_rel {
                    median_norm
                } else {
                    policy.absolute_max_norm.unwrap_or(median_norm)
                };
                if self.quarantine.record_strike(
                    &sub.peer_id,
                    sub.round_id,
                    AnomalyKind::NormExplosion {
                        observed_norm: norm,
                        reference_norm: ref_norm,
                    },
                ) {
                    quarantined_now = true;
                    rejection_reason = Some(format!(
                        "norm explosion (norm={norm:.3}, ref={ref_norm:.3})"
                    ));
                }
            }

            if !quarantined_now && median_vec_norm > 1e-12 {
                let cos = cosine_similarity(&vec, &median_vec);
                if cos < policy.min_cosine_to_median {
                    if self.quarantine.record_strike(
                        &sub.peer_id,
                        sub.round_id,
                        AnomalyKind::SignFlipOrCosineAnomaly {
                            cosine_to_median: cos,
                            threshold: policy.min_cosine_to_median,
                        },
                    ) {
                        quarantined_now = true;
                        rejection_reason = Some(format!(
                            "sign-flip/cosine anomaly (cos={cos:.4} < {:.4})",
                            policy.min_cosine_to_median
                        ));
                    }
                }
            }

            if quarantined_now {
                newly_quarantined_peers.push(sub.peer_id.clone());
                rejected_peers.push((
                    sub.peer_id.clone(),
                    rejection_reason.unwrap_or_else(|| "quarantined".to_string()),
                ));
                rejected_in_batch += 1;
            } else {
                surviving.push((sub, vec));
            }
        }

        if surviving.is_empty() {
            return Err(ByzantineError::NoSurvivingSubmissions);
        }

        // Pass 3: Execute the mathematically Byzantine-robust aggregation rule.
        let surviving_slices: Vec<&[f64]> = surviving.iter().map(|(_, v)| v.as_slice()).collect();
        let (aggregated_flat, selected_indices) =
            apply_aggregation_rule(self.rule, &surviving_slices, rejected_in_batch)?;

        let accepted_peers: Vec<String> = selected_indices
            .into_iter()
            .map(|idx| surviving[idx].0.peer_id.clone())
            .collect();
        let aggregated_modules = template.reconstruct_modules(&aggregated_flat);

        Ok(AggregationResult {
            round_id: template.round_id,
            base_model_sha256: template.base_model_sha256.clone(),
            aggregated_modules,
            accepted_peers,
            rejected_peers,
            newly_quarantined_peers,
            rule_used: self.rule.label(),
        })
    }
}

fn validate_rule_config(rule: AggregationRule) -> Result<(), ByzantineError> {
    match rule {
        AggregationRule::CoordinateTrimmedMean { trim_fraction } => {
            if !trim_fraction.is_finite() || !(0.0..0.5).contains(&trim_fraction) {
                return Err(ByzantineError::InvalidRuleConfig(
                    "trim_fraction must be finite and in [0.0, 0.5)".to_string(),
                ));
            }
        }
        AggregationRule::MultiKrum { select_m, .. } => {
            if select_m == 0 {
                return Err(ByzantineError::InvalidRuleConfig(
                    "MultiKrum select_m must be >= 1".to_string(),
                ));
            }
        }
        AggregationRule::NormClippedCosineMedian {
            max_l2_norm,
            min_median_cosine,
        } => {
            if !max_l2_norm.is_finite() || max_l2_norm <= 0.0 {
                return Err(ByzantineError::InvalidRuleConfig(
                    "max_l2_norm must be finite and > 0".to_string(),
                ));
            }
            if !min_median_cosine.is_finite() || !(-1.0..=1.0).contains(&min_median_cosine) {
                return Err(ByzantineError::InvalidRuleConfig(
                    "min_median_cosine must be in [-1.0, 1.0]".to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Applies the configured Byzantine-robust aggregation rule directly to `vectors`, returning
/// `(aggregated_vector, accepted_indices)`.
fn apply_aggregation_rule(
    rule: AggregationRule,
    vectors: &[&[f64]],
    already_rejected_in_batch: usize,
) -> Result<(Vec<f64>, Vec<usize>), ByzantineError> {
    let n = vectors.len();
    if n == 0 {
        return Err(ByzantineError::NoSurvivingSubmissions);
    }
    let dim = vectors[0].len();

    match rule {
        AggregationRule::CoordinateTrimmedMean { trim_fraction } => {
            let n_f64 = f64::from(u32::try_from(n).unwrap_or(u32::MAX));
            let trim_k = floor_nonneg_to_usize(n_f64 * trim_fraction);
            if 2 * trim_k >= n {
                return Err(ByzantineError::InsufficientPeers {
                    surviving: n,
                    required: 2 * trim_k + 1,
                });
            }
            let keep_count = n - 2 * trim_k;
            let keep_denom = f64::from(u32::try_from(keep_count).unwrap_or(1));
            let mut out = vec![0.0_f64; dim];
            let mut col = vec![0.0_f64; n];

            for coord in 0..dim {
                for (i, v) in vectors.iter().enumerate() {
                    col[i] = v[coord];
                }
                col.sort_by(f64::total_cmp);
                let sum: f64 = col[trim_k..n - trim_k].iter().sum();
                out[coord] = sum / keep_denom;
            }
            Ok((out, (0..n).collect()))
        }

        AggregationRule::MultiKrum {
            max_byzantine,
            select_m,
        } => {
            // Adjust residual Byzantine budget for malicious peers already quarantined in this round.
            let effective_f = max_byzantine.saturating_sub(already_rejected_in_batch);
            let min_required = if effective_f == 0 {
                1
            } else {
                2 * effective_f + 3
            };
            if n < min_required {
                return Err(ByzantineError::InsufficientPeers {
                    surviving: n,
                    required: min_required,
                });
            }

            if n <= 2 {
                // Only reachable when effective_f == 0 and 1..=2 honest peers remain.
                let mean = mean_of_indices(vectors, &(0..n).collect::<Vec<_>>());
                return Ok((mean, (0..n).collect()));
            }

            let k_neighbors = n.saturating_sub(effective_f + 2).max(1);
            let mut scores: Vec<(usize, f64)> = Vec::with_capacity(n);
            let mut dists = Vec::with_capacity(n - 1);

            for i in 0..n {
                dists.clear();
                for j in 0..n {
                    if i != j {
                        dists.push(squared_l2_distance(vectors[i], vectors[j]));
                    }
                }
                dists.sort_by(f64::total_cmp);
                let score: f64 = dists.iter().take(k_neighbors).sum();
                scores.push((i, score));
            }
            scores.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let max_selectable = n.saturating_sub(effective_f).max(1);
            let m = select_m.min(max_selectable);
            let chosen: Vec<usize> = scores.into_iter().take(m).map(|(idx, _)| idx).collect();
            let agg = mean_of_indices(vectors, &chosen);
            Ok((agg, chosen))
        }

        AggregationRule::NormClippedCosineMedian {
            max_l2_norm,
            min_median_cosine,
        } => {
            let ref_median = coordinate_wise_median(vectors);
            let ref_norm = vec_l2_norm(&ref_median);

            let mut clipped_vecs: Vec<Vec<f64>> = Vec::new();
            let mut accepted_indices: Vec<usize> = Vec::new();

            for (idx, &v) in vectors.iter().enumerate() {
                if ref_norm > 1e-12 {
                    let cos = cosine_similarity(v, &ref_median);
                    if cos < min_median_cosine {
                        continue;
                    }
                }
                let norm = vec_l2_norm(v);
                let clipped = if norm > max_l2_norm && norm > 0.0 {
                    let scale = max_l2_norm / norm;
                    v.iter().map(|&x| x * scale).collect()
                } else {
                    v.to_vec()
                };
                clipped_vecs.push(clipped);
                accepted_indices.push(idx);
            }

            if clipped_vecs.is_empty() {
                return Err(ByzantineError::NoSurvivingSubmissions);
            }

            let clipped_refs: Vec<&[f64]> = clipped_vecs.iter().map(Vec::as_slice).collect();
            let agg = coordinate_wise_median(&clipped_refs);
            Ok((agg, accepted_indices))
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn floor_nonneg_to_usize(x: f64) -> usize {
    debug_assert!(x.is_finite() && x >= 0.0);
    x.floor() as usize
}

fn mean_of_indices(vectors: &[&[f64]], indices: &[usize]) -> Vec<f64> {
    let dim = vectors[0].len();
    let mut out = vec![0.0_f64; dim];
    for &idx in indices {
        for (o, &x) in out.iter_mut().zip(vectors[idx].iter()) {
            *o += x;
        }
    }
    let denom = f64::from(u32::try_from(indices.len()).unwrap_or(1));
    for o in &mut out {
        *o /= denom;
    }
    out
}

fn coordinate_wise_median(vectors: &[&[f64]]) -> Vec<f64> {
    let n = vectors.len();
    let dim = vectors[0].len();
    let mut out = vec![0.0_f64; dim];
    let mut col = vec![0.0_f64; n];

    for coord in 0..dim {
        for (i, v) in vectors.iter().enumerate() {
            col[i] = v[coord];
        }
        col.sort_by(f64::total_cmp);
        out[coord] = if n % 2 == 1 {
            col[n / 2]
        } else {
            0.5 * (col[n / 2 - 1] + col[n / 2])
        };
    }
    out
}

fn scalar_median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn squared_l2_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Computes Euclidean L2 norm of a slice.
pub fn vec_l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Computes cosine similarity between two equal-length slices.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 {
        if na.sqrt() < 1e-12 && nb.sqrt() < 1e-12 {
            1.0
        } else {
            0.0
        }
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::verifiable_compute::{
        ChallengeGenerator, ChallengeVerifier, CheckpointCoord, CheckpointLeaf,
        CheckpointMerkleTree, DeterministicProfile, ExecutionCommitment, JobKind,
        NumericalTolerance, ProviderSigningKey, RecomputationTrace, VerificationVerdict,
    };
    use ml_dsa::Seed;
    use sha2::{Digest, Sha256};

    const BASE_MODEL_SHA: &str = "zen7-35b-a3b-canonical-sha256";
    const MODULE_NAME: &str = "layers.24.linear_attn.out_proj";

    #[derive(Clone, Copy)]
    enum AttackKind {
        Scaling1000x,
        SignFlipNeg5x,
        NanInfPoisoning,
    }

    fn true_honest_factors() -> (Vec<f32>, Vec<f32>) {
        // rank = 2, k_in = 8, n_out = 6 => factor_a len 16, factor_b len 12.
        let a = vec![
            0.30, -0.45, 0.22, 0.61, -0.18, 0.54, -0.37, 0.41, -0.25, 0.49, -0.52, 0.19, 0.63,
            -0.31, 0.28, -0.44,
        ];
        let b = vec![
            0.40, -0.20, 0.55, 0.15, -0.48, 0.36, -0.33, 0.51, 0.27, -0.60, 0.42, -0.17,
        ];
        (a, b)
    }

    fn make_submission(
        peer_id: &str,
        factor_a: Vec<f32>,
        factor_b: Vec<f32>,
    ) -> AdapterDeltaSubmission {
        let delta =
            LowRankModuleDelta::new(MODULE_NAME, 6, 8, 2, 16.0, factor_a, factor_b).unwrap();
        assert_eq!(
            delta.compressed_delta_target(),
            Some((24, CompressedDeltaTarget::LinearAttnOut))
        );
        let mut modules = BTreeMap::new();
        modules.insert(MODULE_NAME.to_string(), delta);
        AdapterDeltaSubmission {
            peer_id: peer_id.to_string(),
            round_id: 1,
            base_model_sha256: BASE_MODEL_SHA.to_string(),
            modules,
            verification_receipt_digest: Some("receipt-ok".to_string()),
        }
    }

    /// Generates 7 honest peers (true update + tiny deterministic IID-like noise) and
    /// 3 malicious peers performing `attack`.
    fn build_7_honest_3_byzantine_round(
        attack: AttackKind,
    ) -> (Vec<AdapterDeltaSubmission>, Vec<f64>) {
        let (true_a, true_b) = true_honest_factors();
        let mut true_flat: Vec<f64> = true_a.iter().map(|&x| f64::from(x)).collect();
        true_flat.extend(true_b.iter().map(|&x| f64::from(x)));

        let mut subs = Vec::with_capacity(10);
        // 7 honest peers with small symmetric perturbations around true gradient.
        let noise_scales: [f32; 7] = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012];
        for (i, &s) in noise_scales.iter().enumerate() {
            let fa: Vec<f32> = true_a
                .iter()
                .enumerate()
                .map(|(j, &v)| v + s * if (i + j) % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let fb: Vec<f32> = true_b
                .iter()
                .enumerate()
                .map(|(j, &v)| v + s * if (i + j) % 2 == 0 { -1.0 } else { 1.0 })
                .collect();
            subs.push(make_submission(&format!("honest-{i}"), fa, fb));
        }

        // 3 malicious Byzantine peers.
        for m in 0..3 {
            let (ma, mb) = match attack {
                AttackKind::Scaling1000x => (
                    true_a.iter().map(|&v| v * 1000.0).collect(),
                    true_b.iter().map(|&v| v * 1000.0).collect(),
                ),
                AttackKind::SignFlipNeg5x => (
                    true_a.iter().map(|&v| v * -5.0).collect(),
                    true_b.iter().map(|&v| v * -5.0).collect(),
                ),
                AttackKind::NanInfPoisoning => {
                    let mut fa = true_a.clone();
                    let mut fb = true_b.clone();
                    if m == 0 {
                        fa[0] = f32::NAN;
                    } else if m == 1 {
                        fb[2] = f32::INFINITY;
                    } else {
                        fa[5] = f32::NEG_INFINITY;
                    }
                    (fa, fb)
                }
            };
            subs.push(make_submission(&format!("malicious-{m}"), ma, mb));
        }

        (subs, true_flat)
    }

    fn all_rules() -> [AggregationRule; 3] {
        [
            AggregationRule::CoordinateTrimmedMean { trim_fraction: 0.3 },
            AggregationRule::MultiKrum {
                max_byzantine: 3,
                select_m: 5,
            },
            AggregationRule::NormClippedCosineMedian {
                max_l2_norm: 4.0,
                min_median_cosine: 0.2,
            },
        ]
    }

    /// Adversarial test: 7 honest peers + 3 malicious peers performing
    /// (a) 1000x scaling attack, (b) -5x sign-flip attack, and (c) NaN/Inf poisoning.
    /// ALL three rules (`CoordinateTrimmedMean`, `MultiKrum`, `NormClippedCosineMedian`) recover
    /// the true honest update direction (`cosine > 0.99`, small L2 error) and quarantine all 3
    /// malicious peers without quarantining any honest peer.
    #[test]
    fn all_rules_resist_scaling_signflip_and_nan_inf_and_quarantine_attackers() {
        let attacks = [
            ("1000x scaling", AttackKind::Scaling1000x),
            ("-5x sign-flip", AttackKind::SignFlipNeg5x),
            ("NaN/Inf poisoning", AttackKind::NanInfPoisoning),
        ];

        for (attack_name, attack) in attacks {
            let (subs, true_flat) = build_7_honest_3_byzantine_round(attack);
            let true_norm = vec_l2_norm(&true_flat);

            for rule in all_rules() {
                let mut agg = ByzantineAggregator::with_default_quarantine(rule);
                let result = agg.aggregate(&subs).unwrap_or_else(|e| {
                    panic!("aggregation failed for attack={attack_name}, rule={rule:?}: {e}")
                });

                let recovered = result.aggregated_modules[MODULE_NAME].clone();
                let mut rec_flat = Vec::new();
                recovered.write_flat_f64(&mut rec_flat);

                assert!(
                    rec_flat.iter().all(|v| v.is_finite()),
                    "non-finite output for attack={attack_name}, rule={rule:?}"
                );

                let cos = cosine_similarity(&rec_flat, &true_flat);
                let l2_err = squared_l2_distance(&rec_flat, &true_flat).sqrt();
                assert!(
                    cos > 0.99,
                    "attack={attack_name}, rule={rule:?}: cosine {cos:.6} <= 0.99"
                );
                assert!(
                    l2_err < 0.05 * true_norm,
                    "attack={attack_name}, rule={rule:?}: L2 error {l2_err:.6} too large (true_norm={true_norm:.4})"
                );

                // Verify all 3 malicious peers were quarantined and 0 honest peers were quarantined.
                for m in 0..3 {
                    let pid = format!("malicious-{m}");
                    assert!(
                        agg.quarantine.is_quarantined(&pid),
                        "attack={attack_name}, rule={rule:?}: expected {pid} to be quarantined"
                    );
                }
                for h in 0..7 {
                    let pid = format!("honest-{h}");
                    assert!(
                        !agg.quarantine.is_quarantined(&pid),
                        "attack={attack_name}, rule={rule:?}: honest peer {pid} falsely quarantined"
                    );
                }
                assert_eq!(agg.quarantine.quarantined_peers().len(), 3);
            }
        }
    }

    /// Defense-in-depth verification: even when automatic quarantine is deferred (high strike
    /// threshold so scaling and sign-flip outliers reach the rule directly), every mathematical
    /// rule (`CoordinateTrimmedMean`, `MultiKrum`, `NormClippedCosineMedian`) STILL recovers
    /// `cosine > 0.99` and small L2 error!
    #[test]
    fn raw_mathematical_rules_are_byzantine_robust_even_without_pre_quarantine() {
        let passive_policy = QuarantinePolicy {
            max_strikes_before_quarantine: 100,
            norm_explosion_multiplier: 5.0,
            absolute_max_norm: None,
            min_cosine_to_median: 0.0,
            severe_immediate_quarantine: false,
        };

        for attack in [AttackKind::Scaling1000x, AttackKind::SignFlipNeg5x] {
            let (subs, true_flat) = build_7_honest_3_byzantine_round(attack);
            let true_norm = vec_l2_norm(&true_flat);

            for rule in all_rules() {
                let mut agg =
                    ByzantineAggregator::new(rule, PeerQuarantine::new(passive_policy.clone()));
                let result = agg.aggregate(&subs).unwrap();
                let mut rec_flat = Vec::new();
                result.aggregated_modules[MODULE_NAME].write_flat_f64(&mut rec_flat);

                let cos = cosine_similarity(&rec_flat, &true_flat);
                let l2_err = squared_l2_distance(&rec_flat, &true_flat).sqrt();
                assert!(
                    cos > 0.99,
                    "raw rule={rule:?} failed cosine ({cos:.6} <= 0.99)"
                );
                assert!(
                    l2_err < 0.05 * true_norm,
                    "raw rule={rule:?} L2 error {l2_err:.6} too large"
                );
                // Strikes were still recorded even though immediate quarantine was disabled.
                for m in 0..3 {
                    let rec = agg
                        .quarantine
                        .peer_record(&format!("malicious-{m}"))
                        .unwrap();
                    assert!(rec.total_strikes >= 1);
                }
            }
        }
    }

    /// Verifies end-to-end integration: a peer caught cheating by `ChallengeVerifier` receives a
    /// `FraudProof` which automatically quarantines it in `PeerQuarantine`, blocking its subsequent
    /// adapter updates from entering decentralized aggregation.
    #[test]
    fn fraud_proof_quarantines_peer_before_aggregation() {
        let cheater_sk = ProviderSigningKey::from_seed(&Seed::from([0x55; 32]));
        let cheater_pk = cheater_sk.expanded_key().verifying_key();
        let profile = DeterministicProfile::zen7_bf16_default(99);
        let coord = CheckpointCoord {
            layer_idx: 12,
            token_pos: 2,
        };

        let forged_leaf =
            CheckpointLeaf::from_values(coord, &[9.0, -9.0, 4.0, -4.0], 1e-4).unwrap();
        let tree = CheckpointMerkleTree::build(vec![forged_leaf]).unwrap();
        let mut commit = ExecutionCommitment {
            job_id: "train-step-77".to_string(),
            job_kind: JobKind::TrainingStep,
            provider_peer_id: "peer-cheater".to_string(),
            provider_pubkey_hex: String::new(),
            model_sha256: BASE_MODEL_SHA.to_string(),
            tokenizer_sha256: hex::encode(Sha256::digest(b"zen7-tok")),
            input_digest_sha256: hex::encode(Sha256::digest(b"batch-77")),
            output_digest_sha256: hex::encode(Sha256::digest(b"forged-grad")),
            checkpoint_merkle_root: tree.root_hex(),
            checkpoint_count: 1,
            deterministic_profile: profile.clone(),
            flops_claimed: 500_000_000,
            timestamp_unix_secs: 1_765_000_001,
            provider_signature_hex: String::new(),
        };
        commit.sign(&cheater_sk).unwrap();

        let challenge = ChallengeGenerator::generate(&commit, b"beacon-77", &[coord], 1).unwrap();
        let opening = tree.open_by_coord(coord).unwrap();
        let recomp = RecomputationTrace {
            coord,
            recomputed_values: vec![0.1, 0.2, -0.3, 0.4],
            verifier_peer_id: "verifier-01".to_string(),
            verifier_profile: profile,
        };
        let verifier =
            ChallengeVerifier::new("verifier-01", NumericalTolerance::bf16_cross_hardware());
        let verdict = verifier.verify_challenge(
            &commit,
            &cheater_pk,
            &challenge,
            &[opening],
            &[recomp],
            None,
        );
        let fraud = match verdict {
            VerificationVerdict::Fraud(f) => f,
            VerificationVerdict::Verified(_) => panic!("expected FraudProof"),
        };

        let mut agg =
            ByzantineAggregator::with_default_quarantine(AggregationRule::CoordinateTrimmedMean {
                trim_fraction: 0.2,
            });
        assert!(agg.quarantine.record_fraud_proof(&fraud, 1));
        assert!(agg.quarantine.is_quarantined("peer-cheater"));

        let (true_a, true_b) = true_honest_factors();
        let subs = vec![
            make_submission("honest-a", true_a.clone(), true_b.clone()),
            make_submission("honest-b", true_a.clone(), true_b.clone()),
            make_submission("honest-c", true_a.clone(), true_b.clone()),
            make_submission(
                "peer-cheater",
                true_a.iter().map(|&v| -v * 50.0).collect(),
                true_b.iter().map(|&v| -v * 50.0).collect(),
            ),
        ];

        let res = agg.aggregate(&subs).unwrap();
        assert_eq!(res.accepted_peers, vec!["honest-a", "honest-b", "honest-c"]);
        assert!(res
            .rejected_peers
            .iter()
            .any(|(p, r)| p == "peer-cheater" && r.contains("already quarantined")));
    }
}
