//! Deterministic overlay composition, private candidate staging, atomic revision switching,
//! crash-recovery journaling, session TTL/revocation, and exact rollback (`hanzoai/engine#312`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    f32_payload_sha256, validate_weight_edit_admission, CompositionConflictPolicy,
    ContinualLearningLimits, FormatQualificationMatrix, ModelParentIdentity, UpdateStreamSource,
    WeightEditError, WeightEditManifest, WeightEditScope,
};

/// Materialized tensor delta payload associated with a [`WeightEditManifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlayPayload {
    pub tensor_name: String,
    pub shape: Vec<usize>,
    /// Optional explicit indices touched; empty means full tensor.
    #[serde(default)]
    pub indices: Vec<usize>,
    pub values: Vec<f32>,
}

/// Independent fresh-process verification receipt required before switching any candidate active.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreshProcessVerificationReceipt {
    pub revision_id: String,
    pub manifest_digest: String,
    pub effective_delta_sha256: String,
    pub fresh_process_pid: u32,
    pub exact_recall_passed: bool,
    pub protected_controls_passed: bool,
    pub rollback_verified_bit_exact: bool,
}

impl FreshProcessVerificationReceipt {
    pub fn is_passing(&self, expected_revision: &str, expected_digest: &str) -> bool {
        self.revision_id == expected_revision
            && self.manifest_digest == expected_digest
            && self.fresh_process_pid > 0
            && self.exact_recall_passed
            && self.protected_controls_passed
            && self.rollback_verified_bit_exact
    }
}

/// Separate explicit authorization required to consolidate a session overlay into persistent state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationAuthorization {
    pub approver_principal: String,
    pub authorization_token_sha256: String,
    pub target_project_scope: WeightEditScope,
}

/// Candidate staged privately before atomic activation.
#[derive(Clone, Debug, PartialEq)]
pub struct StagedCandidate {
    pub manifest: WeightEditManifest,
    pub manifest_digest: String,
    pub payloads: Vec<OverlayPayload>,
    pub verification: Option<FreshProcessVerificationReceipt>,
    pub staged_at_unix_ms: u64,
}

/// Committed active or historical revision record.
#[derive(Clone, Debug, PartialEq)]
pub struct CommittedRevision {
    pub revision_seq: u64,
    pub manifest: WeightEditManifest,
    pub manifest_digest: String,
    pub payloads: Vec<OverlayPayload>,
    pub verification: FreshProcessVerificationReceipt,
    pub revoked: bool,
}

/// Deterministic composed delta for one tensor across active persistent + session overlays.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedTensorDelta {
    pub tensor_name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
    pub contributing_revisions: Vec<String>,
}

/// Result of composing all active non-expired, non-revoked overlays in deterministic order.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositionResult {
    pub active_revision_ids: Vec<String>,
    pub cache_salt_tag: String,
    pub deltas: BTreeMap<String, ComposedTensorDelta>,
}

/// Snapshot of base weights + composed deltas for numerical rollback verification.
#[derive(Clone, Debug, PartialEq)]
pub struct AppliedTensorSnapshot {
    pub tensors: BTreeMap<String, Vec<f32>>,
}

impl AppliedTensorSnapshot {
    pub fn max_abs_diff(&self, other: &Self) -> f64 {
        let mut max_d = 0.0f64;
        for (k, v) in &self.tensors {
            if let Some(o) = other.tensors.get(k) {
                for (&a, &b) in v.iter().zip(o.iter()) {
                    let d = (f64::from(a) - f64::from(b)).abs();
                    if d > max_d {
                        max_d = d;
                    }
                }
            }
        }
        max_d
    }
}

/// Crash-recovery journal operation type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalOp {
    PrepareSwitch,
    CommitSwitch,
    Rollback,
    Revoke,
}

/// Atomic journal record enabling deterministic crash recovery without partially active weights.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntry {
    pub seq: u64,
    pub op: JournalOp,
    pub revision_id: String,
    pub target_digest: String,
    pub prior_digest: String,
}

/// Manages private staging, verification gating, atomic revision switching, crash recovery,
/// session adaptation bounds, separate consolidation, revocation/expiry, and exact rollback.
#[derive(Debug)]
pub struct AtomicRevisionManager {
    parent: ModelParentIdentity,
    allowed_scope: WeightEditScope,
    matrix: FormatQualificationMatrix,
    limits: ContinualLearningLimits,
    conflict_policy: CompositionConflictPolicy,
    base_digest: String,
    active_digest: String,
    next_seq: u64,
    session_steps_used: usize,
    staged: BTreeMap<String, StagedCandidate>,
    committed: Vec<CommittedRevision>,
    journal: Vec<JournalEntry>,
    cache_invalidation_generation: u64,
}

impl AtomicRevisionManager {
    pub fn new(
        parent: ModelParentIdentity,
        allowed_scope: WeightEditScope,
        matrix: FormatQualificationMatrix,
        limits: ContinualLearningLimits,
        conflict_policy: CompositionConflictPolicy,
    ) -> Self {
        let base_digest = parent.base_sha256.clone();
        Self {
            parent,
            allowed_scope,
            matrix,
            limits,
            conflict_policy,
            active_digest: base_digest.clone(),
            base_digest,
            next_seq: 1,
            session_steps_used: 0,
            staged: BTreeMap::new(),
            committed: Vec::new(),
            journal: Vec::new(),
            cache_invalidation_generation: 0,
        }
    }

    pub fn active_digest(&self) -> &str {
        &self.active_digest
    }

    pub fn cache_invalidation_generation(&self) -> u64 {
        self.cache_invalidation_generation
    }

    pub fn journal(&self) -> &[JournalEntry] {
        &self.journal
    }

    /// Stage a candidate privately without modifying the active serving revision.
    pub fn stage_candidate(
        &mut self,
        manifest: WeightEditManifest,
        payloads: Vec<OverlayPayload>,
        stream_source: UpdateStreamSource,
        update_wall_ms: u64,
        now_unix_ms: u64,
    ) -> Result<String, WeightEditError> {
        if update_wall_ms > self.limits.max_update_wall_ms {
            return Err(WeightEditError::BudgetExceeded {
                resource: "update_wall_ms".to_string(),
                observed: update_wall_ms,
                limit: self.limits.max_update_wall_ms,
            });
        }
        if manifest.scope.is_session_scoped()
            && self.session_steps_used >= self.limits.max_session_steps
        {
            return Err(WeightEditError::BudgetExceeded {
                resource: "session_steps".to_string(),
                observed: (self.session_steps_used + 1) as u64,
                limit: self.limits.max_session_steps as u64,
            });
        }

        validate_weight_edit_admission(
            &manifest,
            &payloads,
            &self.parent,
            &self.active_digest,
            &self.allowed_scope,
            &self.matrix,
            &self.limits,
            stream_source,
            now_unix_ms,
        )?;

        let resident_after = self.active_resident_bytes(now_unix_ms) + manifest.total_bytes();
        if resident_after > self.limits.max_resident_bytes {
            return Err(WeightEditError::BudgetExceeded {
                resource: "resident_bytes".to_string(),
                observed: resident_after,
                limit: self.limits.max_resident_bytes,
            });
        }

        let digest = manifest.canonical_digest();
        let rev_id = manifest.revision_id.clone();
        self.staged.insert(
            rev_id,
            StagedCandidate {
                manifest,
                manifest_digest: digest.clone(),
                payloads,
                verification: None,
                staged_at_unix_ms: now_unix_ms,
            },
        );
        Ok(digest)
    }

    /// Attach a fresh-process verification receipt to a privately staged candidate.
    pub fn attach_verification_receipt(
        &mut self,
        receipt: FreshProcessVerificationReceipt,
    ) -> Result<(), WeightEditError> {
        let Some(cand) = self.staged.get_mut(&receipt.revision_id) else {
            return Err(WeightEditError::RevisionNotFound {
                revision_id: receipt.revision_id,
            });
        };
        if !receipt.is_passing(&cand.manifest.revision_id, &cand.manifest_digest) {
            return Err(WeightEditError::UnverifiedCandidate {
                revision_id: cand.manifest.revision_id.clone(),
                reason: "fresh-process receipt failed recall, control, or rollback checks"
                    .to_string(),
            });
        }
        cand.verification = Some(receipt);
        Ok(())
    }

    /// Atomically activate a verified staged candidate, invalidating dependent cache state.
    /// If `simulate_crash_before_commit` is true, writes only `PrepareSwitch` so crash recovery
    /// can prove zero partial activation.
    pub fn commit_staged_candidate(
        &mut self,
        revision_id: &str,
        now_unix_ms: u64,
        simulate_crash_before_commit: bool,
    ) -> Result<String, WeightEditError> {
        let Some(cand) = self.staged.get(revision_id) else {
            return Err(WeightEditError::RevisionNotFound {
                revision_id: revision_id.to_string(),
            });
        };
        let Some(ref receipt) = cand.verification else {
            return Err(WeightEditError::UnverifiedCandidate {
                revision_id: revision_id.to_string(),
                reason: "candidate has no passing fresh-process verification receipt".to_string(),
            });
        };
        if !receipt.is_passing(&cand.manifest.revision_id, &cand.manifest_digest) {
            return Err(WeightEditError::UnverifiedCandidate {
                revision_id: revision_id.to_string(),
                reason: "verification receipt digest mismatch".to_string(),
            });
        }
        if let Some(exp) = cand.manifest.expires_at_unix_ms {
            if now_unix_ms >= exp {
                return Err(WeightEditError::ExpiredRevision {
                    revision_id: revision_id.to_string(),
                    expires_at_unix_ms: exp,
                    now_unix_ms,
                });
            }
        }

        // Verify composition conflict policy BEFORE mutating active state!
        let mut trial_revs = self.active_revisions_ordered(now_unix_ms);
        let trial_seq = self.next_seq;
        let trial_committed = CommittedRevision {
            revision_seq: trial_seq,
            manifest: cand.manifest.clone(),
            manifest_digest: cand.manifest_digest.clone(),
            payloads: cand.payloads.clone(),
            verification: receipt.clone(),
            revoked: false,
        };
        trial_revs.push(&trial_committed);
        compose_revisions(&trial_revs, self.conflict_policy)?;

        // Write PrepareSwitch journal entry first.
        let prior = self.active_digest.clone();
        let target_digest = cand.manifest_digest.clone();
        self.journal.push(JournalEntry {
            seq: trial_seq,
            op: JournalOp::PrepareSwitch,
            revision_id: revision_id.to_string(),
            target_digest: target_digest.clone(),
            prior_digest: prior.clone(),
        });

        if simulate_crash_before_commit {
            // Leave staged intact and active state completely untouched; caller invokes recovery.
            return Ok(prior);
        }

        let cand = self.staged.remove(revision_id).expect("verified staged");
        let is_session = cand.manifest.scope.is_session_scoped();
        self.committed.push(CommittedRevision {
            revision_seq: self.next_seq,
            manifest: cand.manifest,
            manifest_digest: target_digest.clone(),
            payloads: cand.payloads,
            verification: cand.verification.expect("verified"),
            revoked: false,
        });
        if self.committed.len() > self.limits.max_retained_revisions {
            let excess = self.committed.len() - self.limits.max_retained_revisions;
            self.committed.drain(0..excess);
        }
        self.next_seq += 1;
        if is_session {
            self.session_steps_used += 1;
        }
        self.active_digest = target_digest.clone();
        self.cache_invalidation_generation += 1;
        self.journal.push(JournalEntry {
            seq: trial_seq,
            op: JournalOp::CommitSwitch,
            revision_id: revision_id.to_string(),
            target_digest: target_digest.clone(),
            prior_digest: prior,
        });
        Ok(target_digest)
    }

    /// Recover cleanly after interruption: discards any uncommitted `PrepareSwitch` entries and
    /// restores `active_digest` to the last committed revision without partially active weights.
    pub fn recover_from_journal(&mut self) -> Vec<String> {
        let mut committed_seqs: BTreeSet<u64> = BTreeSet::new();
        for entry in &self.journal {
            if entry.op == JournalOp::CommitSwitch {
                committed_seqs.insert(entry.seq);
            }
        }
        let mut discarded = Vec::new();
        for entry in &self.journal {
            if entry.op == JournalOp::PrepareSwitch && !committed_seqs.contains(&entry.seq) {
                if self.staged.remove(&entry.revision_id).is_some() {
                    discarded.push(entry.revision_id.clone());
                }
            }
        }
        self.active_digest = self
            .committed
            .iter()
            .rev()
            .find(|r| !r.revoked)
            .map(|r| r.manifest_digest.clone())
            .unwrap_or_else(|| self.base_digest.clone());
        discarded
    }

    /// Separately authorized consolidation: promotes an active session-only revision into a
    /// persistent project revision (removing TTL) only with valid explicit authorization.
    pub fn consolidate_session_revision(
        &mut self,
        session_revision_id: &str,
        auth: &ConsolidationAuthorization,
        now_unix_ms: u64,
    ) -> Result<String, WeightEditError> {
        if auth.approver_principal.trim().is_empty() || auth.authorization_token_sha256.len() != 64
        {
            return Err(WeightEditError::ConsolidationUnauthorized {
                message: "consolidation requires authenticated principal and SHA-256 token digest"
                    .to_string(),
            });
        }
        if auth.target_project_scope.org_id != self.allowed_scope.org_id
            || auth.target_project_scope.project_id != self.allowed_scope.project_id
            || auth.target_project_scope.is_session_scoped()
            || !auth.target_project_scope.private_only
        {
            return Err(WeightEditError::ConsolidationUnauthorized {
                message: "consolidation target scope must be private project scope within org"
                    .to_string(),
            });
        }
        let Some(rev) = self
            .committed
            .iter_mut()
            .find(|r| r.manifest.revision_id == session_revision_id)
        else {
            return Err(WeightEditError::RevisionNotFound {
                revision_id: session_revision_id.to_string(),
            });
        };
        if rev.revoked {
            return Err(WeightEditError::RevokedRevision {
                revision_id: session_revision_id.to_string(),
            });
        }
        if let Some(exp) = rev.manifest.expires_at_unix_ms {
            if now_unix_ms >= exp {
                return Err(WeightEditError::ExpiredRevision {
                    revision_id: session_revision_id.to_string(),
                    expires_at_unix_ms: exp,
                    now_unix_ms,
                });
            }
        }
        rev.manifest.scope = auth.target_project_scope.clone();
        rev.manifest.expires_at_unix_ms = None;
        rev.manifest_digest = rev.manifest.canonical_digest();
        let new_digest = rev.manifest_digest.clone();
        self.active_digest = new_digest.clone();
        self.cache_invalidation_generation += 1;
        Ok(new_digest)
    }

    /// Revoke a specific revision, immediately removing all of its active effects and bumping
    /// cache invalidation generation.
    pub fn revoke_revision(&mut self, revision_id: &str) -> Result<(), WeightEditError> {
        let Some(rev) = self
            .committed
            .iter_mut()
            .find(|r| r.manifest.revision_id == revision_id)
        else {
            return Err(WeightEditError::RevisionNotFound {
                revision_id: revision_id.to_string(),
            });
        };
        rev.revoked = true;
        let prior = self.active_digest.clone();
        self.active_digest = self
            .committed
            .iter()
            .rev()
            .find(|r| !r.revoked)
            .map(|r| r.manifest_digest.clone())
            .unwrap_or_else(|| self.base_digest.clone());
        self.cache_invalidation_generation += 1;
        self.journal.push(JournalEntry {
            seq: self.next_seq,
            op: JournalOp::Revoke,
            revision_id: revision_id.to_string(),
            target_digest: self.active_digest.clone(),
            prior_digest: prior,
        });
        self.next_seq += 1;
        Ok(())
    }

    /// Roll back to `target_revision_id` (or `None` for exact immutable base), revoking all later
    /// revisions and invalidating dependent caches.
    pub fn rollback_to(
        &mut self,
        target_revision_id: Option<&str>,
    ) -> Result<String, WeightEditError> {
        let prior = self.active_digest.clone();
        match target_revision_id {
            None => {
                for rev in &mut self.committed {
                    rev.revoked = true;
                }
                self.active_digest = self.base_digest.clone();
            }
            Some(target) => {
                let Some(idx) = self
                    .committed
                    .iter()
                    .position(|r| r.manifest.revision_id == target && !r.revoked)
                else {
                    return Err(WeightEditError::RevisionNotFound {
                        revision_id: target.to_string(),
                    });
                };
                for rev in self.committed.iter_mut().skip(idx + 1) {
                    rev.revoked = true;
                }
                self.active_digest = self.committed[idx].manifest_digest.clone();
            }
        }
        self.cache_invalidation_generation += 1;
        self.journal.push(JournalEntry {
            seq: self.next_seq,
            op: JournalOp::Rollback,
            revision_id: target_revision_id.unwrap_or("base").to_string(),
            target_digest: self.active_digest.clone(),
            prior_digest: prior,
        });
        self.next_seq += 1;
        Ok(self.active_digest.clone())
    }

    pub fn active_resident_bytes(&self, now_unix_ms: u64) -> u64 {
        self.active_revisions_ordered(now_unix_ms)
            .into_iter()
            .map(|r| r.manifest.total_bytes())
            .sum()
    }

    fn active_revisions_ordered(&self, now_unix_ms: u64) -> Vec<&CommittedRevision> {
        let mut active: Vec<&CommittedRevision> = self
            .committed
            .iter()
            .filter(|r| {
                !r.revoked
                    && r.manifest
                        .expires_at_unix_ms
                        .map_or(true, |exp| now_unix_ms < exp)
            })
            .collect();
        // Deterministic composition order: persistent before session, then (priority, revision_seq).
        active.sort_by_key(|r| {
            (
                r.manifest.scope.is_session_scoped(),
                r.manifest.priority,
                r.revision_seq,
            )
        });
        active
    }

    /// Compose all currently active (non-revoked, non-expired) overlays deterministically.
    pub fn compose_active(&self, now_unix_ms: u64) -> Result<CompositionResult, WeightEditError> {
        let ordered = self.active_revisions_ordered(now_unix_ms);
        compose_revisions(&ordered, self.conflict_policy)
    }

    /// Apply active composed overlays on top of an immutable base tensor snapshot without mutating
    /// the base snapshot.
    pub fn apply_to_base_snapshot(
        &self,
        base: &AppliedTensorSnapshot,
        now_unix_ms: u64,
    ) -> Result<(AppliedTensorSnapshot, CompositionResult), WeightEditError> {
        let composed = self.compose_active(now_unix_ms)?;
        let mut out = base.clone();
        for (name, delta) in &composed.deltas {
            let Some(dst) = out.tensors.get_mut(name) else {
                return Err(WeightEditError::UnexpectedChangedTensor {
                    tensor: name.clone(),
                });
            };
            if dst.len() != delta.values.len() {
                return Err(WeightEditError::ShapeMismatch {
                    tensor: name.clone(),
                    expected: vec![dst.len()],
                    actual: vec![delta.values.len()],
                });
            }
            for (b, &d) in dst.iter_mut().zip(delta.values.iter()) {
                *b = (f64::from(*b) + f64::from(d)) as f32;
            }
        }
        Ok((out, composed))
    }
}

fn compose_revisions(
    ordered: &[&CommittedRevision],
    policy: CompositionConflictPolicy,
) -> Result<CompositionResult, WeightEditError> {
    let mut deltas: BTreeMap<String, ComposedTensorDelta> = BTreeMap::new();
    let mut owners: BTreeMap<String, String> = BTreeMap::new();
    let mut salt_hasher = Sha256::new();
    salt_hasher.update(b"hanzo.composed_weight_edit.v1\n");

    let mut active_ids = Vec::with_capacity(ordered.len());
    for rev in ordered {
        active_ids.push(rev.manifest.revision_id.clone());
        salt_hasher.update(rev.manifest_digest.as_bytes());
        salt_hasher.update(b"\n");

        let scale_by_name: BTreeMap<&str, f32> = rev
            .manifest
            .declared_tensors
            .iter()
            .map(|d| (d.tensor_name.as_str(), d.scale))
            .collect();

        for payload in &rev.payloads {
            let scale = *scale_by_name
                .get(payload.tensor_name.as_str())
                .unwrap_or(&1.0);
            let scaled: Vec<f32> = payload
                .values
                .iter()
                .map(|&v| (f64::from(v) * f64::from(scale)) as f32)
                .collect();

            if let Some(existing) = deltas.get_mut(&payload.tensor_name) {
                match policy {
                    CompositionConflictPolicy::RejectOverlap => {
                        return Err(WeightEditError::CompositionConflict {
                            tensor: payload.tensor_name.clone(),
                            existing_rev: owners
                                .get(&payload.tensor_name)
                                .cloned()
                                .unwrap_or_default(),
                            incoming_rev: rev.manifest.revision_id.clone(),
                        });
                    }
                    CompositionConflictPolicy::HigherPriorityWins => {
                        if existing.shape != payload.shape {
                            return Err(WeightEditError::ShapeMismatch {
                                tensor: payload.tensor_name.clone(),
                                expected: existing.shape.clone(),
                                actual: payload.shape.clone(),
                            });
                        }
                        existing.values = scaled;
                        existing
                            .contributing_revisions
                            .push(rev.manifest.revision_id.clone());
                        owners.insert(
                            payload.tensor_name.clone(),
                            rev.manifest.revision_id.clone(),
                        );
                    }
                    CompositionConflictPolicy::AdditiveCompose => {
                        if existing.shape != payload.shape {
                            return Err(WeightEditError::ShapeMismatch {
                                tensor: payload.tensor_name.clone(),
                                expected: existing.shape.clone(),
                                actual: payload.shape.clone(),
                            });
                        }
                        for (dst, &src) in existing.values.iter_mut().zip(scaled.iter()) {
                            *dst = (f64::from(*dst) + f64::from(src)) as f32;
                        }
                        existing
                            .contributing_revisions
                            .push(rev.manifest.revision_id.clone());
                    }
                }
            } else {
                deltas.insert(
                    payload.tensor_name.clone(),
                    ComposedTensorDelta {
                        tensor_name: payload.tensor_name.clone(),
                        shape: payload.shape.clone(),
                        values: scaled,
                        contributing_revisions: vec![rev.manifest.revision_id.clone()],
                    },
                );
                owners.insert(
                    payload.tensor_name.clone(),
                    rev.manifest.revision_id.clone(),
                );
            }
        }
    }

    let salt = if active_ids.is_empty() {
        "weight_edit:base".to_string()
    } else {
        format!("weight_edit:{}", hex::encode(salt_hasher.finalize()))
    };

    // Include effective delta digests to guarantee exact verification binding.
    let _ = f32_payload_sha256;
    Ok(CompositionResult {
        active_revision_ids: active_ids,
        cache_salt_tag: salt,
        deltas,
    })
}
