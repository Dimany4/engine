//! Reversible native weight editing, adapter composition, and continual learning
//! qualification (`hanzoai/engine#312`, HIP-150).
//!
//! Owns fail-closed admission, deterministic multi-overlay composition, private staging +
//! atomic revision switching, crash recovery without partial weights, bounded session-only
//! adaptation vs separately authorized consolidation, evaluation-stream quarantine, and
//! reproducible multi-arm qualification receipts.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[path = "continual_learning_compose.rs"]
mod compose;

pub use compose::{
    AppliedTensorSnapshot, AtomicRevisionManager, ComposedTensorDelta, CompositionResult,
    ConsolidationAuthorization, FreshProcessVerificationReceipt, JournalEntry, JournalOp,
    OverlayPayload, StagedCandidate,
};

/// Durable weight-edit mechanism supported by native admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightEditKind {
    /// Localized row/index update (e.g., sparse PLE N-gram rows).
    LocalizedRowUpdate,
    /// Constrained weight-space fit with protected covariance/null-space directions.
    ConstrainedFitWithProtectedDirections,
    /// Low-rank weight overlay (`U * V^T`).
    LowRankOverlay,
    /// Compressed quantized residual bundle (INT8/INT4 + sparse outliers).
    CompressedOverlay,
}

/// Supported weight/overlay storage formats for explicit hardware qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormat {
    F32,
    BF16,
    F16,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Nvfp4,
    Int8Delta,
    Int4Delta,
}

/// Hardware execution backend tracked in the qualification matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareBackend {
    Cpu,
    Cuda,
    Metal,
    Rocm,
    Vulkan,
}

/// Explicit qualification status for a `(HardwareBackend, WeightFormat)` pair.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FormatQualificationStatus {
    Qualified { receipt_sha256: String },
    Unqualified { reason: String },
}

/// Hardware & format qualification matrix; unqualified formats are ALWAYS explicit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatQualificationMatrix {
    pub entries: BTreeMap<(HardwareBackend, WeightFormat), FormatQualificationStatus>,
}

impl Default for FormatQualificationMatrix {
    fn default() -> Self {
        let mut entries = BTreeMap::new();
        for backend in [
            HardwareBackend::Cpu,
            HardwareBackend::Cuda,
            HardwareBackend::Metal,
            HardwareBackend::Rocm,
            HardwareBackend::Vulkan,
        ] {
            for fmt in [
                WeightFormat::F32,
                WeightFormat::BF16,
                WeightFormat::F16,
                WeightFormat::Q4K,
                WeightFormat::Q5K,
                WeightFormat::Q6K,
                WeightFormat::Q8_0,
                WeightFormat::Nvfp4,
                WeightFormat::Int8Delta,
                WeightFormat::Int4Delta,
            ] {
                entries.insert(
                    (backend, fmt),
                    FormatQualificationStatus::Unqualified {
                        reason: format!(
                            "format {:?} on backend {:?} has no verified qualification receipt yet",
                            fmt, backend
                        ),
                    },
                );
            }
        }
        Self { entries }
    }
}

impl FormatQualificationMatrix {
    pub fn mark_qualified(
        &mut self,
        backend: HardwareBackend,
        format: WeightFormat,
        receipt_sha256: impl Into<String>,
    ) {
        self.entries.insert(
            (backend, format),
            FormatQualificationStatus::Qualified {
                receipt_sha256: receipt_sha256.into(),
            },
        );
    }

    pub fn is_qualified(&self, backend: HardwareBackend, format: WeightFormat) -> bool {
        matches!(
            self.entries.get(&(backend, format)),
            Some(FormatQualificationStatus::Qualified { .. })
        )
    }

    pub fn check_qualified(
        &self,
        backend: HardwareBackend,
        format: WeightFormat,
    ) -> Result<(), WeightEditError> {
        match self.entries.get(&(backend, format)) {
            Some(FormatQualificationStatus::Qualified { .. }) => Ok(()),
            Some(FormatQualificationStatus::Unqualified { reason }) => {
                Err(WeightEditError::UnsupportedLayout {
                    message: reason.clone(),
                })
            }
            None => Err(WeightEditError::UnsupportedLayout {
                message: format!(
                    "format {:?} on backend {:?} is not listed in qualification matrix",
                    format, backend
                ),
            }),
        }
    }
}

/// Authorized tenant/project/session scope binding a weight edit.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightEditScope {
    pub org_id: String,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Private-by-default isolation: project/session edits must never leak globally.
    #[serde(default = "default_true")]
    pub private_only: bool,
}

fn default_true() -> bool {
    true
}

impl WeightEditScope {
    pub fn project(org_id: impl Into<String>, project_id: impl Into<String>) -> Self {
        Self {
            org_id: org_id.into(),
            project_id: project_id.into(),
            session_id: None,
            private_only: true,
        }
    }

    pub fn session(
        org_id: impl Into<String>,
        project_id: impl Into<String>,
        session_id: impl Into<String>,
    ) -> Self {
        Self {
            org_id: org_id.into(),
            project_id: project_id.into(),
            session_id: Some(session_id.into()),
            private_only: true,
        }
    }

    pub fn is_session_scoped(&self) -> bool {
        self.session_id.is_some()
    }
}

/// Declared tensor entry inside a [`WeightEditManifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeclaredTensorEdit {
    pub tensor_name: String,
    /// Optional explicit row/expert indices modified (empty means dense/whole-tensor overlay).
    #[serde(default)]
    pub indices: Vec<usize>,
    pub shape: Vec<usize>,
    pub format: WeightFormat,
    /// Positive, finite scaling factor applied to this tensor overlay.
    pub scale: f32,
    /// SHA-256 hex digest of the canonical payload bytes for this tensor.
    pub payload_sha256: String,
    /// Resident memory footprint in bytes.
    pub byte_len: u64,
}

/// Immutable parent model identity that every admitted edit MUST match.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelParentIdentity {
    pub base_sha256: String,
    pub tokenizer_sha256: String,
    pub representation_revision: String,
    pub backend: HardwareBackend,
}

/// Complete manifest required to admit any durable or session-only weight edit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightEditManifest {
    pub revision_id: String,
    pub kind: WeightEditKind,
    pub base_sha256: String,
    pub tokenizer_sha256: String,
    pub representation_revision: String,
    /// Exact SHA-256 digest of the parent/prior revision required for deterministic rollback.
    pub rollback_digest: String,
    pub scope: WeightEditScope,
    /// Deterministic composition priority (lower runs first; ties break by revision_seq).
    pub priority: u32,
    /// Optional protected covariance subspace digest for constrained fits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protected_directions_sha256: Option<String>,
    /// Optional hard expiration timestamp (mandatory for session-only adaptations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_unix_ms: Option<u64>,
    pub declared_tensors: Vec<DeclaredTensorEdit>,
}

impl WeightEditManifest {
    /// Content-addressed canonical digest of this manifest and all declared payloads.
    pub fn canonical_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"hanzo.weight_edit_manifest.v1\n");
        h.update(self.revision_id.as_bytes());
        h.update(b"\n");
        h.update(self.base_sha256.as_bytes());
        h.update(b"\n");
        h.update(self.tokenizer_sha256.as_bytes());
        h.update(b"\n");
        h.update(self.representation_revision.as_bytes());
        h.update(b"\n");
        h.update(self.rollback_digest.as_bytes());
        h.update(b"\n");
        h.update(self.scope.org_id.as_bytes());
        h.update(b":");
        h.update(self.scope.project_id.as_bytes());
        if let Some(ref sid) = self.scope.session_id {
            h.update(b":");
            h.update(sid.as_bytes());
        }
        h.update(self.priority.to_le_bytes());
        for t in &self.declared_tensors {
            h.update(t.tensor_name.as_bytes());
            h.update(b":");
            h.update(t.payload_sha256.as_bytes());
            h.update(t.scale.to_bits().to_le_bytes());
            for &dim in &t.shape {
                h.update((dim as u64).to_le_bytes());
            }
            for &idx in &t.indices {
                h.update((idx as u64).to_le_bytes());
            }
        }
        hex::encode(h.finalize())
    }

    pub fn total_bytes(&self) -> u64 {
        self.declared_tensors.iter().map(|t| t.byte_len).sum()
    }
}

/// Policy governing how overlapping tensor overlays compose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompositionConflictPolicy {
    /// Fail closed if two overlays modify the same `(tensor_name, index)` slice.
    RejectOverlap,
    /// Higher-priority (or later sequence) overlay overrides earlier delta on overlap.
    HigherPriorityWins,
    /// Sum overlapping deltas deterministically in `(priority, revision_seq)` order.
    AdditiveCompose,
}

/// Source classification enforcing evaluation-stream quarantine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateStreamSource {
    UserCorrection,
    VerifiedExecution,
    RepositoryFact,
    Evaluation,
}

/// Resource, step, time, and retention bounds for continual learning & session adaptation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinualLearningLimits {
    pub max_session_steps: usize,
    pub max_resident_bytes: u64,
    pub max_update_wall_ms: u64,
    pub max_retained_revisions: usize,
    pub max_session_ttl_ms: u64,
    pub max_scale_abs: u32,
}

impl Default for ContinualLearningLimits {
    fn default() -> Self {
        Self {
            max_session_steps: 16,
            max_resident_bytes: 256 * 1024 * 1024,
            max_update_wall_ms: 30_000,
            max_retained_revisions: 32,
            max_session_ttl_ms: 3_600_000,
            max_scale_abs: 64,
        }
    }
}

/// Typed fail-closed errors for `#312` weight editing, composition, and continual learning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum WeightEditError {
    IncompatibleParent {
        field: String,
        expected: String,
        provided: String,
    },
    MalformedScale {
        tensor: String,
        message: String,
    },
    UnsupportedLayout {
        message: String,
    },
    PayloadHashMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    UnexpectedChangedTensor {
        tensor: String,
    },
    EmptyManifest {
        message: String,
    },
    UnauthorizedScope {
        message: String,
    },
    RollbackDigestMismatch {
        expected: String,
        provided: String,
    },
    CompositionConflict {
        tensor: String,
        existing_rev: String,
        incoming_rev: String,
    },
    UnverifiedCandidate {
        revision_id: String,
        reason: String,
    },
    EvalStreamContamination {
        message: String,
    },
    BudgetExceeded {
        resource: String,
        observed: u64,
        limit: u64,
    },
    ExpiredRevision {
        revision_id: String,
        expires_at_unix_ms: u64,
        now_unix_ms: u64,
    },
    RevokedRevision {
        revision_id: String,
    },
    ConsolidationUnauthorized {
        message: String,
    },
    RevisionNotFound {
        revision_id: String,
    },
}

impl std::fmt::Display for WeightEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WeightEditError {}

/// Compute canonical SHA-256 hex digest of an `f32` tensor payload (little-endian IEEE-754 bits).
pub fn f32_payload_sha256(values: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in values {
        h.update(v.to_bits().to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Fail-closed validation of a [`WeightEditManifest`] and its actual [`OverlayPayload`]s against
/// parent model identity, hardware/format qualification matrix, scope, limits, and declared set.
#[allow(clippy::too_many_arguments)]
pub fn validate_weight_edit_admission(
    manifest: &WeightEditManifest,
    payloads: &[OverlayPayload],
    parent: &ModelParentIdentity,
    expected_rollback_digest: &str,
    allowed_scope: &WeightEditScope,
    matrix: &FormatQualificationMatrix,
    limits: &ContinualLearningLimits,
    stream_source: UpdateStreamSource,
    now_unix_ms: u64,
) -> Result<(), WeightEditError> {
    if stream_source == UpdateStreamSource::Evaluation {
        return Err(WeightEditError::EvalStreamContamination {
            message: "evaluation answers must never enter the weight-update stream".to_string(),
        });
    }
    if manifest.declared_tensors.is_empty() {
        return Err(WeightEditError::EmptyManifest {
            message: "weight edit manifest must declare at least one tensor".to_string(),
        });
    }
    if !is_valid_sha256_hex(&manifest.base_sha256) || manifest.base_sha256 != parent.base_sha256 {
        return Err(WeightEditError::IncompatibleParent {
            field: "base_sha256".to_string(),
            expected: parent.base_sha256.clone(),
            provided: manifest.base_sha256.clone(),
        });
    }
    if !is_valid_sha256_hex(&manifest.tokenizer_sha256)
        || manifest.tokenizer_sha256 != parent.tokenizer_sha256
    {
        return Err(WeightEditError::IncompatibleParent {
            field: "tokenizer_sha256".to_string(),
            expected: parent.tokenizer_sha256.clone(),
            provided: manifest.tokenizer_sha256.clone(),
        });
    }
    if manifest.representation_revision != parent.representation_revision {
        return Err(WeightEditError::IncompatibleParent {
            field: "representation_revision".to_string(),
            expected: parent.representation_revision.clone(),
            provided: manifest.representation_revision.clone(),
        });
    }
    if manifest.rollback_digest != expected_rollback_digest {
        return Err(WeightEditError::RollbackDigestMismatch {
            expected: expected_rollback_digest.to_string(),
            provided: manifest.rollback_digest.clone(),
        });
    }
    if manifest.scope.org_id != allowed_scope.org_id
        || manifest.scope.project_id != allowed_scope.project_id
        || !manifest.scope.private_only
    {
        return Err(WeightEditError::UnauthorizedScope {
            message: format!(
                "manifest scope ({}/{}, private={}) violates allowed scope ({}/{})",
                manifest.scope.org_id,
                manifest.scope.project_id,
                manifest.scope.private_only,
                allowed_scope.org_id,
                allowed_scope.project_id
            ),
        });
    }
    if manifest.scope.is_session_scoped() {
        let Some(exp) = manifest.expires_at_unix_ms else {
            return Err(WeightEditError::BudgetExceeded {
                resource: "session_ttl_ms".to_string(),
                observed: u64::MAX,
                limit: limits.max_session_ttl_ms,
            });
        };
        if now_unix_ms >= exp {
            return Err(WeightEditError::ExpiredRevision {
                revision_id: manifest.revision_id.clone(),
                expires_at_unix_ms: exp,
                now_unix_ms,
            });
        }
        let ttl = exp.saturating_sub(now_unix_ms);
        if ttl > limits.max_session_ttl_ms {
            return Err(WeightEditError::BudgetExceeded {
                resource: "session_ttl_ms".to_string(),
                observed: ttl,
                limit: limits.max_session_ttl_ms,
            });
        }
    }
    if manifest.kind == WeightEditKind::ConstrainedFitWithProtectedDirections
        && !manifest
            .protected_directions_sha256
            .as_deref()
            .is_some_and(is_valid_sha256_hex)
    {
        return Err(WeightEditError::IncompatibleParent {
            field: "protected_directions_sha256".to_string(),
            expected: "64-hex SHA-256 of protected covariance basis".to_string(),
            provided: manifest
                .protected_directions_sha256
                .clone()
                .unwrap_or_default(),
        });
    }
    if manifest.total_bytes() > limits.max_resident_bytes {
        return Err(WeightEditError::BudgetExceeded {
            resource: "resident_bytes".to_string(),
            observed: manifest.total_bytes(),
            limit: limits.max_resident_bytes,
        });
    }

    let mut declared_names: BTreeSet<&str> = BTreeSet::new();
    let payload_by_name: BTreeMap<&str, &OverlayPayload> = payloads
        .iter()
        .map(|p| (p.tensor_name.as_str(), p))
        .collect();

    for decl in &manifest.declared_tensors {
        if !decl.scale.is_finite()
            || decl.scale <= 0.0
            || decl.scale.abs() > limits.max_scale_abs as f32
        {
            return Err(WeightEditError::MalformedScale {
                tensor: decl.tensor_name.clone(),
                message: format!(
                    "scale {} must be finite and in (0, {}]",
                    decl.scale, limits.max_scale_abs
                ),
            });
        }
        matrix.check_qualified(parent.backend, decl.format)?;
        declared_names.insert(decl.tensor_name.as_str());

        let Some(payload) = payload_by_name.get(decl.tensor_name.as_str()) else {
            return Err(WeightEditError::PayloadHashMismatch {
                tensor: decl.tensor_name.clone(),
                expected: decl.payload_sha256.clone(),
                actual: "<missing>".to_string(),
            });
        };
        if payload.shape != decl.shape {
            return Err(WeightEditError::ShapeMismatch {
                tensor: decl.tensor_name.clone(),
                expected: decl.shape.clone(),
                actual: payload.shape.clone(),
            });
        }
        if payload.values.iter().any(|v| !v.is_finite()) {
            return Err(WeightEditError::MalformedScale {
                tensor: decl.tensor_name.clone(),
                message: "payload contains NaN or Inf".to_string(),
            });
        }
        let actual_sha = f32_payload_sha256(&payload.values);
        if actual_sha != decl.payload_sha256 {
            return Err(WeightEditError::PayloadHashMismatch {
                tensor: decl.tensor_name.clone(),
                expected: decl.payload_sha256.clone(),
                actual: actual_sha,
            });
        }
    }

    // Fail closed on any unexpected changed tensor outside the declared manifest set!
    for payload in payloads {
        if !declared_names.contains(payload.tensor_name.as_str()) {
            return Err(WeightEditError::UnexpectedChangedTensor {
                tensor: payload.tensor_name.clone(),
            });
        }
    }

    Ok(())
}

/// Evaluation arm in `#312`'s matched-budget multi-arm continual-learning comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationArm {
    Base,
    Retrieval,
    DirectWrite,
    LocalizedFit,
    BoundedOptimization,
}

/// Reproducible measured metrics for one arm under matched data and resource budgets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmComparisonRecord {
    pub arm: QualificationArm,
    pub exact_recall_pct: f64,
    pub paraphrase_recall_pct: f64,
    pub protected_capability_pct: f64,
    pub cumulative_forgetting_pp: f64,
    pub interference_rate_pct: f64,
    pub cross_project_leak_count: usize,
    pub resident_bytes: u64,
    pub update_latency_ms: f64,
    pub rollback_max_abs_diff: f64,
    pub unexpected_changed_tensors: usize,
}

/// Complete `#312` reproducible continual-learning & reversible-editing qualification receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinualLearningQualificationReport {
    pub schema: String,
    pub model_identity: ModelParentIdentity,
    pub format_matrix: FormatQualificationMatrix,
    pub arms: Vec<ArmComparisonRecord>,
    pub all_invariants_passed: bool,
}

impl ContinualLearningQualificationReport {
    /// Strict check: zero cross-project leaks, zero unexpected tensor mutations, exact rollback.
    pub fn evaluate_invariants(arms: &[ArmComparisonRecord]) -> bool {
        !arms.is_empty()
            && arms.iter().all(|a| {
                a.cross_project_leak_count == 0
                    && a.unexpected_changed_tensors == 0
                    && a.rollback_max_abs_diff == 0.0
            })
    }
}

#[cfg(test)]
#[path = "continual_learning_tests.rs"]
mod tests;
