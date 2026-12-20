//! Request-scoped activation and latent editing (`hanzoai/engine#311`).
//!
//! Provides typed activation intervention targets, fail-closed validation against model
//! capabilities and coordinate revisions, zero-overhead fast path when disabled, strict
//! per-row isolation inside mixed continuous batches, and per-request applied-effect receipts.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use hanzo_ml::Device;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[path = "latent_edit_apply.rs"]
mod apply;

pub use apply::{apply_latent_edit_to_hidden, has_active_edit};

/// Maximum number of targets permitted in a single request-scoped latent edit plan.
pub const MAX_TARGETS_PER_PLAN: usize = 64;

/// Default maximum L2 delta norm permitted per edit step when no tighter limit is supplied.
pub const DEFAULT_MAX_DELTA_L2_NORM: f32 = 1024.0;

/// Supported intervention stage within a native transformer forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq))]
pub enum LatentEditStage {
    /// Residual stream entering transformer block `layer`.
    PreLayerInput,
    /// Residual stream leaving transformer block `layer`.
    PostLayerResidual,
    /// Post-head normalized hidden representation immediately before the LM head.
    FinalNorm,
}

impl LatentEditStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreLayerInput => "pre_layer_input",
            Self::PostLayerResidual => "post_layer_residual",
            Self::FinalNorm => "final_norm",
        }
    }

    pub fn requires_layer_index(self) -> bool {
        matches!(self, Self::PreLayerInput | Self::PostLayerResidual)
    }
}

/// Token positions within a sequence that a latent intervention modifies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LatentTokenPositions {
    /// Apply to every token position in the current forward chunk.
    All,
    /// Apply only to the last token position in the current forward chunk.
    Last,
    /// Apply only to explicit 0-based absolute sequence token indices.
    Indices { indices: Vec<usize> },
    /// Apply to absolute sequence token positions in half-open `[start, end)`.
    Range { start: usize, end: usize },
}

/// Typed activation editing operation applied to hidden dimension `D`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LatentEditOp {
    /// Additive steering vector: `h' = h + scale * vector`.
    AddVector {
        vector: Vec<f32>,
        #[serde(default = "default_one")]
        scale: f32,
    },
    /// Elementwise affine modulation: `h' = h * scale + shift`.
    ScaleShift { scale: Vec<f32>, shift: Vec<f32> },
    /// Orthogonal projection removal along `direction`:
    /// `h' = h - strength * (<h, u> / ||u||^2) * u`.
    ProjectOutDirection {
        direction: Vec<f32>,
        #[serde(default = "default_one")]
        strength: f32,
    },
    /// Per-token L2 norm clamp: if `||h||_2 > max_norm`, rescale to `max_norm`.
    ClampNorm { max_norm: f32 },
}

fn default_one() -> f32 {
    1.0
}

impl LatentEditOp {
    pub fn op_name(&self) -> &'static str {
        match self {
            Self::AddVector { .. } => "add_vector",
            Self::ScaleShift { .. } => "scale_shift",
            Self::ProjectOutDirection { .. } => "project_out_direction",
            Self::ClampNorm { .. } => "clamp_norm",
        }
    }

    /// True when the operation is mathematically guaranteed to leave every finite vector identical.
    pub fn is_identity(&self) -> bool {
        match self {
            Self::AddVector { vector, scale } => *scale == 0.0 || vector.iter().all(|&v| v == 0.0),
            Self::ScaleShift { scale, shift } => {
                scale.iter().all(|&s| s == 1.0) && shift.iter().all(|&b| b == 0.0)
            }
            Self::ProjectOutDirection {
                direction,
                strength,
            } => *strength == 0.0 || direction.iter().all(|&v| v == 0.0),
            Self::ClampNorm { .. } => false,
        }
    }
}

/// One typed target inside a request-scoped latent edit specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentEditTargetSpec {
    pub stage: LatentEditStage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<usize>,
    pub positions: LatentTokenPositions,
    pub op: LatentEditOp,
    /// Optional hard upper bound on per-step delta L2 norm (fail-closed if exceeded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_delta_l2_norm: Option<f32>,
}

/// Wire-level request-scoped activation/latent edit specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentEditSpec {
    /// Optional caller-assigned identifier echoed into receipts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_id: Option<String>,
    /// Required model coordinate revision; stale revisions fail closed.
    pub coordinate_revision: String,
    /// Optional hard expiration timestamp in Unix milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_unix_ms: Option<u64>,
    /// Optional total delta L2 norm budget across the entire request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_delta_l2_norm: Option<f32>,
    pub targets: Vec<LatentEditTargetSpec>,
}

/// Model and backend capability advertisement for native latent editing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentEditCapabilities {
    pub supported: bool,
    pub backend: String,
    pub backend_qualified: bool,
    pub architecture: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub coordinate_revision: String,
    pub supported_stages: Vec<LatentEditStage>,
    pub supported_ops: Vec<String>,
    pub max_targets_per_request: usize,
    pub max_delta_l2_norm: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported_reason: Option<String>,
}

impl LatentEditCapabilities {
    pub fn unsupported(
        architecture: impl Into<String>,
        backend: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            supported: false,
            backend: backend.into(),
            backend_qualified: false,
            architecture: architecture.into(),
            num_hidden_layers: 0,
            hidden_size: 0,
            coordinate_revision: String::new(),
            supported_stages: Vec::new(),
            supported_ops: Vec::new(),
            max_targets_per_request: 0,
            max_delta_l2_norm: 0.0,
            unsupported_reason: Some(reason.into()),
        }
    }

    /// Construct capability descriptor for a native model with validated hidden geometry.
    pub fn native_model(
        architecture: impl Into<String>,
        device: &Device,
        num_hidden_layers: usize,
        hidden_size: usize,
        coordinate_revision: impl Into<String>,
    ) -> Self {
        let backend = crate::recurrence::device_backend_name(device);
        let backend_qualified = matches!(backend, "cpu" | "cuda" | "metal");
        let unsupported_reason = if backend_qualified {
            None
        } else {
            Some(format!(
                "backend '{backend}' is not qualified for request-scoped latent editing (supported: cpu, cuda, metal)"
            ))
        };
        Self {
            supported: backend_qualified && num_hidden_layers > 0 && hidden_size > 0,
            backend: backend.to_string(),
            backend_qualified,
            architecture: architecture.into(),
            num_hidden_layers,
            hidden_size,
            coordinate_revision: coordinate_revision.into(),
            supported_stages: vec![
                LatentEditStage::PreLayerInput,
                LatentEditStage::PostLayerResidual,
                LatentEditStage::FinalNorm,
            ],
            supported_ops: vec![
                "add_vector".to_string(),
                "scale_shift".to_string(),
                "project_out_direction".to_string(),
                "clamp_norm".to_string(),
            ],
            max_targets_per_request: MAX_TARGETS_PER_PLAN,
            max_delta_l2_norm: DEFAULT_MAX_DELTA_L2_NORM,
            unsupported_reason,
        }
    }
}

/// Typed fail-closed validation and authorization errors for latent editing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum LatentEditError {
    UnsupportedModel {
        message: String,
    },
    UnsupportedBackend {
        backend: String,
        message: String,
    },
    EmptyPlan {
        message: String,
    },
    TooManyTargets {
        count: usize,
        max: usize,
    },
    StaleCoordinateRevision {
        expected: String,
        provided: String,
    },
    ExpiredDeadline {
        expires_at_unix_ms: u64,
        now_unix_ms: u64,
    },
    UnsupportedTarget {
        message: String,
    },
    InvalidDimension {
        expected: usize,
        provided: usize,
        field: String,
    },
    NonFiniteValue {
        field: String,
    },
    NormLimitExceeded {
        observed: f64,
        limit: f64,
        context: String,
    },
    UnauthorizedScope {
        message: String,
    },
    HandleNotFound {
        handle_id: String,
    },
}

impl LatentEditError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedModel { .. } => "unsupported_model",
            Self::UnsupportedBackend { .. } => "unsupported_backend",
            Self::EmptyPlan { .. } => "empty_plan",
            Self::TooManyTargets { .. } => "too_many_targets",
            Self::StaleCoordinateRevision { .. } => "stale_coordinate_revision",
            Self::ExpiredDeadline { .. } => "expired_deadline",
            Self::UnsupportedTarget { .. } => "unsupported_target",
            Self::InvalidDimension { .. } => "invalid_dimension",
            Self::NonFiniteValue { .. } => "non_finite_value",
            Self::NormLimitExceeded { .. } => "norm_limit_exceeded",
            Self::UnauthorizedScope { .. } => "unauthorized_scope",
            Self::HandleNotFound { .. } => "handle_not_found",
        }
    }
}

impl std::fmt::Display for LatentEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedModel { message }
            | Self::EmptyPlan { message }
            | Self::UnsupportedTarget { message }
            | Self::UnauthorizedScope { message } => write!(f, "{}: {message}", self.code()),
            Self::UnsupportedBackend { backend, message } => {
                write!(f, "unsupported_backend ({backend}): {message}")
            }
            Self::TooManyTargets { count, max } => {
                write!(f, "too_many_targets: got {count}, max {max}")
            }
            Self::StaleCoordinateRevision { expected, provided } => write!(
                f,
                "stale_coordinate_revision: expected '{expected}', got '{provided}'"
            ),
            Self::ExpiredDeadline {
                expires_at_unix_ms,
                now_unix_ms,
            } => write!(
                f,
                "expired_deadline: plan expired at {expires_at_unix_ms}ms (now {now_unix_ms}ms)"
            ),
            Self::InvalidDimension {
                expected,
                provided,
                field,
            } => write!(
                f,
                "invalid_dimension: field '{field}' has length {provided}, expected {expected}"
            ),
            Self::NonFiniteValue { field } => {
                write!(f, "non_finite_value: field '{field}' contains NaN or Inf")
            }
            Self::NormLimitExceeded {
                observed,
                limit,
                context,
            } => write!(
                f,
                "norm_limit_exceeded ({context}): observed delta L2 norm {observed:.6} > limit {limit:.6}"
            ),
            Self::HandleNotFound { handle_id } => {
                write!(f, "handle_not_found: latent edit handle '{handle_id}' does not exist")
            }
        }
    }
}

impl std::error::Error for LatentEditError {}

/// Immutable, validated, content-addressed latent edit plan pinned to a single request/sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentEditPlan {
    pub edit_id: String,
    /// Canonical SHA-256 over coordinate revision and normalized target payloads.
    pub effective_edit_id: String,
    pub coordinate_revision: String,
    pub expires_at_unix_ms: Option<u64>,
    pub max_total_delta_l2_norm: Option<f32>,
    pub default_step_norm_limit: f32,
    pub targets: Vec<LatentEditTargetSpec>,
}

impl LatentEditPlan {
    /// True iff any target matches `(layer, stage)`.
    pub fn matches_stage(&self, layer: Option<usize>, stage: LatentEditStage) -> bool {
        self.targets
            .iter()
            .any(|t| t.stage == stage && t.layer == layer)
    }

    /// Cache salt tag preventing KV/prefix/GDN sharing across distinct edits or unedited runs.
    pub fn cache_salt_tag(&self) -> String {
        format!("latent_edit:{}", self.effective_edit_id)
    }

    /// Fail-closed runtime expiration check.
    pub fn check_not_expired(&self, now_unix_ms: u64) -> Result<(), LatentEditError> {
        if let Some(exp) = self.expires_at_unix_ms {
            if now_unix_ms >= exp {
                return Err(LatentEditError::ExpiredDeadline {
                    expires_at_unix_ms: exp,
                    now_unix_ms,
                });
            }
        }
        Ok(())
    }
}

/// Per-layer applied effect recorded inside a request's [`LatentEditReceipt`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct LatentEditLayerEffect {
    pub stage: LatentEditStage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<usize>,
    pub op: String,
    pub applications: usize,
    pub positions_edited: usize,
    pub total_delta_l2_norm: f64,
    pub max_delta_l2_norm: f64,
}

/// Auditable receipt surfaced in `Usage` and `timings.latent_edit` for every edited request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct LatentEditReceipt {
    pub edit_id: String,
    pub effective_edit_id: String,
    pub coordinate_revision: String,
    pub backend: String,
    pub applied_steps: usize,
    pub total_positions_edited: usize,
    pub total_delta_l2_norm: f64,
    pub max_step_delta_l2_norm: f64,
    pub per_layer: Vec<LatentEditLayerEffect>,
    pub discarded_on_finish: bool,
}

#[derive(Debug, Default)]
struct ReceiptAccum {
    applied_steps: usize,
    total_positions_edited: usize,
    total_delta_l2_norm: f64,
    max_step_delta_l2_norm: f64,
    per_layer: Vec<LatentEditLayerEffect>,
}

/// Thread-safe per-sequence accumulator dropped automatically when the sequence finishes/cancels.
#[derive(Debug)]
pub struct LatentEditReceiptBuilder {
    edit_id: String,
    effective_edit_id: String,
    coordinate_revision: String,
    backend: String,
    max_total_delta_l2_norm: Option<f32>,
    inner: Mutex<ReceiptAccum>,
}

impl LatentEditReceiptBuilder {
    pub fn new(plan: &LatentEditPlan, backend: impl Into<String>) -> Self {
        Self {
            edit_id: plan.edit_id.clone(),
            effective_edit_id: plan.effective_edit_id.clone(),
            coordinate_revision: plan.coordinate_revision.clone(),
            backend: backend.into(),
            max_total_delta_l2_norm: plan.max_total_delta_l2_norm,
            inner: Mutex::new(ReceiptAccum::default()),
        }
    }

    pub fn record_application(
        &self,
        stage: LatentEditStage,
        layer: Option<usize>,
        op: &str,
        positions_edited: usize,
        delta_l2_norm: f64,
    ) -> Result<(), LatentEditError> {
        let mut guard = self.inner.lock().expect("latent edit receipt lock");
        let next_total = guard.total_delta_l2_norm + delta_l2_norm;
        if let Some(limit) = self.max_total_delta_l2_norm {
            if next_total > f64::from(limit) + 1e-6 {
                return Err(LatentEditError::NormLimitExceeded {
                    observed: next_total,
                    limit: f64::from(limit),
                    context: "request_total_delta_l2_norm".to_string(),
                });
            }
        }
        guard.applied_steps += 1;
        guard.total_positions_edited += positions_edited;
        guard.total_delta_l2_norm = next_total;
        if delta_l2_norm > guard.max_step_delta_l2_norm {
            guard.max_step_delta_l2_norm = delta_l2_norm;
        }
        if let Some(entry) = guard
            .per_layer
            .iter_mut()
            .find(|e| e.stage == stage && e.layer == layer && e.op == op)
        {
            entry.applications += 1;
            entry.positions_edited += positions_edited;
            entry.total_delta_l2_norm += delta_l2_norm;
            if delta_l2_norm > entry.max_delta_l2_norm {
                entry.max_delta_l2_norm = delta_l2_norm;
            }
        } else {
            guard.per_layer.push(LatentEditLayerEffect {
                stage,
                layer,
                op: op.to_string(),
                applications: 1,
                positions_edited,
                total_delta_l2_norm: delta_l2_norm,
                max_delta_l2_norm: delta_l2_norm,
            });
        }
        Ok(())
    }

    pub fn snapshot(&self, discarded_on_finish: bool) -> LatentEditReceipt {
        let guard = self.inner.lock().expect("latent edit receipt lock");
        LatentEditReceipt {
            edit_id: self.edit_id.clone(),
            effective_edit_id: self.effective_edit_id.clone(),
            coordinate_revision: self.coordinate_revision.clone(),
            backend: self.backend.clone(),
            applied_steps: guard.applied_steps,
            total_positions_edited: guard.total_positions_edited,
            total_delta_l2_norm: guard.total_delta_l2_norm,
            max_step_delta_l2_norm: guard.max_step_delta_l2_norm,
            per_layer: guard.per_layer.clone(),
            discarded_on_finish,
        }
    }
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn check_finite_slice(vals: &[f32], field: &str) -> Result<(), LatentEditError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(LatentEditError::NonFiniteValue {
            field: field.to_string(),
        });
    }
    Ok(())
}

fn check_finite_scalar(val: f32, field: &str) -> Result<(), LatentEditError> {
    if !val.is_finite() {
        return Err(LatentEditError::NonFiniteValue {
            field: field.to_string(),
        });
    }
    Ok(())
}

fn canonical_plan_sha256(spec: &LatentEditSpec) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.latent_edit.v1\n");
    hasher.update(spec.coordinate_revision.as_bytes());
    hasher.update(b"\n");
    if let Some(exp) = spec.expires_at_unix_ms {
        hasher.update(exp.to_le_bytes());
    }
    if let Some(lim) = spec.max_total_delta_l2_norm {
        hasher.update(lim.to_bits().to_le_bytes());
    }
    for target in &spec.targets {
        hasher.update(target.stage.as_str().as_bytes());
        hasher.update(b":");
        match target.layer {
            Some(l) => hasher.update((l as u64).to_le_bytes()),
            None => hasher.update(u64::MAX.to_le_bytes()),
        }
        match &target.positions {
            LatentTokenPositions::All => hasher.update(b"all"),
            LatentTokenPositions::Last => hasher.update(b"last"),
            LatentTokenPositions::Indices { indices } => {
                hasher.update(b"idx");
                for &i in indices {
                    hasher.update((i as u64).to_le_bytes());
                }
            }
            LatentTokenPositions::Range { start, end } => {
                hasher.update(b"rng");
                hasher.update((*start as u64).to_le_bytes());
                hasher.update((*end as u64).to_le_bytes());
            }
        }
        hasher.update(target.op.op_name().as_bytes());
        match &target.op {
            LatentEditOp::AddVector { vector, scale } => {
                hasher.update(scale.to_bits().to_le_bytes());
                for &v in vector {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            LatentEditOp::ScaleShift { scale, shift } => {
                for &v in scale {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                for &v in shift {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            LatentEditOp::ProjectOutDirection {
                direction,
                strength,
            } => {
                hasher.update(strength.to_bits().to_le_bytes());
                for &v in direction {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            LatentEditOp::ClampNorm { max_norm } => {
                hasher.update(max_norm.to_bits().to_le_bytes());
            }
        }
        if let Some(lim) = target.max_delta_l2_norm {
            hasher.update(lim.to_bits().to_le_bytes());
        }
    }
    hex::encode(hasher.finalize())
}

/// Fail-closed validation and compilation of a [`LatentEditSpec`] against [`LatentEditCapabilities`].
pub fn validate_and_compile_plan(
    spec: &LatentEditSpec,
    caps: &LatentEditCapabilities,
    now_ms: u64,
) -> Result<LatentEditPlan, LatentEditError> {
    if !caps.backend_qualified {
        return Err(LatentEditError::UnsupportedBackend {
            backend: caps.backend.clone(),
            message: caps.unsupported_reason.clone().unwrap_or_else(|| {
                format!(
                    "backend '{}' is not qualified for latent editing",
                    caps.backend
                )
            }),
        });
    }
    if !caps.supported {
        return Err(LatentEditError::UnsupportedModel {
            message: caps.unsupported_reason.clone().unwrap_or_else(|| {
                format!(
                    "model '{}' does not support latent editing",
                    caps.architecture
                )
            }),
        });
    }
    if spec.targets.is_empty() {
        return Err(LatentEditError::EmptyPlan {
            message: "latent edit plan must contain at least one target".to_string(),
        });
    }
    if spec.targets.len() > caps.max_targets_per_request {
        return Err(LatentEditError::TooManyTargets {
            count: spec.targets.len(),
            max: caps.max_targets_per_request,
        });
    }
    if spec.coordinate_revision != caps.coordinate_revision {
        return Err(LatentEditError::StaleCoordinateRevision {
            expected: caps.coordinate_revision.clone(),
            provided: spec.coordinate_revision.clone(),
        });
    }
    if let Some(exp) = spec.expires_at_unix_ms {
        if now_ms >= exp {
            return Err(LatentEditError::ExpiredDeadline {
                expires_at_unix_ms: exp,
                now_unix_ms: now_ms,
            });
        }
    }
    if let Some(max_total) = spec.max_total_delta_l2_norm {
        check_finite_scalar(max_total, "max_total_delta_l2_norm")?;
        if max_total < 0.0 {
            return Err(LatentEditError::UnsupportedTarget {
                message: "max_total_delta_l2_norm must be >= 0".to_string(),
            });
        }
    }

    for (idx, target) in spec.targets.iter().enumerate() {
        if !caps.supported_stages.contains(&target.stage) {
            return Err(LatentEditError::UnsupportedTarget {
                message: format!(
                    "targets[{idx}]: stage '{}' is not supported by model '{}'",
                    target.stage.as_str(),
                    caps.architecture
                ),
            });
        }
        if target.stage.requires_layer_index() {
            match target.layer {
                Some(l) if l < caps.num_hidden_layers => {}
                Some(l) => {
                    return Err(LatentEditError::UnsupportedTarget {
                        message: format!(
                            "targets[{idx}]: layer {l} out of range 0..{}",
                            caps.num_hidden_layers
                        ),
                    });
                }
                None => {
                    return Err(LatentEditError::UnsupportedTarget {
                        message: format!(
                            "targets[{idx}]: stage '{}' requires an explicit layer index",
                            target.stage.as_str()
                        ),
                    });
                }
            }
        } else if target.layer.is_some() {
            return Err(LatentEditError::UnsupportedTarget {
                message: format!(
                    "targets[{idx}]: stage '{}' must not specify a layer index",
                    target.stage.as_str()
                ),
            });
        }

        if let LatentTokenPositions::Range { start, end } = &target.positions {
            if start >= end {
                return Err(LatentEditError::UnsupportedTarget {
                    message: format!("targets[{idx}]: range [{start}, {end}) is empty or inverted"),
                });
            }
        }

        if let Some(step_lim) = target.max_delta_l2_norm {
            check_finite_scalar(step_lim, &format!("targets[{idx}].max_delta_l2_norm"))?;
            if step_lim < 0.0 || step_lim > caps.max_delta_l2_norm {
                return Err(LatentEditError::NormLimitExceeded {
                    observed: f64::from(step_lim),
                    limit: f64::from(caps.max_delta_l2_norm),
                    context: format!("targets[{idx}].max_delta_l2_norm"),
                });
            }
        }

        let step_norm_cap = target.max_delta_l2_norm.unwrap_or(caps.max_delta_l2_norm);

        match &target.op {
            LatentEditOp::AddVector { vector, scale } => {
                if vector.len() != caps.hidden_size {
                    return Err(LatentEditError::InvalidDimension {
                        expected: caps.hidden_size,
                        provided: vector.len(),
                        field: format!("targets[{idx}].op.vector"),
                    });
                }
                check_finite_scalar(*scale, &format!("targets[{idx}].op.scale"))?;
                check_finite_slice(vector, &format!("targets[{idx}].op.vector"))?;
                let eff_norm = vector
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) * f64::from(*scale);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if eff_norm > f64::from(step_norm_cap) + 1e-6 {
                    return Err(LatentEditError::NormLimitExceeded {
                        observed: eff_norm,
                        limit: f64::from(step_norm_cap),
                        context: format!("targets[{idx}].add_vector"),
                    });
                }
            }
            LatentEditOp::ScaleShift { scale, shift } => {
                if scale.len() != caps.hidden_size {
                    return Err(LatentEditError::InvalidDimension {
                        expected: caps.hidden_size,
                        provided: scale.len(),
                        field: format!("targets[{idx}].op.scale"),
                    });
                }
                if shift.len() != caps.hidden_size {
                    return Err(LatentEditError::InvalidDimension {
                        expected: caps.hidden_size,
                        provided: shift.len(),
                        field: format!("targets[{idx}].op.shift"),
                    });
                }
                check_finite_slice(scale, &format!("targets[{idx}].op.scale"))?;
                check_finite_slice(shift, &format!("targets[{idx}].op.shift"))?;
            }
            LatentEditOp::ProjectOutDirection {
                direction,
                strength,
            } => {
                if direction.len() != caps.hidden_size {
                    return Err(LatentEditError::InvalidDimension {
                        expected: caps.hidden_size,
                        provided: direction.len(),
                        field: format!("targets[{idx}].op.direction"),
                    });
                }
                check_finite_scalar(*strength, &format!("targets[{idx}].op.strength"))?;
                check_finite_slice(direction, &format!("targets[{idx}].op.direction"))?;
                if *strength < 0.0 || *strength > 2.0 {
                    return Err(LatentEditError::UnsupportedTarget {
                        message: format!(
                            "targets[{idx}]: project_out_direction strength must be in [0.0, 2.0], got {strength}"
                        ),
                    });
                }
            }
            LatentEditOp::ClampNorm { max_norm } => {
                check_finite_scalar(*max_norm, &format!("targets[{idx}].op.max_norm"))?;
                if *max_norm <= 0.0 {
                    return Err(LatentEditError::UnsupportedTarget {
                        message: format!(
                            "targets[{idx}]: clamp_norm max_norm must be > 0, got {max_norm}"
                        ),
                    });
                }
            }
        }
    }

    let effective_edit_id = canonical_plan_sha256(spec);
    let edit_id = spec
        .edit_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("edit_{}", &effective_edit_id[..16]));

    Ok(LatentEditPlan {
        edit_id,
        effective_edit_id,
        coordinate_revision: spec.coordinate_revision.clone(),
        expires_at_unix_ms: spec.expires_at_unix_ms,
        max_total_delta_l2_norm: spec.max_total_delta_l2_norm,
        default_step_norm_limit: caps.max_delta_l2_norm,
        targets: spec.targets.clone(),
    })
}

#[cfg(test)]
#[path = "latent_edit_tests.rs"]
mod tests;
