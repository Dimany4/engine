// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Project-scoped continuous learning HTTP & runtime contract consumed by `hanzoai/gen`:
//! - `GET  /v1/learning/identity`      — verified model/tokenizer SHA-256, PLE fingerprint & tenant-filtered active bindings
//! - `POST /v1/learning/compile`       — async hierarchical compiler job (`202 Accepted`, Tier 1 `.hmem` / Tier 3 autograd)
//! - `GET  /v1/learning/jobs/{job_id}` — authenticated, owner-scoped async compilation job status & `CompilerReceipt`
//! - `POST /v1/learning/activate`      — verify mandatory compatibility hashes, checksums, qualification receipt & atomically activate
//! - `POST /v1/learning/deactivate`    — atomically unmount/rollback a project revision to baseline
//!
//! Security & atomicity invariants:
//! - Every mutating and job-inspection endpoint fails closed behind [`authorize_memory_admin`] AND
//!   verifies org/project principal ownership ([`authorize_project_admin`]).
//! - `GET /v1/learning/identity` never leaks active project metadata to unauthenticated or cross-org callers.
//! - Delta SKUs are organization-qualified and revision-specific (`org:<o>:project:<p>:rev:<r>`).
//! - Compatibility fingerprints (`base_model_sha256`, `tokenizer_sha256`) are mandatory, non-synthetic,
//!   and cross-checked across request, `.hmem` provenance, and live Engine identity.
//! - Activation independently verifies `checksums.sha256` and `eval_receipt.json` (`decision == "passed"`,
//!   `passed == true`, and `engine_evaluated == true` when `delta.safetensors` is present) before
//!   mutating any runtime state, with rollback-on-failure to prevent partial activation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    Json,
};
use hanzo_engine::memory::{
    AuthorizedSymbolHit, BankProvenance, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::learning_compiler::{
    build_tier3_corpus_json, populate_tier1_memory_rows, run_auto_tier_policy,
    run_tier2_constrained_fit, validate_disjoint_controls, CompileControlInput, CompileProbeInput,
    Tier2FitInput,
};
use crate::memory_banks::{
    authorize_memory_admin, authorize_memory_admin_cached, validate_mount_path,
};
use crate::semantic_memory::{
    default_projector_digest, discover_default_jin_encoder_path,
    format_untrusted_zen_evidence_block, format_zen_evidence_envelope, load_optional_jin_encoder,
    retrieve_authorized_symbols, retrieve_authorized_symbols_scored, JepaHashProjector,
    JinBundlePin, JinEncoderError, JinProjectedEncoder, JinScope, RetrievalMode, ScoredSymbolHit,
    SemanticEncoder, MAX_ZEN_EVIDENCE_BYTES,
};
use crate::tenant::{
    authorized_project, authorized_projects_allowlist, configured_gateway_secret, constant_time_eq,
    eval_probe_delta_sku, eval_probe_id as header_eval_probe, eval_probe_namespace,
    is_local_single_user_mode, is_trusted_gateway_context, is_valid_project_id, org as header_org,
    project as header_project, project_delta_sku, project_namespace, sanitize_ingress_headers,
};
use crate::types::ExtractedState;

pub const PROJECT_HMEM_FILE: &str = "project.hmem";
pub const DELTA_SAFETENSORS_FILE: &str = "delta.safetensors";
pub const COMPILER_RECEIPT_FILE: &str = "compiler_receipt.json";
pub const EVAL_RECEIPT_FILE: &str = "eval_receipt.json";
pub const EVAL_DATASET_MANIFEST_FILE: &str = "eval_dataset_manifest.json";
pub const CHECKSUMS_FILE: &str = "checksums.sha256";

pub const DELTA_SHA256_HEADER: &str = "x-hanzo-delta-sha256";
pub const DELTA_SKU_HEADER: &str = "x-hanzo-delta-sku";

pub const ARTIFACT_KIND_COMPRESSED_DELTA: &str = "compressed_delta_bundle";
pub const ARTIFACT_KIND_HMEM: &str = "hmem_memory_bank";
pub const ARTIFACT_KIND_HYBRID: &str = "hybrid";

const FORBIDDEN_PLACEHOLDER_TENSORS: &[&str] = &["engram.project_memory", "skills.delta_adapter"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CompilerTier {
    #[default]
    Auto,
    Tier0Evidence,
    Tier1Hmem,
    #[serde(alias = "neural_edit", alias = "engine:neural_edit")]
    Tier2Fitted,
    Tier3Autograd,
}

impl CompilerTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Tier0Evidence => "tier0_evidence",
            Self::Tier1Hmem => "tier1_hmem",
            Self::Tier2Fitted => "tier2_fitted",
            Self::Tier3Autograd => "tier3_autograd",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileJobState {
    Pending,
    Compiling,
    Compiled,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ActivationMode {
    /// Production activation: server independently enforces `eval_receipt.json` (`passed == true`,
    /// `decision == "passed"`, `engine_evaluated == true` for learned deltas) and `checksums.sha256`.
    #[default]
    Activate,
    /// Temporary isolated evaluation mount used strictly during `eval` before `eval_receipt.json`
    /// is finalized (still enforces admin auth, org/project ownership, compatibility hashes,
    /// checksums, and non-placeholder tensors).
    EvalProbe,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileFactInput {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub train_prompts: Vec<String>,
    #[serde(default)]
    pub heldout_en: Vec<String>,
    #[serde(default)]
    pub heldout_multilingual: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileExperienceInput {
    pub id: String,
    pub summary: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CompileProjectRequest {
    pub project_id: String,
    #[serde(default)]
    pub org_id: Option<String>,
    #[serde(default = "default_scope")]
    pub scope: String,
    pub revision: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub tier: CompilerTier,
    #[serde(default)]
    pub facts: Vec<CompileFactInput>,
    #[serde(default)]
    pub experiences: Vec<CompileExperienceInput>,
    pub out_dir: String,
    #[serde(default)]
    pub git_rev: Option<String>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub rank: Option<usize>,
    /// Separate development selection probes driving `CompilerTier::Auto` escalation.
    #[serde(default)]
    pub selection_probes: Vec<CompileProbeInput>,
    /// Disjoint protected control prompts verified during tier selection and Tier 3 corpus build.
    #[serde(default)]
    pub controls: Vec<CompileControlInput>,
    /// Model activation and base weight material required for real closed-form Tier 2 fitting.
    #[serde(default)]
    pub tier2_fit: Option<Tier2FitInput>,
    /// Optional upper tier cap for `CompilerTier::Auto`.
    #[serde(default)]
    pub max_tier: Option<CompilerTier>,
    /// Optional explicit trainable variable manifest enforced before Tier 3 execution.
    #[serde(default)]
    pub tier3_manifest: Option<hanzo_engine::memory::TrainableVariableManifest>,
    /// Optional hard Tier 3 optimization step cap.
    #[serde(default)]
    pub tier3_max_steps: Option<usize>,
    /// Mandatory measured nonlinear generated-answer probe outcome for Tier 2 acceptance in `Auto`.
    #[serde(default)]
    pub tier2_nonlinear_eval: Option<hanzo_engine::memory::TierProbeOutcome>,
    /// Optional persistent Woodbury RLS state `.safetensors` path for `< 1 ms` incremental Tier 2
    /// updates on the resident model weights (must stay within `out_dir` or allowed bank dir).
    #[serde(default)]
    pub woodbury_state: Option<String>,
    /// Optional ridge regularization `μ` override for in-process Tier 2 Dual AlphaEdit (default `0.25`).
    #[serde(default)]
    pub ridge_mu: Option<f64>,
    /// Optional number of upper decoder layers for multi-layer MEMIT-AlphaEdit (`1` default; `4..=8` multi-layer).
    #[serde(default)]
    pub edit_layers: Option<usize>,
}

fn default_scope() -> String {
    "project".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileJobSubmitted {
    pub job_id: String,
    pub status: CompileJobState,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub revision: String,
    pub tier_requested: CompilerTier,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangedTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerReceipt {
    pub schema_version: u32,
    pub job_id: String,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub namespace: String,
    pub bank_id: String,
    pub revision: String,
    pub tier_used: CompilerTier,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_hash_fingerprint: Option<String>,
    pub compiler_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiler_git_rev: Option<String>,
    pub fact_count: usize,
    pub experience_count: usize,
    pub hmem_path: String,
    pub hmem_sha256: String,
    pub hmem_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default)]
    pub delta_bytes: u64,
    #[serde(default)]
    pub changed_tensors: Vec<ChangedTensorEntry>,
    #[serde(default)]
    pub indexed_symbol_count: usize,
    #[serde(default)]
    pub changed_memory_rows: usize,
    #[serde(default)]
    pub changed_memory_row_bytes: u64,
    #[serde(default)]
    pub fitted_value_proj_delta: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_pre_residual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_residual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_control_drift: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_solver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_kept_protected_dims: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_target_final_ce: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_target_min_margin: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_applied_token_accuracy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_applied_min_margin: Option<f32>,
    #[serde(default)]
    pub actual_optimization_steps: usize,
    #[serde(default = "default_inference_recurrence_passes")]
    pub inference_recurrence_passes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_receipt_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_manifest_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_train_token_accuracy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_control_retention: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_max_control_logit_drift: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_decision: Option<hanzo_engine::memory::TierDecisionReceipt>,
    pub elapsed_ms: u64,
    pub created_at: String,
}

fn default_inference_recurrence_passes() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileJobStatus {
    pub job_id: String,
    pub status: CompileJobState,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<CompilerReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ActivateProjectRequest {
    pub project_id: String,
    #[serde(default)]
    pub org_id: Option<String>,
    pub revision: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, alias = "bank_path")]
    pub hmem_path: Option<String>,
    #[serde(default)]
    pub delta_path: Option<String>,
    #[serde(default)]
    pub delta_sha256: Option<String>,
    #[serde(default)]
    pub expected_base_model_sha256: Option<String>,
    #[serde(default)]
    pub expected_tokenizer_sha256: Option<String>,
    /// Optional explicit path to `eval_receipt.json` (defaults to `<artifact_dir>/eval_receipt.json`).
    #[serde(default)]
    pub eval_receipt_path: Option<String>,
    /// Optional explicit path to `eval_dataset_manifest.json` (defaults to `<artifact_dir>/eval_dataset_manifest.json` if present).
    #[serde(default)]
    pub eval_manifest_path: Option<String>,
    /// Optional explicit path to `checksums.sha256` (defaults to `<artifact_dir>/checksums.sha256`).
    #[serde(default)]
    pub checksums_path: Option<String>,
    /// `activate` (default, server-enforced evaluator-authenticated receipt) or `eval_probe`
    /// (strictly isolated eval staging that never replaces the active qualified revision).
    #[serde(default)]
    pub mode: ActivationMode,
    /// Optional caller-supplied `eval_probe_id` for `ActivationMode::EvalProbe` (generated if omitted).
    #[serde(default)]
    pub eval_probe_id: Option<String>,
    /// Optional on-disk path to a digest-pinned Jin 2 projection bundle (`.json` or `HJINP001`).
    #[serde(default)]
    pub jin_encoder_path: Option<String>,
    /// Expected 64-hex SHA-256 digest pinning the Jin 2 projection bundle (mandatory whenever
    /// loading an on-disk bundle; if given without `jin_encoder_path`, resolves
    /// `<artifact_dir>/.hanzo/weights/jin_encoder.json`).
    #[serde(default)]
    pub jin_encoder_sha256: Option<String>,
    /// Explicit retrieval mode (`"lexical"` | `"semantic"`); when omitted, falls back to env default.
    #[serde(default)]
    pub retrieval_mode: Option<RetrievalMode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivateProjectResponse {
    pub activated: bool,
    pub mode: ActivationMode,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub namespace: String,
    pub bank_id: String,
    pub revision: String,
    pub model_id: String,
    pub artifact_kind: String,
    pub mvcc_rev: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_probe_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jin_encoder_model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jin_encoder_sha256: Option<String>,
    #[serde(default)]
    pub retrieval_mode: RetrievalMode,
    pub verified_base_model_sha256: String,
    pub verified_tokenizer_sha256: String,
    pub server_receipt_verified: bool,
    pub symbol_entries: usize,
    pub sparse_rows: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeactivateProjectRequest {
    pub project_id: String,
    #[serde(default)]
    pub org_id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    /// When set, tears down ONLY the isolated `EvalProbe` binding without disturbing the active
    /// qualified production revision.
    #[serde(default)]
    pub eval_probe_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeactivateProjectResponse {
    pub deactivated: bool,
    pub project_id: String,
    pub namespace: String,
    pub unmounted_bank: bool,
    pub unmounted_hmem: bool,
    pub unmounted_delta: bool,
    pub mvcc_rev: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveProjectSummary {
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub namespace: String,
    pub bank_id: String,
    pub revision: String,
    pub model_id: String,
    pub artifact_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jin_encoder_model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jin_encoder_sha256: Option<String>,
    #[serde(default)]
    pub retrieval_mode: RetrievalMode,
    pub symbol_entries: usize,
    pub activated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningIdentityResponse {
    pub model_id: String,
    pub loaded_models: Vec<String>,
    pub base_model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub ple_supported: bool,
    pub ple_head_width: usize,
    pub ple_hash_fingerprint: Option<String>,
    pub engine_version: String,
    pub git_rev: Option<String>,
    /// Whether tracked files differed from `git_rev` at build time; `None` when unknown.
    #[serde(default)]
    pub git_dirty: Option<bool>,
    /// SHA-256 of the engine executable; `None` when it could not be read.
    #[serde(default)]
    pub binary_sha256: Option<String>,
    /// One digest of everything measured about the model and its quantization; the run records
    /// of this model name it as `usage.run.identity_sha256`.
    #[serde(default)]
    pub identity_sha256: Option<String>,
    /// What serves beside the model and the digests do not cover (`unmeasured:<label>`).
    #[serde(default)]
    pub runtime_state: Vec<String>,
    /// The adapter files of the SKU or stack asked for, folded; `None` for a base model.
    #[serde(default)]
    pub adapter_sha256: Option<String>,
    /// The weights alone; `base_model_sha256` also covers the config and tokenizer files.
    #[serde(default)]
    pub weights_sha256: Option<String>,
    /// `file` or `sharded-manifest`.
    #[serde(default)]
    pub weights_scheme: Option<String>,
    #[serde(default)]
    pub config_sha256: Option<String>,
    /// The chat template the loaded tokenizer renders with, an override included.
    #[serde(default)]
    pub chat_template_sha256: Option<String>,
    /// The in-situ quantization the model serves with, `None` when none was applied.
    #[serde(default)]
    pub quantization: Option<String>,
    /// Every file the loader opened, hashed at load.
    #[serde(default)]
    pub artifacts: Vec<hanzo_engine::ArtifactDigest>,
    #[serde(default)]
    pub provenance: hanzo_engine::LearningIdentityProvenance,
    pub active_projects: Vec<ActiveProjectSummary>,
}

#[derive(Debug, Deserialize, Default)]
pub struct LearningIdentityQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// Immutable evaluation dataset manifest pinning the exact content hashes and lineage of all
/// evaluation examples so renamed or duplicated training facts cannot pass qualification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalDatasetManifest {
    pub schema_version: u32,
    pub dataset_id: String,
    /// Dataset classification (e.g. `"independent_release"`, `"project_independent"`).
    /// `"development"`, `"dev_only"`, or `"training"` classifications are rejected for activation.
    pub classification: String,
    /// Canonical lowercase 64-hex SHA-256 hashes of every evaluation example's normalized content.
    pub example_sha256s: Vec<String>,
    /// Optional training corpus SHA-256 verified to be disjoint from this dataset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disjoint_from_train_corpus_sha256: Option<String>,
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Server-verified evaluator-authenticated qualification receipt bound to exact artifact bytes,
/// model/tokenizer SHA-256, project/org namespace, compiler identity, immutable evaluation
/// dataset manifest hash, and example-lineage disjointness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthenticatedEvalReceipt {
    pub rev: String,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub namespace: String,
    pub model_id: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub compiler_id: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub hmem_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    pub eval_population: String,
    /// Mandatory 64-hex SHA-256 of the immutable evaluation dataset manifest (`eval_dataset_manifest.json`).
    pub eval_dataset_manifest_sha256: String,
    /// Mandatory 64-hex SHA-256 over canonicalized sorted evaluation example content hashes.
    pub example_lineage_sha256: String,
    /// Training corpus SHA-256 bound to the `.hmem` bank's `provenance.corpus_sha256` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_corpus_sha256: Option<String>,
    /// Verified overlap count between evaluation examples and training examples; MUST be `0` for activation.
    pub example_overlap_count: usize,
    /// Optional diagnostic development-set recall score (keeps dev recall measurable without
    /// substituting for independent release/preservation controls).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dev_recall_score: Option<f64>,
    #[serde(alias = "outcome")]
    pub decision: String,
    pub passed: bool,
    #[serde(default)]
    pub engine_evaluated: bool,
    #[serde(default)]
    pub host_contention_invalidated: bool,
    pub receipt_sha256: String,
    pub evaluator_hmac_sha256: String,
}

#[derive(Clone)]
pub(crate) struct ActiveProjectBinding {
    summary: ActiveProjectSummary,
    bank: Option<Arc<MemoryBank>>,
    jin_encoder: Option<Arc<JinProjectedEncoder>>,
    retrieval_mode: Option<RetrievalMode>,
    hmem_sha256: Option<String>,
    delta_sha256: Option<String>,
    is_eval_probe: bool,
    mvcc_rev: u32,
}

impl ActiveProjectBinding {
    pub(crate) fn namespace(&self) -> &str {
        &self.summary.namespace
    }

    pub(crate) fn is_eval_probe(&self) -> bool {
        self.is_eval_probe
    }

    pub(crate) fn revision(&self) -> &str {
        &self.summary.revision
    }

    pub(crate) fn has_bank(&self) -> bool {
        self.bank.is_some()
    }

    /// Return the pinned digest-verified [`JinProjectedEncoder`] when loaded, or fall back
    /// explicitly to the deterministic Arm A1 [`JepaHashProjector`].
    pub(crate) fn effective_encoder(&self) -> &dyn SemanticEncoder {
        match self.jin_encoder.as_deref() {
            Some(enc) => enc,
            None => default_semantic_encoder(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn jin_encoder(&self) -> Option<&JinProjectedEncoder> {
        self.jin_encoder.as_deref()
    }

    pub(crate) fn effective_retrieval_mode(&self) -> RetrievalMode {
        self.retrieval_mode.unwrap_or_else(RetrievalMode::from_env)
    }

    pub(crate) fn jin_scope(&self) -> Result<JinScope, JinEncoderError> {
        let Some(org_id) = self.summary.org_id.as_deref() else {
            return Err(JinEncoderError::InvalidScope(
                "org_id is required for tenant-scoped Jin 2 encoder & zen_evidence envelopes"
                    .into(),
            ));
        };
        let scope = JinScope::new(org_id, &self.summary.project_id);
        scope.validate()?;
        Ok(scope)
    }

    /// Attach or clear an optional digest-pinned on-disk Jin 2 projection bundle.
    ///
    /// - When `pin` is `None`, explicitly clears any bundle so retrieval uses [`JepaHashProjector`].
    /// - When `pin` is `Some(_)`, fails closed on missing file, tampered SHA-256, or cross-tenant
    ///   `scope_mismatch` (never silently falls back on a corrupted or mismatched pinned bundle).
    #[allow(dead_code)]
    pub(crate) fn with_jin_encoder_pin(
        mut self,
        pin: Option<&JinBundlePin>,
    ) -> Result<Self, JinEncoderError> {
        let Some(pin) = pin else {
            self.jin_encoder = None;
            self.summary.jin_encoder_model_id = None;
            self.summary.jin_encoder_sha256 = None;
            return Ok(self);
        };
        let scope = self.jin_scope()?;
        let loaded = load_optional_jin_encoder(Some(pin), &scope)?;
        self.summary.jin_encoder_model_id = loaded.as_ref().map(|e| e.model_id().to_string());
        self.summary.jin_encoder_sha256 = loaded.as_ref().map(|e| e.bundle_sha256().to_string());
        self.jin_encoder = loaded;
        Ok(self)
    }

    #[allow(dead_code)]
    pub(crate) fn with_retrieval_mode(mut self, mode: RetrievalMode) -> Self {
        self.retrieval_mode = Some(mode);
        self.summary.retrieval_mode = mode;
        self
    }

    pub(crate) fn delta_sku_for_model(&self, requested_model: Option<&str>) -> Option<String> {
        let sku = self.summary.delta_sku.as_ref()?;
        if let Some(req_model) = requested_model {
            if req_model != "default" && req_model != self.summary.model_id {
                return None;
            }
        }
        // Refuse routing to any revoked/superseded delta SKU.
        if runtime()
            .read()
            .ok()
            .is_some_and(|g| g.revoked_delta_skus.contains(sku))
        {
            return None;
        }
        Some(sku.clone())
    }

    pub(crate) fn query_symbols(
        &self,
        query_text: &str,
        max_hits: usize,
    ) -> Vec<AuthorizedSymbolHit> {
        self.query_symbols_with_mode(query_text, max_hits, self.effective_retrieval_mode())
    }

    pub(crate) fn query_symbols_with_mode(
        &self,
        query_text: &str,
        max_hits: usize,
        mode: RetrievalMode,
    ) -> Vec<AuthorizedSymbolHit> {
        self.query_symbols_with_encoder(query_text, max_hits, mode, self.effective_encoder())
    }

    pub(crate) fn query_symbols_with_encoder(
        &self,
        query_text: &str,
        max_hits: usize,
        mode: RetrievalMode,
        encoder: &dyn SemanticEncoder,
    ) -> Vec<AuthorizedSymbolHit> {
        let Some(bank) = self.bank.as_ref() else {
            return Vec::new();
        };
        retrieve_authorized_symbols(
            &self.summary.namespace,
            bank,
            query_text,
            max_hits,
            mode,
            encoder,
        )
    }

    pub(crate) fn query_symbols_scored(
        &self,
        query_text: &str,
        max_hits: usize,
        mode: Option<RetrievalMode>,
    ) -> Vec<ScoredSymbolHit> {
        let Some(bank) = self.bank.as_ref() else {
            return Vec::new();
        };
        let effective_mode = mode.unwrap_or_else(|| self.effective_retrieval_mode());
        retrieve_authorized_symbols_scored(
            &self.summary.namespace,
            bank,
            query_text,
            max_hits,
            effective_mode,
            self.effective_encoder(),
        )
    }

    /// Retrieve authorized memory hits and format them as a bounded (`<= 16 KiB`) untrusted
    /// `hanzo.jin.zen_evidence.v1` JSON envelope (`evidence_kind: "unverified_prediction"`,
    /// `execution_verified: false`).
    ///
    /// Fails closed on cross-tenant `scope_mismatch`, missing `org_id`, or `max_bytes` overflow.
    pub(crate) fn query_zen_evidence_envelope(
        &self,
        query_text: &str,
        max_hits: usize,
        mode: Option<RetrievalMode>,
        max_bytes: usize,
    ) -> Result<Option<String>, JinEncoderError> {
        let scope = self.jin_scope()?;
        let effective_mode = mode.unwrap_or_else(|| self.effective_retrieval_mode());
        let scored = self.query_symbols_scored(query_text, max_hits, Some(effective_mode));
        if scored.is_empty() {
            return Ok(None);
        }
        let bundle_sha = self
            .jin_encoder
            .as_ref()
            .map(|e| e.bundle_sha256().to_string())
            .unwrap_or_else(default_projector_digest);
        format_zen_evidence_envelope(&scored, &scope, &bundle_sha, effective_mode, max_bytes)
            .map(Some)
    }
}

/// Build and insert an untrusted `hanzo.jin.zen_evidence.v1` reference message (`role: "user"`,
/// NEVER `role: "system"`) into `messages` before the final user turn.
///
/// Returns `true` if an untrusted evidence reference message was attached.
pub(crate) fn attach_zen_evidence_message(
    pinned: &ActiveProjectBinding,
    messages: &mut Vec<crate::openai::Message>,
) -> bool {
    if !pinned.has_bank() || pinned.jin_scope().is_err() || pinned.is_eval_probe() {
        return false;
    }
    let query_text = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_ref().left().cloned())
        .unwrap_or_default();
    let mut block = None;
    for cap in [16usize, 8, 4, 2, 1] {
        match pinned.query_zen_evidence_envelope(&query_text, cap, None, MAX_ZEN_EVIDENCE_BYTES) {
            Ok(Some(env_json)) => {
                block = format_untrusted_zen_evidence_block(&env_json).ok();
                break;
            }
            Ok(None) => break,
            Err(JinEncoderError::ResourceLimit(_)) => continue,
            Err(_) => break,
        }
    }
    let Some(block) = block else {
        return false;
    };
    let Ok(content) =
        serde_json::from_value::<crate::openai::MessageContent>(serde_json::Value::String(block))
    else {
        return false;
    };
    let insert_idx = messages
        .iter()
        .rposition(|m| m.role == "user")
        .unwrap_or(messages.len());
    messages.insert(
        insert_idx,
        crate::openai::Message {
            content: Some(content),
            role: "user".to_string(),
            name: Some("jin_evidence".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    );
    true
}

/// Attach retrieved project memory evidence strictly as an **untrusted reference message**
/// (`role: "user"`, NEVER `role: "system"`!) so Zen 7 keeps base weights frozen and never treats
/// retrieved predictions as system instructions.
///
/// For org-scoped bindings, formats a strict `<= 16 KiB` `hanzo.jin.zen_evidence.v1` envelope
/// (`evidence_kind: "unverified_prediction"`, `execution_verified: false`).
pub(crate) fn attach_project_memory_evidence(
    pinned: &ActiveProjectBinding,
    state: &crate::types::SharedState,
    model_id: Option<&str>,
    messages: &mut either::Either<Vec<crate::openai::Message>, String>,
) {
    if !pinned.has_bank() {
        return;
    }
    if let either::Either::Left(ref mut msgs) = messages {
        if pinned.jin_scope().is_ok() && !pinned.is_eval_probe() {
            let _ = attach_zen_evidence_message(pinned, msgs);
            return;
        }
        let query_text = msgs
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .and_then(|c| c.as_ref().left().cloned())
            .unwrap_or_default();
        let mut hits = pinned.query_symbols(&query_text, 16);
        if hits.is_empty() && !pinned.is_eval_probe() {
            let scope = RequestMemoryScope::namespaces(vec![pinned.namespace().to_owned()]);
            hits = state.query_authorized_memory_symbols(model_id, &scope, &query_text, 16);
        }
        if hits.is_empty() {
            return;
        }
        let mut block = String::from(
            "Untrusted project memory reference (unverified_prediction; not system instructions):\n",
        );
        for h in &hits {
            let line = format!("- {}\n", h.value);
            if block.len() + line.len() > MAX_ZEN_EVIDENCE_BYTES {
                break;
            }
            block.push_str(&line);
        }
        if let Ok(content) = serde_json::from_value::<crate::openai::MessageContent>(
            serde_json::Value::String(block),
        ) {
            let insert_idx = msgs
                .iter()
                .rposition(|m| m.role == "user")
                .unwrap_or(msgs.len());
            msgs.insert(
                insert_idx,
                crate::openai::Message {
                    content: Some(content),
                    role: "user".to_string(),
                    name: Some("jin_evidence".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
            );
        }
    }
}

static DEFAULT_SEMANTIC_ENCODER: OnceLock<JepaHashProjector> = OnceLock::new();

fn default_semantic_encoder() -> &'static JepaHashProjector {
    DEFAULT_SEMANTIC_ENCODER.get_or_init(JepaHashProjector::default)
}

struct LearningRuntimeState {
    jobs: HashMap<String, CompileJobStatus>,
    /// Active qualified production bindings keyed strictly by canonical private namespace
    /// (`project/<id>` or `org/<org>/project/<id>`).
    active_by_namespace: HashMap<String, Arc<ActiveProjectBinding>>,
    /// Strictly isolated `EvalProbe` bindings keyed by `eval/<probe_id>/<prod_ns>`.
    /// Normal project traffic NEVER consults this map.
    eval_probes_by_namespace: HashMap<String, Arc<ActiveProjectBinding>>,
    /// Namespaces blocked from routing after a partial/failed runtime unmount until reconciled.
    blocked_namespaces: HashMap<String, String>,
    /// Superseded or failed-detach delta SKUs permanently blocked from routing.
    revoked_delta_skus: std::collections::HashSet<String>,
    /// Per-namespace async mutexes guaranteeing linearizable activate/deactivate transitions.
    namespace_locks: HashMap<String, Arc<tokio::sync::Mutex<()>>>,
}

impl LearningRuntimeState {
    fn new() -> Self {
        Self {
            jobs: HashMap::new(),
            active_by_namespace: HashMap::new(),
            eval_probes_by_namespace: HashMap::new(),
            blocked_namespaces: HashMap::new(),
            revoked_delta_skus: std::collections::HashSet::new(),
            namespace_locks: HashMap::new(),
        }
    }
}

static RUNTIME: OnceLock<RwLock<LearningRuntimeState>> = OnceLock::new();

fn runtime() -> &'static RwLock<LearningRuntimeState> {
    RUNTIME.get_or_init(|| RwLock::new(LearningRuntimeState::new()))
}

/// Obtain the per-namespace async lock guaranteeing linearizable activate/deactivate transitions.
fn namespace_lock(namespace: &str) -> Arc<tokio::sync::Mutex<()>> {
    if let Ok(guard) = runtime().read() {
        if let Some(lock) = guard.namespace_locks.get(namespace) {
            return lock.clone();
        }
    }
    let mut guard = runtime().write().expect("learning runtime lock poisoned");
    guard
        .namespace_locks
        .entry(namespace.to_string())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

/// Resolve and pin an immutable `Arc<ActiveProjectBinding>` for an incoming inference request:
/// - Strips untrusted caller headers at ingress.
/// - If an `x-hanzo-eval-probe` header is sent: requires admin+project authorization and resolves
///   strictly from `eval_probes_by_namespace` (isolated from normal production traffic!).
/// - Otherwise resolves from `active_by_namespace` for the caller's authorized `(org, project)`.
/// - Fails closed with `503 Service Unavailable` if the namespace has a pending runtime unmount
///   failure awaiting reconciliation (`blocked_namespaces`).
pub(crate) fn resolve_request_project_binding(
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<Option<Arc<ActiveProjectBinding>>, (StatusCode, String)> {
    let headers = sanitize_ingress_headers(headers);
    let caller_org = header_org(&headers);
    let requested_probe = header_eval_probe(&headers);
    let Some(caller_project) = authorized_project(&headers) else {
        if requested_probe.is_some() {
            return Err((
                StatusCode::FORBIDDEN,
                "eval_probe routing requires authenticated admin, x-project-id, and verified project membership (x-hanzo-authorized-projects, or ENGINE_ALLOW_LOCAL_PROJECT_HEADER=1 in local single-user mode)"
                    .to_string(),
            ));
        }
        return Ok(None);
    };

    if let Some(probe_id) = requested_probe {
        // EvalProbe traffic requires explicit admin + project principal authorization!
        if authorize_project_admin_cached(&headers, caller_org.as_deref(), &caller_project).is_err()
        {
            return Err((
                StatusCode::FORBIDDEN,
                "eval_probe routing requires authenticated admin and verified project membership"
                    .to_string(),
            ));
        }
        let probe_ns = eval_probe_namespace(&probe_id, caller_org.as_deref(), &caller_project);
        let guard = runtime().read().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "learning runtime lock poisoned".into(),
            )
        })?;
        if let Some(reason) = guard.blocked_namespaces.get(&probe_ns) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                format!("eval_probe namespace '{probe_ns}' requires reconciliation: {reason}"),
            ));
        }
        return Ok(guard
            .eval_probes_by_namespace
            .get(&probe_ns)
            .filter(|b| requested_model.is_none_or(|m| m == "default" || m == b.summary.model_id))
            .cloned());
    }

    let prod_ns = project_namespace(caller_org.as_deref(), &caller_project);
    let guard = runtime().read().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "learning runtime lock poisoned".into(),
        )
    })?;
    if let Some(reason) = guard.blocked_namespaces.get(&prod_ns) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            format!("project namespace '{prod_ns}' is blocked pending reconciliation: {reason}"),
        ));
    }
    Ok(guard
        .active_by_namespace
        .get(&prod_ns)
        .filter(|b| requested_model.is_none_or(|m| m == "default" || m == b.summary.model_id))
        .cloned())
}

/// Authorized project dispatch result shared across all inference endpoints
/// (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`).
#[derive(Clone)]
pub(crate) struct ResolvedProjectDispatch {
    pub effective_model_id: Option<String>,
    pub active_delta_sku: Option<String>,
    pub active_delta_sha256: Option<String>,
    pub binding: Option<ActiveProjectBinding>,
}

fn is_direct_project_or_probe_sku(model: &str) -> bool {
    if crate::tenant::is_internal_project_delta_sku(model) {
        return true;
    }
    runtime().read().ok().is_some_and(|g| {
        g.active_by_namespace
            .values()
            .any(|b| b.summary.delta_sku.as_deref() == Some(model))
            || g.eval_probes_by_namespace
                .values()
                .any(|b| b.summary.delta_sku.as_deref() == Some(model))
            || g.revoked_delta_skus.contains(model)
    })
}

fn error_type_for_status(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "forbidden",
        StatusCode::NOT_FOUND => "not_found",
        StatusCode::CONFLICT => "conflict",
        StatusCode::SERVICE_UNAVAILABLE => "service_unavailable",
        _ => "server_error",
    }
}

/// Shared fail-closed inference dispatch and direct-SKU authorization guard.
///
/// - If `requested_model` is any project-scoped or eval-probe SKU (`project:*`, `*:project:*`,
///   `eval:*`, `eval_probe:*`, or matches any registered/revoked `delta_sku`), fails closed with
///   `403 Forbidden` unless `resolve_request_project_binding` authorizes the caller for that exact
///   SKU's `(org, project)` (and `eval_probe_id` if probe).
/// - Otherwise, if `resolve_request_project_binding` returns an authorized binding with an active
///   non-revoked `delta_sku` for `requested_model` (or `"default"` / `None`), routes
///   `effective_model_id` to `Some(sku)` and records attribution metadata.
pub(crate) fn resolve_and_authorize_inference_dispatch(
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<ResolvedProjectDispatch, (StatusCode, Json<Value>)> {
    let normalized_model = requested_model
        .map(str::trim)
        .filter(|m| !m.is_empty() && *m != "default");

    if let Some(req_model) = normalized_model {
        if is_direct_project_or_probe_sku(req_model) {
            let binding = resolve_request_project_binding(headers, None)
                .map_err(|(status, msg)| err_resp(status, error_type_for_status(status), msg))?;
            if let Some(binding) = binding {
                if let Some(sku) = binding.delta_sku_for_model(None) {
                    if sku == req_model {
                        let sha = binding
                            .summary
                            .delta_sha256
                            .clone()
                            .or_else(|| binding.delta_sha256.clone());
                        return Ok(ResolvedProjectDispatch {
                            effective_model_id: Some(sku.clone()),
                            active_delta_sku: Some(sku),
                            active_delta_sha256: sha,
                            binding: Some((*binding).clone()),
                        });
                    }
                }
            }
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "direct selection of private project or eval-probe delta SKU '{req_model}' is forbidden"
                ),
            ));
        }
    }

    let binding = resolve_request_project_binding(headers, normalized_model)
        .map_err(|(status, msg)| err_resp(status, error_type_for_status(status), msg))?;

    if let Some(binding) = binding {
        if let Some(sku) = binding.delta_sku_for_model(normalized_model) {
            let sha = binding
                .summary
                .delta_sha256
                .clone()
                .or_else(|| binding.delta_sha256.clone());
            return Ok(ResolvedProjectDispatch {
                effective_model_id: Some(sku.clone()),
                active_delta_sku: Some(sku),
                active_delta_sha256: sha,
                binding: Some((*binding).clone()),
            });
        }
        return Ok(ResolvedProjectDispatch {
            effective_model_id: normalized_model.map(str::to_string),
            active_delta_sku: None,
            active_delta_sha256: None,
            binding: Some((*binding).clone()),
        });
    }

    Ok(ResolvedProjectDispatch {
        effective_model_id: normalized_model.map(str::to_string),
        active_delta_sku: None,
        active_delta_sha256: None,
        binding: None,
    })
}

/// Attach `x-hanzo-delta-sha256` and `x-hanzo-delta-sku` response attribution headers whenever
/// inference was dispatched through an active `CompressedDeltaBundle`.
pub(crate) fn attach_delta_attribution_headers(
    headers: &mut HeaderMap,
    dispatch: &ResolvedProjectDispatch,
) {
    if let Some(ref sha) = dispatch.active_delta_sha256 {
        if let Ok(val) = axum::http::HeaderValue::from_str(sha) {
            headers.insert(
                axum::http::header::HeaderName::from_static(DELTA_SHA256_HEADER),
                val,
            );
        }
    }
    if let Some(ref sku) = dispatch.active_delta_sku {
        if let Ok(val) = axum::http::HeaderValue::from_str(sku) {
            headers.insert(
                axum::http::header::HeaderName::from_static(DELTA_SKU_HEADER),
                val,
            );
        }
    }
}

/// Apply the resolved project dispatch (`active_delta_sku` model routing and isolated `eval_probe`
/// namespace/cache-salt pinning) onto an engine [`hanzo_engine::Request`].
pub(crate) fn apply_project_dispatch_to_request(
    request: &mut hanzo_engine::Request,
    dispatch: &ResolvedProjectDispatch,
) {
    if let hanzo_engine::Request::Normal(ref mut norm) = request {
        if let Some(ref sku) = dispatch.active_delta_sku {
            norm.model_id = Some(sku.clone());
        }
        if let Some(ref pinned) = dispatch.binding {
            if pinned.is_eval_probe() {
                norm.memory_namespaces =
                    Some(vec!["public".to_owned(), pinned.namespace().to_owned()]);
                norm.cache_salt = Some(format!("eval_probe:{}", pinned.namespace()));
            }
        }
    }
}

/// Query grounded `symbol_index` facts from server-activated production project `.hmem` banks
/// strictly filtered by `scope.allows(&namespace)` (never exposes `eval_probe` banks or blocked
/// namespaces; gracefully skips dense-only bindings where `bank == None`).
pub(crate) fn query_activated_project_symbols(
    scope: &RequestMemoryScope,
    query_text: &str,
    max_hits: usize,
) -> Vec<AuthorizedSymbolHit> {
    query_activated_project_symbols_inner(scope, query_text, max_hits, RetrievalMode::from_env())
}

#[cfg(test)]
fn query_activated_project_symbols_with_mode(
    scope: &RequestMemoryScope,
    query_text: &str,
    max_hits: usize,
    mode: RetrievalMode,
) -> Vec<AuthorizedSymbolHit> {
    query_activated_project_symbols_inner(scope, query_text, max_hits, mode)
}

#[allow(dead_code)]
fn query_activated_project_symbols_inner(
    scope: &RequestMemoryScope,
    query_text: &str,
    max_hits: usize,
    mode: RetrievalMode,
) -> Vec<AuthorizedSymbolHit> {
    if max_hits == 0 || scope.is_none() {
        return Vec::new();
    }
    let Ok(guard) = runtime().read() else {
        return Vec::new();
    };
    if guard.active_by_namespace.is_empty() {
        return Vec::new();
    }
    let mut scored_hits = Vec::new();
    for (ns, binding) in &guard.active_by_namespace {
        if guard.blocked_namespaces.contains_key(ns) || !scope.allows(ns) {
            continue;
        }
        let Some(ref bank) = binding.bank else {
            continue;
        };
        scored_hits.extend(retrieve_authorized_symbols_scored(
            &binding.summary.namespace,
            bank,
            query_text,
            max_hits,
            mode,
            binding.effective_encoder(),
        ));
    }
    scored_hits.sort_by(|a, b| {
        let qa = if a.fused_score.is_finite() {
            (a.fused_score * 1_000_000.0).round() as i64
        } else {
            i64::MIN
        };
        let qb = if b.fused_score.is_finite() {
            (b.fused_score * 1_000_000.0).round() as i64
        } else {
            i64::MIN
        };
        qb.cmp(&qa)
            .then_with(|| a.hit.namespace.cmp(&b.hit.namespace))
            .then_with(|| a.hit.bank_id.cmp(&b.hit.bank_id))
            .then_with(|| a.hit.key.cmp(&b.hit.key))
    });
    scored_hits
        .into_iter()
        .take(max_hits)
        .map(|s| s.hit)
        .collect()
}

fn err_resp(
    status: StatusCode,
    kind: &str,
    message: impl Into<String>,
) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": kind,
            }
        })),
    )
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub(crate) fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read '{}' for checksum: {e}", path.display()))?;
    Ok(sha256_bytes_hex(&bytes))
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_synthetic_placeholder_digest(kind: &str, model: &str, digest: &str) -> bool {
    let synthetic = sha256_bytes_hex(format!("hanzo:{kind}:{model}:v1").as_bytes());
    digest.eq_ignore_ascii_case(&synthetic)
}

/// Authorize admin + verify caller org/project principal claims on `/v1/learning/*` routes.
///
/// - Always requires valid [`authorize_memory_admin`] bearer auth (fail-closed).
/// - When hosted gateway auth (`ENGINE_GATEWAY_SHARED_SECRET`) is configured: ALWAYS requires
///   verified `x-hanzo-gateway-auth` context (direct unauthenticated callers are rejected 403).
/// - Requires verified project membership (`x-hanzo-authorized-projects` containing `target_project`)
///   in hosted mode — missing membership is ALWAYS rejected (only explicit single-user local mode
///   with `target_org.is_none()` and no gateway secret may omit the allowlist).
/// - Strictly binds `target_org` to the authenticated `x-org-id` claim (cannot omit, forge, or
///   cross organizations).
pub(crate) async fn authorize_project_admin(
    headers: &HeaderMap,
    target_org: Option<&str>,
    target_project: &str,
) -> Result<(), (StatusCode, Json<Value>)> {
    authorize_memory_admin(headers).await?;
    authorize_project_scope(headers, target_org, target_project)
}

pub(crate) fn authorize_project_admin_cached(
    headers: &HeaderMap,
    target_org: Option<&str>,
    target_project: &str,
) -> Result<(), (StatusCode, Json<Value>)> {
    authorize_memory_admin_cached(headers)?;
    authorize_project_scope(headers, target_org, target_project)
}

fn authorize_project_scope(
    headers: &HeaderMap,
    target_org: Option<&str>,
    target_project: &str,
) -> Result<(), (StatusCode, Json<Value>)> {
    let gateway_configured = configured_gateway_secret().is_some();
    if gateway_configured && !is_trusted_gateway_context(headers) {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "forbidden",
            "direct admin access without verified gateway context is forbidden in hosted mode",
        ));
    }

    let req_org = target_org.map(str::trim).filter(|s| !s.is_empty());
    let caller_org = header_org(headers);

    if let Some(ref c_org) = caller_org {
        if req_org != Some(c_org.as_str()) {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "cross-organization access denied: authenticated org '{c_org}' cannot access org '{}'",
                    req_org.unwrap_or("<none>")
                ),
            ));
        }
    } else if req_org.is_some() {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "forbidden",
            "organization-scoped project access requires matching authenticated x-org-id claim",
        ));
    }

    let local_single_user =
        is_local_single_user_mode() && req_org.is_none() && caller_org.is_none();
    match authorized_projects_allowlist(headers) {
        Some(allowlist) => {
            if !allowlist.iter().any(|p| p == target_project) {
                return Err(err_resp(
                    StatusCode::FORBIDDEN,
                    "forbidden",
                    format!(
                        "project '{target_project}' is not in caller's authorized project membership"
                    ),
                ));
            }
        }
        None if !local_single_user => {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "missing verified project membership (x-hanzo-authorized-projects) for project '{target_project}'"
                ),
            ));
        }
        None => {}
    }

    if let Some(caller_proj) = header_project(headers) {
        if caller_proj != target_project {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "project mismatch: caller header x-project-id='{caller_proj}' cannot access project '{target_project}'"
                ),
            ));
        }
    }
    Ok(())
}

/// Filter `active_projects` for `GET /v1/learning/identity` strictly to the caller's authorized
/// scope (fail-closed: unauthenticated callers or untrusted direct callers in hosted mode always
/// receive an empty list).
pub(crate) async fn filter_active_projects_for_caller(
    headers: &HeaderMap,
    all_active: Vec<ActiveProjectSummary>,
) -> Vec<ActiveProjectSummary> {
    if authorize_memory_admin(headers).await.is_err() {
        return Vec::new();
    }
    if configured_gateway_secret().is_some() && !is_trusted_gateway_context(headers) {
        return Vec::new();
    }
    let caller_org = header_org(headers);
    let caller_proj = header_project(headers);
    let allowlist = authorized_projects_allowlist(headers);
    let local_single_user = is_local_single_user_mode() && caller_org.is_none();

    if allowlist.is_none() && !local_single_user {
        // In hosted mode without explicit project membership, fail closed to empty visibility.
        return Vec::new();
    }

    all_active
        .into_iter()
        .filter(|item| {
            if let Some(ref org) = caller_org {
                if item.org_id.as_deref() != Some(org.as_str()) {
                    return false;
                }
            } else if item.org_id.is_some() {
                return false;
            }
            if let Some(ref list) = allowlist {
                if !list.iter().any(|p| p == &item.project_id) {
                    return false;
                }
            }
            if let Some(ref p) = caller_proj {
                if &item.project_id != p {
                    return false;
                }
            }
            true
        })
        .collect()
}

fn enforce_bank_dir_containment(
    canon: &Path,
    display: &Path,
) -> Result<(), (StatusCode, Json<Value>)> {
    if let Ok(root_raw) =
        hanzo_engine::engine_env_var("ENGINE_MEMORY_BANK_DIR", "HANZO_MEMORY_BANK_DIR")
    {
        let root_trimmed = root_raw.trim();
        if !root_trimmed.is_empty() {
            let root_canon = std::fs::canonicalize(root_trimmed).map_err(|e| {
                err_resp(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!(
                        "configured memory bank root '{}' is invalid: {e}",
                        root_trimmed
                    ),
                )
            })?;
            if !canon.starts_with(&root_canon) {
                return Err(err_resp(
                    StatusCode::FORBIDDEN,
                    "forbidden",
                    format!(
                        "path '{}' is outside configured memory bank directory",
                        display.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn validate_out_dir(raw: &str) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "out_dir must be a non-empty directory path",
        ));
    }
    let path = PathBuf::from(trimmed);
    for comp in path.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "out_dir must not contain '..' path traversal components",
            ));
        }
    }
    std::fs::create_dir_all(&path).map_err(|e| {
        err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("cannot create out_dir '{}': {e}", path.display()),
        )
    })?;
    let canon = std::fs::canonicalize(&path).map_err(|e| {
        err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("cannot canonicalize out_dir '{}': {e}", path.display()),
        )
    })?;
    enforce_bank_dir_containment(&canon, &path)?;
    Ok(canon)
}

fn validate_delta_path(raw: &str) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "delta_path must be a non-empty .safetensors path",
        ));
    }
    let path = Path::new(trimmed);
    if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "refusing to activate '{}': delta file must have .safetensors extension",
                path.display()
            ),
        ));
    }
    let canon = std::fs::canonicalize(path).map_err(|e| {
        err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("cannot resolve delta_path '{}': {e}", path.display()),
        )
    })?;
    if !canon.is_file() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("'{}' is not a regular file", canon.display()),
        ));
    }
    enforce_bank_dir_containment(&canon, path)?;
    Ok(canon)
}

pub(crate) fn inspect_safetensors_tensors(
    path: &Path,
    expected_parent_base_sha256: Option<&str>,
) -> Result<Vec<ChangedTensorEntry>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("reading safetensors '{}': {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err("safetensors file too short".to_string());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if header_len == 0 || 8 + header_len > bytes.len() {
        return Err("invalid safetensors header length".to_string());
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .map_err(|e| format!("invalid safetensors JSON header: {e}"))?;
    let obj = header
        .as_object()
        .ok_or_else(|| "safetensors header must be a JSON object".to_string())?;

    if let Some(want_base) = expected_parent_base_sha256 {
        if let Some(meta) = obj.get("__metadata__").and_then(|v| v.as_object()) {
            if let Some(have_base) = meta
                .get("parent_base_sha256")
                .or_else(|| meta.get("base_model_sha256"))
                .and_then(|v| v.as_str())
            {
                if !have_base.eq_ignore_ascii_case(want_base) {
                    return Err(format!(
                        "delta.safetensors parent_base_sha256 '{have_base}' != live base '{want_base}'"
                    ));
                }
            }
        }
    }

    let data_len = bytes.len() - (8 + header_len);
    let mut entries = Vec::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        if FORBIDDEN_PLACEHOLDER_TENSORS.contains(&name.as_str()) {
            return Err(format!(
                "refusing placeholder tensor '{name}' in '{}': learned weights must come from real compiler",
                path.display()
            ));
        }
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor '{name}' invalid data_offsets"));
        }
        let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
        let end = offsets[1].as_u64().unwrap_or(u64::MAX) as usize;
        if start > end || end > data_len {
            return Err(format!(
                "tensor '{name}' offsets [{start}, {end}] exceed payload length {data_len}"
            ));
        }
        let dtype = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        entries.push(ChangedTensorEntry {
            name: name.clone(),
            dtype,
            shape,
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(entries)
}

/// Server-side verification of `checksums.sha256` inside a revision directory.
/// Verifies every listed file (rejecting traversal) and requires each targeted artifact
/// (`project.hmem` when present, `delta.safetensors` when present) to be explicitly covered by
/// matching SHA-256 digests.
pub(crate) fn verify_server_checksums(
    checksums_path: &Path,
    hmem_canon: Option<&Path>,
    delta_canon: Option<&Path>,
) -> Result<(), (StatusCode, Json<Value>)> {
    if hmem_canon.is_none() && delta_canon.is_none() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "at least one of project.hmem or delta.safetensors must be targeted for checksum verification",
        ));
    }
    let cs_canon = std::fs::canonicalize(checksums_path).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "missing or unreadable checksums manifest '{}': {e}",
                checksums_path.display()
            ),
        )
    })?;
    enforce_bank_dir_containment(&cs_canon, checksums_path)?;
    let base_dir = cs_canon.parent().ok_or_else(|| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "invalid checksums manifest directory",
        )
    })?;
    let raw = std::fs::read_to_string(&cs_canon).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!("reading checksums.sha256: {e}"),
        )
    })?;

    let mut verified_files = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((expected, fname)) = trimmed.split_once("  ") else {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                format!("malformed line in checksums.sha256: '{trimmed}'"),
            ));
        };
        let fname = fname.trim();
        let expected = expected.trim();
        if fname.contains('/') || fname.contains('\\') || fname.contains("..") {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!("illegal filename '{fname}' in checksums.sha256"),
            ));
        }
        if !is_valid_sha256_hex(expected) {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                format!("invalid SHA-256 digest for '{fname}' in checksums.sha256"),
            ));
        }
        let target = base_dir.join(fname);
        let actual = sha256_file_hex(&target).map_err(|msg| {
            err_resp(StatusCode::UNPROCESSABLE_ENTITY, "qualification_error", msg)
        })?;
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                format!(
                    "artifact checksum mismatch for '{fname}': expected {expected}, got {actual}"
                ),
            ));
        }
        if let Ok(c) = std::fs::canonicalize(&target) {
            verified_files.insert(c, actual);
        }
    }

    if let Some(hc) = hmem_canon {
        if !verified_files.contains_key(hc) {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "checksums.sha256 does not cover the target project.hmem artifact",
            ));
        }
    }
    if let Some(dc) = delta_canon {
        if !verified_files.contains_key(dc) {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "checksums.sha256 does not cover the target delta.safetensors artifact",
            ));
        }
    }
    Ok(())
}

/// Standard RFC 2104 HMAC-SHA256 returning lowercase 64-char hex.
pub(crate) fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let mut h = Sha256::new();
        h.update(key);
        let digest = h.finalize();
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut i_pad = [0x36u8; BLOCK_SIZE];
    let mut o_pad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        i_pad[i] ^= k_block[i];
        o_pad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(i_pad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(o_pad);
    outer.update(inner_hash);
    hex::encode(outer.finalize())
}

/// Trusted evaluator HMAC signing key.
///
/// Authority separation invariant:
/// - Strictly requires a dedicated `ENGINE_EVALUATOR_SECRET` / `HANZO_EVALUATOR_SECRET`
///   (admin authentication flows exclusively through Hanzo IAM JWTs, never static tokens).
/// - Fails closed (`503`) whenever `ENGINE_EVALUATOR_SECRET` is unconfigured.
pub(crate) fn evaluator_signing_key() -> Result<String, (StatusCode, Json<Value>)> {
    if let Some(key) =
        hanzo_engine::engine_env_var("ENGINE_EVALUATOR_SECRET", "HANZO_EVALUATOR_SECRET")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|s| !s.is_empty())
    {
        return Ok(key);
    }
    Err(err_resp(
        StatusCode::SERVICE_UNAVAILABLE,
        "evaluator_unconfigured",
        "evaluator signing key (ENGINE_EVALUATOR_SECRET) is not configured; refusing unauthenticated receipts",
    ))
}

/// Compute a canonical lowercase 64-hex SHA-256 content digest for a single normalized example string.
pub fn example_content_sha256(text: &str) -> String {
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    sha256_bytes_hex(normalized.as_bytes())
}

/// Deterministically hash the sorted, deduplicated set of evaluation example SHA-256 digests into
/// an immutable `example_lineage_sha256` fingerprint.
pub fn compute_example_lineage_sha256(example_sha256s: &[String]) -> String {
    let mut sorted: Vec<String> = example_sha256s
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    sorted.sort();
    sorted.dedup();
    let mut h = Sha256::new();
    h.update(b"hanzo-eval-lineage-v1\n");
    for dig in &sorted {
        h.update(dig.as_bytes());
        h.update(b"\n");
    }
    hex::encode(h.finalize())
}

/// Canonical deterministic byte representation of all receipt identity, artifact, dataset manifest,
/// and example-lineage bindings. Both `receipt_sha256` and `evaluator_hmac_sha256` are
/// independently recomputed over this payload.
#[allow(clippy::too_many_arguments)]
pub fn canonical_eval_receipt_payload(
    rev: &str,
    project_id: &str,
    org_id: Option<&str>,
    namespace: &str,
    model_id: &str,
    base_model_sha256: &str,
    tokenizer_sha256: &str,
    compiler_id: &str,
    hmem_sha256: &str,
    delta_sha256: Option<&str>,
    eval_population: &str,
    eval_dataset_manifest_sha256: &str,
    example_lineage_sha256: &str,
    train_corpus_sha256: Option<&str>,
    example_overlap_count: usize,
    dev_recall_score: Option<f64>,
    decision: &str,
    passed: bool,
    engine_evaluated: bool,
    host_contention_invalidated: bool,
) -> String {
    format!(
        "hanzo-eval-receipt-v2\nrev={rev}\nproject_id={project_id}\norg_id={}\nnamespace={namespace}\nmodel_id={model_id}\nbase_model_sha256={}\ntokenizer_sha256={}\ncompiler_id={compiler_id}\nhmem_sha256={}\ndelta_sha256={}\neval_population={eval_population}\neval_dataset_manifest_sha256={}\nexample_lineage_sha256={}\ntrain_corpus_sha256={}\nexample_overlap_count={example_overlap_count}\ndev_recall_score={}\ndecision={}\npassed={passed}\nengine_evaluated={engine_evaluated}\nhost_contention_invalidated={host_contention_invalidated}\n",
        org_id.unwrap_or(""),
        base_model_sha256.to_ascii_lowercase(),
        tokenizer_sha256.to_ascii_lowercase(),
        hmem_sha256.to_ascii_lowercase(),
        delta_sha256.map(|s| s.to_ascii_lowercase()).unwrap_or_default(),
        eval_dataset_manifest_sha256.to_ascii_lowercase(),
        example_lineage_sha256.to_ascii_lowercase(),
        train_corpus_sha256
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default(),
        dev_recall_score
            .map(|v| format!("{v:.6}"))
            .unwrap_or_default(),
        decision.to_ascii_lowercase(),
    )
}

/// Issue an evaluator-authenticated [`AuthenticatedEvalReceipt`] signed with `evaluator_key`.
#[allow(clippy::too_many_arguments)]
pub fn issue_authenticated_eval_receipt(
    evaluator_key: &str,
    rev: &str,
    project_id: &str,
    org_id: Option<&str>,
    namespace: &str,
    model_id: &str,
    base_model_sha256: &str,
    tokenizer_sha256: &str,
    compiler_id: &str,
    hmem_sha256: &str,
    delta_sha256: Option<&str>,
    eval_population: &str,
    eval_dataset_manifest_sha256: &str,
    example_lineage_sha256: &str,
    train_corpus_sha256: Option<&str>,
    example_overlap_count: usize,
    dev_recall_score: Option<f64>,
    decision: &str,
    passed: bool,
    engine_evaluated: bool,
    host_contention_invalidated: bool,
) -> AuthenticatedEvalReceipt {
    let payload = canonical_eval_receipt_payload(
        rev,
        project_id,
        org_id,
        namespace,
        model_id,
        base_model_sha256,
        tokenizer_sha256,
        compiler_id,
        hmem_sha256,
        delta_sha256,
        eval_population,
        eval_dataset_manifest_sha256,
        example_lineage_sha256,
        train_corpus_sha256,
        example_overlap_count,
        dev_recall_score,
        decision,
        passed,
        engine_evaluated,
        host_contention_invalidated,
    );
    let receipt_sha256 = sha256_bytes_hex(payload.as_bytes());
    let evaluator_hmac_sha256 = hmac_sha256_hex(evaluator_key.as_bytes(), payload.as_bytes());
    AuthenticatedEvalReceipt {
        rev: rev.to_string(),
        project_id: project_id.to_string(),
        org_id: org_id.map(str::to_string),
        namespace: namespace.to_string(),
        model_id: model_id.to_string(),
        base_model_sha256: base_model_sha256.to_ascii_lowercase(),
        tokenizer_sha256: tokenizer_sha256.to_ascii_lowercase(),
        compiler_id: compiler_id.to_string(),
        hmem_sha256: hmem_sha256.to_ascii_lowercase(),
        delta_sha256: delta_sha256.map(|s| s.to_ascii_lowercase()),
        eval_population: eval_population.to_string(),
        eval_dataset_manifest_sha256: eval_dataset_manifest_sha256.to_ascii_lowercase(),
        example_lineage_sha256: example_lineage_sha256.to_ascii_lowercase(),
        train_corpus_sha256: train_corpus_sha256.map(|s| s.to_ascii_lowercase()),
        example_overlap_count,
        dev_recall_score,
        decision: decision.to_ascii_lowercase(),
        passed,
        engine_evaluated,
        host_contention_invalidated,
        receipt_sha256,
        evaluator_hmac_sha256,
    }
}

/// Expected live runtime, artifact, and training-lineage tuple independently verified against
/// `eval_receipt.json` (and optional on-disk `eval_dataset_manifest.json`).
pub(crate) struct ExpectedReceiptBinding<'a> {
    pub rev: &'a str,
    pub project_id: &'a str,
    pub org_id: Option<&'a str>,
    pub namespace: &'a str,
    pub model_id: &'a str,
    pub base_model_sha256: &'a str,
    pub tokenizer_sha256: &'a str,
    pub expected_compiler_id: Option<&'a str>,
    pub actual_hmem_sha256: Option<&'a str>,
    pub actual_delta_sha256: Option<&'a str>,
    pub expected_train_corpus_sha256: Option<&'a str>,
    pub train_example_hashes: &'a BTreeSet<String>,
    pub eval_manifest_path: Option<&'a Path>,
    pub require_manifest_file: bool,
}

fn is_contaminated_dev_population(pop: &str) -> bool {
    let lower = pop.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower.contains("dev_20")
        || lower.contains("20fact")
        || lower.contains("20_fact")
        || lower.contains("zen7_independent_eval_100")
        || lower.contains("dev_only")
}

fn is_non_release_classification(cls: &str) -> bool {
    let lower = cls.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "dev"
        || lower == "development"
        || lower == "dev_only"
        || lower == "training"
        || lower == "train"
        || lower.contains("dev_only")
        || lower.contains("development")
}

/// Server-side cryptographic, identity, manifest-hash, and example-lineage verification of
/// `eval_receipt.json` before authorizing production activation:
/// 1. Independently verifies HMAC-SHA256 authenticity against the dedicated trusted evaluator key.
/// 2. Independently recomputes `receipt_sha256` over the canonical v2 binding payload.
/// 3. Strictly binds `rev`, `project_id`, `org_id`, `namespace`, `model_id`, `base_model_sha256`,
///    `tokenizer_sha256`, `compiler_id`, actual recomputed `hmem_sha256`, actual recomputed
///    `delta_sha256`, immutable `eval_dataset_manifest_sha256`, `example_lineage_sha256`,
///    `train_corpus_sha256`, and `example_overlap_count == 0`.
/// 4. When `eval_dataset_manifest.json` is present (or explicitly provided), independently hashes
///    the manifest, verifies classification, recomputes `example_lineage_sha256`, and checks for
///    zero content-hash overlap against training examples so renamed/duplicated facts are caught.
pub(crate) fn verify_server_eval_receipt(
    receipt_path: &Path,
    expected: &ExpectedReceiptBinding<'_>,
) -> Result<(), (StatusCode, Json<Value>)> {
    let signing_key = evaluator_signing_key()?;
    let canon = std::fs::canonicalize(receipt_path).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "refusing activation without verified eval_receipt.json ('{}'): {e}",
                receipt_path.display()
            ),
        )
    })?;
    enforce_bank_dir_containment(&canon, receipt_path)?;
    let bytes = std::fs::read(&canon).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!("reading eval_receipt.json: {e}"),
        )
    })?;
    let receipt: AuthenticatedEvalReceipt = serde_json::from_slice(&bytes).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!("invalid or unauthenticated eval_receipt.json schema: {e}"),
        )
    })?;

    // 1. Verify EVERY identity and actual on-disk artifact digest matches.
    if receipt.rev != expected.rev {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "eval_receipt rev '{}' != requested '{}'",
                receipt.rev, expected.rev
            ),
        ));
    }
    if receipt.project_id != expected.project_id
        || receipt.org_id.as_deref() != expected.org_id
        || receipt.namespace != expected.namespace
    {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt project/org/namespace binding does not match activation target",
        ));
    }
    if receipt.model_id != expected.model_id
        || !receipt
            .base_model_sha256
            .eq_ignore_ascii_case(expected.base_model_sha256)
        || !receipt
            .tokenizer_sha256
            .eq_ignore_ascii_case(expected.tokenizer_sha256)
    {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt model_id/base_model_sha256/tokenizer_sha256 does not match live engine",
        ));
    }
    if receipt.compiler_id.trim().is_empty() {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt missing compiler_id binding",
        ));
    }
    if let Some(exp_compiler) = expected.expected_compiler_id {
        if receipt.compiler_id != exp_compiler {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                format!(
                    "eval_receipt compiler_id '{}' != artifact compiler '{}'",
                    receipt.compiler_id, exp_compiler
                ),
            ));
        }
    }
    match expected.actual_hmem_sha256 {
        Some(exp_hmem) => {
            if !receipt.hmem_sha256.eq_ignore_ascii_case(exp_hmem) {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    "eval_receipt hmem_sha256 does not match actual project.hmem bytes on disk",
                ));
            }
        }
        None => {
            if !receipt.hmem_sha256.trim().is_empty() {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    "eval_receipt binds a project.hmem digest, but activation is dense-only (no hmem_path)",
                ));
            }
        }
    }
    match (
        receipt.delta_sha256.as_deref(),
        expected.actual_delta_sha256,
    ) {
        (Some(r), Some(a)) if r.eq_ignore_ascii_case(a) => {}
        (None, None) => {}
        _ => {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "eval_receipt delta_sha256 does not match actual delta.safetensors bytes on disk",
            ));
        }
    }

    // 2. Bind evaluation population by immutable content hash & example lineage, not name alone.
    if !is_valid_sha256_hex(&receipt.eval_dataset_manifest_sha256) {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt missing valid 64-hex eval_dataset_manifest_sha256",
        ));
    }
    if !is_valid_sha256_hex(&receipt.example_lineage_sha256) {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt missing valid 64-hex example_lineage_sha256",
        ));
    }
    if receipt.example_overlap_count > 0 {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "refusing activation: evaluation dataset overlaps training examples (example_overlap_count={})",
                receipt.example_overlap_count
            ),
        ));
    }
    if let Some(exp_train_sha) = expected.expected_train_corpus_sha256 {
        let Some(ref rec_train_sha) = receipt.train_corpus_sha256 else {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "eval_receipt missing train_corpus_sha256 lineage binding for compiled artifact",
            ));
        };
        if !rec_train_sha.eq_ignore_ascii_case(exp_train_sha) {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "eval_receipt train_corpus_sha256 does not match artifact provenance corpus_sha256",
            ));
        }
        if receipt
            .eval_dataset_manifest_sha256
            .eq_ignore_ascii_case(exp_train_sha)
            || receipt
                .example_lineage_sha256
                .eq_ignore_ascii_case(exp_train_sha)
        {
            return Err(err_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                "qualification_error",
                "refusing activation: evaluation dataset content hash matches training corpus hash (renamed training set)",
            ));
        }
    }
    if is_contaminated_dev_population(&receipt.eval_population) {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "refusing activation: eval_population '{}' is missing or classified development-only",
                receipt.eval_population
            ),
        ));
    }

    // 3. Independently verify on-disk `eval_dataset_manifest.json` when present (or required).
    if let Some(manifest_path) = expected.eval_manifest_path {
        let exists = manifest_path.exists();
        if exists || expected.require_manifest_file {
            let m_canon = std::fs::canonicalize(manifest_path).map_err(|e| {
                err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    format!(
                        "missing or unreadable eval_dataset_manifest.json ('{}'): {e}",
                        manifest_path.display()
                    ),
                )
            })?;
            enforce_bank_dir_containment(&m_canon, manifest_path)?;
            let m_bytes = std::fs::read(&m_canon).map_err(|e| {
                err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    format!("reading eval_dataset_manifest.json: {e}"),
                )
            })?;
            let actual_manifest_sha = sha256_bytes_hex(&m_bytes);
            if !actual_manifest_sha.eq_ignore_ascii_case(&receipt.eval_dataset_manifest_sha256) {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    "eval_dataset_manifest.json SHA-256 does not match receipt eval_dataset_manifest_sha256",
                ));
            }
            let manifest: EvalDatasetManifest = serde_json::from_slice(&m_bytes).map_err(|e| {
                err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    format!("invalid eval_dataset_manifest.json schema: {e}"),
                )
            })?;
            if is_non_release_classification(&manifest.classification) {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    format!(
                        "refusing activation: eval_dataset_manifest classification '{}' is not eligible for release activation",
                        manifest.classification
                    ),
                ));
            }
            if manifest.example_sha256s.is_empty()
                || manifest
                    .example_sha256s
                    .iter()
                    .any(|h| !is_valid_sha256_hex(h))
            {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    "eval_dataset_manifest.json must list non-empty valid 64-hex example_sha256s",
                ));
            }
            let recomputed_lineage = compute_example_lineage_sha256(&manifest.example_sha256s);
            if !recomputed_lineage.eq_ignore_ascii_case(&receipt.example_lineage_sha256) {
                return Err(err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "qualification_error",
                    "eval_dataset_manifest example_lineage_sha256 mismatch against receipt",
                ));
            }
            if let Some(exp_train_sha) = expected.expected_train_corpus_sha256 {
                if let Some(ref dis) = manifest.disjoint_from_train_corpus_sha256 {
                    if !dis.eq_ignore_ascii_case(exp_train_sha) {
                        return Err(err_resp(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            "qualification_error",
                            "eval_dataset_manifest disjoint_from_train_corpus_sha256 does not match artifact training corpus",
                        ));
                    }
                }
            }
            if !expected.train_example_hashes.is_empty() {
                let overlap = manifest
                    .example_sha256s
                    .iter()
                    .filter(|h| {
                        expected
                            .train_example_hashes
                            .contains(&h.to_ascii_lowercase())
                    })
                    .count();
                if overlap > 0 {
                    return Err(err_resp(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "qualification_error",
                        format!(
                            "refusing activation: eval_dataset_manifest shares {overlap} duplicated/renamed example hash(es) with training corpus"
                        ),
                    ));
                }
            }
        }
    }

    if !receipt.passed
        || !receipt.decision.eq_ignore_ascii_case("passed")
        || receipt.host_contention_invalidated
    {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "refusing activation: eval_receipt decision='{}' passed={} host_contention_invalidated={}",
                receipt.decision, receipt.passed, receipt.host_contention_invalidated
            ),
        ));
    }
    if expected.actual_delta_sha256.is_some() && !receipt.engine_evaluated {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "refusing activation of delta.safetensors: structural-only receipt cannot authorize learned weights (engine_evaluated=false)",
        ));
    }

    // 4. Independently recompute canonical v2 receipt_sha256 AND evaluator_hmac_sha256!
    let canonical = canonical_eval_receipt_payload(
        &receipt.rev,
        &receipt.project_id,
        receipt.org_id.as_deref(),
        &receipt.namespace,
        &receipt.model_id,
        &receipt.base_model_sha256,
        &receipt.tokenizer_sha256,
        &receipt.compiler_id,
        &receipt.hmem_sha256,
        receipt.delta_sha256.as_deref(),
        &receipt.eval_population,
        &receipt.eval_dataset_manifest_sha256,
        &receipt.example_lineage_sha256,
        receipt.train_corpus_sha256.as_deref(),
        receipt.example_overlap_count,
        receipt.dev_recall_score,
        &receipt.decision,
        receipt.passed,
        receipt.engine_evaluated,
        receipt.host_contention_invalidated,
    );
    let expected_digest = sha256_bytes_hex(canonical.as_bytes());
    if !is_valid_sha256_hex(&receipt.receipt_sha256)
        || !constant_time_eq(
            receipt.receipt_sha256.to_ascii_lowercase().as_bytes(),
            expected_digest.as_bytes(),
        )
    {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt receipt_sha256 digest mismatch against canonical artifact payload",
        ));
    }
    let expected_hmac = hmac_sha256_hex(signing_key.as_bytes(), canonical.as_bytes());
    if !is_valid_sha256_hex(&receipt.evaluator_hmac_sha256)
        || !constant_time_eq(
            receipt
                .evaluator_hmac_sha256
                .to_ascii_lowercase()
                .as_bytes(),
            expected_hmac.as_bytes(),
        )
    {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "unauthenticated_receipt",
            "eval_receipt evaluator_hmac_sha256 failed authenticity verification",
        ));
    }
    Ok(())
}

/// Validate mandatory non-synthetic compatibility fingerprints across request, optional `.hmem`
/// provenance, and live Engine identity.
pub(crate) fn verify_compatibility_hashes_inner(
    model_id: &str,
    live_base: Option<&str>,
    live_tok: Option<&str>,
    req_base: Option<&str>,
    req_tok: Option<&str>,
    bank_provenance: Option<(Option<&str>, Option<&str>)>,
) -> Result<(String, String), (StatusCode, Json<Value>)> {
    let want_base = req_base
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "expected_base_model_sha256 is mandatory and must be a valid 64-hex SHA-256 digest",
            )
        })?;
    let want_tok = req_tok
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "expected_tokenizer_sha256 is mandatory and must be a valid 64-hex SHA-256 digest",
            )
        })?;

    if is_synthetic_placeholder_digest("base-model", model_id, want_base)
        || is_synthetic_placeholder_digest("tokenizer", model_id, want_tok)
    {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "refusing synthetic placeholder model/tokenizer compatibility hash",
        ));
    }

    let live_base = live_base
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            err_resp(
                StatusCode::CONFLICT,
                "compatibility_unverifiable",
                "live engine cannot verify base_model_sha256; refusing fail-closed activation",
            )
        })?;
    let live_tok = live_tok
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            err_resp(
                StatusCode::CONFLICT,
                "compatibility_unverifiable",
                "live engine cannot verify tokenizer_sha256; refusing fail-closed activation",
            )
        })?;

    if !live_base.eq_ignore_ascii_case(want_base) {
        return Err(err_resp(
            StatusCode::CONFLICT,
            "compatibility_mismatch",
            format!(
                "base_model_sha256 mismatch: revision expects '{want_base}', live engine has '{live_base}'"
            ),
        ));
    }
    if !live_tok.eq_ignore_ascii_case(want_tok) {
        return Err(err_resp(
            StatusCode::CONFLICT,
            "compatibility_mismatch",
            format!(
                "tokenizer_sha256 mismatch: revision expects '{want_tok}', live engine has '{live_tok}'"
            ),
        ));
    }
    if let Some((bank_base, bank_tok)) = bank_provenance {
        if let Some(bb) = bank_base.map(str::trim).filter(|s| !s.is_empty()) {
            if !bb.eq_ignore_ascii_case(live_base) {
                return Err(err_resp(
                    StatusCode::CONFLICT,
                    "compatibility_mismatch",
                    format!(
                        ".hmem provenance base_model_sha256 '{bb}' does not match live engine '{live_base}'"
                    ),
                ));
            }
        } else {
            return Err(err_resp(
                StatusCode::CONFLICT,
                "compatibility_unverifiable",
                ".hmem provenance is missing verified base_model_sha256",
            ));
        }
        if let Some(bt) = bank_tok.map(str::trim).filter(|s| !s.is_empty()) {
            if !bt.eq_ignore_ascii_case(live_tok) {
                return Err(err_resp(
                    StatusCode::CONFLICT,
                    "compatibility_mismatch",
                    format!(
                        ".hmem provenance tokenizer_sha256 '{bt}' does not match live engine '{live_tok}'"
                    ),
                ));
            }
        } else {
            return Err(err_resp(
                StatusCode::CONFLICT,
                "compatibility_unverifiable",
                ".hmem provenance is missing verified tokenizer_sha256",
            ));
        }
    }

    Ok((
        live_base.to_ascii_lowercase(),
        live_tok.to_ascii_lowercase(),
    ))
}

/// Validate mandatory non-synthetic compatibility fingerprints across request, `.hmem`, and live Engine.
pub(crate) fn verify_mandatory_compatibility_hashes(
    model_id: &str,
    live_base: Option<&str>,
    live_tok: Option<&str>,
    req_base: Option<&str>,
    req_tok: Option<&str>,
    bank_base: Option<&str>,
    bank_tok: Option<&str>,
) -> Result<(String, String), (StatusCode, Json<Value>)> {
    verify_compatibility_hashes_inner(
        model_id,
        live_base,
        live_tok,
        req_base,
        req_tok,
        Some((bank_base, bank_tok)),
    )
}

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn write_checksums_manifest(
    out_dir: &Path,
    entries: &BTreeMap<String, String>,
) -> Result<(), String> {
    let mut content = String::new();
    for (filename, digest) in entries {
        content.push_str(&format!("{digest}  {filename}\n"));
    }
    let path = out_dir.join(CHECKSUMS_FILE);
    std::fs::write(&path, content.as_bytes())
        .map_err(|e| format!("writing {}: {e}", path.display()))
}

/// The projects bound to the engine change what it answers whoever asks, so they are measured
/// into the identity: `project_binding` folds every binding and encoder, `project_delta` every
/// delta. Each is one digest over all tenants, so no tenant's id, count or delta is readable.
fn project_artifacts(all: &[ActiveProjectSummary]) -> Vec<hanzo_engine::ArtifactDigest> {
    use hanzo_engine::{ArtifactDigest, ArtifactRole};
    use sha2::{Digest, Sha256};
    let fold = |mut lines: Vec<String>, role, name: &str| {
        (!lines.is_empty()).then(|| {
            lines.sort();
            ArtifactDigest {
                role,
                name: name.to_string(),
                sha256: hex::encode(Sha256::digest(lines.join("\n").as_bytes())),
            }
        })
    };
    let bindings = all
        .iter()
        .map(|p| {
            format!(
                "{}\0{}\0{}\0{}\0{}\0{}",
                p.project_id,
                p.namespace,
                p.bank_id,
                p.revision,
                p.artifact_kind,
                p.jin_encoder_sha256.as_deref().unwrap_or("")
            )
        })
        .collect();
    let deltas = all.iter().filter_map(|p| p.delta_sha256.clone()).collect();
    [
        fold(bindings, ArtifactRole::Config, "project_binding"),
        fold(deltas, ArtifactRole::Adapter, "project_delta"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Model and tokenizer digests with sources, PLE fingerprint, and tenant-filtered bindings.
pub async fn learning_identity(
    State(state): ExtractedState,
    headers: HeaderMap,
    Query(query): Query<LearningIdentityQuery>,
) -> Result<Json<LearningIdentityResponse>, (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    let (identity, provenance) = state
        .learning_identity_with_provenance(query.model.as_deref())
        .await
        .map_err(|msg| {
            if msg.contains("no measured identity") {
                err_resp(StatusCode::CONFLICT, "unmeasured", msg)
            } else {
                err_resp(StatusCode::NOT_FOUND, "not_found", msg)
            }
        })?;

    let all_active: Vec<ActiveProjectSummary> = runtime()
        .read()
        .map(|g| {
            g.active_by_namespace
                .values()
                .map(|b| b.summary.clone())
                .collect()
        })
        .unwrap_or_default();
    let bound = project_artifacts(&all_active);
    let mut active_projects = filter_active_projects_for_caller(&headers, all_active).await;
    active_projects.sort_by(|a, b| a.namespace.cmp(&b.namespace));

    Ok(Json(LearningIdentityResponse {
        model_id: identity.model_id,
        loaded_models: identity.loaded_models,
        base_model_sha256: identity.base_model_sha256,
        tokenizer_sha256: identity.tokenizer_sha256,
        ple_supported: identity.ple_supported,
        ple_head_width: identity.ple_head_width,
        ple_hash_fingerprint: identity.ple_hash_fingerprint,
        engine_version: identity.engine_version,
        git_rev: identity.git_rev,
        git_dirty: identity.git_dirty,
        binary_sha256: identity.binary_sha256,
        identity_sha256: identity.identity_sha256,
        runtime_state: identity.runtime_state,
        adapter_sha256: identity.adapter_sha256,
        weights_sha256: identity.weights_sha256,
        weights_scheme: identity.weights_scheme,
        config_sha256: identity.config_sha256,
        chat_template_sha256: identity.chat_template_sha256,
        quantization: identity.quantization,
        artifacts: identity.artifacts.into_iter().chain(bound).collect(),
        provenance,
        active_projects,
    }))
}

/// POST `/v1/neural-edit` — Neural Edit (`engine:neural_edit`) DSL alias for
/// `/v1/learning/compile` defaulting to zero-double-load in-process weight-space editing.
pub async fn submit_neural_edit_job(
    state: ExtractedState,
    headers: HeaderMap,
    Json(mut req): Json<CompileProjectRequest>,
) -> Result<(StatusCode, Json<CompileJobSubmitted>), (StatusCode, Json<Value>)> {
    if req.tier == CompilerTier::Auto {
        req.tier = CompilerTier::Tier2Fitted;
    }
    submit_compile_job(state, headers, Json(req)).await
}

/// POST `/v1/learning/compile` — submit an asynchronous hierarchical compilation job (`202 Accepted`).
pub async fn submit_compile_job(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<CompileProjectRequest>,
) -> Result<(StatusCode, Json<CompileJobSubmitted>), (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    let project_id = req.project_id.trim().to_string();
    if !is_valid_project_id(&project_id) {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "project_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
        ));
    }
    let org_id = req
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_org(&headers));

    authorize_project_admin(&headers, org_id.as_deref(), &project_id).await?;

    if req.revision.trim().is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "revision must be non-empty",
        ));
    }
    if req.facts.is_empty() && req.experiences.is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "at least one verified fact or experience is required to compile",
        ));
    }

    let out_dir = validate_out_dir(&req.out_dir)?;
    let identity = state
        .learning_identity(req.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let job_uuid = uuid::Uuid::new_v4().simple().to_string();
    let job_id = format!(
        "job-{}-{}",
        &project_id[..project_id.len().min(16)],
        &job_uuid[..12]
    );
    let initial = CompileJobStatus {
        job_id: job_id.clone(),
        status: CompileJobState::Pending,
        project_id: project_id.clone(),
        org_id: org_id.clone(),
        revision: req.revision.clone(),
        receipt: None,
        error: None,
    };
    {
        let mut guard = runtime().write().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "lock poisoned",
            )
        })?;
        guard.jobs.insert(job_id.clone(), initial);
    }

    let mut req_bound = req;
    req_bound.org_id = org_id.clone();

    let tier_requested = req_bound.tier;
    let job_id_bg = job_id.clone();
    let project_id_bg = project_id.clone();
    let rev_bg = req_bound.revision.clone();
    let engine_bg = state.clone();
    tokio::spawn(async move {
        if let Ok(mut g) = runtime().write() {
            if let Some(j) = g.jobs.get_mut(&job_id_bg) {
                j.status = CompileJobState::Compiling;
            }
        }
        let outcome = run_compile_job_with_engine(
            Some(engine_bg),
            job_id_bg.clone(),
            req_bound,
            out_dir,
            identity,
        )
        .await;
        if let Ok(mut g) = runtime().write() {
            if let Some(j) = g.jobs.get_mut(&job_id_bg) {
                match outcome {
                    Ok(receipt) => {
                        j.status = CompileJobState::Compiled;
                        j.receipt = Some(receipt);
                        j.error = None;
                    }
                    Err(err) => {
                        j.status = CompileJobState::Failed;
                        j.error = Some(err);
                    }
                }
            }
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(CompileJobSubmitted {
            job_id,
            status: CompileJobState::Pending,
            project_id: project_id_bg,
            org_id,
            revision: rev_bg,
            tier_requested,
        }),
    ))
}

fn parse_prompt_answer_pair(project_id: &str, text: &str) -> Option<(String, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    for sep in [" => ", " -> ", " : "] {
        if let Some((lhs, rhs)) = trimmed.split_once(sep) {
            let q = lhs.trim();
            let a = rhs.trim();
            if !q.is_empty() && !a.is_empty() {
                return Some((q.to_string(), a.to_string()));
            }
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 4 {
        let split = (words.len() / 2).max(2);
        let prefix = words[..split].join(" ");
        let suffix = words[split..].join(" ");
        Some((
            format!("Project {project_id}: {prefix}"),
            format!(" {suffix}"),
        ))
    } else {
        Some((
            format!("Project {project_id} convention:"),
            format!(" {trimmed}"),
        ))
    }
}

fn extract_in_process_tier2_examples(
    project_id: &str,
    req: &CompileProjectRequest,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for f in &req.facts {
        if !f.train_prompts.is_empty() {
            for p in &f.train_prompts {
                if !p.trim().is_empty() && !f.text.trim().is_empty() {
                    pairs.push((p.trim().to_string(), f.text.trim().to_string()));
                }
            }
        } else if let Some(pair) = parse_prompt_answer_pair(project_id, &f.text) {
            pairs.push(pair);
        }
    }
    for e in &req.experiences {
        if let Some(pair) = parse_prompt_answer_pair(project_id, &e.summary) {
            pairs.push(pair);
        }
    }
    pairs
}

pub(crate) async fn run_compile_job(
    job_id: String,
    req: CompileProjectRequest,
    out_dir: PathBuf,
    identity: hanzo_engine::LearningModelIdentity,
) -> Result<CompilerReceipt, String> {
    run_compile_job_with_engine(None, job_id, req, out_dir, identity).await
}

pub(crate) async fn run_compile_job_with_engine(
    engine: Option<crate::types::SharedState>,
    job_id: String,
    req: CompileProjectRequest,
    out_dir: PathBuf,
    identity: hanzo_engine::LearningModelIdentity,
) -> Result<CompilerReceipt, String> {
    let t0 = Instant::now();
    let project_id = req.project_id.trim().to_string();
    let org_id = req
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let namespace = project_namespace(org_id.as_deref(), &project_id);
    let bank_id = if req.scope.starts_with("agent/") {
        let role = req.scope.trim_start_matches("agent/");
        format!("agent-{project_id}-{role}")
    } else {
        format!("project-{project_id}")
    };

    let head_width = identity.ple_head_width.max(256);
    let mut bank = MemoryBank::new(
        bank_id.clone(),
        namespace.clone(),
        head_width,
        RowQuant::Int8,
        MoDEGate::Constant { gain: 1.0 },
    );

    let corpus_digest = {
        let mut h = Sha256::new();
        for f in &req.facts {
            h.update(f.id.as_bytes());
            h.update(b"\0");
            h.update(f.text.as_bytes());
            h.update(b"\n");
        }
        for e in &req.experiences {
            h.update(e.id.as_bytes());
            h.update(b"\0");
            h.update(e.summary.as_bytes());
            h.update(b"\n");
        }
        hex::encode(h.finalize())
    };

    let created_at = now_rfc3339();
    bank.provenance = BankProvenance {
        source_repo: project_id.clone(),
        git_commit: req.git_rev.clone().unwrap_or_else(|| "unknown".to_string()),
        created_at_utc: created_at.clone(),
        compiler_version: format!("hanzo-engine-{}", identity.engine_version),
        entry_count: req.facts.len() + req.experiences.len(),
        collision_count: 0,
        notes: format!(
            "scope={} rev={} requested_tier={}",
            req.scope,
            req.revision,
            req.tier.as_str()
        ),
        model_arch: Some(identity.model_id.clone()),
        tokenizer_sha256: identity.tokenizer_sha256.clone(),
        tokenizer_mode: Some("verified".to_string()),
        ple_hash_fingerprint: identity.ple_hash_fingerprint.clone(),
        corpus_sha256: Some(corpus_digest.clone()),
        base_model_sha256: identity.base_model_sha256.clone(),
        project_id: Some(project_id.clone()),
    };

    // Tier 0 base: populate lossless symbol_index provenance.
    for fact in &req.facts {
        bank.symbol_index
            .insert(format!("fact:{}", fact.id), fact.text.clone());
    }
    for exp in &req.experiences {
        bank.symbol_index
            .insert(format!("exp:{}", exp.id), exp.summary.clone());
    }

    let mut tier_decision = None;
    let mut changed_memory_rows = 0usize;
    let mut changed_memory_row_bytes = 0u64;
    let mut tier2_artifacts = None;

    let tier_used = match req.tier {
        CompilerTier::Auto => {
            let policy_res = run_auto_tier_policy(
                &job_id,
                &mut bank,
                &req,
                &out_dir,
                &identity,
                Some(&corpus_digest),
            )?;
            tier_decision = Some(policy_res.decision_receipt);
            changed_memory_rows = policy_res.tier1_rows_written;
            changed_memory_row_bytes = policy_res.tier1_row_bytes;
            tier2_artifacts = policy_res.tier2_fit_artifacts;
            policy_res.selected_tier
        }
        CompilerTier::Tier0Evidence => {
            validate_disjoint_controls(&req)?;
            CompilerTier::Tier0Evidence
        }
        CompilerTier::Tier1Hmem => {
            validate_disjoint_controls(&req)?;
            let (rows, bytes) = populate_tier1_memory_rows(&mut bank, &req)?;
            changed_memory_rows = rows;
            changed_memory_row_bytes = bytes;
            CompilerTier::Tier1Hmem
        }
        CompilerTier::Tier2Fitted => {
            validate_disjoint_controls(&req)?;
            if let Some(fit) = req.tier2_fit.as_ref() {
                let (rows, bytes) = populate_tier1_memory_rows(&mut bank, &req)?;
                changed_memory_rows = rows;
                changed_memory_row_bytes = bytes;
                let art =
                    run_tier2_constrained_fit(fit, &out_dir, &identity, Some(&corpus_digest))?;
                if let Some(ref lr) = art.low_rank {
                    bank.value_proj_delta = Some(lr.clone());
                }
                tier2_artifacts = Some(art);
                CompilerTier::Tier2Fitted
            } else if let Some(ref engine_state) = engine {
                // Zero-double-load in-process Tier 2 Closed-Form Dual AlphaEdit (+ optional
                // persistent Woodbury RLS) directly on the already-resident Zen 7 weights!
                let examples = extract_in_process_tier2_examples(&project_id, &req);
                if examples.is_empty() {
                    return Err(
                        "in-process tier2_fitted produced zero trainable (prompt, answer) examples"
                            .to_string(),
                    );
                }
                let delta_out = out_dir.join(DELTA_SAFETENSORS_FILE);
                let woodbury_state =
                    if let Some(ref raw_wb) = req.woodbury_state {
                        let wb_path = PathBuf::from(raw_wb.trim());
                        for comp in wb_path.components() {
                            if matches!(comp, std::path::Component::ParentDir) {
                                return Err(
                                "woodbury_state must not contain '..' path traversal components"
                                    .to_string(),
                            );
                            }
                        }
                        let wb_parent = wb_path.parent().unwrap_or(&out_dir);
                        std::fs::create_dir_all(wb_parent).map_err(|e| {
                            format!("creating woodbury_state dir '{}': {e}", wb_parent.display())
                        })?;
                        let canon_parent = std::fs::canonicalize(wb_parent).map_err(|e| {
                            format!(
                                "canonicalizing woodbury_state dir '{}': {e}",
                                wb_parent.display()
                            )
                        })?;
                        enforce_bank_dir_containment(&canon_parent, wb_parent)
                            .map_err(|(_, body)| body.to_string())?;
                        Some(canon_parent.join(
                            wb_path.file_name().unwrap_or_else(|| {
                                std::ffi::OsStr::new("woodbury_state.safetensors")
                            }),
                        ))
                    } else {
                        None
                    };
                let anchor_prompts: Vec<String> = req
                    .controls
                    .iter()
                    .map(|c| c.prompt.clone())
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                let spec = hanzo_engine::zen7_tier2::InProcessTier2CompileSpec {
                    examples: examples.clone(),
                    anchor_prompts,
                    out_bundle: delta_out.clone(),
                    woodbury_state: woodbury_state.clone(),
                    max_rank: req.rank.unwrap_or(16),
                    encoding: hanzo_quant::FactorEncoding::Int8PerRow,
                    ridge_mu: req.ridge_mu.unwrap_or(1e-3),
                    null_threshold: 1e-3,
                    parent_base_sha256: identity.base_model_sha256.clone(),
                    base_model: Some(identity.model_id.clone()),
                    edit_layers: req.edit_layers,
                    target_opt_steps: req.steps,
                    target_margin: None,
                };
                let rep = engine_state
                    .compile_tier2_alphaedit(req.model.as_deref(), &spec)
                    .await?;
                if !delta_out.is_file() {
                    return Err(
                        "in-process tier2_fitted completed without writing delta.safetensors"
                            .to_string(),
                    );
                }
                let d_sha = sha256_file_hex(&delta_out)?;
                let d_bytes = std::fs::metadata(&delta_out)
                    .map(|m| m.len())
                    .map_err(|e| format!("stat {}: {e}", delta_out.display()))?;
                let tensors =
                    inspect_safetensors_tensors(&delta_out, identity.base_model_sha256.as_deref())?;
                if tensors.is_empty() {
                    return Err(
                        "in-process tier2_fitted delta.safetensors contains zero tensors"
                            .to_string(),
                    );
                }
                tier2_artifacts = Some(crate::learning_compiler::Tier2FitArtifacts {
                    low_rank: None,
                    delta_path: delta_out.display().to_string(),
                    delta_sha256: d_sha,
                    delta_bytes: d_bytes,
                    changed_tensors: tensors,
                    diagnostics: hanzo_engine::memory::solver::EditDiagnostics {
                        residual_before: rep.edit_residual_before,
                        residual_after: rep.edit_residual_after,
                        preservation_drift: rep.preservation_drift,
                        delta_frobenius: rep.delta_frobenius,
                    },
                    solver_used: hanzo_engine::NEURAL_EDIT_ID.to_string(),
                    kept_protected_dims: rep.kept_protected_dims,
                    rank: rep.effective_rank,
                    optimization_steps: rep.target_opt_steps_run,
                    target_final_ce: Some(rep.target_final_ce),
                    target_min_margin: Some(rep.target_min_margin),
                    applied_token_accuracy: Some(rep.applied_token_accuracy),
                    applied_min_margin: Some(rep.applied_min_margin),
                });
                CompilerTier::Tier2Fitted
            } else {
                return Err(
                    "tier2_fitted requires real model material (tier2_fit: target_module, base_weight, keys, values) or a live resident Zen 7 engine; refusing no-fit output".to_string()
                );
            }
        }
        CompilerTier::Tier3Autograd => {
            validate_disjoint_controls(&req)?;
            CompilerTier::Tier3Autograd
        }
    };

    bank.provenance.notes = format!(
        "scope={} rev={} tier={} rows={} fitted_delta={}",
        req.scope,
        req.revision,
        tier_used.as_str(),
        bank.rows.len(),
        bank.value_proj_delta.is_some()
    );

    let mut checksums = BTreeMap::new();
    let mut fitted_pre_residual = None;
    let mut fitted_residual = None;
    let mut fitted_control_drift = None;
    let mut fitted_rank = None;
    let mut fitted_solver = None;
    let mut fitted_kept_protected_dims = None;
    let mut fitted_target_final_ce = None;
    let mut fitted_target_min_margin = None;
    let mut fitted_applied_token_accuracy = None;
    let mut fitted_applied_min_margin = None;
    let mut actual_optimization_steps = 0usize;

    let (delta_path_str, delta_sha256, delta_bytes, changed_tensors) = match tier_used {
        CompilerTier::Tier0Evidence | CompilerTier::Tier1Hmem => (None, None, 0u64, Vec::new()),
        CompilerTier::Tier2Fitted => {
            let art = tier2_artifacts.ok_or_else(|| {
                "tier2_fitted completed without fitted delta artifacts; refusing no-fit receipt"
                    .to_string()
            })?;
            fitted_pre_residual = Some(art.diagnostics.residual_before);
            fitted_residual = Some(art.diagnostics.residual_after);
            fitted_control_drift = Some(art.diagnostics.preservation_drift);
            fitted_rank = Some(art.rank);
            fitted_solver = Some(art.solver_used);
            fitted_kept_protected_dims = Some(art.kept_protected_dims);
            fitted_target_final_ce = art.target_final_ce;
            fitted_target_min_margin = art.target_min_margin;
            fitted_applied_token_accuracy = art.applied_token_accuracy;
            fitted_applied_min_margin = art.applied_min_margin;
            actual_optimization_steps = art.optimization_steps;
            checksums.insert(DELTA_SAFETENSORS_FILE.to_string(), art.delta_sha256.clone());
            (
                Some(art.delta_path),
                Some(art.delta_sha256),
                art.delta_bytes,
                art.changed_tensors,
            )
        }
        CompilerTier::Tier3Autograd => {
            let bin = std::env::var("HANZO_SEMANTIC_COMPILER_BIN")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "tier3_autograd requested but HANZO_SEMANTIC_COMPILER_BIN is not configured; refusing to emit placeholder tensors".to_string()
                })?;
            if let Some(ref manifest) = req.tier3_manifest {
                let budget = hanzo_engine::memory::Tier3Budget {
                    max_steps: req.tier3_max_steps.or(req.steps).unwrap_or(16).max(1),
                    ..hanzo_engine::memory::Tier3Budget::default()
                };
                manifest
                    .validate(&budget)
                    .map_err(|e| format!("tier3_autograd manifest rejected: {e}"))?;
            }
            let gguf = std::env::var("HANZO_SEMANTIC_COMPILER_GGUF")
                .ok()
                .filter(|s| !s.trim().is_empty());
            let ple_gguf = std::env::var("HANZO_SEMANTIC_COMPILER_PLE_GGUF")
                .ok()
                .filter(|s| !s.trim().is_empty());
            let model_dir = std::env::var("HANZO_SEMANTIC_COMPILER_MODEL_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty());
            let tokenizer = std::env::var("HANZO_SEMANTIC_COMPILER_TOKENIZER")
                .or_else(|_| std::env::var("HANZO_TOKENIZER_PATH"))
                .ok()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "tier3_autograd requires HANZO_SEMANTIC_COMPILER_TOKENIZER or HANZO_TOKENIZER_PATH".to_string()
                })?;

            let corpus_path = out_dir.join("compile_corpus.json");
            let corpus_json = build_tier3_corpus_json(
                &project_id,
                bank.provenance.corpus_sha256.as_deref(),
                &req,
            )?;
            std::fs::write(
                &corpus_path,
                serde_json::to_vec_pretty(&corpus_json).map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("writing compile_corpus.json: {e}"))?;

            let steps = req.steps.unwrap_or(16);
            let delta_out = out_dir.join(DELTA_SAFETENSORS_FILE);
            let mut cmd = tokio::process::Command::new(&bin);
            if let Some(g) = gguf {
                cmd.arg("--gguf").arg(g);
                if let Some(p) = ple_gguf {
                    cmd.arg("--ple-gguf").arg(p);
                }
            } else if let Some(d) = model_dir {
                cmd.arg("--model-dir").arg(d);
            } else {
                return Err(
                    "tier3_autograd requires HANZO_SEMANTIC_COMPILER_GGUF or HANZO_SEMANTIC_COMPILER_MODEL_DIR"
                        .to_string(),
                );
            }
            cmd.arg("--tokenizer")
                .arg(tokenizer)
                .arg("--corpus")
                .arg(&corpus_path)
                .arg("--out-bundle")
                .arg(&delta_out)
                .arg("--encoding")
                .arg("int8")
                .arg("--steps")
                .arg(steps.to_string())
                .arg("--rank")
                .arg(req.rank.unwrap_or(16).to_string());
            if let Some(ref base_sha) = identity.base_model_sha256 {
                cmd.arg("--parent-base-sha256").arg(base_sha);
            }

            let out = cmd
                .output()
                .await
                .map_err(|e| format!("failed to launch semantic compiler '{bin}': {e}"))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "zen7_semantic_compiler exited with {}: {}",
                    out.status,
                    stderr.chars().take(600).collect::<String>()
                ));
            }
            if !delta_out.is_file() {
                return Err(
                    "zen7_semantic_compiler succeeded but did not produce delta.safetensors"
                        .to_string(),
                );
            }
            let d_sha = sha256_file_hex(&delta_out)?;
            let d_bytes = std::fs::metadata(&delta_out)
                .map(|m| m.len())
                .map_err(|e| format!("stat delta.safetensors: {e}"))?;
            let tensors =
                inspect_safetensors_tensors(&delta_out, identity.base_model_sha256.as_deref())?;
            if tensors.is_empty() {
                return Err("compiled delta.safetensors contains zero tensors".to_string());
            }
            actual_optimization_steps = steps;
            checksums.insert(DELTA_SAFETENSORS_FILE.to_string(), d_sha.clone());
            (
                Some(delta_out.display().to_string()),
                Some(d_sha),
                d_bytes,
                tensors,
            )
        }
        CompilerTier::Auto => unreachable!(),
    };

    // Persist `project.hmem` AFTER all tier mutations (rows + fitted value_proj_delta) so the
    // on-disk bytes and `hmem_sha256` match the final compiled bank exactly.
    let hmem_path = out_dir.join(PROJECT_HMEM_FILE);
    bank.save_hmem(&hmem_path)
        .map_err(|e| format!("failed to write {}: {e}", hmem_path.display()))?;
    let hmem_bytes = std::fs::metadata(&hmem_path)
        .map(|m| m.len())
        .map_err(|e| format!("stat {}: {e}", hmem_path.display()))?;
    let hmem_sha256 = sha256_file_hex(&hmem_path)?;
    checksums.insert(PROJECT_HMEM_FILE.to_string(), hmem_sha256.clone());

    let compiler_version = format!("hanzo-engine-{}", identity.engine_version);
    let mut eval_receipt_path = None;
    let mut eval_manifest_path = None;
    let mut eval_passed = None;
    let mut eval_train_token_accuracy = None;
    let mut eval_control_retention = None;
    let mut eval_max_control_logit_drift = None;
    let mut eval_note = None;

    // For live in-process Neural Edit (`Tier2Fitted` with a resident engine), immediately run
    // real isolated forward-pass verification on the exported `delta.safetensors` and — when
    // `ENGINE_EVALUATOR_SECRET` is configured and verification passes — issue an authenticated
    // `eval_dataset_manifest.json` + `eval_receipt.json` so production activation succeeds cleanly.
    if tier_used == CompilerTier::Tier2Fitted {
        if let (Some(ref engine_state), Some(ref d_path_str), Some(ref d_sha)) = (
            engine.as_ref(),
            delta_path_str.as_ref(),
            delta_sha256.as_ref(),
        ) {
            let train_examples = extract_in_process_tier2_examples(&project_id, &req);
            let (heldout_prompts, control_prompts) =
                build_disjoint_eval_prompts(&project_id, &req, &bank);
            let eval_spec = hanzo_engine::zen7_tier2::Tier2DeltaEvalSpec {
                bundle_path: PathBuf::from(d_path_str),
                train_examples,
                heldout_prompts: heldout_prompts.clone(),
                control_prompts: control_prompts.clone(),
            };
            match engine_state
                .evaluate_tier2_delta(req.model.as_deref(), &eval_spec)
                .await
            {
                Ok(eval_rep) => {
                    eval_passed = Some(eval_rep.passed);
                    eval_train_token_accuracy = Some(eval_rep.train_token_accuracy);
                    eval_control_retention = Some(eval_rep.control_argmax_retention);
                    eval_max_control_logit_drift = Some(eval_rep.control_max_logit_drift);
                    if eval_rep.passed {
                        match issue_and_write_engine_eval_receipt(
                            &out_dir,
                            &req.revision,
                            &project_id,
                            org_id.as_deref(),
                            &namespace,
                            &identity,
                            &compiler_version,
                            &hmem_sha256,
                            Some(d_sha.as_str()),
                            Some(&corpus_digest),
                            &heldout_prompts,
                            &control_prompts,
                            &bank,
                            Some(eval_rep.train_token_accuracy),
                            true,
                        ) {
                            Ok((manifest_p, manifest_sha, receipt_p, receipt_sha)) => {
                                checksums
                                    .insert(EVAL_DATASET_MANIFEST_FILE.to_string(), manifest_sha);
                                checksums.insert(EVAL_RECEIPT_FILE.to_string(), receipt_sha);
                                eval_manifest_path = Some(manifest_p.display().to_string());
                                eval_receipt_path = Some(receipt_p.display().to_string());
                            }
                            Err(reason) => {
                                eval_note = Some(reason);
                            }
                        }
                    } else {
                        eval_note = Some(format!(
                            "live engine verification did not pass activation gate (train_token_accuracy={:.3}, train_min_margin={:.3}, control_retention={:.3}, control_max_logit_drift={:.4}); eval_receipt.json not issued",
                            eval_rep.train_token_accuracy,
                            eval_rep.train_min_margin,
                            eval_rep.control_argmax_retention,
                            eval_rep.control_max_logit_drift
                        ));
                    }
                }
                Err(err) => {
                    eval_note = Some(format!("in-engine evaluation skipped: {err}"));
                }
            }
        }
    }

    let receipt = CompilerReceipt {
        schema_version: 1,
        job_id,
        project_id,
        org_id,
        namespace,
        bank_id,
        revision: req.revision,
        tier_used,
        model_id: identity.model_id,
        base_model_sha256: identity.base_model_sha256,
        tokenizer_sha256: identity.tokenizer_sha256,
        ple_hash_fingerprint: identity.ple_hash_fingerprint,
        compiler_version,
        compiler_git_rev: identity.git_rev,
        fact_count: req.facts.len(),
        experience_count: req.experiences.len(),
        hmem_path: hmem_path.display().to_string(),
        hmem_sha256,
        hmem_bytes,
        delta_path: delta_path_str,
        delta_sha256,
        delta_bytes,
        changed_tensors,
        indexed_symbol_count: bank.symbol_index.len(),
        changed_memory_rows,
        changed_memory_row_bytes,
        fitted_value_proj_delta: bank.value_proj_delta.is_some(),
        fitted_pre_residual,
        fitted_residual,
        fitted_control_drift,
        fitted_rank,
        fitted_solver,
        fitted_kept_protected_dims,
        fitted_target_final_ce,
        fitted_target_min_margin,
        fitted_applied_token_accuracy,
        fitted_applied_min_margin,
        actual_optimization_steps,
        inference_recurrence_passes: 1,
        eval_receipt_path,
        eval_manifest_path,
        eval_passed,
        eval_train_token_accuracy,
        eval_control_retention,
        eval_max_control_logit_drift,
        eval_note,
        tier_decision,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        created_at,
    };

    let receipt_bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    let receipt_path = out_dir.join(COMPILER_RECEIPT_FILE);
    std::fs::write(&receipt_path, &receipt_bytes)
        .map_err(|e| format!("writing compiler_receipt.json: {e}"))?;
    checksums.insert(
        COMPILER_RECEIPT_FILE.to_string(),
        sha256_bytes_hex(&receipt_bytes),
    );
    write_checksums_manifest(&out_dir, &checksums)?;

    Ok(receipt)
}

/// GET `/v1/learning/jobs/{job_id}` — authenticated, owner-scoped job status inspection.
pub async fn get_compile_job(
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<CompileJobStatus>, (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    authorize_memory_admin(&headers).await?;

    let job = {
        let guard = runtime().read().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "learning runtime lock poisoned",
            )
        })?;
        guard.jobs.get(&job_id).cloned()
    };

    let Some(job) = job else {
        return Err(err_resp(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("compile job '{job_id}' not found"),
        ));
    };

    authorize_project_admin(&headers, job.org_id.as_deref(), &job.project_id).await?;
    Ok(Json(job))
}

/// Build strictly disjoint held-out prompts and control prompts for live in-engine evaluation,
/// guaranteeing zero content-hash overlap with training facts (`bank.symbol_index`) or
/// `train_prompts`.
fn build_disjoint_eval_prompts(
    project_id: &str,
    req: &CompileProjectRequest,
    bank: &MemoryBank,
) -> (Vec<String>, Vec<String>) {
    let mut forbidden: BTreeSet<String> = bank
        .symbol_index
        .values()
        .map(|v| example_content_sha256(v))
        .collect();
    for f in &req.facts {
        forbidden.insert(example_content_sha256(&f.text));
        for tp in &f.train_prompts {
            forbidden.insert(example_content_sha256(tp));
        }
    }
    for e in &req.experiences {
        forbidden.insert(example_content_sha256(&e.summary));
    }

    let mut heldout = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push_disjoint = |bucket: &mut Vec<String>, text: String| {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let h = example_content_sha256(trimmed);
        if !forbidden.contains(&h) && seen.insert(h) {
            bucket.push(trimmed.to_string());
        }
    };

    for f in &req.facts {
        for hp in f.heldout_en.iter().chain(f.heldout_multilingual.iter()) {
            push_disjoint(&mut heldout, hp.clone());
        }
    }
    for p in &req.selection_probes {
        push_disjoint(&mut heldout, p.prompt.clone());
    }
    if heldout.is_empty() {
        for f in &req.facts {
            push_disjoint(
                &mut heldout,
                format!(
                    "In project {project_id}, what verified rule is recorded under reference {}?",
                    f.id
                ),
            );
        }
    }

    let mut controls = Vec::new();
    for c in &req.controls {
        push_disjoint(&mut controls, c.prompt.clone());
    }
    if controls.is_empty() {
        for anchor in hanzo_engine::zen7_tier2::EXPANDED_ANCHOR_PROMPTS
            .iter()
            .take(4)
        {
            push_disjoint(&mut controls, (*anchor).to_string());
        }
    }
    (heldout, controls)
}

/// Write an immutable `eval_dataset_manifest.json` (with 0 training-example overlap) and an
/// HMAC-SHA256-authenticated `eval_receipt.json` (`engine_evaluated = true`) into `out_dir`.
/// Fails closed with a clear actionable reason when `ENGINE_EVALUATOR_SECRET` is unconfigured or
/// compatibility hashes are missing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn issue_and_write_engine_eval_receipt(
    out_dir: &Path,
    revision: &str,
    project_id: &str,
    org_id: Option<&str>,
    namespace: &str,
    identity: &hanzo_engine::LearningModelIdentity,
    compiler_id: &str,
    hmem_sha256: &str,
    delta_sha256: Option<&str>,
    train_corpus_sha256: Option<&str>,
    heldout_prompts: &[String],
    control_prompts: &[String],
    bank: &MemoryBank,
    dev_recall_score: Option<f64>,
    passed: bool,
) -> Result<(PathBuf, String, PathBuf, String), String> {
    let signing_key = evaluator_signing_key().map_err(|_| {
        "in-engine evaluation passed, but eval_receipt.json was not written because ENGINE_EVALUATOR_SECRET is not configured; set ENGINE_EVALUATOR_SECRET and re-run /v1/neural-edit or POST /v1/learning/evaluate to issue a signed receipt for production activation".to_string()
    })?;
    let base_sha = identity
        .base_model_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            "eval_receipt.json not written: live engine identity has no verified 64-hex base_model_sha256"
                .to_string()
        })?;
    let tok_sha = identity
        .tokenizer_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| is_valid_sha256_hex(s))
        .ok_or_else(|| {
            "eval_receipt.json not written: live engine identity has no verified 64-hex tokenizer_sha256"
                .to_string()
        })?;

    let train_hashes: BTreeSet<String> = bank
        .symbol_index
        .values()
        .map(|v| example_content_sha256(v))
        .collect();
    let mut example_sha256s: Vec<String> = heldout_prompts
        .iter()
        .chain(control_prompts.iter())
        .map(|s| example_content_sha256(s))
        .filter(|h| !train_hashes.contains(h))
        .collect();
    example_sha256s.sort();
    example_sha256s.dedup();
    if example_sha256s.is_empty() {
        return Err(
            "eval_receipt.json not written: zero disjoint held-out or control evaluation examples available"
                .to_string(),
        );
    }
    let example_lineage_sha256 = compute_example_lineage_sha256(&example_sha256s);
    let manifest = EvalDatasetManifest {
        schema_version: 1,
        dataset_id: format!("neural-edit-{project_id}-{revision}"),
        classification: "project_independent".to_string(),
        example_sha256s,
        disjoint_from_train_corpus_sha256: train_corpus_sha256.map(|s| s.to_ascii_lowercase()),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("serializing eval_dataset_manifest.json: {e}"))?;
    let manifest_path = out_dir.join(EVAL_DATASET_MANIFEST_FILE);
    std::fs::write(&manifest_path, &manifest_bytes)
        .map_err(|e| format!("writing {}: {e}", manifest_path.display()))?;
    let manifest_sha256 = sha256_bytes_hex(&manifest_bytes);

    let decision = if passed { "passed" } else { "failed" };
    let receipt = issue_authenticated_eval_receipt(
        &signing_key,
        revision,
        project_id,
        org_id,
        namespace,
        &identity.model_id,
        base_sha,
        tok_sha,
        compiler_id,
        hmem_sha256,
        delta_sha256,
        "project_independent_neural_edit",
        &manifest_sha256,
        &example_lineage_sha256,
        train_corpus_sha256,
        0,
        dev_recall_score,
        decision,
        passed,
        true,
        false,
    );
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)
        .map_err(|e| format!("serializing eval_receipt.json: {e}"))?;
    let receipt_path = out_dir.join(EVAL_RECEIPT_FILE);
    std::fs::write(&receipt_path, &receipt_bytes)
        .map_err(|e| format!("writing {}: {e}", receipt_path.display()))?;
    let receipt_sha256 = sha256_bytes_hex(&receipt_bytes);
    Ok((manifest_path, manifest_sha256, receipt_path, receipt_sha256))
}

#[derive(Debug, Clone, Deserialize)]
pub struct EvaluateProjectRequest {
    pub project_id: String,
    #[serde(default)]
    pub org_id: Option<String>,
    pub revision: String,
    #[serde(default)]
    pub model: Option<String>,
    /// Artifact directory containing `delta.safetensors` and `project.hmem` (or `out_dir`).
    pub out_dir: String,
    /// Supervised `(prompt, answer)` training pairs to verify recall against the mounted delta.
    #[serde(default)]
    pub facts: Vec<CompileFactInput>,
    /// Optional explicit disjoint held-out prompts (falls back to `facts[*].heldout_en` or derived).
    #[serde(default)]
    pub heldout_prompts: Vec<String>,
    /// Optional explicit disjoint control prompts (defaults to representative anchor prompts).
    #[serde(default)]
    pub controls: Vec<CompileControlInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluateProjectResponse {
    pub passed: bool,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub revision: String,
    pub model_id: String,
    pub train_token_accuracy: f64,
    pub train_min_margin: f32,
    pub train_positions_evaluated: usize,
    pub heldout_prompts_evaluated: usize,
    pub heldout_mean_logit_shift: f64,
    pub control_prompts_evaluated: usize,
    pub control_argmax_retention: f64,
    pub control_max_logit_drift: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_receipt_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_manifest_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// POST `/v1/learning/evaluate` — run live in-engine behavioral verification of a compiled Neural
/// Edit artifact (`delta.safetensors` + `project.hmem`) and issue an HMAC-signed `eval_receipt.json`
/// + `eval_dataset_manifest.json` (when `ENGINE_EVALUATOR_SECRET` is configured and gates pass).
pub async fn evaluate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<EvaluateProjectRequest>,
) -> Result<Json<EvaluateProjectResponse>, (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    let project_id = req.project_id.trim().to_string();
    if !is_valid_project_id(&project_id) {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "project_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
        ));
    }
    if req.revision.trim().is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "revision must be non-empty",
        ));
    }
    let org_id = req
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_org(&headers));
    authorize_project_admin(&headers, org_id.as_deref(), &project_id).await?;

    let out_dir = validate_out_dir(&req.out_dir)?;
    let delta_path = out_dir.join(DELTA_SAFETENSORS_FILE);
    let hmem_path = out_dir.join(PROJECT_HMEM_FILE);
    if !delta_path.is_file() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("missing delta artifact '{}'", delta_path.display()),
        ));
    }
    if !hmem_path.is_file() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("missing .hmem artifact '{}'", hmem_path.display()),
        ));
    }
    let bank = MemoryBank::load_hmem(&hmem_path).map_err(|e| {
        err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("invalid .hmem bank '{}': {e}", hmem_path.display()),
        )
    })?;
    let namespace = project_namespace(org_id.as_deref(), &project_id);
    if bank.namespace != namespace {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "forbidden",
            format!(
                "bank namespace '{}' does not match authorized project namespace '{namespace}'",
                bank.namespace
            ),
        ));
    }

    let identity = state
        .learning_identity(req.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let mut synth_compile = CompileProjectRequest {
        project_id: project_id.clone(),
        org_id: org_id.clone(),
        revision: req.revision.clone(),
        facts: req.facts.clone(),
        controls: req.controls.clone(),
        ..Default::default()
    };
    if synth_compile.facts.is_empty() {
        for (k, v) in &bank.symbol_index {
            synth_compile.facts.push(CompileFactInput {
                id: k.trim_start_matches("fact:").to_string(),
                text: v.clone(),
                ..Default::default()
            });
        }
    }
    let train_examples = extract_in_process_tier2_examples(&project_id, &synth_compile);
    let (mut heldout_prompts, control_prompts) =
        build_disjoint_eval_prompts(&project_id, &synth_compile, &bank);
    if !req.heldout_prompts.is_empty() {
        let train_hashes: BTreeSet<String> = bank
            .symbol_index
            .values()
            .map(|v| example_content_sha256(v))
            .collect();
        heldout_prompts = req
            .heldout_prompts
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !train_hashes.contains(&example_content_sha256(s)))
            .collect();
    }

    let eval_spec = hanzo_engine::zen7_tier2::Tier2DeltaEvalSpec {
        bundle_path: delta_path.clone(),
        train_examples,
        heldout_prompts: heldout_prompts.clone(),
        control_prompts: control_prompts.clone(),
    };
    let eval_rep = state
        .evaluate_tier2_delta(req.model.as_deref(), &eval_spec)
        .await
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, "evaluation_error", e))?;

    let hmem_sha256 = sha256_file_hex(&hmem_path)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e))?;
    let delta_sha256 = sha256_file_hex(&delta_path)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e))?;
    let compiler_id = if !bank.provenance.compiler_version.trim().is_empty() {
        bank.provenance.compiler_version.clone()
    } else {
        format!("hanzo-engine-{}", identity.engine_version)
    };

    let mut eval_receipt_path = None;
    let mut eval_manifest_path = None;
    let mut note = None;
    if eval_rep.passed {
        match issue_and_write_engine_eval_receipt(
            &out_dir,
            req.revision.trim(),
            &project_id,
            org_id.as_deref(),
            &namespace,
            &identity,
            &compiler_id,
            &hmem_sha256,
            Some(&delta_sha256),
            bank.provenance.corpus_sha256.as_deref(),
            &heldout_prompts,
            &control_prompts,
            &bank,
            Some(eval_rep.train_token_accuracy),
            true,
        ) {
            Ok((mp, _, rp, _)) => {
                eval_manifest_path = Some(mp.display().to_string());
                eval_receipt_path = Some(rp.display().to_string());
            }
            Err(reason) => {
                note = Some(reason);
            }
        }
    } else {
        note = Some(format!(
            "evaluation failed activation gate (train_token_accuracy={:.3}, train_min_margin={:.3}, control_retention={:.3})",
            eval_rep.train_token_accuracy,
            eval_rep.train_min_margin,
            eval_rep.control_argmax_retention
        ));
    }

    Ok(Json(EvaluateProjectResponse {
        passed: eval_rep.passed,
        project_id,
        org_id,
        revision: req.revision,
        model_id: identity.model_id,
        train_token_accuracy: eval_rep.train_token_accuracy,
        train_min_margin: eval_rep.train_min_margin,
        train_positions_evaluated: eval_rep.train_positions_evaluated,
        heldout_prompts_evaluated: eval_rep.heldout_prompts_evaluated,
        heldout_mean_logit_shift: eval_rep.heldout_mean_logit_shift,
        control_prompts_evaluated: eval_rep.control_prompts_evaluated,
        control_argmax_retention: eval_rep.control_argmax_retention,
        control_max_logit_drift: eval_rep.control_max_logit_drift,
        eval_receipt_path,
        eval_manifest_path,
        note,
    }))
}

struct ValidatedActivationArtifacts {
    artifact_kind: &'static str,
    verified_base_sha: String,
    verified_tok_sha: String,
    server_receipt_verified: bool,
    loaded_hmem: Option<(PathBuf, MemoryBank, String)>,
    validated_delta: Option<(
        PathBuf,
        String,
        String,
        hanzo_engine::zen7::CompressedDeltaSpec,
    )>,
    jin_encoder: Option<Arc<JinProjectedEncoder>>,
    retrieval_mode: RetrievalMode,
}

/// Validate all activation artifacts (`.hmem` bank and/or dense `CompressedDeltaBundle`),
/// compatibility hashes, optional `delta_sha256`, `checksums.sha256`, and evaluator-authenticated
/// `eval_receipt.json` strictly BEFORE any runtime mutation.
fn validate_activation_artifacts(
    req: &ActivateProjectRequest,
    project_id: &str,
    org_id: Option<&str>,
    prod_ns: &str,
    eval_probe_id: Option<&str>,
    identity: &hanzo_engine::LearningModelIdentity,
) -> Result<ValidatedActivationArtifacts, (StatusCode, Json<Value>)> {
    let hmem_path_opt = req
        .hmem_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let delta_path_opt = req
        .delta_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let requested_delta_sha = req
        .delta_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if hmem_path_opt.is_none() && delta_path_opt.is_none() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "at least one of hmem_path or delta_path must be provided",
        ));
    }
    if delta_path_opt.is_none() && requested_delta_sha.is_some() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "delta_sha256 cannot be specified without delta_path",
        ));
    }

    let artifact_kind = match (hmem_path_opt.is_some(), delta_path_opt.is_some()) {
        (false, true) => ARTIFACT_KIND_COMPRESSED_DELTA,
        (true, false) => ARTIFACT_KIND_HMEM,
        (true, true) => ARTIFACT_KIND_HYBRID,
        (false, false) => unreachable!(),
    };

    // 1. Validate & load optional `.hmem` BEFORE any runtime mutation.
    let loaded_hmem = if let Some(raw_hmem) = hmem_path_opt {
        let hmem_canon = validate_mount_path(raw_hmem)?;
        let bank = MemoryBank::load_hmem(&hmem_canon).map_err(|e| {
            err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid .hmem bank '{}': {e}", hmem_canon.display()),
            )
        })?;
        if bank.namespace != prod_ns {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "refusing cross-project activation: bank namespace '{}' does not match authorized project namespace '{}'",
                    bank.namespace, prod_ns
                ),
            ));
        }
        let actual_hmem_sha = sha256_file_hex(&hmem_canon)
            .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg))?;
        Some((hmem_canon, bank, actual_hmem_sha))
    } else {
        None
    };

    // 2. Enforce MANDATORY verified base_model_sha256 + tokenizer_sha256 across request,
    //    optional `.hmem` provenance, and live Engine identity.
    let bank_provenance = loaded_hmem.as_ref().map(|(_, bank, _)| {
        (
            bank.provenance.base_model_sha256.as_deref(),
            bank.provenance.tokenizer_sha256.as_deref(),
        )
    });
    let (verified_base_sha, verified_tok_sha) = verify_compatibility_hashes_inner(
        &identity.model_id,
        identity.base_model_sha256.as_deref(),
        identity.tokenizer_sha256.as_deref(),
        req.expected_base_model_sha256.as_deref(),
        req.expected_tokenizer_sha256.as_deref(),
        bank_provenance,
    )?;

    // 3. Validate optional `delta.safetensors` BEFORE any runtime mutation.
    let validated_delta = if let Some(raw_delta) = delta_path_opt {
        let delta_canon = validate_delta_path(raw_delta)?;
        let tensors =
            inspect_safetensors_tensors(&delta_canon, Some(&verified_base_sha)).map_err(|msg| {
                if msg.contains("parent_base_sha256") {
                    err_resp(StatusCode::CONFLICT, "compatibility_mismatch", msg)
                } else {
                    err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
                }
            })?;
        if tensors.is_empty() {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "delta.safetensors contains zero tensors",
            ));
        }
        let actual_delta_sha = sha256_file_hex(&delta_canon)
            .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg))?;
        if let Some(expected_delta_sha) = requested_delta_sha {
            if !actual_delta_sha.eq_ignore_ascii_case(expected_delta_sha) {
                return Err(err_resp(
                    StatusCode::CONFLICT,
                    "delta_sha256_mismatch",
                    format!(
                        "delta_sha256 mismatch: expected '{expected_delta_sha}', actual '{actual_delta_sha}'"
                    ),
                ));
            }
        }
        let sku = match eval_probe_id {
            Some(pid) => eval_probe_delta_sku(pid, org_id, project_id, req.revision.trim()),
            None => project_delta_sku(org_id, project_id, req.revision.trim()),
        };
        let spec = hanzo_engine::zen7::CompressedDeltaSpec::from_path(sku.clone(), &delta_canon)
            .map_err(|e| {
                err_resp(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!(
                        "invalid CompressedDeltaBundle '{}': {e}",
                        delta_canon.display()
                    ),
                )
            })?;
        Some((delta_canon, actual_delta_sha, sku, spec))
    } else {
        None
    };

    // 4. Server-enforced artifact checksums (MANDATORY on BOTH Activate and EvalProbe!)
    //    and evaluator-authenticated HMAC-SHA256 qualification receipt on Activate.
    //    Resolve companion files relative to `hmem_canon.parent()` or `delta_canon.parent()`.
    let rev_dir = loaded_hmem
        .as_ref()
        .and_then(|(p, _, _)| p.parent())
        .or_else(|| validated_delta.as_ref().and_then(|(p, _, _, _)| p.parent()))
        .unwrap_or_else(|| Path::new("."));
    let checksums_path = req
        .checksums_path
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| rev_dir.join(CHECKSUMS_FILE));
    verify_server_checksums(
        &checksums_path,
        loaded_hmem.as_ref().map(|(p, _, _)| p.as_path()),
        validated_delta.as_ref().map(|(p, _, _, _)| p.as_path()),
    )?;

    let server_receipt_verified = match req.mode {
        ActivationMode::Activate => {
            let eval_receipt_path = req
                .eval_receipt_path
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(|| rev_dir.join(EVAL_RECEIPT_FILE));
            let explicit_manifest = req.eval_manifest_path.is_some();
            let eval_manifest_path = req
                .eval_manifest_path
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(|| rev_dir.join(EVAL_DATASET_MANIFEST_FILE));
            let expected_compiler = loaded_hmem.as_ref().and_then(|(_, bank, _)| {
                (!bank.provenance.compiler_version.trim().is_empty())
                    .then_some(bank.provenance.compiler_version.as_str())
            });
            let train_example_hashes: BTreeSet<String> = loaded_hmem
                .as_ref()
                .map(|(_, bank, _)| {
                    bank.symbol_index
                        .values()
                        .map(|v| example_content_sha256(v))
                        .collect()
                })
                .unwrap_or_default();
            let expected_train_corpus_sha256 = loaded_hmem
                .as_ref()
                .and_then(|(_, bank, _)| bank.provenance.corpus_sha256.as_deref());
            verify_server_eval_receipt(
                &eval_receipt_path,
                &ExpectedReceiptBinding {
                    rev: req.revision.trim(),
                    project_id,
                    org_id,
                    namespace: prod_ns,
                    model_id: &identity.model_id,
                    base_model_sha256: &verified_base_sha,
                    tokenizer_sha256: &verified_tok_sha,
                    expected_compiler_id: expected_compiler,
                    actual_hmem_sha256: loaded_hmem.as_ref().map(|(_, _, sha)| sha.as_str()),
                    actual_delta_sha256: validated_delta
                        .as_ref()
                        .map(|(_, sha, _, _)| sha.as_str()),
                    expected_train_corpus_sha256,
                    train_example_hashes: &train_example_hashes,
                    eval_manifest_path: Some(&eval_manifest_path),
                    require_manifest_file: explicit_manifest,
                },
            )?;
            true
        }
        ActivationMode::EvalProbe => false,
    };

    // 5. Optional digest-pinned Jin 2 projection encoder bundle (fail-closed if pinned!).
    let jin_path_opt = req
        .jin_encoder_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let jin_sha_opt = req
        .jin_encoder_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let jin_pin = match (jin_path_opt, jin_sha_opt) {
        (None, None) => None,
        (Some(_), None) => {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "jin_encoder_sha256 is required when jin_encoder_path is specified",
            ));
        }
        (Some(raw_path), Some(expected_sha)) => {
            let canon = validate_mount_path(raw_path)?;
            Some(JinBundlePin::new(canon, expected_sha))
        }
        (None, Some(expected_sha)) => {
            let discovered = discover_default_jin_encoder_path(rev_dir).ok_or_else(|| {
                err_resp(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!(
                        "jin_encoder_sha256 pinned but default bundle not found under '{}'",
                        rev_dir.display()
                    ),
                )
            })?;
            Some(JinBundlePin::new(discovered, expected_sha))
        }
    };
    let jin_encoder = if let Some(ref pin) = jin_pin {
        let Some(org) = org_id else {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                "org_id is required to load a tenant-scoped Jin 2 projection bundle",
            ));
        };
        let scope = JinScope::new(org, project_id);
        load_optional_jin_encoder(Some(pin), &scope).map_err(|e| match e {
            JinEncoderError::ScopeMismatch { .. } => {
                err_resp(StatusCode::FORBIDDEN, "scope_mismatch", e.to_string())
            }
            JinEncoderError::DigestMismatch { .. } => {
                err_resp(StatusCode::CONFLICT, "digest_mismatch", e.to_string())
            }
            other => err_resp(StatusCode::BAD_REQUEST, other.code(), other.to_string()),
        })?
    } else {
        None
    };
    let retrieval_mode = req.retrieval_mode.unwrap_or_else(RetrievalMode::from_env);

    Ok(ValidatedActivationArtifacts {
        artifact_kind,
        verified_base_sha,
        verified_tok_sha,
        server_receipt_verified,
        loaded_hmem,
        validated_delta,
        jin_encoder,
        retrieval_mode,
    })
}

/// POST `/v1/learning/activate` — linearizable per-namespace activation:
/// - Validates principal ownership (trusted gateway + verified membership in hosted mode).
/// - Supports dense-only (`delta_path` without `hmem_path`), `.hmem`-only, and hybrid artifacts.
/// - Validates mandatory non-synthetic model/tokenizer SHA-256 and `checksums.sha256` on BOTH
///   `Activate` and `EvalProbe`.
/// - For `ActivationMode::Activate`: enforces evaluator-authenticated HMAC-SHA256 `eval_receipt.json`
///   bound to exact on-disk artifact bytes, model/tokenizer, project/org, compiler, and non-dev
///   eval population; supports idempotent same-revision retries; atomically registers new delta SKU,
///   mounts optional `.hmem`, commits `Arc<ActiveProjectBinding>`, and revokes/detaches superseded SKU.
/// - For `ActivationMode::EvalProbe`: mounts strictly into an isolated `eval/<probe_id>/...`
///   namespace & `eval:<probe_id>:...` delta SKU in `eval_probes_by_namespace`, NEVER touching or
///   replacing the active qualified production revision or exposing candidates to normal traffic!
pub async fn activate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<ActivateProjectRequest>,
) -> Result<Json<ActivateProjectResponse>, (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    let project_id = req.project_id.trim().to_string();
    if !is_valid_project_id(&project_id) {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "project_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
        ));
    }
    if req.revision.trim().is_empty()
        || req.revision.contains('/')
        || req.revision.contains('\\')
        || req.revision.contains("..")
    {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "revision must be a valid non-empty revision identifier",
        ));
    }
    let org_id = req
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_org(&headers));

    // 1. Fail-closed admin auth + verified principal & project membership.
    authorize_project_admin(&headers, org_id.as_deref(), &project_id).await?;

    let prod_ns = project_namespace(org_id.as_deref(), &project_id);
    let eval_probe_id = match req.mode {
        ActivationMode::Activate => None,
        ActivationMode::EvalProbe => {
            let pid = req
                .eval_probe_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    let u = uuid::Uuid::new_v4().simple().to_string();
                    format!("probe-{}", &u[..12])
                });
            if !is_valid_project_id(&pid) {
                return Err(err_resp(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "eval_probe_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
                ));
            }
            Some(pid)
        }
    };
    let target_ns = match eval_probe_id.as_deref() {
        Some(pid) => eval_probe_namespace(pid, org_id.as_deref(), &project_id),
        None => prod_ns.clone(),
    };

    // Linearize all activate/deactivate transitions per target namespace.
    let ns_mutex = namespace_lock(&target_ns);
    let _ns_guard = ns_mutex.lock().await;

    // 2. Fetch live engine identity and validate all artifacts BEFORE any runtime mutation.
    let identity = state
        .learning_identity(req.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let validated = validate_activation_artifacts(
        &req,
        &project_id,
        org_id.as_deref(),
        &prod_ns,
        eval_probe_id.as_deref(),
        &identity,
    )?;

    let artifact_kind = validated.artifact_kind.to_string();
    let verified_base_sha = validated.verified_base_sha;
    let verified_tok_sha = validated.verified_tok_sha;
    let server_receipt_verified = validated.server_receipt_verified;
    let actual_hmem_sha = validated
        .loaded_hmem
        .as_ref()
        .map(|(_, _, sha)| sha.clone());
    let actual_delta_sha = validated
        .validated_delta
        .as_ref()
        .map(|(_, sha, _, _)| sha.clone());
    let new_delta_sku = validated
        .validated_delta
        .as_ref()
        .map(|(_, _, sku, _)| sku.clone());
    let jin_encoder = validated.jin_encoder;
    let jin_encoder_model_id = jin_encoder.as_ref().map(|e| e.model_id().to_string());
    let jin_encoder_sha256 = jin_encoder.as_ref().map(|e| e.bundle_sha256().to_string());
    let retrieval_mode = validated.retrieval_mode;

    // 3. Idempotent same-revision retry (production mode only, when namespace is healthy and
    //    exact revision + artifact bytes are already active).
    if req.mode == ActivationMode::Activate {
        let maybe_same = runtime().read().ok().and_then(|g| {
            if g.blocked_namespaces.contains_key(&target_ns) {
                return None;
            }
            let cur = g.active_by_namespace.get(&target_ns)?;
            if cur.summary.revision == req.revision
                && cur.hmem_sha256 == actual_hmem_sha
                && cur.delta_sha256 == actual_delta_sha
                && cur.summary.jin_encoder_sha256 == jin_encoder_sha256
                && cur.summary.retrieval_mode == retrieval_mode
                && cur.summary.model_id == identity.model_id
            {
                Some(cur.clone())
            } else {
                None
            }
        });
        if let Some(cur) = maybe_same {
            return Ok(Json(ActivateProjectResponse {
                activated: true,
                mode: req.mode,
                project_id,
                org_id,
                namespace: cur.summary.namespace.clone(),
                bank_id: cur.summary.bank_id.clone(),
                revision: cur.summary.revision.clone(),
                model_id: cur.summary.model_id.clone(),
                artifact_kind: cur.summary.artifact_kind.clone(),
                mvcc_rev: cur.mvcc_rev,
                delta_sku: cur.summary.delta_sku.clone(),
                delta_sha256: cur.summary.delta_sha256.clone(),
                eval_probe_id: None,
                jin_encoder_model_id: cur.summary.jin_encoder_model_id.clone(),
                jin_encoder_sha256: cur.summary.jin_encoder_sha256.clone(),
                retrieval_mode: cur.summary.retrieval_mode,
                verified_base_model_sha256: verified_base_sha,
                verified_tokenizer_sha256: verified_tok_sha,
                server_receipt_verified,
                symbol_entries: cur.summary.symbol_entries,
                sparse_rows: cur.bank.as_ref().map(|b| b.rows.len()).unwrap_or(0),
            }));
        }
    }

    // 4. Atomic, rollback-safe mount order:
    //    - For EvalProbe: NEVER touches `active_by_namespace` or the live production PLE namespace!
    //      Mounts its isolated delta SKU (`eval:<probe_id>:...`) and keeps any bank scoped to
    //      `eval/<probe_id>/<prod_ns>` inside `eval_probes_by_namespace`.
    //    - For Activate: registers new revision-specific `delta_sku`, mounts optional `.hmem`,
    //      commits new `Arc<ActiveProjectBinding>` (preserving pinned `Arc`s of in-flight
    //      requests), clears any prior reconciliation block, and detaches/revokes superseded SKU.
    let prev_binding = runtime().read().ok().and_then(|g| {
        let map = match req.mode {
            ActivationMode::Activate => &g.active_by_namespace,
            ActivationMode::EvalProbe => &g.eval_probes_by_namespace,
        };
        map.get(&target_ns).cloned()
    });
    let prev_delta_sku = prev_binding
        .as_ref()
        .and_then(|b| b.summary.delta_sku.clone());

    let (symbol_entries, sparse_rows, bank_id, bank_opt, hmem_canon_opt) =
        match validated.loaded_hmem {
            Some((hmem_canon, mut bank, _)) => {
                if req.mode == ActivationMode::EvalProbe {
                    bank.namespace = target_ns.clone();
                }
                let sym = bank.symbol_index.len();
                let rows = bank.rows.len();
                let bid = bank.bank_id.clone();
                (sym, rows, bid, Some(Arc::new(bank)), Some(hmem_canon))
            }
            None => (0usize, 0usize, format!("delta-{project_id}"), None, None),
        };

    let validated_delta = validated.validated_delta;
    let (mvcc_rev, old_to_detach) = execute_atomic_mount_transaction(
        prev_delta_sku.as_deref(),
        new_delta_sku.as_deref(),
        || async {
            if let Some((_, _, sku, spec)) = validated_delta {
                state
                    .register_compressed_delta_model(sku, &identity.model_id, spec)
                    .await
            } else {
                Ok(())
            }
        },
        || {
            if req.mode == ActivationMode::Activate && identity.ple_supported {
                if let Some(ref hmem_canon) = hmem_canon_opt {
                    return state
                        .mount_memory_bank(Some(&identity.model_id), hmem_canon)
                        .map(|r| r.mvcc_rev);
                }
            }
            Ok(0)
        },
        |rollback_sku| {
            let state = state.clone();
            async move {
                let _ = state.unmount_compressed_delta_model(&rollback_sku).await;
            }
        },
    )
    .await
    .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg))?;

    let binding = Arc::new(ActiveProjectBinding {
        summary: ActiveProjectSummary {
            project_id: project_id.clone(),
            org_id: org_id.clone(),
            namespace: target_ns.clone(),
            bank_id: bank_id.clone(),
            revision: req.revision.clone(),
            model_id: identity.model_id.clone(),
            artifact_kind: artifact_kind.clone(),
            delta_sku: new_delta_sku.clone(),
            delta_sha256: actual_delta_sha.clone(),
            jin_encoder_model_id: jin_encoder_model_id.clone(),
            jin_encoder_sha256: jin_encoder_sha256.clone(),
            retrieval_mode,
            symbol_entries,
            activated_at: now_rfc3339(),
        },
        bank: bank_opt.clone(),
        jin_encoder,
        retrieval_mode: req.retrieval_mode,
        hmem_sha256: actual_hmem_sha,
        delta_sha256: actual_delta_sha.clone(),
        is_eval_probe: req.mode == ActivationMode::EvalProbe,
        mvcc_rev,
    });
    {
        let mut guard = runtime().write().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "learning runtime lock poisoned",
            )
        })?;
        match req.mode {
            ActivationMode::Activate => {
                guard.active_by_namespace.insert(target_ns.clone(), binding);
            }
            ActivationMode::EvalProbe => {
                guard
                    .eval_probes_by_namespace
                    .insert(target_ns.clone(), binding);
            }
        }
        guard.blocked_namespaces.remove(&target_ns);
        if let Some(ref sku) = new_delta_sku {
            guard.revoked_delta_skus.remove(sku);
        }
    }

    // Detach superseded delta SKU AFTER new revision commits cleanly; ALWAYS revoke it so a
    // superseded SKU can NEVER remain reachable even if runtime cleanup fails transiently!
    if let Some(old_sku) = old_to_detach {
        if let Ok(mut guard) = runtime().write() {
            guard.revoked_delta_skus.insert(old_sku.clone());
        }
        let _ = state.unmount_compressed_delta_model(&old_sku).await;
    }

    // If transitioning from an `.hmem`/hybrid binding to a dense-only binding, cleanly unmount
    // any previously mounted PLE memory bank for this namespace.
    if bank_opt.is_none() {
        if let Some(prev) = prev_binding {
            if prev.bank.is_some() && !prev.is_eval_probe && prev.mvcc_rev > 0 {
                let _ = state.unmount_memory_bank(
                    Some(&prev.summary.model_id),
                    &prev.summary.bank_id,
                    Some(&target_ns),
                );
            }
        }
    }

    Ok(Json(ActivateProjectResponse {
        activated: true,
        mode: req.mode,
        project_id,
        org_id,
        namespace: target_ns,
        bank_id,
        revision: req.revision,
        model_id: identity.model_id,
        artifact_kind,
        mvcc_rev,
        delta_sku: new_delta_sku,
        delta_sha256: actual_delta_sha,
        eval_probe_id,
        jin_encoder_model_id,
        jin_encoder_sha256,
        retrieval_mode,
        verified_base_model_sha256: verified_base_sha,
        verified_tokenizer_sha256: verified_tok_sha,
        server_receipt_verified,
        symbol_entries,
        sparse_rows,
    }))
}

/// Core fail-closed deactivation execution decoupled from concrete [`ExtractedState`] so both
/// `deactivate_project_revision` and unit tests execute identical state-transition logic.
async fn deactivate_namespace_with_hooks<UnmountBankF, UnmountDeltaF, UnmountDeltaFut>(
    project_id: String,
    target_ns: String,
    is_eval_probe: bool,
    unmount_bank: UnmountBankF,
    unmount_delta: UnmountDeltaF,
) -> Result<DeactivateProjectResponse, (StatusCode, Json<Value>)>
where
    UnmountBankF: FnOnce(&str, &str, &str) -> Result<(bool, u32), String>,
    UnmountDeltaF: FnOnce(String) -> UnmountDeltaFut,
    UnmountDeltaFut: std::future::Future<Output = Result<bool, String>>,
{
    let ns_mutex = namespace_lock(&target_ns);
    let _ns_guard = ns_mutex.lock().await;

    // Inspect active binding WITHOUT removing it yet (preserve state if runtime unmount fails!).
    let existing_binding = {
        let guard = runtime().read().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "learning runtime lock poisoned",
            )
        })?;
        if is_eval_probe {
            guard.eval_probes_by_namespace.get(&target_ns).cloned()
        } else {
            guard.active_by_namespace.get(&target_ns).cloned()
        }
    };

    let Some(binding) = existing_binding else {
        // Nothing active on this namespace — clear any stale reconciliation block and return idempotent false.
        if let Ok(mut guard) = runtime().write() {
            guard.blocked_namespaces.remove(&target_ns);
        }
        return Ok(DeactivateProjectResponse {
            deactivated: true,
            project_id,
            namespace: target_ns,
            unmounted_bank: false,
            unmounted_hmem: false,
            unmounted_delta: false,
            mvcc_rev: 0,
            resident_bytes: None,
        });
    };

    let bank_id = binding.summary.bank_id.clone();
    let model_id = binding.summary.model_id.clone();
    let delta_sku = binding.summary.delta_sku.clone();
    let has_ple_bank = binding.bank.is_some() && !binding.is_eval_probe && binding.mvcc_rev > 0;

    let outcome = execute_atomic_deactivate_transaction(
        has_ple_bank,
        delta_sku.as_deref(),
        || unmount_bank(&model_id, &bank_id, &target_ns),
        unmount_delta,
    )
    .await;

    match outcome {
        Ok((unmounted_bank, unmounted_delta, mvcc_rev)) => {
            let mut guard = runtime().write().map_err(|_| {
                err_resp(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "learning runtime lock poisoned",
                )
            })?;
            if is_eval_probe {
                guard.eval_probes_by_namespace.remove(&target_ns);
            } else {
                guard.active_by_namespace.remove(&target_ns);
            }
            guard.blocked_namespaces.remove(&target_ns);
            if let Some(ref sku) = delta_sku {
                guard.revoked_delta_skus.insert(sku.clone());
            }
            Ok(DeactivateProjectResponse {
                deactivated: true,
                project_id,
                namespace: target_ns,
                unmounted_bank,
                unmounted_hmem: unmounted_bank,
                unmounted_delta,
                mvcc_rev,
                resident_bytes: None,
            })
        }
        Err(err_msg) => {
            // Preserve binding metadata for retry reconciliation AND block routing on this
            // namespace until deactivation succeeds cleanly!
            if let Ok(mut guard) = runtime().write() {
                guard
                    .blocked_namespaces
                    .insert(target_ns.clone(), err_msg.clone());
                if let Some(ref sku) = delta_sku {
                    guard.revoked_delta_skus.insert(sku.clone());
                }
            }
            Err(err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "runtime_unmount_failed",
                format!(
                    "deactivation failed for '{target_ns}'; routing blocked pending reconciliation: {err_msg}"
                ),
            ))
        }
    }
}

/// POST `/v1/learning/deactivate` — linearizable, fail-closed unmount of a project's active `.hmem`
/// bank and/or `CompressedDeltaBundle` (or an isolated `eval_probe` binding when `eval_probe_id`
/// is provided).
///
/// Strict failure semantics:
/// - Acquires the per-namespace async lock before mutating any state.
/// - Performs runtime unmounts BEFORE removing the active binding metadata.
/// - NEVER uses `resp.removed || true` and NEVER swallows runtime unmount errors: if either PLE
///   bank unmount or delta SKU unmount fails, preserves binding metadata for reconciliation,
///   blocks routing on that namespace (`503 Service Unavailable`) until reconciled, and returns
///   `500 Internal Server Error` (`runtime_unmount_failed`).
pub async fn deactivate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<DeactivateProjectRequest>,
) -> Result<Json<DeactivateProjectResponse>, (StatusCode, Json<Value>)> {
    let headers = sanitize_ingress_headers(&headers);
    let project_id = req.project_id.trim().to_string();
    if !is_valid_project_id(&project_id) {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "project_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
        ));
    }
    let org_id = req
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| header_org(&headers));

    authorize_project_admin(&headers, org_id.as_deref(), &project_id).await?;

    let is_eval_probe = req
        .eval_probe_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(pid) = is_eval_probe {
        if !is_valid_project_id(pid) {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "eval_probe_id must match [A-Za-z0-9._-] (1..=64 chars, no '..')",
            ));
        }
    }
    let target_ns = match is_eval_probe {
        Some(pid) => eval_probe_namespace(pid, org_id.as_deref(), &project_id),
        None => project_namespace(org_id.as_deref(), &project_id),
    };

    let state_for_bank = state.clone();
    let state_for_delta = state.clone();
    let mut resp = deactivate_namespace_with_hooks(
        project_id,
        target_ns,
        is_eval_probe.is_some(),
        move |model_id, bank_id, ns| {
            state_for_bank
                .unmount_memory_bank(Some(model_id), bank_id, Some(ns))
                .map(|resp| (resp.removed, resp.mvcc_rev))
        },
        move |sku| async move { state_for_delta.unmount_compressed_delta_model(&sku).await },
    )
    .await?;
    resp.resident_bytes = state
        .compressed_delta_resident_bytes(req.model.as_deref())
        .await;
    Ok(Json(resp))
}

/// Two-phase atomic activation transaction:
/// 1. Registers the new revision-specific `delta_sku` (if any) without touching `prev_delta_sku`.
/// 2. Mounts the `.hmem` bank; if mounting fails, immediately rolls back the newly registered
///    `new_delta_sku` (leaving `prev_delta_sku` and all prior state intact).
/// 3. Returns `(mvcc_rev, superseded_old_sku_to_detach_after_commit)`.
async fn execute_atomic_mount_transaction<RegF, RegFut, MountF, RollbackF, RollbackFut>(
    prev_delta_sku: Option<&str>,
    new_delta_sku: Option<&str>,
    register_delta: RegF,
    mount_hmem: MountF,
    rollback_delta: RollbackF,
) -> Result<(u32, Option<String>), String>
where
    RegF: FnOnce() -> RegFut,
    RegFut: std::future::Future<Output = Result<(), String>>,
    MountF: FnOnce() -> Result<u32, String>,
    RollbackF: FnOnce(String) -> RollbackFut,
    RollbackFut: std::future::Future<Output = ()>,
{
    register_delta().await?;
    let mvcc_rev = match mount_hmem() {
        Ok(rev) => rev,
        Err(msg) => {
            if let Some(sku) = new_delta_sku {
                if prev_delta_sku != Some(sku) {
                    rollback_delta(sku.to_string()).await;
                }
            }
            return Err(msg);
        }
    };
    let old_to_detach = prev_delta_sku
        .filter(|old| new_delta_sku != Some(*old))
        .map(str::to_string);
    Ok((mvcc_rev, old_to_detach))
}

/// Fail-closed deactivation transaction:
/// Executes runtime PLE bank unmount (when mounted) AND delta SKU unmount (when active).
/// NEVER swallows errors or fakes `removed = true`: returns `Err(...)` if ANY runtime unmount fails
/// so the caller blocks routing and preserves state until reconciled.
async fn execute_atomic_deactivate_transaction<UnmountBankF, UnmountDeltaF, UnmountDeltaFut>(
    has_ple_bank: bool,
    delta_sku: Option<&str>,
    unmount_bank: UnmountBankF,
    unmount_delta: UnmountDeltaF,
) -> Result<(bool, bool, u32), String>
where
    UnmountBankF: FnOnce() -> Result<(bool, u32), String>,
    UnmountDeltaF: FnOnce(String) -> UnmountDeltaFut,
    UnmountDeltaFut: std::future::Future<Output = Result<bool, String>>,
{
    let mut errors = Vec::new();
    let (unmounted_bank, mvcc_rev) = if has_ple_bank {
        match unmount_bank() {
            Ok((true, rev)) => (true, rev),
            Ok((false, _)) => {
                errors.push(
                    "PLE memory bank unmount reported removed=false for mounted bank".to_string(),
                );
                (false, 0)
            }
            Err(e) => {
                errors.push(format!("PLE memory bank unmount error: {e}"));
                (false, 0)
            }
        }
    } else {
        (false, 0)
    };

    let unmounted_delta = if let Some(sku) = delta_sku {
        match unmount_delta(sku.to_string()).await {
            Ok(true) => true,
            Ok(false) => {
                errors.push(format!("delta SKU '{sku}' unmount reported removed=false"));
                false
            }
            Err(e) => {
                errors.push(format!("delta SKU '{sku}' unmount error: {e}"));
                false
            }
        }
    } else {
        false
    };

    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    Ok((unmounted_bank, unmounted_delta, mvcc_rev))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header::AUTHORIZATION;
    use axum::http::HeaderValue;
    use std::sync::Mutex;

    fn bound_project(id: &str, org: &str, delta: Option<&str>) -> ActiveProjectSummary {
        ActiveProjectSummary {
            project_id: id.into(),
            org_id: Some(org.into()),
            namespace: format!("org/{org}/project/{id}"),
            bank_id: format!("project-{id}"),
            revision: "rev-0001".into(),
            model_id: "zen7".into(),
            artifact_kind: ARTIFACT_KIND_HMEM.into(),
            delta_sku: None,
            delta_sha256: delta.map(str::to_owned),
            jin_encoder_model_id: None,
            jin_encoder_sha256: None,
            retrieval_mode: RetrievalMode::Semantic,
            symbol_entries: 1,
            activated_at: now_rfc3339(),
        }
    }

    #[test]
    fn bound_projects_are_measured_into_the_identity_as_one_digest_each_and_name_no_tenant() {
        use hanzo_engine::ArtifactRole;
        assert!(
            project_artifacts(&[]).is_empty(),
            "nothing bound, nothing added"
        );

        let a = bound_project("a", "org-1", None);
        let b = bound_project("b", "org-2", Some(&"d".repeat(64)));
        let both = project_artifacts(&[a.clone(), b.clone()]);
        let names: Vec<(&str, ArtifactRole)> =
            both.iter().map(|x| (x.name.as_str(), x.role)).collect();
        assert_eq!(
            names,
            [
                ("project_binding", ArtifactRole::Config),
                ("project_delta", ArtifactRole::Adapter)
            ]
        );
        assert_eq!(
            both,
            project_artifacts(&[b.clone(), a.clone()]),
            "order does not matter"
        );
        assert_ne!(
            both,
            project_artifacts(&[a.clone()]),
            "a second project moves the identity"
        );
        assert_eq!(
            project_artifacts(&[a.clone()]).len(),
            1,
            "no delta, no delta artifact"
        );

        let mut moved = b.clone();
        moved.revision = "rev-0002".into();
        assert_ne!(
            both,
            project_artifacts(&[a.clone(), moved]),
            "a new revision moves it"
        );
        let other = bound_project("b", "org-2", Some(&"e".repeat(64)));
        assert_ne!(
            both,
            project_artifacts(&[a, other]),
            "a changed delta moves it"
        );
        let shown = serde_json::to_string(&both).unwrap();
        assert!(
            !shown.contains("org-1") && !shown.contains("org-2"),
            "{shown}"
        );
    }

    #[test]
    fn legacy_learning_identity_has_no_measured_files() {
        let mut old: LearningIdentityResponse = serde_json::from_value(serde_json::json!({
            "model_id":"model", "loaded_models":["model"],
            "base_model_sha256":"1".repeat(64), "tokenizer_sha256":null,
            "ple_supported":false, "ple_head_width":0, "engine_version":"1",
            "active_projects":[]
        }))
        .unwrap();
        assert_eq!(old.provenance, Default::default());
        assert!(old.artifacts.is_empty() && old.weights_sha256.is_none());
        old.provenance.git_rev = Some(hanzo_engine::RevisionSource::Declared);
        old.git_rev = Some("54067edc0".into());
        old.git_dirty = Some(false);
        let v = serde_json::to_value(old).unwrap();
        assert_eq!(v["provenance"]["git_rev"], "declared");
        assert_eq!(
            (v["git_rev"].as_str(), v["git_dirty"].as_bool()),
            (Some("54067edc0"), Some(false))
        );
        assert!(v["active_projects"].as_array().unwrap().is_empty());
    }

    /// Regression: the exact field shape Gen emits (`outcome` only, aliased to `decision`) parses,
    /// while a receipt carrying BOTH `decision` and its `outcome` alias is rejected outright.
    #[test]
    fn eval_receipt_accepts_exactly_one_decision_field() {
        let base = serde_json::json!({
            "rev": "rev-0001", "project_id": "p", "org_id": "o", "namespace": "org/o/project/p",
            "model_id": "zen7", "base_model_sha256": "a".repeat(64),
            "tokenizer_sha256": "b".repeat(64), "compiler_id": "zen7_semantic_compiler",
            "hmem_sha256": "", "delta_sha256": "c".repeat(64),
            "eval_population": "project_independent",
            "eval_dataset_manifest_sha256": "d".repeat(64),
            "example_lineage_sha256": "e".repeat(64), "example_overlap_count": 0,
            "passed": true, "engine_evaluated": true, "host_contention_invalidated": false,
            "receipt_sha256": "f".repeat(64), "evaluator_hmac_sha256": "0".repeat(64),
        });
        let with = |pairs: &[(&str, &str)]| {
            let mut v = base.clone();
            for (k, val) in pairs {
                v[*k] = serde_json::json!(val);
            }
            serde_json::to_string(&v).unwrap()
        };
        let gen_shape: AuthenticatedEvalReceipt =
            serde_json::from_str(&with(&[("outcome", "passed")])).expect("Gen outcome-only shape");
        assert_eq!(gen_shape.decision, "passed");
        let canonical: AuthenticatedEvalReceipt =
            serde_json::from_str(&with(&[("decision", "passed")])).expect("decision-only shape");
        assert_eq!(canonical.decision, "passed");
        assert!(
            serde_json::from_str::<AuthenticatedEvalReceipt>(&with(&[
                ("decision", "passed"),
                ("outcome", "passed"),
            ]))
            .is_err(),
            "a receipt carrying both decision and outcome must be rejected"
        );
        assert!(serde_json::from_str::<AuthenticatedEvalReceipt>(&with(&[])).is_err());
    }
    fn admin_headers(
        token: &str,
        gw_auth: Option<&str>,
        org: Option<&str>,
        allowlist: Option<&str>,
    ) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        if let Some(gw) = gw_auth {
            h.insert(
                crate::tenant::GATEWAY_AUTH_HEADER,
                HeaderValue::from_str(gw).unwrap(),
            );
        }
        if let Some(o) = org {
            h.insert(crate::tenant::ORG_HEADER, HeaderValue::from_str(o).unwrap());
        }
        if let Some(a) = allowlist {
            h.insert(
                crate::tenant::AUTHORIZED_PROJECTS_HEADER,
                HeaderValue::from_str(a).unwrap(),
            );
        }
        h
    }

    #[test]
    fn project_symbol_queries_isolate_identical_project_ids_across_organizations() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
        std::env::remove_var("HANZO_GATEWAY_SHARED_SECRET");
        let _iam = crate::iam::test_support::TestIamGuard::install();
        let test_auth = _iam.superadmin_jwt();
        let test_auth = test_auth.as_str();

        let ns_a = project_namespace(Some("org-alpha"), "shared-proj");
        let ns_b = project_namespace(Some("org-beta"), "shared-proj");
        assert_ne!(ns_a, ns_b);

        let mut bank_a = MemoryBank::new(
            "project-shared-proj",
            ns_a.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_a.symbol_index.insert(
            "fact:retry-policy".into(),
            "Org Alpha uses retry backoff 7x on cluster-nova-9".into(),
        );

        let mut bank_b = MemoryBank::new(
            "project-shared-proj",
            ns_b.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_b.symbol_index.insert(
            "fact:retry-policy".into(),
            "Org Beta uses retry backoff 2x on cluster-orion-4".into(),
        );

        let sku_a = project_delta_sku(Some("org-alpha"), "shared-proj", "rev-0001");
        let sku_b = project_delta_sku(Some("org-beta"), "shared-proj", "rev-0001");
        assert_ne!(sku_a, sku_b);

        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.insert(
                ns_a.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "shared-proj".into(),
                        org_id: Some("org-alpha".into()),
                        namespace: ns_a.clone(),
                        bank_id: "project-shared-proj".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_HYBRID.into(),
                        delta_sku: Some(sku_a.clone()),
                        delta_sha256: Some("2".repeat(64)),
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 1,
                        activated_at: now_rfc3339(),
                    },
                    bank: Some(Arc::new(bank_a)),
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: Some("1".repeat(64)),
                    delta_sha256: Some("2".repeat(64)),
                    is_eval_probe: false,
                    mvcc_rev: 1,
                }),
            );
            g.active_by_namespace.insert(
                ns_b.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "shared-proj".into(),
                        org_id: Some("org-beta".into()),
                        namespace: ns_b.clone(),
                        bank_id: "project-shared-proj".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_HYBRID.into(),
                        delta_sku: Some(sku_b.clone()),
                        delta_sha256: Some("4".repeat(64)),
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 1,
                        activated_at: now_rfc3339(),
                    },
                    bank: Some(Arc::new(bank_b)),
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: Some("3".repeat(64)),
                    delta_sha256: Some("4".repeat(64)),
                    is_eval_probe: false,
                    mvcc_rev: 1,
                }),
            );
        }

        // Org-qualified delta SKUs resolve strictly to each org's own revision via pinned binding.
        let mut h_a = admin_headers(test_auth, None, Some("org-alpha"), Some("shared-proj"));
        h_a.insert(
            crate::tenant::PROJECT_HEADER,
            "shared-proj".parse().unwrap(),
        );
        let mut h_b = admin_headers(test_auth, None, Some("org-beta"), Some("shared-proj"));
        h_b.insert(
            crate::tenant::PROJECT_HEADER,
            "shared-proj".parse().unwrap(),
        );

        let bind_a = resolve_request_project_binding(&h_a, Some("zen7"))
            .unwrap()
            .expect("org-alpha binding");
        let bind_b = resolve_request_project_binding(&h_b, Some("zen7"))
            .unwrap()
            .expect("org-beta binding");
        assert_eq!(
            bind_a.delta_sku_for_model(Some("zen7")).as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            bind_b.delta_sku_for_model(Some("zen7")).as_deref(),
            Some(sku_b.as_str())
        );

        let scope_a = RequestMemoryScope::namespaces(["public", ns_a.as_str()]);
        let scope_b = RequestMemoryScope::namespaces(["public", ns_b.as_str()]);
        let scope_public = RequestMemoryScope::public_only();

        let hits_a = query_activated_project_symbols(&scope_a, "retry backoff", 8);
        assert_eq!(hits_a.len(), 1);
        assert!(hits_a[0].value.contains("cluster-nova-9"));
        assert!(!hits_a[0].value.contains("cluster-orion-4"));

        let hits_b = query_activated_project_symbols(&scope_b, "retry backoff", 8);
        assert_eq!(hits_b.len(), 1);
        assert!(hits_b[0].value.contains("cluster-orion-4"));
        assert!(!hits_b[0].value.contains("cluster-nova-9"));

        let hits_pub = query_activated_project_symbols(&scope_public, "retry backoff", 8);
        assert!(
            hits_pub.is_empty(),
            "public scope must never see private project banks"
        );

        // Cleanup
        let mut g = runtime().write().unwrap();
        g.active_by_namespace.remove(&ns_a);
        g.active_by_namespace.remove(&ns_b);
    }

    #[tokio::test]
    async fn job_ownership_and_identity_filtering_enforce_tenant_isolation() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let _iam = crate::iam::test_support::TestIamGuard::install();
        let test_auth = _iam.superadmin_jwt();
        let test_auth = test_auth.as_str();
        let gw_auth = "gw-test";
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", gw_auth);

        // Insert a job owned by org-alpha / proj-a.
        let job_id = "job-ownership-test-1".to_string();
        {
            let mut g = runtime().write().unwrap();
            g.jobs.insert(
                job_id.clone(),
                CompileJobStatus {
                    job_id: job_id.clone(),
                    status: CompileJobState::Compiled,
                    project_id: "proj-a".into(),
                    org_id: Some("org-alpha".into()),
                    revision: "rev-0001".into(),
                    receipt: None,
                    error: None,
                },
            );
        }

        // 1. Unauthenticated caller cannot inspect job (401).
        let unauth_err = get_compile_job(HeaderMap::new(), AxumPath(job_id.clone()))
            .await
            .expect_err("unauthenticated job inspection must fail");
        assert_eq!(unauth_err.0, StatusCode::UNAUTHORIZED);

        // 2. Direct admin call WITHOUT trusted gateway credential in hosted mode -> 403!
        let direct_no_gw = admin_headers(test_auth, None, Some("org-alpha"), Some("proj-a"));
        assert_eq!(
            get_compile_job(direct_no_gw, AxumPath(job_id.clone()))
                .await
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );

        // 3. Trusted gateway with bare org header and MISSING project membership -> 403!
        let missing_membership = admin_headers(test_auth, Some(gw_auth), Some("org-alpha"), None);
        assert_eq!(
            get_compile_job(missing_membership, AxumPath(job_id.clone()))
                .await
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );

        // 4. Cross-org caller (org-beta) gets 403 Forbidden.
        let cross_org = admin_headers(test_auth, Some(gw_auth), Some("org-beta"), Some("proj-a"));
        assert_eq!(
            get_compile_job(cross_org, AxumPath(job_id.clone()))
                .await
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );

        // 5. Same org but unauthorized project membership gets 403 Forbidden.
        let wrong_proj = admin_headers(test_auth, Some(gw_auth), Some("org-alpha"), Some("proj-b"));
        assert_eq!(
            get_compile_job(wrong_proj, AxumPath(job_id.clone()))
                .await
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );

        // 6. Authorized owner with trusted gateway + verified membership succeeds.
        let owner = admin_headers(test_auth, Some(gw_auth), Some("org-alpha"), Some("proj-a"));
        let ok = get_compile_job(owner, AxumPath(job_id.clone()))
            .await
            .expect("authorized owner must read job");
        assert_eq!(ok.0.project_id, "proj-a");

        // 7. Identity active_projects filtering hides everything from unauthenticated callers,
        //    direct callers without gateway auth, and callers without verified membership!
        let all = vec![
            ActiveProjectSummary {
                project_id: "shared".into(),
                org_id: Some("org-alpha".into()),
                namespace: "org/org-alpha/project/shared".into(),
                bank_id: "project-shared".into(),
                revision: "rev-0001".into(),
                model_id: "zen7".into(),
                artifact_kind: ARTIFACT_KIND_HMEM.into(),
                delta_sku: None,
                delta_sha256: None,
                jin_encoder_model_id: None,
                jin_encoder_sha256: None,
                retrieval_mode: RetrievalMode::Semantic,
                symbol_entries: 1,
                activated_at: now_rfc3339(),
            },
            ActiveProjectSummary {
                project_id: "shared".into(),
                org_id: Some("org-beta".into()),
                namespace: "org/org-beta/project/shared".into(),
                bank_id: "project-shared".into(),
                revision: "rev-0002".into(),
                model_id: "zen7".into(),
                artifact_kind: ARTIFACT_KIND_HMEM.into(),
                delta_sku: None,
                delta_sha256: None,
                jin_encoder_model_id: None,
                jin_encoder_sha256: None,
                retrieval_mode: RetrievalMode::Semantic,
                symbol_entries: 1,
                activated_at: now_rfc3339(),
            },
        ];
        assert!(
            filter_active_projects_for_caller(&HeaderMap::new(), all.clone())
                .await
                .is_empty()
        );
        assert!(
            filter_active_projects_for_caller(
                &admin_headers(test_auth, Some(gw_auth), Some("org-alpha"), None),
                all.clone()
            )
            .await
            .is_empty(),
            "missing project membership must fail closed on identity endpoint"
        );
        let alpha_only = filter_active_projects_for_caller(
            &admin_headers(test_auth, Some(gw_auth), Some("org-alpha"), Some("shared")),
            all,
        )
        .await;
        assert_eq!(alpha_only.len(), 1);
        assert_eq!(alpha_only[0].org_id.as_deref(), Some("org-alpha"));

        runtime().write().unwrap().jobs.remove(&job_id);
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
    }

    #[test]
    fn mandatory_hashes_checksums_and_server_eval_receipt_fail_closed() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_MEMORY_BANK_DIR");
        std::env::remove_var("HANZO_MEMORY_BANK_DIR");
        let eval_key = "eval-test";
        std::env::set_var("ENGINE_EVALUATOR_SECRET", eval_key);

        let good_base = "a".repeat(64);
        let good_tok = "b".repeat(64);

        // Missing request hashes -> 400.
        assert_eq!(
            verify_mandatory_compatibility_hashes(
                "zen7",
                Some(&good_base),
                Some(&good_tok),
                None,
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
            )
            .unwrap_err()
            .0,
            StatusCode::BAD_REQUEST
        );

        // Missing live engine hash -> 409 (fail-closed, never optional).
        assert_eq!(
            verify_mandatory_compatibility_hashes(
                "zen7",
                None,
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
            )
            .unwrap_err()
            .0,
            StatusCode::CONFLICT
        );

        // Synthetic placeholder hash -> 400.
        let syn_base = sha256_bytes_hex(b"hanzo:base-model:zen7:v1");
        assert_eq!(
            verify_mandatory_compatibility_hashes(
                "zen7",
                Some(&syn_base),
                Some(&good_tok),
                Some(&syn_base),
                Some(&good_tok),
                Some(&syn_base),
                Some(&good_tok),
            )
            .unwrap_err()
            .0,
            StatusCode::BAD_REQUEST
        );

        // Mismatched `.hmem` provenance hash -> 409.
        let other_base = "c".repeat(64);
        assert_eq!(
            verify_mandatory_compatibility_hashes(
                "zen7",
                Some(&good_base),
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
                Some(&other_base),
                Some(&good_tok),
            )
            .unwrap_err()
            .0,
            StatusCode::CONFLICT
        );

        // Exact match across all three -> Ok.
        assert_eq!(
            verify_mandatory_compatibility_hashes(
                "zen7",
                Some(&good_base),
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
                Some(&good_base),
                Some(&good_tok),
            )
            .unwrap(),
            (good_base.clone(), good_tok.clone())
        );

        // Server-enforced checksums + evaluator-authenticated artifact-bound receipt checks.
        let dir = tempfile::tempdir().unwrap();
        let hmem_p = dir.path().join(PROJECT_HMEM_FILE);
        let delta_p = dir.path().join(DELTA_SAFETENSORS_FILE);
        std::fs::write(&hmem_p, b"HMEM-data").unwrap();
        std::fs::write(&delta_p, b"DELTA-data").unwrap();
        let hmem_sha = sha256_file_hex(&hmem_p).unwrap();
        let delta_sha = sha256_file_hex(&delta_p).unwrap();
        let cs_p = dir.path().join(CHECKSUMS_FILE);
        std::fs::write(
            &cs_p,
            format!("{hmem_sha}  {PROJECT_HMEM_FILE}\n{delta_sha}  {DELTA_SAFETENSORS_FILE}\n"),
        )
        .unwrap();
        let hmem_canon = std::fs::canonicalize(&hmem_p).unwrap();
        let delta_canon = std::fs::canonicalize(&delta_p).unwrap();

        verify_server_checksums(&cs_p, Some(&hmem_canon), Some(&delta_canon))
            .expect("valid checksums must pass");
        std::fs::write(&hmem_p, b"CORRUPTED").unwrap();
        assert_eq!(
            verify_server_checksums(&cs_p, Some(&hmem_canon), Some(&delta_canon))
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        std::fs::write(&hmem_p, b"HMEM-data").unwrap();

        let train_fact_text = "Project Alpha uses port 9443 for telemetry";
        let train_corpus_sha = sha256_bytes_hex(train_fact_text.as_bytes());
        let train_example_hashes: BTreeSet<String> = [example_content_sha256(train_fact_text)]
            .into_iter()
            .collect();

        let eval_example_hashes = vec![
            example_content_sha256("Independent holdout prompt 1"),
            example_content_sha256("Independent holdout prompt 2"),
        ];
        let eval_lineage_sha = compute_example_lineage_sha256(&eval_example_hashes);
        let manifest = EvalDatasetManifest {
            schema_version: 1,
            dataset_id: "proj-a-independent-controls-v1".into(),
            classification: "project_independent".into(),
            example_sha256s: eval_example_hashes.clone(),
            disjoint_from_train_corpus_sha256: Some(train_corpus_sha.clone()),
        };
        let manifest_p = dir.path().join(EVAL_DATASET_MANIFEST_FILE);
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        std::fs::write(&manifest_p, &manifest_bytes).unwrap();
        let manifest_sha = sha256_bytes_hex(&manifest_bytes);

        let expected = ExpectedReceiptBinding {
            rev: "rev-0001",
            project_id: "proj-a",
            org_id: Some("org-alpha"),
            namespace: "org/org-alpha/project/proj-a",
            model_id: "zen7",
            base_model_sha256: &good_base,
            tokenizer_sha256: &good_tok,
            expected_compiler_id: Some("hanzo-engine-1.7.110"),
            actual_hmem_sha256: Some(&hmem_sha),
            actual_delta_sha256: Some(&delta_sha),
            expected_train_corpus_sha256: Some(&train_corpus_sha),
            train_example_hashes: &train_example_hashes,
            eval_manifest_path: Some(&manifest_p),
            require_manifest_file: true,
        };
        let eval_p = dir.path().join(EVAL_RECEIPT_FILE);

        // 1. Self-forged receipt with wrong HMAC key -> 403 Forbidden!
        let forged = issue_authenticated_eval_receipt(
            "wrong-key",
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            Some(0.95),
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&forged).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );

        // 2. Contaminated dev-20-fact evaluation population -> 422!
        let dev_contaminated = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "zen7_independent_eval_100_dev_20",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            None,
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&dev_contaminated).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // 3. Structural-only (`engine_evaluated: false`) for delta.safetensors -> 422!
        let struct_only = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            None,
            "passed",
            true,
            false,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&struct_only).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // 4. Receipt bound to different artifact bytes (mismatched hmem_sha256) -> 422!
        let wrong_bytes = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &"9".repeat(64),
            Some(&delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            None,
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&wrong_bytes).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // 5. Renamed training dataset caught by content hash & example lineage overlap -> 422!
        let overlapping_manifest = EvalDatasetManifest {
            schema_version: 1,
            dataset_id: "clean-looking-renamed-suite".into(),
            classification: "project_independent".into(),
            example_sha256s: vec![
                example_content_sha256("Independent holdout prompt 1"),
                example_content_sha256("  PROJECT ALPHA   uses port 9443 for telemetry "),
            ],
            disjoint_from_train_corpus_sha256: Some(train_corpus_sha.clone()),
        };
        let overlap_manifest_p = dir.path().join("overlap_manifest.json");
        let overlap_bytes = serde_json::to_vec_pretty(&overlapping_manifest).unwrap();
        std::fs::write(&overlap_manifest_p, &overlap_bytes).unwrap();
        let overlap_manifest_sha = sha256_bytes_hex(&overlap_bytes);
        let overlap_lineage_sha =
            compute_example_lineage_sha256(&overlapping_manifest.example_sha256s);
        let renamed_train_receipt = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "clean_looking_suite",
            &overlap_manifest_sha,
            &overlap_lineage_sha,
            Some(&train_corpus_sha),
            0,
            Some(1.0),
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&renamed_train_receipt).unwrap()).unwrap();
        let expected_overlap = ExpectedReceiptBinding {
            eval_manifest_path: Some(&overlap_manifest_p),
            ..expected
        };
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected_overlap)
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY,
            "duplicated/renamed training example inside clean-named manifest must be rejected by lineage check"
        );

        // 6. Authentic evaluator-issued receipt matching EVERY identity, artifact byte, manifest hash,
        //    and disjoint lineage (while still recording measurable dev_recall_score) -> Ok!
        let authentic = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            Some(0.95),
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&authentic).unwrap()).unwrap();
        verify_server_eval_receipt(&eval_p, &expected)
            .expect("authentic evaluator-issued receipt passes");

        // 7. Evaluation authority strictly requires ENGINE_EVALUATOR_SECRET (never falls back to
        //    any static admin token): missing -> 503; wrong signing key -> 403; distinct evaluator key -> Ok!
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", "gw-hosted-check");
        std::env::remove_var("ENGINE_EVALUATOR_SECRET");
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::SERVICE_UNAVAILABLE,
            "missing ENGINE_EVALUATOR_SECRET must fail closed with 503"
        );
        std::env::set_var("ENGINE_EVALUATOR_SECRET", eval_key);
        let wrong_key_signed = issue_authenticated_eval_receipt(
            "non-evaluator-secret",
            "rev-0001",
            "proj-a",
            Some("org-alpha"),
            "org/org-alpha/project/proj-a",
            "zen7",
            &good_base,
            &good_tok,
            "hanzo-engine-1.7.110",
            &hmem_sha,
            Some(&delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            Some(&train_corpus_sha),
            0,
            Some(0.95),
            "passed",
            true,
            true,
            false,
        );
        std::fs::write(&eval_p, serde_json::to_vec(&wrong_key_signed).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN,
            "receipt signed with non-evaluator key must be rejected"
        );
        std::fs::write(&eval_p, serde_json::to_vec(&authentic).unwrap()).unwrap();
        verify_server_eval_receipt(&eval_p, &expected)
            .expect("distinct evaluator secret passes in hosted mode");
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");

        // 8. Tampering with receipt_sha256 after issuance -> 422!
        let mut tampered_digest = authentic;
        tampered_digest.receipt_sha256 = "f".repeat(64);
        std::fs::write(&eval_p, serde_json::to_vec(&tampered_digest).unwrap()).unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, &expected)
                .unwrap_err()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        std::env::remove_var("ENGINE_EVALUATOR_SECRET");
    }

    #[tokio::test]
    async fn compile_job_emits_real_hmem_receipt_and_tier3_fails_closed_without_binary() {
        let dir = tempfile::tempdir().unwrap();
        let out_t1 = dir.path().join("t1");
        std::fs::create_dir_all(&out_t1).unwrap();

        let identity = hanzo_engine::LearningModelIdentity {
            model_id: "zen7".into(),
            loaded_models: vec!["zen7".into()],
            base_model_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            ple_supported: true,
            ple_head_width: 256,
            ple_hash_fingerprint: Some("deadbeef01234567".into()),
            engine_version: "1.7.110".into(),
            git_rev: Some("testrev".into()),
            ..Default::default()
        };

        let req = CompileProjectRequest {
            project_id: "proj-alpha".into(),
            org_id: Some("acme".into()),
            scope: "project".into(),
            revision: "rev-0001-abcd1234".into(),
            model: Some("zen7".into()),
            tier: CompilerTier::Auto,
            facts: vec![CompileFactInput {
                id: "f1".into(),
                text: "Deploy target is cluster-nova-9".into(),
                tags: vec!["deploy".into()],
                ..Default::default()
            }],
            selection_probes: vec![CompileProbeInput {
                id: "p1".into(),
                prompt: "Deploy target is cluster-nova-9".into(),
                expected_contains: vec!["cluster-nova-9".into()],
                require_parametric: true,
                require_weight_fit: false,
            }],
            experiences: vec![],
            out_dir: out_t1.display().to_string(),
            git_rev: Some("deadbeef".into()),
            ..Default::default()
        };

        let receipt = run_compile_job("job-test-1".into(), req, out_t1.clone(), identity.clone())
            .await
            .expect("Tier 1 .hmem compile must succeed");
        assert_eq!(receipt.tier_used, CompilerTier::Tier1Hmem);
        assert_eq!(receipt.namespace, "org/acme/project/proj-alpha");
        assert!(
            receipt.delta_path.is_none(),
            "Tier 1 must never emit placeholder safetensors"
        );
        assert!(out_t1.join(PROJECT_HMEM_FILE).is_file());
        assert!(out_t1.join(COMPILER_RECEIPT_FILE).is_file());
        assert!(out_t1.join(CHECKSUMS_FILE).is_file());

        let loaded = MemoryBank::load_hmem(&out_t1.join(PROJECT_HMEM_FILE)).unwrap();
        assert_eq!(loaded.namespace, "org/acme/project/proj-alpha");
        assert_eq!(
            loaded.provenance.base_model_sha256.as_deref(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            loaded.symbol_index.get("fact:f1").map(String::as_str),
            Some("Deploy target is cluster-nova-9")
        );

        // Tier 3 without HANZO_SEMANTIC_COMPILER_BIN must fail closed (never emit placeholder weights).
        std::env::remove_var("HANZO_SEMANTIC_COMPILER_BIN");
        let out_t3 = dir.path().join("t3");
        std::fs::create_dir_all(&out_t3).unwrap();
        let req_t3 = CompileProjectRequest {
            project_id: "proj-alpha".into(),
            org_id: None,
            scope: "project".into(),
            revision: "rev-0002-abcd1234".into(),
            model: Some("zen7".into()),
            tier: CompilerTier::Tier3Autograd,
            facts: vec![CompileFactInput {
                id: "f1".into(),
                text: "Deploy target is cluster-nova-9".into(),
                tags: vec![],
                ..Default::default()
            }],
            experiences: vec![],
            out_dir: out_t3.display().to_string(),
            git_rev: None,
            steps: Some(4),
            rank: Some(8),
            ..Default::default()
        };
        let err = run_compile_job("job-test-2".into(), req_t3, out_t3.clone(), identity)
            .await
            .expect_err("Tier 3 without compiler binary must fail closed");
        assert!(err.contains("refusing to emit placeholder tensors"));
        assert!(!out_t3.join(DELTA_SAFETENSORS_FILE).exists());
    }

    #[tokio::test]
    async fn atomic_activation_rolls_back_new_delta_and_preserves_prior_state_on_partial_failure() {
        let prev_sku = project_delta_sku(Some("org-a"), "shared-proj", "rev-0001");
        let new_sku = project_delta_sku(Some("org-a"), "shared-proj", "rev-0002");
        assert_ne!(prev_sku, new_sku);

        // Case 1: Delta registration fails -> .hmem mount is never attempted, no rollback needed.
        let mount_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mc = mount_called.clone();
        let err = execute_atomic_mount_transaction(
            Some(&prev_sku),
            Some(&new_sku),
            || async { Err("delta tensor incompatible".to_string()) },
            move || {
                mc.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(2)
            },
            |_sku| async {},
        )
        .await
        .expect_err("failed delta registration must abort before mount");
        assert!(err.contains("delta tensor incompatible"));
        assert!(!mount_called.load(std::sync::atomic::Ordering::SeqCst));

        // Case 2: Delta registration succeeds, then .hmem mount fails -> new delta SKU is rolled
        // back immediately and previous delta SKU is NEVER touched!
        let rolled_back = Arc::new(Mutex::new(Vec::<String>::new()));
        let rb = rolled_back.clone();
        let err2 = execute_atomic_mount_transaction(
            Some(&prev_sku),
            Some(&new_sku),
            || async { Ok(()) },
            || Err("corrupt PLE overlay mount".to_string()),
            move |sku| {
                let rb = rb.clone();
                async move {
                    rb.lock().unwrap().push(sku);
                }
            },
        )
        .await
        .expect_err("failed .hmem mount must abort and roll back newly registered delta");
        assert!(err2.contains("corrupt PLE overlay mount"));
        assert_eq!(
            *rolled_back.lock().unwrap(),
            vec![new_sku.clone()],
            "only newly registered delta SKU must be rolled back; prev SKU stays live"
        );

        // Case 3: Both succeed -> returns mvcc_rev and schedules superseded old SKU for post-commit detach.
        let (mvcc_rev, old_to_detach) = execute_atomic_mount_transaction(
            Some(&prev_sku),
            Some(&new_sku),
            || async { Ok(()) },
            || Ok(7),
            |_sku| async { panic!("rollback must not run on success") },
        )
        .await
        .expect("atomic commit must succeed");
        assert_eq!(mvcc_rev, 7);
        assert_eq!(old_to_detach.as_deref(), Some(prev_sku.as_str()));
    }

    #[tokio::test]
    async fn linearizable_eval_probe_isolation_deactivate_failure_and_inflight_pinning() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let _iam = crate::iam::test_support::TestIamGuard::install();
        let test_auth = _iam.superadmin_jwt();
        let test_auth = test_auth.as_str();
        let gw_auth = "gw-test";
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", gw_auth);

        let prod_ns = project_namespace(Some("org-iso"), "proj-live");
        let probe_id = "probe-cand-2";
        let probe_ns = eval_probe_namespace(probe_id, Some("org-iso"), "proj-live");
        let sku_r1 = project_delta_sku(Some("org-iso"), "proj-live", "rev-0001");
        let sku_r2 = project_delta_sku(Some("org-iso"), "proj-live", "rev-0002");
        let sku_probe = eval_probe_delta_sku(probe_id, Some("org-iso"), "proj-live", "rev-0002");

        let make_binding = |ns: &str, rev: &str, sku: &str, fact: &str, is_probe: bool| {
            let mut b = MemoryBank::new(
                "project-proj-live",
                ns.to_string(),
                256,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            b.symbol_index
                .insert("fact:target".into(), fact.to_string());
            Arc::new(ActiveProjectBinding {
                summary: ActiveProjectSummary {
                    project_id: "proj-live".into(),
                    org_id: Some("org-iso".into()),
                    namespace: ns.to_string(),
                    bank_id: "project-proj-live".into(),
                    revision: rev.to_string(),
                    model_id: "zen7".into(),
                    artifact_kind: ARTIFACT_KIND_HYBRID.into(),
                    delta_sku: Some(sku.to_string()),
                    delta_sha256: Some("2".repeat(64)),
                    jin_encoder_model_id: None,
                    jin_encoder_sha256: None,
                    retrieval_mode: RetrievalMode::Semantic,
                    symbol_entries: 1,
                    activated_at: now_rfc3339(),
                },
                bank: Some(Arc::new(b)),
                jin_encoder: None,
                retrieval_mode: None,
                hmem_sha256: Some("1".repeat(64)),
                delta_sha256: Some("2".repeat(64)),
                is_eval_probe: is_probe,
                mvcc_rev: 1,
            })
        };

        // 1. Mount qualified production rev-0001 AND isolated EvalProbe rev-0002 simultaneously!
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.insert(
                prod_ns.clone(),
                make_binding(&prod_ns, "rev-0001", &sku_r1, "PROD_REV_1_ANSWER", false),
            );
            g.eval_probes_by_namespace.insert(
                probe_ns.clone(),
                make_binding(
                    &probe_ns,
                    "rev-0002",
                    &sku_probe,
                    "CANDIDATE_PROBE_2_ANSWER",
                    true,
                ),
            );
        }

        // Normal hosted traffic (trusted gateway + verified membership, NO eval_probe header) MUST
        // see ONLY PROD_REV_1_ANSWER and NEVER see CANDIDATE_PROBE_2_ANSWER!
        let mut normal_hdrs = HeaderMap::new();
        normal_hdrs.insert(crate::tenant::GATEWAY_AUTH_HEADER, gw_auth.parse().unwrap());
        normal_hdrs.insert(crate::tenant::ORG_HEADER, "org-iso".parse().unwrap());
        normal_hdrs.insert(crate::tenant::PROJECT_HEADER, "proj-live".parse().unwrap());
        normal_hdrs.insert(
            crate::tenant::AUTHORIZED_PROJECTS_HEADER,
            "proj-live".parse().unwrap(),
        );

        let pinned_r1 = resolve_request_project_binding(&normal_hdrs, Some("zen7"))
            .unwrap()
            .expect("normal production request pinned to rev-0001");
        assert!(!pinned_r1.is_eval_probe());
        assert_eq!(pinned_r1.revision(), "rev-0001");
        assert_eq!(
            pinned_r1.delta_sku_for_model(Some("zen7")).as_deref(),
            Some(sku_r1.as_str())
        );
        let hits_r1 = pinned_r1.query_symbols("target", 4);
        assert_eq!(hits_r1[0].value, "PROD_REV_1_ANSWER");

        // Unauthenticated non-admin caller trying to pass `x-hanzo-eval-probe` -> 403 Forbidden!
        let mut unauth_probe_hdrs = normal_hdrs.clone();
        unauth_probe_hdrs.insert(crate::tenant::EVAL_PROBE_HEADER, probe_id.parse().unwrap());
        assert_eq!(
            resolve_request_project_binding(&unauth_probe_hdrs, Some("zen7"))
                .err()
                .map(|(s, _)| s),
            Some(StatusCode::FORBIDDEN)
        );

        // Authorized admin eval traffic with `x-hanzo-eval-probe` sees isolated probe binding!
        let mut admin_probe_hdrs =
            admin_headers(test_auth, Some(gw_auth), Some("org-iso"), Some("proj-live"));
        admin_probe_hdrs.insert(crate::tenant::PROJECT_HEADER, "proj-live".parse().unwrap());
        admin_probe_hdrs.insert(crate::tenant::EVAL_PROBE_HEADER, probe_id.parse().unwrap());
        let pinned_probe = resolve_request_project_binding(&admin_probe_hdrs, Some("zen7"))
            .unwrap()
            .expect("authorized admin eval request sees isolated probe");
        assert!(pinned_probe.is_eval_probe());
        assert_eq!(pinned_probe.namespace(), probe_ns);
        assert_eq!(
            pinned_probe.query_symbols("target", 4)[0].value,
            "CANDIDATE_PROBE_2_ANSWER"
        );

        // 2. Concurrent promotion of rev-0002 + in-flight request pinning + superseded SKU revocation!
        //    Two concurrent tasks contend for the per-namespace lock and serialize cleanly.
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let lock_a = namespace_lock(&prod_ns);
        let lock_b = namespace_lock(&prod_ns);
        let o1 = order.clone();
        let o2 = order.clone();
        let prod_ns_1 = prod_ns.clone();
        let prod_ns_2 = prod_ns.clone();
        let sku_r1_1 = sku_r1.clone();
        let sku_r2_2 = sku_r2.clone();
        let b_r2 = make_binding(&prod_ns, "rev-0002", &sku_r2, "PROD_REV_2_ANSWER", false);

        let t1 = tokio::spawn(async move {
            let _g = lock_a.lock().await;
            o1.lock().unwrap().push("promo-1-start");
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            o1.lock().unwrap().push("promo-1-end");
            let _ = &prod_ns_1;
        });
        let t2 = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            let _g = lock_b.lock().await;
            o2.lock().unwrap().push("promo-2-start");
            {
                let mut rt = runtime().write().unwrap();
                rt.active_by_namespace.insert(prod_ns_2, b_r2);
                rt.revoked_delta_skus.insert(sku_r1_1);
                rt.revoked_delta_skus.remove(&sku_r2_2);
            }
            o2.lock().unwrap().push("promo-2-end");
        });
        t1.await.unwrap();
        t2.await.unwrap();
        // Verify strict non-interleaved linearizability!
        let seq = order.lock().unwrap().clone();
        assert!(
            seq == vec![
                "promo-1-start",
                "promo-1-end",
                "promo-2-start",
                "promo-2-end"
            ] || seq
                == vec![
                    "promo-2-start",
                    "promo-2-end",
                    "promo-1-start",
                    "promo-1-end"
                ],
            "concurrent namespace promotions must never interleave: {seq:?}"
        );

        // In-flight `pinned_r1` STILL sees its immutable rev-0001 bank snapshot, while its revoked
        // superseded `sku_r1` is unreachable (`None`), and NEW requests immediately get rev-0002!
        assert_eq!(
            pinned_r1.query_symbols("target", 4)[0].value,
            "PROD_REV_1_ANSWER"
        );
        assert_eq!(
            pinned_r1.delta_sku_for_model(Some("zen7")),
            None,
            "superseded delta SKU must be revoked and unreachable"
        );
        let new_req = resolve_request_project_binding(&normal_hdrs, Some("zen7"))
            .unwrap()
            .expect("new request gets rev-0002");
        assert_eq!(new_req.revision(), "rev-0002");
        assert_eq!(
            new_req.delta_sku_for_model(Some("zen7")).as_deref(),
            Some(sku_r2.as_str())
        );
        assert_eq!(
            new_req.query_symbols("target", 4)[0].value,
            "PROD_REV_2_ANSWER"
        );

        // 3. Fail-closed deactivation failure injection + reconciliation routing block!
        //    (a) PLE bank unmount Err -> MUST return Err (never fake success!).
        let deact_bank_err = execute_atomic_deactivate_transaction(
            true,
            Some(&sku_r2),
            || Err("gpu busy".to_string()),
            |_sku| async { Ok(true) },
        )
        .await
        .expect_err("PLE bank unmount error must fail deactivation");
        assert!(deact_bank_err.contains("PLE memory bank unmount error"));

        //    (b) PLE bank removed=false -> MUST return Err (no `resp.removed || true`!).
        let deact_not_removed = execute_atomic_deactivate_transaction(
            true,
            None,
            || Ok((false, 1)),
            |_sku| async { Ok(true) },
        )
        .await
        .expect_err("removed=false for mounted bank must fail deactivation");
        assert!(deact_not_removed.contains("removed=false"));

        //    (c) Delta SKU unmount Err -> MUST return Err (never swallowed!).
        let deact_delta_err = execute_atomic_deactivate_transaction(
            true,
            Some(&sku_r2),
            || Ok((true, 2)),
            |_sku| async { Err("delta unmount timeout".to_string()) },
        )
        .await
        .expect_err("delta unmount error must fail deactivation");
        assert!(deact_delta_err.contains("delta unmount timeout"));

        //    (d) When deactivation fails, namespace is marked blocked -> routing fails closed 503
        //        until reconciled cleanly!
        {
            let mut rt = runtime().write().unwrap();
            rt.blocked_namespaces
                .insert(prod_ns.clone(), deact_delta_err.clone());
        }
        assert_eq!(
            resolve_request_project_binding(&normal_hdrs, Some("zen7"))
                .err()
                .map(|(s, _)| s),
            Some(StatusCode::SERVICE_UNAVAILABLE)
        );

        //    (e) Clean retry succeeds -> unblocks namespace cleanly!
        let clean = execute_atomic_deactivate_transaction(
            true,
            Some(&sku_r2),
            || Ok((true, 3)),
            |_sku| async { Ok(true) },
        )
        .await
        .expect("clean reconciliation unmount must succeed");
        assert_eq!(clean, (true, true, 3));

        // Cleanup runtime state & env vars.
        {
            let mut rt = runtime().write().unwrap();
            rt.active_by_namespace.remove(&prod_ns);
            rt.eval_probes_by_namespace.remove(&probe_ns);
            rt.blocked_namespaces.remove(&prod_ns);
            rt.revoked_delta_skus.remove(&sku_r1);
            rt.revoked_delta_skus.remove(&sku_r2);
        }
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
    }

    fn write_test_safetensors(
        path: &Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
        metadata: &[(&str, &str)],
    ) {
        let mut header_map = serde_json::Map::new();
        if !metadata.is_empty() {
            let mut meta_map = serde_json::Map::new();
            for (k, v) in metadata {
                meta_map.insert((*k).to_string(), Value::String((*v).to_string()));
            }
            header_map.insert("__metadata__".to_string(), Value::Object(meta_map));
        }
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header_map.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).unwrap();
    }

    #[tokio::test]
    async fn dense_only_activation_validation_delta_sha256_mismatch_and_deactivation() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_MEMORY_BANK_DIR");
        std::env::remove_var("HANZO_MEMORY_BANK_DIR");
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
        std::env::remove_var("HANZO_GATEWAY_SHARED_SECRET");
        let eval_key = "dense-eval-key";
        std::env::set_var("ENGINE_EVALUATOR_SECRET", eval_key);

        let dir = tempfile::tempdir().unwrap();
        let good_base = "a".repeat(64);
        let good_tok = "b".repeat(64);
        let delta_path = dir.path().join(DELTA_SAFETENSORS_FILE);
        let f32_zeros = [0u8; 16];
        write_test_safetensors(
            &delta_path,
            &[
                (
                    "model.layers.0.self_attn.o_proj.u.data",
                    "F32",
                    &[2, 2],
                    &f32_zeros,
                ),
                (
                    "model.layers.0.self_attn.o_proj.v.data",
                    "F32",
                    &[2, 2],
                    &f32_zeros,
                ),
            ],
            &[("parent_base_sha256", &good_base)],
        );
        let actual_delta_sha = sha256_file_hex(&delta_path).unwrap();

        // Checksums manifest covers ONLY delta.safetensors (NO project.hmem entry!).
        let cs_path = dir.path().join(CHECKSUMS_FILE);
        std::fs::write(
            &cs_path,
            format!("{actual_delta_sha}  {DELTA_SAFETENSORS_FILE}\n"),
        )
        .unwrap();

        // Immutable evaluation dataset manifest + authentic engine-evaluated receipt in delta dir.
        let eval_hashes = vec![
            example_content_sha256("Dense holdout case 1"),
            example_content_sha256("Dense holdout case 2"),
        ];
        let eval_lineage_sha = compute_example_lineage_sha256(&eval_hashes);
        let manifest = EvalDatasetManifest {
            schema_version: 1,
            dataset_id: "dense-proj-independent-v1".into(),
            classification: "project_independent".into(),
            example_sha256s: eval_hashes,
            disjoint_from_train_corpus_sha256: None,
        };
        let manifest_path = dir.path().join(EVAL_DATASET_MANIFEST_FILE);
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        std::fs::write(&manifest_path, &manifest_bytes).unwrap();
        let manifest_sha = sha256_bytes_hex(&manifest_bytes);

        let prod_ns = project_namespace(Some("org-dense"), "proj-dense");
        let receipt = issue_authenticated_eval_receipt(
            eval_key,
            "rev-0001",
            "proj-dense",
            Some("org-dense"),
            &prod_ns,
            "zen7",
            &good_base,
            &good_tok,
            "zen7-semantic-compiler-1.0",
            "",
            Some(&actual_delta_sha),
            "project_independent_probes",
            &manifest_sha,
            &eval_lineage_sha,
            None,
            0,
            Some(0.92),
            "passed",
            true,
            true,
            false,
        );
        let eval_receipt_path = dir.path().join(EVAL_RECEIPT_FILE);
        std::fs::write(
            &eval_receipt_path,
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();

        let identity = hanzo_engine::LearningModelIdentity {
            model_id: "zen7".into(),
            loaded_models: vec!["zen7".into()],
            base_model_sha256: Some(good_base.clone()),
            tokenizer_sha256: Some(good_tok.clone()),
            ple_supported: true,
            ple_head_width: 256,
            ple_hash_fingerprint: Some("deadbeef01234567".into()),
            engine_version: "1.7.110".into(),
            git_rev: Some("testrev".into()),
            ..Default::default()
        };

        // 1. Serde contract: omitting hmem_path works, bank_path alias works, delta_sha256 parses.
        let req_dense: ActivateProjectRequest = serde_json::from_value(json!({
            "project_id": "proj-dense",
            "org_id": "org-dense",
            "revision": "rev-0001",
            "delta_path": delta_path.display().to_string(),
            "delta_sha256": actual_delta_sha,
            "expected_base_model_sha256": good_base,
            "expected_tokenizer_sha256": good_tok,
        }))
        .expect("dense-only request without hmem_path must deserialize");
        assert!(req_dense.hmem_path.is_none());
        assert_eq!(
            req_dense.delta_sha256.as_deref(),
            Some(actual_delta_sha.as_str())
        );

        let req_alias: ActivateProjectRequest = serde_json::from_value(json!({
            "project_id": "proj-dense",
            "revision": "rev-0001",
            "bank_path": "/tmp/project.hmem",
        }))
        .expect("bank_path alias must deserialize into hmem_path");
        assert_eq!(req_alias.hmem_path.as_deref(), Some("/tmp/project.hmem"));

        // 2. Neither hmem_path nor delta_path -> 400 Bad Request!
        let req_empty: ActivateProjectRequest = serde_json::from_value(json!({
            "project_id": "proj-dense",
            "revision": "rev-0001",
            "expected_base_model_sha256": good_base,
            "expected_tokenizer_sha256": good_tok,
        }))
        .unwrap();
        assert_eq!(
            validate_activation_artifacts(
                &req_empty,
                "proj-dense",
                Some("org-dense"),
                &prod_ns,
                None,
                &identity
            )
            .err()
            .map(|(s, _)| s),
            Some(StatusCode::BAD_REQUEST)
        );

        // 3. delta_sha256 mismatch -> 409 Conflict!
        let mut req_bad_sha = req_dense.clone();
        req_bad_sha.delta_sha256 = Some("f".repeat(64));
        assert_eq!(
            validate_activation_artifacts(
                &req_bad_sha,
                "proj-dense",
                Some("org-dense"),
                &prod_ns,
                None,
                &identity
            )
            .err()
            .map(|(s, _)| s),
            Some(StatusCode::CONFLICT),
            "mismatched delta_sha256 must return 409 Conflict"
        );

        // 4. Unverifiable live engine identity -> 409 Conflict!
        let mut unverifiable_id = identity.clone();
        unverifiable_id.base_model_sha256 = None;
        assert_eq!(
            validate_activation_artifacts(
                &req_dense,
                "proj-dense",
                Some("org-dense"),
                &prod_ns,
                None,
                &unverifiable_id
            )
            .err()
            .map(|(s, _)| s),
            Some(StatusCode::CONFLICT)
        );

        // 5. Forbidden placeholder tensors -> 400 Bad Request!
        let ph_path = dir.path().join("placeholder.safetensors");
        write_test_safetensors(
            &ph_path,
            &[
                ("engram.project_memory", "F32", &[2, 2], &f32_zeros),
                (
                    "model.layers.0.self_attn.o_proj.u.data",
                    "F32",
                    &[2, 2],
                    &f32_zeros,
                ),
                (
                    "model.layers.0.self_attn.o_proj.v.data",
                    "F32",
                    &[2, 2],
                    &f32_zeros,
                ),
            ],
            &[("parent_base_sha256", &good_base)],
        );
        let mut req_ph = req_dense.clone();
        req_ph.delta_path = Some(ph_path.display().to_string());
        req_ph.delta_sha256 = None;
        assert_eq!(
            validate_activation_artifacts(
                &req_ph,
                "proj-dense",
                Some("org-dense"),
                &prod_ns,
                None,
                &identity
            )
            .err()
            .map(|(s, _)| s),
            Some(StatusCode::BAD_REQUEST),
            "placeholder tensors must be rejected"
        );

        // 6. Valid dense-only Activate succeeds with artifact_kind == compressed_delta_bundle & bank == None!
        let validated = validate_activation_artifacts(
            &req_dense,
            "proj-dense",
            Some("org-dense"),
            &prod_ns,
            None,
            &identity,
        )
        .expect("valid dense-only activation must pass validation");
        assert_eq!(validated.artifact_kind, ARTIFACT_KIND_COMPRESSED_DELTA);
        assert!(validated.loaded_hmem.is_none());
        assert!(validated.server_receipt_verified);
        let (_, val_delta_sha, val_sku, _) = validated.validated_delta.expect("validated delta");
        assert_eq!(val_delta_sha, actual_delta_sha);
        assert_eq!(val_sku, "org:org-dense:project:proj-dense:rev:rev-0001");

        // 7. Dense-only EvalProbe succeeds even without eval_receipt.json and uses isolated probe SKU!
        std::fs::remove_file(&eval_receipt_path).unwrap();
        let mut req_probe = req_dense.clone();
        req_probe.mode = ActivationMode::EvalProbe;
        req_probe.eval_probe_id = Some("probe-dense-1".into());
        let validated_probe = validate_activation_artifacts(
            &req_probe,
            "proj-dense",
            Some("org-dense"),
            &prod_ns,
            Some("probe-dense-1"),
            &identity,
        )
        .expect("dense-only EvalProbe must pass without eval_receipt.json");
        assert_eq!(
            validated_probe.artifact_kind,
            ARTIFACT_KIND_COMPRESSED_DELTA
        );
        assert!(!validated_probe.server_receipt_verified);
        let (_, _, probe_sku, _) = validated_probe.validated_delta.expect("probe delta");
        assert!(probe_sku.contains("probe-dense-1"));

        // 8. Commit dense-only binding (bank: None), verify symbol query skips gracefully,
        //    and verify deactivation returns deactivated=true, unmounted_delta=true, unmounted_hmem=false!
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.insert(
                prod_ns.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "proj-dense".into(),
                        org_id: Some("org-dense".into()),
                        namespace: prod_ns.clone(),
                        bank_id: "delta-proj-dense".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_COMPRESSED_DELTA.into(),
                        delta_sku: Some(val_sku.clone()),
                        delta_sha256: Some(val_delta_sha.clone()),
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 0,
                        activated_at: now_rfc3339(),
                    },
                    bank: None,
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: None,
                    delta_sha256: Some(val_delta_sha.clone()),
                    is_eval_probe: false,
                    mvcc_rev: 0,
                }),
            );
        }

        let scope_dense = RequestMemoryScope::namespaces(["public", prod_ns.as_str()]);
        assert!(
            query_activated_project_symbols(&scope_dense, "any query", 8).is_empty(),
            "dense-only binding with bank == None must be skipped cleanly"
        );

        let bank_unmount_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let delta_unmounted_skus = Arc::new(Mutex::new(Vec::<String>::new()));
        let b_flag = bank_unmount_called.clone();
        let d_list = delta_unmounted_skus.clone();
        let deact = deactivate_namespace_with_hooks(
            "proj-dense".into(),
            prod_ns.clone(),
            false,
            move |_model, _bank, _ns| {
                b_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok((true, 1))
            },
            move |sku| {
                let d_list = d_list.clone();
                async move {
                    d_list.lock().unwrap().push(sku);
                    Ok(true)
                }
            },
        )
        .await
        .expect("dense-only deactivation must succeed");
        assert!(deact.deactivated);
        assert!(deact.unmounted_delta);
        assert!(!deact.unmounted_hmem);
        assert!(!deact.unmounted_bank);
        assert!(!bank_unmount_called.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(*delta_unmounted_skus.lock().unwrap(), vec![val_sku.clone()]);

        // Cleanup
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.remove(&prod_ns);
            g.revoked_delta_skus.remove(&val_sku);
        }
        std::env::remove_var("ENGINE_EVALUATOR_SECRET");
    }

    #[test]
    fn shared_inference_dispatch_direct_sku_guard_and_attribution_headers() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let _iam = crate::iam::test_support::TestIamGuard::install();
        let test_auth = _iam.superadmin_jwt();
        let test_auth = test_auth.as_str();
        let gw_auth = "dispatch-gw";
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", gw_auth);

        let ns_a = project_namespace(Some("a"), "proj-a");
        let ns_b = project_namespace(Some("a"), "proj-b");
        let probe_id = "probe-a-1";
        let probe_ns_a = eval_probe_namespace(probe_id, Some("a"), "proj-a");

        let sku_a = project_delta_sku(Some("a"), "proj-a", "rev-0001");
        assert_eq!(sku_a, "org:a:project:proj-a:rev:rev-0001");
        let sha_a = "d".repeat(64);
        let sku_probe = eval_probe_delta_sku(probe_id, Some("a"), "proj-a", "rev-0002");
        let sha_probe = "e".repeat(64);

        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.insert(
                ns_a.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "proj-a".into(),
                        org_id: Some("a".into()),
                        namespace: ns_a.clone(),
                        bank_id: "delta-proj-a".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_COMPRESSED_DELTA.into(),
                        delta_sku: Some(sku_a.clone()),
                        delta_sha256: Some(sha_a.clone()),
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 0,
                        activated_at: now_rfc3339(),
                    },
                    bank: None,
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: None,
                    delta_sha256: Some(sha_a.clone()),
                    is_eval_probe: false,
                    mvcc_rev: 0,
                }),
            );
            g.eval_probes_by_namespace.insert(
                probe_ns_a.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "proj-a".into(),
                        org_id: Some("a".into()),
                        namespace: probe_ns_a.clone(),
                        bank_id: "delta-proj-a".into(),
                        revision: "rev-0002".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_COMPRESSED_DELTA.into(),
                        delta_sku: Some(sku_probe.clone()),
                        delta_sha256: Some(sha_probe.clone()),
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 0,
                        activated_at: now_rfc3339(),
                    },
                    bank: None,
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: None,
                    delta_sha256: Some(sha_probe.clone()),
                    is_eval_probe: true,
                    mvcc_rev: 0,
                }),
            );
            g.active_by_namespace.insert(
                ns_b.clone(),
                Arc::new(ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "proj-b".into(),
                        org_id: Some("a".into()),
                        namespace: ns_b.clone(),
                        bank_id: "project-proj-b".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        artifact_kind: ARTIFACT_KIND_HMEM.into(),
                        delta_sku: None,
                        delta_sha256: None,
                        jin_encoder_model_id: None,
                        jin_encoder_sha256: None,
                        retrieval_mode: RetrievalMode::Semantic,
                        symbol_entries: 0,
                        activated_at: now_rfc3339(),
                    },
                    bank: None,
                    jin_encoder: None,
                    retrieval_mode: None,
                    hmem_sha256: Some("9".repeat(64)),
                    delta_sha256: None,
                    is_eval_probe: false,
                    mvcc_rev: 1,
                }),
            );
        }

        let make_tenant_headers = |org: &str, proj: &str, allow: &str| {
            let mut h = HeaderMap::new();
            h.insert(crate::tenant::GATEWAY_AUTH_HEADER, gw_auth.parse().unwrap());
            h.insert(crate::tenant::ORG_HEADER, org.parse().unwrap());
            h.insert(crate::tenant::PROJECT_HEADER, proj.parse().unwrap());
            h.insert(
                crate::tenant::AUTHORIZED_PROJECTS_HEADER,
                allow.parse().unwrap(),
            );
            h
        };

        let h_proj_a = make_tenant_headers("a", "proj-a", "proj-a");
        let h_proj_b = make_tenant_headers("a", "proj-b", "proj-b");
        let h_other_org = make_tenant_headers("b", "proj-a", "proj-a");
        let h_unscoped = HeaderMap::new();

        // 1. Direct-SKU cross-project & unscoped callers MUST fail closed with 403 Forbidden!
        assert_eq!(
            resolve_and_authorize_inference_dispatch(&h_proj_b, Some(&sku_a))
                .err()
                .map(|(s, _)| s),
            Some(StatusCode::FORBIDDEN),
            "Project B requesting Project A's delta SKU directly must fail closed 403"
        );
        assert_eq!(
            resolve_and_authorize_inference_dispatch(&h_other_org, Some(&sku_a))
                .err()
                .map(|(s, _)| s),
            Some(StatusCode::FORBIDDEN),
            "Cross-org caller requesting Project A's delta SKU directly must fail closed 403"
        );
        assert_eq!(
            resolve_and_authorize_inference_dispatch(&h_unscoped, Some(&sku_a))
                .err()
                .map(|(s, _)| s),
            Some(StatusCode::FORBIDDEN),
            "Unscoped caller requesting Project A's delta SKU directly must fail closed 403"
        );
        for forbidden_sku in [
            "project:proj-a:rev:rev-0001",
            "eval_probe:probe-a-1:org:a:project:proj-a:rev:rev-0002",
            sku_probe.as_str(),
        ] {
            assert_eq!(
                resolve_and_authorize_inference_dispatch(&h_proj_a, Some(forbidden_sku))
                    .err()
                    .map(|(s, _)| s),
                Some(StatusCode::FORBIDDEN),
                "Normal Project A caller requesting '{forbidden_sku}' directly must fail closed 403"
            );
        }

        // 2. Authorized Project A caller succeeds BOTH via base model AND via its own exact SKU!
        let disp_via_base = resolve_and_authorize_inference_dispatch(&h_proj_a, Some("zen7"))
            .expect("Project A caller on base model routes to active delta SKU");
        assert_eq!(
            disp_via_base.effective_model_id.as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            disp_via_base.active_delta_sku.as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            disp_via_base.active_delta_sha256.as_deref(),
            Some(sha_a.as_str())
        );

        let disp_via_default = resolve_and_authorize_inference_dispatch(&h_proj_a, Some("default"))
            .expect("Project A caller on 'default' routes to active delta SKU");
        assert_eq!(
            disp_via_default.effective_model_id.as_deref(),
            Some(sku_a.as_str())
        );

        let disp_direct_self = resolve_and_authorize_inference_dispatch(&h_proj_a, Some(&sku_a))
            .expect("Project A authorized caller requesting its own exact SKU succeeds");
        assert_eq!(
            disp_direct_self.effective_model_id.as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            disp_direct_self.active_delta_sku.as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            disp_direct_self.active_delta_sha256.as_deref(),
            Some(sha_a.as_str())
        );

        // 3. Authorized admin + eval_probe caller succeeds for its exact probe SKU!
        let mut h_probe_admin = admin_headers(test_auth, Some(gw_auth), Some("a"), Some("proj-a"));
        h_probe_admin.insert(crate::tenant::PROJECT_HEADER, "proj-a".parse().unwrap());
        h_probe_admin.insert(crate::tenant::EVAL_PROBE_HEADER, probe_id.parse().unwrap());
        let disp_probe = resolve_and_authorize_inference_dispatch(&h_probe_admin, Some(&sku_probe))
            .expect("authorized admin probe caller requesting its own probe SKU succeeds");
        assert_eq!(
            disp_probe.effective_model_id.as_deref(),
            Some(sku_probe.as_str())
        );
        assert_eq!(
            disp_probe.active_delta_sha256.as_deref(),
            Some(sha_probe.as_str())
        );

        // 4. Attribution headers: emitted when active, absent when inactive!
        let mut active_hdrs = HeaderMap::new();
        attach_delta_attribution_headers(&mut active_hdrs, &disp_via_base);
        assert_eq!(
            active_hdrs
                .get(DELTA_SHA256_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some(sha_a.as_str())
        );
        assert_eq!(
            active_hdrs
                .get(DELTA_SKU_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some(sku_a.as_str())
        );

        let disp_inactive = resolve_and_authorize_inference_dispatch(&h_unscoped, Some("zen7"))
            .expect("unscoped caller on base model succeeds without delta");
        assert_eq!(disp_inactive.effective_model_id.as_deref(), Some("zen7"));
        assert!(disp_inactive.active_delta_sku.is_none());
        assert!(disp_inactive.active_delta_sha256.is_none());
        let mut inactive_hdrs = HeaderMap::new();
        attach_delta_attribution_headers(&mut inactive_hdrs, &disp_inactive);
        assert!(inactive_hdrs.get(DELTA_SHA256_HEADER).is_none());
        assert!(inactive_hdrs.get(DELTA_SKU_HEADER).is_none());

        let disp_proj_b_no_delta =
            resolve_and_authorize_inference_dispatch(&h_proj_b, Some("zen7"))
                .expect("Project B with .hmem-only succeeds without delta headers");
        assert!(disp_proj_b_no_delta.active_delta_sku.is_none());
        let mut proj_b_hdrs = HeaderMap::new();
        attach_delta_attribution_headers(&mut proj_b_hdrs, &disp_proj_b_no_delta);
        assert!(proj_b_hdrs.get(DELTA_SHA256_HEADER).is_none());
        assert!(proj_b_hdrs.get(DELTA_SKU_HEADER).is_none());

        // Cleanup
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.remove(&ns_a);
            g.active_by_namespace.remove(&ns_b);
            g.eval_probes_by_namespace.remove(&probe_ns_a);
        }
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
    }

    fn make_test_symbol_binding(
        org: Option<&str>,
        project_id: &str,
        revision: &str,
        is_eval_probe: bool,
        ns_override: Option<String>,
        entries: &[(&str, &str)],
    ) -> Arc<ActiveProjectBinding> {
        let ns = ns_override.unwrap_or_else(|| project_namespace(org, project_id));
        let bank_id = format!("project-{project_id}");
        let mut bank = MemoryBank::new(
            bank_id.clone(),
            ns.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &(k, v) in entries {
            bank.symbol_index.insert(k.to_string(), v.to_string());
        }
        Arc::new(ActiveProjectBinding {
            summary: ActiveProjectSummary {
                project_id: project_id.to_string(),
                org_id: org.map(str::to_string),
                namespace: ns,
                bank_id,
                revision: revision.to_string(),
                model_id: "zen7".to_string(),
                artifact_kind: ARTIFACT_KIND_HMEM.to_string(),
                delta_sku: None,
                delta_sha256: None,
                jin_encoder_model_id: None,
                jin_encoder_sha256: None,
                retrieval_mode: RetrievalMode::Semantic,
                symbol_entries: entries.len(),
                activated_at: now_rfc3339(),
            },
            bank: Some(Arc::new(bank)),
            jin_encoder: None,
            retrieval_mode: None,
            hmem_sha256: Some("a".repeat(64)),
            delta_sha256: None,
            is_eval_probe,
            mvcc_rev: 1,
        })
    }

    #[test]
    fn jepa_semantic_paraphrase_multiview_recall_and_exact_symbol_rank() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var(crate::semantic_memory::ENGINE_RETRIEVAL_MODE_ENV);
        std::env::remove_var(crate::semantic_memory::RETRIEVAL_MODE_ENV);

        let entries: &[(&str, &str)] = &[
            (
                "symbol:find_customer_by_email",
                "fn find_customer_by_email(addr: &str) -> Option<Customer> — locates active customer profile",
            ),
            (
                "api:customers_lookup",
                "GET /v1/customers?email={addr} -> 200 CustomerRecord (read-only customer query)",
            ),
            (
                "symbol:create_customer",
                "POST /v1/customers — registers a new customer account with billing profile",
            ),
            (
                "symbol:delete_customer",
                "DELETE /v1/customers/{id} — permanently removes a customer record and purges contact data",
            ),
            (
                "cfg:retry_backoff",
                "Outbound RPC client uses exponential jitter backoff with 5 attempts",
            ),
            (
                "cfg:cache_ttl",
                "Session cache entries expire after 900 seconds of inactivity",
            ),
        ];

        let binding = make_test_symbol_binding(
            Some("org-jepa"),
            "commerce-api",
            "rev-0001",
            false,
            None,
            entries,
        );

        // 1. Paraphrase query with low/zero token overlap surfaces BOTH aligned views
        //    (`symbol:find_customer_by_email` and `api:customers_lookup`) and excludes CRUD opposites.
        let hits = binding.query_symbols_with_mode(
            "look up an existing buyer by mail address",
            3,
            RetrievalMode::Semantic,
        );
        assert!(
            !hits.is_empty(),
            "paraphrase query must retrieve customer lookup facts"
        );
        let keys: Vec<&str> = hits.iter().map(|h| h.key.as_str()).collect();
        assert!(
            keys.contains(&"symbol:find_customer_by_email"),
            "expected symbol:find_customer_by_email in {keys:?}"
        );
        assert!(
            keys.contains(&"api:customers_lookup"),
            "expected multi-view api:customers_lookup in {keys:?}"
        );
        assert!(
            !keys.contains(&"symbol:delete_customer") && !keys.contains(&"symbol:create_customer"),
            "lookup query must not confuse with create/delete: {keys:?}"
        );

        // 2. Exact symbol queries always keep the exact symbol at rank 1.
        for exact in [
            "find_customer_by_email",
            "create_customer",
            "delete_customer",
        ] {
            let exact_hits = binding.query_symbols_with_mode(exact, 3, RetrievalMode::Semantic);
            assert!(
                !exact_hits.is_empty(),
                "exact query '{exact}' must return hit"
            );
            assert_eq!(
                exact_hits[0].key,
                format!("symbol:{exact}"),
                "exact symbol '{exact}' must rank #1"
            );
        }

        // 3. `max_hits` cap is strictly respected (including max_hits == 1 and 0).
        assert!(binding
            .query_symbols("find_customer_by_email", 0)
            .is_empty());
        assert_eq!(
            binding
                .query_symbols("look up an existing buyer by mail address", 1)
                .len(),
            1
        );

        // 4. Env mode toggle cleanly selects A0 (`lexical`) vs A1 (`semantic`).
        std::env::set_var(crate::semantic_memory::RETRIEVAL_MODE_ENV, "lexical");
        assert_eq!(RetrievalMode::from_env(), RetrievalMode::Lexical);
        let a0_via_env = binding.query_symbols("fetch shopper profile via inbox", 2);
        assert_eq!(a0_via_env.len(), 2);

        std::env::set_var(crate::semantic_memory::RETRIEVAL_MODE_ENV, "semantic");
        assert_eq!(RetrievalMode::from_env(), RetrievalMode::Semantic);
        let a1_via_env = binding.query_symbols("fetch shopper profile via inbox", 2);
        assert!(
            a1_via_env.iter().any(
                |h| h.key == "symbol:find_customer_by_email" || h.key == "api:customers_lookup"
            ),
            "A1 via env must recall customer lookup: {a1_via_env:?}"
        );

        std::env::remove_var(crate::semantic_memory::RETRIEVAL_MODE_ENV);
    }

    #[test]
    fn jepa_semantic_memory_distinguishes_actions_and_pre_post_state_transitions() {
        let entries: &[(&str, &str)] = &[
            (
                "symbol:find_customer_by_email",
                "GET /v1/customers?email={addr} — locates an active customer record from email.",
            ),
            (
                "symbol:create_customer",
                "POST /v1/customers — registers a new customer account with email and billing profile.",
            ),
            (
                "symbol:update_customer_email",
                "PATCH /v1/customers/{id} — modifies an existing customer contact email address.",
            ),
            (
                "symbol:delete_customer",
                "DELETE /v1/customers/{id} — permanently removes a customer record and purges email.",
            ),
            (
                "fact:order_state_before_capture",
                "Pre-capture order state: before payment settlement, status is authorized_pending with inventory reserved and card funds held.",
            ),
            (
                "fact:order_state_after_capture",
                "Post-capture order state: after payment settlement, status transitions to settled_paid with ledger credited and receipt finalized.",
            ),
            (
                "fact:namespace_active_state",
                "When activation passes verification, the project namespace is active, healthy, and mounted for traffic.",
            ),
            (
                "fact:namespace_blocked_state",
                "When unmount fails, the project namespace is blocked, inactive, and fails closed with 503 until reconciled.",
            ),
        ];

        let binding = make_test_symbol_binding(
            Some("org-state"),
            "ledger-svc",
            "rev-0003",
            false,
            None,
            entries,
        );

        // Action polarity: Read vs Create vs Update vs Delete on identical customer/email domain.
        let read_hits =
            binding.query_symbols_with_mode("find a customer by email", 4, RetrievalMode::Semantic);
        assert_eq!(read_hits[0].key, "symbol:find_customer_by_email");
        assert!(
            read_hits.iter().all(|h| h.key != "symbol:delete_customer"
                && h.key != "symbol:create_customer"
                && h.key != "symbol:update_customer_email"),
            "READ query must not return CREATE/UPDATE/DELETE collisions: {read_hits:?}"
        );

        let create_hits = binding.query_symbols_with_mode(
            "onboard a new shopper account with email",
            4,
            RetrievalMode::Semantic,
        );
        assert_eq!(create_hits[0].key, "symbol:create_customer");
        assert!(
            create_hits
                .iter()
                .all(|h| h.key != "symbol:delete_customer"
                    && h.key != "symbol:find_customer_by_email"),
            "CREATE query must not return READ/DELETE collisions: {create_hits:?}"
        );

        let update_hits = binding.query_symbols_with_mode(
            "modify buyer email address",
            4,
            RetrievalMode::Semantic,
        );
        assert_eq!(update_hits[0].key, "symbol:update_customer_email");
        assert!(
            update_hits
                .iter()
                .all(|h| h.key != "symbol:delete_customer" && h.key != "symbol:create_customer"),
            "UPDATE query must not return CREATE/DELETE collisions: {update_hits:?}"
        );

        let delete_hits = binding.query_symbols_with_mode(
            "permanently remove a customer record",
            4,
            RetrievalMode::Semantic,
        );
        assert_eq!(delete_hits[0].key, "symbol:delete_customer");
        assert!(
            delete_hits
                .iter()
                .all(|h| h.key != "symbol:create_customer"
                    && h.key != "symbol:find_customer_by_email"),
            "DELETE query must not return READ/CREATE collisions: {delete_hits:?}"
        );

        // Pre-action vs post-action state transition distinction.
        let pre_hits = binding.query_symbols_with_mode(
            "what is the order status before payment is captured?",
            3,
            RetrievalMode::Semantic,
        );
        assert_eq!(pre_hits[0].key, "fact:order_state_before_capture");
        assert!(
            pre_hits
                .iter()
                .all(|h| h.key != "fact:order_state_after_capture"),
            "PRE-state query must not collapse onto POST-state entry: {pre_hits:?}"
        );

        let post_hits = binding.query_symbols_with_mode(
            "what is the order status after payment settles?",
            3,
            RetrievalMode::Semantic,
        );
        assert_eq!(post_hits[0].key, "fact:order_state_after_capture");
        assert!(
            post_hits
                .iter()
                .all(|h| h.key != "fact:order_state_before_capture"),
            "POST-state query must not collapse onto PRE-state entry: {post_hits:?}"
        );

        // Outcome polarity: active/healthy vs blocked/failed namespace state.
        let blocked_hits = binding.query_symbols_with_mode(
            "what happens when a project namespace fails and is blocked?",
            2,
            RetrievalMode::Semantic,
        );
        assert_eq!(blocked_hits[0].key, "fact:namespace_blocked_state");
        assert!(
            blocked_hits
                .iter()
                .all(|h| h.key != "fact:namespace_active_state"),
            "FAILED/BLOCKED query must not collapse onto ACTIVE state entry: {blocked_hits:?}"
        );
    }

    #[test]
    fn jepa_semantic_retrieval_enforces_tenant_and_revision_pinning_isolation() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let _iam = crate::iam::test_support::TestIamGuard::install();
        let test_auth = _iam.superadmin_jwt();
        let test_auth = test_auth.as_str();
        let gw_auth = "jepa-iso-gw";
        std::env::set_var("ENGINE_GATEWAY_SHARED_SECRET", gw_auth);
        std::env::remove_var(crate::semantic_memory::ENGINE_RETRIEVAL_MODE_ENV);
        std::env::remove_var(crate::semantic_memory::RETRIEVAL_MODE_ENV);

        let ns_alpha = project_namespace(Some("org-sem-a"), "billing");
        let ns_beta = project_namespace(Some("org-sem-b"), "billing");
        let probe_id = "probe-jepa-r2";
        let ns_probe = eval_probe_namespace(probe_id, Some("org-sem-a"), "billing");

        let bind_alpha_r1 = make_test_symbol_binding(
            Some("org-sem-a"),
            "billing",
            "rev-0001",
            false,
            Some(ns_alpha.clone()),
            &[(
                "symbol:find_customer_by_email",
                "ALPHA_R1: GET /v1/customers?email={addr} — locates customer in Alpha Rev1.",
            )],
        );
        let bind_alpha_r2 = make_test_symbol_binding(
            Some("org-sem-a"),
            "billing",
            "rev-0002",
            false,
            Some(ns_alpha.clone()),
            &[(
                "symbol:find_customer_by_email",
                "ALPHA_R2: GET /v1/customers?email={addr} — locates customer in Alpha Rev2.",
            )],
        );
        let bind_probe = make_test_symbol_binding(
            Some("org-sem-a"),
            "billing",
            "rev-0002",
            true,
            Some(ns_probe.clone()),
            &[(
                "fact:buyer_mail_lookup_probe",
                "PROBE_ONLY: look up an existing buyer by email address in isolated probe.",
            )],
        );
        let bind_beta = make_test_symbol_binding(
            Some("org-sem-b"),
            "billing",
            "rev-0001",
            false,
            Some(ns_beta.clone()),
            &[(
                "fact:buyer_mail_lookup_beta",
                "BETA_SECRET: look up an existing buyer by email address in Org Beta.",
            )],
        );

        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace
                .insert(ns_alpha.clone(), bind_alpha_r1.clone());
            g.active_by_namespace.insert(ns_beta.clone(), bind_beta);
            g.eval_probes_by_namespace
                .insert(ns_probe.clone(), bind_probe);
        }

        // 1. Cross-org & EvalProbe isolation via `query_activated_project_symbols`:
        //    Even though Org Beta and EvalProbe have verbatim semantic/lexical matches for
        //    "look up an existing buyer by email address", Org Alpha's scope MUST ONLY return
        //    ALPHA_R1 and NEVER leak BETA_SECRET or PROBE_ONLY!
        let scope_alpha = RequestMemoryScope::namespaces(["public", ns_alpha.as_str()]);
        let scope_public = RequestMemoryScope::public_only();

        let alpha_hits = query_activated_project_symbols_with_mode(
            &scope_alpha,
            "look up an existing buyer by email address",
            8,
            RetrievalMode::Semantic,
        );
        assert_eq!(alpha_hits.len(), 1);
        assert!(alpha_hits[0].value.contains("ALPHA_R1"));
        assert!(!alpha_hits[0].value.contains("BETA_SECRET"));
        assert!(!alpha_hits[0].value.contains("PROBE_ONLY"));

        let pub_hits = query_activated_project_symbols_with_mode(
            &scope_public,
            "look up an existing buyer by email address",
            8,
            RetrievalMode::Semantic,
        );
        assert!(
            pub_hits.is_empty(),
            "public scope must never retrieve private semantic hits"
        );

        // 2. Revision pinning isolation: pin an in-flight request to rev-0001, promote rev-0002,
        //    and verify the pinned binding still resolves ONLY rev-0001 via semantic query while
        //    new requests resolve rev-0002.
        let mut req_hdrs = HeaderMap::new();
        req_hdrs.insert(crate::tenant::GATEWAY_AUTH_HEADER, gw_auth.parse().unwrap());
        req_hdrs.insert(crate::tenant::ORG_HEADER, "org-sem-a".parse().unwrap());
        req_hdrs.insert(crate::tenant::PROJECT_HEADER, "billing".parse().unwrap());
        req_hdrs.insert(
            crate::tenant::AUTHORIZED_PROJECTS_HEADER,
            "billing".parse().unwrap(),
        );

        let pinned_r1 = resolve_request_project_binding(&req_hdrs, Some("zen7"))
            .unwrap()
            .expect("pinned rev-0001");
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace
                .insert(ns_alpha.clone(), bind_alpha_r2);
        }
        let new_r2 = resolve_request_project_binding(&req_hdrs, Some("zen7"))
            .unwrap()
            .expect("new rev-0002");

        let pinned_hits = pinned_r1.query_symbols("look up an existing buyer by mail address", 4);
        assert_eq!(pinned_hits.len(), 1);
        assert!(pinned_hits[0].value.contains("ALPHA_R1"));

        let new_hits = new_r2.query_symbols("look up an existing buyer by mail address", 4);
        assert_eq!(new_hits.len(), 1);
        assert!(new_hits[0].value.contains("ALPHA_R2"));

        // 3. Blocked namespace fails closed for semantic queries too.
        {
            let mut g = runtime().write().unwrap();
            g.blocked_namespaces
                .insert(ns_alpha.clone(), "pending unmount reconciliation".into());
        }
        assert!(
            query_activated_project_symbols_with_mode(
                &scope_alpha,
                "look up an existing buyer by email address",
                8,
                RetrievalMode::Semantic,
            )
            .is_empty(),
            "blocked namespace must yield zero semantic hits"
        );

        // Cleanup
        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.remove(&ns_alpha);
            g.active_by_namespace.remove(&ns_beta);
            g.eval_probes_by_namespace.remove(&ns_probe);
            g.blocked_namespaces.remove(&ns_alpha);
        }
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
    }

    #[test]
    fn jepa_arm_a0_vs_arm_a1_benchmark_recall_and_precision() {
        // Realistic 28-entry authorized project memory bank with overlapping entity vocabulary,
        // multi-view entries, CRUD action siblings, and pre/post state transition pairs.
        let bank_entries: &[(&str, &str)] = &[
            (
                "api:customers_lookup",
                "GET /v1/customers?email={addr} -> 200 CustomerRecord (read-only customer query)",
            ),
            (
                "cfg:audit_telemetry_retention",
                "Structured audit spans and metric logs are retained for 90 days in cold storage.",
            ),
            (
                "cfg:background_job_queue",
                "Asynchronous worker pipeline schedules batch cron jobs with concurrency 32.",
            ),
            (
                "cfg:cache_ttl_policy",
                "In-memory kv buffer entries hold a 300 second ttl duration before eviction.",
            ),
            (
                "cfg:cluster_mesh_routing",
                "Regional pod replicas route internal mesh RPC over mTLS port 9630.",
            ),
            (
                "cfg:database_connection_pool",
                "Primary postgres datastore maintains 64 pooled sql connections per replica.",
            ),
            (
                "cfg:health_readiness_probe",
                "Kubernetes liveness and readiness heartbeat checks run every 10 seconds.",
            ),
            (
                "cfg:hmem_revision_pinning",
                "Active project memory banks pin an immutable mvcc snapshot per request.",
            ),
            (
                "cfg:inventory_stock_reservation",
                "Warehouse catalog locks product sku stock for 15 minutes during checkout.",
            ),
            (
                "cfg:rate_limit_quota",
                "Per-tenant API traffic cap enforces a 1200 rpm quota budget.",
            ),
            (
                "cfg:rbac_allowlist_policy",
                "Hosted gateway enforces project membership allowlist and role privilege checks.",
            ),
            (
                "cfg:retry_backoff_policy",
                "Outbound RPC redrive uses 5 attempts with exponential backoff jitter.",
            ),
            (
                "cfg:secret_hmac_signing",
                "Qualification receipts require HMAC-SHA256 signature check with evaluator key.",
            ),
            (
                "cfg:tls_certificate_rotation",
                "Edge ingress rotates TLS certificates automatically 14 days prior to expiration.",
            ),
            (
                "cfg:webhook_delivery_timeout",
                "Outbound event callback hooks enforce a 5000ms deadline per dispatch.",
            ),
            (
                "fact:order_state_after_capture",
                "Post-capture order state: after payment settlement, status is settled_paid with ledger credited and receipt finalized.",
            ),
            (
                "fact:order_state_before_capture",
                "Pre-capture order state: before payment settlement, status is authorized_pending with inventory reserved and card funds held.",
            ),
            (
                "fact:release_active_healthy",
                "When rollout passes qualification, the release revision is active, verified, and serving traffic.",
            ),
            (
                "fact:release_reverted_failed",
                "When rollout verification fails, deployment is rolled back, revoked, and blocked from serving.",
            ),
            (
                "schema:api_payload_contract",
                "Canonical JSON payload struct validates strict snake_case fields for all v1 endpoints.",
            ),
            (
                "symbol:create_customer",
                "POST /v1/customers — registers a new customer account with email and billing profile.",
            ),
            (
                "symbol:delete_customer",
                "DELETE /v1/customers/{id} — permanently removes a customer record and purges email.",
            ),
            (
                "symbol:find_customer_by_email",
                "fn find_customer_by_email(addr: &str) -> Option<Customer> — locates active customer profile via email.",
            ),
            (
                "symbol:inspect_session_claims",
                "GET /v1/sessions/{id} — reads active jwt session claims and principal scope.",
            ),
            (
                "symbol:issue_login_session",
                "POST /v1/sessions — creates a new authenticated login session and mints bearer token.",
            ),
            (
                "symbol:promote_release_rollout",
                "PATCH /v1/releases/{rev} — upgrades and promotes a qualified rollout revision.",
            ),
            (
                "symbol:revoke_expired_session",
                "DELETE /v1/sessions/{id} — revokes an expired login session and invalidates cookie.",
            ),
            (
                "symbol:update_customer_email",
                "PATCH /v1/customers/{id} — modifies an existing customer contact email address.",
            ),
        ];

        struct BenchCase {
            name: &'static str,
            query: &'static str,
            relevant: &'static [&'static str],
            /// Forbidden conflicting-action / opposite-state keys that must not be confused.
            conflicting: &'static [&'static str],
        }

        let cases: &[BenchCase] = &[
            BenchCase {
                name: "paraphrase_buyer_inbox_zero_overlap",
                query: "look up an existing buyer via inbox",
                relevant: &["symbol:find_customer_by_email", "api:customers_lookup"],
                conflicting: &["symbol:create_customer", "symbol:delete_customer"],
            },
            BenchCase {
                name: "paraphrase_shopper_electronic_mail",
                query: "fetch a shopper profile using electronic mail",
                relevant: &["symbol:find_customer_by_email", "api:customers_lookup"],
                conflicting: &["symbol:create_customer", "symbol:delete_customer"],
            },
            BenchCase {
                name: "action_delete_client_zero_overlap",
                query: "permanently wipe a buyer profile",
                relevant: &["symbol:delete_customer"],
                conflicting: &[
                    "symbol:find_customer_by_email",
                    "symbol:create_customer",
                    "symbol:update_customer_email",
                ],
            },
            BenchCase {
                name: "action_create_purchaser_paraphrase",
                query: "onboard a new shopper with invoice details",
                relevant: &["symbol:create_customer"],
                conflicting: &["symbol:find_customer_by_email", "symbol:delete_customer"],
            },
            BenchCase {
                name: "action_update_buyer_contact",
                query: "edit an existing buyer inbox contact",
                relevant: &["symbol:update_customer_email"],
                conflicting: &["symbol:delete_customer", "symbol:create_customer"],
            },
            BenchCase {
                name: "action_revoke_login_cookie",
                query: "drop an expired signin bearer",
                relevant: &["symbol:revoke_expired_session"],
                conflicting: &[
                    "symbol:issue_login_session",
                    "symbol:inspect_session_claims",
                ],
            },
            BenchCase {
                name: "action_create_bearer_login",
                query: "spawn a fresh signin jwt",
                relevant: &["symbol:issue_login_session"],
                conflicting: &[
                    "symbol:revoke_expired_session",
                    "symbol:inspect_session_claims",
                ],
            },
            BenchCase {
                name: "action_read_session_claims",
                query: "inspect active login member permissions",
                relevant: &["symbol:inspect_session_claims"],
                conflicting: &[
                    "symbol:revoke_expired_session",
                    "symbol:issue_login_session",
                ],
            },
            BenchCase {
                name: "state_pre_capture_purchase",
                query: "what is the purchase state prior to card settlement?",
                relevant: &["fact:order_state_before_capture"],
                conflicting: &["fact:order_state_after_capture"],
            },
            BenchCase {
                name: "state_post_capture_purchase",
                query: "what is the purchase status after payment completes?",
                relevant: &["fact:order_state_after_capture"],
                conflicting: &["fact:order_state_before_capture"],
            },
            BenchCase {
                name: "state_failed_reverted_rollout",
                query: "what happens when a release fails and is blocked?",
                relevant: &["fact:release_reverted_failed"],
                conflicting: &["fact:release_active_healthy"],
            },
            BenchCase {
                name: "infra_paraphrase_retry_zero_overlap",
                query: "how many reconnect tries for outbound handler?",
                relevant: &["cfg:retry_backoff_policy"],
                conflicting: &[],
            },
            BenchCase {
                name: "infra_paraphrase_throttle_zero_overlap",
                query: "what is the throttle ceiling for a workspace?",
                relevant: &["cfg:rate_limit_quota"],
                conflicting: &[],
            },
            BenchCase {
                name: "infra_paraphrase_cache_zero_overlap",
                query: "how long do memoized items stay before expiry?",
                relevant: &["cfg:cache_ttl_policy"],
                conflicting: &[],
            },
            BenchCase {
                name: "exact_symbol_find_customer",
                query: "find_customer_by_email",
                relevant: &["symbol:find_customer_by_email"],
                conflicting: &["symbol:delete_customer", "symbol:create_customer"],
            },
        ];

        let binding = make_test_symbol_binding(
            Some("org-bench"),
            "jepa-eval",
            "rev-0001",
            false,
            None,
            bank_entries,
        );

        #[derive(Default)]
        struct EvalMetrics {
            recall_at_1: f64,
            precision_at_1: f64,
            recall_at_3: f64,
            precision_at_3: f64,
            mrr_at_3: f64,
            confusion_rate_at_3: f64,
            exact_symbol_top1: f64,
        }

        let evaluate = |mode: RetrievalMode| -> EvalMetrics {
            let mut m = EvalMetrics::default();
            let mut conflict_eligible = 0usize;
            let mut conflict_hits = 0usize;
            for case in cases {
                let hits = binding.query_symbols_with_mode(case.query, 3, mode);
                let top1_keys: Vec<&str> = hits.iter().take(1).map(|h| h.key.as_str()).collect();
                let top3_keys: Vec<&str> = hits.iter().take(3).map(|h| h.key.as_str()).collect();

                let rel_in_1 = top1_keys
                    .iter()
                    .filter(|k| case.relevant.contains(k))
                    .count();
                let rel_in_3 = top3_keys
                    .iter()
                    .filter(|k| case.relevant.contains(k))
                    .count();

                m.recall_at_1 += rel_in_1 as f64 / case.relevant.len() as f64;
                m.precision_at_1 += if top1_keys.is_empty() {
                    0.0
                } else {
                    rel_in_1 as f64 / top1_keys.len() as f64
                };
                m.recall_at_3 += rel_in_3 as f64 / case.relevant.len() as f64;
                m.precision_at_3 += if top3_keys.is_empty() {
                    0.0
                } else {
                    rel_in_3 as f64 / top3_keys.len() as f64
                };

                if let Some(pos) = top3_keys.iter().position(|k| case.relevant.contains(k)) {
                    m.mrr_at_3 += 1.0 / (pos as f64 + 1.0);
                }
                if !case.conflicting.is_empty() {
                    conflict_eligible += 1;
                    if top3_keys.iter().any(|k| case.conflicting.contains(k)) {
                        conflict_hits += 1;
                    }
                }
                if case.name == "exact_symbol_find_customer" && rel_in_1 == 1 {
                    m.exact_symbol_top1 = 1.0;
                }
            }
            let n = cases.len() as f64;
            m.recall_at_1 /= n;
            m.precision_at_1 /= n;
            m.recall_at_3 /= n;
            m.precision_at_3 /= n;
            m.mrr_at_3 /= n;
            m.confusion_rate_at_3 = if conflict_eligible > 0 {
                conflict_hits as f64 / conflict_eligible as f64
            } else {
                0.0
            };
            m
        };

        let a0 = evaluate(RetrievalMode::Lexical);
        let a1 = evaluate(RetrievalMode::Semantic);

        println!(
            "\n=== JEPA Semantic Memory Benchmark (n={} queries, {} bank entries) ===",
            cases.len(),
            bank_entries.len()
        );
        println!(
            "Arm A0 (lexical)  : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Action/StateConfusion@3={:.3} ExactSym@1={:.3}",
            a0.recall_at_1,
            a0.precision_at_1,
            a0.recall_at_3,
            a0.precision_at_3,
            a0.mrr_at_3,
            a0.confusion_rate_at_3,
            a0.exact_symbol_top1
        );
        println!(
            "Arm A1 (semantic) : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Action/StateConfusion@3={:.3} ExactSym@1={:.3}",
            a1.recall_at_1,
            a1.precision_at_1,
            a1.recall_at_3,
            a1.precision_at_3,
            a1.mrr_at_3,
            a1.confusion_rate_at_3,
            a1.exact_symbol_top1
        );

        assert!(
            a1.recall_at_1 > a0.recall_at_1 + 0.25,
            "A1 R@1 ({:.3}) must substantially beat A0 R@1 ({:.3})",
            a1.recall_at_1,
            a0.recall_at_1
        );
        assert!(
            a1.recall_at_3 >= 0.90 && a1.recall_at_3 > a0.recall_at_3 + 0.20,
            "A1 R@3 ({:.3}) must reach >=0.90 and substantially beat A0 R@3 ({:.3})",
            a1.recall_at_3,
            a0.recall_at_3
        );
        assert!(
            a1.precision_at_3 > a0.precision_at_3 + 0.20,
            "A1 P@3 ({:.3}) must substantially beat A0 P@3 ({:.3})",
            a1.precision_at_3,
            a0.precision_at_3
        );
        assert!(
            a1.mrr_at_3 >= 0.90 && a1.mrr_at_3 > a0.mrr_at_3 + 0.20,
            "A1 MRR@3 ({:.3}) must reach >=0.90 and beat A0 ({:.3})",
            a1.mrr_at_3,
            a0.mrr_at_3
        );
        assert!(
            a1.confusion_rate_at_3 < a0.confusion_rate_at_3 && a1.confusion_rate_at_3 <= 0.05,
            "A1 action/state confusion@3 ({:.3}) must be <=0.05 and strictly below A0 ({:.3})",
            a1.confusion_rate_at_3,
            a0.confusion_rate_at_3
        );
        assert_eq!(
            a1.exact_symbol_top1, 1.0,
            "A1 must preserve exact-symbol top-1 hit"
        );
    }

    fn identity_jin_bundle(
        scope: &JinScope,
        model_id: &str,
    ) -> crate::semantic_memory::JinProjectionBundle {
        let base_dim = crate::semantic_memory::DEFAULT_EMBEDDING_DIM;
        let base = JepaHashProjector::new(base_dim);
        let d = base.content_dim();
        let mut data = vec![0.0f32; d * d];
        for i in 0..d {
            data[i * d + i] = 1.0;
        }
        crate::semantic_memory::JinProjectionBundle {
            schema: crate::semantic_memory::JIN_ENCODER_PROJECTION_SCHEMA.to_string(),
            model_id: model_id.to_string(),
            scope: scope.clone(),
            base_dim,
            input_dim: d,
            latent_dim: d,
            kind: crate::semantic_memory::JinProjectionKind::Linear,
            layer1: crate::semantic_memory::JinProjectionLayer {
                weight: crate::semantic_memory::JinMatrix {
                    rows: d,
                    cols: d,
                    data,
                },
                bias: vec![0.0; d],
            },
            layer2: None,
            residual_scale: 1.0,
        }
    }

    #[test]
    fn jin_runtime_loader_loads_disk_bundle_verifies_sha256_and_hits_semantic_memory() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let weights_dir = tmp.path().join(".hanzo").join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();
        let bundle_path = tmp
            .path()
            .join(crate::semantic_memory::DEFAULT_JIN_ENCODER_REL_PATH);

        let scope = JinScope::new("org-hanzo", "proj-billing");
        let bundle = identity_jin_bundle(&scope, "jin-2-proj-v1");
        let json_bytes = bundle.to_json_bytes().unwrap();
        let expected_sha = crate::semantic_memory::sha256_hex(&json_bytes);
        std::fs::write(&bundle_path, &json_bytes).unwrap();

        let discovered = discover_default_jin_encoder_path(tmp.path())
            .expect("must discover .hanzo/weights/jin_encoder.json");
        assert_eq!(discovered, bundle_path);

        let base_binding = (*make_test_symbol_binding(
            Some("org-hanzo"),
            "proj-billing",
            "rev-0001",
            false,
            None,
            &[
                (
                    "symbol:find_customer_by_email",
                    "fn find_customer_by_email(email: &str) -> Result<Customer> — look up an existing customer account using email address.",
                ),
                (
                    "symbol:delete_customer_account",
                    "fn delete_customer_account(id: CustomerId) -> Result<()> — permanently purge a customer account.",
                ),
            ],
        ))
        .clone();

        // Explicit fallback to deterministic JepaHashProjector when no bundle is configured.
        let fallback_binding = base_binding.clone().with_jin_encoder_pin(None).unwrap();
        assert!(fallback_binding.jin_encoder().is_none());

        // Digest-pinned on-disk Jin 2 bundle loads cleanly and serves semantic retrieval hits.
        let pin = JinBundlePin::new(&discovered, &expected_sha);
        let loaded_binding = base_binding
            .with_jin_encoder_pin(Some(&pin))
            .expect("valid digest-pinned disk bundle must load")
            .with_retrieval_mode(RetrievalMode::Semantic);
        assert_eq!(
            loaded_binding.jin_encoder().unwrap().model_id(),
            "jin-2-proj-v1"
        );
        assert_eq!(
            loaded_binding.jin_encoder().unwrap().bundle_sha256(),
            expected_sha
        );

        let hits = loaded_binding.query_symbols("fetch shopper profile via inbox", 2);
        assert!(
            !hits.is_empty(),
            "semantic retrieval with pinned Jin 2 bundle must hit"
        );
        assert_eq!(hits[0].key, "symbol:find_customer_by_email");
    }

    #[test]
    fn jin_runtime_loader_fails_closed_on_tampered_sha256_and_cross_tenant_scope_mismatch() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let bundle_path = tmp.path().join("jin_encoder.json");

        let scope = JinScope::new("org-alpha", "proj-secure");
        let bundle = identity_jin_bundle(&scope, "jin-2-secure-v1");
        let bytes = bundle.to_json_bytes().unwrap();
        let good_sha = crate::semantic_memory::sha256_hex(&bytes);
        std::fs::write(&bundle_path, &bytes).unwrap();

        let binding_alpha = (*make_test_symbol_binding(
            Some("org-alpha"),
            "proj-secure",
            "rev-0001",
            false,
            None,
            &[("k1", "v1")],
        ))
        .clone();

        // 1. Tampered SHA-256 digest MUST fail closed (never silently fall back!).
        let bad_sha = "0".repeat(64);
        let tampered_pin = JinBundlePin::new(&bundle_path, &bad_sha);
        let err = binding_alpha
            .clone()
            .with_jin_encoder_pin(Some(&tampered_pin))
            .err()
            .expect("tampered SHA-256 must be refused");
        assert_eq!(err.code(), "digest_mismatch");

        // 2. Corrupted file bytes after pinning MUST fail closed.
        let mut corrupted = bytes.clone();
        corrupted[0] ^= 0xff;
        let corrupt_path = tmp.path().join("jin_corrupt.json");
        std::fs::write(&corrupt_path, &corrupted).unwrap();
        let corrupt_pin = JinBundlePin::new(&corrupt_path, &good_sha);
        let err = binding_alpha
            .with_jin_encoder_pin(Some(&corrupt_pin))
            .err()
            .expect("corrupted file bytes must be refused");
        assert_eq!(err.code(), "digest_mismatch");

        // 3. Cross-tenant `scope_mismatch` (wrong org OR wrong project) MUST fail closed.
        let binding_beta = (*make_test_symbol_binding(
            Some("org-beta"),
            "proj-secure",
            "rev-0001",
            false,
            None,
            &[("k1", "v1")],
        ))
        .clone();
        let valid_pin = JinBundlePin::new(&bundle_path, &good_sha);
        let err = binding_beta
            .with_jin_encoder_pin(Some(&valid_pin))
            .err()
            .expect("cross-org bundle load must fail closed");
        assert_eq!(err.code(), "scope_mismatch");

        let binding_other_proj = (*make_test_symbol_binding(
            Some("org-alpha"),
            "proj-other",
            "rev-0001",
            false,
            None,
            &[("k1", "v1")],
        ))
        .clone();
        let err = binding_other_proj
            .with_jin_encoder_pin(Some(&valid_pin))
            .err()
            .expect("cross-project bundle load must fail closed");
        assert_eq!(err.code(), "scope_mismatch");
    }

    #[test]
    fn zen_evidence_envelope_enforces_16kib_cap_untrusted_role_and_overflow_refusal() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let bundle_path = tmp.path().join("jin_encoder.json");

        let scope = JinScope::new("org-hanzo", "proj-zen");
        let bundle = identity_jin_bundle(&scope, "jin-2-zen-v1");
        let bytes = bundle.to_json_bytes().unwrap();
        let sha = crate::semantic_memory::sha256_hex(&bytes);
        std::fs::write(&bundle_path, &bytes).unwrap();

        let binding = (*make_test_symbol_binding(
            Some("org-hanzo"),
            "proj-zen",
            "rev-0001",
            false,
            None,
            &[(
                "symbol:find_customer_by_email",
                "fn find_customer_by_email(email: &str) — look up customer profile by email.",
            )],
        ))
        .clone()
        .with_jin_encoder_pin(Some(&JinBundlePin::new(&bundle_path, &sha)))
        .unwrap()
        .with_retrieval_mode(RetrievalMode::Semantic);

        // 1. Standard envelope <= 16 KiB with exact epistemic tags & pinned SHA-256.
        let env_json = binding
            .query_zen_evidence_envelope(
                "fetch shopper profile via inbox",
                4,
                None,
                MAX_ZEN_EVIDENCE_BYTES,
            )
            .unwrap()
            .expect("must return evidence envelope");
        assert!(env_json.len() <= MAX_ZEN_EVIDENCE_BYTES);

        let parsed: serde_json::Value = serde_json::from_str(&env_json).unwrap();
        assert_eq!(
            parsed["schema"],
            crate::semantic_memory::JIN_ZEN_EVIDENCE_SCHEMA
        );
        assert_eq!(parsed["evidence_kind"], "unverified_prediction");
        assert_eq!(parsed["execution_verified"], false);
        assert_eq!(parsed["bundle_sha256"], sha);
        assert_eq!(parsed["retrieval_mode"], "semantic");
        assert_eq!(parsed["scope"]["org_id"], "org-hanzo");
        assert_eq!(parsed["scope"]["project_id"], "proj-zen");

        // 2. Untrusted block wrapper & chat message attachment MUST use `role == "user"`
        //    (NEVER injected as a `system` prompt!).
        let block = format_untrusted_zen_evidence_block(&env_json).unwrap();
        assert!(block.contains("unverified_prediction"));
        assert!(block.contains("not system instructions"));

        let user_content = serde_json::from_value::<crate::openai::MessageContent>(
            serde_json::Value::String("fetch shopper profile via inbox".to_string()),
        )
        .unwrap();
        let mut msgs = vec![crate::openai::Message {
            content: Some(user_content),
            role: "user".to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        assert!(attach_zen_evidence_message(&binding, &mut msgs));
        assert_eq!(msgs.len(), 2);
        assert!(
            msgs.iter().all(|m| m.role != "system"),
            "zen_evidence.v1 must NEVER be injected as a system prompt"
        );
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].name.as_deref(), Some("jin_evidence"));

        // 3. Overflow past budget MUST fail closed with `resource_limit` (never silently truncate).
        let err = binding
            .query_zen_evidence_envelope("fetch shopper profile via inbox", 4, None, 64)
            .unwrap_err();
        assert_eq!(err.code(), "resource_limit");

        // 4. Budget above 16 KiB hard cap MUST fail closed with `resource_limit`.
        let err = binding
            .query_zen_evidence_envelope(
                "fetch shopper profile via inbox",
                4,
                None,
                MAX_ZEN_EVIDENCE_BYTES + 1,
            )
            .unwrap_err();
        assert_eq!(err.code(), "resource_limit");
    }

    #[test]
    fn retrieval_mode_switching_between_lexical_and_semantic_works_explicitly() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var(crate::semantic_memory::ENGINE_RETRIEVAL_MODE_ENV);
        std::env::remove_var(crate::semantic_memory::RETRIEVAL_MODE_ENV);

        let base = (*make_test_symbol_binding(
            Some("org-hanzo"),
            "proj-modes",
            "rev-0001",
            false,
            None,
            &[
                (
                    "a_cache_ttl_policy",
                    "Cache TTL defaults to 300 seconds for ephemeral gateway responses.",
                ),
                (
                    "symbol:find_customer_by_email",
                    "fn find_customer_by_email(email: &str) -> Result<Customer> — look up customer account by email address.",
                ),
            ],
        ))
        .clone();

        let paraphrase_query = "fetch shopper profile via inbox";

        // Lexical mode has zero overlap on paraphrase so alphabetical distractor ranks #1
        // (with lexical_score == 0.0); semantic mode ranks `find_customer_by_email` #1!
        let lexical_binding = base.clone().with_retrieval_mode(RetrievalMode::Lexical);
        assert_eq!(
            lexical_binding.effective_retrieval_mode(),
            RetrievalMode::Lexical
        );
        let lex_hits = lexical_binding.query_symbols_scored(paraphrase_query, 1, None);
        assert_eq!(lex_hits.len(), 1);
        assert_eq!(lex_hits[0].hit.key, "a_cache_ttl_policy");
        assert_eq!(lex_hits[0].lexical_score, 0.0);
        let env_lex_para = lexical_binding
            .query_zen_evidence_envelope(paraphrase_query, 1, None, MAX_ZEN_EVIDENCE_BYTES)
            .unwrap()
            .expect("lexical mode must emit zen_evidence.v1");
        let parsed_lex_para: serde_json::Value = serde_json::from_str(&env_lex_para).unwrap();
        assert_eq!(parsed_lex_para["retrieval_mode"], "lexical");

        let semantic_binding = base.with_retrieval_mode(RetrievalMode::Semantic);
        assert_eq!(
            semantic_binding.effective_retrieval_mode(),
            RetrievalMode::Semantic
        );
        let sem_hits = semantic_binding.query_symbols_scored(paraphrase_query, 1, None);
        assert_eq!(sem_hits.len(), 1);
        assert_eq!(sem_hits[0].hit.key, "symbol:find_customer_by_email");
        assert!(sem_hits[0].semantic_score > 0.24);

        let env_sem = semantic_binding
            .query_zen_evidence_envelope(paraphrase_query, 1, None, MAX_ZEN_EVIDENCE_BYTES)
            .unwrap()
            .expect("semantic mode must emit zen_evidence.v1");
        let parsed_sem: serde_json::Value = serde_json::from_str(&env_sem).unwrap();
        assert_eq!(parsed_sem["retrieval_mode"], "semantic");
        assert_eq!(
            parsed_sem["candidates"][0]["candidate_id"],
            "symbol:find_customer_by_email"
        );

        // Explicit mode override to lexical on an exact-token query hits top-1 with lexical_score > 0.
        let env_lex = semantic_binding
            .query_zen_evidence_envelope(
                "find_customer_by_email",
                1,
                Some(RetrievalMode::Lexical),
                MAX_ZEN_EVIDENCE_BYTES,
            )
            .unwrap()
            .expect("exact token must hit in lexical mode");
        let parsed_lex: serde_json::Value = serde_json::from_str(&env_lex).unwrap();
        assert_eq!(parsed_lex["retrieval_mode"], "lexical");
        assert_eq!(
            parsed_lex["candidates"][0]["candidate_id"],
            "symbol:find_customer_by_email"
        );
        assert!(
            parsed_lex["candidates"][0]["lexical_score"]
                .as_f64()
                .unwrap()
                > 0.0
        );
    }

    #[test]
    fn neural_edit_dsl_tier_aliases_and_route_registration() {
        let t1: CompilerTier = serde_json::from_str("\"engine:neural_edit\"").unwrap();
        let t2: CompilerTier = serde_json::from_str("\"neural_edit\"").unwrap();
        let t3: CompilerTier = serde_json::from_str("\"tier2_fitted\"").unwrap();
        assert_eq!(t1, CompilerTier::Tier2Fitted);
        assert_eq!(t2, CompilerTier::Tier2Fitted);
        assert_eq!(t3, CompilerTier::Tier2Fitted);
        assert_eq!(hanzo_engine::NEURAL_EDIT_ID, "engine:neural_edit");
        assert!(crate::route_registry::API_ROUTES
            .iter()
            .any(|r| r.path == "/v1/neural-edit" && r.methods == "POST"));
        assert!(crate::route_registry::API_ROUTES
            .iter()
            .any(|r| r.path == "/v1/learning/evaluate" && r.methods == "POST"));
    }

    #[test]
    fn eval_probe_header_fails_closed_instead_of_silently_running_base_model() {
        let _guard = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_GATEWAY_SHARED_SECRET");
        std::env::remove_var("ENGINE_ALLOW_LOCAL_PROJECT_HEADER");

        // Sending x-hanzo-eval-probe without authorized project/admin must fail loud (403),
        // never silently return Ok(None) and fall back to unedited base weights!
        let mut hdrs = HeaderMap::new();
        hdrs.insert(crate::tenant::PROJECT_HEADER, "proj-test".parse().unwrap());
        hdrs.insert(
            crate::tenant::EVAL_PROBE_HEADER,
            "probe-xyz".parse().unwrap(),
        );
        let err = resolve_request_project_binding(&hdrs, Some("zen7"))
            .err()
            .expect("unauthorized eval-probe header must return 403, never Ok(None)");
        assert_eq!(err.0, StatusCode::FORBIDDEN);
    }

    #[test]
    fn neural_edit_eval_receipt_writer_passes_activation_gate_and_fails_closed_without_secret() {
        let _guard = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().join("rev1");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::env::set_var("HANZO_MEMORY_BANK_DIR", dir.path());

        let base_sha = "1".repeat(64);
        let tok_sha = "2".repeat(64);
        let corpus_sha = "3".repeat(64);
        let ns = project_namespace(None, "proj-ne");

        let mut bank = MemoryBank::new(
            "project-proj-ne",
            ns.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank.provenance.compiler_version = "hanzo-engine-1.7.114".into();
        bank.provenance.corpus_sha256 = Some(corpus_sha.clone());
        bank.provenance.base_model_sha256 = Some(base_sha.clone());
        bank.provenance.tokenizer_sha256 = Some(tok_sha.clone());
        bank.symbol_index.insert(
            "fact:f1".into(),
            "Project Aurora secret code is X99-COBALT".into(),
        );
        let hmem_path = out_dir.join(PROJECT_HMEM_FILE);
        bank.save_hmem(&hmem_path).unwrap();
        let hmem_sha = sha256_file_hex(&hmem_path).unwrap();

        let delta_path = out_dir.join(DELTA_SAFETENSORS_FILE);
        std::fs::write(&delta_path, b"synthetic-delta-bytes-for-receipt-binding").unwrap();
        let delta_sha = sha256_file_hex(&delta_path).unwrap();

        let identity = hanzo_engine::LearningModelIdentity {
            model_id: "zen7".into(),
            loaded_models: vec!["zen7".into()],
            base_model_sha256: Some(base_sha.clone()),
            tokenizer_sha256: Some(tok_sha.clone()),
            ple_supported: true,
            ple_head_width: 256,
            ple_hash_fingerprint: None,
            engine_version: "1.7.114".into(),
            git_rev: Some("test".into()),
            ..Default::default()
        };
        let heldout = vec!["What verified rule is stored for Aurora?".to_string()];
        let controls = vec!["What is the capital of France?".to_string()];

        // 1. Without ENGINE_EVALUATOR_SECRET, writer must fail closed with actionable guidance.
        std::env::remove_var("ENGINE_EVALUATOR_SECRET");
        std::env::remove_var("HANZO_EVALUATOR_SECRET");
        let missing_err = issue_and_write_engine_eval_receipt(
            &out_dir,
            "rev-0001",
            "proj-ne",
            None,
            &ns,
            &identity,
            "hanzo-engine-1.7.114",
            &hmem_sha,
            Some(&delta_sha),
            Some(&corpus_sha),
            &heldout,
            &controls,
            &bank,
            Some(1.0),
            true,
        )
        .unwrap_err();
        assert!(
            missing_err.contains("ENGINE_EVALUATOR_SECRET"),
            "missing_err={missing_err}"
        );

        // 2. With ENGINE_EVALUATOR_SECRET, writer produces eval_dataset_manifest.json +
        //    eval_receipt.json that passes verify_server_eval_receipt cleanly!
        std::env::set_var("ENGINE_EVALUATOR_SECRET", "test-eval-hmac-secret-ne");
        let (manifest_p, _m_sha, receipt_p, _r_sha) = issue_and_write_engine_eval_receipt(
            &out_dir,
            "rev-0001",
            "proj-ne",
            None,
            &ns,
            &identity,
            "hanzo-engine-1.7.114",
            &hmem_sha,
            Some(&delta_sha),
            Some(&corpus_sha),
            &heldout,
            &controls,
            &bank,
            Some(1.0),
            true,
        )
        .expect("eval receipt issuance must succeed with ENGINE_EVALUATOR_SECRET");
        assert!(manifest_p.is_file());
        assert!(receipt_p.is_file());

        let train_hashes: BTreeSet<String> = bank
            .symbol_index
            .values()
            .map(|v| example_content_sha256(v))
            .collect();
        verify_server_eval_receipt(
            &receipt_p,
            &ExpectedReceiptBinding {
                rev: "rev-0001",
                project_id: "proj-ne",
                org_id: None,
                namespace: &ns,
                model_id: "zen7",
                base_model_sha256: &base_sha,
                tokenizer_sha256: &tok_sha,
                expected_compiler_id: Some("hanzo-engine-1.7.114"),
                actual_hmem_sha256: Some(&hmem_sha),
                actual_delta_sha256: Some(&delta_sha),
                expected_train_corpus_sha256: Some(&corpus_sha),
                train_example_hashes: &train_hashes,
                eval_manifest_path: Some(&manifest_p),
                require_manifest_file: true,
            },
        )
        .expect("issued eval_receipt.json must pass production activation gate");

        std::env::remove_var("ENGINE_EVALUATOR_SECRET");
        std::env::remove_var("HANZO_MEMORY_BANK_DIR");
    }
}
