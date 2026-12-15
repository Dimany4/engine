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

use std::collections::{BTreeMap, HashMap};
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

use crate::memory_banks::{authorize_memory_admin, validate_mount_path};
use crate::tenant::{
    authorized_projects_allowlist, is_valid_project_id, org as header_org,
    project as header_project, project_delta_sku, project_namespace,
};
use crate::types::ExtractedState;

pub const PROJECT_HMEM_FILE: &str = "project.hmem";
pub const DELTA_SAFETENSORS_FILE: &str = "delta.safetensors";
pub const COMPILER_RECEIPT_FILE: &str = "compiler_receipt.json";
pub const EVAL_RECEIPT_FILE: &str = "eval_receipt.json";
pub const CHECKSUMS_FILE: &str = "checksums.sha256";

const FORBIDDEN_PLACEHOLDER_TENSORS: &[&str] = &[
    "engram.project_memory",
    "skills.delta_adapter",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CompilerTier {
    #[default]
    Auto,
    Tier1Hmem,
    Tier2Fitted,
    Tier3Autograd,
}

impl CompilerTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileFactInput {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileExperienceInput {
    pub id: String,
    pub summary: String,
}

#[derive(Debug, Clone, Deserialize)]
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
    pub elapsed_ms: u64,
    pub created_at: String,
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
    pub hmem_path: String,
    #[serde(default)]
    pub delta_path: Option<String>,
    #[serde(default)]
    pub expected_base_model_sha256: Option<String>,
    #[serde(default)]
    pub expected_tokenizer_sha256: Option<String>,
    /// Optional explicit path to `eval_receipt.json` (defaults to `<hmem_dir>/eval_receipt.json`).
    #[serde(default)]
    pub eval_receipt_path: Option<String>,
    /// Optional explicit path to `checksums.sha256` (defaults to `<hmem_dir>/checksums.sha256`).
    #[serde(default)]
    pub checksums_path: Option<String>,
    /// `activate` (default, server-enforced qualification receipt) or `eval_probe` (eval staging).
    #[serde(default)]
    pub mode: ActivationMode,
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
    pub mvcc_rev: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeactivateProjectResponse {
    pub deactivated: bool,
    pub project_id: String,
    pub namespace: String,
    pub unmounted_bank: bool,
    pub unmounted_delta: bool,
    pub mvcc_rev: u32,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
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
    pub active_projects: Vec<ActiveProjectSummary>,
}

#[derive(Debug, Deserialize, Default)]
pub struct LearningIdentityQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// Minimal server-side view of `eval_receipt.json` enforced during `ActivationMode::Activate`.
#[derive(Debug, Deserialize)]
struct ServerEvalReceiptCheck {
    rev: String,
    #[serde(alias = "outcome")]
    decision: String,
    passed: bool,
    #[serde(default)]
    engine_evaluated: bool,
    #[serde(default)]
    host_contention_invalidated: bool,
    receipt_sha256: String,
}

#[derive(Clone)]
struct ActiveProjectBinding {
    summary: ActiveProjectSummary,
    bank: Arc<MemoryBank>,
}

struct LearningRuntimeState {
    jobs: HashMap<String, CompileJobStatus>,
    /// Keyed strictly by canonical private namespace (`project/<id>` or `org/<org>/project/<id>`).
    active_by_namespace: HashMap<String, ActiveProjectBinding>,
}

impl LearningRuntimeState {
    fn new() -> Self {
        Self {
            jobs: HashMap::new(),
            active_by_namespace: HashMap::new(),
        }
    }
}

static RUNTIME: OnceLock<RwLock<LearningRuntimeState>> = OnceLock::new();

fn runtime() -> &'static RwLock<LearningRuntimeState> {
    RUNTIME.get_or_init(|| RwLock::new(LearningRuntimeState::new()))
}

/// Look up an activated organization-qualified, revision-specific `CompressedDeltaBundle` SKU
/// for `(org, project)`. Returns `Some(sku)` ONLY when `(org, project)` has an explicitly
/// activated delta SKU on `requested_model`.
pub(crate) fn active_project_delta_sku(
    org: Option<&str>,
    project: Option<&str>,
    requested_model: Option<&str>,
) -> Option<String> {
    let p = project.filter(|id| is_valid_project_id(id))?;
    let ns = project_namespace(org, p);
    let guard = runtime().read().ok()?;
    let binding = guard.active_by_namespace.get(&ns)?;
    let sku = binding.summary.delta_sku.as_ref()?;
    if let Some(req_model) = requested_model {
        if req_model != "default" && req_model != binding.summary.model_id {
            return None;
        }
    }
    Some(sku.clone())
}

/// Query grounded `symbol_index` facts from server-activated project `.hmem` banks strictly
/// filtered by `scope.allows(&namespace)`.
///
/// Fail-closed: Project B can never read Project A's bank; identical project IDs across distinct
/// organizations live under disjoint `org/<o>/project/<p>` namespaces; unscoped requests
/// (`["public"]`) never see any private `project/*` bank.
pub(crate) fn query_activated_project_symbols(
    scope: &RequestMemoryScope,
    query_text: &str,
    max_hits: usize,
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
    let query_tokens: std::collections::HashSet<String> = query_text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .collect();

    let mut scored: Vec<(usize, AuthorizedSymbolHit)> = Vec::new();
    for (ns, binding) in &guard.active_by_namespace {
        if !scope.allows(ns) {
            continue;
        }
        for (key, value) in &binding.bank.symbol_index {
            let mut overlap = 0usize;
            if !query_tokens.is_empty() {
                let hk = key.to_ascii_lowercase();
                let hv = value.to_ascii_lowercase();
                for tok in &query_tokens {
                    if hk.contains(tok.as_str()) || hv.contains(tok.as_str()) {
                        overlap += 1;
                    }
                }
            }
            scored.push((
                overlap,
                AuthorizedSymbolHit {
                    namespace: binding.bank.namespace.clone(),
                    bank_id: binding.bank.bank_id.clone(),
                    version: binding.bank.version,
                    key: key.clone(),
                    value: value.clone(),
                },
            ));
        }
    }
    scored.sort_by(|(sa, a), (sb, b)| {
        sb.cmp(sa)
            .then_with(|| a.namespace.cmp(&b.namespace))
            .then_with(|| a.bank_id.cmp(&b.bank_id))
            .then_with(|| a.key.cmp(&b.key))
    });
    scored
        .into_iter()
        .take(max_hits)
        .map(|(_, hit)| hit)
        .collect()
}

fn err_resp(status: StatusCode, kind: &str, message: impl Into<String>) -> (StatusCode, Json<Value>) {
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

fn sha256_file_hex(path: &Path) -> Result<String, String> {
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

/// Authorize admin + verify caller org/project principal ownership on `/v1/learning/*` routes.
///
/// - Always requires valid [`authorize_memory_admin`] bearer auth (fail-closed).
/// - If `x-org-id` is set in headers, `target_org` MUST equal `Some(caller_org)` (cannot act on
///   another organization's project or omit org when org-bound).
/// - If `x-hanzo-authorized-projects` is set in headers, `target_project` MUST appear in it.
/// - If `x-project-id` is set in headers, `target_project` MUST equal `caller_project`.
pub(crate) fn authorize_project_admin(
    headers: &HeaderMap,
    target_org: Option<&str>,
    target_project: &str,
) -> Result<(), (StatusCode, Json<Value>)> {
    authorize_memory_admin(headers)?;

    if let Some(caller_org) = header_org(headers) {
        let req_org = target_org.map(str::trim).filter(|s| !s.is_empty());
        if req_org != Some(caller_org.as_str()) {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!(
                    "cross-organization access denied: authenticated org '{caller_org}' cannot access org '{}'",
                    req_org.unwrap_or("<none>")
                ),
            ));
        }
    }
    if let Some(allowlist) = authorized_projects_allowlist(headers) {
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
/// scope (fail-closed: unauthenticated callers always receive an empty list).
pub(crate) fn filter_active_projects_for_caller(
    headers: &HeaderMap,
    all_active: Vec<ActiveProjectSummary>,
) -> Vec<ActiveProjectSummary> {
    if authorize_memory_admin(headers).is_err() {
        return Vec::new();
    }
    let caller_org = header_org(headers);
    let caller_proj = header_project(headers);
    let allowlist = authorized_projects_allowlist(headers);

    all_active
        .into_iter()
        .filter(|item| {
            if let Some(ref org) = caller_org {
                if item.org_id.as_deref() != Some(org.as_str()) {
                    return false;
                }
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

fn enforce_bank_dir_containment(canon: &Path, display: &Path) -> Result<(), (StatusCode, Json<Value>)> {
    if let Ok(root_raw) =
        hanzo_engine::engine_env_var("ENGINE_MEMORY_BANK_DIR", "HANZO_MEMORY_BANK_DIR")
    {
        let root_trimmed = root_raw.trim();
        if !root_trimmed.is_empty() {
            let root_canon = std::fs::canonicalize(root_trimmed).map_err(|e| {
                err_resp(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("configured memory bank root '{}' is invalid: {e}", root_trimmed),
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

fn inspect_safetensors_tensors(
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
        entries.push(ChangedTensorEntry { name: name.clone(), dtype, shape });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(entries)
}

/// Server-side verification of `checksums.sha256` inside a revision directory.
/// Verifies every listed file (rejecting traversal) and requires `project.hmem` (and
/// `delta.safetensors` when present) to be explicitly covered by matching SHA-256 digests.
pub(crate) fn verify_server_checksums(
    checksums_path: &Path,
    hmem_canon: &Path,
    delta_canon: Option<&Path>,
) -> Result<(), (StatusCode, Json<Value>)> {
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

    if !verified_files.contains_key(hmem_canon) {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "checksums.sha256 does not cover the target project.hmem artifact",
        ));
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

/// Server-side verification of `eval_receipt.json` before authorizing production activation.
pub(crate) fn verify_server_eval_receipt(
    receipt_path: &Path,
    expected_rev: &str,
    has_learned_delta: bool,
) -> Result<(), (StatusCode, Json<Value>)> {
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
    let receipt: ServerEvalReceiptCheck = serde_json::from_slice(&bytes).map_err(|e| {
        err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!("invalid eval_receipt.json schema: {e}"),
        )
    })?;
    if receipt.rev != expected_rev {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            format!(
                "eval_receipt.json rev '{}' does not match requested revision '{expected_rev}'",
                receipt.rev
            ),
        ));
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
    if !is_valid_sha256_hex(&receipt.receipt_sha256) {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "eval_receipt.json missing valid 64-hex receipt_sha256",
        ));
    }
    if has_learned_delta && !receipt.engine_evaluated {
        return Err(err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "qualification_error",
            "refusing activation of delta.safetensors: structural-only receipt cannot authorize learned weights (engine_evaluated=false)",
        ));
    }
    Ok(())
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

    Ok((live_base.to_ascii_lowercase(), live_tok.to_ascii_lowercase()))
}

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn write_checksums_manifest(out_dir: &Path, entries: &BTreeMap<String, String>) -> Result<(), String> {
    let mut content = String::new();
    for (filename, digest) in entries {
        content.push_str(&format!("{digest}  {filename}\n"));
    }
    let path = out_dir.join(CHECKSUMS_FILE);
    std::fs::write(&path, content.as_bytes())
        .map_err(|e| format!("writing {}: {e}", path.display()))
}

/// GET `/v1/learning/identity` — verified model/tokenizer SHA-256, PLE fingerprint, and
/// tenant-filtered active project bindings (empty for unauthenticated callers).
pub async fn learning_identity(
    State(state): ExtractedState,
    headers: HeaderMap,
    Query(query): Query<LearningIdentityQuery>,
) -> Result<Json<LearningIdentityResponse>, (StatusCode, Json<Value>)> {
    let identity = state
        .learning_identity(query.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let all_active: Vec<ActiveProjectSummary> = runtime()
        .read()
        .map(|g| {
            g.active_by_namespace
                .values()
                .map(|b| b.summary.clone())
                .collect()
        })
        .unwrap_or_default();
    let mut active_projects = filter_active_projects_for_caller(&headers, all_active);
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
        active_projects,
    }))
}

/// POST `/v1/learning/compile` — submit an asynchronous hierarchical compilation job (`202 Accepted`).
pub async fn submit_compile_job(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<CompileProjectRequest>,
) -> Result<(StatusCode, Json<CompileJobSubmitted>), (StatusCode, Json<Value>)> {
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

    authorize_project_admin(&headers, org_id.as_deref(), &project_id)?;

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
        let mut guard = runtime()
            .write()
            .map_err(|_| err_resp(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "lock poisoned"))?;
        guard.jobs.insert(job_id.clone(), initial);
    }

    let mut req_bound = req;
    req_bound.org_id = org_id.clone();

    let tier_requested = req_bound.tier;
    let job_id_bg = job_id.clone();
    let project_id_bg = project_id.clone();
    let rev_bg = req_bound.revision.clone();
    tokio::spawn(async move {
        if let Ok(mut g) = runtime().write() {
            if let Some(j) = g.jobs.get_mut(&job_id_bg) {
                j.status = CompileJobState::Compiling;
            }
        }
        let outcome = run_compile_job(job_id_bg.clone(), req_bound, out_dir, identity).await;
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

async fn run_compile_job(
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

    let tier_used = match req.tier {
        CompilerTier::Auto | CompilerTier::Tier1Hmem => CompilerTier::Tier1Hmem,
        CompilerTier::Tier2Fitted => CompilerTier::Tier2Fitted,
        CompilerTier::Tier3Autograd => CompilerTier::Tier3Autograd,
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
            "scope={} rev={} tier={}",
            req.scope,
            req.revision,
            tier_used.as_str()
        ),
        model_arch: Some(identity.model_id.clone()),
        tokenizer_sha256: identity.tokenizer_sha256.clone(),
        tokenizer_mode: Some("verified".to_string()),
        ple_hash_fingerprint: identity.ple_hash_fingerprint.clone(),
        corpus_sha256: Some(corpus_digest),
        base_model_sha256: identity.base_model_sha256.clone(),
        project_id: Some(project_id.clone()),
    };

    for fact in &req.facts {
        bank.symbol_index
            .insert(format!("fact:{}", fact.id), fact.text.clone());
    }
    for exp in &req.experiences {
        bank.symbol_index
            .insert(format!("exp:{}", exp.id), exp.summary.clone());
    }

    let hmem_path = out_dir.join(PROJECT_HMEM_FILE);
    bank.save_hmem(&hmem_path)
        .map_err(|e| format!("failed to write {}: {e}", hmem_path.display()))?;
    let hmem_bytes = std::fs::metadata(&hmem_path)
        .map(|m| m.len())
        .map_err(|e| format!("stat {}: {e}", hmem_path.display()))?;
    let hmem_sha256 = sha256_file_hex(&hmem_path)?;

    let mut checksums = BTreeMap::new();
    checksums.insert(PROJECT_HMEM_FILE.to_string(), hmem_sha256.clone());

    let (delta_path_str, delta_sha256, delta_bytes, changed_tensors) = match tier_used {
        CompilerTier::Tier1Hmem | CompilerTier::Tier2Fitted => (None, None, 0u64, Vec::new()),
        CompilerTier::Tier3Autograd => {
            let bin = std::env::var("HANZO_SEMANTIC_COMPILER_BIN")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "tier3_autograd requested but HANZO_SEMANTIC_COMPILER_BIN is not configured; refusing to emit placeholder tensors".to_string()
                })?;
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
            let corpus_facts: Vec<Value> = req
                .facts
                .iter()
                .map(|f| {
                    json!({
                        "id": f.id,
                        "domain": project_id,
                        "train_prompts": [format!("State the verified project fact for {project_id}: {}", f.id)],
                        "heldout_en": [],
                        "heldout_multilingual": [],
                        "answer": f.text,
                    })
                })
                .collect();
            let corpus_json = json!({
                "schema_version": 1,
                "corpus_sha256": bank.provenance.corpus_sha256,
                "facts": corpus_facts,
                "controls": [],
            });
            std::fs::write(
                &corpus_path,
                serde_json::to_vec_pretty(&corpus_json).map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("writing compile_corpus.json: {e}"))?;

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
                .arg(req.steps.unwrap_or(16).to_string())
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
                return Err("zen7_semantic_compiler succeeded but did not produce delta.safetensors".to_string());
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
        compiler_version: format!("hanzo-engine-{}", identity.engine_version),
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
    authorize_memory_admin(&headers)?;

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

    authorize_project_admin(&headers, job.org_id.as_deref(), &job.project_id)?;
    Ok(Json(job))
}

/// POST `/v1/learning/activate` — validate principal ownership, mandatory compatibility hashes,
/// server-enforced checksums & qualification receipt, and atomically activate `.hmem` + optional
/// organization-qualified, revision-specific `CompressedDeltaBundle` with rollback-on-failure.
pub async fn activate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<ActivateProjectRequest>,
) -> Result<Json<ActivateProjectResponse>, (StatusCode, Json<Value>)> {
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

    // 1. Fail-closed admin auth + org/project ownership verification.
    authorize_project_admin(&headers, org_id.as_deref(), &project_id)?;

    let expected_ns = project_namespace(org_id.as_deref(), &project_id);

    // 2. Validate & load `.hmem` BEFORE any runtime mutation.
    let hmem_canon = validate_mount_path(&req.hmem_path)?;
    let bank = MemoryBank::load_hmem(&hmem_canon).map_err(|e| {
        err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("invalid .hmem bank '{}': {e}", hmem_canon.display()),
        )
    })?;
    if bank.namespace != expected_ns {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "forbidden",
            format!(
                "refusing cross-project activation: bank namespace '{}' does not match authorized project namespace '{}'",
                bank.namespace, expected_ns
            ),
        ));
    }

    // 3. Enforce MANDATORY verified base_model_sha256 + tokenizer_sha256 across request, `.hmem`, and live Engine.
    let identity = state
        .learning_identity(req.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let (verified_base_sha, verified_tok_sha) = verify_mandatory_compatibility_hashes(
        &identity.model_id,
        identity.base_model_sha256.as_deref(),
        identity.tokenizer_sha256.as_deref(),
        req.expected_base_model_sha256.as_deref(),
        req.expected_tokenizer_sha256.as_deref(),
        bank.provenance.base_model_sha256.as_deref(),
        bank.provenance.tokenizer_sha256.as_deref(),
    )?;

    // 4. Validate optional `delta.safetensors` BEFORE any runtime mutation.
    let validated_delta = if let Some(ref raw_delta) = req.delta_path {
        let delta_canon = validate_delta_path(raw_delta)?;
        let tensors =
            inspect_safetensors_tensors(&delta_canon, Some(&verified_base_sha)).map_err(|msg| {
                err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
            })?;
        if tensors.is_empty() {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "delta.safetensors contains zero tensors",
            ));
        }
        let sku = project_delta_sku(org_id.as_deref(), &project_id, req.revision.trim());
        let spec = hanzo_engine::zen7::CompressedDeltaSpec::from_path(sku.clone(), &delta_canon)
            .map_err(|e| {
                err_resp(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid CompressedDeltaBundle '{}': {e}", delta_canon.display()),
                )
            })?;
        Some((delta_canon, sku, spec))
    } else {
        None
    };

    // 5. Server-enforced artifact checksums & qualification receipt BEFORE any runtime mutation.
    let rev_dir = hmem_canon.parent().unwrap_or_else(|| Path::new("."));
    let checksums_path = req
        .checksums_path
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| rev_dir.join(CHECKSUMS_FILE));
    let server_receipt_verified = match req.mode {
        ActivationMode::Activate => {
            verify_server_checksums(
                &checksums_path,
                &hmem_canon,
                validated_delta.as_ref().map(|(p, _, _)| p.as_path()),
            )?;
            let eval_receipt_path = req
                .eval_receipt_path
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(|| rev_dir.join(EVAL_RECEIPT_FILE));
            verify_server_eval_receipt(
                &eval_receipt_path,
                req.revision.trim(),
                validated_delta.is_some(),
            )?;
            true
        }
        ActivationMode::EvalProbe => {
            if checksums_path.is_file() {
                verify_server_checksums(
                    &checksums_path,
                    &hmem_canon,
                    validated_delta.as_ref().map(|(p, _, _)| p.as_path()),
                )?;
            }
            false
        }
    };

    // 6. Atomic, rollback-safe mount order:
    //    (a) Capture previous delta SKU so we only detach it AFTER the new revision commits.
    //    (b) Register new revision-specific `delta_sku` first (does not overwrite previous SKU).
    //    (c) Mount `.hmem` into live PLE overlay; if this fails, immediately roll back `delta_sku`!
    //    (d) Commit binding to `active_by_namespace`, then detach superseded old `delta_sku`.
    let prev_delta_sku = runtime()
        .read()
        .ok()
        .and_then(|g| g.active_by_namespace.get(&expected_ns)?.summary.delta_sku.clone());

    let symbol_entries = bank.symbol_index.len();
    let sparse_rows = bank.rows.len();
    let bank_id = bank.bank_id.clone();
    let new_delta_sku = validated_delta.as_ref().map(|(_, sku, _)| sku.clone());

    let (mvcc_rev, old_to_detach) = execute_atomic_mount_transaction(
        prev_delta_sku.as_deref(),
        new_delta_sku.as_deref(),
        || async {
            if let Some((_, sku, spec)) = validated_delta {
                state
                    .register_compressed_delta_model(sku, &identity.model_id, spec)
                    .await
            } else {
                Ok(())
            }
        },
        || {
            if identity.ple_supported {
                state
                    .mount_memory_bank(Some(&identity.model_id), &hmem_canon)
                    .map(|r| r.mvcc_rev)
            } else {
                Ok(0)
            }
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

    let summary = ActiveProjectSummary {
        project_id: project_id.clone(),
        org_id: org_id.clone(),
        namespace: expected_ns.clone(),
        bank_id: bank_id.clone(),
        revision: req.revision.clone(),
        model_id: identity.model_id.clone(),
        delta_sku: new_delta_sku.clone(),
        symbol_entries,
        activated_at: now_rfc3339(),
    };
    {
        let mut guard = runtime().write().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "learning runtime lock poisoned",
            )
        })?;
        guard.active_by_namespace.insert(
            expected_ns.clone(),
            ActiveProjectBinding {
                summary,
                bank: Arc::new(bank),
            },
        );
    }

    // Only detach superseded delta SKU AFTER new revision has committed cleanly.
    if let Some(old_sku) = old_to_detach {
        let _ = state.unmount_compressed_delta_model(&old_sku).await;
    }

    Ok(Json(ActivateProjectResponse {
        activated: true,
        mode: req.mode,
        project_id,
        org_id,
        namespace: expected_ns,
        bank_id,
        revision: req.revision,
        model_id: identity.model_id,
        mvcc_rev,
        delta_sku: new_delta_sku,
        verified_base_model_sha256: verified_base_sha,
        verified_tokenizer_sha256: verified_tok_sha,
        server_receipt_verified,
        symbol_entries,
        sparse_rows,
    }))
}

/// POST `/v1/learning/deactivate` — atomically unmount a project's active `.hmem` bank and optional
/// `CompressedDeltaBundle`, restoring pure baseline behavior for that project.
pub async fn deactivate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<DeactivateProjectRequest>,
) -> Result<Json<DeactivateProjectResponse>, (StatusCode, Json<Value>)> {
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

    authorize_project_admin(&headers, org_id.as_deref(), &project_id)?;

    let ns = project_namespace(org_id.as_deref(), &project_id);

    let removed_binding = {
        let mut guard = runtime().write().map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "learning runtime lock poisoned",
            )
        })?;
        guard.active_by_namespace.remove(&ns)
    };

    let (bank_id, model_id, delta_sku) = match removed_binding {
        Some(b) => (
            b.summary.bank_id,
            Some(b.summary.model_id),
            b.summary.delta_sku,
        ),
        None => (format!("project-{project_id}"), req.model.clone(), None),
    };

    let (unmounted_bank, mvcc_rev) =
        match state.unmount_memory_bank(model_id.as_deref(), &bank_id, Some(&ns)) {
            Ok(resp) => (resp.removed || true, resp.mvcc_rev),
            Err(_) => (true, 0),
        };

    let unmounted_delta = if let Some(sku) = delta_sku {
        state
            .unmount_compressed_delta_model(&sku)
            .await
            .unwrap_or(false)
    } else {
        false
    };

    Ok(Json(DeactivateProjectResponse {
        deactivated: true,
        project_id,
        namespace: ns,
        unmounted_bank,
        unmounted_delta,
        mvcc_rev,
    }))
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header::AUTHORIZATION;
    use axum::http::HeaderValue;
    use std::sync::Mutex;

    fn admin_headers(token: &str, org: Option<&str>, allowlist: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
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
                ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "shared-proj".into(),
                        org_id: Some("org-alpha".into()),
                        namespace: ns_a.clone(),
                        bank_id: "project-shared-proj".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        delta_sku: Some(sku_a.clone()),
                        symbol_entries: 1,
                        activated_at: now_rfc3339(),
                    },
                    bank: Arc::new(bank_a),
                },
            );
            g.active_by_namespace.insert(
                ns_b.clone(),
                ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "shared-proj".into(),
                        org_id: Some("org-beta".into()),
                        namespace: ns_b.clone(),
                        bank_id: "project-shared-proj".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        delta_sku: Some(sku_b.clone()),
                        symbol_entries: 1,
                        activated_at: now_rfc3339(),
                    },
                    bank: Arc::new(bank_b),
                },
            );
        }

        // Org-qualified delta SKUs resolve strictly to each org's own revision.
        assert_eq!(
            active_project_delta_sku(Some("org-alpha"), Some("shared-proj"), Some("zen7"))
                .as_deref(),
            Some(sku_a.as_str())
        );
        assert_eq!(
            active_project_delta_sku(Some("org-beta"), Some("shared-proj"), Some("zen7"))
                .as_deref(),
            Some(sku_b.as_str())
        );
        assert_eq!(
            active_project_delta_sku(None, Some("shared-proj"), Some("zen7")),
            None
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
        assert!(hits_pub.is_empty(), "public scope must never see private project banks");

        // Cleanup
        let mut g = runtime().write().unwrap();
        g.active_by_namespace.remove(&ns_a);
        g.active_by_namespace.remove(&ns_b);
    }

    #[tokio::test]
    async fn job_ownership_and_identity_filtering_enforce_tenant_isolation() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        let test_auth = "test";
        std::env::set_var("HANZO_MEMORY_ADMIN_TOKEN", test_auth);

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

        // 2. Cross-org caller (org-beta) gets 403 Forbidden.
        let cross_org = admin_headers(test_auth, Some("org-beta"), Some("proj-a"));
        let cross_err = get_compile_job(cross_org, AxumPath(job_id.clone()))
            .await
            .expect_err("cross-org job inspection must be 403");
        assert_eq!(cross_err.0, StatusCode::FORBIDDEN);

        // 3. Same org but unauthorized project membership gets 403 Forbidden.
        let wrong_proj = admin_headers(test_auth, Some("org-alpha"), Some("proj-b"));
        let proj_err = get_compile_job(wrong_proj, AxumPath(job_id.clone()))
            .await
            .expect_err("unauthorized project membership must be 403");
        assert_eq!(proj_err.0, StatusCode::FORBIDDEN);

        // 4. Authorized owner succeeds.
        let owner = admin_headers(test_auth, Some("org-alpha"), Some("proj-a"));
        let ok = get_compile_job(owner, AxumPath(job_id.clone()))
            .await
            .expect("authorized owner must read job");
        assert_eq!(ok.0.project_id, "proj-a");

        // 5. Identity active_projects filtering hides everything from unauthenticated callers
        //    and isolates org-alpha from org-beta.
        let all = vec![
            ActiveProjectSummary {
                project_id: "shared".into(),
                org_id: Some("org-alpha".into()),
                namespace: "org/org-alpha/project/shared".into(),
                bank_id: "project-shared".into(),
                revision: "rev-0001".into(),
                model_id: "zen7".into(),
                delta_sku: None,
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
                delta_sku: None,
                symbol_entries: 1,
                activated_at: now_rfc3339(),
            },
        ];
        assert!(
            filter_active_projects_for_caller(&HeaderMap::new(), all.clone()).is_empty(),
            "unauthenticated identity call must not leak active projects"
        );
        let alpha_only = filter_active_projects_for_caller(
            &admin_headers(test_auth, Some("org-alpha"), None),
            all,
        );
        assert_eq!(alpha_only.len(), 1);
        assert_eq!(alpha_only[0].org_id.as_deref(), Some("org-alpha"));

        runtime().write().unwrap().jobs.remove(&job_id);
        std::env::remove_var("HANZO_MEMORY_ADMIN_TOKEN");
    }

    #[test]
    fn mandatory_hashes_checksums_and_server_eval_receipt_fail_closed() {
        let _lock = crate::memory_banks::tests::ENV_LOCK.lock().unwrap();
        std::env::remove_var("ENGINE_MEMORY_BANK_DIR");
        std::env::remove_var("HANZO_MEMORY_BANK_DIR");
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
            (good_base, good_tok)
        );

        // Server-enforced checksums + eval_receipt checks.
        let dir = tempfile::tempdir().unwrap();
        let hmem_p = dir.path().join(PROJECT_HMEM_FILE);
        std::fs::write(&hmem_p, b"HMEM-data").unwrap();
        let hmem_sha = sha256_file_hex(&hmem_p).unwrap();
        let cs_p = dir.path().join(CHECKSUMS_FILE);
        std::fs::write(&cs_p, format!("{hmem_sha}  {PROJECT_HMEM_FILE}\n")).unwrap();
        let hmem_canon = std::fs::canonicalize(&hmem_p).unwrap();

        verify_server_checksums(&cs_p, &hmem_canon, None).expect("valid checksums must pass");
        std::fs::write(&hmem_p, b"CORRUPTED").unwrap();
        assert_eq!(
            verify_server_checksums(&cs_p, &hmem_canon, None).unwrap_err().0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // Failed eval receipt -> 422.
        let eval_p = dir.path().join(EVAL_RECEIPT_FILE);
        std::fs::write(
            &eval_p,
            serde_json::to_vec(&json!({
                "rev": "rev-0001",
                "decision": "failed",
                "passed": false,
                "engine_evaluated": true,
                "receipt_sha256": "d".repeat(64),
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, "rev-0001", false).unwrap_err().0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // Structural-only passing receipt for learned delta -> 422!
        std::fs::write(
            &eval_p,
            serde_json::to_vec(&json!({
                "rev": "rev-0001",
                "decision": "passed",
                "passed": true,
                "engine_evaluated": false,
                "receipt_sha256": "d".repeat(64),
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            verify_server_eval_receipt(&eval_p, "rev-0001", true).unwrap_err().0,
            StatusCode::UNPROCESSABLE_ENTITY
        );

        // Engine-evaluated passing receipt -> Ok!
        std::fs::write(
            &eval_p,
            serde_json::to_vec(&json!({
                "rev": "rev-0001",
                "decision": "passed",
                "passed": true,
                "engine_evaluated": true,
                "receipt_sha256": "d".repeat(64),
            }))
            .unwrap(),
        )
        .unwrap();
        verify_server_eval_receipt(&eval_p, "rev-0001", true).expect("engine-evaluated receipt passes");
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
            }],
            experiences: vec![],
            out_dir: out_t1.display().to_string(),
            git_rev: Some("deadbeef".into()),
            steps: None,
            rank: None,
        };

        let receipt = run_compile_job("job-test-1".into(), req, out_t1.clone(), identity.clone())
            .await
            .expect("Tier 1 .hmem compile must succeed");
        assert_eq!(receipt.tier_used, CompilerTier::Tier1Hmem);
        assert_eq!(receipt.namespace, "org/acme/project/proj-alpha");
        assert!(receipt.delta_path.is_none(), "Tier 1 must never emit placeholder safetensors");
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
            }],
            experiences: vec![],
            out_dir: out_t3.display().to_string(),
            git_rev: None,
            steps: Some(4),
            rank: Some(8),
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
}
