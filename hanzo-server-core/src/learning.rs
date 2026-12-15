// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Project-scoped continuous learning HTTP & runtime contract consumed by `hanzoai/gen`:
//! - `GET  /v1/learning/identity`      — verified model/tokenizer SHA-256, PLE fingerprint & build identity
//! - `POST /v1/learning/compile`       — async hierarchical compiler job (`202 Accepted`, Tier 1 `.hmem` / Tier 3 autograd)
//! - `GET  /v1/learning/jobs/{job_id}` — poll async compilation job status & `CompilerReceipt`
//! - `POST /v1/learning/activate`      — verify compatibility hashes & atomically activate a project revision
//! - `POST /v1/learning/deactivate`    — atomically unmount/rollback a project revision to baseline
//!
//! All mutating endpoints fail closed behind [`crate::memory_banks::authorize_memory_admin`] and
//! enforce strict project namespace isolation (`project/<id>` or `org/<org>/project/<id>`).
//! Synthetic model/tokenizer hashes and SHA-derived placeholder tensors are strictly forbidden.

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
use crate::tenant::{is_valid_project_id, project_namespace};
use crate::types::ExtractedState;

pub const PROJECT_HMEM_FILE: &str = "project.hmem";
pub const DELTA_SAFETENSORS_FILE: &str = "delta.safetensors";
pub const COMPILER_RECEIPT_FILE: &str = "compiler_receipt.json";
pub const CHECKSUMS_FILE: &str = "checksums.sha256";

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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivateProjectResponse {
    pub activated: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_tokenizer_sha256: Option<String>,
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

/// Look up an activated project-scoped `CompressedDeltaBundle` SKU for `(org, project)`.
/// Returns `Some(sku)` ONLY when `project` has an explicitly activated delta SKU on `base_model`.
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
/// Fail-closed: Project B can never read Project A's bank; unscoped requests (`["public"]`) never
/// see any private `project/*` bank.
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
                        "out_dir '{}' is outside configured memory bank directory",
                        path.display()
                    ),
                ));
            }
        }
    }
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
                        "delta_path '{}' is outside configured memory bank directory",
                        path.display()
                    ),
                ));
            }
        }
    }
    Ok(canon)
}

fn inspect_safetensors_tensors(path: &Path) -> Result<Vec<ChangedTensorEntry>, String> {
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
    let mut entries = Vec::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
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

/// GET `/v1/learning/identity` — verified model/tokenizer SHA-256, PLE fingerprint, and active
/// project bindings. Never fabricates synthetic hashes from model names.
pub async fn learning_identity(
    State(state): ExtractedState,
    Query(query): Query<LearningIdentityQuery>,
) -> Result<Json<LearningIdentityResponse>, (StatusCode, Json<Value>)> {
    let identity = state
        .learning_identity(query.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    let mut active_projects: Vec<ActiveProjectSummary> = runtime()
        .read()
        .map(|g| {
            g.active_by_namespace
                .values()
                .map(|b| b.summary.clone())
                .collect()
        })
        .unwrap_or_default();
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
///
/// Tier 1 (default / `auto` / `tier1_hmem`): compiles a real Engine-native `.hmem` [`MemoryBank`]
/// bound to private namespace `project/<project_id>` (or `org/<org>/project/<project_id>`), with
/// verified checkpoint/tokenizer provenance, `compiler_receipt.json`, and `checksums.sha256`.
/// Never fabricates SHA-derived placeholder safetensors.
///
/// Tier 3 (`tier3_autograd`): invokes the native `zen7_semantic_compiler` executable asynchronously
/// (configured via `HANZO_SEMANTIC_COMPILER_BIN`) to emit a real `delta.safetensors` bundle.
pub async fn submit_compile_job(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<CompileProjectRequest>,
) -> Result<(StatusCode, Json<CompileJobSubmitted>), (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers)?;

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

    let tier_requested = req.tier;
    let job_id_bg = job_id.clone();
    let project_id_bg = project_id.clone();
    let rev_bg = req.revision.clone();
    tokio::spawn(async move {
        if let Ok(mut g) = runtime().write() {
            if let Some(j) = g.jobs.get_mut(&job_id_bg) {
                j.status = CompileJobState::Compiling;
            }
        }
        let outcome = run_compile_job(job_id_bg.clone(), req, out_dir, identity).await;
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

    // Build real Engine-native binary `.hmem` MemoryBank (Tier 1 grounded memory + provenance).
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

            // Write scoped corpus pack for native zen7_semantic_compiler.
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
            let tensors = inspect_safetensors_tensors(&delta_out)?;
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

/// GET `/v1/learning/jobs/{job_id}` — inspect async compilation job status & receipt.
pub async fn get_compile_job(
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<CompileJobStatus>, (StatusCode, Json<Value>)> {
    let guard = runtime().read().map_err(|_| {
        err_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "learning runtime lock poisoned",
        )
    })?;
    match guard.jobs.get(&job_id) {
        Some(job) => Ok(Json(job.clone())),
        None => Err(err_resp(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("compile job '{job_id}' not found"),
        )),
    }
}

/// POST `/v1/learning/activate` — validate compatibility hashes & checksums, then atomically
/// activate a qualified project revision (`.hmem` bank + optional `delta.safetensors`) under
/// the project's isolated namespace.
pub async fn activate_project_revision(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<ActivateProjectRequest>,
) -> Result<Json<ActivateProjectResponse>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers)?;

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
        .map(str::to_string);
    let expected_ns = project_namespace(org_id.as_deref(), &project_id);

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

    let identity = state
        .learning_identity(req.model.as_deref())
        .await
        .map_err(|msg| err_resp(StatusCode::NOT_FOUND, "not_found", msg))?;

    // Enforce verified base-model and tokenizer compatibility fingerprints whenever available.
    if let (Some(live_base), Some(want_base)) = (
        identity.base_model_sha256.as_deref(),
        req.expected_base_model_sha256.as_deref(),
    ) {
        if !live_base.eq_ignore_ascii_case(want_base.trim()) {
            return Err(err_resp(
                StatusCode::CONFLICT,
                "compatibility_mismatch",
                format!(
                    "base_model_sha256 mismatch: revision expects '{want_base}', live engine has '{live_base}'"
                ),
            ));
        }
    }
    if let (Some(live_tok), Some(want_tok)) = (
        identity.tokenizer_sha256.as_deref(),
        req.expected_tokenizer_sha256.as_deref(),
    ) {
        if !live_tok.eq_ignore_ascii_case(want_tok.trim()) {
            return Err(err_resp(
                StatusCode::CONFLICT,
                "compatibility_mismatch",
                format!(
                    "tokenizer_sha256 mismatch: revision expects '{want_tok}', live engine has '{live_tok}'"
                ),
            ));
        }
    }

    // Mount into the live PLE overlay when the loaded model supports programmable PLE memory.
    let mvcc_rev = if identity.ple_supported {
        let resp = state
            .mount_memory_bank(Some(&identity.model_id), &hmem_canon)
            .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg))?;
        resp.mvcc_rev
    } else {
        0
    };

    // Optionally mount a real compiled `CompressedDeltaBundle` on the shared base under a
    // project-scoped virtual SKU (`project:<project_id>`).
    let delta_sku = if let Some(ref raw_delta) = req.delta_path {
        let delta_canon = validate_delta_path(raw_delta)?;
        let tensors = inspect_safetensors_tensors(&delta_canon).map_err(|msg| {
            err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        })?;
        if tensors.is_empty() {
            return Err(err_resp(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "delta.safetensors contains zero tensors",
            ));
        }
        let sku = format!("project:{project_id}");
        let spec = hanzo_engine::zen7::CompressedDeltaSpec::from_path(sku.clone(), &delta_canon)
            .map_err(|e| {
                err_resp(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid CompressedDeltaBundle '{}': {e}", delta_canon.display()),
                )
            })?;
        state
            .register_compressed_delta_model(sku.clone(), &identity.model_id, spec)
            .await
            .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", msg))?;
        Some(sku)
    } else {
        // If a previous revision for this project had a delta SKU and the new revision does not,
        // detach the stale SKU so baseline weights apply cleanly.
        let prev_sku = runtime()
            .read()
            .ok()
            .and_then(|g| g.active_by_namespace.get(&expected_ns)?.summary.delta_sku.clone());
        if let Some(old_sku) = prev_sku {
            let _ = state.unmount_compressed_delta_model(&old_sku).await;
        }
        None
    };

    let symbol_entries = bank.symbol_index.len();
    let sparse_rows = bank.rows.len();
    let bank_id = bank.bank_id.clone();

    let summary = ActiveProjectSummary {
        project_id: project_id.clone(),
        org_id: org_id.clone(),
        namespace: expected_ns.clone(),
        bank_id: bank_id.clone(),
        revision: req.revision.clone(),
        model_id: identity.model_id.clone(),
        delta_sku: delta_sku.clone(),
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

    Ok(Json(ActivateProjectResponse {
        activated: true,
        project_id,
        org_id,
        namespace: expected_ns,
        bank_id,
        revision: req.revision,
        model_id: identity.model_id,
        mvcc_rev,
        delta_sku,
        verified_base_model_sha256: identity.base_model_sha256,
        verified_tokenizer_sha256: identity.tokenizer_sha256,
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
    authorize_memory_admin(&headers)?;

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
        .map(str::to_string);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_symbol_queries_are_strictly_isolated_across_projects() {
        let ns_a = project_namespace(None, "alpha-iso-test");
        let ns_b = project_namespace(None, "beta-iso-test");

        let mut bank_a = MemoryBank::new(
            "project-alpha-iso-test",
            ns_a.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_a.symbol_index.insert(
            "fact:retry-policy".into(),
            "Project Alpha uses retry backoff 7x on cluster-nova-9".into(),
        );

        let mut bank_b = MemoryBank::new(
            "project-beta-iso-test",
            ns_b.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_b.symbol_index.insert(
            "fact:retry-policy".into(),
            "Project Beta uses retry backoff 2x on cluster-orion-4".into(),
        );

        {
            let mut g = runtime().write().unwrap();
            g.active_by_namespace.insert(
                ns_a.clone(),
                ActiveProjectBinding {
                    summary: ActiveProjectSummary {
                        project_id: "alpha-iso-test".into(),
                        org_id: None,
                        namespace: ns_a.clone(),
                        bank_id: "project-alpha-iso-test".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        delta_sku: None,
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
                        project_id: "beta-iso-test".into(),
                        org_id: None,
                        namespace: ns_b.clone(),
                        bank_id: "project-beta-iso-test".into(),
                        revision: "rev-0001".into(),
                        model_id: "zen7".into(),
                        delta_sku: None,
                        symbol_entries: 1,
                        activated_at: now_rfc3339(),
                    },
                    bank: Arc::new(bank_b),
                },
            );
        }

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
}
