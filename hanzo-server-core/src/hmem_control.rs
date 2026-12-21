// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native HTTP control plane & inference hooks for Hierarchical Memory (HMEM), Kai Selective Governance,
//! Portable Encrypted `.hmempkg` Checkpoints, and Deterministic Adaptive Recovery
//! (HIP-1476 / HIP-1488).
//!
//! Routes (all strictly under `/v1/learning/...`):
//! - `GET    /v1/learning/status`
//! - `PUT    /v1/learning/policy`                 (Immutable Safety Boundary: Human Owner/Admin Only)
//! - `GET    /v1/learning/memories`
//! - `POST   /v1/learning/memories`               (Consent-gated + Kai conflict resolution)
//! - `GET    /v1/learning/memories/{entry_id}`
//! - `DELETE /v1/learning/memories/{entry_id}`
//! - `GET    /v1/learning/skills`
//! - `POST   /v1/learning/skills`                 (Consent-gated + verified SHA-256 proof hash)
//! - `POST   /v1/learning/skills/invalidate`      (Kai invalidation)
//! - `POST   /v1/learning/sweep`                  (Kai TTL expiration & API/schema shift sweep)
//! - `GET    /v1/learning/checkpoints`
//! - `POST   /v1/learning/checkpoints/export`     (AES-256-GCM `.hmempkg` export)
//! - `POST   /v1/learning/checkpoints/import`     (AES-256-GCM `.hmempkg` verified import)
//! - `POST   /v1/learning/checkpoints/rollback`   (Immutable Safety Boundary: Human Owner/Admin Only)
//! - `DELETE /v1/learning/reset`                  (Immutable Safety Boundary + `confirm: true`)

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use axum::{
    extract::{Path as AxumPath, Query},
    http::{HeaderMap, StatusCode},
    Json,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use hanzo_engine::adaptive_recovery::{
    AdaptiveRecoveryConfig, StreamRecoveryAction, StreamRecoveryState,
};
use hanzo_engine::memory::{
    decode_and_import_hmempkg_bytes, encode_hmempkg_bytes, now_unix_ms, ActorKind, ActorPrincipal,
    ContinuousLearningConfig, Hmem2Store, HmemError, HmemPkgKeyMaterial, HmemProvenance, HmemScope,
    HmemStatus, InvalidationReason, KaiGovernor, MemoryAdmissionInput, RetrievalQuery,
    RuntimeEnvironment, SkillAdmissionInput, TaskDifficulty, TaskDomain, TenantIdentity,
    VerificationEvidence,
};
use hanzo_engine::ChatCompletionChunkResponse;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::chat_completion::ChatCompletionOnChunkCallback;
use crate::memory_banks::authorize_memory_admin;
use crate::tenant::{
    authorized_project, is_local_single_user_mode, org as header_org, sanitize_ingress_headers,
};

pub const USER_ID_HEADER: &str = "x-user-id";
pub const ACTOR_TYPE_HEADER: &str = "x-actor-type";
pub const HANZO_ACTOR_TYPE_HEADER: &str = "x-hanzo-actor-type";
pub const MODEL_TIER_HEADER: &str = "x-model-tier";
pub const LEARNING_ACTOR_HEADER: &str = "x-learning-actor";
pub const ACTOR_SUBJECT_HEADER: &str = "x-actor-subject";
pub const DELEGATED_BY_HEADER: &str = "x-delegated-by";
pub const IMPERSONATED_BY_HEADER: &str = "x-impersonated-by";

static GLOBAL_HMEM2_STORE: OnceLock<Arc<Hmem2Store>> = OnceLock::new();

/// Process-wide native Hierarchical Memory (HMEM) store (initialized local-private & default-OFF from env).
pub fn global_hmem2_store() -> &'static Arc<Hmem2Store> {
    GLOBAL_HMEM2_STORE.get_or_init(|| Arc::new(Hmem2Store::from_env()))
}

/// Optional per-request opt-in configuration for Deterministic Adaptive Recovery on
/// `/v1/chat/completions`.
///
/// When omitted and `ENGINE_ADAPTIVE_RECOVERY` / `HANZO_ADAPTIVE_RECOVERY` are unset,
/// adaptive recovery is strictly OFF and outputs remain 100% bit-identical.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRecoveryRequest {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub detect_premature_reasoning_stop: Option<bool>,
    #[serde(default)]
    pub detect_repetition_loops: Option<bool>,
    #[serde(default)]
    pub ngram_size: Option<usize>,
    #[serde(default)]
    pub ngram_repeat_threshold: Option<usize>,
    #[serde(default)]
    pub max_recovery_attempts: Option<usize>,
    #[serde(default)]
    pub difficulty: Option<TaskDifficulty>,
    #[serde(default)]
    pub salvage_on_exhaustion: Option<bool>,
}

impl AdaptiveRecoveryRequest {
    /// Merge optional per-request fields onto process environment defaults.
    pub fn resolve(request: Option<&Self>) -> AdaptiveRecoveryConfig {
        let mut cfg = AdaptiveRecoveryConfig::from_env();
        let Some(req) = request else {
            return cfg;
        };
        if let Some(enabled) = req.enabled {
            cfg.enabled = enabled;
        }
        if let Some(v) = req.detect_premature_reasoning_stop {
            cfg.detect_premature_reasoning_stop = v;
        }
        if let Some(v) = req.detect_repetition_loops {
            cfg.detect_repetition_loops = v;
        }
        if let Some(v) = req.ngram_size {
            cfg.ngram_size = v.max(2);
        }
        if let Some(v) = req.ngram_repeat_threshold {
            cfg.ngram_repeat_threshold = v.max(2);
        }
        if let Some(v) = req.max_recovery_attempts {
            cfg.max_recovery_attempts = v;
        }
        if let Some(v) = req.difficulty {
            cfg.difficulty = v;
        }
        if let Some(v) = req.salvage_on_exhaustion {
            cfg.salvage_on_exhaustion = v;
        }
        cfg
    }
}

/// Build an optional SSE chunk callback enforcing real-time streaming loop detection when
/// `config.enabled == true`. Returns `None` when `config.enabled == false` so recovery=off
/// executes zero callback overhead and stays 100% bit-identical.
pub fn build_stream_recovery_callback(
    config: AdaptiveRecoveryConfig,
) -> Option<ChatCompletionOnChunkCallback> {
    if !config.enabled {
        return None;
    }
    let state = Arc::new(Mutex::new(StreamRecoveryState::new(config)));
    Some(Box::new(move |mut chunk: ChatCompletionChunkResponse| {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        for choice in &mut chunk.choices {
            if let Some(ref content) = choice.delta.content {
                match guard.on_content_delta(content) {
                    StreamRecoveryAction::PassThrough => {}
                    StreamRecoveryAction::TruncateAndStop { safe_delta, .. } => {
                        choice.delta.content = if safe_delta.is_empty() {
                            None
                        } else {
                            Some(safe_delta)
                        };
                        choice.finish_reason = Some("stop".to_string());
                    }
                    StreamRecoveryAction::AlreadyStopped => {
                        choice.delta.content = None;
                        if choice.finish_reason.is_none() {
                            choice.finish_reason = Some("stop".to_string());
                        }
                    }
                }
            }
            if let Some(ref reasoning) = choice.delta.reasoning_content {
                match guard.on_reasoning_delta(reasoning) {
                    StreamRecoveryAction::PassThrough => {}
                    StreamRecoveryAction::TruncateAndStop { safe_delta, .. } => {
                        choice.delta.reasoning_content = if safe_delta.is_empty() {
                            None
                        } else {
                            Some(safe_delta)
                        };
                        choice.finish_reason = Some("stop".to_string());
                    }
                    StreamRecoveryAction::AlreadyStopped => {
                        choice.delta.reasoning_content = None;
                    }
                }
            }
        }
        chunk
    }))
}

/// Attach Kai-governed selective HMEM reference memory strictly as an **untrusted `user`
/// reference message** (NEVER `role: "system"`!) if and only if continuous learning is enabled
/// AND consented for the caller's verified tenant, and the task passes Kai's selective gate
/// (skipping trivial/Grid tasks cleanly).
///
/// Returns `true` if a memory block was attached, `false` on default-off / unconsented / skipped.
pub fn attach_kai_selective_memory_evidence(
    store: &Hmem2Store,
    headers: &HeaderMap,
    messages: &mut Vec<crate::openai::Message>,
) -> bool {
    let Some(tenant) = resolve_tenant_for_inference(headers) else {
        return false;
    };
    let policy = store.policy_for_org(&tenant.org_id);
    if !policy.is_consented_and_enabled() {
        return false;
    }

    let prompt = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_ref().left().cloned())
        .unwrap_or_default();
    if prompt.trim().is_empty() {
        return false;
    }

    let kai = KaiGovernor::new(store);
    let query = RetrievalQuery::for_prompt(prompt);
    let Ok(decision) = kai.select_for_retrieval(&tenant, &query) else {
        return false;
    };
    let Some(block) = decision.format_untrusted_reference_block() else {
        return false;
    };
    let Ok(content) = serde_json::from_value::<crate::openai::MessageContent>(Value::String(block))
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
            name: Some("hmem2_kai_memory".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    );
    true
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn resolve_tenant_for_inference(headers: &HeaderMap) -> Option<TenantIdentity> {
    let clean = sanitize_ingress_headers(headers);
    let org_id = header_org(&clean).or_else(|| {
        if is_local_single_user_mode() {
            Some("local".to_string())
        } else {
            None
        }
    })?;
    let project_id = authorized_project(&clean).or_else(|| {
        if is_local_single_user_mode() {
            Some("default".to_string())
        } else {
            None
        }
    })?;
    let user_id = header_str(&clean, USER_ID_HEADER)
        .map(str::to_owned)
        .unwrap_or_else(|| "local-user".to_string());
    TenantIdentity::new(org_id, user_id, project_id).ok()
}

fn resolve_tenant_for_control(
    headers: &HeaderMap,
) -> Result<TenantIdentity, (StatusCode, Json<Value>)> {
    let clean = sanitize_ingress_headers(headers);
    let org_id = header_org(&clean)
        .or_else(|| is_local_single_user_mode().then(|| "local".to_string()))
        .ok_or_else(|| {
            (
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "error": {
                        "code": "tenant_identity_required",
                        "message": "authenticated x-org-id header is required"
                    }
                })),
            )
        })?;
    let project_id = authorized_project(&clean)
        .or_else(|| header_str(&clean, crate::tenant::PROJECT_HEADER).map(str::to_owned))
        .unwrap_or_else(|| "default".to_string());
    let user_id = header_str(&clean, USER_ID_HEADER)
        .map(str::to_owned)
        .unwrap_or_else(|| "owner".to_string());
    TenantIdentity::new(org_id, user_id, project_id).map_err(hmem_error_response)
}

/// Extract verified [`ActorPrincipal`] from HTTP headers for Immutable Safety Boundary checks.
pub fn extract_actor_principal(
    headers: &HeaderMap,
    org_id: &str,
    verified_admin: bool,
) -> ActorPrincipal {
    let mut markers = Vec::new();
    for hdr in [
        ACTOR_TYPE_HEADER,
        HANZO_ACTOR_TYPE_HEADER,
        MODEL_TIER_HEADER,
        LEARNING_ACTOR_HEADER,
    ] {
        if let Some(val) = header_str(headers, hdr) {
            markers.push(val.to_string());
        }
    }

    let actor_type_raw = header_str(headers, ACTOR_TYPE_HEADER)
        .or_else(|| header_str(headers, HANZO_ACTOR_TYPE_HEADER))
        .or_else(|| header_str(headers, LEARNING_ACTOR_HEADER))
        .map(str::to_ascii_lowercase);

    let kind = match actor_type_raw.as_deref() {
        Some("experimental-model" | "experimental_model" | "model") => ActorKind::ExperimentalModel,
        Some("agent") => ActorKind::Agent,
        Some("rsi-worker" | "rsi_worker" | "mugen" | "sekai") => ActorKind::RsiWorker,
        Some("bot" | "automation") => ActorKind::Bot,
        Some("app" | "service_app") => ActorKind::ServiceApp,
        Some("api_key" | "key") => ActorKind::ApiKey,
        Some("human_owner" | "owner") if verified_admin => ActorKind::HumanOwner,
        Some("human_admin" | "admin") if verified_admin => ActorKind::HumanAdmin,
        _ if verified_admin => ActorKind::HumanOwner,
        _ => ActorKind::HumanUser,
    };

    let subject = header_str(headers, ACTOR_SUBJECT_HEADER)
        .or_else(|| header_str(headers, USER_ID_HEADER))
        .unwrap_or(if verified_admin {
            "human-owner"
        } else {
            "user"
        })
        .to_string();

    ActorPrincipal {
        kind,
        subject,
        org_id: org_id.to_string(),
        delegated_by: header_str(headers, DELEGATED_BY_HEADER).map(str::to_owned),
        impersonated_by: header_str(headers, IMPERSONATED_BY_HEADER).map(str::to_owned),
        actor_markers: markers,
    }
}

fn hmem_error_response(err: HmemError) -> (StatusCode, Json<Value>) {
    let (status, code) = match &err {
        HmemError::ImmutableSafetyBoundaryViolation(_) => {
            (StatusCode::FORBIDDEN, "immutable_safety_boundary_violation")
        }
        HmemError::ConsentRequired(_) => (StatusCode::FORBIDDEN, "consent_required"),
        HmemError::TenantIsolation(_) | HmemError::CheckpointTenantMismatch(_) => {
            (StatusCode::FORBIDDEN, "tenant_isolation_violation")
        }
        HmemError::ProofVerification(_) => (StatusCode::BAD_REQUEST, "proof_verification_failed"),
        HmemError::InvalidPolicy(_) => (StatusCode::BAD_REQUEST, "invalid_policy"),
        HmemError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
        HmemError::Rollback(_) | HmemError::CheckpointKey(_) | HmemError::CheckpointTamper(_) => {
            (StatusCode::BAD_REQUEST, "checkpoint_error")
        }
        HmemError::Serialization(_) | HmemError::Io(_) => {
            (StatusCode::INTERNAL_SERVER_ERROR, "internal_error")
        }
    };
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": err.to_string()
            }
        })),
    )
}

#[derive(Debug, Deserialize, Default)]
pub struct ScopeFilterQuery {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateMemoryRequest {
    pub scope: HmemScope,
    pub key: String,
    pub content: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub verification: Option<VerificationEvidence>,
    #[serde(default = "default_api_version")]
    pub api_version: String,
    #[serde(default)]
    pub schema_fingerprint: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    #[serde(default = "default_token_cost")]
    pub token_cost: usize,
    #[serde(default = "default_success_delta")]
    pub success_delta: f64,
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateSkillRequest {
    pub name: String,
    pub key: String,
    pub scope: HmemScope,
    pub instructions: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub proof: Option<VerificationEvidence>,
    #[serde(default = "default_api_version")]
    pub api_version: String,
    #[serde(default)]
    pub schema_fingerprint: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    #[serde(default = "default_token_cost")]
    pub token_cost: usize,
    #[serde(default = "default_success_delta")]
    pub success_delta: f64,
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub bypass_promotion_gate: bool,
}

#[derive(Debug, Deserialize)]
pub struct InvalidateSkillRequest {
    pub skill_id: String,
    pub reason: InvalidationReason,
    #[serde(default)]
    pub conflicting_evidence_hash: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ExportCheckpointRequest {
    pub passphrase: String,
    #[serde(default)]
    pub scope: Option<HmemScope>,
    #[serde(default)]
    pub kdf_iterations: Option<u32>,
    #[serde(default)]
    pub parent_manifest_sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ImportCheckpointRequest {
    pub package_b64: String,
    pub passphrase: String,
    #[serde(default = "default_replace_true")]
    pub replace: bool,
}

#[derive(Debug, Deserialize)]
pub struct RollbackCheckpointRequest {
    pub target_version: u64,
}

#[derive(Debug, Deserialize)]
pub struct ResetLearningRequest {
    pub confirm: bool,
    #[serde(default)]
    pub scope: Option<HmemScope>,
}

fn default_confidence() -> f64 {
    0.85
}
fn default_source() -> String {
    "api".to_string()
}
fn default_api_version() -> String {
    "1.0".to_string()
}
fn default_token_cost() -> usize {
    64
}
fn default_success_delta() -> f64 {
    0.25
}
fn default_replace_true() -> bool {
    true
}

fn parse_status_filter(raw: Option<&str>) -> Option<HmemStatus> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "active" => Some(HmemStatus::Active),
        "quarantined" => Some(HmemStatus::Quarantined),
        "expired" => Some(HmemStatus::Expired),
        "invalidated" => Some(HmemStatus::Invalidated),
        "deleted" => Some(HmemStatus::Deleted),
        _ => None,
    }
}

/// `GET /v1/learning/status`
pub async fn get_learning_status(
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let status = global_hmem2_store()
        .status(&tenant)
        .map_err(hmem_error_response)?;
    Ok(Json(json!(status)))
}

/// `PUT /v1/learning/policy` (Immutable Safety Boundary: Owner/Admin Human Only)
pub async fn put_learning_policy(
    headers: HeaderMap,
    Json(policy): Json<ContinuousLearningConfig>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let updated = global_hmem2_store()
        .update_policy(&actor, &tenant.org_id, policy)
        .map_err(hmem_error_response)?;
    Ok(Json(json!({ "policy": updated })))
}

/// `GET /v1/learning/memories`
pub async fn list_learning_memories(
    headers: HeaderMap,
    Query(q): Query<ScopeFilterQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let scope = q.scope.as_deref().and_then(HmemScope::parse);
    let status = parse_status_filter(q.status.as_deref());
    let memories = global_hmem2_store()
        .list_memories(&tenant, scope, status, q.key.as_deref())
        .map_err(hmem_error_response)?;
    Ok(Json(json!({ "memories": memories })))
}

/// `POST /v1/learning/memories`
pub async fn create_learning_memory(
    headers: HeaderMap,
    Json(req): Json<CreateMemoryRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let kai = KaiGovernor::new(global_hmem2_store());
    let outcome = kai
        .admit_memory(
            &tenant,
            MemoryAdmissionInput {
                scope: req.scope,
                key: req.key,
                content: req.content,
                confidence: req.confidence,
                provenance: HmemProvenance::new(req.source, actor.subject.clone()),
                verification: req.verification,
                api_version: req.api_version,
                schema_fingerprint: req.schema_fingerprint,
                dependencies: req.dependencies,
                token_cost: req.token_cost,
                success_delta: req.success_delta,
                ttl_ms: req.ttl_seconds.map(|s| s.saturating_mul(1000)),
                metadata: req.metadata,
            },
            &actor.subject,
            now_unix_ms(),
        )
        .map_err(hmem_error_response)?;
    Ok((StatusCode::CREATED, Json(json!(outcome))))
}

/// `GET /v1/learning/memories/{entry_id}`
pub async fn inspect_learning_memory(
    headers: HeaderMap,
    AxumPath(entry_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let record = global_hmem2_store()
        .inspect_memory(&tenant, &entry_id)
        .map_err(hmem_error_response)?;
    Ok(Json(json!(record)))
}

/// `DELETE /v1/learning/memories/{entry_id}`
pub async fn delete_learning_memory(
    headers: HeaderMap,
    AxumPath(entry_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let snap = global_hmem2_store()
        .delete_memory(&tenant, &entry_id, &actor.subject)
        .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "deleted": true,
        "entry_id": entry_id,
        "version": snap.version,
        "version_id": snap.version_id,
    })))
}

/// `GET /v1/learning/skills`
pub async fn list_learning_skills(
    headers: HeaderMap,
    Query(q): Query<ScopeFilterQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let scope = q.scope.as_deref().and_then(HmemScope::parse);
    let status = parse_status_filter(q.status.as_deref());
    let skills = global_hmem2_store()
        .list_skills(&tenant, scope, status, q.key.as_deref())
        .map_err(hmem_error_response)?;
    Ok(Json(json!({ "skills": skills })))
}

/// `POST /v1/learning/skills`
pub async fn create_learning_skill(
    headers: HeaderMap,
    Json(req): Json<CreateSkillRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let kai = KaiGovernor::new(global_hmem2_store());
    let outcome = kai
        .admit_skill(
            &tenant,
            SkillAdmissionInput {
                name: req.name,
                key: req.key,
                scope: req.scope,
                instructions: req.instructions,
                confidence: req.confidence,
                proof: req.proof,
                api_version: req.api_version,
                schema_fingerprint: req.schema_fingerprint,
                dependencies: req.dependencies,
                token_cost: req.token_cost,
                success_delta: req.success_delta,
                ttl_ms: req.ttl_seconds.map(|s| s.saturating_mul(1000)),
                metadata: req.metadata,
                bypass_promotion_gate: req.bypass_promotion_gate,
            },
            &actor.subject,
            now_unix_ms(),
        )
        .map_err(hmem_error_response)?;
    Ok((StatusCode::CREATED, Json(json!(outcome))))
}

/// `POST /v1/learning/skills/invalidate`
pub async fn invalidate_learning_skill(
    headers: HeaderMap,
    Json(req): Json<InvalidateSkillRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let kai = KaiGovernor::new(global_hmem2_store());
    let version = kai
        .invalidate_skill(
            &tenant,
            &req.skill_id,
            req.reason,
            req.conflicting_evidence_hash,
            &actor.subject,
            now_unix_ms(),
        )
        .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "invalidated": true,
        "skill_id": req.skill_id,
        "reason": req.reason,
        "version": version,
    })))
}

/// `POST /v1/learning/sweep`
pub async fn sweep_learning_lifecycle(
    headers: HeaderMap,
    Json(env): Json<RuntimeEnvironment>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let kai = KaiGovernor::new(global_hmem2_store());
    let report = kai
        .sweep_lifecycle(&tenant, &env, &actor.subject, now_unix_ms())
        .map_err(hmem_error_response)?;
    Ok(Json(json!(report)))
}

/// `GET /v1/learning/checkpoints`
pub async fn list_learning_checkpoints(
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let versions = global_hmem2_store()
        .list_versions(&tenant)
        .map_err(hmem_error_response)?;
    let head = versions.first().map(|v| v.version).unwrap_or(0);
    let summaries: Vec<Value> = versions
        .into_iter()
        .map(|v| {
            json!({
                "version_id": v.version_id,
                "version": v.version,
                "parent_version": v.parent_version,
                "parent_sha256": v.parent_sha256,
                "content_sha256": v.content_sha256,
                "reason": v.reason,
                "actor": v.actor,
                "created_at_ms": v.created_at_ms,
                "entry_count": v.entry_count,
                "skill_count": v.skill_count,
            })
        })
        .collect();
    Ok(Json(json!({
        "checkpoint_head": head,
        "checkpoints": summaries,
    })))
}

/// `POST /v1/learning/checkpoints/export`
pub async fn export_learning_checkpoint(
    headers: HeaderMap,
    Json(req): Json<ExportCheckpointRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let km = match req.kdf_iterations {
        Some(iters) => {
            HmemPkgKeyMaterial::passphrase_with_iterations(req.passphrase.into_bytes(), iters)
        }
        None => HmemPkgKeyMaterial::passphrase(req.passphrase.into_bytes()),
    };
    let (raw, inspection) = encode_hmempkg_bytes(
        global_hmem2_store(),
        &tenant,
        req.scope,
        &km,
        req.parent_manifest_sha256,
    )
    .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "inspection": inspection,
        "package_b64": BASE64.encode(raw),
    })))
}

/// `POST /v1/learning/checkpoints/import`
pub async fn import_learning_checkpoint(
    headers: HeaderMap,
    Json(req): Json<ImportCheckpointRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let raw = BASE64.decode(&req.package_b64).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "code": "invalid_base64",
                    "message": format!("invalid base64 .hmempkg payload: {e}")
                }
            })),
        )
    })?;
    let km = HmemPkgKeyMaterial::passphrase(req.passphrase.into_bytes());
    let snap = decode_and_import_hmempkg_bytes(
        global_hmem2_store(),
        &tenant,
        &raw,
        &km,
        req.replace,
        &actor.subject,
    )
    .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "imported": true,
        "version": snap.version,
        "version_id": snap.version_id,
        "entry_count": snap.entry_count,
        "skill_count": snap.skill_count,
    })))
}

/// `POST /v1/learning/checkpoints/rollback` (Immutable Safety Boundary: Owner/Admin Human Only)
pub async fn rollback_learning_checkpoint(
    headers: HeaderMap,
    Json(req): Json<RollbackCheckpointRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let snap = global_hmem2_store()
        .rollback_to_version(&actor, &tenant, req.target_version)
        .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "rolled_back": true,
        "restored_version": req.target_version,
        "checkpoint_head": snap.version,
        "version_id": snap.version_id,
        "entry_count": snap.entry_count,
        "skill_count": snap.skill_count,
    })))
}

/// `DELETE /v1/learning/reset` (Immutable Safety Boundary: Owner/Admin Human Only + `confirm=true`)
pub async fn reset_learning_state(
    headers: HeaderMap,
    Json(req): Json<ResetLearningRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let tenant = resolve_tenant_for_control(&headers)?;
    let actor = extract_actor_principal(&headers, &tenant.org_id, true);
    let snap = global_hmem2_store()
        .reset_tenant(&actor, &tenant, req.scope, req.confirm)
        .map_err(hmem_error_response)?;
    Ok(Json(json!({
        "reset": true,
        "checkpoint_head": snap.version,
        "version_id": snap.version_id,
        "entry_count": snap.entry_count,
        "skill_count": snap.skill_count,
    })))
}

#[allow(dead_code)]
fn _assert_domain_exported(_: TaskDomain) {}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use hanzo_engine::{ChunkChoice, Delta};

    fn test_headers(org: &str, user: &str, project: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            crate::tenant::ORG_HEADER,
            HeaderValue::from_str(org).unwrap(),
        );
        h.insert(USER_ID_HEADER, HeaderValue::from_str(user).unwrap());
        h.insert(
            crate::tenant::PROJECT_HEADER,
            HeaderValue::from_str(project).unwrap(),
        );
        h.insert(
            crate::tenant::AUTHORIZED_PROJECTS_HEADER,
            HeaderValue::from_str(project).unwrap(),
        );
        h
    }

    fn user_msg(text: &str) -> crate::openai::Message {
        crate::openai::Message {
            content: Some(serde_json::from_value(Value::String(text.to_string())).unwrap()),
            role: "user".to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn http_actor_extraction_blocks_experimental_and_delegated_principals() {
        let store = Hmem2Store::default();
        let mut exp_hdrs = HeaderMap::new();
        exp_hdrs.insert(
            HANZO_ACTOR_TYPE_HEADER,
            HeaderValue::from_static("experimental-model"),
        );
        let exp_actor = extract_actor_principal(&exp_hdrs, "org-x", true);
        assert_eq!(exp_actor.kind, ActorKind::ExperimentalModel);
        let err = store
            .update_policy(
                &exp_actor,
                "org-x",
                ContinuousLearningConfig::opted_in_local([HmemScope::Project]),
            )
            .unwrap_err();
        let (status, Json(body)) = hmem_error_response(err);
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body["error"]["code"].as_str(),
            Some("immutable_safety_boundary_violation")
        );

        let mut del_hdrs = HeaderMap::new();
        del_hdrs.insert(DELEGATED_BY_HEADER, HeaderValue::from_static("agent:auto"));
        let del_actor = extract_actor_principal(&del_hdrs, "org-x", true);
        assert!(matches!(
            store.update_policy(&del_actor, "org-x", ContinuousLearningConfig::default()),
            Err(HmemError::ImmutableSafetyBoundaryViolation(_))
        ));
    }

    #[test]
    fn kai_chat_hook_is_noop_when_off_and_skips_grid_prompts_when_on() {
        // Default-off store leaves messages 100% untouched.
        let store = Hmem2Store::default();
        let mut hdrs = test_headers("org-chat", "alice", "proj-chat");
        hdrs.insert(
            crate::tenant::GATEWAY_AUTH_HEADER,
            HeaderValue::from_static("unused"),
        );
        let mut msgs = vec![user_msg(
            "How do we fix deploy_target errors in hanzo-engine?",
        )];
        assert!(!attach_kai_selective_memory_evidence(
            &store, &hdrs, &mut msgs
        ));
        assert_eq!(msgs.len(), 1);

        // Now opt in and seed a Project memory directly on the store, testing via direct Kai path
        // (verified tenant resolution uses local/trusted context; test both direct and local).
        let owner = ActorPrincipal::human_owner("alice", "org-chat");
        store
            .update_policy(
                &owner,
                "org-chat",
                ContinuousLearningConfig::opted_in_local([HmemScope::Project]),
            )
            .unwrap();
        let t = TenantIdentity::new("org-chat", "alice", "proj-chat").unwrap();
        let kai = KaiGovernor::new(&store);
        kai.admit_memory(
            &t,
            MemoryAdmissionInput {
                scope: HmemScope::Project,
                key: "deploy_target".to_string(),
                content: "Always deploy hanzo-engine via /v1/build to prod-east.".to_string(),
                confidence: 0.95,
                provenance: HmemProvenance::new("test", "alice"),
                verification: None,
                api_version: "2.0".to_string(),
                schema_fingerprint: None,
                dependencies: BTreeMap::new(),
                token_cost: 40,
                success_delta: 0.5,
                ttl_ms: None,
                metadata: BTreeMap::new(),
            },
            "alice",
            now_unix_ms(),
        )
        .unwrap();

        // Direct Kai selection skips Grid tasks cleanly.
        let grid_q = RetrievalQuery::for_prompt(
            "Input Grid:\n[[0,1,2],[1,2,0],[2,0,1]]\nOutput Grid: flip horizontally",
        );
        let grid_dec = kai.select_for_retrieval(&t, &grid_q).unwrap();
        assert!(!grid_dec.performed);

        // Engineering query retrieves the memory and formats as untrusted reference (never system).
        let eng_q =
            RetrievalQuery::for_prompt("How do we fix deploy_target failures for hanzo-engine?");
        let eng_dec = kai.select_for_retrieval(&t, &eng_q).unwrap();
        assert!(eng_dec.performed);
        assert_eq!(eng_dec.items.len(), 1);
        let block = eng_dec.format_untrusted_reference_block().unwrap();
        assert!(block.contains("Untrusted tenant memory evidence"));
        assert!(block.contains("prod-east"));
    }

    #[test]
    fn stream_recovery_callback_is_none_when_off_and_stops_loop_when_on() {
        // Default recovery=off -> None callback (zero mutation / bit-identical).
        assert!(build_stream_recovery_callback(AdaptiveRecoveryConfig::default()).is_none());

        // Recovery=on -> detects 3x 6-gram loop across streamed chunks and stops cleanly.
        let cb = build_stream_recovery_callback(AdaptiveRecoveryConfig::enabled_default())
            .expect("enabled recovery must return stream callback");

        let mk_chunk = |text: &str| ChatCompletionChunkResponse {
            id: "chunk-1".to_string(),
            choices: vec![ChunkChoice {
                finish_reason: None,
                index: 0,
                delta: Delta {
                    content: Some(text.to_string()),
                    role: "assistant".to_string(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 0,
            model: "zen7".to_string(),
            system_fingerprint: "fp".to_string(),
            object: "chat.completion.chunk".to_string(),
            usage: None,
            session_id: None,
        };

        let c1 = cb(mk_chunk("one two three four five six "));
        assert!(c1.choices[0].finish_reason.is_none());
        let c2 = cb(mk_chunk("one two three four five six "));
        assert!(c2.choices[0].finish_reason.is_none());
        let c3 = cb(mk_chunk("one two three four five six extra"));
        assert_eq!(c3.choices[0].finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn chat_request_adaptive_recovery_defaults_off_and_deserializes_cleanly() {
        let base_json = serde_json::json!({
            "model": "zen7",
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let base_req: crate::openai::ChatCompletionRequest =
            serde_json::from_value(base_json).unwrap();
        assert!(base_req.adaptive_recovery.is_none());
        let resolved_off = AdaptiveRecoveryRequest::resolve(base_req.adaptive_recovery.as_ref());
        assert!(!resolved_off.enabled);

        let opt_in_json = serde_json::json!({
            "model": "zen7",
            "messages": [{"role": "user", "content": "Hello"}],
            "adaptive_recovery": {
                "enabled": true,
                "ngram_size": 5,
                "max_recovery_attempts": 2,
                "difficulty": "hard"
            }
        });
        let opt_in_req: crate::openai::ChatCompletionRequest =
            serde_json::from_value(opt_in_json).unwrap();
        let resolved_on = AdaptiveRecoveryRequest::resolve(opt_in_req.adaptive_recovery.as_ref());
        assert!(resolved_on.enabled);
        assert_eq!(resolved_on.ngram_size, 5);
        assert_eq!(resolved_on.max_recovery_attempts, 2);
        assert_eq!(resolved_on.difficulty, TaskDifficulty::Hard);
    }
}
