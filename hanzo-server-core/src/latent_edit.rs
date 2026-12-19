//! Authorized server-side handle registry and HTTP endpoints for request-scoped activation
//! and latent editing (`hanzoai/engine#311`).
//!
//! Security model:
//! - Handles are scoped to `(org, project)` derived via [`crate::tenant`] (never trusting raw
//!   spoofed headers when hosted gateway auth is configured).
//! - Cross-org or cross-project handle resolution/deletion fails closed with `403 Forbidden`.
//! - Inline specs are rejected in hosted mode unless `ENGINE_ALLOW_INLINE_LATENT_EDITS=1` is
//!   explicitly enabled.
//! - Every resolution re-validates coordinate revision, expiration deadline, and model/backend
//!   capabilities so stale or expired plans never execute.

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock, RwLock,
};

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use hanzo_engine::latent_edit::{
    now_unix_ms, validate_and_compile_plan, LatentEditCapabilities, LatentEditError,
    LatentEditPlan, LatentEditSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::types::SharedState;

/// Per-request latent edit reference attached to `ChatCompletionRequest`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestLatentEdit {
    /// Reference an authorized server-side latent edit handle registered via
    /// `POST /v1/latent-edits/handles`.
    Handle { handle_id: String },
    /// Direct inline latent edit specification (local single-user mode or explicit
    /// `ENGINE_ALLOW_INLINE_LATENT_EDITS=1` opt-in).
    Inline(LatentEditSpec),
}

/// Principal scope owning a server-side latent edit handle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LatentEditScope {
    pub org: Option<String>,
    pub project: Option<String>,
}

#[derive(Clone, Debug)]
struct StoredHandle {
    scope: LatentEditScope,
    model_id: Option<String>,
    plan: Arc<LatentEditPlan>,
}

/// Thread-safe server-side registry of authorized request-scoped latent edit handles.
#[derive(Default)]
pub struct LatentEditHandleRegistry {
    next_id: AtomicU64,
    handles: RwLock<HashMap<String, StoredHandle>>,
}

impl LatentEditHandleRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &self,
        scope: LatentEditScope,
        model_id: Option<String>,
        spec: &LatentEditSpec,
        caps: &LatentEditCapabilities,
        now_ms: u64,
    ) -> Result<(String, Arc<LatentEditPlan>), LatentEditError> {
        let plan = Arc::new(validate_and_compile_plan(spec, caps, now_ms)?);
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let handle_id = format!("le_{seq:08x}_{}", &plan.effective_edit_id[..12]);
        let mut guard = self
            .handles
            .write()
            .expect("latent edit handle registry write lock");
        guard.insert(
            handle_id.clone(),
            StoredHandle {
                scope,
                model_id,
                plan: Arc::clone(&plan),
            },
        );
        Ok((handle_id, plan))
    }

    pub fn resolve(
        &self,
        handle_id: &str,
        caller_scope: &LatentEditScope,
        requested_model_id: Option<&str>,
        caps: &LatentEditCapabilities,
        now_ms: u64,
    ) -> Result<Arc<LatentEditPlan>, LatentEditError> {
        let stored = {
            let guard = self
                .handles
                .read()
                .expect("latent edit handle registry read lock");
            guard.get(handle_id).cloned()
        }
        .ok_or_else(|| LatentEditError::HandleNotFound {
            handle_id: handle_id.to_string(),
        })?;

        if stored.scope != *caller_scope {
            return Err(LatentEditError::UnauthorizedScope {
                message: format!(
                    "caller scope is not authorized to use latent edit handle '{handle_id}'"
                ),
            });
        }
        if let (Some(bound_model), Some(req_model)) =
            (stored.model_id.as_deref(), requested_model_id)
        {
            if bound_model != req_model {
                return Err(LatentEditError::UnsupportedTarget {
                    message: format!(
                        "latent edit handle '{handle_id}' is bound to model '{bound_model}', not '{req_model}'"
                    ),
                });
            }
        }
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
        if stored.plan.coordinate_revision != caps.coordinate_revision {
            return Err(LatentEditError::StaleCoordinateRevision {
                expected: caps.coordinate_revision.clone(),
                provided: stored.plan.coordinate_revision.clone(),
            });
        }
        stored.plan.check_not_expired(now_ms)?;
        Ok(stored.plan)
    }

    pub fn delete(
        &self,
        handle_id: &str,
        caller_scope: &LatentEditScope,
    ) -> Result<bool, LatentEditError> {
        let mut guard = self
            .handles
            .write()
            .expect("latent edit handle registry write lock");
        let Some(existing) = guard.get(handle_id) else {
            return Err(LatentEditError::HandleNotFound {
                handle_id: handle_id.to_string(),
            });
        };
        if existing.scope != *caller_scope {
            return Err(LatentEditError::UnauthorizedScope {
                message: format!(
                    "caller scope is not authorized to revoke latent edit handle '{handle_id}'"
                ),
            });
        }
        guard.remove(handle_id);
        Ok(true)
    }
}

static GLOBAL_HANDLE_REGISTRY: OnceLock<LatentEditHandleRegistry> = OnceLock::new();

pub fn global_handle_registry() -> &'static LatentEditHandleRegistry {
    GLOBAL_HANDLE_REGISTRY.get_or_init(LatentEditHandleRegistry::new)
}

fn allow_inline_latent_edits() -> bool {
    if crate::tenant::configured_gateway_secret().is_none() {
        return true;
    }
    hanzo_engine::engine_env_var(
        "ENGINE_ALLOW_INLINE_LATENT_EDITS",
        "HANZO_ALLOW_INLINE_LATENT_EDITS",
    )
    .ok()
    .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
}

/// Derive the authorized caller scope for latent edit operations from sanitized ingress headers.
pub fn derive_caller_scope(headers: &HeaderMap) -> Result<LatentEditScope, LatentEditError> {
    let gateway_configured = crate::tenant::configured_gateway_secret().is_some();
    if gateway_configured && !crate::tenant::is_trusted_gateway_context(headers) {
        return Err(LatentEditError::UnauthorizedScope {
            message: "hosted latent edit operations require verified gateway authentication"
                .to_string(),
        });
    }
    let org = crate::tenant::org(headers);
    let raw_project = crate::tenant::project(headers);
    let project = if raw_project.is_some() {
        let Some(auth_proj) = crate::tenant::authorized_project(headers) else {
            return Err(LatentEditError::UnauthorizedScope {
                message: "requested x-project-id is not authorized for this principal".to_string(),
            });
        };
        Some(auth_proj)
    } else {
        None
    };
    if gateway_configured && org.is_none() {
        return Err(LatentEditError::UnauthorizedScope {
            message: "hosted latent edit operations require an authenticated x-org-id".to_string(),
        });
    }
    Ok(LatentEditScope { org, project })
}

/// Map a typed [`LatentEditError`] into a structured HTTP error response.
pub fn error_to_http(err: &LatentEditError) -> (StatusCode, Json<serde_json::Value>) {
    let status = match err {
        LatentEditError::UnauthorizedScope { .. } => StatusCode::FORBIDDEN,
        LatentEditError::HandleNotFound { .. } => StatusCode::NOT_FOUND,
        LatentEditError::StaleCoordinateRevision { .. } => StatusCode::CONFLICT,
        LatentEditError::ExpiredDeadline { .. } => StatusCode::GONE,
        LatentEditError::UnsupportedModel { .. } | LatentEditError::UnsupportedBackend { .. } => {
            StatusCode::UNPROCESSABLE_ENTITY
        }
        LatentEditError::EmptyPlan { .. }
        | LatentEditError::TooManyTargets { .. }
        | LatentEditError::UnsupportedTarget { .. }
        | LatentEditError::InvalidDimension { .. }
        | LatentEditError::NonFiniteValue { .. }
        | LatentEditError::NormLimitExceeded { .. } => StatusCode::BAD_REQUEST,
    };
    (
        status,
        Json(json!({
            "error": {
                "code": err.code(),
                "message": err.to_string(),
                "details": err,
            }
        })),
    )
}

/// Resolve and validate a per-request [`RequestLatentEdit`] against the registry and live model
/// capabilities before dispatching to the engine.
pub fn resolve_with_registry(
    registry: &LatentEditHandleRegistry,
    headers: &HeaderMap,
    request_edit: &RequestLatentEdit,
    requested_model_id: Option<&str>,
    caps: &LatentEditCapabilities,
    now_ms: u64,
    inline_allowed: bool,
) -> Result<Arc<LatentEditPlan>, LatentEditError> {
    let scope = derive_caller_scope(headers)?;
    match request_edit {
        RequestLatentEdit::Handle { handle_id } => {
            registry.resolve(handle_id, &scope, requested_model_id, caps, now_ms)
        }
        RequestLatentEdit::Inline(spec) => {
            if !inline_allowed {
                return Err(LatentEditError::UnauthorizedScope {
                    message: "inline latent edit specs are disabled in hosted mode; register an authorized handle via POST /v1/latent-edits/handles".to_string(),
                });
            }
            Ok(Arc::new(validate_and_compile_plan(spec, caps, now_ms)?))
        }
    }
}

/// Resolve a `ChatCompletionRequest`'s optional `latent_edit` against the live engine state.
pub async fn resolve_chat_latent_edit(
    state: &SharedState,
    headers: &HeaderMap,
    request_edit: &RequestLatentEdit,
    model_id: Option<&str>,
) -> Result<Arc<LatentEditPlan>, (StatusCode, Json<serde_json::Value>)> {
    let caps = state
        .latent_edit_capabilities(model_id)
        .await
        .map_err(|msg| error_to_http(&LatentEditError::UnsupportedModel { message: msg }))?;
    resolve_with_registry(
        global_handle_registry(),
        headers,
        request_edit,
        model_id,
        &caps,
        now_unix_ms(),
        allow_inline_latent_edits(),
    )
    .map_err(|e| error_to_http(&e))
}

#[derive(Deserialize)]
pub struct CapabilitiesQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// `GET /v1/latent-edits/capabilities` — discover native latent-editing geometry and support.
pub async fn get_latent_edit_capabilities(
    State(state): State<SharedState>,
    Query(query): Query<CapabilitiesQuery>,
) -> Response {
    let model_id = query.model.as_deref().filter(|m| *m != "default");
    match state.latent_edit_capabilities(model_id).await {
        Ok(caps) => (StatusCode::OK, Json(caps)).into_response(),
        Err(msg) => {
            error_to_http(&LatentEditError::UnsupportedModel { message: msg }).into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct RegisterHandleRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(flatten)]
    pub spec: LatentEditSpec,
}

#[derive(Debug, Serialize)]
pub struct RegisterHandleResponse {
    pub handle_id: String,
    pub edit_id: String,
    pub effective_edit_id: String,
    pub coordinate_revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at_unix_ms: Option<u64>,
}

/// `POST /v1/latent-edits/handles` — register a validated, scope-bound latent edit handle.
pub async fn register_latent_edit_handle(
    State(state): State<SharedState>,
    headers: HeaderMap,
    Json(body): Json<RegisterHandleRequest>,
) -> Response {
    let headers = crate::tenant::sanitize_ingress_headers(&headers);
    let scope = match derive_caller_scope(&headers) {
        Ok(s) => s,
        Err(err) => return error_to_http(&err).into_response(),
    };
    let model_id = body
        .model
        .as_deref()
        .filter(|m| *m != "default")
        .map(str::to_string);
    let caps = match state.latent_edit_capabilities(model_id.as_deref()).await {
        Ok(c) => c,
        Err(msg) => {
            return error_to_http(&LatentEditError::UnsupportedModel { message: msg })
                .into_response()
        }
    };
    match global_handle_registry().register(scope, model_id, &body.spec, &caps, now_unix_ms()) {
        Ok((handle_id, plan)) => (
            StatusCode::CREATED,
            Json(RegisterHandleResponse {
                handle_id,
                edit_id: plan.edit_id.clone(),
                effective_edit_id: plan.effective_edit_id.clone(),
                coordinate_revision: plan.coordinate_revision.clone(),
                expires_at_unix_ms: plan.expires_at_unix_ms,
            }),
        )
            .into_response(),
        Err(err) => error_to_http(&err).into_response(),
    }
}

/// `DELETE /v1/latent-edits/handles/{handle_id}` — revoke a scope-bound latent edit handle.
pub async fn delete_latent_edit_handle(
    headers: HeaderMap,
    Path(handle_id): Path<String>,
) -> Response {
    let headers = crate::tenant::sanitize_ingress_headers(&headers);
    let scope = match derive_caller_scope(&headers) {
        Ok(s) => s,
        Err(err) => return error_to_http(&err).into_response(),
    };
    match global_handle_registry().delete(&handle_id, &scope) {
        Ok(deleted) => (
            StatusCode::OK,
            Json(json!({ "handle_id": handle_id, "deleted": deleted })),
        )
            .into_response(),
        Err(err) => error_to_http(&err).into_response(),
    }
}

#[cfg(test)]
#[path = "latent_edit_tests.rs"]
mod tests;
