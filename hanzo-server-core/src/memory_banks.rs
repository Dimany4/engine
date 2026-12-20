// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live MVCC programmable memory bank (`.hmem`) HTTP control endpoints:
//! - `GET  /v1/memory/banks` (`?model=<optional>`) — inspect active banks & MVCC revision
//! - `POST /v1/memory/banks/mount` — validate & atomically mount or hot-swap a `.hmem` bank
//! - `POST /v1/memory/banks/unmount` — unmount a bank by `bank_id` (and optional `namespace`)
//! - `POST /v1/memory/banks/rollback` — roll back to any retained MVCC rev (`0` = pure base)
//!
//! All mutating endpoints fail closed behind Hanzo IAM (`hanzo.id`) JWKS JWT verification
//! (`owner == "admin"` SuperAdmin or allowed IAM service app in `ENGINE_ADMIN_APPS`, default
//! `admin/hanzo-cloud`). Optional `HANZO_MEMORY_BANK_DIR` / `ENGINE_MEMORY_BANK_DIR` restricts
//! mountable `.hmem` paths to a canonicalized directory tree.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use axum::{
    extract::{Query, State},
    http::{
        header::{HeaderName, AUTHORIZATION},
        HeaderMap, HeaderValue, StatusCode,
    },
    Json,
};
use hanzo_engine::memory::{
    MemoryBankMutationResponse, MemoryBankResolveError, MemoryBanksStatus,
    ResolvedRequestMemoryBanks, MAX_HMEM_PAYLOAD_BYTES,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::types::{ExtractedState, SharedState};

/// Optional comma-separated header selecting per-request `.hmem` memory bank IDs on
/// `POST /v1/chat/completions`.
pub const MEMORY_BANKS_HEADER: &str = "x-hanzo-memory-banks";

/// Response header exposing the pinned MVCC `.hmem` overlay revision that served a request.
pub const MEMORY_OVERLAY_REV_HEADER: &str = "x-hanzo-memory-overlay-rev";

const DEFAULT_MEMORY_BANK_API_HOST: &str = "api.hanzo.ai";

#[derive(Debug, Deserialize, Default)]
pub struct ListMemoryBanksQuery {
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct MountMemoryBankRequest {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct UnmountMemoryBankRequest {
    pub bank_id: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct RollbackMemoryBanksRequest {
    pub target_rev: u32,
    #[serde(default)]
    pub model: Option<String>,
}

pub(crate) async fn authorize_memory_admin(
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<Value>)> {
    crate::iam::authorize_admin(headers).await
}

pub(crate) fn authorize_memory_admin_cached(
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<Value>)> {
    crate::iam::authorize_admin_cached(headers)
}

/// Validate `.hmem` extension, canonicalize path, and enforce optional `HANZO_MEMORY_BANK_DIR`
/// containment before passing the path to `MemoryBank::load_hmem`.
pub(crate) fn validate_mount_path(raw: &str) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "path must be a non-empty .hmem file path",
                    "type": "invalid_request_error"
                }
            })),
        ));
    }
    let path = Path::new(trimmed);
    if path.extension().and_then(|e| e.to_str()) != Some("hmem") {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("refusing to mount '{}': file must have .hmem extension", path.display()),
                    "type": "invalid_request_error"
                }
            })),
        ));
    }
    let canon = std::fs::canonicalize(path).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("cannot resolve .hmem path '{}': {e}", path.display()),
                    "type": "invalid_request_error"
                }
            })),
        )
    })?;
    if !canon.is_file() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("'{}' is not a regular file", canon.display()),
                    "type": "invalid_request_error"
                }
            })),
        ));
    }

    if let Ok(root_raw) =
        hanzo_engine::engine_env_var("ENGINE_MEMORY_BANK_DIR", "HANZO_MEMORY_BANK_DIR")
    {
        let root_trimmed = root_raw.trim();
        if !root_trimmed.is_empty() {
            let root_canon = std::fs::canonicalize(root_trimmed).map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "message": format!("configured memory bank root '{}' is invalid: {e}", root_trimmed),
                            "type": "server_error"
                        }
                    })),
                )
            })?;
            if !canon.starts_with(&root_canon) {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "error": {
                            "message": format!("path '{}' is outside configured memory bank directory", path.display()),
                            "type": "forbidden"
                        }
                    })),
                ));
            }
        }
    }

    Ok(canon)
}

fn bad_request(code: &str, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "invalid_request_error",
                "code": code
            }
        })),
    )
}

fn memory_bank_api_host() -> String {
    hanzo_engine::engine_env_var("ENGINE_MEMORY_BANK_API_HOST", "HANZO_MEMORY_BANK_API_HOST")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_MEMORY_BANK_API_HOST.to_string())
}

fn is_allowed_s3_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.is_empty() || h == "localhost" || h.ends_with(".localhost") {
        return false;
    }
    if h == "s3.hanzo.ai"
        || h.ends_with(".s3.hanzo.ai")
        || h.ends_with(".s3.amazonaws.com")
        || h.ends_with(".r2.cloudflarestorage.com")
        || (h.contains(".s3.") && h.ends_with(".amazonaws.com"))
    {
        return true;
    }
    if let Ok(extra) =
        hanzo_engine::engine_env_var("ENGINE_MEMORY_BANK_S3_HOSTS", "HANZO_MEMORY_BANK_S3_HOSTS")
    {
        for allowed in extra.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let allowed = allowed.to_ascii_lowercase();
            if let Some(suffix) = allowed.strip_prefix("*.") {
                if h.ends_with(&format!(".{suffix}")) {
                    return true;
                }
            } else if h == allowed {
                return true;
            }
        }
    }
    false
}

fn is_valid_bank_path_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.len() <= 128
        && !seg.contains("..")
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(crate) fn validate_sha256_hex(raw: &str) -> Result<String, (StatusCode, Json<Value>)> {
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.len() != 64 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad_request(
            "invalid_sha256",
            "expected_sha256 must be a 64-character hex SHA-256 digest",
        ));
    }
    Ok(normalized)
}

/// Strictly validate a remote `.hmem` mount URL before any network call:
/// - `https://` scheme only, no credentials, no IP-literal or localhost hosts (SSRF-safe).
/// - Either `https://api.hanzo.ai/v1/memory/banks/{id}/download` (with optional query params)
///   or an allowlisted signed S3 URL carrying an explicit signature query parameter.
pub(crate) fn validate_mount_url(raw: &str) -> Result<url::Url, (StatusCode, Json<Value>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(bad_request("invalid_url", "url must be non-empty"));
    }
    let parsed = url::Url::parse(trimmed)
        .map_err(|e| bad_request("invalid_url", format!("invalid mount url: {e}")))?;
    if parsed.scheme() != "https" {
        return Err(bad_request(
            "invalid_url",
            "mount url must use https:// scheme",
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(bad_request(
            "invalid_url",
            "mount url must not embed userinfo credentials",
        ));
    }
    let host = match parsed.host() {
        Some(url::Host::Domain(domain)) => domain.to_ascii_lowercase(),
        _ => {
            return Err(bad_request(
                "invalid_url",
                "mount url host must be an allowlisted domain name (IP literals are forbidden)",
            ));
        }
    };
    let api_host = memory_bank_api_host();
    if host == api_host {
        let segs: Vec<&str> = parsed
            .path_segments()
            .map(|s| s.collect())
            .unwrap_or_default();
        if segs.len() == 5
            && segs[0] == "v1"
            && segs[1] == "memory"
            && segs[2] == "banks"
            && is_valid_bank_path_segment(segs[3])
            && segs[4] == "download"
        {
            return Ok(parsed);
        }
        return Err(bad_request(
            "invalid_url",
            format!("api mount url must match https://{api_host}/v1/memory/banks/{{id}}/download"),
        ));
    }

    if is_allowed_s3_host(&host) {
        let has_signature = parsed.query_pairs().any(|(k, v)| {
            !v.trim().is_empty()
                && (k.eq_ignore_ascii_case("x-amz-signature")
                    || k.eq_ignore_ascii_case("signature")
                    || k.eq_ignore_ascii_case("x-amz-credential"))
        });
        if !has_signature {
            return Err(bad_request(
                "invalid_url",
                "direct S3 mount url must be a pre-signed URL carrying a signature query parameter",
            ));
        }
        return Ok(parsed);
    }

    Err(bad_request(
        "invalid_url",
        format!(
            "host '{host}' is not allowed for remote .hmem mounts; use https://{api_host}/v1/memory/banks/{{id}}/download"
        ),
    ))
}

struct TempHmemFile {
    path: PathBuf,
}

impl TempHmemFile {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempHmemFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn verify_local_file_sha256(
    path: &Path,
    expected_sha256: &str,
) -> Result<(), (StatusCode, Json<Value>)> {
    let mut file = std::fs::File::open(path).map_err(|e| {
        bad_request(
            "invalid_path",
            format!("cannot read .hmem file '{}': {e}", path.display()),
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            bad_request(
                "invalid_path",
                format!("failed reading .hmem file '{}': {e}", path.display()),
            )
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    if !crate::tenant::constant_time_eq(actual.as_bytes(), expected_sha256.as_bytes()) {
        return Err(bad_request(
            "sha256_mismatch",
            format!(
                ".hmem SHA-256 verification failed: expected '{expected_sha256}', got '{actual}'"
            ),
        ));
    }
    Ok(())
}

async fn download_and_verify_hmem(
    url: &url::Url,
    expected_sha256: &str,
    bearer_auth: Option<&str>,
) -> Result<TempHmemFile, (StatusCode, Json<Value>)> {
    let api_host = memory_bank_api_host();
    let api_host_redir = api_host.clone();
    let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 3 {
            return attempt.error("too many redirects while downloading .hmem bank");
        }
        let next = attempt.url();
        if next.scheme() != "https" {
            return attempt.error("refusing non-HTTPS redirect for .hmem bank download");
        }
        match next.host_str() {
            Some(domain)
                if domain.parse::<std::net::IpAddr>().is_err()
                    && !domain.starts_with('[')
                    && (domain.eq_ignore_ascii_case(&api_host_redir)
                        || is_allowed_s3_host(domain)) =>
            {
                attempt.follow()
            }
            _ => attempt.error("refusing redirect to disallowed host for .hmem bank download"),
        }
    });

    let client = reqwest::Client::builder()
        .redirect(redirect_policy)
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": format!("failed to construct HTTP client: {e}"),
                        "type": "server_error"
                    }
                })),
            )
        })?;

    let mut req_builder = client.get(url.as_str());
    if let (Some(auth), Some(host)) = (bearer_auth, url.host_str()) {
        if host.eq_ignore_ascii_case(&api_host) {
            req_builder = req_builder.header(reqwest::header::AUTHORIZATION, auth);
        }
    }

    let mut resp = req_builder.send().await.map_err(|e| {
        bad_request(
            "download_failed",
            format!("failed downloading .hmem from validated URL: {e}"),
        )
    })?;
    if !resp.status().is_success() {
        return Err(bad_request(
            "download_failed",
            format!(
                "remote .hmem download returned HTTP {}",
                resp.status().as_u16()
            ),
        ));
    }

    let max_bytes = MAX_HMEM_PAYLOAD_BYTES.saturating_add(1024);
    if let Some(len) = resp.content_length() {
        if len as usize > max_bytes {
            return Err(bad_request(
                "payload_too_large",
                format!("remote .hmem size {len} exceeds maximum allowed {max_bytes} bytes"),
            ));
        }
    }

    let temp_path = std::env::temp_dir().join(format!(
        "hanzo_hmem_download_{}_{}.hmem",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    let guard = TempHmemFile {
        path: temp_path.clone(),
    };
    let mut out = tokio::fs::File::create(&temp_path).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": format!("failed creating temporary .hmem staging file: {e}"),
                    "type": "server_error"
                }
            })),
        )
    })?;

    use tokio::io::AsyncWriteExt;
    let mut hasher = Sha256::new();
    let mut total: usize = 0;
    while let Some(chunk) = resp.chunk().await.map_err(|e| {
        bad_request(
            "download_failed",
            format!("stream error downloading .hmem: {e}"),
        )
    })? {
        total = total.saturating_add(chunk.len());
        if total > max_bytes {
            return Err(bad_request(
                "payload_too_large",
                format!("remote .hmem stream exceeded maximum allowed {max_bytes} bytes"),
            ));
        }
        hasher.update(&chunk);
        out.write_all(&chunk).await.map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": format!("failed writing temporary .hmem staging file: {e}"),
                        "type": "server_error"
                    }
                })),
            )
        })?;
    }
    out.flush().await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": format!("failed flushing temporary .hmem staging file: {e}"),
                    "type": "server_error"
                }
            })),
        )
    })?;
    drop(out);

    let actual_sha256 = hex::encode(hasher.finalize());
    if !crate::tenant::constant_time_eq(actual_sha256.as_bytes(), expected_sha256.as_bytes()) {
        return Err(bad_request(
            "sha256_mismatch",
            format!(
                "downloaded .hmem SHA-256 verification failed: expected '{expected_sha256}', got '{actual_sha256}'"
            ),
        ));
    }

    Ok(guard)
}

/// Strictly validate a per-request `.hmem` bank identifier (`bank_id` or `<namespace>/<bank_id>`).
pub(crate) fn is_valid_memory_bank_ref(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 192
        && !raw.contains("..")
        && !raw.starts_with('/')
        && !raw.ends_with('/')
        && !raw.contains("//")
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'/' | b':'))
}

/// Extract and validate per-request `memory_banks` from `ChatCompletionRequest.memory_banks`
/// and/or the `X-Hanzo-Memory-Banks` comma-separated header.
///
/// Returns:
/// - `Ok(None)` when neither body nor header requested explicit bank scoping.
/// - `Ok(Some(vec))` (deduplicated, preserving order; empty `vec` means explicit opt-out to base).
/// - `Err(400)` if any supplied bank ID is blank or fails syntax validation.
pub(crate) fn parse_requested_memory_banks(
    body_banks: Option<&[String]>,
    headers: &HeaderMap,
) -> Result<Option<Vec<String>>, (StatusCode, Json<Value>)> {
    let header_raw = match headers.get(MEMORY_BANKS_HEADER) {
        Some(val) => {
            let s = val.to_str().map_err(|_| {
                bad_request(
                    "invalid_memory_banks",
                    "X-Hanzo-Memory-Banks header must be valid UTF-8",
                )
            })?;
            Some(s)
        }
        None => None,
    };

    if body_banks.is_none() && header_raw.is_none() {
        return Ok(None);
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();

    if let Some(list) = body_banks {
        for raw in list {
            let trimmed = raw.trim();
            if !is_valid_memory_bank_ref(trimmed) {
                return Err(bad_request(
                    "invalid_memory_banks",
                    format!("invalid memory_banks entry '{raw}'"),
                ));
            }
            if seen.insert(trimmed.to_string()) {
                out.push(trimmed.to_string());
            }
        }
    }

    if let Some(raw_hdr) = header_raw {
        let trimmed_hdr = raw_hdr.trim();
        if !trimmed_hdr.is_empty() {
            for part in trimmed_hdr.split(',') {
                let trimmed = part.trim();
                if !is_valid_memory_bank_ref(trimmed) {
                    return Err(bad_request(
                        "invalid_memory_banks",
                        format!("invalid X-Hanzo-Memory-Banks entry '{part}'"),
                    ));
                }
                if seen.insert(trimmed.to_string()) {
                    out.push(trimmed.to_string());
                }
            }
        }
    }

    Ok(Some(out))
}

pub(crate) fn map_resolve_error(err: MemoryBankResolveError) -> (StatusCode, Json<Value>) {
    match err {
        MemoryBankResolveError::NotFound(id) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("requested memory bank '{id}' is not mounted"),
                    "type": "not_found",
                    "code": "memory_bank_not_found"
                }
            })),
        ),
        MemoryBankResolveError::Ambiguous(id) => bad_request(
            "memory_bank_ambiguous",
            format!(
                "requested memory bank '{id}' matches multiple authorized namespaces; specify '<namespace>/{id}'"
            ),
        ),
        MemoryBankResolveError::Unsupported(msg) => {
            bad_request("memory_banks_unsupported", msg)
        }
        MemoryBankResolveError::Internal(msg) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "server_error"
                }
            })),
        ),
    }
}

/// Fail-closed validation of per-request `memory_banks` against the live model's mounted MVCC
/// overlay and the caller's tenant-authorized namespaces (`x-org-id` / `x-project-id`).
pub(crate) fn resolve_chat_memory_banks(
    state: &SharedState,
    model_id: Option<&str>,
    headers: &HeaderMap,
    requested_banks: Option<&[String]>,
) -> Result<Option<ResolvedRequestMemoryBanks>, (StatusCode, Json<Value>)> {
    let Some(requested) = requested_banks else {
        return Ok(None);
    };
    let caller_org = crate::tenant::org(headers);
    let caller_project = crate::tenant::authorized_project(headers);
    let authorized_namespaces = crate::tenant::memory_namespaces_for_project(
        caller_org.as_deref(),
        caller_project.as_deref(),
    );
    state
        .resolve_request_memory_banks(model_id, &authorized_namespaces, requested)
        .map(Some)
        .map_err(map_resolve_error)
}

/// Attach `X-Hanzo-Memory-Overlay-Rev` response header when a request was served against an active
/// or explicitly metered `.hmem` overlay revision.
pub(crate) fn attach_memory_overlay_header(headers: &mut HeaderMap, overlay_rev: Option<u32>) {
    if let Some(rev) = overlay_rev {
        if let Ok(val) = HeaderValue::from_str(&rev.to_string()) {
            headers.insert(HeaderName::from_static(MEMORY_OVERLAY_REV_HEADER), val);
        }
    }
}

/// GET `/v1/memory/banks` — inspect active `.hmem` banks, MVCC `overlay_rev`, row counts, and
/// `base_model_sha256` / PLE compatibility info.
pub async fn list_memory_banks(
    State(state): ExtractedState,
    Query(query): Query<ListMemoryBanksQuery>,
) -> Result<Json<MemoryBanksStatus>, (StatusCode, Json<Value>)> {
    let mut status = match state.list_memory_banks(query.model.as_deref()) {
        Ok(status) => status,
        Err(msg) => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(json!({
                    "error": {
                        "message": msg,
                        "type": "not_found"
                    }
                })),
            ))
        }
    };
    if let Ok(identity) = state.learning_identity(query.model.as_deref()).await {
        if let Some(live_sha) = identity.base_model_sha256 {
            for bank in &mut status.banks {
                bank.base_model_sha256_compatible = Some(
                    bank.base_model_sha256
                        .as_deref()
                        .is_none_or(|b| b.eq_ignore_ascii_case(&live_sha)),
                );
            }
            status.base_model_sha256 = Some(live_sha);
        }
    }
    Ok(Json(status))
}

/// POST `/v1/memory/banks/mount` — atomically mount or hot-swap a validated `.hmem` bank live
/// from either a local `.hmem` `path` or a validated `https://api.hanzo.ai/v1/memory/banks/{id}/download`
/// (or signed S3) `url` after SHA-256 verification.
pub async fn mount_memory_bank(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<MountMemoryBankRequest>,
) -> Result<Json<MemoryBankMutationResponse>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;

    let expected_sha256 = req
        .expected_sha256
        .as_deref()
        .map(validate_sha256_hex)
        .transpose()?;

    let mut _staged_temp: Option<TempHmemFile> = None;
    let mount_path: PathBuf = match (req.path.as_deref(), req.url.as_deref()) {
        (Some(raw_path), None) => {
            let canon = validate_mount_path(raw_path)?;
            if let Some(ref want_sha) = expected_sha256 {
                verify_local_file_sha256(&canon, want_sha)?;
            }
            canon
        }
        (None, Some(raw_url)) => {
            let want_sha = expected_sha256.as_deref().ok_or_else(|| {
                bad_request(
                    "missing_expected_sha256",
                    "expected_sha256 (64-hex SHA-256 digest) is required when mounting via url",
                )
            })?;
            let validated_url = validate_mount_url(raw_url)?;
            let auth = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
            let staged = download_and_verify_hmem(&validated_url, want_sha, auth).await?;
            let p = staged.path().to_path_buf();
            _staged_temp = Some(staged);
            p
        }
        (Some(_), Some(_)) => {
            return Err(bad_request(
                "invalid_mount_source",
                "provide either 'path' or 'url', not both",
            ));
        }
        (None, None) => {
            return Err(bad_request(
                "invalid_mount_source",
                "must provide either local 'path' or validated 'url'",
            ));
        }
    };

    let live_base_sha = state
        .learning_identity(req.model.as_deref())
        .await
        .ok()
        .and_then(|id| id.base_model_sha256);

    match state.mount_memory_bank_checked(
        req.model.as_deref(),
        &mount_path,
        live_base_sha.as_deref(),
    ) {
        Ok(resp) => Ok(Json(resp)),
        Err(msg) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error"
                }
            })),
        )),
    }
}

/// POST `/v1/memory/banks/unmount` — unmount a `.hmem` bank by `bank_id` (and optional `namespace`).
pub async fn unmount_memory_bank(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<UnmountMemoryBankRequest>,
) -> Result<Json<MemoryBankMutationResponse>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    if req.bank_id.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "bank_id must be non-empty",
                    "type": "invalid_request_error"
                }
            })),
        ));
    }
    match state.unmount_memory_bank(
        req.model.as_deref(),
        req.bank_id.trim(),
        req.namespace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        Ok(resp) => Ok(Json(resp)),
        Err(msg) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error"
                }
            })),
        )),
    }
}

/// POST `/v1/memory/banks/rollback` — roll back mounted `.hmem` banks to a retained MVCC revision.
pub async fn rollback_memory_banks(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<RollbackMemoryBanksRequest>,
) -> Result<Json<MemoryBankMutationResponse>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    match state.rollback_memory_banks(req.model.as_deref(), req.target_rev) {
        Ok(resp) => Ok(Json(resp)),
        Err(msg) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error"
                }
            })),
        )),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use axum::http::{header::AUTHORIZATION, HeaderValue};
    use hanzo_engine::memory::{
        LiveMemoryOverlayHandle, MemoryBank, MoDEGate, RowQuant, SparseMemoryOverlay,
    };

    pub(crate) static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[tokio::test]
    async fn memory_admin_auth_is_fail_closed_and_validates_iam_jwt() {
        let _g = ENV_LOCK.lock().unwrap();
        let iam = crate::iam::test_support::TestIamGuard::install();

        let empty = HeaderMap::new();
        let err_missing = authorize_memory_admin(&empty)
            .await
            .expect_err("missing bearer must 401");
        assert_eq!(err_missing.0, StatusCode::UNAUTHORIZED);

        let mut wrong = HeaderMap::new();
        wrong.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer static-mem-token"),
        );
        let err_wrong = authorize_memory_admin(&wrong)
            .await
            .expect_err("static bearer must 401");
        assert_eq!(err_wrong.0, StatusCode::UNAUTHORIZED);

        let exp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 3600;
        let non_admin_jwt = iam.sign(&json!({
            "iss": crate::iam::test_support::TEST_ISSUER,
            "sub": "acme/alice",
            "owner": "acme",
            "orgs": [{"org": "acme", "role": "admin"}],
            "exp": exp,
        }));
        let mut non_admin = HeaderMap::new();
        non_admin.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {non_admin_jwt}")).unwrap(),
        );
        let err_forbid = authorize_memory_admin(&non_admin)
            .await
            .expect_err("non-superadmin IAM JWT must 403");
        assert_eq!(err_forbid.0, StatusCode::FORBIDDEN);

        let mut ok = HeaderMap::new();
        ok.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {}", iam.superadmin_jwt())).unwrap(),
        );
        assert!(authorize_memory_admin(&ok).await.is_ok());

        let mut app_ok = HeaderMap::new();
        app_ok.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {}", iam.service_jwt("admin/hanzo-cloud")))
                .unwrap(),
        );
        assert!(authorize_memory_admin(&app_ok).await.is_ok());
    }

    #[test]
    fn live_handle_mount_hotswap_unmount_rollback_and_dir_guard() {
        let _g = ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("hanzo_hmem_live_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let allowed = dir.join("banks");
        let outside = dir.join("outside");
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let fp = "deadbeef01234567".to_string();
        let handle =
            LiveMemoryOverlayHandle::new(Arc::new(SparseMemoryOverlay::new()), 4, fp.clone());

        let make_bank = |version: u32, val: f32, ple_fp: &str| {
            let mut b = MemoryBank::new(
                "hanzo-engine",
                "public",
                4,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            b.version = version;
            b.provenance.source_repo = "hanzoai/engine".into();
            b.provenance.git_commit = format!("commit-v{version}");
            b.provenance.ple_hash_fingerprint = Some(ple_fp.to_string());
            b.insert_row(10, &[val, val, val, val]).unwrap();
            b
        };

        let p_v1 = allowed.join("hanzo-engine-v1.hmem");
        let p_v2 = allowed.join("hanzo-engine-v2.hmem");
        let p_bad_fp = allowed.join("bad-fp.hmem");
        let p_outside = outside.join("escape.hmem");
        let p_wrong_ext = allowed.join("not_a_bank.json");

        make_bank(1, 0.25, &fp).save_hmem(&p_v1).unwrap();
        make_bank(2, 0.50, &fp).save_hmem(&p_v2).unwrap();
        make_bank(1, 0.25, "ffffffffffffffff")
            .save_hmem(&p_bad_fp)
            .unwrap();
        make_bank(1, 0.25, &fp).save_hmem(&p_outside).unwrap();
        std::fs::write(&p_wrong_ext, b"{}").unwrap();

        // Enforce directory containment guard + extension check
        std::env::set_var("HANZO_MEMORY_BANK_DIR", &allowed);
        assert_eq!(
            validate_mount_path(p_wrong_ext.to_str().unwrap())
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_mount_path(p_outside.to_str().unwrap())
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );
        let canon_v1 = validate_mount_path(p_v1.to_str().unwrap()).unwrap();
        let canon_v2 = validate_mount_path(p_v2.to_str().unwrap()).unwrap();
        std::env::remove_var("HANZO_MEMORY_BANK_DIR");

        // Incompatible PLE hash fingerprint must be rejected before mutating overlay
        assert!(handle.mount_hmem_path("zen7", &p_bad_fp).is_err());
        assert_eq!(handle.status("zen7").unwrap().mvcc_rev, 0);

        // Mount v1 -> rev 1
        let m1 = handle.mount_hmem_path("zen7", &canon_v1).unwrap();
        assert_eq!(m1.mvcc_rev, 1);
        assert_eq!(m1.active_banks, 1);
        assert_eq!(m1.bank.as_ref().unwrap().version, 1);

        // Hot-swap same (namespace, bank_id) with v2 -> rev 2, still 1 active bank!
        let m2 = handle.mount_hmem_path("zen7", &canon_v2).unwrap();
        assert_eq!(m2.mvcc_rev, 2);
        assert_eq!(m2.active_banks, 1);
        let st2 = handle.status("zen7").unwrap();
        assert_eq!(st2.banks.len(), 1);
        assert_eq!(st2.banks[0].version, 2);
        assert_eq!(st2.banks[0].provenance.git_commit, "commit-v2");

        // Rollback to rev 1 restores v1 at monotone rev 3
        let rb1 = handle.rollback_to("zen7", 1).unwrap();
        assert_eq!(rb1.mvcc_rev, 3);
        assert_eq!(handle.status("zen7").unwrap().banks[0].version, 1);

        // Unmount clears to 0 active banks at rev 4
        let un = handle
            .unmount("zen7", "hanzo-engine", Some("public"))
            .unwrap();
        assert!(un.removed);
        assert_eq!(un.mvcc_rev, 4);
        assert_eq!(un.active_banks, 0);
        assert!(!handle.status("zen7").unwrap().active);

        // Cross-language check: if sync_repo_hmem.py emitted /tmp/test_align.hmem, verify wire parity
        let py_hmem = Path::new("/tmp/test_align.hmem");
        if py_hmem.exists() {
            let py_bank = MemoryBank::load_hmem(py_hmem).expect("Python .hmem must load in Rust");
            assert_eq!(py_bank.bank_id, "hanzo-align");
            assert!(!py_bank.symbol_index.is_empty());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_memory_banks_from_chat_request_body_and_header() {
        // 1. JSON body deserialization on ChatCompletionRequest
        let req: crate::openai::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "zen7",
            "messages": [{"role": "user", "content": "hi"}],
            "memory_banks": ["legal-v1", "finance-v2", "legal-v1"]
        }))
        .expect("ChatCompletionRequest with memory_banks must deserialize");
        assert_eq!(
            req.memory_banks.as_deref(),
            Some(
                &[
                    "legal-v1".to_string(),
                    "finance-v2".to_string(),
                    "legal-v1".to_string()
                ][..]
            )
        );

        let empty_headers = HeaderMap::new();
        let parsed_body = parse_requested_memory_banks(req.memory_banks.as_deref(), &empty_headers)
            .expect("valid body memory_banks");
        assert_eq!(
            parsed_body,
            Some(vec!["legal-v1".to_string(), "finance-v2".to_string()])
        );

        // 2. X-Hanzo-Memory-Banks header parsing (trimmed & deduplicated)
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            MEMORY_BANKS_HEADER,
            HeaderValue::from_static(" bank-a , org/acme/bank-b , bank-a "),
        );
        let parsed_hdr = parse_requested_memory_banks(None, &hdrs).expect("valid header");
        assert_eq!(
            parsed_hdr,
            Some(vec!["bank-a".to_string(), "org/acme/bank-b".to_string()])
        );

        // 3. Combined body + header merges without duplicates
        let merged = parse_requested_memory_banks(Some(&["bank-a".into(), "bank-c".into()]), &hdrs)
            .expect("merged body+header");
        assert_eq!(
            merged,
            Some(vec![
                "bank-a".to_string(),
                "bank-c".to_string(),
                "org/acme/bank-b".to_string()
            ])
        );

        // 4. Explicit empty body list opts out (Some(vec![])) while omitted returns None
        assert_eq!(
            parse_requested_memory_banks(None, &empty_headers).unwrap(),
            None
        );
        assert_eq!(
            parse_requested_memory_banks(Some(&[]), &empty_headers).unwrap(),
            Some(Vec::new())
        );

        // 5. Invalid/traversal bank IDs fail closed with 400
        let err_blank = parse_requested_memory_banks(Some(&["".into()]), &empty_headers)
            .expect_err("blank bank id must 400");
        assert_eq!(err_blank.0, StatusCode::BAD_REQUEST);

        let mut bad_hdr = HeaderMap::new();
        bad_hdr.insert(
            MEMORY_BANKS_HEADER,
            HeaderValue::from_static("valid-bank,../escape"),
        );
        let err_hdr =
            parse_requested_memory_banks(None, &bad_hdr).expect_err("traversal header must 400");
        assert_eq!(err_hdr.0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn mount_url_and_sha256_validation_is_ssrf_safe_and_fail_closed() {
        let _g = ENV_LOCK.lock().unwrap();
        // Valid API download URL and signed S3 URL
        assert!(validate_mount_url(
            "https://api.hanzo.ai/v1/memory/banks/bank_legal-v1.0/download"
        )
        .is_ok());
        assert!(
            validate_mount_url("https://s3.hanzo.ai/hmem/legal.hmem?X-Amz-Signature=deadbeef")
                .is_ok()
        );

        // Disallowed schemes, hosts, paths, IP literals, and unsigned S3 URLs fail closed
        for bad in [
            "http://api.hanzo.ai/v1/memory/banks/bank-1/download",
            "file:///etc/passwd",
            "https://127.0.0.1/v1/memory/banks/bank-1/download",
            "https://169.254.169.254/latest/meta-data",
            "https://evil.example.com/v1/memory/banks/bank-1/download",
            "https://api.hanzo.ai/v1/memory/banks/../admin/download",
            "https://api.hanzo.ai/v1/other/path",
            "https://s3.hanzo.ai/hmem/unsigned.hmem",
            "https://user:pass@api.hanzo.ai/v1/memory/banks/bank-1/download",
        ] {
            assert_eq!(
                validate_mount_url(bad)
                    .expect_err(&format!("must reject {bad}"))
                    .0,
                StatusCode::BAD_REQUEST
            );
        }

        // SHA-256 verification on local .hmem file passes on match and rejects tamper
        let dir =
            std::env::temp_dir().join(format!("hanzo_hmem_sha_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("verified.hmem");
        let payload = b"HMEM-test-bytes";
        std::fs::write(&file, payload).unwrap();
        let good_sha = hex::encode(Sha256::digest(payload));
        assert!(verify_local_file_sha256(&file, &good_sha).is_ok());
        let bad_sha = "0".repeat(64);
        assert_eq!(
            verify_local_file_sha256(&file, &bad_sha).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_sha256_hex("not-hex").unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_bank_fails_closed_and_concurrent_tenant_scopes_never_leak() {
        let overlay = Arc::new(SparseMemoryOverlay::new());

        let mut b_a = MemoryBank::new(
            "bank-alpha",
            "public",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_a.provenance.base_model_sha256 = Some("a".repeat(64));
        b_a.insert_row(3, &[1.0, 0.0, 0.0, 0.0]).unwrap();

        let mut b_b = MemoryBank::new(
            "bank-beta",
            "public",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_b.provenance.base_model_sha256 = Some("a".repeat(64));
        b_b.insert_row(3, &[0.0, 5.0, 0.0, 0.0]).unwrap();

        let mut b_priv = MemoryBank::new(
            "tenant-a-private",
            "org/tenant-a",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_priv.insert_row(3, &[0.0, 0.0, 9.0, 0.0]).unwrap();

        overlay.mount(b_a).unwrap();
        overlay.mount(b_b).unwrap();
        let rev = overlay.mount(b_priv).unwrap();
        let handle = LiveMemoryOverlayHandle::new(overlay, 4, "fp-multi".into());

        // Unknown bank ID -> HTTP 404 fail-closed
        let scope_pub = hanzo_engine::memory::RequestMemoryScope::public_only();
        let missing_err = handle
            .resolve_request_banks(&scope_pub, &["does-not-exist".into()])
            .unwrap_err();
        assert_eq!(map_resolve_error(missing_err).0, StatusCode::NOT_FOUND);

        // Tenant B trying to mount Tenant A's private bank by ID -> HTTP 404 fail-closed
        let ns_a = hanzo_engine::memory::RequestMemoryScope::namespaces(["public", "org/tenant-a"]);
        let ns_b = hanzo_engine::memory::RequestMemoryScope::namespaces(["public", "org/tenant-b"]);
        let cross_err = handle
            .resolve_request_banks(&ns_b, &["tenant-a-private".into()])
            .unwrap_err();
        assert_eq!(map_resolve_error(cross_err).0, StatusCode::NOT_FOUND);

        // Two concurrent tenants resolving disjoint banks on the same overlay handle
        let resolved_a = handle
            .resolve_request_banks(&ns_a, &["bank-alpha".into(), "tenant-a-private".into()])
            .unwrap();
        let resolved_b = handle
            .resolve_request_banks(&ns_b, &["bank-beta".into()])
            .unwrap();
        assert_eq!(resolved_a.overlay_rev, rev);
        assert_eq!(resolved_b.overlay_rev, rev);

        let scope_a = ns_a.with_bank_ids(resolved_a.scoped_bank_keys);
        let scope_b = ns_b.with_bank_ids(resolved_b.scoped_bank_keys);
        let snap = handle.overlay.snapshot().unwrap();

        let sel = hanzo_engine::memory::OverlaySelection::from_batch(
            &handle.overlay,
            2,
            1,
            Some(4),
            None,
            &[Some(Arc::clone(&snap)), Some(Arc::clone(&snap))],
            &[scope_a, scope_b],
        )
        .unwrap()
        .expect("mixed batch selection");
        let out = sel
            .snapshot
            .eval_row_deltas_selected(&sel, &[3u32, 3u32], 1, 4, 2, 1, &hanzo_ml::Device::Cpu)
            .unwrap()
            .expect("row deltas")
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(&out[0..4], &[1.0, 0.0, 9.0, 0.0]);
        assert_eq!(&out[4..8], &[0.0, 5.0, 0.0, 0.0]);
    }

    #[test]
    fn metered_chat_response_emits_exact_x_hanzo_memory_usage_and_overlay_rev_header() {
        let framing = crate::shape::Framing {
            model: Some("zen7".to_string()),
            include_usage: true,
            single_call: false,
            structured: false,
            structured_schema: None,
            memory_metering: Some(crate::shape::MemoryMeteringContext {
                banks: vec!["bank-alpha".to_string(), "bank-beta".to_string()],
                overlay_rev: 7,
            }),
            served: None,
        };
        let usage = hanzo_engine::Usage {
            prompt_tokens: 128,
            completion_tokens: 42,
            total_tokens: 170,
            memory_overlay_rev: Some(7),
            memory_active_banks: vec!["bank-alpha".to_string(), "bank-beta".to_string()],
            ..hanzo_engine::Usage::default()
        };
        let completion = hanzo_engine::ChatCompletionResponse {
            id: "chatcmpl-metered-001".to_string(),
            choices: vec![hanzo_engine::Choice {
                finish_reason: "stop".to_string(),
                index: 0,
                message: hanzo_engine::ResponseMessage {
                    content: Some("ok".to_string()),
                    role: "assistant".to_string(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 1_700_000_000,
            model: "zen7".to_string(),
            system_fingerprint: "fp-metered".to_string(),
            object: "chat.completion".to_string(),
            usage: usage.clone(),
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        };

        // 1. Non-streaming JSON body carries exact x_hanzo_memory_usage schema
        let body = crate::shape::body_with_framing(&completion, &completion.usage, &framing);
        assert_eq!(
            body["x_hanzo_memory_usage"],
            json!({
                "banks": ["bank-alpha", "bank-beta"],
                "overlay_rev": 7,
                "prompt_tokens": 128,
                "completion_tokens": 42,
                "request_id": "chatcmpl-metered-001"
            })
        );

        // 2. Streaming final usage chunk carries identical x_hanzo_memory_usage
        let chunk = hanzo_engine::ChatCompletionChunkResponse {
            id: "chatcmpl-metered-001".to_string(),
            choices: vec![hanzo_engine::ChunkChoice {
                finish_reason: Some("stop".to_string()),
                index: 0,
                delta: hanzo_engine::Delta {
                    content: None,
                    role: "assistant".to_string(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 1_700_000_000,
            model: "zen7".to_string(),
            system_fingerprint: "fp-metered".to_string(),
            object: "chat.completion.chunk".to_string(),
            usage: Some(usage),
            session_id: None,
        };
        let (_frame, tail) = crate::shape::chunk(&chunk, chunk.usage.as_ref(), &framing);
        let tail = tail.expect("include_usage emits final usage chunk");
        assert_eq!(
            tail["x_hanzo_memory_usage"],
            json!({
                "banks": ["bank-alpha", "bank-beta"],
                "overlay_rev": 7,
                "prompt_tokens": 128,
                "completion_tokens": 42,
                "request_id": "chatcmpl-metered-001"
            })
        );

        // 3. HTTP response helper attaches X-Hanzo-Memory-Overlay-Rev header
        let http_resp = crate::chat_completion::ChatCompletionResponder::Json(completion)
            .into_framed_response(&framing);
        assert_eq!(
            http_resp
                .headers()
                .get(MEMORY_OVERLAY_REV_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("7")
        );
    }
}
