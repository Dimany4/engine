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

use std::path::{Path, PathBuf};

use axum::{
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    Json,
};
use hanzo_engine::memory::{MemoryBankMutationResponse, MemoryBanksStatus};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::types::ExtractedState;

#[derive(Debug, Deserialize, Default)]
pub struct ListMemoryBanksQuery {
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct MountMemoryBankRequest {
    pub path: String,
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

/// GET `/v1/memory/banks` — inspect active `.hmem` banks, MVCC revision, and PLE compatibility info.
pub async fn list_memory_banks(
    State(state): ExtractedState,
    Query(query): Query<ListMemoryBanksQuery>,
) -> Result<Json<MemoryBanksStatus>, (StatusCode, Json<Value>)> {
    match state.list_memory_banks(query.model.as_deref()) {
        Ok(status) => Ok(Json(status)),
        Err(msg) => Err((
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "not_found"
                }
            })),
        )),
    }
}

/// POST `/v1/memory/banks/mount` — atomically mount or hot-swap a validated `.hmem` bank live.
pub async fn mount_memory_bank(
    State(state): ExtractedState,
    headers: HeaderMap,
    Json(req): Json<MountMemoryBankRequest>,
) -> Result<Json<MemoryBankMutationResponse>, (StatusCode, Json<Value>)> {
    authorize_memory_admin(&headers).await?;
    let canon = validate_mount_path(&req.path)?;
    match state.mount_memory_bank(req.model.as_deref(), &canon) {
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
}
