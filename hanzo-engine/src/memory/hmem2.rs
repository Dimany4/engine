// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hierarchical Memory (HMEM) Scoped Persistent Memory Store (HIP-1476 / HIP-1488).
//!
//! Provides the native four-scope, tenant-isolated, provenance-tracked persistent memory and
//! verified semantic skill substrate for Hanzo Engine:
//!
//! - **Default-off & local-private by default**: gated behind `ENGINE_CONTINUOUS_LEARNING` /
//!   `HANZO_CONTINUOUS_LEARNING` (default `false`) AND explicit tenant consent (`consent_granted`).
//! - **Strict four-scope hierarchy**: `project` > `user` > `organization` > `semantic`, with
//!   fail-closed tenant isolation across `(org_id, user_id, project_id)` so private project/user
//!   memories never leak across tenant or project boundaries.
//! - **Provenance & verification evidence**: every record carries `content_sha256`, provenance,
//!   confidence, TTL (`expires_at_ms`), API/schema fingerprints, and dependencies. Level 3
//!   [`SemanticSkill`]s require a cryptographically verified 64-hex SHA-256 [`VerificationEvidence`]
//!   with `exit_code == 0`.
//! - **Lifecycle, inspection, deletion & atomic rollback**: deterministic versioned snapshots form
//!   a tamper-evident hash chain (`version`, `parent_version`, `parent_sha256`, `content_sha256`)
//!   supporting atomic rollback, full inspection, deletion, human-confirmed reset, and an
//!   append-only immutable audit log.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use super::kai_governance::{
    ActorPrincipal, IdleComputeBudget, ImmutableSafetyBoundary, InvalidationReason,
};
use super::{BankProvenance, MemoryBank, MoDEGate, RowQuant};

/// Primary engine env var enabling continuous learning (default `false`).
pub const ENGINE_CONTINUOUS_LEARNING_ENV: &str = "ENGINE_CONTINUOUS_LEARNING";
/// Legacy/ecosystem env var enabling continuous learning (default `false`).
pub const HANZO_CONTINUOUS_LEARNING_ENV: &str = "HANZO_CONTINUOUS_LEARNING";
/// Primary env var indicating explicit local consent (default `false`).
pub const ENGINE_LEARNING_CONSENT_ENV: &str = "ENGINE_LEARNING_CONSENT";
/// Legacy/ecosystem env var indicating explicit local consent (default `false`).
pub const HANZO_LEARNING_CONSENT_ENV: &str = "HANZO_LEARNING_CONSENT";

/// Current time in milliseconds since UNIX epoch.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Format a millisecond UNIX timestamp as RFC 3339 UTC string.
pub fn format_utc_ms(ms: u64) -> String {
    let secs = (ms / 1000) as i64;
    let nanos = ((ms % 1000) * 1_000_000) as u32;
    chrono::DateTime::<chrono::Utc>::from_timestamp(secs, nanos)
        .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
        .unwrap_or_else(|| "1970-01-01T00:00:00.000Z".to_string())
}

/// Lowercase 64-character hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    hex::encode(digest)
}

/// Constant-time equality for digests and cryptographic tags.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Validate that a string is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Recursively sort all JSON object keys alphabetically and emit compact UTF-8 JSON bytes
/// matching Python `json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
///
/// Necessary because the workspace enables `serde_json`'s `preserve_order` feature (`IndexMap`),
/// which otherwise serializes object keys in insertion order rather than sorted order.
pub fn canonical_json_bytes(value: &Value) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    write_canonical_json(value, &mut out);
    out
}

/// Deterministic canonical JSON string.
pub fn canonical_json_string(value: &Value) -> String {
    String::from_utf8(canonical_json_bytes(value)).expect("serde_json emits valid UTF-8")
}

/// Serialize any `Serialize` value to canonical sorted-key compact JSON bytes.
pub fn to_canonical_json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, HmemError> {
    let v = serde_json::to_value(value)
        .map_err(|e| HmemError::Serialization(format!("canonical json encode failed: {e}")))?;
    Ok(canonical_json_bytes(&v))
}

fn write_canonical_json(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Object(map) => {
            out.push(b'{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (idx, key) in keys.into_iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                let encoded_key = serde_json::to_string(key).expect("string serializes");
                out.extend_from_slice(encoded_key.as_bytes());
                out.push(b':');
                write_canonical_json(&map[key], out);
            }
            out.push(b'}');
        }
        Value::Array(arr) => {
            out.push(b'[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_canonical_json(item, out);
            }
            out.push(b']');
        }
        other => {
            let encoded = serde_json::to_string(other).expect("scalar json serializes");
            out.extend_from_slice(encoded.as_bytes());
        }
    }
}

/// Errors produced by Hierarchical Memory (HMEM), Kai governance, and `.hmempkg` checkpoint operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum HmemError {
    #[error("continuous learning is disabled or lacks explicit user consent: {0}")]
    ConsentRequired(String),
    #[error("tenant isolation violation: {0}")]
    TenantIsolation(String),
    #[error("immutable safety boundary violation: {0}")]
    ImmutableSafetyBoundaryViolation(String),
    #[error("verification proof error: {0}")]
    ProofVerification(String),
    #[error("invalid policy or phase prerequisite: {0}")]
    InvalidPolicy(String),
    #[error("record not found: {0}")]
    NotFound(String),
    #[error("rollback error: {0}")]
    Rollback(String),
    #[error("checkpoint key error: {0}")]
    CheckpointKey(String),
    #[error("checkpoint tamper or integrity error: {0}")]
    CheckpointTamper(String),
    #[error("checkpoint tenant mismatch: {0}")]
    CheckpointTenantMismatch(String),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("storage IO error: {0}")]
    Io(String),
}

/// The four closed Hierarchical Memory (HMEM) scopes (HIP-1476 §2.1).
///
/// Retrieval precedence strictly resolves most-specific to least-specific:
/// `Project` > `User` > `Organization` > `Semantic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HmemScope {
    Project,
    User,
    Organization,
    Semantic,
}

impl HmemScope {
    pub const ALL: [HmemScope; 4] = [
        HmemScope::Project,
        HmemScope::User,
        HmemScope::Organization,
        HmemScope::Semantic,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::User => "user",
            Self::Organization => "organization",
            Self::Semantic => "semantic",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "project" => Some(Self::Project),
            "user" => Some(Self::User),
            "organization" | "org" => Some(Self::Organization),
            "semantic" => Some(Self::Semantic),
            _ => None,
        }
    }

    /// Retrieval specificity rank (higher wins conflict resolution across scopes).
    pub fn precedence_rank(&self) -> u8 {
        match self {
            Self::Project => 4,
            Self::User => 3,
            Self::Organization => 2,
            Self::Semantic => 1,
        }
    }

    /// Retrieval scoring weight matching `hanzo-learn` / Kai governance.
    pub fn retrieval_weight(&self) -> f64 {
        match self {
            Self::Project => 1.25,
            Self::User => 1.10,
            Self::Organization => 1.00,
            Self::Semantic => 0.95,
        }
    }
}

/// Lifecycle state of a stored HMEM record or Semantic Skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HmemStatus {
    Active,
    Quarantined,
    Expired,
    Invalidated,
    Deleted,
}

impl HmemStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Quarantined => "quarantined",
            Self::Expired => "expired",
            Self::Invalidated => "invalidated",
            Self::Deleted => "deleted",
        }
    }
}

/// Fail-closed composite tenant identity enforced on every read, write, inspect, delete,
/// rollback, and `.hmempkg` checkpoint operation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TenantIdentity {
    pub org_id: String,
    pub user_id: String,
    pub project_id: String,
}

impl TenantIdentity {
    pub fn new(
        org_id: impl Into<String>,
        user_id: impl Into<String>,
        project_id: impl Into<String>,
    ) -> Result<Self, HmemError> {
        let tenant = Self {
            org_id: org_id.into(),
            user_id: user_id.into(),
            project_id: project_id.into(),
        };
        tenant.validate()?;
        Ok(tenant)
    }

    pub fn validate(&self) -> Result<(), HmemError> {
        for (field, val) in [
            ("org_id", self.org_id.as_str()),
            ("user_id", self.user_id.as_str()),
            ("project_id", self.project_id.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(HmemError::TenantIsolation(format!(
                    "TenantIdentity.{field} must be non-empty (fail-closed)"
                )));
            }
            if val != val.trim()
                || val
                    .chars()
                    .any(|c| c == '\0' || c == '\n' || c == '\r' || c.is_control())
            {
                return Err(HmemError::TenantIsolation(format!(
                    "TenantIdentity.{field} contains invalid whitespace or control characters"
                )));
            }
        }
        Ok(())
    }

    pub fn tenant_key(&self) -> String {
        format!("{}:{}:{}", self.org_id, self.user_id, self.project_id)
    }

    /// Canonical SHA-256 digest of the tenant triple (byte-identical to `hanzo-learn` `TenantContext.digest()`).
    pub fn digest(&self) -> String {
        let v = serde_json::json!({
            "org_id": self.org_id,
            "project_id": self.project_id,
            "user_id": self.user_id,
        });
        sha256_hex(&canonical_json_bytes(&v))
    }

    /// Strict scope visibility predicate: determines whether `self` (caller) is authorized to read
    /// a record owned by `(rec_org, rec_user, rec_project)` at `scope`.
    pub fn can_read(
        &self,
        scope: HmemScope,
        rec_org: &str,
        rec_user: &str,
        rec_project: &str,
    ) -> bool {
        if self.validate().is_err() {
            return false;
        }
        // Organization isolation is absolute across all four scopes.
        if !constant_time_eq(self.org_id.as_bytes(), rec_org.as_bytes()) {
            return false;
        }
        match scope {
            HmemScope::Project => {
                constant_time_eq(self.project_id.as_bytes(), rec_project.as_bytes())
            }
            HmemScope::User => constant_time_eq(self.user_id.as_bytes(), rec_user.as_bytes()),
            HmemScope::Organization | HmemScope::Semantic => true,
        }
    }

    /// Exact ownership check for mutations / deletion / conflict resolution.
    pub fn owns(&self, scope: HmemScope, rec_org: &str, rec_user: &str, rec_project: &str) -> bool {
        if !constant_time_eq(self.org_id.as_bytes(), rec_org.as_bytes()) {
            return false;
        }
        match scope {
            HmemScope::Project => {
                constant_time_eq(self.project_id.as_bytes(), rec_project.as_bytes())
            }
            HmemScope::User => constant_time_eq(self.user_id.as_bytes(), rec_user.as_bytes()),
            HmemScope::Organization | HmemScope::Semantic => true,
        }
    }
}

/// Approved verifier kinds for Semantic Skill promotion (HIP-1476 §1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierKind {
    KaiEval,
    RlvrTest,
    CompileCheck,
    DeterministicReplay,
    HumanVerified,
}

impl VerifierKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::KaiEval => "kai_eval",
            Self::RlvrTest => "rlvr_test",
            Self::CompileCheck => "compile_check",
            Self::DeterministicReplay => "deterministic_replay",
            Self::HumanVerified => "human_verified",
        }
    }
}

/// Cryptographically verifiable execution evidence required for Level 3 Semantic Skill admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationEvidence {
    pub command: String,
    pub artifact_digest: String,
    pub exit_code: i32,
    pub output_digest: String,
    pub verifier_id: String,
    #[serde(default = "default_verifier_kind")]
    pub verifier_kind: VerifierKind,
    pub verified_at: String,
    pub proof_hash: String,
}

fn default_verifier_kind() -> VerifierKind {
    VerifierKind::KaiEval
}

impl VerificationEvidence {
    /// Compute canonical `hmem-proof-v2:` SHA-256 digest matching `hanzo-learn` `ExecutionProof`.
    pub fn compute_hash(
        command: &str,
        artifact_digest: &str,
        exit_code: i32,
        output_digest: &str,
        verifier_id: &str,
        verified_at: &str,
    ) -> String {
        let payload = serde_json::json!({
            "artifact_digest": artifact_digest,
            "command": command,
            "exit_code": exit_code,
            "output_digest": output_digest,
            "verified_at": verified_at,
            "verifier_id": verifier_id,
        });
        let mut buf = Vec::from(&b"hmem-proof-v2:"[..]);
        buf.extend_from_slice(&canonical_json_bytes(&payload));
        sha256_hex(&buf)
    }

    /// Construct a fresh cryptographically bound verification proof.
    pub fn create(
        command: impl Into<String>,
        artifact_content: &[u8],
        exit_code: i32,
        output: &[u8],
        verifier_id: impl Into<String>,
        verifier_kind: VerifierKind,
        verified_at: Option<String>,
    ) -> Self {
        let command = command.into();
        let verifier_id = verifier_id.into();
        let verified_at = verified_at.unwrap_or_else(|| format_utc_ms(now_unix_ms()));
        let artifact_digest = sha256_hex(artifact_content);
        let output_digest = sha256_hex(output);
        let proof_hash = Self::compute_hash(
            &command,
            &artifact_digest,
            exit_code,
            &output_digest,
            &verifier_id,
            &verified_at,
        );
        Self {
            command,
            artifact_digest,
            exit_code,
            output_digest,
            verifier_id,
            verifier_kind,
            verified_at,
            proof_hash,
        }
    }

    /// Verify structural completeness and SHA-256 `proof_hash` authenticity.
    pub fn verify_hash(&self) -> bool {
        if self.command.trim().is_empty()
            || self.verifier_id.trim().is_empty()
            || self.verified_at.trim().is_empty()
            || !is_valid_sha256_hex(&self.proof_hash)
            || self.artifact_digest.trim().is_empty()
            || self.output_digest.trim().is_empty()
        {
            return false;
        }
        let expected = Self::compute_hash(
            &self.command,
            &self.artifact_digest,
            self.exit_code,
            &self.output_digest,
            &self.verifier_id,
            &self.verified_at,
        );
        constant_time_eq(expected.as_bytes(), self.proof_hash.as_bytes())
    }

    /// Fail-closed check: proof hash MUST be authentic AND `exit_code == 0`.
    pub fn assert_valid_success(&self) -> Result<(), HmemError> {
        if !self.verify_hash() {
            return Err(HmemError::ProofVerification(
                "VerificationEvidence failed cryptographic SHA-256 proof_hash verification"
                    .to_string(),
            ));
        }
        if self.exit_code != 0 {
            return Err(HmemError::ProofVerification(format!(
                "VerificationEvidence exit_code must be 0 for promotion (got {})",
                self.exit_code
            )));
        }
        Ok(())
    }
}

/// Source provenance attached to every HMEM record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemProvenance {
    pub source: String,
    pub recorded_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_rev: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_digest: Option<String>,
}

impl HmemProvenance {
    pub fn new(source: impl Into<String>, recorded_by: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            recorded_by: recorded_by.into(),
            git_rev: None,
            model_id: None,
            artifact_digest: None,
        }
    }
}

/// Feature-flagged, local-private-by-default continuous learning policy (HIP-1476 §2.3 & §6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousLearningConfig {
    /// Master feature flag (`ENGINE_CONTINUOUS_LEARNING` / `HANZO_CONTINUOUS_LEARNING`).
    /// Strictly `false` by default.
    #[serde(default)]
    pub enabled: bool,
    /// Local-private mode: memories remain strictly local to this host/tenant store unless
    /// explicitly exported via encrypted `.hmempkg`. Defaults to `true`.
    #[serde(default = "default_true")]
    pub local_private: bool,
    /// Explicit human user/owner opt-in consent. Strictly `false` by default.
    #[serde(default)]
    pub consent_granted: bool,
    /// Progressive release flags (HIP-1476 §6): all `false` by default.
    #[serde(default)]
    pub rsi_alpha: bool,
    #[serde(default)]
    pub rsi_beta: bool,
    #[serde(default)]
    pub rsi_1_0: bool,
    #[serde(default)]
    pub rsi_2_0: bool,
    /// Explicitly enabled scopes (empty by default until opted in).
    #[serde(default)]
    pub enabled_scopes: BTreeSet<HmemScope>,
    /// Authorized idle compute budget (always clamped against ImmutableSafetyBoundary).
    #[serde(default)]
    pub idle_compute_budget: IdleComputeBudget,
    /// Always `true`; attempting to set `false` is unconditionally rejected by the safety boundary.
    #[serde(default = "default_true")]
    pub immutable_safety_boundary: bool,
}

fn default_true() -> bool {
    true
}

impl Default for ContinuousLearningConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            local_private: true,
            consent_granted: false,
            rsi_alpha: false,
            rsi_beta: false,
            rsi_1_0: false,
            rsi_2_0: false,
            enabled_scopes: BTreeSet::new(),
            idle_compute_budget: IdleComputeBudget::default(),
            immutable_safety_boundary: true,
        }
    }
}

impl ContinuousLearningConfig {
    /// Resolve initial process-level config from environment variables.
    ///
    /// Strictly disabled (`enabled = false`, `consent_granted = false`, `local_private = true`)
    /// unless explicitly opted in via `ENGINE_CONTINUOUS_LEARNING=1` /
    /// `HANZO_CONTINUOUS_LEARNING=1` AND `ENGINE_LEARNING_CONSENT=1` / `HANZO_LEARNING_CONSENT=1`.
    pub fn from_env() -> Self {
        let enabled = crate::utils::engine_env_bool(
            ENGINE_CONTINUOUS_LEARNING_ENV,
            HANZO_CONTINUOUS_LEARNING_ENV,
            false,
        );
        let consent_granted = crate::utils::engine_env_bool(
            ENGINE_LEARNING_CONSENT_ENV,
            HANZO_LEARNING_CONSENT_ENV,
            false,
        );
        let mut cfg = Self {
            enabled,
            local_private: true,
            consent_granted,
            rsi_alpha: enabled && consent_granted,
            ..Self::default()
        };
        if enabled && consent_granted {
            cfg.enabled_scopes.insert(HmemScope::Project);
            cfg.enabled_scopes.insert(HmemScope::User);
        }
        cfg
    }

    /// Construct an explicitly consented local-private config (for opted-in users / tests).
    pub fn opted_in_local(scopes: impl IntoIterator<Item = HmemScope>) -> Self {
        Self {
            enabled: true,
            local_private: true,
            consent_granted: true,
            rsi_alpha: true,
            rsi_beta: true,
            rsi_1_0: false,
            rsi_2_0: false,
            enabled_scopes: scopes.into_iter().collect(),
            idle_compute_budget: IdleComputeBudget::default(),
            immutable_safety_boundary: true,
        }
    }

    /// Returns `true` iff continuous learning is enabled AND explicit consent has been granted.
    pub fn is_consented_and_enabled(&self) -> bool {
        self.enabled && self.consent_granted
    }

    /// Returns `true` iff continuous learning is active for `scope`.
    pub fn is_active_for_scope(&self, scope: HmemScope) -> bool {
        self.is_consented_and_enabled() && self.enabled_scopes.contains(&scope)
    }

    /// Validate monotonic release phase prerequisites (HIP-1476 §6).
    pub fn validate_phase_prerequisites(&self) -> Result<(), HmemError> {
        if !self.immutable_safety_boundary {
            return Err(HmemError::ImmutableSafetyBoundaryViolation(
                "immutable_safety_boundary cannot be disabled".to_string(),
            ));
        }
        if self.rsi_beta && !self.rsi_alpha {
            return Err(HmemError::InvalidPolicy(
                "rsi_beta requires rsi_alpha to be enabled".to_string(),
            ));
        }
        if self.rsi_1_0 && !self.rsi_beta {
            return Err(HmemError::InvalidPolicy(
                "rsi_1_0 requires rsi_beta to be enabled".to_string(),
            ));
        }
        if self.rsi_2_0 && !self.rsi_1_0 {
            return Err(HmemError::InvalidPolicy(
                "rsi_2_0 requires rsi_1_0 to be enabled".to_string(),
            ));
        }
        Ok(())
    }
}

/// Level 2 Persistent Hierarchical Memory (HMEM) Record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmemRecord {
    pub entry_id: String,
    pub scope: HmemScope,
    pub org_id: String,
    pub user_id: String,
    pub project_id: String,
    pub key: String,
    pub content: String,
    pub content_sha256: String,
    pub confidence: f64,
    pub status: HmemStatus,
    pub provenance: HmemProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<VerificationEvidence>,
    pub api_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_fingerprint: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    pub token_cost: usize,
    pub success_delta: f64,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidation_reason: Option<InvalidationReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflicting_evidence_hash: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl HmemRecord {
    /// Deterministic SHA-256 content hash covering the record's immutable identity and payload.
    pub fn compute_content_sha256(&self) -> String {
        let v = serde_json::json!({
            "api_version": self.api_version,
            "content": self.content,
            "dependencies": self.dependencies,
            "entry_id": self.entry_id,
            "key": self.key,
            "org_id": self.org_id,
            "project_id": self.project_id,
            "schema_fingerprint": self.schema_fingerprint,
            "scope": self.scope.as_str(),
            "user_id": self.user_id,
        });
        sha256_hex(&canonical_json_bytes(&v))
    }

    pub fn is_expired_at(&self, now_ms: u64) -> bool {
        self.expires_at_ms.is_some_and(|exp| exp <= now_ms)
    }
}

/// Level 3 Kai-Governed Semantic Skill Record (requires verified [`VerificationEvidence`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticSkill {
    pub skill_id: String,
    pub name: String,
    pub key: String,
    pub scope: HmemScope,
    pub org_id: String,
    pub user_id: String,
    pub project_id: String,
    pub instructions: String,
    pub content_sha256: String,
    pub confidence: f64,
    pub proof: VerificationEvidence,
    pub status: HmemStatus,
    pub api_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_fingerprint: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    pub token_cost: usize,
    pub success_delta: f64,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidation_reason: Option<InvalidationReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflicting_evidence_hash: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl SemanticSkill {
    /// Deterministic SHA-256 content hash covering the skill's identity, instructions, and proof hash.
    pub fn compute_content_sha256(&self) -> String {
        let v = serde_json::json!({
            "api_version": self.api_version,
            "dependencies": self.dependencies,
            "instructions": self.instructions,
            "key": self.key,
            "name": self.name,
            "org_id": self.org_id,
            "project_id": self.project_id,
            "proof_hash": self.proof.proof_hash,
            "schema_fingerprint": self.schema_fingerprint,
            "scope": self.scope.as_str(),
            "skill_id": self.skill_id,
            "user_id": self.user_id,
        });
        sha256_hex(&canonical_json_bytes(&v))
    }

    pub fn is_expired_at(&self, now_ms: u64) -> bool {
        self.expires_at_ms.is_some_and(|exp| exp <= now_ms)
    }
}

/// Tamper-evident versioned snapshot forming an immutable rollback hash chain per tenant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionSnapshot {
    pub version_id: String,
    pub version: u64,
    pub tenant: TenantIdentity,
    pub tenant_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_version_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_sha256: Option<String>,
    pub content_sha256: String,
    pub reason: String,
    pub actor: String,
    pub created_at_ms: u64,
    pub entry_count: usize,
    pub skill_count: usize,
    /// Full point-in-time snapshot of the tenant's owned records for atomic rollback.
    pub memories: Vec<HmemRecord>,
    /// Full point-in-time snapshot of the tenant's owned skills for atomic rollback.
    pub skills: Vec<SemanticSkill>,
}

/// Append-only audit trail entry (never truncated or mutated by learning workers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub org_id: String,
    pub actor: String,
    pub action: String,
    pub allowed: bool,
    pub detail: String,
}

/// Summary status returned by inspection / `/v1/learning/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmemStoreStatus {
    pub tenant: TenantIdentity,
    pub policy: ContinuousLearningConfig,
    pub safety_policy_digest: String,
    pub active_memory_count: usize,
    pub active_skill_count: usize,
    pub total_memory_count: usize,
    pub total_skill_count: usize,
    pub checkpoint_head_version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_head_id: Option<String>,
    pub audit_entries: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoreState {
    /// Per-org continuous learning policy (`org_id -> ContinuousLearningConfig`).
    policies: BTreeMap<String, ContinuousLearningConfig>,
    /// Default fallback policy (local-private, default OFF).
    default_policy: ContinuousLearningConfig,
    /// Memory records keyed by `entry_id`.
    memories: BTreeMap<String, HmemRecord>,
    /// Verified semantic skills keyed by `skill_id`.
    skills: BTreeMap<String, SemanticSkill>,
    /// Version chain per `tenant_digest` (monotonically increasing `version: u64`).
    versions: BTreeMap<String, Vec<VersionSnapshot>>,
    /// Append-only immutable audit log.
    audit_log: Vec<AuditEntry>,
}

/// Thread-safe native Hierarchical Memory (HMEM) Scoped Memory Store.
pub struct Hmem2Store {
    boundary: ImmutableSafetyBoundary,
    inner: RwLock<StoreState>,
}

impl Default for Hmem2Store {
    fn default() -> Self {
        Self::new(ContinuousLearningConfig::default())
    }
}

impl Hmem2Store {
    /// Create a new HMEM store with the given default policy (use `Default` for default-off).
    pub fn new(default_policy: ContinuousLearningConfig) -> Self {
        let boundary = ImmutableSafetyBoundary::default();
        let state = StoreState {
            default_policy,
            ..StoreState::default()
        };
        Self {
            boundary,
            inner: RwLock::new(state),
        }
    }

    /// Create a new HMEM store initialized from environment flags (default OFF).
    pub fn from_env() -> Self {
        Self::new(ContinuousLearningConfig::from_env())
    }

    /// Create a store with a stricter-or-equal custom [`ImmutableSafetyBoundary`].
    pub fn with_boundary(
        default_policy: ContinuousLearningConfig,
        boundary: ImmutableSafetyBoundary,
    ) -> Self {
        let state = StoreState {
            default_policy,
            ..StoreState::default()
        };
        Self {
            boundary,
            inner: RwLock::new(state),
        }
    }

    /// Read-only access to the sealed [`ImmutableSafetyBoundary`].
    pub fn safety_boundary(&self) -> &ImmutableSafetyBoundary {
        &self.boundary
    }

    /// Return the effective [`ContinuousLearningConfig`] for `org_id`.
    pub fn policy_for_org(&self, org_id: &str) -> ContinuousLearningConfig {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard
            .policies
            .get(org_id)
            .cloned()
            .unwrap_or_else(|| guard.default_policy.clone())
    }

    /// Update the continuous learning policy for `org_id`.
    ///
    /// Enforces [`ImmutableSafetyBoundary`]: ONLY a signed/verified human owner or org-admin
    /// principal (never an experimental model, agent, RSI worker, bot, or delegated actor) may
    /// mutate consent, enabled scopes, release flags, or idle compute budgets.
    pub fn update_policy(
        &self,
        actor: &ActorPrincipal,
        org_id: &str,
        new_policy: ContinuousLearningConfig,
    ) -> Result<ContinuousLearningConfig, HmemError> {
        let check = self
            .boundary
            .check_policy_update(actor, org_id, &new_policy);
        if let Err(err) = check {
            self.record_audit(
                org_id,
                &actor.subject,
                "update_policy",
                false,
                &err.to_string(),
            );
            return Err(err);
        }
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard
            .policies
            .insert(org_id.to_string(), new_policy.clone());
        push_audit(
            &mut guard.audit_log,
            org_id,
            &actor.subject,
            "update_policy",
            true,
            &format!(
                "enabled={} consent={} rsi_alpha={} rsi_beta={} scopes={}",
                new_policy.enabled,
                new_policy.consent_granted,
                new_policy.rsi_alpha,
                new_policy.rsi_beta,
                new_policy.enabled_scopes.len()
            ),
        );
        Ok(new_policy)
    }

    /// Verify that continuous learning is enabled and consented for `(tenant, scope)`.
    pub fn require_consent(
        &self,
        tenant: &TenantIdentity,
        scope: HmemScope,
    ) -> Result<ContinuousLearningConfig, HmemError> {
        tenant.validate()?;
        let policy = self.policy_for_org(&tenant.org_id);
        if !policy.is_consented_and_enabled() {
            return Err(HmemError::ConsentRequired(format!(
                "org '{}' has continuous learning disabled or unconsented (enabled={}, consent_granted={})",
                tenant.org_id, policy.enabled, policy.consent_granted
            )));
        }
        if !policy.enabled_scopes.contains(&scope) {
            return Err(HmemError::ConsentRequired(format!(
                "scope '{}' is not enabled in org '{}' consent policy",
                scope.as_str(),
                tenant.org_id
            )));
        }
        Ok(policy)
    }

    /// Insert or replace a memory record (caller should prefer `KaiGovernor::admit_memory` for
    /// full conflict resolution; this method still enforces tenant isolation, consent, and safety).
    pub fn upsert_memory(
        &self,
        tenant: &TenantIdentity,
        mut record: HmemRecord,
        actor: &str,
        reason: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        self.require_consent(tenant, record.scope)?;
        if !tenant.owns(
            record.scope,
            &record.org_id,
            &record.user_id,
            &record.project_id,
        ) {
            return Err(HmemError::TenantIsolation(format!(
                "cannot write record '{}' owned by ({}, {}, {}) from tenant {}",
                record.entry_id,
                record.org_id,
                record.user_id,
                record.project_id,
                tenant.tenant_key()
            )));
        }
        self.boundary
            .check_content_safety(&record.content, record.scope)?;
        record.content_sha256 = record.compute_content_sha256();

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard
            .memories
            .insert(record.entry_id.clone(), record.clone());
        let snap = create_snapshot_locked(&mut guard, tenant, actor, reason);
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            "upsert_memory",
            true,
            &format!(
                "entry_id={} scope={} status={} version={}",
                record.entry_id,
                record.scope.as_str(),
                record.status.as_str(),
                snap.version
            ),
        );
        Ok(snap)
    }

    /// Atomically persist a batch of memory record updates (used by Kai conflict/sweep passes).
    pub(crate) fn apply_memory_batch(
        &self,
        tenant: &TenantIdentity,
        records: Vec<HmemRecord>,
        actor: &str,
        reason: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        for mut rec in records {
            if !tenant.owns(rec.scope, &rec.org_id, &rec.user_id, &rec.project_id) {
                return Err(HmemError::TenantIsolation(format!(
                    "batch memory update '{}' violates tenant isolation for {}",
                    rec.entry_id,
                    tenant.tenant_key()
                )));
            }
            rec.content_sha256 = rec.compute_content_sha256();
            guard.memories.insert(rec.entry_id.clone(), rec);
        }
        let snap = create_snapshot_locked(&mut guard, tenant, actor, reason);
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            reason,
            true,
            &format!("version={} entries={}", snap.version, snap.entry_count),
        );
        Ok(snap)
    }

    /// Atomically persist a batch of skill record updates (used by Kai admission/conflict/sweep).
    pub(crate) fn apply_skill_batch(
        &self,
        tenant: &TenantIdentity,
        skills: Vec<SemanticSkill>,
        actor: &str,
        reason: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        for mut skill in skills {
            if !tenant.owns(
                skill.scope,
                &skill.org_id,
                &skill.user_id,
                &skill.project_id,
            ) {
                return Err(HmemError::TenantIsolation(format!(
                    "batch skill update '{}' violates tenant isolation for {}",
                    skill.skill_id,
                    tenant.tenant_key()
                )));
            }
            skill.content_sha256 = skill.compute_content_sha256();
            guard.skills.insert(skill.skill_id.clone(), skill);
        }
        let snap = create_snapshot_locked(&mut guard, tenant, actor, reason);
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            reason,
            true,
            &format!("version={} skills={}", snap.version, snap.skill_count),
        );
        Ok(snap)
    }

    /// Inspect a single memory record by `entry_id` (enforces strict tenant isolation).
    pub fn inspect_memory(
        &self,
        tenant: &TenantIdentity,
        entry_id: &str,
    ) -> Result<HmemRecord, HmemError> {
        tenant.validate()?;
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let rec = guard
            .memories
            .get(entry_id)
            .ok_or_else(|| HmemError::NotFound(format!("memory '{entry_id}' not found")))?;
        if !tenant.can_read(rec.scope, &rec.org_id, &rec.user_id, &rec.project_id) {
            return Err(HmemError::TenantIsolation(format!(
                "tenant {} is not authorized to inspect memory '{}'",
                tenant.tenant_key(),
                entry_id
            )));
        }
        Ok(rec.clone())
    }

    /// Inspect a single semantic skill by `skill_id` (enforces strict tenant isolation).
    pub fn inspect_skill(
        &self,
        tenant: &TenantIdentity,
        skill_id: &str,
    ) -> Result<SemanticSkill, HmemError> {
        tenant.validate()?;
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let skill = guard
            .skills
            .get(skill_id)
            .ok_or_else(|| HmemError::NotFound(format!("skill '{skill_id}' not found")))?;
        if !tenant.can_read(
            skill.scope,
            &skill.org_id,
            &skill.user_id,
            &skill.project_id,
        ) {
            return Err(HmemError::TenantIsolation(format!(
                "tenant {} is not authorized to inspect skill '{}'",
                tenant.tenant_key(),
                skill_id
            )));
        }
        Ok(skill.clone())
    }

    /// List memory records visible to `tenant`, optionally filtered by `scope`, `status`, and `key`.
    pub fn list_memories(
        &self,
        tenant: &TenantIdentity,
        scope: Option<HmemScope>,
        status: Option<HmemStatus>,
        key: Option<&str>,
    ) -> Result<Vec<HmemRecord>, HmemError> {
        tenant.validate()?;
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<HmemRecord> = guard
            .memories
            .values()
            .filter(|rec| {
                tenant.can_read(rec.scope, &rec.org_id, &rec.user_id, &rec.project_id)
                    && scope.is_none_or(|s| rec.scope == s)
                    && status.is_none_or(|st| rec.status == st)
                    && key.is_none_or(|k| rec.key == k)
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            b.scope
                .precedence_rank()
                .cmp(&a.scope.precedence_rank())
                .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
                .then_with(|| a.entry_id.cmp(&b.entry_id))
        });
        Ok(out)
    }

    /// List semantic skills visible to `tenant`, optionally filtered by `scope`, `status`, and `key`.
    pub fn list_skills(
        &self,
        tenant: &TenantIdentity,
        scope: Option<HmemScope>,
        status: Option<HmemStatus>,
        key: Option<&str>,
    ) -> Result<Vec<SemanticSkill>, HmemError> {
        tenant.validate()?;
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<SemanticSkill> = guard
            .skills
            .values()
            .filter(|s| {
                tenant.can_read(s.scope, &s.org_id, &s.user_id, &s.project_id)
                    && scope.is_none_or(|sc| s.scope == sc)
                    && status.is_none_or(|st| s.status == st)
                    && key.is_none_or(|k| s.key == k)
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            b.scope
                .precedence_rank()
                .cmp(&a.scope.precedence_rank())
                .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
                .then_with(|| a.skill_id.cmp(&b.skill_id))
        });
        Ok(out)
    }

    /// Delete a specific memory entry owned by `tenant`, recording a new version snapshot.
    pub fn delete_memory(
        &self,
        tenant: &TenantIdentity,
        entry_id: &str,
        actor: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let existing = guard
            .memories
            .get(entry_id)
            .ok_or_else(|| HmemError::NotFound(format!("memory '{entry_id}' not found")))?;
        if !tenant.owns(
            existing.scope,
            &existing.org_id,
            &existing.user_id,
            &existing.project_id,
        ) {
            return Err(HmemError::TenantIsolation(format!(
                "tenant {} cannot delete memory '{}' owned by another scope/tenant",
                tenant.tenant_key(),
                entry_id
            )));
        }
        guard.memories.remove(entry_id);
        let snap = create_snapshot_locked(
            &mut guard,
            tenant,
            actor,
            &format!("delete_memory:{entry_id}"),
        );
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            "delete_memory",
            true,
            &format!("entry_id={entry_id} version={}", snap.version),
        );
        Ok(snap)
    }

    /// Delete a specific skill owned by `tenant`, recording a new version snapshot.
    pub fn delete_skill(
        &self,
        tenant: &TenantIdentity,
        skill_id: &str,
        actor: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let existing = guard
            .skills
            .get(skill_id)
            .ok_or_else(|| HmemError::NotFound(format!("skill '{skill_id}' not found")))?;
        if !tenant.owns(
            existing.scope,
            &existing.org_id,
            &existing.user_id,
            &existing.project_id,
        ) {
            return Err(HmemError::TenantIsolation(format!(
                "tenant {} cannot delete skill '{}' owned by another scope/tenant",
                tenant.tenant_key(),
                skill_id
            )));
        }
        guard.skills.remove(skill_id);
        let snap = create_snapshot_locked(
            &mut guard,
            tenant,
            actor,
            &format!("delete_skill:{skill_id}"),
        );
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            "delete_skill",
            true,
            &format!("skill_id={skill_id} version={}", snap.version),
        );
        Ok(snap)
    }

    /// Full reset for a tenant (or specific scope), strictly gated by [`ImmutableSafetyBoundary`]
    /// AND explicit `confirm == true` (HIP-1476 §2.3 & §4.1).
    pub fn reset_tenant(
        &self,
        actor: &ActorPrincipal,
        tenant: &TenantIdentity,
        scope_filter: Option<HmemScope>,
        confirm: bool,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        if let Err(err) =
            self.boundary
                .check_governance_mutation(actor, &tenant.org_id, "reset_tenant")
        {
            self.record_audit(
                &tenant.org_id,
                &actor.subject,
                "reset_tenant",
                false,
                &err.to_string(),
            );
            return Err(err);
        }
        if !confirm {
            let err = HmemError::InvalidPolicy(
                "reset_tenant requires explicit human confirmation (confirm=true)".to_string(),
            );
            self.record_audit(
                &tenant.org_id,
                &actor.subject,
                "reset_tenant",
                false,
                &err.to_string(),
            );
            return Err(err);
        }

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.memories.retain(|_, rec| {
            let owned = tenant.owns(rec.scope, &rec.org_id, &rec.user_id, &rec.project_id);
            let matches_scope = scope_filter.is_none_or(|s| rec.scope == s);
            !(owned && matches_scope)
        });
        guard.skills.retain(|_, skill| {
            let owned = tenant.owns(
                skill.scope,
                &skill.org_id,
                &skill.user_id,
                &skill.project_id,
            );
            let matches_scope = scope_filter.is_none_or(|s| skill.scope == s);
            !(owned && matches_scope)
        });
        let snap = create_snapshot_locked(
            &mut guard,
            tenant,
            &actor.subject,
            &format!(
                "reset_tenant:{}",
                scope_filter.map_or("all", |s| s.as_str())
            ),
        );
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            &actor.subject,
            "reset_tenant",
            true,
            &format!(
                "scope={} version={}",
                scope_filter.map_or("all", |s| s.as_str()),
                snap.version
            ),
        );
        Ok(snap)
    }

    /// List version snapshots for `tenant` (newest first).
    pub fn list_versions(
        &self,
        tenant: &TenantIdentity,
    ) -> Result<Vec<VersionSnapshot>, HmemError> {
        tenant.validate()?;
        let digest = tenant.digest();
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut versions = guard.versions.get(&digest).cloned().unwrap_or_default();
        versions.reverse();
        Ok(versions)
    }

    /// Atomically roll back `tenant` state to `target_version` (by monotonic version number or
    /// `version_id`), strictly gated by [`ImmutableSafetyBoundary`].
    pub fn rollback_to_version(
        &self,
        actor: &ActorPrincipal,
        tenant: &TenantIdentity,
        target_version: u64,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        if let Err(err) =
            self.boundary
                .check_governance_mutation(actor, &tenant.org_id, "rollback_to_version")
        {
            self.record_audit(
                &tenant.org_id,
                &actor.subject,
                "rollback_to_version",
                false,
                &err.to_string(),
            );
            return Err(err);
        }

        let digest = tenant.digest();
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let target = guard
            .versions
            .get(&digest)
            .and_then(|chain| chain.iter().find(|v| v.version == target_version))
            .cloned()
            .ok_or_else(|| {
                HmemError::Rollback(format!(
                    "version {target_version} not found for tenant {}",
                    tenant.tenant_key()
                ))
            })?;

        // Verify target snapshot integrity before mutating live state.
        let recomputed = snapshot_content_sha256(&target.memories, &target.skills);
        if !constant_time_eq(recomputed.as_bytes(), target.content_sha256.as_bytes()) {
            return Err(HmemError::Rollback(format!(
                "target version {target_version} failed content_sha256 integrity verification"
            )));
        }

        // Atomically replace tenant's owned memories and skills.
        replace_tenant_records_locked(&mut guard, tenant, target.memories, target.skills);
        let new_head = create_snapshot_locked(
            &mut guard,
            tenant,
            &actor.subject,
            &format!("rollback_to_v{target_version}"),
        );
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            &actor.subject,
            "rollback_to_version",
            true,
            &format!(
                "restored_version={target_version} new_head_version={}",
                new_head.version
            ),
        );
        Ok(new_head)
    }

    /// Replace (or merge into) a tenant's state from a verified `.hmempkg` checkpoint import.
    pub(crate) fn replace_tenant_state_from_import(
        &self,
        tenant: &TenantIdentity,
        memories: Vec<HmemRecord>,
        skills: Vec<SemanticSkill>,
        replace: bool,
        actor: &str,
        reason: &str,
    ) -> Result<VersionSnapshot, HmemError> {
        tenant.validate()?;
        for rec in &memories {
            if !tenant.owns(rec.scope, &rec.org_id, &rec.user_id, &rec.project_id) {
                return Err(HmemError::CheckpointTenantMismatch(format!(
                    "imported memory '{}' does not belong to tenant {}",
                    rec.entry_id,
                    tenant.tenant_key()
                )));
            }
            self.boundary
                .check_content_safety(&rec.content, rec.scope)?;
        }
        for skill in &skills {
            if !tenant.owns(
                skill.scope,
                &skill.org_id,
                &skill.user_id,
                &skill.project_id,
            ) {
                return Err(HmemError::CheckpointTenantMismatch(format!(
                    "imported skill '{}' does not belong to tenant {}",
                    skill.skill_id,
                    tenant.tenant_key()
                )));
            }
            skill.proof.assert_valid_success()?;
            self.boundary
                .check_content_safety(&skill.instructions, skill.scope)?;
        }

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if replace {
            replace_tenant_records_locked(&mut guard, tenant, memories, skills);
        } else {
            for mut rec in memories {
                rec.content_sha256 = rec.compute_content_sha256();
                guard.memories.insert(rec.entry_id.clone(), rec);
            }
            for mut skill in skills {
                skill.content_sha256 = skill.compute_content_sha256();
                guard.skills.insert(skill.skill_id.clone(), skill);
            }
        }
        let snap = create_snapshot_locked(&mut guard, tenant, actor, reason);
        push_audit(
            &mut guard.audit_log,
            &tenant.org_id,
            actor,
            "checkpoint_import",
            true,
            &format!(
                "replace={replace} version={} entries={} skills={}",
                snap.version, snap.entry_count, snap.skill_count
            ),
        );
        Ok(snap)
    }

    /// Inspect overall store status for `tenant`.
    pub fn status(&self, tenant: &TenantIdentity) -> Result<HmemStoreStatus, HmemError> {
        tenant.validate()?;
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let policy = guard
            .policies
            .get(&tenant.org_id)
            .cloned()
            .unwrap_or_else(|| guard.default_policy.clone());
        let visible_memories: Vec<&HmemRecord> = guard
            .memories
            .values()
            .filter(|r| tenant.can_read(r.scope, &r.org_id, &r.user_id, &r.project_id))
            .collect();
        let visible_skills: Vec<&SemanticSkill> = guard
            .skills
            .values()
            .filter(|s| tenant.can_read(s.scope, &s.org_id, &s.user_id, &s.project_id))
            .collect();
        let digest = tenant.digest();
        let head = guard.versions.get(&digest).and_then(|v| v.last());
        let audit_entries = guard
            .audit_log
            .iter()
            .filter(|a| a.org_id == tenant.org_id)
            .count();

        Ok(HmemStoreStatus {
            tenant: tenant.clone(),
            policy,
            safety_policy_digest: self.boundary.policy_digest().to_string(),
            active_memory_count: visible_memories
                .iter()
                .filter(|r| r.status == HmemStatus::Active)
                .count(),
            active_skill_count: visible_skills
                .iter()
                .filter(|s| s.status == HmemStatus::Active)
                .count(),
            total_memory_count: visible_memories.len(),
            total_skill_count: visible_skills.len(),
            checkpoint_head_version: head.map(|h| h.version).unwrap_or(0),
            checkpoint_head_id: head.map(|h| h.version_id.clone()),
            audit_entries,
        })
    }

    /// Return immutable audit log entries scoped strictly to `org_id`.
    pub fn audit_log_for_org(&self, org_id: &str) -> Vec<AuditEntry> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard
            .audit_log
            .iter()
            .filter(|e| e.org_id == org_id)
            .cloned()
            .collect()
    }

    /// Record an audit event directly (used by Kai governance & HTTP safety middleware).
    pub fn record_audit(
        &self,
        org_id: &str,
        actor: &str,
        action: &str,
        allowed: bool,
        detail: &str,
    ) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        push_audit(&mut guard.audit_log, org_id, actor, action, allowed, detail);
    }

    /// Bridge active, non-expired HMEM records and skills for `tenant` into a native Zen 7
    /// [`MemoryBank`] symbol index (strictly scoped to `org:<o>:project:<p>`).
    pub fn export_to_memory_bank(
        &self,
        tenant: &TenantIdentity,
        head_width: usize,
        now_ms: u64,
    ) -> Result<MemoryBank, HmemError> {
        tenant.validate()?;
        let policy = self.policy_for_org(&tenant.org_id);
        if !policy.is_consented_and_enabled() {
            return Err(HmemError::ConsentRequired(format!(
                "org '{}' has continuous learning disabled or unconsented",
                tenant.org_id
            )));
        }

        let namespace = format!("org:{}:project:{}", tenant.org_id, tenant.project_id);
        let bank_id = format!("hmem2-{}", &tenant.digest()[..12]);
        let mut bank = MemoryBank::new(
            bank_id,
            namespace,
            head_width.max(1),
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );

        // Respect strict scope precedence (Project > User > Organization > Semantic):
        // iterate in reverse precedence so higher-precedence keys win cleanly.
        let mut memories = self.list_memories(tenant, None, Some(HmemStatus::Active), None)?;
        memories.sort_by_key(|m| m.scope.precedence_rank());
        for rec in memories {
            if !rec.is_expired_at(now_ms) && policy.enabled_scopes.contains(&rec.scope) {
                bank.symbol_index.insert(
                    format!("mem:{}:{}", rec.scope.as_str(), rec.key),
                    rec.content,
                );
            }
        }
        let mut skills = self.list_skills(tenant, None, Some(HmemStatus::Active), None)?;
        skills.sort_by_key(|s| s.scope.precedence_rank());
        for skill in skills {
            if !skill.is_expired_at(now_ms) && policy.enabled_scopes.contains(&skill.scope) {
                bank.symbol_index.insert(
                    format!("skill:{}:{}", skill.scope.as_str(), skill.key),
                    skill.instructions,
                );
            }
        }

        let head_version = self.status(tenant)?.checkpoint_head_version;
        bank.provenance = BankProvenance {
            source_repo: "hmem2_store".to_string(),
            git_commit: format!("v{head_version}"),
            created_at_utc: format_utc_ms(now_ms),
            compiler_version: format!("hmem2/{}", env!("CARGO_PKG_VERSION")),
            entry_count: bank.symbol_index.len(),
            corpus_sha256: Some(self.boundary.policy_digest().to_string()),
            project_id: Some(tenant.project_id.clone()),
            ..BankProvenance::default()
        };
        Ok(bank)
    }

    /// Atomically persist the full HMEM store state to disk (local-private JSON file).
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), HmemError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| HmemError::Io(format!("create_dir_all failed: {e}")))?;
        }
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let bytes = to_canonical_json_bytes(&*guard)?;
        let tmp = path.with_extension(format!("tmp.{}", Uuid::new_v4().simple()));
        fs::write(&tmp, &bytes).map_err(|e| HmemError::Io(format!("write tmp failed: {e}")))?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            HmemError::Io(format!("atomic rename failed: {e}"))
        })
    }

    /// Load an HMEM store from disk.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, HmemError> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| HmemError::Io(format!("read store file failed: {e}")))?;
        let state: StoreState = serde_json::from_slice(&raw)
            .map_err(|e| HmemError::Serialization(format!("decode store failed: {e}")))?;
        Ok(Self {
            boundary: ImmutableSafetyBoundary::default(),
            inner: RwLock::new(state),
        })
    }
}

fn push_audit(
    log: &mut Vec<AuditEntry>,
    org_id: &str,
    actor: &str,
    action: &str,
    allowed: bool,
    detail: &str,
) {
    let seq = log.len() as u64 + 1;
    log.push(AuditEntry {
        seq,
        timestamp_ms: now_unix_ms(),
        org_id: org_id.to_string(),
        actor: actor.to_string(),
        action: action.to_string(),
        allowed,
        detail: detail.to_string(),
    });
}

fn snapshot_content_sha256(memories: &[HmemRecord], skills: &[SemanticSkill]) -> String {
    let mem_hashes: BTreeMap<&str, &str> = memories
        .iter()
        .map(|m| (m.entry_id.as_str(), m.content_sha256.as_str()))
        .collect();
    let skill_hashes: BTreeMap<&str, &str> = skills
        .iter()
        .map(|s| (s.skill_id.as_str(), s.content_sha256.as_str()))
        .collect();
    let v = serde_json::json!({
        "memory_hashes": mem_hashes,
        "skill_hashes": skill_hashes,
    });
    sha256_hex(&canonical_json_bytes(&v))
}

fn replace_tenant_records_locked(
    state: &mut StoreState,
    tenant: &TenantIdentity,
    memories: Vec<HmemRecord>,
    skills: Vec<SemanticSkill>,
) {
    state
        .memories
        .retain(|_, r| !tenant.owns(r.scope, &r.org_id, &r.user_id, &r.project_id));
    state
        .skills
        .retain(|_, s| !tenant.owns(s.scope, &s.org_id, &s.user_id, &s.project_id));
    for mut rec in memories {
        rec.content_sha256 = rec.compute_content_sha256();
        state.memories.insert(rec.entry_id.clone(), rec);
    }
    for mut skill in skills {
        skill.content_sha256 = skill.compute_content_sha256();
        state.skills.insert(skill.skill_id.clone(), skill);
    }
}

fn create_snapshot_locked(
    state: &mut StoreState,
    tenant: &TenantIdentity,
    actor: &str,
    reason: &str,
) -> VersionSnapshot {
    let digest = tenant.digest();
    let memories: Vec<HmemRecord> = state
        .memories
        .values()
        .filter(|r| tenant.owns(r.scope, &r.org_id, &r.user_id, &r.project_id))
        .cloned()
        .collect();
    let skills: Vec<SemanticSkill> = state
        .skills
        .values()
        .filter(|s| tenant.owns(s.scope, &s.org_id, &s.user_id, &s.project_id))
        .cloned()
        .collect();

    let content_sha256 = snapshot_content_sha256(&memories, &skills);
    let chain = state.versions.entry(digest.clone()).or_default();
    let prev = chain.last();
    let version = prev.map(|p| p.version + 1).unwrap_or(1);
    let snap = VersionSnapshot {
        version_id: format!("ver-{version}-{}", &content_sha256[..12]),
        version,
        tenant: tenant.clone(),
        tenant_digest: digest,
        parent_version: prev.map(|p| p.version),
        parent_version_id: prev.map(|p| p.version_id.clone()),
        parent_sha256: prev.map(|p| p.content_sha256.clone()),
        content_sha256,
        reason: reason.to_string(),
        actor: actor.to_string(),
        created_at_ms: now_unix_ms(),
        entry_count: memories.len(),
        skill_count: skills.len(),
        memories,
        skills,
    };
    chain.push(snap.clone());
    snap
}
