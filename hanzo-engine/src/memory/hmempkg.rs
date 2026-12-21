// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable Encrypted Learning Checkpoints (`.hmempkg`, `HMEMPKG2`) aligned with
//! HIP-1476 / HIP-1488 and Hanzo Cloud `/v1/learning` AES-256-GCM envelope.
//!
//! Binary container layout:
//! - 8-byte magic: `b"HMEMPKG2"`
//! - 4-byte unsigned big-endian `header_len`
//! - Canonical sorted-key UTF-8 JSON [`HmemPkgHeader`] (authenticated verbatim as AEAD AAD)
//! - AES-256-GCM ciphertext + 16-byte authentication tag over canonical JSON payload
//!   containing tenant metadata, content-addressed SHA-256 manifest, memories, skills, and versions.
//!
//! Key derivation supports two interoperable modes:
//! 1. **Passphrase mode** (`PBKDF2-HMAC-SHA256+HKDF-SHA256`): matches `hanzo-learn` `.hmempkg`
//!    (`hmempkg-v2-aead` / `hmempkg-v2-commit` HKDF labels + 32-byte HMAC key commitment).
//! 2. **Cloud KMS root-key mode** (`HKDF-SHA256`): derives per-tenant keys with domain-separation
//!    label `hanzo.learning.v1` and salt bound to `(org, scope)` per HIP-1476 §2.2.

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroU32;
use std::path::Path;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use ring_crypto::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring_crypto::hkdf::{self, HKDF_SHA256};
use ring_crypto::hmac::{self, HMAC_SHA256};
use ring_crypto::pbkdf2::{self, PBKDF2_HMAC_SHA256};
use ring_crypto::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::hmem2::{
    canonical_json_bytes, constant_time_eq, format_utc_ms, now_unix_ms, sha256_hex,
    to_canonical_json_bytes, Hmem2Store, HmemError, HmemRecord, HmemScope, SemanticSkill,
    TenantIdentity, VersionSnapshot,
};

pub const HMEMPKG_MAGIC: &[u8; 8] = b"HMEMPKG2";
pub const HMEMPKG_FORMAT_VERSION: &str = "2.0";
pub const HMEMPKG_CIPHER_AES_256_GCM: &str = "AES-256-GCM";
pub const HMEMPKG_KDF_PASSPHRASE: &str = "PBKDF2-HMAC-SHA256+HKDF-SHA256";
pub const HMEMPKG_KDF_KMS_HKDF: &str = "HKDF-SHA256";
pub const DEFAULT_KDF_ITERATIONS: u32 = 200_000;
/// Hard ceiling on `.hmempkg` header length (1 MiB) validated BEFORE allocation.
pub const MAX_HMEMPKG_HEADER_BYTES: usize = 1024 * 1024;
/// Hard ceiling on total `.hmempkg` package size (128 MiB).
pub const MAX_HMEMPKG_BYTES: usize = 128 * 1024 * 1024;

struct OkmLen(usize);

impl hkdf::KeyType for OkmLen {
    fn len(&self) -> usize {
        self.0
    }
}

/// Key material for sealing/opening `.hmempkg` checkpoints.
#[derive(Clone)]
pub enum HmemPkgKeyMaterial {
    /// Human/device passphrase using `PBKDF2-HMAC-SHA256 + HKDF-SHA256` (matches `hanzo-learn`).
    Passphrase { secret: Vec<u8>, iterations: u32 },
    /// Cloud KMS 32-byte root key using `HKDF-SHA256` with domain label `hanzo.learning.v1`
    /// and salt bound to `(org, scope)` (HIP-1476 §2.2).
    KmsRootKey { root_key: [u8; 32] },
}

impl HmemPkgKeyMaterial {
    pub fn passphrase(secret: impl Into<Vec<u8>>) -> Self {
        Self::Passphrase {
            secret: secret.into(),
            iterations: DEFAULT_KDF_ITERATIONS,
        }
    }

    pub fn passphrase_with_iterations(secret: impl Into<Vec<u8>>, iterations: u32) -> Self {
        Self::Passphrase {
            secret: secret.into(),
            iterations: iterations.max(1),
        }
    }

    pub fn kms_root_key(root_key: [u8; 32]) -> Self {
        Self::KmsRootKey { root_key }
    }
}

/// Unencrypted canonical JSON header authenticated as AEAD AAD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemPkgHeader {
    pub format_version: String,
    pub cipher: String,
    pub kdf: String,
    pub kdf_iterations: u32,
    pub salt_b64: String,
    pub nonce_b64: String,
    pub key_commitment_b64: String,
    pub org_id: String,
    pub scope: String,
    pub project_id: String,
    pub tenant_digest: String,
    pub version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_manifest_sha256: Option<String>,
    pub manifest_sha256: String,
    pub payload_sha256: String,
    pub safety_policy_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_id: Option<String>,
    pub entry_count: usize,
    pub skill_count: usize,
    pub version_count: usize,
    pub created_at: String,
}

/// Content-addressed SHA-256 manifest embedded inside the encrypted payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemPkgManifest {
    pub format_version: String,
    pub tenant_digest: String,
    pub safety_policy_digest: String,
    pub memory_hashes: BTreeMap<String, String>,
    pub skill_hashes: BTreeMap<String, String>,
    pub version_hashes: BTreeMap<String, String>,
}

/// Encrypted payload serialized as canonical UTF-8 JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HmemPkgPayload {
    format_version: String,
    tenant: TenantIdentity,
    manifest: HmemPkgManifest,
    memories: Vec<HmemRecord>,
    skills: Vec<SemanticSkill>,
    versions: Vec<VersionSnapshot>,
}

/// Result of exporting or inspecting a `.hmempkg` checkpoint package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemPkgInspection {
    pub format_version: String,
    pub cipher: String,
    pub kdf: String,
    pub org_id: String,
    pub scope: String,
    pub project_id: String,
    pub tenant_digest: String,
    pub version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_version: Option<u64>,
    pub manifest_sha256: String,
    pub payload_sha256: String,
    pub package_sha256: String,
    pub safety_policy_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_id: Option<String>,
    pub entry_count: usize,
    pub skill_count: usize,
    pub version_count: usize,
    pub created_at: String,
    pub verified_decrypt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<HmemPkgManifest>,
}

fn hkdf_expand_32(ikm: &[u8], salt: &[u8], info: &[u8]) -> Result<[u8; 32], HmemError> {
    let hkdf_salt = hkdf::Salt::new(HKDF_SHA256, salt);
    let prk = hkdf_salt.extract(ikm);
    let info_slices = [info];
    let okm = prk
        .expand(&info_slices, OkmLen(32))
        .map_err(|_| HmemError::CheckpointKey("HKDF-SHA256 expand failed".to_string()))?;
    let mut out = [0u8; 32];
    okm.fill(&mut out)
        .map_err(|_| HmemError::CheckpointKey("HKDF-SHA256 fill failed".to_string()))?;
    Ok(out)
}

fn derive_aead_and_commit_keys(
    key_material: &HmemPkgKeyMaterial,
    salt: &[u8],
    org_id: &str,
    scope: &str,
    header_iterations: u32,
) -> Result<([u8; 32], [u8; 32]), HmemError> {
    match key_material {
        HmemPkgKeyMaterial::Passphrase { secret, .. } => {
            if secret.is_empty() {
                return Err(HmemError::CheckpointKey(
                    "passphrase/key material must be non-empty".to_string(),
                ));
            }
            let iters = NonZeroU32::new(header_iterations).ok_or_else(|| {
                HmemError::CheckpointTamper("kdf_iterations must be >= 1".to_string())
            })?;
            let mut master = [0u8; 32];
            pbkdf2::derive(PBKDF2_HMAC_SHA256, iters, salt, secret, &mut master);
            let aead_key = hkdf_expand_32(&master, salt, b"hmempkg-v2-aead")?;
            let commit_key = hkdf_expand_32(&master, salt, b"hmempkg-v2-commit")?;
            Ok((aead_key, commit_key))
        }
        HmemPkgKeyMaterial::KmsRootKey { root_key } => {
            // Per HIP-1476 §2.2: HKDF-SHA256 with domain label `hanzo.learning.v1` and salt
            // cryptographically bound to `(org, scope, package_salt)`.
            let mut bound_salt = Vec::with_capacity(org_id.len() + scope.len() + salt.len() + 2);
            bound_salt.extend_from_slice(org_id.as_bytes());
            bound_salt.push(b'|');
            bound_salt.extend_from_slice(scope.as_bytes());
            bound_salt.push(b'|');
            bound_salt.extend_from_slice(salt);
            let aead_key = hkdf_expand_32(root_key, &bound_salt, b"hanzo.learning.v1:aead")?;
            let commit_key = hkdf_expand_32(root_key, &bound_salt, b"hanzo.learning.v1:commit")?;
            Ok((aead_key, commit_key))
        }
    }
}

fn compute_key_commitment(commit_key: &[u8; 32], salt: &[u8]) -> [u8; 32] {
    let key = hmac::Key::new(HMAC_SHA256, commit_key);
    let mut msg = Vec::with_capacity(22 + salt.len());
    msg.extend_from_slice(b"hmempkg-v2-key-commit:");
    msg.extend_from_slice(salt);
    let tag = hmac::sign(&key, &msg);
    let mut out = [0u8; 32];
    out.copy_from_slice(tag.as_ref());
    out
}

fn build_manifest(
    tenant: &TenantIdentity,
    memories: &[HmemRecord],
    skills: &[SemanticSkill],
    versions: &[VersionSnapshot],
    safety_policy_digest: &str,
) -> HmemPkgManifest {
    let memory_hashes: BTreeMap<String, String> = memories
        .iter()
        .map(|m| (m.entry_id.clone(), m.compute_content_sha256()))
        .collect();
    let skill_hashes: BTreeMap<String, String> = skills
        .iter()
        .map(|s| (s.skill_id.clone(), s.compute_content_sha256()))
        .collect();
    let version_hashes: BTreeMap<String, String> = versions
        .iter()
        .map(|v| (v.version_id.clone(), v.content_sha256.clone()))
        .collect();

    HmemPkgManifest {
        format_version: HMEMPKG_FORMAT_VERSION.to_string(),
        tenant_digest: tenant.digest(),
        safety_policy_digest: safety_policy_digest.to_string(),
        memory_hashes,
        skill_hashes,
        version_hashes,
    }
}

/// Encode a tenant's Hierarchical Memory (HMEM) state into an authenticated AES-256-GCM `.hmempkg` (`HMEMPKG2`) byte buffer.
pub fn encode_hmempkg_bytes(
    store: &Hmem2Store,
    tenant: &TenantIdentity,
    scope_filter: Option<HmemScope>,
    key_material: &HmemPkgKeyMaterial,
    parent_manifest_sha256: Option<String>,
) -> Result<(Vec<u8>, HmemPkgInspection), HmemError> {
    tenant.validate()?;
    let memories: Vec<HmemRecord> = store
        .list_memories(tenant, scope_filter, None, None)?
        .into_iter()
        .filter(|m| tenant.owns(m.scope, &m.org_id, &m.user_id, &m.project_id))
        .collect();
    let skills: Vec<SemanticSkill> = store
        .list_skills(tenant, scope_filter, None, None)?
        .into_iter()
        .filter(|s| tenant.owns(s.scope, &s.org_id, &s.user_id, &s.project_id))
        .collect();
    let versions = store.list_versions(tenant)?;

    let safety_policy_digest = store.safety_boundary().policy_digest().to_string();
    let manifest = build_manifest(tenant, &memories, &skills, &versions, &safety_policy_digest);
    let manifest_sha256 = sha256_hex(&to_canonical_json_bytes(&manifest)?);

    let payload = HmemPkgPayload {
        format_version: HMEMPKG_FORMAT_VERSION.to_string(),
        tenant: tenant.clone(),
        manifest: manifest.clone(),
        memories: memories.clone(),
        skills: skills.clone(),
        versions: versions.clone(),
    };
    let plaintext = to_canonical_json_bytes(&payload)?;
    let payload_sha256 = sha256_hex(&plaintext);

    let rng = SystemRandom::new();
    let mut salt = [0u8; 32];
    rng.fill(&mut salt)
        .map_err(|_| HmemError::CheckpointKey("CSPRNG failed generating salt".to_string()))?;
    let mut nonce_bytes = [0u8; 12];
    rng.fill(&mut nonce_bytes)
        .map_err(|_| HmemError::CheckpointKey("CSPRNG failed generating GCM nonce".to_string()))?;

    let scope_label = scope_filter.map_or("all", |s| s.as_str()).to_string();
    let (kdf_name, kdf_iterations) = match key_material {
        HmemPkgKeyMaterial::Passphrase { iterations, .. } => {
            (HMEMPKG_KDF_PASSPHRASE.to_string(), *iterations)
        }
        HmemPkgKeyMaterial::KmsRootKey { .. } => (HMEMPKG_KDF_KMS_HKDF.to_string(), 0),
    };

    let (aead_key, commit_key) = derive_aead_and_commit_keys(
        key_material,
        &salt,
        &tenant.org_id,
        &scope_label,
        kdf_iterations,
    )?;
    let commitment = compute_key_commitment(&commit_key, &salt);

    let latest = versions.first();
    let version = latest.map(|v| v.version).unwrap_or(1);
    let parent_version = latest.and_then(|v| v.parent_version);
    let version_id = latest.map(|v| v.version_id.clone());
    let created_at = format_utc_ms(now_unix_ms());

    let header = HmemPkgHeader {
        format_version: HMEMPKG_FORMAT_VERSION.to_string(),
        cipher: HMEMPKG_CIPHER_AES_256_GCM.to_string(),
        kdf: kdf_name.clone(),
        kdf_iterations,
        salt_b64: BASE64.encode(salt),
        nonce_b64: BASE64.encode(nonce_bytes),
        key_commitment_b64: BASE64.encode(commitment),
        org_id: tenant.org_id.clone(),
        scope: scope_label.clone(),
        project_id: tenant.project_id.clone(),
        tenant_digest: tenant.digest(),
        version,
        parent_version,
        parent_manifest_sha256,
        manifest_sha256: manifest_sha256.clone(),
        payload_sha256: payload_sha256.clone(),
        safety_policy_digest: safety_policy_digest.clone(),
        version_id: version_id.clone(),
        entry_count: memories.len(),
        skill_count: skills.len(),
        version_count: versions.len(),
        created_at: created_at.clone(),
    };
    let header_bytes = to_canonical_json_bytes(&header)?;
    if header_bytes.len() > MAX_HMEMPKG_HEADER_BYTES {
        return Err(HmemError::CheckpointTamper(
            "serialized .hmempkg header exceeds maximum size".to_string(),
        ));
    }

    // Build AAD = MAGIC || u32_be(header_len) || canonical_header_bytes
    let mut aad_bytes = Vec::with_capacity(HMEMPKG_MAGIC.len() + 4 + header_bytes.len());
    aad_bytes.extend_from_slice(HMEMPKG_MAGIC);
    aad_bytes.extend_from_slice(&(header_bytes.len() as u32).to_be_bytes());
    aad_bytes.extend_from_slice(&header_bytes);

    let unbound = UnboundKey::new(&AES_256_GCM, &aead_key)
        .map_err(|_| HmemError::CheckpointKey("failed initializing AES-256-GCM key".to_string()))?;
    let sealing_key = LessSafeKey::new(unbound);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);

    let mut in_out = plaintext;
    sealing_key
        .seal_in_place_append_tag(nonce, Aad::from(&aad_bytes), &mut in_out)
        .map_err(|_| HmemError::CheckpointKey("AES-256-GCM encryption failed".to_string()))?;

    let mut raw = Vec::with_capacity(aad_bytes.len() + in_out.len());
    raw.extend_from_slice(&aad_bytes);
    raw.extend_from_slice(&in_out);
    let package_sha256 = sha256_hex(&raw);

    let inspection = HmemPkgInspection {
        format_version: HMEMPKG_FORMAT_VERSION.to_string(),
        cipher: HMEMPKG_CIPHER_AES_256_GCM.to_string(),
        kdf: kdf_name,
        org_id: tenant.org_id.clone(),
        scope: scope_label,
        project_id: tenant.project_id.clone(),
        tenant_digest: tenant.digest(),
        version,
        parent_version,
        manifest_sha256,
        payload_sha256,
        package_sha256,
        safety_policy_digest,
        version_id,
        entry_count: memories.len(),
        skill_count: skills.len(),
        version_count: versions.len(),
        created_at,
        verified_decrypt: true,
        manifest: Some(manifest),
    };

    Ok((raw, inspection))
}

fn parse_container(raw: &[u8]) -> Result<(HmemPkgHeader, &[u8], &[u8]), HmemError> {
    if raw.len() > MAX_HMEMPKG_BYTES {
        return Err(HmemError::CheckpointTamper(
            ".hmempkg exceeds maximum allowed package size".to_string(),
        ));
    }
    if raw.len() < HMEMPKG_MAGIC.len() + 4 || &raw[..HMEMPKG_MAGIC.len()] != HMEMPKG_MAGIC {
        return Err(HmemError::CheckpointTamper(
            "invalid .hmempkg magic header (expected HMEMPKG2)".to_string(),
        ));
    }
    let len_offset = HMEMPKG_MAGIC.len();
    let header_len = u32::from_be_bytes([
        raw[len_offset],
        raw[len_offset + 1],
        raw[len_offset + 2],
        raw[len_offset + 3],
    ]) as usize;
    let header_start = len_offset + 4;
    let header_end = header_start.saturating_add(header_len);
    if header_len == 0 || header_len > MAX_HMEMPKG_HEADER_BYTES || header_end > raw.len() {
        return Err(HmemError::CheckpointTamper(
            "corrupted .hmempkg header length".to_string(),
        ));
    }
    let header_bytes = &raw[header_start..header_end];
    let header: HmemPkgHeader = serde_json::from_slice(header_bytes)
        .map_err(|e| HmemError::CheckpointTamper(format!("corrupted .hmempkg header JSON: {e}")))?;
    let aad = &raw[..header_end];
    let ciphertext = &raw[header_end..];
    Ok((header, aad, ciphertext))
}

fn decrypt_and_verify_bytes(
    raw: &[u8],
    key_material: &HmemPkgKeyMaterial,
    expected_tenant: Option<&TenantIdentity>,
) -> Result<(HmemPkgHeader, HmemPkgPayload), HmemError> {
    let (header, aad, ciphertext) = parse_container(raw)?;

    if header.cipher != HMEMPKG_CIPHER_AES_256_GCM {
        return Err(HmemError::CheckpointTamper(format!(
            "unsupported .hmempkg cipher '{}'; expected {}",
            header.cipher, HMEMPKG_CIPHER_AES_256_GCM
        )));
    }
    if let Some(tenant) = expected_tenant {
        tenant.validate()?;
        if !constant_time_eq(header.tenant_digest.as_bytes(), tenant.digest().as_bytes())
            || !constant_time_eq(header.org_id.as_bytes(), tenant.org_id.as_bytes())
        {
            return Err(HmemError::CheckpointTenantMismatch(
                "cross-tenant .hmempkg rejected: package tenant_digest/org_id does not match caller"
                    .to_string(),
            ));
        }
    }

    let salt = BASE64
        .decode(&header.salt_b64)
        .map_err(|_| HmemError::CheckpointTamper("invalid base64 salt in .hmempkg".to_string()))?;
    let nonce_vec = BASE64
        .decode(&header.nonce_b64)
        .map_err(|_| HmemError::CheckpointTamper("invalid base64 nonce in .hmempkg".to_string()))?;
    let expected_commit = BASE64.decode(&header.key_commitment_b64).map_err(|_| {
        HmemError::CheckpointTamper("invalid base64 key_commitment in .hmempkg".to_string())
    })?;

    if nonce_vec.len() != 12 {
        return Err(HmemError::CheckpointTamper(
            "invalid AES-256-GCM nonce length (expected 12 bytes)".to_string(),
        ));
    }
    let mut nonce_arr = [0u8; 12];
    nonce_arr.copy_from_slice(&nonce_vec);

    let (aead_key, commit_key) = derive_aead_and_commit_keys(
        key_material,
        &salt,
        &header.org_id,
        &header.scope,
        header.kdf_iterations,
    )?;
    let actual_commit = compute_key_commitment(&commit_key, &salt);
    if !constant_time_eq(&actual_commit, &expected_commit) {
        return Err(HmemError::CheckpointKey(
            "invalid key/passphrase for .hmempkg checkpoint".to_string(),
        ));
    }

    let unbound = UnboundKey::new(&AES_256_GCM, &aead_key)
        .map_err(|_| HmemError::CheckpointKey("failed initializing AES-256-GCM key".to_string()))?;
    let opening_key = LessSafeKey::new(unbound);
    let nonce = Nonce::assume_unique_for_key(nonce_arr);

    let mut buf = ciphertext.to_vec();
    let plaintext = opening_key
        .open_in_place(nonce, Aad::from(aad), &mut buf)
        .map_err(|_| {
            HmemError::CheckpointTamper(
                "AES-256-GCM authentication tag verification failed (tampered payload or header)"
                    .to_string(),
            )
        })?;

    if !constant_time_eq(
        sha256_hex(plaintext).as_bytes(),
        header.payload_sha256.as_bytes(),
    ) {
        return Err(HmemError::CheckpointTamper(
            "decrypted payload SHA-256 mismatch".to_string(),
        ));
    }

    let payload: HmemPkgPayload = serde_json::from_slice(plaintext).map_err(|e| {
        HmemError::CheckpointTamper(format!("decrypted .hmempkg payload is invalid JSON: {e}"))
    })?;

    // Verify canonical manifest SHA-256.
    let manifest_value = serde_json::to_value(&payload.manifest)
        .map_err(|e| HmemError::Serialization(e.to_string()))?;
    let manifest_sha = sha256_hex(&canonical_json_bytes(&manifest_value));
    if !constant_time_eq(manifest_sha.as_bytes(), header.manifest_sha256.as_bytes()) {
        return Err(HmemError::CheckpointTamper(
            "content-addressed manifest SHA-256 mismatch".to_string(),
        ));
    }

    // Verify tenant consistency across header, payload, and expected caller tenant.
    payload.tenant.validate()?;
    if !constant_time_eq(
        payload.tenant.digest().as_bytes(),
        header.tenant_digest.as_bytes(),
    ) {
        return Err(HmemError::CheckpointTamper(
            "payload tenant disagrees with authenticated header tenant_digest".to_string(),
        ));
    }
    if let Some(tenant) = expected_tenant {
        if &payload.tenant != tenant {
            return Err(HmemError::CheckpointTenantMismatch(format!(
                "cross-tenant .hmempkg rejected: payload tenant {} != target {}",
                payload.tenant.tenant_key(),
                tenant.tenant_key()
            )));
        }
    }

    // Verify per-item content-addressed SHA-256 hashes.
    if payload.memories.len() != payload.manifest.memory_hashes.len()
        || payload.skills.len() != payload.manifest.skill_hashes.len()
    {
        return Err(HmemError::CheckpointTamper(
            "record count disagrees with content-addressed manifest".to_string(),
        ));
    }
    for mem in &payload.memories {
        let Some(expected_hash) = payload.manifest.memory_hashes.get(&mem.entry_id) else {
            return Err(HmemError::CheckpointTamper(format!(
                "memory '{}' missing from content-addressed manifest",
                mem.entry_id
            )));
        };
        if !constant_time_eq(
            mem.compute_content_sha256().as_bytes(),
            expected_hash.as_bytes(),
        ) {
            return Err(HmemError::CheckpointTamper(format!(
                "memory '{}' failed content SHA-256 verification",
                mem.entry_id
            )));
        }
    }
    for skill in &payload.skills {
        let Some(expected_hash) = payload.manifest.skill_hashes.get(&skill.skill_id) else {
            return Err(HmemError::CheckpointTamper(format!(
                "skill '{}' missing from content-addressed manifest",
                skill.skill_id
            )));
        };
        if !constant_time_eq(
            skill.compute_content_sha256().as_bytes(),
            expected_hash.as_bytes(),
        ) {
            return Err(HmemError::CheckpointTamper(format!(
                "skill '{}' failed content SHA-256 verification",
                skill.skill_id
            )));
        }
    }

    Ok((header, payload))
}

/// Inspect a `.hmempkg` byte buffer (header-only if `key_material` is `None`, or full
/// AES-256-GCM decryption + content-addressed manifest verification if `Some`).
pub fn inspect_hmempkg_bytes(
    raw: &[u8],
    key_material: Option<&HmemPkgKeyMaterial>,
    expected_tenant: Option<&TenantIdentity>,
) -> Result<HmemPkgInspection, HmemError> {
    let package_sha256 = sha256_hex(raw);
    let (header, manifest, verified_decrypt) = if let Some(km) = key_material {
        let (h, p) = decrypt_and_verify_bytes(raw, km, expected_tenant)?;
        (h, Some(p.manifest), true)
    } else {
        let (h, _, _) = parse_container(raw)?;
        if let Some(tenant) = expected_tenant {
            if !constant_time_eq(h.tenant_digest.as_bytes(), tenant.digest().as_bytes()) {
                return Err(HmemError::CheckpointTenantMismatch(
                    "cross-tenant inspect rejected: package tenant_digest mismatch".to_string(),
                ));
            }
        }
        (h, None, false)
    };

    Ok(HmemPkgInspection {
        format_version: header.format_version,
        cipher: header.cipher,
        kdf: header.kdf,
        org_id: header.org_id,
        scope: header.scope,
        project_id: header.project_id,
        tenant_digest: header.tenant_digest,
        version: header.version,
        parent_version: header.parent_version,
        manifest_sha256: header.manifest_sha256,
        payload_sha256: header.payload_sha256,
        package_sha256,
        safety_policy_digest: header.safety_policy_digest,
        version_id: header.version_id,
        entry_count: header.entry_count,
        skill_count: header.skill_count,
        version_count: header.version_count,
        created_at: header.created_at,
        verified_decrypt,
        manifest,
    })
}

/// Verify and import an encrypted `.hmempkg` byte buffer into `store` for `tenant`.
///
/// Fails closed with ZERO state mutation on any key, tamper, manifest, or tenant mismatch.
pub fn decode_and_import_hmempkg_bytes(
    store: &Hmem2Store,
    tenant: &TenantIdentity,
    raw: &[u8],
    key_material: &HmemPkgKeyMaterial,
    replace: bool,
    actor: &str,
) -> Result<VersionSnapshot, HmemError> {
    let (header, payload) = decrypt_and_verify_bytes(raw, key_material, Some(tenant))?;
    store.replace_tenant_state_from_import(
        tenant,
        payload.memories,
        payload.skills,
        replace,
        actor,
        &format!("checkpoint_import:{}", &header.manifest_sha256[..12]),
    )
}

/// Export an encrypted `.hmempkg` checkpoint atomically to disk.
pub fn export_hmempkg(
    store: &Hmem2Store,
    tenant: &TenantIdentity,
    scope_filter: Option<HmemScope>,
    output_path: impl AsRef<Path>,
    key_material: &HmemPkgKeyMaterial,
    parent_manifest_sha256: Option<String>,
) -> Result<HmemPkgInspection, HmemError> {
    let (raw, inspection) = encode_hmempkg_bytes(
        store,
        tenant,
        scope_filter,
        key_material,
        parent_manifest_sha256,
    )?;
    let out = output_path.as_ref();
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| HmemError::Io(format!("create_dir_all failed: {e}")))?;
    }
    let tmp = out.with_extension(format!("hmempkg.tmp.{}", Uuid::new_v4().simple()));
    fs::write(&tmp, &raw).map_err(|e| HmemError::Io(format!("write .hmempkg tmp failed: {e}")))?;
    fs::rename(&tmp, out).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        HmemError::Io(format!("atomic rename .hmempkg failed: {e}"))
    })?;
    Ok(inspection)
}

/// Inspect a `.hmempkg` checkpoint file on disk.
pub fn inspect_hmempkg(
    package_path: impl AsRef<Path>,
    key_material: Option<&HmemPkgKeyMaterial>,
    expected_tenant: Option<&TenantIdentity>,
) -> Result<HmemPkgInspection, HmemError> {
    let raw = fs::read(package_path.as_ref())
        .map_err(|e| HmemError::Io(format!("read .hmempkg failed: {e}")))?;
    inspect_hmempkg_bytes(&raw, key_material, expected_tenant)
}

/// Verify and import an encrypted `.hmempkg` checkpoint file from disk into `store`.
pub fn import_hmempkg(
    store: &Hmem2Store,
    tenant: &TenantIdentity,
    package_path: impl AsRef<Path>,
    key_material: &HmemPkgKeyMaterial,
    replace: bool,
    actor: &str,
) -> Result<VersionSnapshot, HmemError> {
    let raw = fs::read(package_path.as_ref())
        .map_err(|e| HmemError::Io(format!("read .hmempkg failed: {e}")))?;
    decode_and_import_hmempkg_bytes(store, tenant, &raw, key_material, replace, actor)
}
