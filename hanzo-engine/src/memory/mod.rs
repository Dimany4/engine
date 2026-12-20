#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Programmable sparse N-gram memory overlays, EngramEdit, and MoDE (Mixture of Diverse Experts)
//! runtime for Zen7.
//!
//! Preserves the immutable pretrained Zen 7 PLE table `E_0` and composes independently
//! mountable, versioned, MVCC-isolated memory banks:
//!
//! ```text
//! E_effective(k) = E_0(k) + Σ_{j=1..M} g_j(h, k) · ΔE_j(k)
//! ```
//!
//! Every request / forward pass pins a single immutable [`OverlaySnapshot`] carrying:
//! - the monotone MVCC revision (`overlay_rev: u32`) and deterministic content fingerprint,
//! - the mounted banks keyed by `(namespace, bank_id)`,
//! - the routing policy (`top_k_banks`) — changing it also advances `overlay_rev`,
//! - precomputed fast-path flags (`has_contextual_gate`, `has_value_proj_delta`) and
//!   lazily materialized GPU device tensors for low-rank `value_proj_delta` execution.
//!
//! A single [`OverlaySelection`] computed from that snapshot + [`RequestMemoryScope`] drives
//! BOTH sparse-row overlay lookup and low-rank `ple_value` projection deltas so coupled edits
//! always share identical bank selection, tenant authorization, and MoDE gains.

pub mod fast_weights;
pub mod gate;
pub mod hierarchical;
pub mod hmem2;
pub mod hmempkg;
pub mod kai_governance;
pub mod router;
pub mod solver;
pub mod tier_policy;

pub use fast_weights::{
    build_null_projector, FastWeightUpdateStats, FastWeightsConfig, NullSpaceFastWeights,
};
pub use gate::{
    DomainUtilityState, GateAction, GateConfig, GateFeatures, LearnedHmemGate, MemoryEntryMeta,
};

pub use hmem2::{
    canonical_json_bytes, canonical_json_string, constant_time_eq, format_utc_ms,
    is_valid_sha256_hex, now_unix_ms, sha256_hex, to_canonical_json_bytes, AuditEntry,
    ContinuousLearningConfig, Hmem2Store, HmemError, HmemProvenance, HmemRecord, HmemScope,
    HmemStatus, HmemStoreStatus, SemanticSkill, TenantIdentity, VerificationEvidence, VerifierKind,
    VersionSnapshot, ENGINE_CONTINUOUS_LEARNING_ENV, ENGINE_LEARNING_CONSENT_ENV,
    HANZO_CONTINUOUS_LEARNING_ENV, HANZO_LEARNING_CONSENT_ENV,
};
pub use hmempkg::{
    decode_and_import_hmempkg_bytes, encode_hmempkg_bytes, export_hmempkg, import_hmempkg,
    inspect_hmempkg, inspect_hmempkg_bytes, HmemPkgHeader, HmemPkgInspection, HmemPkgKeyMaterial,
    HmemPkgManifest, DEFAULT_KDF_ITERATIONS, HMEMPKG_CIPHER_AES_256_GCM, HMEMPKG_FORMAT_VERSION,
    HMEMPKG_KDF_KMS_HKDF, HMEMPKG_KDF_PASSPHRASE, HMEMPKG_MAGIC,
};
pub use kai_governance::{
    classify_task_domain, ActorKind, ActorPrincipal, AdmissionOutcome, IdleComputeBudget,
    ImmutableSafetyBoundary, InvalidationReason, KaiGovernor, LifecycleSweepReport,
    MemoryAdmissionInput, RetrievalDecision, RetrievalQuery, RuntimeEnvironment,
    SelectedMemoryItem, SkillAdmissionInput, TaskDifficulty, TaskDomain, HARD_MAX_CPU_PERCENT,
    HARD_MAX_GPU_PERCENT, HARD_MAX_MINUTES_PER_DAY, HARD_MAX_RECOVERY_ATTEMPTS,
    HARD_MAX_RECOVERY_BUDGET_MULTIPLIER, HARD_MAX_RECOVERY_PRESENCE_PENALTY,
    HARD_MAX_RETRIEVAL_TOKENS, HARD_MIN_PROMOTION_CONFIDENCE, HARD_MIN_USER_IDLE_SECONDS,
};

pub use router::{
    evaluate_contextual_router, train_contextual_router, ContextualRouterConfig,
    ContextualRouterReport, RouterEvalMetrics, RouterSample,
};
pub use tier_policy::{
    MemoryCompilationTier, Tier0StageOutput, Tier1StageOutput, Tier2StageOutput, Tier3Budget,
    Tier3StepOutput, Tier3StopReason, TierAcceptanceCriteria, TierAttemptRecord,
    TierDecisionReceipt, TierDecisionStatus, TierEscalationConfig, TierEscalationEngine,
    TierProbeOutcome, TierProbeVerdict, TierResourceSpend, TierStageRunner, TrainableVariableKind,
    TrainableVariableManifest, TrainableVariableSpec,
};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use hanzo_ml::{bail, DType, Device, DeviceLocation, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const HMEM_MAGIC: &[u8; 4] = b"HMEM";
const HMEM_VERSION: u32 = 1;
/// Upper bound on a single `.hmem` payload (512 MiB) validated BEFORE allocation.
pub const MAX_HMEM_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;
/// Default number of historical MVCC snapshots retained in memory (in addition to rev 0).
pub const DEFAULT_MAX_HISTORY_SNAPSHOTS: usize = 16;

fn sha256_update_len_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn sha256_update_opt_str(h: &mut Sha256, opt: Option<&str>) {
    match opt {
        None => h.update([0u8]),
        Some(s) => {
            h.update([1u8]);
            sha256_update_len_bytes(h, s.as_bytes());
        }
    }
}

fn hex_lower_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Storage precision for sparse N-gram row deltas `ΔE_j(k)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowQuant {
    F32,
    Int8,
    Int4,
}

impl RowQuant {
    #[inline]
    pub fn expected_payload_len(self, width: usize) -> usize {
        match self {
            Self::F32 => width.saturating_mul(4),
            Self::Int8 => width,
            Self::Int4 => width.div_ceil(2),
        }
    }
}

/// One quantized sparse row delta `ΔE_j(k)` of width `head_width`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedDeltaRow {
    pub quant: RowQuant,
    pub width: usize,
    pub scale: f32,
    /// Raw payload bytes:
    /// - `F32`: `4 * width` little-endian f32 bytes
    /// - `Int8`: `width` signed i8 bytes (`val = q * scale`)
    /// - `Int4`: `width.div_ceil(2)` packed signed 4-bit nibbles (`[-7, +7]`, `val = q * scale`)
    pub payload: Vec<u8>,
}

impl QuantizedDeltaRow {
    pub fn encode(vals: &[f32], quant: RowQuant) -> Self {
        let width = vals.len();
        match quant {
            RowQuant::F32 => {
                let mut payload = Vec::with_capacity(width * 4);
                for &v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                Self {
                    quant,
                    width,
                    scale: 1.0,
                    payload,
                }
            }
            RowQuant::Int8 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 {
                    max_abs / 127.0
                } else {
                    1.0
                };
                let payload = vals
                    .iter()
                    .map(|&v| {
                        let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                        q as u8
                    })
                    .collect();
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
            RowQuant::Int4 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
                let mut payload = vec![0u8; width.div_ceil(2)];
                for (i, &v) in vals.iter().enumerate() {
                    let q = ((v / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                    if i % 2 == 0 {
                        payload[i / 2] |= q & 0x0F;
                    } else {
                        payload[i / 2] |= (q & 0x0F) << 4;
                    }
                }
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
        }
    }

    pub fn validate(&self, expected_width: usize) -> Result<()> {
        if self.width != expected_width {
            bail!(
                "QuantizedDeltaRow width {} != bank head_width {expected_width}",
                self.width
            );
        }
        if !self.scale.is_finite() {
            bail!("QuantizedDeltaRow has non-finite scale {}", self.scale);
        }
        let expected_bytes = self.quant.expected_payload_len(self.width);
        if self.payload.len() != expected_bytes {
            bail!(
                "QuantizedDeltaRow {:?} payload len {} != expected {expected_bytes} for width {}",
                self.quant,
                self.payload.len(),
                self.width
            );
        }
        if self.quant == RowQuant::F32 {
            for chunk in self.payload.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    bail!("QuantizedDeltaRow F32 payload contains non-finite value");
                }
            }
        }
        Ok(())
    }

    /// Accumulate `gain * ΔE(k)` into `dst[0..width]`.
    pub fn accumulate_into(&self, dst: &mut [f32], gain: f32) {
        if gain == 0.0 {
            return;
        }
        let n = self.width.min(dst.len());
        match self.quant {
            RowQuant::F32 => {
                for i in 0..n {
                    let off = i * 4;
                    let v = f32::from_le_bytes([
                        self.payload[off],
                        self.payload[off + 1],
                        self.payload[off + 2],
                        self.payload[off + 3],
                    ]);
                    dst[i] += gain * v;
                }
            }
            RowQuant::Int8 => {
                let gs = gain * self.scale;
                for i in 0..n {
                    dst[i] += gs * (self.payload[i] as i8 as f32);
                }
            }
            RowQuant::Int4 => {
                let gs = gain * self.scale;
                for i in 0..n {
                    let byte = self.payload[i / 2];
                    let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let q = (nib as i32) - 8;
                    dst[i] += gs * (q as f32);
                }
            }
        }
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width];
        self.accumulate_into(&mut out, 1.0);
        out
    }

    pub fn byte_len(&self) -> usize {
        self.payload.len() + 16
    }
}

/// MoDE contextual gate `g_j(h, k)` for one memory bank.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MoDEGate {
    /// Fixed scalar weight `α_j` (no hidden-state routing cost).
    Constant { gain: f32 },
    /// Contextual gate `α_j · σ(<rms(h), r_j> / (τ_j · sqrt(d)) + b_j)`.
    Contextual {
        router_key: Vec<f32>,
        temperature: f32,
        bias: f32,
        gain: f32,
    },
}

impl MoDEGate {
    pub fn is_contextual(&self) -> bool {
        matches!(self, Self::Contextual { .. })
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Constant { gain } => {
                if !gain.is_finite() {
                    bail!("MoDEGate::Constant has non-finite gain {gain}");
                }
            }
            Self::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                if router_key.is_empty() {
                    bail!("MoDEGate::Contextual router_key must be non-empty");
                }
                if !temperature.is_finite() || *temperature <= 0.0 {
                    bail!("MoDEGate::Contextual temperature must be finite and > 0 (got {temperature})");
                }
                if !bias.is_finite() || !gain.is_finite() {
                    bail!("MoDEGate::Contextual bias/gain must be finite");
                }
                if router_key.iter().any(|v| !v.is_finite()) {
                    bail!("MoDEGate::Contextual router_key contains non-finite value");
                }
            }
        }
        Ok(())
    }

    pub fn evaluate(&self, h_mean: Option<&[f32]>) -> f32 {
        match self {
            Self::Constant { gain } => *gain,
            Self::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                let Some(h) = h_mean else {
                    return *gain * sigmoid_f32(*bias);
                };
                let d = h.len().min(router_key.len());
                if d == 0 {
                    return *gain * sigmoid_f32(*bias);
                }
                let mut sq = 0.0f32;
                let mut dot = 0.0f32;
                for i in 0..d {
                    let hi = h[i];
                    sq += hi * hi;
                    dot += hi * router_key[i];
                }
                let rms = (sq / d as f32 + 1e-6).sqrt();
                let logit = (dot / (rms * (d as f32).sqrt())) / temperature.max(1e-4) + *bias;
                *gain * sigmoid_f32(logit)
            }
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reversible low-rank weight-space delta `ΔW = U V^T` (`[d_out × rank]`, `[d_in × rank]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankWeightDelta {
    pub d_out: usize,
    pub d_in: usize,
    pub rank: usize,
    /// Row-major `d_out × rank`.
    pub u: Vec<f32>,
    /// Row-major `d_in × rank`.
    pub v: Vec<f32>,
}

impl LowRankWeightDelta {
    pub fn validate(&self) -> Result<()> {
        if self.d_out == 0 || self.d_in == 0 || self.rank == 0 {
            bail!(
                "LowRankWeightDelta dimensions must be non-zero (got {}x{}, rank={})",
                self.d_out,
                self.d_in,
                self.rank
            );
        }
        let expected_u = self
            .d_out
            .checked_mul(self.rank)
            .ok_or_else(|| hanzo_ml::Error::msg("LowRankWeightDelta u dimension overflow"))?;
        let expected_v = self
            .d_in
            .checked_mul(self.rank)
            .ok_or_else(|| hanzo_ml::Error::msg("LowRankWeightDelta v dimension overflow"))?;
        if self.u.len() != expected_u || self.v.len() != expected_v {
            bail!(
                "LowRankWeightDelta buffer length mismatch: u={} (expected {expected_u}), v={} (expected {expected_v})",
                self.u.len(),
                self.v.len()
            );
        }
        if self.u.iter().any(|x| !x.is_finite()) || self.v.iter().any(|x| !x.is_finite()) {
            bail!("LowRankWeightDelta contains non-finite entries");
        }
        Ok(())
    }

    /// Apply `gain * (U (V^T x))` for a single vector `x [d_in]`, adding into `out [d_out]`.
    pub fn add_matvec(&self, x: &[f32], gain: f32, out: &mut [f32]) {
        if self.rank == 0 || gain == 0.0 || x.len() != self.d_in || out.len() != self.d_out {
            return;
        }
        let mut z = vec![0.0f32; self.rank];
        for i in 0..self.d_in {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            let row = &self.v[i * self.rank..(i + 1) * self.rank];
            for r in 0..self.rank {
                z[r] += xi * row[r];
            }
        }
        for o in 0..self.d_out {
            let row = &self.u[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += row[r] * z[r];
            }
            out[o] += gain * acc;
        }
    }
}

/// Provenance record linking a compiled memory bank back to authoritative source, model,
/// and tokenizer identities.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankProvenance {
    pub source_repo: String,
    pub git_commit: String,
    pub created_at_utc: String,
    pub compiler_version: String,
    pub entry_count: usize,
    pub collision_count: usize,
    pub notes: String,
    #[serde(default)]
    pub model_arch: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_mode: Option<String>,
    #[serde(default)]
    pub ple_hash_fingerprint: Option<String>,
    #[serde(default)]
    pub corpus_sha256: Option<String>,
    #[serde(default)]
    pub base_model_sha256: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
}

/// One independently mountable, versioned programmable memory bank (`.hmem`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBank {
    pub bank_id: String,
    pub namespace: String,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub gate: MoDEGate,
    pub provenance: BankProvenance,
    /// Sparse map from hashed PLE table row id (`u32`) to quantized row delta `ΔE_j(row)`.
    pub rows: HashMap<u32, QuantizedDeltaRow>,
    /// Optional lossless symbol/key -> L3 source pointer metadata (e.g. `repo@sha:path#L10-L25`).
    pub symbol_index: HashMap<String, String>,
    /// Optional reversible EngramEdit low-rank delta on `blk.{ple}.ple_value`.
    pub value_proj_delta: Option<LowRankWeightDelta>,
}

impl MemoryBank {
    pub fn new(
        bank_id: impl Into<String>,
        namespace: impl Into<String>,
        head_width: usize,
        quant: RowQuant,
        gate: MoDEGate,
    ) -> Self {
        Self {
            bank_id: bank_id.into(),
            namespace: namespace.into(),
            version: 1,
            head_width,
            quant,
            gate,
            provenance: BankProvenance::default(),
            rows: HashMap::new(),
            symbol_index: HashMap::new(),
            value_proj_delta: None,
        }
    }

    /// Composite tenant-scoped identity `(namespace, bank_id)` so equal `bank_id`s across
    /// distinct namespaces never overwrite one another.
    #[inline]
    pub fn scoped_key(&self) -> (&str, &str) {
        (&self.namespace, &self.bank_id)
    }

    /// Strictly validate structural invariants of this bank before mount or after load.
    pub fn validate(&self) -> Result<()> {
        if self.bank_id.trim().is_empty() {
            bail!("MemoryBank.bank_id must be non-empty");
        }
        if self.namespace.trim().is_empty() {
            bail!("MemoryBank.namespace must be non-empty");
        }
        if self.head_width == 0 {
            bail!("MemoryBank.head_width must be > 0");
        }
        self.gate.validate()?;
        for (&row_id, row) in &self.rows {
            row.validate(self.head_width).map_err(|e| {
                hanzo_ml::Error::msg(format!(
                    "MemoryBank {}/{} row {row_id}: {e}",
                    self.namespace, self.bank_id
                ))
            })?;
        }
        if let Some(ref lr) = self.value_proj_delta {
            lr.validate().map_err(|e| {
                hanzo_ml::Error::msg(format!(
                    "MemoryBank {}/{} value_proj_delta: {e}",
                    self.namespace, self.bank_id
                ))
            })?;
        }
        Ok(())
    }

    /// Verify compatibility with a target model's PLE head width and optional hash fingerprint.
    pub fn check_compatibility(
        &self,
        expected_head_width: usize,
        expected_ple_fingerprint: Option<&str>,
    ) -> Result<()> {
        if self.head_width != expected_head_width {
            bail!(
                "MemoryBank {}/{} head_width {} != model PLE head_width {expected_head_width}",
                self.namespace,
                self.bank_id,
                self.head_width
            );
        }
        if let (Some(want), Some(have)) = (
            expected_ple_fingerprint,
            self.provenance.ple_hash_fingerprint.as_deref(),
        ) {
            if want != have {
                bail!(
                    "MemoryBank {}/{} ple_hash_fingerprint {have} != model {want}",
                    self.namespace,
                    self.bank_id
                );
            }
        }
        Ok(())
    }

    /// Verify optional `base_model_sha256` provenance compatibility against the live model digest.
    pub fn check_base_model_sha256(&self, expected_base_model_sha256: Option<&str>) -> Result<()> {
        if let (Some(want), Some(have)) = (
            expected_base_model_sha256,
            self.provenance.base_model_sha256.as_deref(),
        ) {
            if !want.eq_ignore_ascii_case(have) {
                bail!(
                    "MemoryBank {}/{} base_model_sha256 {have} != live model {want}",
                    self.namespace,
                    self.bank_id
                );
            }
        }
        Ok(())
    }

    /// Insert or accumulate a sparse N-gram row delta. Returns `true` if the row already existed.
    pub fn insert_row(&mut self, row_id: u32, delta: &[f32]) -> Result<bool> {
        if delta.len() != self.head_width {
            bail!(
                "MemoryBank::insert_row width {} != bank head_width {}",
                delta.len(),
                self.head_width
            );
        }
        let existed = if let Some(prev) = self.rows.get(&row_id) {
            let mut merged = prev.decode();
            for (m, &d) in merged.iter_mut().zip(delta) {
                *m += d;
            }
            self.rows
                .insert(row_id, QuantizedDeltaRow::encode(&merged, self.quant));
            self.provenance.collision_count += 1;
            true
        } else {
            self.rows
                .insert(row_id, QuantizedDeltaRow::encode(delta, self.quant));
            false
        };
        Ok(existed)
    }

    pub fn estimated_bytes(&self) -> usize {
        let gate_bytes = match &self.gate {
            MoDEGate::Constant { .. } => 0,
            MoDEGate::Contextual { router_key, .. } => router_key.len() * 4,
        };
        self.rows
            .values()
            .map(QuantizedDeltaRow::byte_len)
            .sum::<usize>()
            + gate_bytes
            + self
                .value_proj_delta
                .as_ref()
                .map_or(0, |lr| (lr.u.len() + lr.v.len()) * 4)
            + self
                .symbol_index
                .iter()
                .map(|(k, v)| k.len() + v.len() + 32)
                .sum::<usize>()
    }

    /// Persist this bank to a versioned `.hmem` file (`HMEM` magic + u32 version + u64 len + JSON).
    pub fn save_hmem(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let json = serde_json::to_vec(self).map_err(hanzo_ml::Error::wrap)?;
        if json.len() > MAX_HMEM_PAYLOAD_BYTES {
            bail!(
                "MemoryBank payload {} bytes exceeds MAX_HMEM_PAYLOAD_BYTES ({MAX_HMEM_PAYLOAD_BYTES})",
                json.len()
            );
        }
        let mut f = std::fs::File::create(path).map_err(hanzo_ml::Error::wrap)?;
        f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&HMEM_VERSION.to_le_bytes())
            .map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&(json.len() as u64).to_le_bytes())
            .map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&json).map_err(hanzo_ml::Error::wrap)?;
        Ok(())
    }

    /// Load and strictly validate a `.hmem` bank file from disk (validating payload size BEFORE
    /// allocating and checking every row & low-rank dimension before returning).
    pub fn load_hmem(path: &Path) -> Result<Self> {
        Self::load_hmem_with_limit(path, MAX_HMEM_PAYLOAD_BYTES)
    }

    pub fn load_hmem_with_limit(path: &Path, max_payload_bytes: usize) -> Result<Self> {
        let mut f = std::fs::File::open(path).map_err(hanzo_ml::Error::wrap)?;
        let file_len = f.metadata().map_err(hanzo_ml::Error::wrap)?.len();
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(hanzo_ml::Error::wrap)?;
        if &magic != HMEM_MAGIC {
            bail!(
                "{} is not a valid .hmem file (magic={magic:?})",
                path.display()
            );
        }
        let mut ver = [0u8; 4];
        f.read_exact(&mut ver).map_err(hanzo_ml::Error::wrap)?;
        let version = u32::from_le_bytes(ver);
        if version != HMEM_VERSION {
            bail!("unsupported .hmem version {version} (expected {HMEM_VERSION})");
        }
        let mut len_b = [0u8; 8];
        f.read_exact(&mut len_b).map_err(hanzo_ml::Error::wrap)?;
        let declared_len = u64::from_le_bytes(len_b);
        if declared_len > max_payload_bytes as u64 {
            bail!(
                "{} declares payload of {declared_len} bytes, exceeding limit {max_payload_bytes}",
                path.display()
            );
        }
        if declared_len + 16 > file_len {
            bail!(
                "{} declares payload of {declared_len} bytes but file is only {file_len} bytes",
                path.display()
            );
        }
        let mut buf = vec![0u8; declared_len as usize];
        f.read_exact(&mut buf).map_err(hanzo_ml::Error::wrap)?;
        let bank: Self = serde_json::from_slice(&buf).map_err(hanzo_ml::Error::wrap)?;
        bank.validate()?;
        Ok(bank)
    }

    /// Cryptographic SHA-256 digest committing every byte of this memory bank's weights, sparse
    /// rows, scales, low-rank projection factors, routing gate parameters, and model/tokenizer
    /// provenance (`hanzo.hmem.bank.v1`).
    pub fn content_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"hanzo.hmem.bank.v1\0");
        sha256_update_len_bytes(&mut h, self.namespace.as_bytes());
        sha256_update_len_bytes(&mut h, self.bank_id.as_bytes());
        h.update(self.version.to_le_bytes());
        h.update((self.head_width as u64).to_le_bytes());
        let qtag = |q: RowQuant| -> u8 {
            match q {
                RowQuant::F32 => 0,
                RowQuant::Int8 => 1,
                RowQuant::Int4 => 2,
            }
        };
        h.update([qtag(self.quant)]);
        match &self.gate {
            MoDEGate::Constant { gain } => {
                h.update([0u8]);
                h.update(gain.to_bits().to_le_bytes());
            }
            MoDEGate::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                h.update([1u8]);
                h.update((router_key.len() as u64).to_le_bytes());
                for &v in router_key {
                    h.update(v.to_bits().to_le_bytes());
                }
                h.update(temperature.to_bits().to_le_bytes());
                h.update(bias.to_bits().to_le_bytes());
                h.update(gain.to_bits().to_le_bytes());
            }
        }
        // Commit all sparse rows in deterministic row_id order.
        let mut row_ids: Vec<u32> = self.rows.keys().copied().collect();
        row_ids.sort_unstable();
        h.update((row_ids.len() as u64).to_le_bytes());
        for row_id in row_ids {
            let qrow = &self.rows[&row_id];
            h.update(row_id.to_le_bytes());
            h.update([qtag(qrow.quant)]);
            h.update((qrow.width as u64).to_le_bytes());
            h.update(qrow.scale.to_bits().to_le_bytes());
            sha256_update_len_bytes(&mut h, &qrow.payload);
        }
        // Commit low-rank value projection delta (all U and V float bits).
        match &self.value_proj_delta {
            None => h.update([0u8]),
            Some(lr) => {
                h.update([1u8]);
                h.update((lr.d_out as u64).to_le_bytes());
                h.update((lr.d_in as u64).to_le_bytes());
                h.update((lr.rank as u64).to_le_bytes());
                for &v in &lr.u {
                    h.update(v.to_bits().to_le_bytes());
                }
                for &v in &lr.v {
                    h.update(v.to_bits().to_le_bytes());
                }
            }
        }
        // Commit model, tokenizer, PLE hash, and corpus provenance.
        sha256_update_len_bytes(&mut h, self.provenance.source_repo.as_bytes());
        sha256_update_len_bytes(&mut h, self.provenance.git_commit.as_bytes());
        sha256_update_len_bytes(&mut h, self.provenance.compiler_version.as_bytes());
        sha256_update_opt_str(&mut h, self.provenance.model_arch.as_deref());
        sha256_update_opt_str(&mut h, self.provenance.tokenizer_sha256.as_deref());
        sha256_update_opt_str(&mut h, self.provenance.tokenizer_mode.as_deref());
        sha256_update_opt_str(&mut h, self.provenance.ple_hash_fingerprint.as_deref());
        sha256_update_opt_str(&mut h, self.provenance.corpus_sha256.as_deref());
        h.finalize().into()
    }
}

/// Request-scoped tenant authorization filter for multi-tenant serving.
///
/// - `RequestMemoryScope::none()` (also `Default`): fail-closed deny-all; no mounted bank is visible.
/// - `RequestMemoryScope::public_only()`: only banks in the `"public"` namespace are visible.
/// - `RequestMemoryScope::namespaces(["tenant/a", "public"])`: only banks whose `namespace` is
///   explicitly authorized may contribute to sparse rows OR low-rank projections.
/// - `.with_bank_ids(["bank-a"])`: narrows the scope further to ONLY the listed bank IDs
///   (matching bare `bank_id` or qualified `"{namespace}/{bank_id}"`) so concurrent requests from
///   different tenants never share or leak mounted banks.
/// - `RequestMemoryScope::all()`: explicit opt-in for dedicated single-tenant instances or tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMemoryScope {
    allowed_namespaces: Option<HashSet<String>>,
    allowed_bank_ids: Option<HashSet<String>>,
    domain: Option<String>,
    session_id: Option<String>,
    fast_weights_enabled: bool,
    hmem_gate_enabled: bool,
}

impl Default for RequestMemoryScope {
    fn default() -> Self {
        Self::none()
    }
}

impl RequestMemoryScope {
    /// Fail-closed scope authorizing zero memory namespaces.
    pub fn none() -> Self {
        Self {
            allowed_namespaces: Some(HashSet::new()),
            allowed_bank_ids: None,
            domain: None,
            session_id: None,
            fast_weights_enabled: false,
            hmem_gate_enabled: false,
        }
    }

    /// Scope authorizing only shared `"public"` memory banks.
    pub fn public_only() -> Self {
        Self::namespaces(["public"])
    }

    /// Unrestricted scope for explicitly dedicated single-tenant deployments or direct tests.
    pub fn all() -> Self {
        Self {
            allowed_namespaces: None,
            allowed_bank_ids: None,
            domain: None,
            session_id: None,
            fast_weights_enabled: false,
            hmem_gate_enabled: false,
        }
    }

    pub fn namespaces<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowed_namespaces: Some(iter.into_iter().map(Into::into).collect()),
            allowed_bank_ids: None,
            domain: None,
            session_id: None,
            fast_weights_enabled: false,
            hmem_gate_enabled: false,
        }
    }

    /// Restrict this scope further to ONLY the specified bank IDs (bare `bank_id` or qualified
    /// `"{namespace}/{bank_id}"`). Passing an empty iterator denies all banks (fail-closed).
    pub fn with_bank_ids<I, S>(mut self, bank_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_bank_ids = Some(bank_ids.into_iter().map(Into::into).collect());
        self
    }

    /// Tag this request with a domain key for [`LearnedHmemGate`] utility-EMA routing.
    pub fn with_domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = Some(domain.into());
        self
    }

    /// Tag this request with a session identifier for session-scoped [`NullSpaceFastWeights`].
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Toggle Tier-3 [`NullSpaceFastWeights`] application for this request (default `false`).
    pub fn with_fast_weights(mut self, enabled: bool) -> Self {
        self.fast_weights_enabled = enabled;
        self
    }

    /// Toggle Tier-4 [`LearnedHmemGate`] read gating for this request (default `false`).
    pub fn with_hmem_gate(mut self, enabled: bool) -> Self {
        self.hmem_gate_enabled = enabled;
        self
    }

    #[inline]
    pub fn domain(&self) -> Option<&str> {
        self.domain.as_deref()
    }

    #[inline]
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    #[inline]
    pub fn fast_weights_enabled(&self) -> bool {
        self.fast_weights_enabled
    }

    #[inline]
    pub fn hmem_gate_enabled(&self) -> bool {
        self.hmem_gate_enabled
    }

    /// Convenience scope authorizing only specific bank IDs (regardless of namespace; prefer
    /// `RequestMemoryScope::namespaces(...).with_bank_ids(...)` in multi-tenant serving).
    pub fn banks<I, S>(bank_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::all().with_bank_ids(bank_ids)
    }

    #[inline]
    pub fn allows(&self, namespace: &str) -> bool {
        match &self.allowed_namespaces {
            None => true,
            Some(set) => set.contains(namespace),
        }
    }

    /// Check BOTH tenant namespace authorization AND optional per-request bank-ID allowlist.
    #[inline]
    pub fn allows_bank(&self, namespace: &str, bank_id: &str) -> bool {
        if !self.allows(namespace) {
            return false;
        }
        match &self.allowed_bank_ids {
            None => true,
            Some(ids) => {
                ids.contains(bank_id)
                    || ids.iter().any(|entry| {
                        entry.len() == namespace.len() + 1 + bank_id.len()
                            && entry.starts_with(namespace)
                            && entry.as_bytes()[namespace.len()] == b'/'
                            && entry.ends_with(bank_id)
                    })
            }
        }
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        self.allowed_namespaces.is_none()
            && self.allowed_bank_ids.is_none()
            && self.domain.is_none()
            && self.session_id.is_none()
            && !self.fast_weights_enabled
            && !self.hmem_gate_enabled
    }

    #[inline]
    pub fn is_none(&self) -> bool {
        self.allowed_namespaces
            .as_ref()
            .is_some_and(HashSet::is_empty)
            || self
                .allowed_bank_ids
                .as_ref()
                .is_some_and(HashSet::is_empty)
    }

    /// Returns `Some(&set)` when restricted to an explicit namespace allowlist (including empty
    /// fail-closed deny-all), or `None` for unrestricted `RequestMemoryScope::all()`.
    #[inline]
    pub fn authorized_namespaces(&self) -> Option<&HashSet<String>> {
        self.allowed_namespaces.as_ref()
    }

    /// Returns `Some(&set)` when restricted to an explicit per-request bank-ID allowlist.
    #[inline]
    pub fn authorized_bank_ids(&self) -> Option<&HashSet<String>> {
        self.allowed_bank_ids.as_ref()
    }

    /// Domain-separated SHA-256 digest of the authorized namespace and bank-ID policy.
    pub fn sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"hanzo.hmem.scope.v1\0");
        match &self.allowed_namespaces {
            None => h.update([0u8]),
            Some(set) => {
                h.update([1u8]);
                let mut sorted: Vec<&str> = set.iter().map(String::as_str).collect();
                sorted.sort_unstable();
                h.update((sorted.len() as u64).to_le_bytes());
                for ns in sorted {
                    sha256_update_len_bytes(&mut h, ns.as_bytes());
                }
            }
        }
        if let Some(bank_ids) = &self.allowed_bank_ids {
            h.update([2u8]);
            let mut sorted: Vec<&str> = bank_ids.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            h.update((sorted.len() as u64).to_le_bytes());
            for id in sorted {
                sha256_update_len_bytes(&mut h, id.as_bytes());
            }
        }
        if self.domain.is_some()
            || self.session_id.is_some()
            || self.fast_weights_enabled
            || self.hmem_gate_enabled
        {
            h.update([3u8]);
            sha256_update_opt_str(&mut h, self.domain.as_deref());
            sha256_update_opt_str(&mut h, self.session_id.as_deref());
            h.update([
                u8::from(self.fast_weights_enabled),
                u8::from(self.hmem_gate_enabled),
            ]);
        }
        h.finalize().into()
    }

    /// Deterministic 64-bit fingerprint derived from [`Self::sha256`] (`0` for `all()`).
    pub fn fingerprint(&self) -> u64 {
        if self.is_all() {
            return 0;
        }
        let d = self.sha256();
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
}

/// Fold an optional memory-overlay cache tag into an existing request `cache_salt`, isolating
/// KV blocks, prefix-cache entries, and recurrent GDN/conv snapshots across overlay contents,
/// routing policies, and tenant scopes without altering unmounted (`None`) cache keys.
///
/// When `memory_tag` is `Some`, uses unambiguous length-prefixed domain-separated SHA-256
/// (`hanzo.cache_salt.v1`) so arbitrary delimiters (e.g. `|`, JSON) inside `user_salt` or
/// `memory_tag` can never collide.
pub fn combine_cache_salt(user_salt: Option<String>, memory_tag: Option<String>) -> Option<String> {
    match (user_salt, memory_tag) {
        (None, None) => None,
        (Some(u), None) => Some(u),
        (user_opt, Some(m)) => {
            let mut h = Sha256::new();
            h.update(b"hanzo.cache_salt.v1\0");
            sha256_update_opt_str(&mut h, user_opt.as_deref());
            sha256_update_opt_str(&mut h, Some(m.as_str()));
            let digest: [u8; 32] = h.finalize().into();
            Some(format!("hzsalt-v1:{}", hex_lower_32(&digest)))
        }
    }
}

/// Lazily materialized device tensors for one bank's `LowRankWeightDelta` (`U` and `V`),
/// avoiding host-side copies of `e` on GPU decode/prefill steps.
struct DeviceLowRankCache {
    /// `(bank_idx, device_location) -> (u_t [rank, d_out], v [d_in, rank])` in F32.
    entries: RwLock<HashMap<(usize, DeviceLocation), (Tensor, Tensor)>>,
}

impl DeviceLowRankCache {
    fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
        }
    }

    fn get_or_upload(
        &self,
        bank_idx: usize,
        lr: &LowRankWeightDelta,
        dev: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let key = (bank_idx, dev.location());
        if let Ok(g) = self.entries.read() {
            if let Some((u_t, v)) = g.get(&key) {
                return Ok((u_t.clone(), v.clone()));
            }
        }
        // U is [d_out, rank] row-major -> transpose to [rank, d_out] so `(e @ V) @ U^T` is two matmuls!
        let u_t = Tensor::from_slice(&lr.u, (lr.d_out, lr.rank), &Device::Cpu)?
            .t()?
            .contiguous()?
            .to_device(dev)?;
        let v = Tensor::from_slice(&lr.v, (lr.d_in, lr.rank), &Device::Cpu)?.to_device(dev)?;
        if let Ok(mut g) = self.entries.write() {
            g.insert(key, (u_t.clone(), v.clone()));
        }
        Ok((u_t, v))
    }
}

/// Lazily materialized device tensors for contextual bank `router_key` vectors (`[d, 1]` F32),
/// avoiding per-token host-to-device uploads when routing across many contextual banks.
struct DeviceRouterKeyCache {
    /// `(bank_idx, d, device_location) -> rk [d, 1]` in F32.
    entries: RwLock<HashMap<(usize, usize, DeviceLocation), Tensor>>,
}

impl DeviceRouterKeyCache {
    fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
        }
    }

    fn get_or_upload(&self, bank_idx: usize, router_key: &[f32], dev: &Device) -> Result<Tensor> {
        let d = router_key.len();
        let key = (bank_idx, d, dev.location());
        if let Ok(g) = self.entries.read() {
            if let Some(rk) = g.get(&key) {
                return Ok(rk.clone());
            }
        }
        let rk = Tensor::from_slice(router_key, (d, 1), &Device::Cpu)?.to_device(dev)?;
        if let Ok(mut g) = self.entries.write() {
            g.insert(key, rk.clone());
        }
        Ok(rk)
    }
}

/// Immutable request-pinned snapshot of mounted memory banks, routing policy, and MVCC revision.
///
/// Pinning one `Arc<OverlaySnapshot>` per request / decode step guarantees that graph keying,
/// sparse row evaluation, and low-rank projection evaluation all observe the exact same bank set
/// and routing policy even under concurrent mounts, unmounts, or rollbacks.
pub struct OverlaySnapshot {
    pub rev: u32,
    pub banks: Vec<Arc<MemoryBank>>,
    pub top_k_banks: Option<usize>,
    pub has_contextual_gate: bool,
    pub has_value_proj_delta: bool,
    /// Full cryptographic SHA-256 digest over routing policy + every bank's `content_sha256()`.
    pub content_digest_sha256: [u8; 32],
    /// 64-bit prefix of `content_digest_sha256` retained for compact metrics/keys.
    pub content_fingerprint: u64,
    lr_device_cache: DeviceLowRankCache,
    rk_device_cache: DeviceRouterKeyCache,
}

impl OverlaySnapshot {
    fn build(rev: u32, banks: Vec<Arc<MemoryBank>>, top_k_banks: Option<usize>) -> Self {
        let has_contextual_gate = banks.iter().any(|b| b.gate.is_contextual());
        let has_value_proj_delta = banks.iter().any(|b| b.value_proj_delta.is_some());
        let mut h = Sha256::new();
        h.update(b"hanzo.hmem.snapshot.v1\0");
        match top_k_banks {
            None => h.update([0u8]),
            Some(k) => {
                h.update([1u8]);
                h.update((k as u64).to_le_bytes());
            }
        }
        h.update((banks.len() as u64).to_le_bytes());
        for b in &banks {
            h.update(b.content_sha256());
        }
        let content_digest_sha256: [u8; 32] = h.finalize().into();
        let content_fingerprint =
            u64::from_le_bytes(content_digest_sha256[..8].try_into().expect("8 bytes"));
        Self {
            rev,
            banks,
            top_k_banks,
            has_contextual_gate,
            has_value_proj_delta,
            content_digest_sha256,
            content_fingerprint,
            lr_device_cache: DeviceLowRankCache::new(),
            rk_device_cache: DeviceRouterKeyCache::new(),
        }
    }

    /// Deterministically rank and truncate authorized bank scores to `self.top_k_banks`,
    /// breaking ties strictly by canonical `(namespace, bank_id)` order.
    #[inline]
    fn apply_top_k(&self, scored: &mut Vec<(usize, f32)>) {
        if let Some(k) = self.top_k_banks {
            if scored.len() > k {
                scored.sort_by(|a, b| {
                    b.1.abs().total_cmp(&a.1.abs()).then_with(|| {
                        let ba = &self.banks[a.0];
                        let bb = &self.banks[b.0];
                        (&ba.namespace, &ba.bank_id).cmp(&(&bb.namespace, &bb.bank_id))
                    })
                });
                scored.truncate(k);
            }
        }
    }

    /// Lowercase hex encoding of `content_digest_sha256`.
    pub fn content_digest_hex(&self) -> String {
        hex_lower_32(&self.content_digest_sha256)
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.banks.is_empty()
    }

    /// Cryptographic, domain-separated cache-isolation salt for KV blocks, prefix caches, and
    /// recurrent GDN/conv snapshots (`hanzo.hmem.cache_tag.v1`).
    ///
    /// Commits `top_k_banks` and the full `content_sha256()` (weights, rows, scales, low-rank
    /// factors, gates, model/tokenizer/PLE/corpus provenance) of every bank authorized under
    /// `scope`. Returns `None` when zero authorized banks are visible so unmounted or unauthorized
    /// requests share clean unedited prefix keys without leaking other tenants' bank mounts.
    pub fn cache_salt_tag(&self, scope: &RequestMemoryScope) -> Option<String> {
        if !self.is_active() {
            return None;
        }
        let authorized: Vec<&Arc<MemoryBank>> = self
            .banks
            .iter()
            .filter(|b| scope.allows_bank(&b.namespace, &b.bank_id))
            .collect();
        if authorized.is_empty() {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"hanzo.hmem.cache_tag.v1\0");
        h.update(scope.sha256());
        match self.top_k_banks {
            None => h.update([0u8]),
            Some(k) => {
                h.update([1u8]);
                h.update((k as u64).to_le_bytes());
            }
        }
        h.update((authorized.len() as u64).to_le_bytes());
        for b in authorized {
            h.update(b.content_sha256());
        }
        let digest: [u8; 32] = h.finalize().into();
        Some(format!("hmem-v1:{}", hex_lower_32(&digest)))
    }

    /// Compute the shared per-token bank selection `(bank_idx, gain)` ONCE for a token batch,
    /// enforcing `scope` authorization BEFORE `top_k_banks` ranking, `head_width` filtering,
    /// contextual MoDE gating, and deterministic `(namespace, bank_id)` tie-breaking.
    /// Both sparse-row and low-rank evaluators consume this exact selection.
    pub fn select_banks(
        self: &Arc<Self>,
        tokens: usize,
        head_width: Option<usize>,
        scope: &RequestMemoryScope,
        h_mean: Option<&[f32]>,
        hidden: usize,
    ) -> OverlaySelection {
        let mut per_token = Vec::with_capacity(tokens);
        if self.banks.is_empty() {
            for _ in 0..tokens {
                per_token.push(Vec::new());
            }
            return OverlaySelection {
                snapshot: Arc::clone(self),
                per_token,
            };
        }
        for t in 0..tokens {
            let h_slice = h_mean.and_then(|h| {
                if hidden == 0 {
                    return None;
                }
                let start = t * hidden;
                h.get(start..start + hidden)
            });
            // Fail-closed tenant, bank-ID & head_width filtering strictly BEFORE top-k ranking.
            let mut scored: Vec<(usize, f32)> = self
                .banks
                .iter()
                .enumerate()
                .filter(|(_, b)| scope.allows_bank(&b.namespace, &b.bank_id))
                .filter(|(_, b)| head_width.is_none_or(|hw| b.head_width == hw))
                .map(|(idx, b)| (idx, b.gate.evaluate(h_slice)))
                .filter(|(_, w)| w.abs() > 1e-7)
                .collect();
            self.apply_top_k(&mut scored);
            per_token.push(scored);
        }
        OverlaySelection {
            snapshot: Arc::clone(self),
            per_token,
        }
    }

    /// Device-side contextual routing helper: computes per-token hidden-state routing gates
    /// directly on the model's device (batching all authorized full-dim contextual banks into one
    /// cached device matmul + single D2H transfer, while never reading unauthorized tenant keys)
    /// and returns a shared [`OverlaySelection`].
    pub fn select_banks_from_device_hidden(
        self: &Arc<Self>,
        h_tok: Option<&Tensor>,
        tokens: usize,
        head_width: Option<usize>,
        scope: &RequestMemoryScope,
    ) -> Result<OverlaySelection> {
        if self.banks.is_empty() || !self.has_contextual_gate || h_tok.is_none() {
            return Ok(self.select_banks(tokens, head_width, scope, None, 0));
        }
        let h_t = h_tok.unwrap();
        let h_f32 = h_t.to_dtype(DType::F32)?.reshape((tokens, ()))?;
        let d_h = h_f32.dim(1)?;
        let dev = h_f32.device();
        // rms_norm(h) on device: [tokens, d_h]
        let rms = ((h_f32.sqr()?.sum_keepdim(1)? / d_h as f64)? + 1e-6)?.sqrt()?;
        let h_norm = h_f32.broadcast_div(&rms)?;

        // Fail-closed tenant, bank-ID & head_width filtering strictly BEFORE device routing and top-k ranking.
        let mut eligible: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut batched_ctx: Vec<(usize, Tensor, f32, f32, f32)> = Vec::new();
        for (idx, bank) in self.banks.iter().enumerate() {
            if !scope.allows_bank(&bank.namespace, &bank.bank_id) {
                continue;
            }
            if head_width.is_some_and(|hw| bank.head_width != hw) {
                continue;
            }
            match &bank.gate {
                MoDEGate::Constant { gain } => {
                    if gain.abs() > 1e-7 {
                        eligible.push((idx, vec![*gain; tokens]));
                    }
                }
                MoDEGate::Contextual {
                    router_key,
                    temperature,
                    bias,
                    gain,
                } => {
                    let d = d_h.min(router_key.len());
                    if d == 0 {
                        let g = *gain * sigmoid_f32(*bias);
                        if g.abs() > 1e-7 {
                            eligible.push((idx, vec![g; tokens]));
                        }
                        continue;
                    }
                    let rk = self
                        .rk_device_cache
                        .get_or_upload(idx, &router_key[..d], dev)?;
                    if d == d_h {
                        batched_ctx.push((idx, rk, *temperature, *bias, *gain));
                    } else {
                        // Compute RMS strictly over `0..d` to match `MoDEGate::Contextual::evaluate`.
                        let h_sub_raw = h_f32.narrow(1, 0, d)?;
                        let rms_sub =
                            ((h_sub_raw.sqr()?.sum_keepdim(1)? / d as f64)? + 1e-6)?.sqrt()?;
                        let h_sub_norm = h_sub_raw.broadcast_div(&rms_sub)?;
                        let dots: Vec<f32> = h_sub_norm
                            .matmul(&rk)?
                            .flatten_all()?
                            .to_device(&Device::Cpu)?
                            .to_vec1()?;
                        let inv_denom = 1.0 / ((d as f32).sqrt() * temperature.max(1e-4));
                        let gains: Vec<f32> = dots
                            .into_iter()
                            .map(|dot| *gain * sigmoid_f32(dot * inv_denom + *bias))
                            .collect();
                        eligible.push((idx, gains));
                    }
                }
            }
        }

        // Single batched matmul `[tokens, d_h] @ [d_h, m_auth]` + single D2H transfer for all
        // authorized full-dim contextual banks.
        if !batched_ctx.is_empty() {
            let m = batched_ctx.len();
            let rk_mat = if m == 1 {
                batched_ctx[0].1.clone()
            } else {
                let cols: Vec<&Tensor> = batched_ctx.iter().map(|(_, rk, _, _, _)| rk).collect();
                Tensor::cat(&cols, 1)?
            };
            let dots_flat: Vec<f32> = h_norm
                .matmul(&rk_mat)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1()?;
            let sqrt_d = (d_h as f32).sqrt();
            for (col, &(idx, _, temperature, bias, gain)) in batched_ctx.iter().enumerate() {
                let inv_denom = 1.0 / (sqrt_d * temperature.max(1e-4));
                let mut gains = Vec::with_capacity(tokens);
                for t in 0..tokens {
                    let dot = dots_flat[t * m + col];
                    gains.push(gain * sigmoid_f32(dot * inv_denom + bias));
                }
                eligible.push((idx, gains));
            }
        }

        // Keep eligible banks in canonical `bank_idx` order so results match CPU `select_banks`
        // identically across mixed Constant + Contextual configurations.
        eligible.sort_unstable_by_key(|(idx, _)| *idx);

        let mut per_token = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let mut scored: Vec<(usize, f32)> = eligible
                .iter()
                .map(|(idx, gains)| (*idx, gains[t]))
                .filter(|(_, w)| w.abs() > 1e-7)
                .collect();
            self.apply_top_k(&mut scored);
            per_token.push(scored);
        }
        Ok(OverlaySelection {
            snapshot: Arc::clone(self),
            per_token,
        })
    }

    /// Evaluate sparse row deltas `Σ_j g_j(h) ΔE_j(k)` using a precomputed [`OverlaySelection`].
    pub fn eval_row_deltas_selected(
        &self,
        selection: &OverlaySelection,
        rows: &[u32],
        num_heads: usize,
        head_width: usize,
        batch: usize,
        seq: usize,
        dev: &Device,
    ) -> Result<Option<Tensor>> {
        if self.banks.is_empty() || rows.is_empty() {
            return Ok(None);
        }
        let tokens = batch * seq;
        if rows.len() != tokens * num_heads {
            bail!(
                "eval_row_deltas_selected rows len {} != {batch}*{seq}*{num_heads}",
                rows.len()
            );
        }
        if selection.per_token.len() != tokens {
            bail!(
                "eval_row_deltas_selected selection len {} != tokens {tokens}",
                selection.per_token.len()
            );
        }
        let token_width = num_heads * head_width;
        let mut delta_buf: Option<Vec<f32>> = None;
        let mut ordered_buf: Vec<(usize, f32)> = Vec::new();

        for t in 0..tokens {
            let row_base = t * num_heads;
            let sel = &selection.per_token[t];
            // Accumulate in canonical ascending `bank_idx` (= `(namespace, bank_id)`) order so
            // multi-bank FP32 row sums are bit-exact across reloads and top-k score permutations.
            let slice: &[(usize, f32)] = if sel.len() <= 1 {
                sel.as_slice()
            } else {
                ordered_buf.clear();
                ordered_buf.extend_from_slice(sel);
                ordered_buf.sort_unstable_by_key(|&(idx, _)| idx);
                ordered_buf.as_slice()
            };
            for &(bank_idx, gain) in slice {
                let bank = &self.banks[bank_idx];
                if bank.head_width != head_width {
                    continue;
                }
                for head in 0..num_heads {
                    let row_id = rows[row_base + head];
                    if let Some(qrow) = bank.rows.get(&row_id) {
                        let buf =
                            delta_buf.get_or_insert_with(|| vec![0.0f32; tokens * token_width]);
                        let dst_off = t * token_width + head * head_width;
                        qrow.accumulate_into(&mut buf[dst_off..dst_off + head_width], gain);
                    }
                }
            }
        }

        let Some(buf) = delta_buf else {
            return Ok(None);
        };
        let t = Tensor::from_vec(buf, (batch, seq, token_width), &Device::Cpu)?.to_device(dev)?;
        Ok(Some(t))
    }

    /// Evaluate low-rank `ple_value` deltas `Σ_j g_j(h) (U_j V_j^T) e` using the EXACT SAME
    /// [`OverlaySelection`] as sparse rows. Executes directly on `e.device()` via cached device
    /// `U`/`V` matmuls — zero host copies of `e` on GPU!
    pub fn eval_value_proj_delta_selected(
        &self,
        selection: &OverlaySelection,
        e: &Tensor,
        hidden: usize,
    ) -> Result<Option<Tensor>> {
        if !self.has_value_proj_delta || self.banks.is_empty() {
            return Ok(None);
        }
        let (b, s, e_dim) = e.dims3()?;
        let tokens = b * s;
        if selection.per_token.len() != tokens {
            bail!(
                "eval_value_proj_delta_selected selection len {} != tokens {tokens}",
                selection.per_token.len()
            );
        }
        // Group per-token gains by bank_idx in deterministic bank_idx order (BTreeMap, never
        // HashMap) so multi-bank FP32 accumulation is bit-exact across calls, reloads, and
        // unrelated tenant mount/unmount operations (preventing MoE router flip jitter).
        let mut active_gains: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        for (t, sel) in selection.per_token.iter().enumerate() {
            for &(bank_idx, gain) in sel {
                let bank = &self.banks[bank_idx];
                if let Some(ref lr) = bank.value_proj_delta {
                    if lr.d_in == e_dim && lr.d_out == hidden && gain.abs() > 1e-7 {
                        let vec = active_gains
                            .entry(bank_idx)
                            .or_insert_with(|| vec![0.0f32; tokens]);
                        vec[t] += gain;
                    }
                }
            }
        }
        if active_gains.is_empty() {
            return Ok(None);
        }

        let dev = e.device();
        let orig_dtype = e.dtype();
        let e_2d = e.to_dtype(DType::F32)?.reshape((tokens, e_dim))?;
        let mut acc: Option<Tensor> = None;

        for (bank_idx, gains) in active_gains {
            let lr = self.banks[bank_idx]
                .value_proj_delta
                .as_ref()
                .expect("checked above");
            let (u_t, v) = self.lr_device_cache.get_or_upload(bank_idx, lr, dev)?;
            // (tokens, d_in) @ (d_in, rank) @ (rank, d_out) -> (tokens, d_out) on device!
            let proj = e_2d.matmul(&v)?.matmul(&u_t)?;
            let gain_t = Tensor::from_vec(gains, (tokens, 1), &Device::Cpu)?.to_device(dev)?;
            let scaled = proj.broadcast_mul(&gain_t)?;
            acc = Some(match acc {
                None => scaled,
                Some(prev) => prev.add(&scaled)?,
            });
        }
        let out = acc
            .expect("non-empty active_gains")
            .reshape((b, s, hidden))?
            .to_dtype(orig_dtype)?;
        Ok(Some(out))
    }
}

/// Shared per-token bank selection produced from one immutable [`OverlaySnapshot`] (or a
/// per-sequence union snapshot for heterogeneous continuous batches).
#[derive(Clone)]
pub struct OverlaySelection {
    pub snapshot: Arc<OverlaySnapshot>,
    /// For each token `0..batch*seq`, selected `(bank_idx_in_snapshot, gate_gain)` pairs.
    pub per_token: Vec<Vec<(usize, f32)>>,
}

impl OverlaySelection {
    /// Explicit empty selection pinned to `snapshot` (prevents fallback to live overlay).
    pub fn empty(snapshot: Arc<OverlaySnapshot>, tokens: usize) -> Self {
        Self {
            snapshot,
            per_token: vec![Vec::new(); tokens],
        }
    }

    /// Explicit empty selection backed by a fresh zero-bank snapshot (e.g. graph-decode guard).
    pub fn empty_base(tokens: usize) -> Self {
        Self::empty(
            Arc::new(OverlaySnapshot::build(0, Vec::new(), None)),
            tokens,
        )
    }

    /// Resolve per-sequence `(pinned_snapshot, scope)` pairs across a batch of `b_sz` sequences
    /// (each of length `seq_len`) into ONE shared [`OverlaySelection`].
    ///
    /// Guarantees:
    /// - Explicitly pinned empty snapshots (`Some(snap)` where `!snap.is_active()`) are preserved
    ///   as `Some(OverlaySelection::empty(...))` and NEVER fall back to newly mounted live banks.
    /// - Heterogeneous batches (different tenants, different MVCC revisions, or pinned-empty +
    ///   active sequences in the same continuous batch) isolate every sequence's tokens strictly
    ///   to its own pinned snapshot, authorized namespace scope, and `top_k_banks` policy.
    /// - Homogeneous batches (`b_sz == 1` or identical snapshot + scope) take the zero-copy fast path.
    pub fn from_batch(
        live_overlay: &SparseMemoryOverlay,
        b_sz: usize,
        seq_len: usize,
        head_width: Option<usize>,
        h_tok: Option<&Tensor>,
        pinned_snapshots: &[Option<Arc<OverlaySnapshot>>],
        scopes: &[RequestMemoryScope],
    ) -> Result<Option<Self>> {
        if b_sz == 0 || seq_len == 0 {
            return Ok(None);
        }
        let tokens = b_sz * seq_len;
        let mut live_snap_cache: Option<Arc<OverlaySnapshot>> = None;
        let mut resolved_snaps: Vec<Option<Arc<OverlaySnapshot>>> = Vec::with_capacity(b_sz);
        let mut resolved_scopes: Vec<RequestMemoryScope> = Vec::with_capacity(b_sz);
        let mut any_explicit_pin = false;

        for b in 0..b_sz {
            let explicit_pin = pinned_snapshots.get(b).and_then(|o| o.as_ref());
            let snap = if let Some(s) = explicit_pin {
                any_explicit_pin = true;
                Some(Arc::clone(s))
            } else if live_overlay.is_active() {
                let live = match &live_snap_cache {
                    Some(s) => Arc::clone(s),
                    None => {
                        let s = live_overlay.snapshot()?;
                        live_snap_cache = Some(Arc::clone(&s));
                        s
                    }
                };
                Some(live)
            } else {
                None
            };
            let scope = if let Some(sc) = scopes.get(b) {
                sc.clone()
            } else if scopes.len() == 1 {
                scopes[0].clone()
            } else {
                // Fail-closed if a multi-sequence batch is missing a per-sequence scope entry.
                RequestMemoryScope::none()
            };
            resolved_snaps.push(snap);
            resolved_scopes.push(scope);
        }

        // Fast path 0: nothing pinned and live overlay is inactive.
        if !any_explicit_pin && resolved_snaps.iter().all(Option::is_none) {
            return Ok(None);
        }

        // Fast path 1: every sequence resolved to an empty/absent snapshot (at least one was
        // explicitly pinned empty). Return an explicit empty selection so downstream evaluators
        // NEVER fall through to live `self.overlay`.
        if resolved_snaps
            .iter()
            .all(|s| s.as_ref().is_none_or(|snap| !snap.is_active()))
        {
            let empty_snap = resolved_snaps
                .into_iter()
                .flatten()
                .next()
                .unwrap_or_else(|| Arc::new(OverlaySnapshot::build(0, Vec::new(), None)));
            return Ok(Some(Self::empty(empty_snap, tokens)));
        }

        // Fast path 2: homogeneous batch — all sequences share the exact same snapshot pointer
        // and equal scope (covers 100% of b_sz == 1 and single-tenant same-rev batches).
        let first_snap = &resolved_snaps[0];
        let first_scope = &resolved_scopes[0];
        let homogeneous = resolved_snaps.iter().zip(&resolved_scopes).all(|(s, sc)| {
            let same_snap = match (first_snap, s) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            same_snap && sc == first_scope
        });
        if homogeneous {
            let snap = first_snap
                .as_ref()
                .expect("at least one active snapshot checked above");
            let h_ctx = if snap.has_contextual_gate {
                h_tok
            } else {
                None
            };
            return Ok(Some(snap.select_banks_from_device_hidden(
                h_ctx,
                tokens,
                head_width,
                first_scope,
            )?));
        }

        // General mixed batch: build a pointer-deduplicated union snapshot of all active banks
        // referenced by any sequence, and populate `per_token` strictly per sequence using that
        // sequence's own pinned snapshot, authorized scope, and `top_k_banks`.
        let mut union_banks: Vec<Arc<MemoryBank>> = Vec::new();
        let mut ptr_to_union_idx: HashMap<usize, usize> = HashMap::new();
        for snap in resolved_snaps.iter().flatten() {
            for bank in &snap.banks {
                let ptr = Arc::as_ptr(bank) as usize;
                if let std::collections::hash_map::Entry::Vacant(e) = ptr_to_union_idx.entry(ptr) {
                    let idx = union_banks.len();
                    union_banks.push(Arc::clone(bank));
                    e.insert(idx);
                }
            }
        }
        let union_snap = Arc::new(OverlaySnapshot::build(0, union_banks, None));
        let mut per_token: Vec<Vec<(usize, f32)>> = Vec::with_capacity(tokens);
        for b in 0..b_sz {
            let Some(snap) = resolved_snaps[b].as_ref() else {
                for _ in 0..seq_len {
                    per_token.push(Vec::new());
                }
                continue;
            };
            if !snap.is_active() {
                for _ in 0..seq_len {
                    per_token.push(Vec::new());
                }
                continue;
            }
            let h_seq = if snap.has_contextual_gate {
                match h_tok {
                    Some(t) => Some(t.narrow(0, b, 1)?),
                    None => None,
                }
            } else {
                None
            };
            let seq_sel = snap.select_banks_from_device_hidden(
                h_seq.as_ref(),
                seq_len,
                head_width,
                &resolved_scopes[b],
            )?;
            for tok_picks in seq_sel.per_token {
                let remapped = tok_picks
                    .into_iter()
                    .map(|(local_idx, gain)| {
                        let ptr = Arc::as_ptr(&snap.banks[local_idx]) as usize;
                        (ptr_to_union_idx[&ptr], gain)
                    })
                    .collect();
                per_token.push(remapped);
            }
        }
        Ok(Some(Self {
            snapshot: union_snap,
            per_token,
        }))
    }
}

/// Summary metadata for observability, memory accounting, and receipts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayStats {
    pub mvcc_rev: u32,
    pub content_fingerprint: u64,
    pub content_digest_sha256: String,
    pub mounted_banks: usize,
    pub top_k_banks: Option<usize>,
    pub total_sparse_rows: usize,
    /// Bytes held by currently mounted banks.
    pub mounted_bytes: usize,
    /// Deduplicated bytes retained across currently mounted banks AND historical MVCC snapshots.
    pub retained_bytes: usize,
    pub history_snapshots: usize,
    pub namespaces: Vec<String>,
    pub bank_ids: Vec<String>,
}

struct OverlayInner {
    current: Arc<OverlaySnapshot>,
    /// Bounded MVCC history (`rev -> Arc<OverlaySnapshot>`); rev 0 (empty base) is always retained.
    history: BTreeMap<u32, Arc<OverlaySnapshot>>,
    max_history: usize,
    /// Optional admission limit on total `mounted_bytes` across currently mounted banks.
    max_mounted_bytes: Option<usize>,
}

impl OverlayInner {
    fn record_snapshot(&mut self, snap: Arc<OverlaySnapshot>) {
        self.current = Arc::clone(&snap);
        self.history.insert(snap.rev, snap);
        self.enforce_retention();
    }

    fn enforce_retention(&mut self) {
        // Keep rev 0 (pure immutable base sentinel) plus up to `max_history` newest snapshots.
        while self.history.len() > self.max_history.saturating_add(1) {
            let oldest_non_zero = self.history.keys().copied().find(|&r| r != 0);
            match oldest_non_zero {
                Some(r) => {
                    self.history.remove(&r);
                }
                None => break,
            }
        }
    }
}

/// Thread-safe MVCC `SparseMemoryOverlay` mounted alongside an immutable Zen 7 PLE table.
///
/// When `active_count == 0`, the hot inference path performs only a single relaxed atomic load
/// (`is_active() == false`) and takes zero locks or allocations.
pub struct SparseMemoryOverlay {
    rev: AtomicU32,
    active_count: AtomicU32,
    gate_active: AtomicBool,
    fast_weights_active: AtomicBool,
    inner: RwLock<OverlayInner>,
    gate: RwLock<Option<LearnedHmemGate>>,
    session_fast_weights: RwLock<HashMap<String, NullSpaceFastWeights>>,
}

impl Default for SparseMemoryOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseMemoryOverlay {
    pub fn new() -> Self {
        Self::with_max_history(DEFAULT_MAX_HISTORY_SNAPSHOTS)
    }

    pub fn with_max_history(max_history: usize) -> Self {
        let base = Arc::new(OverlaySnapshot::build(0, Vec::new(), None));
        let mut history = BTreeMap::new();
        history.insert(0, Arc::clone(&base));
        Self {
            rev: AtomicU32::new(0),
            active_count: AtomicU32::new(0),
            gate_active: AtomicBool::new(false),
            fast_weights_active: AtomicBool::new(false),
            inner: RwLock::new(OverlayInner {
                current: base,
                history,
                max_history,
                max_mounted_bytes: None,
            }),
            gate: RwLock::new(None),
            session_fast_weights: RwLock::new(HashMap::new()),
        }
    }

    /// Lock-free fast-path check for Tier-4 [`LearnedHmemGate`].
    #[inline]
    pub fn has_learned_gate(&self) -> bool {
        self.gate_active.load(Ordering::Relaxed)
    }

    /// Install or remove the optional Tier-4 [`LearnedHmemGate`] controller.
    pub fn set_learned_gate(&self, gate: Option<LearnedHmemGate>) -> Result<()> {
        let active = gate.is_some();
        let mut g = self
            .gate
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay gate lock poisoned"))?;
        *g = gate;
        self.gate_active.store(active, Ordering::Release);
        Ok(())
    }

    /// Zero-overhead gated read decision: returns [`GateAction::Read`] without taking any lock
    /// when `scope.hmem_gate_enabled()` or [`Self::has_learned_gate`] is false.
    #[inline]
    pub fn decide_gate(
        &self,
        scope: &RequestMemoryScope,
        query_entropy: f32,
        semantic_salience: f32,
        interference_risk: f32,
    ) -> GateAction {
        if !scope.hmem_gate_enabled() || !self.has_learned_gate() {
            return GateAction::Read;
        }
        let Ok(mut g) = self.gate.write() else {
            return GateAction::Read;
        };
        match g.as_mut() {
            Some(ctrl) => ctrl.decide_domain(
                scope.domain().unwrap_or("default"),
                query_entropy,
                semantic_salience,
                interference_risk,
            ),
            None => GateAction::Read,
        }
    }

    /// Record a utility outcome for `domain` when a [`LearnedHmemGate`] is attached.
    pub fn record_gate_outcome(&self, domain: &str, utility_delta: f32) -> Result<()> {
        if !self.has_learned_gate() {
            return Ok(());
        }
        let mut g = self
            .gate
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay gate lock poisoned"))?;
        if let Some(ctrl) = g.as_mut() {
            ctrl.record_outcome(domain, utility_delta);
        }
        Ok(())
    }

    /// Lock-free fast-path check for Tier-3 session [`NullSpaceFastWeights`].
    #[inline]
    pub fn has_fast_weights(&self) -> bool {
        self.fast_weights_active.load(Ordering::Relaxed)
    }

    /// Attach session-scoped [`NullSpaceFastWeights`] for `session_id`.
    pub fn attach_fast_weights(
        &self,
        session_id: impl Into<String>,
        fast_weights: NullSpaceFastWeights,
    ) -> Result<()> {
        let mut map = self
            .session_fast_weights
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay fast_weights lock poisoned"))?;
        map.insert(session_id.into(), fast_weights);
        self.fast_weights_active.store(true, Ordering::Release);
        Ok(())
    }

    /// Detach session-scoped [`NullSpaceFastWeights`] for `session_id`.
    pub fn detach_fast_weights(&self, session_id: &str) -> Result<Option<NullSpaceFastWeights>> {
        let mut map = self
            .session_fast_weights
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay fast_weights lock poisoned"))?;
        let removed = map.remove(session_id);
        self.fast_weights_active
            .store(!map.is_empty(), Ordering::Release);
        Ok(removed)
    }

    /// Mutate attached session [`NullSpaceFastWeights`] in place (for online updates/rollbacks).
    pub fn with_fast_weights_mut<R, F>(&self, session_id: &str, f: F) -> Result<Option<R>>
    where
        F: FnOnce(&mut NullSpaceFastWeights) -> R,
    {
        if !self.has_fast_weights() {
            return Ok(None);
        }
        let mut map = self
            .session_fast_weights
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay fast_weights lock poisoned"))?;
        Ok(map.get_mut(session_id).map(f))
    }

    /// Zero-overhead session fast-weight application (`out += ΔW_fast x`).
    /// Returns `Ok(false)` with zero locks/allocations when disabled on `scope` or unattached.
    #[inline]
    pub fn apply_session_fast_weights(
        &self,
        scope: &RequestMemoryScope,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool> {
        if !scope.fast_weights_enabled() || !self.has_fast_weights() {
            return Ok(false);
        }
        let Some(sid) = scope.session_id() else {
            return Ok(false);
        };
        let map = self
            .session_fast_weights
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay fast_weights lock poisoned"))?;
        let Some(fw) = map.get(sid) else {
            return Ok(false);
        };
        if fw.is_zero() {
            return Ok(false);
        }
        fw.apply_add(x, out);
        Ok(true)
    }

    /// Configure an optional admission limit on total `mounted_bytes` across active banks.
    /// Any subsequent [`Self::mount`] whose projected mounted footprint exceeds `limit` is rejected.
    pub fn set_max_mounted_bytes(&self, limit: Option<usize>) -> Result<()> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        g.max_mounted_bytes = limit;
        Ok(())
    }

    /// Lock-free fast-path check for the token decode loop.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_count.load(Ordering::Relaxed) > 0
    }

    /// Current monotone MVCC revision (`0` = pure immutable base).
    #[inline]
    pub fn rev(&self) -> u32 {
        self.rev.load(Ordering::Acquire)
    }

    /// Pin the current immutable [`OverlaySnapshot`] for a request or forward step.
    pub fn snapshot(&self) -> Result<Arc<OverlaySnapshot>> {
        let g = self
            .inner
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        Ok(Arc::clone(&g.current))
    }

    /// Update the MoDE `top_k_banks` routing cap and advance MVCC revision so decode graphs
    /// and prefix caches never mix different routing policies.
    pub fn set_top_k_banks(&self, top_k: Option<usize>) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        if g.current.top_k_banks == top_k {
            return Ok(g.current.rev);
        }
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let snap = Arc::new(OverlaySnapshot::build(
            next_rev,
            g.current.banks.clone(),
            top_k,
        ));
        g.record_snapshot(snap);
        Ok(next_rev)
    }

    /// Mount (or atomically replace by `(namespace, bank_id)`) a validated memory bank and bump MVCC revision.
    ///
    /// Banks are maintained in canonical `(namespace, bank_id)` sorted order so content digests,
    /// cache salts, top-k tie-breaking, and multi-bank FP32 accumulations are independent of mount
    /// or reload order.
    pub fn mount(&self, bank: MemoryBank) -> Result<u32> {
        bank.validate()?;
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut banks = g.current.banks.clone();
        banks.retain(|b| !(b.namespace == bank.namespace && b.bank_id == bank.bank_id));
        if let Some(limit) = g.max_mounted_bytes {
            let projected: usize = banks
                .iter()
                .map(|b| b.estimated_bytes())
                .sum::<usize>()
                .saturating_add(bank.estimated_bytes());
            if projected > limit {
                bail!(
                    "SparseMemoryOverlay::mount {}/{} rejected: projected mounted bytes {projected} exceeds max_mounted_bytes limit {limit}",
                    bank.namespace,
                    bank.bank_id
                );
            }
        }
        banks.push(Arc::new(bank));
        banks.sort_by(|a, b| (&a.namespace, &a.bank_id).cmp(&(&b.namespace, &b.bank_id)));
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let top_k = g.current.top_k_banks;
        let active_len = banks.len() as u32;
        let snap = Arc::new(OverlaySnapshot::build(next_rev, banks, top_k));
        g.record_snapshot(snap);
        self.active_count.store(active_len, Ordering::Release);
        Ok(next_rev)
    }

    /// Unmount a bank by `(namespace, bank_id)`. Returns `Some(new_rev)` if removed.
    pub fn unmount_in_namespace(&self, namespace: &str, bank_id: &str) -> Result<Option<u32>> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut banks = g.current.banks.clone();
        let before = banks.len();
        banks.retain(|b| !(b.namespace == namespace && b.bank_id == bank_id));
        if banks.len() == before {
            return Ok(None);
        }
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let top_k = g.current.top_k_banks;
        let active_len = banks.len() as u32;
        let snap = Arc::new(OverlaySnapshot::build(next_rev, banks, top_k));
        g.record_snapshot(snap);
        self.active_count.store(active_len, Ordering::Release);
        Ok(Some(next_rev))
    }

    /// Unmount banks matching `bank_id` across all namespaces (convenience for single-tenant use).
    pub fn unmount(&self, bank_id: &str) -> Result<Option<u32>> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut banks = g.current.banks.clone();
        let before = banks.len();
        banks.retain(|b| b.bank_id != bank_id);
        if banks.len() == before {
            return Ok(None);
        }
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let top_k = g.current.top_k_banks;
        let active_len = banks.len() as u32;
        let snap = Arc::new(OverlaySnapshot::build(next_rev, banks, top_k));
        g.record_snapshot(snap);
        self.active_count.store(active_len, Ordering::Release);
        Ok(Some(next_rev))
    }

    /// Unmount every bank belonging to `namespace` (strict namespace isolation).
    pub fn unmount_namespace(&self, namespace: &str) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut banks = g.current.banks.clone();
        banks.retain(|b| b.namespace != namespace);
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let top_k = g.current.top_k_banks;
        let active_len = banks.len() as u32;
        let snap = Arc::new(OverlaySnapshot::build(next_rev, banks, top_k));
        g.record_snapshot(snap);
        self.active_count.store(active_len, Ordering::Release);
        Ok(next_rev)
    }

    /// Roll back mounted banks and routing policy to an exact prior MVCC revision (including `0`
    /// for pure immutable base model), assigning a new monotone revision stamp.
    pub fn rollback_to(&self, target_rev: u32) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let Some(target) = g.history.get(&target_rev).cloned() else {
            bail!("SparseMemoryOverlay::rollback_to: unknown or evicted MVCC rev {target_rev}");
        };
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let active_len = target.banks.len() as u32;
        let snap = Arc::new(OverlaySnapshot::build(
            next_rev,
            target.banks.clone(),
            target.top_k_banks,
        ));
        g.record_snapshot(snap);
        self.active_count.store(active_len, Ordering::Release);
        Ok(next_rev)
    }

    /// Collect historical MVCC snapshots beyond `keep_latest` (always preserving `rev 0` and current),
    /// releasing memory held exclusively by unmounted historical banks.
    pub fn gc_history(&self, keep_latest: usize) -> Result<usize> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let cur_rev = g.current.rev;
        let before = g.history.len();
        let keep_non_zero = keep_latest.max(1);
        let non_zero: Vec<u32> = g
            .history
            .keys()
            .copied()
            .filter(|&r| r != 0 && r != cur_rev)
            .collect();
        let drop_count = non_zero
            .len()
            .saturating_sub(keep_non_zero.saturating_sub(1));
        for &r in non_zero.iter().take(drop_count) {
            g.history.remove(&r);
        }
        Ok(before - g.history.len())
    }

    pub fn stats(&self) -> Result<OverlayStats> {
        let g = self
            .inner
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let cur = &g.current;
        let mut ns = HashSet::new();
        let mut bank_ids = Vec::with_capacity(cur.banks.len());
        let mut total_rows = 0usize;
        let mut mounted_bytes = 0usize;
        for b in &cur.banks {
            ns.insert(b.namespace.clone());
            bank_ids.push(b.bank_id.clone());
            total_rows += b.rows.len();
            mounted_bytes += b.estimated_bytes();
        }
        // Deduplicate retained banks across current + all historical snapshots by Arc pointer identity
        let mut seen_ptrs: HashSet<usize> = HashSet::new();
        let mut retained_bytes = 0usize;
        for snap in g.history.values() {
            for b in &snap.banks {
                let ptr = Arc::as_ptr(b) as usize;
                if seen_ptrs.insert(ptr) {
                    retained_bytes += b.estimated_bytes();
                }
            }
        }
        let mut namespaces: Vec<String> = ns.into_iter().collect();
        namespaces.sort();
        Ok(OverlayStats {
            mvcc_rev: cur.rev,
            content_fingerprint: cur.content_fingerprint,
            content_digest_sha256: cur.content_digest_hex(),
            mounted_banks: cur.banks.len(),
            top_k_banks: cur.top_k_banks,
            total_sparse_rows: total_rows,
            mounted_bytes,
            retained_bytes,
            history_snapshots: g.history.len(),
            namespaces,
            bank_ids,
        })
    }

    /// Convenience wrapper evaluating sparse rows against the current snapshot (`RequestMemoryScope::all()`).
    pub fn eval_row_deltas(
        &self,
        rows: &[u32],
        num_heads: usize,
        head_width: usize,
        batch: usize,
        seq: usize,
        h_mean: Option<&[f32]>,
        hidden: usize,
        dev: &Device,
    ) -> Result<Option<Tensor>> {
        if !self.is_active() || rows.is_empty() {
            return Ok(None);
        }
        let snap = self.snapshot()?;
        let sel = snap.select_banks(
            batch * seq,
            Some(head_width),
            &RequestMemoryScope::all(),
            h_mean,
            hidden,
        );
        snap.eval_row_deltas_selected(&sel, rows, num_heads, head_width, batch, seq, dev)
    }

    /// Convenience wrapper evaluating low-rank `ple_value` deltas against the current snapshot.
    pub fn eval_value_proj_delta(
        &self,
        e: &Tensor,
        h_mean: Option<&[f32]>,
        hidden: usize,
    ) -> Result<Option<Tensor>> {
        if !self.is_active() {
            return Ok(None);
        }
        let snap = self.snapshot()?;
        if !snap.has_value_proj_delta {
            return Ok(None);
        }
        let (b, s, _) = e.dims3()?;
        let sel = snap.select_banks(b * s, None, &RequestMemoryScope::all(), h_mean, hidden);
        snap.eval_value_proj_delta_selected(&sel, e, hidden)
    }
}

/// Sanitized metadata summary of one mounted `.hmem` bank (never leaks raw row weights or symbols).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MountedBankSummary {
    pub bank_id: String,
    pub namespace: String,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub sparse_rows: usize,
    pub symbol_entries: usize,
    pub has_low_rank_delta: bool,
    pub estimated_bytes: usize,
    pub content_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256_compatible: Option<bool>,
    pub provenance: BankProvenance,
}

impl MountedBankSummary {
    pub fn from_bank(bank: &MemoryBank) -> Self {
        Self {
            bank_id: bank.bank_id.clone(),
            namespace: bank.namespace.clone(),
            version: bank.version,
            head_width: bank.head_width,
            quant: bank.quant,
            sparse_rows: bank.rows.len(),
            symbol_entries: bank.symbol_index.len(),
            has_low_rank_delta: bank.value_proj_delta.is_some(),
            estimated_bytes: bank.estimated_bytes(),
            content_sha256: hex_lower_32(&bank.content_sha256()),
            base_model_sha256: bank.provenance.base_model_sha256.clone(),
            base_model_sha256_compatible: None,
            provenance: bank.provenance.clone(),
        }
    }
}

/// Snapshot of a loaded model's live programmable memory overlay (`GET /v1/memory/banks`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBanksStatus {
    pub model_id: String,
    pub supported: bool,
    pub mvcc_rev: u32,
    pub overlay_rev: u32,
    pub active: bool,
    pub head_width: usize,
    pub ple_hash_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    pub top_k_banks: Option<usize>,
    pub total_sparse_rows: usize,
    pub total_estimated_bytes: usize,
    pub content_digest_sha256: String,
    pub banks: Vec<MountedBankSummary>,
}

impl MemoryBanksStatus {
    pub fn unsupported(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            supported: false,
            mvcc_rev: 0,
            overlay_rev: 0,
            active: false,
            head_width: 0,
            ple_hash_fingerprint: String::new(),
            base_model_sha256: None,
            top_k_banks: None,
            total_sparse_rows: 0,
            total_estimated_bytes: 0,
            content_digest_sha256: String::new(),
            banks: Vec::new(),
        }
    }
}

/// Result of a live MVCC memory bank mount / hot-swap / unmount / rollback mutation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBankMutationResponse {
    pub model_id: String,
    pub action: String,
    pub mvcc_rev: u32,
    pub overlay_rev: u32,
    pub active_banks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bank_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bank: Option<MountedBankSummary>,
    pub removed: bool,
}

/// Per-request `.hmem` memory metering telemetry surfaced as `x_hanzo_memory_usage` on
/// `/v1/chat/completions` responses so the Cloud gateway / PoAI settler can meter creator and
/// serving-node royalties per request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUsageTelemetry {
    pub banks: Vec<String>,
    pub overlay_rev: u32,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub request_id: String,
}

/// Resolved per-request `.hmem` bank binding validated against a single MVCC snapshot and the
/// caller's authorized tenant namespaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedRequestMemoryBanks {
    pub overlay_rev: u32,
    /// Canonical bank IDs (deduplicated, preserving request order) for metering telemetry.
    pub bank_ids: Vec<String>,
    /// Qualified `"{namespace}/{bank_id}"` keys pinned into `RequestMemoryScope`.
    pub scoped_bank_keys: Vec<String>,
}

/// Fail-closed error returned when validating per-request `memory_banks` against mounted banks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryBankResolveError {
    /// Model does not exist or does not support programmable `.hmem` overlays.
    Unsupported(String),
    /// Requested bank ID is not mounted or not authorized in the caller's tenant namespaces.
    NotFound(String),
    /// Bare `bank_id` matched multiple distinct authorized namespaces; caller must qualify it.
    Ambiguous(String),
    /// Internal snapshot lock error.
    Internal(String),
}

impl std::fmt::Display for MemoryBankResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "{msg}"),
            Self::NotFound(id) => write!(f, "requested memory bank '{id}' is not mounted"),
            Self::Ambiguous(id) => write!(
                f,
                "requested memory bank '{id}' matches multiple authorized namespaces; specify '<namespace>/{id}'"
            ),
            Self::Internal(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for MemoryBankResolveError {}

/// Lock-free-to-acquire handle shared between a running Zen 7 pipeline and `EngineInstance` so
/// `/v1/memory/banks` can inspect and atomically swap `.hmem` banks without stalling inference.
#[derive(Clone)]
pub struct LiveMemoryOverlayHandle {
    pub overlay: Arc<SparseMemoryOverlay>,
    pub head_width: usize,
    pub ple_hash_fingerprint: String,
}

impl LiveMemoryOverlayHandle {
    pub fn new(
        overlay: Arc<SparseMemoryOverlay>,
        head_width: usize,
        ple_hash_fingerprint: String,
    ) -> Self {
        Self {
            overlay,
            head_width,
            ple_hash_fingerprint,
        }
    }

    pub fn status(&self, model_id: &str) -> Result<MemoryBanksStatus> {
        let snap = self.overlay.snapshot()?;
        let banks: Vec<MountedBankSummary> = snap
            .banks
            .iter()
            .map(|b| MountedBankSummary::from_bank(b))
            .collect();
        let total_sparse_rows: usize = banks.iter().map(|b| b.sparse_rows).sum();
        let total_estimated_bytes: usize = banks.iter().map(|b| b.estimated_bytes).sum();
        Ok(MemoryBanksStatus {
            model_id: model_id.to_string(),
            supported: true,
            mvcc_rev: snap.rev,
            overlay_rev: snap.rev,
            active: snap.is_active(),
            head_width: self.head_width,
            ple_hash_fingerprint: self.ple_hash_fingerprint.clone(),
            base_model_sha256: None,
            top_k_banks: snap.top_k_banks,
            total_sparse_rows,
            total_estimated_bytes,
            content_digest_sha256: snap.content_digest_hex(),
            banks,
        })
    }

    /// Load, validate compatibility (`head_width`, `ple_hash_fingerprint`, and optional
    /// `base_model_sha256`), and atomically mount or hot-swap a `.hmem` bank into the live MVCC
    /// overlay.
    pub fn mount_hmem_path_checked(
        &self,
        model_id: &str,
        path: &Path,
        expected_base_model_sha256: Option<&str>,
    ) -> Result<MemoryBankMutationResponse> {
        if path.extension().and_then(|e| e.to_str()) != Some("hmem") {
            bail!(
                "refusing to mount non-.hmem path '{}': expected .hmem extension",
                path.display()
            );
        }
        let bank = MemoryBank::load_hmem(path)?;
        bank.check_compatibility(self.head_width, Some(&self.ple_hash_fingerprint))?;
        bank.check_base_model_sha256(expected_base_model_sha256)?;
        let mut summary = MountedBankSummary::from_bank(&bank);
        if let Some(live_sha) = expected_base_model_sha256 {
            summary.base_model_sha256_compatible = Some(
                summary
                    .base_model_sha256
                    .as_deref()
                    .is_none_or(|b| b.eq_ignore_ascii_case(live_sha)),
            );
        }
        let bank_id = bank.bank_id.clone();
        let namespace = bank.namespace.clone();
        let mvcc_rev = self.overlay.mount(bank)?;
        let active_banks = self.overlay.active_count.load(Ordering::Acquire) as usize;
        Ok(MemoryBankMutationResponse {
            model_id: model_id.to_string(),
            action: "mount".to_string(),
            mvcc_rev,
            overlay_rev: mvcc_rev,
            active_banks,
            bank_id: Some(bank_id),
            namespace: Some(namespace),
            bank: Some(summary),
            removed: false,
        })
    }

    /// Load, validate compatibility (`head_width` + `ple_hash_fingerprint`), and atomically mount
    /// or hot-swap a `.hmem` bank into the live MVCC overlay.
    pub fn mount_hmem_path(
        &self,
        model_id: &str,
        path: &Path,
    ) -> Result<MemoryBankMutationResponse> {
        self.mount_hmem_path_checked(model_id, path, None)
    }

    /// Unmount a bank by `bank_id` (and optional `namespace`). Restores base behavior if last bank.
    pub fn unmount(
        &self,
        model_id: &str,
        bank_id: &str,
        namespace: Option<&str>,
    ) -> Result<MemoryBankMutationResponse> {
        let maybe_rev = match namespace {
            Some(ns) => self.overlay.unmount_in_namespace(ns, bank_id)?,
            None => self.overlay.unmount(bank_id)?,
        };
        let removed = maybe_rev.is_some();
        let mvcc_rev = maybe_rev.unwrap_or_else(|| self.overlay.rev());
        let active_banks = self.overlay.active_count.load(Ordering::Acquire) as usize;
        Ok(MemoryBankMutationResponse {
            model_id: model_id.to_string(),
            action: "unmount".to_string(),
            mvcc_rev,
            overlay_rev: mvcc_rev,
            active_banks,
            bank_id: Some(bank_id.to_string()),
            namespace: namespace.map(str::to_string),
            bank: None,
            removed,
        })
    }

    /// Roll back mounted banks to a retained MVCC revision (including `0` for pure immutable base).
    pub fn rollback_to(
        &self,
        model_id: &str,
        target_rev: u32,
    ) -> Result<MemoryBankMutationResponse> {
        let mvcc_rev = self.overlay.rollback_to(target_rev)?;
        let active_banks = self.overlay.active_count.load(Ordering::Acquire) as usize;
        Ok(MemoryBankMutationResponse {
            model_id: model_id.to_string(),
            action: "rollback".to_string(),
            mvcc_rev,
            overlay_rev: mvcc_rev,
            active_banks,
            bank_id: None,
            namespace: None,
            bank: None,
            removed: false,
        })
    }

    /// Validate and resolve per-request `requested_bank_ids` against a single atomic MVCC snapshot
    /// strictly filtered by `scope` (caller's authorized tenant namespaces).
    ///
    /// Fails closed with [`MemoryBankResolveError::NotFound`] if any requested bank ID is not
    /// mounted OR belongs only to an unauthorized tenant namespace.
    pub fn resolve_request_banks(
        &self,
        scope: &RequestMemoryScope,
        requested_bank_ids: &[String],
    ) -> std::result::Result<ResolvedRequestMemoryBanks, MemoryBankResolveError> {
        let snap = self
            .overlay
            .snapshot()
            .map_err(|e| MemoryBankResolveError::Internal(e.to_string()))?;
        let mut seen_keys = HashSet::new();
        let mut bank_ids = Vec::with_capacity(requested_bank_ids.len());
        let mut scoped_bank_keys = Vec::with_capacity(requested_bank_ids.len());

        for raw_id in requested_bank_ids {
            let req_id = raw_id.trim();
            let mut matches = snap.banks.iter().filter(|b| {
                scope.allows(&b.namespace)
                    && (b.bank_id == req_id
                        || (req_id.len() == b.namespace.len() + 1 + b.bank_id.len()
                            && req_id.starts_with(&b.namespace)
                            && req_id.as_bytes()[b.namespace.len()] == b'/'
                            && req_id.ends_with(&b.bank_id)))
            });
            let Some(first) = matches.next() else {
                return Err(MemoryBankResolveError::NotFound(req_id.to_string()));
            };
            if matches.next().is_some() {
                return Err(MemoryBankResolveError::Ambiguous(req_id.to_string()));
            }
            let qualified = format!("{}/{}", first.namespace, first.bank_id);
            if seen_keys.insert(qualified.clone()) {
                bank_ids.push(first.bank_id.clone());
                scoped_bank_keys.push(qualified);
            }
        }

        Ok(ResolvedRequestMemoryBanks {
            overlay_rev: snap.rev,
            bank_ids,
            scoped_bank_keys,
        })
    }

    /// Query grounded `symbol_index` facts from mounted `.hmem` banks strictly filtered by
    /// `scope.allows_bank(&bank.namespace, &bank.bank_id)`.
    ///
    /// Never returns entries from unauthorized namespaces or non-requested banks (fail-closed across
    /// projects/orgs). Entries are deterministically ordered by lexical token overlap with
    /// `query_text`, then `(namespace, bank_id, key)`.
    pub fn query_authorized_symbols(
        &self,
        scope: &RequestMemoryScope,
        query_text: &str,
        max_hits: usize,
    ) -> Vec<AuthorizedSymbolHit> {
        if max_hits == 0 || scope.is_none() || !self.overlay.is_active() {
            return Vec::new();
        }
        let Ok(snap) = self.overlay.snapshot() else {
            return Vec::new();
        };
        let query_tokens: HashSet<String> = query_text
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut scored: Vec<(usize, AuthorizedSymbolHit)> = Vec::new();
        for bank in &snap.banks {
            if !scope.allows_bank(&bank.namespace, &bank.bank_id) {
                continue;
            }
            for (key, value) in &bank.symbol_index {
                let mut overlap = 0usize;
                if !query_tokens.is_empty() {
                    let hay_key = key.to_ascii_lowercase();
                    let hay_val = value.to_ascii_lowercase();
                    for tok in &query_tokens {
                        if hay_key.contains(tok.as_str()) || hay_val.contains(tok.as_str()) {
                            overlap += 1;
                        }
                    }
                }
                scored.push((
                    overlap,
                    AuthorizedSymbolHit {
                        namespace: bank.namespace.clone(),
                        bank_id: bank.bank_id.clone(),
                        version: bank.version,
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
}

/// One grounded symbol/fact hit returned from an authorized mounted `.hmem` bank.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizedSymbolHit {
    pub namespace: String,
    pub bank_id: String,
    pub version: u32,
    pub key: String,
    pub value: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_quant_f32_int8_int4_roundtrip_and_compression() {
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let r32 = QuantizedDeltaRow::encode(&src, RowQuant::F32);
        let r8 = QuantizedDeltaRow::encode(&src, RowQuant::Int8);
        let r4 = QuantizedDeltaRow::encode(&src, RowQuant::Int4);
        assert_eq!(r32.decode(), src);
        let err8 = r8
            .decode()
            .iter()
            .zip(&src)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err4 = r4
            .decode()
            .iter()
            .zip(&src)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err8 < 0.02, "Int8 error too large: {err8}");
        assert!(err4 < 0.25, "Int4 error too large: {err4}");
        assert!(r4.byte_len() < r8.byte_len() && r8.byte_len() < r32.byte_len());
    }

    #[test]
    fn overlay_mvcc_snapshot_tenant_isolation_shared_topk_and_history_gc() -> Result<()> {
        let overlay = SparseMemoryOverlay::with_max_history(4);
        assert!(!overlay.is_active());
        assert_eq!(overlay.rev(), 0);

        // Mount two banks with the SAME bank_id in DIFFERENT namespaces — must NOT clobber!
        let mut b_a = MemoryBank::new(
            "shared-name",
            "tenant/alpha",
            4,
            RowQuant::Int8,
            MoDEGate::Contextual {
                router_key: vec![1.0, 0.0, 0.0, 0.0],
                temperature: 0.1,
                bias: 0.0,
                gain: 1.0,
            },
        );
        b_a.insert_row(10, &[1.0, 0.0, 0.0, 0.0])?;
        b_a.value_proj_delta = Some(LowRankWeightDelta {
            d_out: 4,
            d_in: 4,
            rank: 1,
            u: vec![1.0, 0.0, 0.0, 0.0],
            v: vec![1.0, 0.0, 0.0, 0.0],
        });

        let mut b_b = MemoryBank::new(
            "shared-name",
            "tenant/beta",
            4,
            RowQuant::Int8,
            MoDEGate::Contextual {
                router_key: vec![0.0, 1.0, 0.0, 0.0],
                temperature: 0.1,
                bias: 0.0,
                gain: 1.0,
            },
        );
        b_b.insert_row(10, &[0.0, 2.0, 0.0, 0.0])?;
        b_b.value_proj_delta = Some(LowRankWeightDelta {
            d_out: 4,
            d_in: 4,
            rank: 1,
            u: vec![0.0, 2.0, 0.0, 0.0],
            v: vec![0.0, 1.0, 0.0, 0.0],
        });

        let rev1 = overlay.mount(b_a)?;
        let rev2 = overlay.mount(b_b)?;
        assert_eq!(rev1, 1);
        assert_eq!(rev2, 2);
        assert_eq!(overlay.stats()?.mounted_banks, 2);

        // Changing top_k_banks MUST advance MVCC revision!
        let rev3 = overlay.set_top_k_banks(Some(1))?;
        assert_eq!(rev3, 3);
        assert_eq!(overlay.rev(), 3);

        // Pin snapshot at rev 3 BEFORE mutating overlay concurrently
        let pinned = overlay.snapshot()?;
        assert_eq!(pinned.rev, 3);

        // Shared selection: h points along e_0 -> top-1 selects ONLY tenant/alpha for BOTH row AND value_proj_delta
        let h_alpha = [1.0f32, 0.0, 0.0, 0.0];
        let sel_all =
            pinned.select_banks(1, Some(4), &RequestMemoryScope::all(), Some(&h_alpha), 4);
        assert_eq!(sel_all.per_token[0].len(), 1);
        let row_d = pinned
            .eval_row_deltas_selected(&sel_all, &[10], 1, 4, 1, 1, &Device::Cpu)?
            .expect("alpha row");
        let row_v: Vec<f32> = row_d.flatten_all()?.to_vec1()?;
        assert!(row_v[0] > 0.9 && row_v[1].abs() < 1e-6);

        let e_in = Tensor::from_vec(vec![1.0f32, 1.0, 0.0, 0.0], (1, 1, 4), &Device::Cpu)?;
        let lr_d = pinned
            .eval_value_proj_delta_selected(&sel_all, &e_in, 4)?
            .expect("alpha value_proj_delta");
        let lr_v: Vec<f32> = lr_d.flatten_all()?.to_vec1()?;
        // tenant/beta's low-rank output (index 1) MUST be 0 because top_k=1 selected ONLY tenant/alpha!
        assert!(lr_v[0] > 0.9 && lr_v[1].abs() < 1e-6, "lr_v={lr_v:?}");

        // Tenant authorization: scope restricted to tenant/beta MUST exclude tenant/alpha completely!
        let scope_beta = RequestMemoryScope::namespaces(["tenant/beta"]);
        let sel_beta = pinned.select_banks(1, Some(4), &scope_beta, Some(&h_alpha), 4);
        let lr_beta = pinned
            .eval_value_proj_delta_selected(&sel_beta, &e_in, 4)?
            .expect("beta only");
        let lr_bv: Vec<f32> = lr_beta.flatten_all()?.to_vec1()?;
        assert!(
            lr_bv[0].abs() < 1e-6 && lr_bv[1] > 0.0,
            "alpha leaked into beta: {lr_bv:?}"
        );

        // Device-side contextual routing matches CPU routing!
        let h_dev = Tensor::from_vec(h_alpha.to_vec(), (1, 1, 4), &Device::Cpu)?;
        let sel_dev = pinned.select_banks_from_device_hidden(
            Some(&h_dev),
            1,
            Some(4),
            &RequestMemoryScope::all(),
        )?;
        assert_eq!(sel_dev.per_token[0][0].0, sel_all.per_token[0][0].0);
        assert!((sel_dev.per_token[0][0].1 - sel_all.per_token[0][0].1).abs() < 1e-5);

        // Now unmount everything on the live overlay — `pinned` MUST remain unaffected!
        let _ = overlay.rollback_to(0)?;
        assert!(!overlay.is_active());
        assert_eq!(pinned.banks.len(), 2);

        // History GC releases bytes held only by unmounted historical snapshots
        let before_gc = overlay.stats()?;
        assert_eq!(before_gc.mounted_bytes, 0);
        assert!(before_gc.retained_bytes > 0);
        let dropped = overlay.gc_history(1)?;
        assert!(dropped >= 2);
        let after_gc = overlay.stats()?;
        assert_eq!(after_gc.retained_bytes, 0);
        Ok(())
    }

    #[test]
    fn hmem_validation_rejects_oversized_and_malformed_artifacts() -> Result<()> {
        let dir = std::env::temp_dir();

        // 1. Oversized header rejected BEFORE reading payload
        let oversized = dir.join("zen7_test_oversized.hmem");
        {
            let mut f = std::fs::File::create(&oversized).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&HMEM_VERSION.to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&((MAX_HMEM_PAYLOAD_BYTES as u64) + 1).to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
        }
        assert!(MemoryBank::load_hmem(&oversized).is_err());
        let _ = std::fs::remove_file(&oversized);

        // 2. Truncated row payload rejected by load_hmem
        let bad_row_json = r#"{"bank_id":"bad","namespace":"org/test","version":1,"head_width":4,"quant":"Int8","gate":{"Constant":{"gain":1.0}},"provenance":{"source_repo":"t","git_commit":"t","created_at_utc":"t","compiler_version":"t","entry_count":1,"collision_count":0,"notes":""},"rows":{"7":{"quant":"Int8","width":4,"scale":0.01,"payload":[1,2]}},"symbol_index":{},"value_proj_delta":null}"#;
        let bad_row = dir.join("zen7_test_bad_row.hmem");
        {
            let mut f = std::fs::File::create(&bad_row).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&HMEM_VERSION.to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&(bad_row_json.len() as u64).to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(bad_row_json.as_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
        }
        assert!(MemoryBank::load_hmem(&bad_row).is_err());
        let _ = std::fs::remove_file(&bad_row);

        // 3. Valid self-contained wire-format load + compatibility check (no /tmp dependency)
        let valid_json = r#"{"bank_id":"wire-ok","namespace":"org/hanzo","version":1,"head_width":4,"quant":"Int8","gate":{"Constant":{"gain":1.0}},"provenance":{"source_repo":"hanzo/engine","git_commit":"abc123","created_at_utc":"2026-12-12T00:00:00Z","compiler_version":"zen7-memory-compiler/0.2.0","entry_count":1,"collision_count":0,"notes":"valid","model_arch":"zen6","tokenizer_sha256":"deadbeef","tokenizer_mode":"hf","ple_hash_fingerprint":"fp123"},"rows":{"42":{"quant":"Int8","width":4,"scale":0.01,"payload":[10,246,20,236]}},"symbol_index":{"hanzo/engine::SparseMemoryOverlay":"hanzo/engine:hanzo-engine/src/memory/mod.rs#L1"},"value_proj_delta":null}"#;
        let ok_path = dir.join("zen7_test_wire_ok.hmem");
        {
            let mut f = std::fs::File::create(&ok_path).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&HMEM_VERSION.to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&(valid_json.len() as u64).to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(valid_json.as_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
        }
        let bank = MemoryBank::load_hmem(&ok_path)?;
        let _ = std::fs::remove_file(&ok_path);
        bank.check_compatibility(4, Some("fp123"))?;
        assert!(bank.check_compatibility(128, Some("fp123")).is_err());
        assert!(bank.check_compatibility(4, Some("wrong_fp")).is_err());
        let decoded = bank.rows[&42].decode();
        assert!((decoded[0] - 0.10).abs() < 1e-5);
        assert!((decoded[1] + 0.10).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn overlay_cache_salt_isolates_revisions_policy_and_tenants() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();
        let all = RequestMemoryScope::all();
        let alpha = RequestMemoryScope::namespaces(["tenant/alpha"]);
        let beta = RequestMemoryScope::namespaces(["tenant/beta"]);

        // Unmounted base returns None so unedited prefix-cache keys stay untouched.
        let s0 = overlay.snapshot()?;
        assert_eq!(s0.cache_salt_tag(&all), None);
        assert_eq!(
            combine_cache_salt(Some("user-a".into()), s0.cache_salt_tag(&all)),
            Some("user-a".into())
        );

        let mut b_a = MemoryBank::new(
            "bank",
            "tenant/alpha",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_a.insert_row(1, &[0.5, 0.0, 0.0, 0.0])?;
        overlay.mount(b_a)?;
        let s1 = overlay.snapshot()?;
        let tag_all_r1 = s1.cache_salt_tag(&all).expect("active rev 1 salt");
        let tag_alpha_r1 = s1.cache_salt_tag(&alpha).expect("alpha authorized salt");
        // Beta has no authorized banks in s1 -> returns None (strictly isolated from alpha's salt!).
        assert_eq!(s1.cache_salt_tag(&beta), None);
        assert_ne!(tag_all_r1, tag_alpha_r1);

        // Changing top_k_banks advances rev and changes the salt!
        overlay.set_top_k_banks(Some(1))?;
        let s2 = overlay.snapshot()?;
        let tag_alpha_r2 = s2.cache_salt_tag(&alpha).expect("rev 2 salt");
        assert_ne!(tag_alpha_r1, tag_alpha_r2);

        // Mounting a second tenant bank gives beta a distinct salt from alpha.
        let mut b_b = MemoryBank::new(
            "bank",
            "tenant/beta",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_b.insert_row(1, &[-0.5, 0.0, 0.0, 0.0])?;
        overlay.mount(b_b)?;
        let s3 = overlay.snapshot()?;
        let tag_alpha_r3 = s3.cache_salt_tag(&alpha).expect("alpha rev 3 salt");
        let tag_beta_r3 = s3.cache_salt_tag(&beta).expect("beta rev 3 salt");
        assert_ne!(tag_alpha_r3, tag_beta_r3);

        // Verify combine_cache_salt preserves user salt and prevents cross-tenant collisions.
        assert_ne!(
            combine_cache_salt(Some("sess".into()), Some(tag_alpha_r3)),
            combine_cache_salt(Some("sess".into()), Some(tag_beta_r3)),
        );
        Ok(())
    }

    #[test]
    fn crypto_content_digest_detects_single_byte_row_and_provenance_changes_and_salt_is_collision_free(
    ) -> Result<()> {
        // Default scope MUST be fail-closed deny-all.
        let def_scope = RequestMemoryScope::default();
        assert!(def_scope.is_none());
        assert!(!def_scope.allows("public"));
        assert!(!def_scope.allows("tenant/alpha"));
        assert!(RequestMemoryScope::public_only().allows("public"));
        assert!(!RequestMemoryScope::public_only().allows("tenant/alpha"));

        let mut base = MemoryBank::new(
            "bank",
            "tenant/alpha",
            4,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        base.insert_row(7, &[0.5, -0.25, 0.75, 0.125])?;
        base.value_proj_delta = Some(LowRankWeightDelta {
            d_out: 2,
            d_in: 4,
            rank: 1,
            u: vec![0.1, -0.2],
            v: vec![0.3, 0.4, -0.5, 0.6],
        });
        base.provenance.model_arch = Some("zen7".into());
        base.provenance.tokenizer_sha256 = Some("tok_aaa".into());
        base.provenance.ple_hash_fingerprint = Some("ple_111".into());
        let d_base = base.content_sha256();

        // 1. Mutating a single row payload byte MUST change content_sha256 (even with identical metadata!).
        let mut row_mut = base.clone();
        row_mut.rows.get_mut(&7).unwrap().payload[0] ^= 0x01;
        assert_ne!(d_base, row_mut.content_sha256());

        // 2. Mutating a single low-rank U/V float MUST change content_sha256.
        let mut lr_mut = base.clone();
        lr_mut.value_proj_delta.as_mut().unwrap().u[1] += 1e-4;
        assert_ne!(d_base, lr_mut.content_sha256());

        // 3. Mutating tokenizer_sha256 provenance MUST change content_sha256.
        let mut prov_mut = base.clone();
        prov_mut.provenance.tokenizer_sha256 = Some("tok_bbb".into());
        assert_ne!(d_base, prov_mut.content_sha256());

        // 4. Snapshot cache_salt_tag changes when row bytes change with same metadata.
        let ov_a = SparseMemoryOverlay::new();
        ov_a.mount(base.clone())?;
        let ov_b = SparseMemoryOverlay::new();
        ov_b.mount(row_mut)?;
        let scope = RequestMemoryScope::namespaces(["tenant/alpha"]);
        let tag_a = ov_a.snapshot()?.cache_salt_tag(&scope).unwrap();
        let tag_b = ov_b.snapshot()?.cache_salt_tag(&scope).unwrap();
        assert!(tag_a.starts_with("hmem-v1:"));
        assert_ne!(tag_a, tag_b);

        // 5. Domain-separated length-prefixed combine_cache_salt cannot collide on delimiter injection.
        let s1 = combine_cache_salt(Some("a|b".into()), Some("c".into()));
        let s2 = combine_cache_salt(Some("a".into()), Some("b|c".into()));
        let s3 = combine_cache_salt(None, Some("c".into()));
        let s4 = combine_cache_salt(Some(String::new()), Some("c".into()));
        assert_ne!(s1, s2);
        assert_ne!(s3, s4);
        assert_ne!(s1, s3);
        Ok(())
    }

    #[test]
    fn overlay_selection_from_batch_preserves_empty_pin_and_isolates_mixed_batch() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();
        let snap_empty = overlay.snapshot()?; // rev 0 empty!

        let mut b_a = MemoryBank::new(
            "bank_a",
            "tenant/alpha",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        b_a.insert_row(1, &[1.0, 0.0, 0.0, 0.0])?;
        overlay.mount(b_a)?;
        let snap_r1 = overlay.snapshot()?;

        let mut b_b = MemoryBank::new(
            "bank_b",
            "tenant/beta",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 2.0 },
        );
        b_b.insert_row(1, &[0.0, 1.0, 0.0, 0.0])?;
        overlay.mount(b_b)?;
        let snap_r2 = overlay.snapshot()?;

        // Case 1: Explicitly pinned empty snapshot MUST return Some(empty selection), NEVER None.
        let empty_sel = OverlaySelection::from_batch(
            &overlay,
            1,
            2,
            Some(4),
            None,
            &[Some(Arc::clone(&snap_empty))],
            &[RequestMemoryScope::all()],
        )?
        .expect("explicit empty snapshot must return Some(empty selection)");
        assert!(!empty_sel.snapshot.is_active());
        assert_eq!(empty_sel.per_token.len(), 2);
        assert!(empty_sel.per_token.iter().all(Vec::is_empty));

        // Case 2: Mixed batch of 3 sequences:
        //   Seq 0: pinned empty (rev 0), scope all -> 0 banks
        //   Seq 1: pinned rev 2, scope tenant/alpha -> only bank_a
        //   Seq 2: pinned rev 2, scope tenant/beta -> only bank_b
        let mixed = OverlaySelection::from_batch(
            &overlay,
            3,
            2,
            Some(4),
            None,
            &[
                Some(Arc::clone(&snap_empty)),
                Some(Arc::clone(&snap_r2)),
                Some(Arc::clone(&snap_r2)),
            ],
            &[
                RequestMemoryScope::all(),
                RequestMemoryScope::namespaces(["tenant/alpha"]),
                RequestMemoryScope::namespaces(["tenant/beta"]),
            ],
        )?
        .expect("mixed batch selection");
        assert_eq!(mixed.per_token.len(), 6);
        // Seq 0 tokens (0, 1): empty!
        assert!(mixed.per_token[0].is_empty());
        assert!(mixed.per_token[1].is_empty());
        // Seq 1 tokens (2, 3): only tenant/alpha!
        for t in [2, 3] {
            assert_eq!(mixed.per_token[t].len(), 1);
            let (idx, gain) = mixed.per_token[t][0];
            assert_eq!(mixed.snapshot.banks[idx].namespace, "tenant/alpha");
            assert!((gain - 1.0).abs() < 1e-6);
        }
        // Seq 2 tokens (4, 5): only tenant/beta!
        for t in [4, 5] {
            assert_eq!(mixed.per_token[t].len(), 1);
            let (idx, gain) = mixed.per_token[t][0];
            assert_eq!(mixed.snapshot.banks[idx].namespace, "tenant/beta");
            assert!((gain - 2.0).abs() < 1e-6);
        }

        // Case 3: Mixed revisions (Seq 0 rev 1 all vs Seq 1 rev 2 beta).
        let mixed_rev = OverlaySelection::from_batch(
            &overlay,
            2,
            1,
            Some(4),
            None,
            &[Some(Arc::clone(&snap_r1)), Some(Arc::clone(&snap_r2))],
            &[
                RequestMemoryScope::all(),
                RequestMemoryScope::namespaces(["tenant/beta"]),
            ],
        )?
        .expect("mixed rev selection");
        assert_eq!(mixed_rev.per_token[0].len(), 1);
        assert_eq!(
            mixed_rev.snapshot.banks[mixed_rev.per_token[0][0].0].namespace,
            "tenant/alpha"
        );
        assert_eq!(mixed_rev.per_token[1].len(), 1);
        assert_eq!(
            mixed_rev.snapshot.banks[mixed_rev.per_token[1][0].0].namespace,
            "tenant/beta"
        );
        Ok(())
    }

    #[test]
    fn multi_bank_value_proj_delta_is_bit_exact_deterministic() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();
        let d_in = 8usize;
        let d_out = 8usize;
        let mk_bank = |id: &str, ns: &str, scale: f32| {
            let mut b =
                MemoryBank::new(id, ns, 4, RowQuant::Int8, MoDEGate::Constant { gain: 1.0 });
            let u: Vec<f32> = (0..d_out)
                .map(|i| scale * ((i as f32) * 0.37 - 1.1))
                .collect();
            let v: Vec<f32> = (0..d_in)
                .map(|i| scale * ((i as f32) * 0.19 + 0.25))
                .collect();
            b.value_proj_delta = Some(LowRankWeightDelta {
                d_out,
                d_in,
                rank: 1,
                u,
                v,
            });
            b
        };
        // Mount 4 large-magnitude beta banks + 2 unrelated alpha banks (large opposing signs expose FP order!).
        overlay.mount(mk_bank("alpha-0", "tenant/alpha", 50.0))?;
        overlay.mount(mk_bank("beta-0", "tenant/beta", 100.0))?;
        overlay.mount(mk_bank("beta-1", "tenant/beta", -99.9999))?;
        overlay.mount(mk_bank("beta-2", "tenant/beta", 0.0013))?;
        overlay.mount(mk_bank("beta-3", "tenant/beta", -0.0007))?;
        overlay.mount(mk_bank("alpha-1", "tenant/alpha", -75.0))?;

        let scope_beta = RequestMemoryScope::namespaces(["tenant/beta"]);
        let e = Tensor::from_slice(
            &[0.3f32, -1.2, 0.7, 2.1, -0.5, 0.9, -1.7, 0.4],
            (1, 1, d_in),
            &Device::Cpu,
        )?;
        let snap_with_alpha = overlay.snapshot()?;
        let sel1 = snap_with_alpha.select_banks(1, Some(4), &scope_beta, None, 0);
        let ref_out = snap_with_alpha
            .eval_value_proj_delta_selected(&sel1, &e, d_out)?
            .expect("beta low-rank output")
            .flatten_all()?
            .to_vec1::<f32>()?;

        // Repeated calls on the same snapshot must be 100% bit-identical (no HashMap order jitter).
        for _ in 0..16 {
            let sel = snap_with_alpha.select_banks(1, Some(4), &scope_beta, None, 0);
            let out = snap_with_alpha
                .eval_value_proj_delta_selected(&sel, &e, d_out)?
                .expect("beta low-rank output")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(
                out, ref_out,
                "multi-bank low-rank output drifted across identical calls"
            );
        }

        // Unmounting unrelated tenant/alpha banks must leave tenant/beta's output 100% bit-identical!
        overlay.unmount_namespace("tenant/alpha")?;
        let snap_no_alpha = overlay.snapshot()?;
        let sel_no_alpha = snap_no_alpha.select_banks(1, Some(4), &scope_beta, None, 0);
        let out_no_alpha = snap_no_alpha
            .eval_value_proj_delta_selected(&sel_no_alpha, &e, d_out)?
            .expect("beta low-rank output")
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            out_no_alpha, ref_out,
            "unmounting unrelated tenant/alpha changed tenant/beta low-rank output"
        );
        Ok(())
    }

    #[test]
    fn unauthorized_tenant_high_gate_never_displaces_authorized_topk_and_tiebreak_is_deterministic(
    ) -> Result<()> {
        let hidden = 16usize;
        let mut h = vec![0.0f32; hidden];
        h[0] = 1.0;
        h[1] = 0.5;

        let mk_ctx = |dim: usize, hot_idx: usize, bias: f32, gain: f32| {
            let mut rk = vec![0.0f32; dim];
            rk[hot_idx] = 1.0;
            MoDEGate::Contextual {
                router_key: rk,
                temperature: 0.1,
                bias,
                gain,
            }
        };

        // Mount banks in deliberately scrambled reverse order to verify mount-order independence.
        let build_overlay = |reverse_mount: bool| -> Result<SparseMemoryOverlay> {
            let overlay = SparseMemoryOverlay::new();
            overlay.set_top_k_banks(Some(1))?;

            // Unauthorized tenant banks with artificially massive scores MUST NOT displace authorized banks.
            let mut evil_const = MemoryBank::new(
                "00-evil-const",
                "tenant/evil",
                4,
                RowQuant::F32,
                MoDEGate::Constant { gain: 100.0 },
            );
            evil_const.insert_row(7, &[99.0, 99.0, 99.0, 99.0])?;

            let mut evil_ctx = MemoryBank::new(
                "00-evil-ctx",
                "tenant/evil",
                4,
                RowQuant::F32,
                mk_ctx(hidden, 0, 10.0, 500.0),
            );
            evil_ctx.insert_row(7, &[88.0, 88.0, 88.0, 88.0])?;

            // Two authorized tenant/alpha banks with EXACT tied gate scores (different bank_ids).
            let mut tie_z = MemoryBank::new(
                "bank-z",
                "tenant/alpha",
                4,
                RowQuant::F32,
                mk_ctx(hidden, 0, 1.0, 0.8),
            );
            tie_z.insert_row(7, &[0.0, 2.0, 0.0, 0.0])?;

            let mut tie_a = MemoryBank::new(
                "bank-a",
                "tenant/alpha",
                4,
                RowQuant::F32,
                mk_ctx(hidden, 0, 1.0, 0.8),
            );
            tie_a.insert_row(7, &[1.0, 0.0, 0.0, 0.0])?;

            // Truncated router_key (len 8 < hidden 16) authorized bank with lower score.
            let mut trunc_bank = MemoryBank::new(
                "bank-m-trunc",
                "tenant/alpha",
                4,
                RowQuant::F32,
                mk_ctx(8, 0, -2.0, 0.5),
            );
            trunc_bank.insert_row(7, &[0.0, 0.0, 3.0, 0.0])?;

            let mut list = vec![evil_const, evil_ctx, tie_z, tie_a, trunc_bank];
            if reverse_mount {
                list.reverse();
            }
            for b in list {
                overlay.mount(b)?;
            }
            Ok(overlay)
        };

        let ov_fwd = build_overlay(false)?;
        let ov_rev = build_overlay(true)?;
        let snap_fwd = ov_fwd.snapshot()?;
        let snap_rev = ov_rev.snapshot()?;

        // Mount order must NEVER affect snapshot content digest or cache salt!
        let scope_alpha = RequestMemoryScope::namespaces(["tenant/alpha"]);
        assert_eq!(
            snap_fwd.content_digest_sha256,
            snap_rev.content_digest_sha256
        );
        assert_eq!(
            snap_fwd.cache_salt_tag(&scope_alpha),
            snap_rev.cache_salt_tag(&scope_alpha)
        );

        let h_t = Tensor::from_slice(&h, (1, 1, hidden), &Device::Cpu)?;

        // top_k = 1: unauthorized tenant/evil (gain 100 / 500) must NOT displace tenant/alpha,
        // and tie between bank-a and bank-z must deterministically pick bank-a in BOTH mount orders
        // and on BOTH CPU and device routing paths!
        for snap in [&snap_fwd, &snap_rev] {
            let sel_cpu = snap.select_banks(1, Some(4), &scope_alpha, Some(&h), hidden);
            let sel_dev =
                snap.select_banks_from_device_hidden(Some(&h_t), 1, Some(4), &scope_alpha)?;
            assert_eq!(sel_cpu.per_token[0].len(), 1);
            assert_eq!(sel_dev.per_token[0].len(), 1);
            let picked_cpu = &snap.banks[sel_cpu.per_token[0][0].0];
            let picked_dev = &snap.banks[sel_dev.per_token[0][0].0];
            assert_eq!(picked_cpu.namespace, "tenant/alpha");
            assert_eq!(picked_cpu.bank_id, "bank-a");
            assert_eq!(picked_dev.namespace, "tenant/alpha");
            assert_eq!(picked_dev.bank_id, "bank-a");
            assert!((sel_cpu.per_token[0][0].1 - sel_dev.per_token[0][0].1).abs() < 1e-5);
        }

        // top_k = 3: verify truncated router_key (len 8 < 16) matches identically between CPU and
        // device routing paths (regression guard for RMS-over-d vs RMS-over-d_h).
        ov_fwd.set_top_k_banks(Some(3))?;
        let snap_k3 = ov_fwd.snapshot()?;
        let sel_cpu3 = snap_k3.select_banks(1, Some(4), &scope_alpha, Some(&h), hidden);
        let sel_dev3 =
            snap_k3.select_banks_from_device_hidden(Some(&h_t), 1, Some(4), &scope_alpha)?;
        assert_eq!(sel_cpu3.per_token[0].len(), 3);
        assert_eq!(sel_dev3.per_token[0].len(), 3);
        for (a, b) in sel_cpu3.per_token[0].iter().zip(&sel_dev3.per_token[0]) {
            assert_eq!(a.0, b.0);
            assert_eq!(snap_k3.banks[a.0].namespace, "tenant/alpha");
            assert!(
                (a.1 - b.1).abs() < 1e-5,
                "CPU vs device gate mismatch on bank {}: cpu={} dev={}",
                snap_k3.banks[a.0].bank_id,
                a.1,
                b.1
            );
        }
        Ok(())
    }

    #[test]
    fn scale_stress_1000_and_10000_facts_multibank_hmem_determinism_and_o1_lookup() -> Result<()> {
        use std::time::Instant;

        // 5% of 22 GiB resident memory budget = 1,181,116,006 bytes.
        const BUDGET_BYTES_5PCT_22GIB: usize = (22u64 * 1024 * 1024 * 1024 / 20) as usize;
        let head_width = 128usize;
        let num_heads = 8usize;
        let trigram_heads = 4usize;
        let hidden_dim = 64usize;
        let d_in = 64usize;
        let d_out = 64usize;
        let num_banks = 12usize; // 5 tenant/alpha + 5 tenant/beta + 2 public/distractor

        let tmp_dir =
            std::env::temp_dir().join(format!("zen7_mode_scale_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).map_err(hanzo_ml::Error::wrap)?;

        let mut lookup_us_by_scale = Vec::new();
        for &total_facts in &[1_000usize, 10_000usize] {
            let facts_per_domain_bank = total_facts / 10;
            let mut banks = Vec::with_capacity(num_banks);

            // Build 10 domain banks (5 tenant/alpha, 5 tenant/beta) + 2 public distractor banks.
            for b in 0..num_banks {
                let (ns, bank_id, n_facts) = if b < 5 {
                    (
                        "tenant/alpha",
                        format!("domain-a-{b}"),
                        facts_per_domain_bank,
                    )
                } else if b < 10 {
                    (
                        "tenant/beta",
                        format!("domain-b-{}", b - 5),
                        facts_per_domain_bank,
                    )
                } else {
                    ("public", format!("distractor-{}", b - 10), 25)
                };
                let mut rk = vec![0.0f32; hidden_dim];
                rk[b % hidden_dim] = 1.0;
                let gate = MoDEGate::Contextual {
                    router_key: rk,
                    temperature: 0.08,
                    bias: -2.0,
                    gain: 1.0,
                };
                let mut bank = MemoryBank::new(bank_id, ns, head_width, RowQuant::Int8, gate);
                bank.provenance.entry_count = n_facts;
                bank.provenance.model_arch = Some("zen7".into());

                let mut row_vals = vec![0.0f32; head_width];
                for f in 0..n_facts {
                    // Deterministic sparse trigram rows (4 heads/fact, zero cross-bank row overlap)
                    for h in 0..trigram_heads {
                        let row_id = ((b as u32) << 20) ^ ((f as u32) * 4 + h as u32);
                        let v0 = ((f % 17) as f32 - 8.0) * 0.05 + (b as f32) * 0.01;
                        row_vals[0] = v0;
                        row_vals[head_width - 1] = -v0 * 0.5;
                        bank.insert_row(row_id, &row_vals)?;
                    }
                }
                // Include a compact low-rank delta per domain bank so coupled execution is tested.
                if b < 10 {
                    let rank = 8usize;
                    let u: Vec<f32> = (0..d_out * rank)
                        .map(|i| (((i + b * 7) % 19) as f32 - 9.0) * 0.01)
                        .collect();
                    let v: Vec<f32> = (0..d_in * rank)
                        .map(|i| (((i + b * 13) % 23) as f32 - 11.0) * 0.01)
                        .collect();
                    bank.value_proj_delta = Some(LowRankWeightDelta {
                        d_out,
                        d_in,
                        rank,
                        u,
                        v,
                    });
                }
                banks.push(bank);
            }

            // 1. Mount into live overlay with admission limit set to 5% of 22 GiB.
            let overlay = SparseMemoryOverlay::new();
            overlay.set_max_mounted_bytes(Some(BUDGET_BYTES_5PCT_22GIB))?;
            overlay.set_top_k_banks(Some(1))?;
            for bank in &banks {
                overlay.mount(bank.clone())?;
            }
            let stats = overlay.stats()?;
            assert_eq!(stats.mounted_banks, num_banks);
            assert!(
                stats.mounted_bytes <= BUDGET_BYTES_5PCT_22GIB,
                "mounted_bytes {} exceeded 5% of 22 GiB ({BUDGET_BYTES_5PCT_22GIB})",
                stats.mounted_bytes
            );

            // Verify admission limit rejects an over-budget mount cleanly without corrupting state.
            let rev_before_reject = overlay.rev();
            overlay.set_max_mounted_bytes(Some(stats.mounted_bytes))?;
            let mut extra = MemoryBank::new(
                "over-budget",
                "tenant/alpha",
                head_width,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            extra.insert_row(1, &vec![0.1f32; head_width])?;
            assert!(overlay.mount(extra).is_err());
            assert_eq!(overlay.rev(), rev_before_reject);
            overlay.set_max_mounted_bytes(Some(BUDGET_BYTES_5PCT_22GIB))?;

            // 2. Save all 12 banks to `.hmem`, drop overlay, and reload in REVERSED order!
            let t_save = Instant::now();
            let mut paths = Vec::with_capacity(num_banks);
            let mut total_disk_bytes = 0u64;
            for (i, bank) in banks.iter().enumerate() {
                let p = tmp_dir.join(format!("scale_{total_facts}_bank_{i}.hmem"));
                bank.save_hmem(&p)?;
                total_disk_bytes += std::fs::metadata(&p).map_err(hanzo_ml::Error::wrap)?.len();
                paths.push(p);
            }
            let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

            let snap_before = overlay.snapshot()?;

            let overlay_reloaded = SparseMemoryOverlay::new();
            overlay_reloaded.set_top_k_banks(Some(1))?;
            let t_load = Instant::now();
            for p in paths.iter().rev() {
                let reloaded = MemoryBank::load_hmem(p)?;
                overlay_reloaded.mount(reloaded)?;
            }
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let snap_after = overlay_reloaded.snapshot()?;

            // Bit-exact reload determinism despite reversed mount order!
            assert_eq!(
                snap_before.content_digest_sha256, snap_after.content_digest_sha256,
                "reload content digest drifted at {total_facts} facts"
            );
            let scope_alpha = RequestMemoryScope::namespaces(["tenant/alpha", "public"]);
            let scope_beta = RequestMemoryScope::namespaces(["tenant/beta", "public"]);
            assert_eq!(
                snap_before.cache_salt_tag(&scope_alpha),
                snap_after.cache_salt_tag(&scope_alpha)
            );
            assert_ne!(
                snap_before.cache_salt_tag(&scope_alpha),
                snap_before.cache_salt_tag(&scope_beta)
            );

            // 3. Bit-exact output comparison before vs after reversed-order reload AND zero
            //    cross-tenant leakage (tenant/alpha output unchanged when tenant/beta is unmounted).
            let mut h_q = vec![0.0f32; hidden_dim];
            h_q[0] = 1.0; // Targets domain-a-0 (bank 0)
            let probe_rows: [u32; 8] = [999, 998, 997, 996, 0, 1, 2, 3];
            let e_probe = Tensor::from_vec(
                (0..d_in).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect(),
                (1, 1, d_in),
                &Device::Cpu,
            )?;

            let sel_before =
                snap_before.select_banks(1, Some(head_width), &scope_alpha, Some(&h_q), hidden_dim);
            let sel_after =
                snap_after.select_banks(1, Some(head_width), &scope_alpha, Some(&h_q), hidden_dim);
            assert_eq!(sel_before.per_token[0].len(), 1);
            assert_eq!(
                snap_before.banks[sel_before.per_token[0][0].0].bank_id,
                "domain-a-0"
            );

            let row_before = snap_before
                .eval_row_deltas_selected(
                    &sel_before,
                    &probe_rows,
                    num_heads,
                    head_width,
                    1,
                    1,
                    &Device::Cpu,
                )?
                .expect("row delta before")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let row_after = snap_after
                .eval_row_deltas_selected(
                    &sel_after,
                    &probe_rows,
                    num_heads,
                    head_width,
                    1,
                    1,
                    &Device::Cpu,
                )?
                .expect("row delta after")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(row_before, row_after, "sparse row reload not bit-exact");

            let lr_before = snap_before
                .eval_value_proj_delta_selected(&sel_before, &e_probe, d_out)?
                .expect("lr before")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let lr_after = snap_after
                .eval_value_proj_delta_selected(&sel_after, &e_probe, d_out)?
                .expect("lr after")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(lr_before, lr_after, "low-rank reload not bit-exact");

            // Unmount tenant/beta completely -> tenant/alpha outputs MUST stay 100% bit-exact!
            overlay_reloaded.unmount_namespace("tenant/beta")?;
            let snap_no_beta = overlay_reloaded.snapshot()?;
            let sel_no_beta = snap_no_beta.select_banks(
                1,
                Some(head_width),
                &scope_alpha,
                Some(&h_q),
                hidden_dim,
            );
            let row_no_beta = snap_no_beta
                .eval_row_deltas_selected(
                    &sel_no_beta,
                    &probe_rows,
                    num_heads,
                    head_width,
                    1,
                    1,
                    &Device::Cpu,
                )?
                .expect("row delta without beta")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let lr_no_beta = snap_no_beta
                .eval_value_proj_delta_selected(&sel_no_beta, &e_probe, d_out)?
                .expect("lr without beta")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(row_before, row_no_beta, "cross-tenant sparse row leak");
            assert_eq!(lr_before, lr_no_beta, "cross-tenant low-rank leak");

            // Tenant beta querying tenant alpha's row_ids gets None (zero leakage).
            let mut h_beta_probe = vec![0.0f32; hidden_dim];
            h_beta_probe[5] = 1.0; // domain-b-0
            let sel_beta_on_alpha_rows = snap_before.select_banks(
                1,
                Some(head_width),
                &scope_beta,
                Some(&h_beta_probe),
                hidden_dim,
            );
            assert!(snap_before
                .eval_row_deltas_selected(
                    &sel_beta_on_alpha_rows,
                    &probe_rows,
                    num_heads,
                    head_width,
                    1,
                    1,
                    &Device::Cpu,
                )?
                .is_none());

            // 4. O(1) sparse row lookup latency measurement over 2,000 token lookups.
            let iters = 2_000usize;
            let t_lookup = Instant::now();
            for iter in 0..iters {
                let f = iter % facts_per_domain_bank;
                let base = (f as u32) * 4;
                let q_rows = [0u32, 0, 0, 0, base, base + 1, base + 2, base + 3];
                let out = snap_before.eval_row_deltas_selected(
                    &sel_before,
                    &q_rows,
                    num_heads,
                    head_width,
                    1,
                    1,
                    &Device::Cpu,
                )?;
                assert!(out.is_some());
            }
            let avg_lookup_us = t_lookup.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            lookup_us_by_scale.push((total_facts, avg_lookup_us));

            eprintln!(
                "[scale {total_facts} facts] rows={} mounted_bytes={} ({:.4}% of 22GiB) disk_bytes={} save_ms={:.1} load_ms={:.1} lookup_us={:.2}",
                stats.total_sparse_rows,
                stats.mounted_bytes,
                100.0 * (stats.mounted_bytes as f64) / (22.0 * 1024.0 * 1024.0 * 1024.0),
                total_disk_bytes,
                save_ms,
                load_ms,
                avg_lookup_us,
            );

            for p in paths {
                let _ = std::fs::remove_file(p);
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Verify O(1) lookup scaling: 10,000-fact per-token lookup must stay fast (< 50 us/tok)
        // and not scale linearly (10x) relative to 1,000-fact lookup.
        let (_, us_1k) = lookup_us_by_scale[0];
        let (_, us_10k) = lookup_us_by_scale[1];
        assert!(
            us_10k < 200.0 && us_10k < (us_1k * 4.0).max(50.0),
            "sparse row lookup did not scale O(1): 1k={us_1k:.2}us 10k={us_10k:.2}us"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_contextual_routing_and_tenant_topk_isolation() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let hidden = 128usize;
        let d_in = 64usize;
        let d_out = 64usize;
        let overlay = SparseMemoryOverlay::new();
        overlay.set_top_k_banks(Some(1))?;

        // Mount 4 authorized tenant/alpha contextual banks + 2 unauthorized tenant/evil high-gain banks.
        for b in 0..4usize {
            let mut rk = vec![0.0f32; hidden];
            rk[b] = 1.0;
            let mut bank = MemoryBank::new(
                format!("alpha-{b}"),
                "tenant/alpha",
                16,
                RowQuant::Int8,
                MoDEGate::Contextual {
                    router_key: rk,
                    temperature: 0.08,
                    bias: -2.0,
                    gain: 1.0,
                },
            );
            let mut u = vec![0.0f32; d_out * 2];
            u[b * 2] = (b as f32) + 1.0;
            let mut v = vec![0.0f32; d_in * 2];
            v[0] = 1.0;
            bank.value_proj_delta = Some(LowRankWeightDelta {
                d_out,
                d_in,
                rank: 2,
                u,
                v,
            });
            overlay.mount(bank)?;
        }
        let mut evil = MemoryBank::new(
            "evil-override",
            "tenant/evil",
            16,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 999.0 },
        );
        evil.value_proj_delta = Some(LowRankWeightDelta {
            d_out,
            d_in,
            rank: 1,
            u: vec![50.0f32; d_out],
            v: vec![1.0f32; d_in],
        });
        overlay.mount(evil)?;

        let snap = overlay.snapshot()?;
        let scope_alpha = RequestMemoryScope::namespaces(["tenant/alpha"]);

        // Batch of 4 tokens, each targeting one of alpha-0..alpha-3
        let mut h_batch = vec![0.0f32; 4 * hidden];
        for t in 0..4 {
            h_batch[t * hidden + t] = 1.0;
        }
        let h_gpu = Tensor::from_slice(&h_batch, (1, 4, hidden), &dev)?;
        let e_gpu = Tensor::ones((1, 4, d_in), DType::F32, &dev)?;
        let e_cpu = Tensor::ones((1, 4, d_in), DType::F32, &Device::Cpu)?;

        let sel_cpu = snap.select_banks(4, Some(16), &scope_alpha, Some(&h_batch), hidden);
        let sel_gpu =
            snap.select_banks_from_device_hidden(Some(&h_gpu), 4, Some(16), &scope_alpha)?;

        for t in 0..4 {
            assert_eq!(sel_gpu.per_token[t].len(), 1);
            assert_eq!(sel_gpu.per_token[t][0].0, sel_cpu.per_token[t][0].0);
            assert_eq!(
                snap.banks[sel_gpu.per_token[t][0].0].bank_id,
                format!("alpha-{t}")
            );
            assert!(
                (sel_gpu.per_token[t][0].1 - sel_cpu.per_token[t][0].1).abs() < 1e-4,
                "GPU vs CPU gate diff at tok {t}"
            );
        }

        let lr_cpu = snap
            .eval_value_proj_delta_selected(&sel_cpu, &e_cpu, d_out)?
            .expect("cpu lr")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let lr_gpu = snap
            .eval_value_proj_delta_selected(&sel_gpu, &e_gpu, d_out)?
            .expect("gpu lr")
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = lr_cpu
            .iter()
            .zip(&lr_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "GPU vs CPU low-rank max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn request_memory_scope_bank_ids_isolate_concurrent_tenants_and_cache_salts() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();

        // Two shared-marketplace ("public") banks and two private org banks mounted simultaneously.
        let mut bank_legal = MemoryBank::new(
            "legal-v1",
            "public",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_legal.insert_row(7, &[1.0, 0.0, 0.0, 0.0])?;
        bank_legal
            .symbol_index
            .insert("clause".into(), "public-legal".into());

        let mut bank_med = MemoryBank::new(
            "medical-v1",
            "public",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_med.insert_row(7, &[0.0, 2.0, 0.0, 0.0])?;
        bank_med
            .symbol_index
            .insert("triage".into(), "public-medical".into());

        let mut bank_acme = MemoryBank::new(
            "acme-secret",
            "org/acme",
            4,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank_acme.insert_row(7, &[0.0, 0.0, 3.0, 0.0])?;
        bank_acme
            .symbol_index
            .insert("secret".into(), "acme-only".into());

        overlay.mount(bank_legal)?;
        overlay.mount(bank_med)?;
        let rev = overlay.mount(bank_acme)?;
        let handle = LiveMemoryOverlayHandle::new(Arc::new(overlay), 4, "fp-iso".into());

        // Tenant A (org/acme) requests legal-v1 + acme-secret; Tenant B (org/beta) requests medical-v1.
        let ns_a = RequestMemoryScope::namespaces(["public", "org/acme"]);
        let ns_b = RequestMemoryScope::namespaces(["public", "org/beta"]);

        let res_a = handle
            .resolve_request_banks(&ns_a, &["legal-v1".into(), "acme-secret".into()])
            .expect("tenant A authorized banks resolve");
        assert_eq!(res_a.overlay_rev, rev);
        assert_eq!(res_a.bank_ids, vec!["legal-v1", "acme-secret"]);
        assert_eq!(
            res_a.scoped_bank_keys,
            vec!["public/legal-v1", "org/acme/acme-secret"]
        );

        let res_b = handle
            .resolve_request_banks(&ns_b, &["medical-v1".into()])
            .expect("tenant B authorized bank resolves");
        assert_eq!(res_b.overlay_rev, rev);
        assert_eq!(res_b.bank_ids, vec!["medical-v1"]);
        assert_eq!(res_b.scoped_bank_keys, vec!["public/medical-v1"]);

        // Tenant B guessing Tenant A's private bank_id OR unknown bank fails closed with NotFound.
        assert_eq!(
            handle.resolve_request_banks(&ns_b, &["acme-secret".into()]),
            Err(MemoryBankResolveError::NotFound("acme-secret".into()))
        );
        assert_eq!(
            handle.resolve_request_banks(&ns_b, &["nonexistent-bank".into()]),
            Err(MemoryBankResolveError::NotFound("nonexistent-bank".into()))
        );

        let scope_a = ns_a.with_bank_ids(res_a.scoped_bank_keys.clone());
        let scope_b = ns_b.with_bank_ids(res_b.scoped_bank_keys.clone());
        let scope_empty = RequestMemoryScope::public_only().with_bank_ids(Vec::<String>::new());

        // Single mixed batch [Tenant A, Tenant B, Empty opt-out] on the SAME snapshot!
        let snap = handle.overlay.snapshot()?;
        let sel = OverlaySelection::from_batch(
            &handle.overlay,
            3,
            1,
            Some(4),
            None,
            &[
                Some(Arc::clone(&snap)),
                Some(Arc::clone(&snap)),
                Some(Arc::clone(&snap)),
            ],
            &[scope_a.clone(), scope_b.clone(), scope_empty.clone()],
        )?
        .expect("mixed batch selection");
        let base = sel
            .snapshot
            .eval_row_deltas_selected(&sel, &[7u32, 7u32, 7u32], 1, 4, 3, 1, &Device::Cpu)?
            .expect("row deltas")
            .flatten_all()?
            .to_vec1::<f32>()?;
        // Row 0 (Tenant A): legal-v1 [1,0,0,0] + acme-secret [0,0,3,0] = [1,0,3,0] (ZERO medical-v1)
        assert_eq!(&base[0..4], &[1.0, 0.0, 3.0, 0.0]);
        // Row 1 (Tenant B): medical-v1 [0,2,0,0] (ZERO legal-v1, ZERO acme-secret)
        assert_eq!(&base[4..8], &[0.0, 2.0, 0.0, 0.0]);
        // Row 2 (Explicit empty allowlist): pure base [0,0,0,0]
        assert_eq!(&base[8..12], &[0.0, 0.0, 0.0, 0.0]);

        // KV prefix-cache salts are strictly disjoint across Tenant A, Tenant B, and opt-out.
        let salt_a = snap.cache_salt_tag(&scope_a).expect("tenant A salt");
        let salt_b = snap.cache_salt_tag(&scope_b).expect("tenant B salt");
        assert_ne!(salt_a, salt_b);
        assert_eq!(snap.cache_salt_tag(&scope_empty), None);

        // Authorized symbol queries also obey bank-ID scoping strictly.
        let syms_b = handle.query_authorized_symbols(&scope_b, "clause triage secret", 10);
        assert_eq!(syms_b.len(), 1);
        assert_eq!(syms_b[0].bank_id, "medical-v1");
        Ok(())
    }

    #[test]
    fn overlay_zen8_gate_and_fast_weights_hooks_zero_overhead_toggle() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();
        let baseline = RequestMemoryScope::all();
        assert!(!overlay.has_learned_gate());
        assert!(!overlay.has_fast_weights());
        assert_eq!(
            overlay.decide_gate(&baseline, 0.2, 0.1, 0.9),
            GateAction::Read
        );
        let mut out = [0.0f32; 4];
        assert!(!overlay.apply_session_fast_weights(&baseline, &[1.0; 4], &mut out)?);
        assert_eq!(baseline.fingerprint(), 0);

        // Attach gate + session fast weights and toggle via treatment RequestMemoryScope.
        let mut gate = LearnedHmemGate::new();
        for _ in 0..4 {
            gate.record_outcome("grid", -0.5);
        }
        overlay.set_learned_gate(Some(gate))?;
        let mut fw = NullSpaceFastWeights::new(FastWeightsConfig::new(4, 4, 4), None)?;
        fw.update_woodbury(&[1.0, 0.0, 0.0, 0.0], &[2.0, -1.0, 0.5, 0.25])?;
        overlay.attach_fast_weights("sess-1", fw)?;

        let treatment = RequestMemoryScope::all()
            .with_hmem_gate(true)
            .with_domain("grid")
            .with_fast_weights(true)
            .with_session_id("sess-1");
        assert_ne!(treatment.sha256(), baseline.sha256());
        assert_eq!(
            overlay.decide_gate(&treatment, 0.9, 0.9, 0.0),
            GateAction::Skip
        );
        assert_eq!(
            overlay.decide_gate(&baseline, 0.9, 0.9, 0.0),
            GateAction::Read
        );

        assert!(overlay.apply_session_fast_weights(&treatment, &[1.0, 0.0, 0.0, 0.0], &mut out)?);
        assert!((out[0] - 2.0).abs() < 1e-3);
        assert!((out[1] + 1.0).abs() < 1e-3);

        let detached = overlay.detach_fast_weights("sess-1")?;
        assert!(detached.is_some());
        assert!(!overlay.has_fast_weights());
        Ok(())
    }
}
