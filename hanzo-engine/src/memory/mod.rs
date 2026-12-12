#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Programmable sparse N-gram memory overlays, EngramEdit, and MoDE (Mixture of Diverse Experts)
//! runtime for Zen7.
//!
//! Preserves the immutable pretrained Qwen4/Zen7 PLE table `E_0` and composes independently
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

pub mod solver;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use hanzo_ml::{bail, DType, Device, DeviceLocation, Result, Tensor};
use serde::{Deserialize, Serialize};

const HMEM_MAGIC: &[u8; 4] = b"HMEM";
const HMEM_VERSION: u32 = 1;
/// Upper bound on a single `.hmem` payload (512 MiB) validated BEFORE allocation.
pub const MAX_HMEM_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;
/// Default number of historical MVCC snapshots retained in memory (in addition to rev 0).
pub const DEFAULT_MAX_HISTORY_SNAPSHOTS: usize = 16;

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
        self.rows
            .values()
            .map(QuantizedDeltaRow::byte_len)
            .sum::<usize>()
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
}

/// Request-scoped tenant authorization filter for multi-tenant serving.
///
/// - `RequestMemoryScope::all()`: dedicated single-tenant instance; every mounted bank is visible.
/// - `RequestMemoryScope::namespaces(["tenant/a"])`: only banks whose `namespace` is explicitly
///   authorized may contribute to sparse rows OR low-rank projections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestMemoryScope {
    allowed_namespaces: Option<HashSet<String>>,
}

impl RequestMemoryScope {
    pub fn all() -> Self {
        Self {
            allowed_namespaces: None,
        }
    }

    pub fn namespaces<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowed_namespaces: Some(iter.into_iter().map(Into::into).collect()),
        }
    }

    #[inline]
    pub fn allows(&self, namespace: &str) -> bool {
        match &self.allowed_namespaces {
            None => true,
            Some(set) => set.contains(namespace),
        }
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        self.allowed_namespaces.is_none()
    }

    /// Deterministic 64-bit FNV-1a fingerprint of the authorized namespace set (`0` for `all()`).
    pub fn fingerprint(&self) -> u64 {
        let Some(set) = &self.allowed_namespaces else {
            return 0;
        };
        let mut sorted: Vec<&str> = set.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&(sorted.len() as u64).to_le_bytes());
        for ns in sorted {
            mix(&(ns.len() as u64).to_le_bytes());
            mix(ns.as_bytes());
        }
        h
    }
}

/// Fold an optional memory-overlay cache tag into an existing request `cache_salt`, isolating
/// KV blocks, prefix-cache entries, and recurrent GDN/conv snapshots across overlay revisions,
/// routing policies, and tenant scopes without altering unmounted (`None`) cache keys.
pub fn combine_cache_salt(user_salt: Option<String>, memory_tag: Option<String>) -> Option<String> {
    match (user_salt, memory_tag) {
        (None, None) => None,
        (Some(u), None) => Some(u),
        (None, Some(m)) => Some(m),
        (Some(u), Some(m)) => Some(format!("{u}|{m}")),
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
    pub content_fingerprint: u64,
    lr_device_cache: DeviceLowRankCache,
}

impl OverlaySnapshot {
    fn build(rev: u32, banks: Vec<Arc<MemoryBank>>, top_k_banks: Option<usize>) -> Self {
        let has_contextual_gate = banks.iter().any(|b| b.gate.is_contextual());
        let has_value_proj_delta = banks.iter().any(|b| b.value_proj_delta.is_some());
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&rev.to_le_bytes());
        mix(&(top_k_banks.unwrap_or(usize::MAX) as u64).to_le_bytes());
        for b in &banks {
            mix(b.namespace.as_bytes());
            mix(b"/");
            mix(b.bank_id.as_bytes());
            mix(&b.version.to_le_bytes());
            mix(&(b.rows.len() as u64).to_le_bytes());
            mix(b.provenance.git_commit.as_bytes());
        }
        Self {
            rev,
            banks,
            top_k_banks,
            has_contextual_gate,
            has_value_proj_delta,
            content_fingerprint: h,
            lr_device_cache: DeviceLowRankCache::new(),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.banks.is_empty()
    }

    /// Deterministic cache-isolation salt for KV blocks, prefix caches, and recurrent GDN/conv
    /// snapshots. Returns `None` when no banks are mounted (preserving existing unmounted keys),
    /// and uniquely identifies `(rev, content_fingerprint, top_k_banks, scope)` when active.
    pub fn cache_salt_tag(&self, scope: &RequestMemoryScope) -> Option<String> {
        if !self.is_active() {
            return None;
        }
        // Only emit a salt if at least one bank is visible to this request's authorized scope,
        // so an unauthorized tenant shares clean unedited prefixes (or stays isolated from authorized
        // tenants whose salt is non-None).
        let authorized_any = self.banks.iter().any(|b| scope.allows(&b.namespace));
        if !authorized_any {
            return None;
        }
        Some(format!(
            "hmem:r{}:fp{:016x}:k{}:ns{:016x}",
            self.rev,
            self.content_fingerprint,
            self.top_k_banks.unwrap_or(0),
            scope.fingerprint()
        ))
    }

    /// Compute the shared per-token bank selection `(bank_idx, gain)` ONCE for a token batch,
    /// enforcing `scope` authorization, `head_width` filtering, contextual MoDE gating, and
    /// `top_k_banks`. Both sparse-row and low-rank evaluators consume this exact selection.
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
            let mut scored: Vec<(usize, f32)> = self
                .banks
                .iter()
                .enumerate()
                .filter(|(_, b)| scope.allows(&b.namespace))
                .filter(|(_, b)| head_width.is_none_or(|hw| b.head_width == hw))
                .map(|(idx, b)| (idx, b.gate.evaluate(h_slice)))
                .filter(|(_, w)| w.abs() > 1e-7)
                .collect();
            if let Some(k) = self.top_k_banks {
                if scored.len() > k {
                    scored.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                    scored.truncate(k);
                }
            }
            per_token.push(scored);
        }
        OverlaySelection {
            snapshot: Arc::clone(self),
            per_token,
        }
    }

    /// Device-side contextual routing helper: computes per-token hidden-state routing gates
    /// directly on the model's device (avoiding transferring full `[batch, seq, hidden]` tensors
    /// to CPU when only contextual bank scores are needed) and returns a shared [`OverlaySelection`].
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
        // rms_norm(h) on device: [tokens, d_h]
        let rms = ((h_f32.sqr()?.sum_keepdim(1)? / d_h as f64)? + 1e-6)?.sqrt()?;
        let h_norm = h_f32.broadcast_div(&rms)?;

        // Compute per-bank gain vector [tokens] on device for contextual banks, scalar for constant
        let mut eligible: Vec<(usize, Vec<f32>)> = Vec::new();
        for (idx, bank) in self.banks.iter().enumerate() {
            if !scope.allows(&bank.namespace) {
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
                    let h_sub = if d == d_h {
                        h_norm.clone()
                    } else {
                        h_norm.narrow(1, 0, d)?
                    };
                    let rk = Tensor::from_slice(&router_key[..d], (d, 1), &Device::Cpu)?
                        .to_device(h_sub.device())?;
                    // Only transfer `[tokens]` scalar dot products (4 bytes/token vs 8 KB/token!)
                    let dots: Vec<f32> = h_sub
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

        let mut per_token = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let mut scored: Vec<(usize, f32)> = eligible
                .iter()
                .map(|(idx, gains)| (*idx, gains[t]))
                .filter(|(_, w)| w.abs() > 1e-7)
                .collect();
            if let Some(k) = self.top_k_banks {
                if scored.len() > k {
                    scored.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                    scored.truncate(k);
                }
            }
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

        for t in 0..tokens {
            let row_base = t * num_heads;
            for &(bank_idx, gain) in &selection.per_token[t] {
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
        // Group per-token gains by bank_idx so each active low-rank bank executes one batched matmul on device!
        let mut active_gains: HashMap<usize, Vec<f32>> = HashMap::new();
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

/// Shared per-token bank selection produced from one immutable [`OverlaySnapshot`].
#[derive(Clone)]
pub struct OverlaySelection {
    pub snapshot: Arc<OverlaySnapshot>,
    /// For each token `0..batch*seq`, selected `(bank_idx_in_snapshot, gate_gain)` pairs.
    pub per_token: Vec<Vec<(usize, f32)>>,
}

/// Summary metadata for observability, memory accounting, and receipts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayStats {
    pub mvcc_rev: u32,
    pub content_fingerprint: u64,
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

/// Thread-safe MVCC `SparseMemoryOverlay` mounted alongside an immutable Qwen4/Zen7 PLE table.
///
/// When `active_count == 0`, the hot inference path performs only a single relaxed atomic load
/// (`is_active() == false`) and takes zero locks or allocations.
pub struct SparseMemoryOverlay {
    rev: AtomicU32,
    active_count: AtomicU32,
    inner: RwLock<OverlayInner>,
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
            inner: RwLock::new(OverlayInner {
                current: base,
                history,
                max_history,
            }),
        }
    }

    /// Lock-free fast-path check for the token decode loop.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_count.load(Ordering::Relaxed) > 0
    }

    /// Current monotone MVCC revision (`0` = pure immutable Qwen4 foundation).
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
    pub fn mount(&self, bank: MemoryBank) -> Result<u32> {
        bank.validate()?;
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut banks = g.current.banks.clone();
        banks.retain(|b| !(b.namespace == bank.namespace && b.bank_id == bank.bank_id));
        banks.push(Arc::new(bank));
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
}
