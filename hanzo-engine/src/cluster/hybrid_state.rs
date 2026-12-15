//! Zen 7 Distributed Hybrid-State Cache Contract (`HZHS` v1).
//!
//! Models, cryptographically binds, serializes, and verifies ALL 7 required Zen 7
//! execution state planes so a request can prefill on Node A (e.g. DGX CUDA/NVFP4)
//! and continue exact decoding on Node B (e.g. EVO ROCm or RA Apple Metal) when the
//! complete contract is compatible:
//!
//! 1. [`AttentionKvPlane`] — per-layer K/V tensors, heads, head_dim, seq_len, dtype, layout
//! 2. [`GdnRecurrentPlane`] — Gated DeltaNet recurrent state (strictly enforces F32 floor!)
//! 3. [`QsaSparseHistoryPlane`] — QSA/LSA sparse-attention index and history state
//! 4. [`Conv1dStatePlane`] — exact causal Conv1D ring/tail state for exact continuation
//! 5. [`PleOverlayBinding`] — immutable PLE table SHA-256 + versioned `SparseMemoryOverlay`
//!    content digest and authorized namespaces
//! 6. [`AdapterStateBinding`] — `SwitchLinear` SKU + `CompressedDeltaBundle`
//!    (`delta_bundle:<sha256>`) + `parent_base_sha256`
//! 7. [`SpeculativeStatePlane`] — accepted token cursor, draft checkpoint ID, rollback epoch
//!
//! 100% air-gapped capable: uses only local memory and local/shared filesystem storage with
//! zero internet, cloud, blockchain, or token dependencies.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::topology::ComputeBackend;

/// Fixed 4-byte magic header for the Zen 7 Hybrid-State binary wire format.
pub const HZHS_MAGIC: &[u8; 4] = b"HZHS";
/// Current deterministic binary wire format version.
pub const HZHS_FORMAT_VERSION: u32 = 1;
/// Header size in bytes: magic(4) + version(4) + payload_len(8) + sha256(32) + flags(4).
pub const HZHS_HEADER_BYTES: usize = 52;
/// Default maximum allowed payload size (256 MiB), checked BEFORE allocation (anti-OOM).
pub const MAX_HZHS_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
/// Anti-OOM upper bound on layers per state plane.
pub const MAX_HZHS_LAYERS: usize = 4096;
/// Anti-OOM upper bound on items in metadata vectors (namespaces, positions, tokens).
pub const MAX_HZHS_VEC_ITEMS: usize = 1_048_576;
/// Anti-OOM upper bound on any single UTF-8 string field.
pub const MAX_HZHS_STRING_BYTES: usize = 65_536;
/// Anti-OOM upper bound on any single tensor buffer.
pub const MAX_HZHS_TENSOR_BYTES: usize = 128 * 1024 * 1024;

const CONTRACT_DOMAIN_TAG: &[u8] = b"hanzo.zen7.hybrid_state_contract.v1";
const PLE_BINDING_DOMAIN_TAG: &[u8] = b"hanzo.zen7.ple_overlay_binding.v1";
const ADAPTER_BINDING_DOMAIN_TAG: &[u8] = b"hanzo.zen7.adapter_state_binding.v1";
const TOKEN_PREFIX_DOMAIN_TAG: &[u8] = b"hanzo.zen7.prefix_tokens.v1";

/// Storage data type for serialized hybrid state tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StateDType {
    F32,
    BF16,
    F16,
    Fp8E4M3,
    Int8,
    Int4,
}

impl StateDType {
    /// Returns `true` iff this dtype satisfies Zen 7's strict F32 recurrent precision floor.
    #[inline]
    pub fn meets_f32_floor(self) -> bool {
        matches!(self, Self::F32)
    }

    /// Returns `true` iff this dtype is at least 16-bit floating point (F32/BF16/F16).
    #[inline]
    pub fn is_at_least_16bit_float(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16)
    }

    /// Exact byte size required to store `elem_count` elements in this dtype.
    pub fn bytes_for_elements(self, elem_count: usize) -> Option<usize> {
        match self {
            Self::F32 => elem_count.checked_mul(4),
            Self::BF16 | Self::F16 => elem_count.checked_mul(2),
            Self::Fp8E4M3 | Self::Int8 => Some(elem_count),
            Self::Int4 => Some(elem_count.div_ceil(2)),
        }
    }

    #[inline]
    pub fn wire_tag(self) -> u8 {
        match self {
            Self::F32 => 1,
            Self::BF16 => 2,
            Self::F16 => 3,
            Self::Fp8E4M3 => 4,
            Self::Int8 => 5,
            Self::Int4 => 6,
        }
    }

    pub fn from_wire_tag(tag: u8) -> Result<Self, HybridStateError> {
        match tag {
            1 => Ok(Self::F32),
            2 => Ok(Self::BF16),
            3 => Ok(Self::F16),
            4 => Ok(Self::Fp8E4M3),
            5 => Ok(Self::Int8),
            6 => Ok(Self::Int4),
            other => Err(HybridStateError::WireFormat(format!(
                "unknown StateDType wire tag {other}"
            ))),
        }
    }
}

/// Memory layout for Attention KV cache tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvLayout {
    /// `[num_kv_heads, seq_len, head_dim]`
    Bhsd,
    /// `[seq_len, num_kv_heads, head_dim]`
    Bshd,
    /// Paged attention block layout with fixed tokens per block.
    PagedBlocks { block_size: u32 },
}

/// Plane 1: Per-layer Attention K/V tensor state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionKvLayerState {
    pub layer_index: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub dtype: StateDType,
    pub layout: KvLayout,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
    pub paged_block_ids: Vec<u32>,
}

impl AttentionKvLayerState {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        if let KvLayout::PagedBlocks { block_size } = self.layout {
            if block_size == 0 {
                return Err(HybridStateError::Validation(format!(
                    "attention KV layer {} has PagedBlocks layout with block_size=0",
                    self.layer_index
                )));
            }
        }
        let elems = usize::try_from(self.num_kv_heads)
            .ok()
            .and_then(|h| h.checked_mul(usize::try_from(self.seq_len).ok()?))
            .and_then(|hs| hs.checked_mul(usize::try_from(self.head_dim).ok()?))
            .ok_or_else(|| {
                HybridStateError::Validation(format!(
                    "attention KV layer {} dimension overflow",
                    self.layer_index
                ))
            })?;
        let expected_bytes = self.dtype.bytes_for_elements(elems).ok_or_else(|| {
            HybridStateError::Validation(format!(
                "attention KV layer {} byte length overflow",
                self.layer_index
            ))
        })?;
        if self.k_bytes.len() != expected_bytes || self.v_bytes.len() != expected_bytes {
            return Err(HybridStateError::Validation(format!(
                "attention KV layer {} expected {expected_bytes} bytes for K/V, got K={} V={}",
                self.layer_index,
                self.k_bytes.len(),
                self.v_bytes.len()
            )));
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        u64::try_from(self.k_bytes.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(self.v_bytes.len()).unwrap_or(u64::MAX))
            .saturating_add(
                u64::try_from(self.paged_block_ids.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(4),
            )
    }
}

/// Plane 1 container across all attention layers in Zen 7.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionKvPlane {
    pub layers: Vec<AttentionKvLayerState>,
}

impl AttentionKvPlane {
    pub fn validate(&self, expected_kv_dtype: StateDType) -> Result<(), HybridStateError> {
        let mut seen = std::collections::HashSet::with_capacity(self.layers.len());
        for layer in &self.layers {
            if !seen.insert(layer.layer_index) {
                return Err(HybridStateError::Validation(format!(
                    "duplicate attention KV layer_index {}",
                    layer.layer_index
                )));
            }
            if layer.dtype != expected_kv_dtype {
                return Err(HybridStateError::Validation(format!(
                    "attention KV layer {} dtype {:?} does not match contract kv_dtype {:?}",
                    layer.layer_index, layer.dtype, expected_kv_dtype
                )));
            }
            layer.validate()?;
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        self.layers
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.byte_size()))
    }
}

/// Plane 2: Per-layer Gated DeltaNet (GDN) recurrent state matrix.
///
/// Strictly enforces Zen 7's F32 precision floor (PR #270): sub-F32 recurrent states
/// accumulate exponential drift over long horizons and are rejected fail-closed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnRecurrentLayerState {
    pub layer_index: u32,
    pub num_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub dtype: StateDType,
    pub state_bytes: Vec<u8>,
}

impl GdnRecurrentLayerState {
    /// Constructs a validated F32 GDN recurrent state layer from `f32` values.
    pub fn from_f32_slice(
        layer_index: u32,
        num_heads: u32,
        key_dim: u32,
        value_dim: u32,
        values: &[f32],
    ) -> Result<Self, HybridStateError> {
        let mut state_bytes = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            state_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let layer = Self {
            layer_index,
            num_heads,
            key_dim,
            value_dim,
            dtype: StateDType::F32,
            state_bytes,
        };
        layer.validate()?;
        Ok(layer)
    }

    /// Decodes the F32 recurrent state matrix back to `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, HybridStateError> {
        self.validate()?;
        let mut out = Vec::with_capacity(self.state_bytes.len() / 4);
        for chunk in self.state_bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), HybridStateError> {
        if !self.dtype.meets_f32_floor() {
            return Err(HybridStateError::SubF32GdnRecurrentState {
                layer_index: Some(self.layer_index),
                dtype: self.dtype,
            });
        }
        let elems = usize::try_from(self.num_heads)
            .ok()
            .and_then(|h| h.checked_mul(usize::try_from(self.key_dim).ok()?))
            .and_then(|hk| hk.checked_mul(usize::try_from(self.value_dim).ok()?))
            .ok_or_else(|| {
                HybridStateError::Validation(format!(
                    "GDN recurrent layer {} dimension overflow",
                    self.layer_index
                ))
            })?;
        let expected_bytes = self.dtype.bytes_for_elements(elems).ok_or_else(|| {
            HybridStateError::Validation(format!(
                "GDN recurrent layer {} byte length overflow",
                self.layer_index
            ))
        })?;
        if self.state_bytes.len() != expected_bytes {
            return Err(HybridStateError::Validation(format!(
                "GDN recurrent layer {} expected {expected_bytes} bytes, got {}",
                self.layer_index,
                self.state_bytes.len()
            )));
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        u64::try_from(self.state_bytes.len()).unwrap_or(u64::MAX)
    }
}

/// Plane 2 container across all Gated DeltaNet recurrent layers in Zen 7.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnRecurrentPlane {
    pub layers: Vec<GdnRecurrentLayerState>,
}

impl GdnRecurrentPlane {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        let mut seen = std::collections::HashSet::with_capacity(self.layers.len());
        for layer in &self.layers {
            if !seen.insert(layer.layer_index) {
                return Err(HybridStateError::Validation(format!(
                    "duplicate GDN recurrent layer_index {}",
                    layer.layer_index
                )));
            }
            layer.validate()?;
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        self.layers
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.byte_size()))
    }
}

/// Plane 3: Per-layer QSA/LSA sparse-attention index and history state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QsaSparseLayerState {
    pub layer_index: u32,
    pub window_size: u32,
    pub key_budget: u32,
    pub index_dim: u32,
    pub selected_positions: Vec<u32>,
    /// Little-endian f32 importance scores aligned with `selected_positions` (or empty if unweighted).
    pub importance_scores_bytes: Vec<u8>,
    pub key_summary_dtype: StateDType,
    pub key_summary_bytes: Vec<u8>,
}

impl QsaSparseLayerState {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        if !self.importance_scores_bytes.is_empty()
            && self.importance_scores_bytes.len() != self.selected_positions.len().saturating_mul(4)
        {
            return Err(HybridStateError::Validation(format!(
                "QSA layer {} importance_scores_bytes len {} != selected_positions.len() * 4 ({})",
                self.layer_index,
                self.importance_scores_bytes.len(),
                self.selected_positions.len().saturating_mul(4)
            )));
        }
        let summary_elems = self
            .selected_positions
            .len()
            .checked_mul(usize::try_from(self.index_dim).unwrap_or(usize::MAX))
            .ok_or_else(|| {
                HybridStateError::Validation(format!(
                    "QSA layer {} summary dimension overflow",
                    self.layer_index
                ))
            })?;
        let expected_summary_bytes = self
            .key_summary_dtype
            .bytes_for_elements(summary_elems)
            .ok_or_else(|| {
                HybridStateError::Validation(format!(
                    "QSA layer {} summary byte length overflow",
                    self.layer_index
                ))
            })?;
        if self.key_summary_bytes.len() != expected_summary_bytes {
            return Err(HybridStateError::Validation(format!(
                "QSA layer {} expected {expected_summary_bytes} key_summary_bytes, got {}",
                self.layer_index,
                self.key_summary_bytes.len()
            )));
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        u64::try_from(self.selected_positions.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(4)
            .saturating_add(u64::try_from(self.importance_scores_bytes.len()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(self.key_summary_bytes.len()).unwrap_or(u64::MAX))
    }
}

/// Plane 3 container across all QSA/LSA sparse-attention layers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QsaSparseHistoryPlane {
    pub layers: Vec<QsaSparseLayerState>,
}

impl QsaSparseHistoryPlane {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        let mut seen = std::collections::HashSet::with_capacity(self.layers.len());
        for layer in &self.layers {
            if !seen.insert(layer.layer_index) {
                return Err(HybridStateError::Validation(format!(
                    "duplicate QSA sparse layer_index {}",
                    layer.layer_index
                )));
            }
            layer.validate()?;
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        self.layers
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.byte_size()))
    }
}

/// Plane 4: Per-layer causal depthwise Conv1D ring/tail state for exact continuation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conv1dLayerState {
    pub layer_index: u32,
    pub channels: u32,
    pub kernel_size: u32,
    pub ring_cursor: u32,
    pub dtype: StateDType,
    pub tail_bytes: Vec<u8>,
}

impl Conv1dLayerState {
    /// Constructs a validated F32 causal Conv1D tail state from `f32` values.
    pub fn from_f32_slice(
        layer_index: u32,
        channels: u32,
        kernel_size: u32,
        ring_cursor: u32,
        values: &[f32],
    ) -> Result<Self, HybridStateError> {
        let mut tail_bytes = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            tail_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let layer = Self {
            layer_index,
            channels,
            kernel_size,
            ring_cursor,
            dtype: StateDType::F32,
            tail_bytes,
        };
        layer.validate()?;
        Ok(layer)
    }

    pub fn validate(&self) -> Result<(), HybridStateError> {
        if !self.dtype.is_at_least_16bit_float() {
            return Err(HybridStateError::Validation(format!(
                "Conv1D layer {} dtype {:?} violates >=16-bit float precision floor",
                self.layer_index, self.dtype
            )));
        }
        if self.kernel_size == 0 || self.ring_cursor >= self.kernel_size {
            return Err(HybridStateError::Validation(format!(
                "Conv1D layer {} invalid ring_cursor={} for kernel_size={}",
                self.layer_index, self.ring_cursor, self.kernel_size
            )));
        }
        let elems = usize::try_from(self.channels)
            .ok()
            .and_then(|c| c.checked_mul(usize::try_from(self.kernel_size).ok()?))
            .ok_or_else(|| {
                HybridStateError::Validation(format!(
                    "Conv1D layer {} dimension overflow",
                    self.layer_index
                ))
            })?;
        let expected_bytes = self.dtype.bytes_for_elements(elems).ok_or_else(|| {
            HybridStateError::Validation(format!(
                "Conv1D layer {} byte length overflow",
                self.layer_index
            ))
        })?;
        if self.tail_bytes.len() != expected_bytes {
            return Err(HybridStateError::Validation(format!(
                "Conv1D layer {} expected {expected_bytes} tail_bytes, got {}",
                self.layer_index,
                self.tail_bytes.len()
            )));
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        u64::try_from(self.tail_bytes.len()).unwrap_or(u64::MAX)
    }
}

/// Plane 4 container across all Conv1D layers in Zen 7.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conv1dStatePlane {
    pub layers: Vec<Conv1dLayerState>,
}

impl Conv1dStatePlane {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        let mut seen = std::collections::HashSet::with_capacity(self.layers.len());
        for layer in &self.layers {
            if !seen.insert(layer.layer_index) {
                return Err(HybridStateError::Validation(format!(
                    "duplicate Conv1D layer_index {}",
                    layer.layer_index
                )));
            }
            layer.validate()?;
        }
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        self.layers
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.byte_size()))
    }
}

/// Plane 5: Immutable PLE base table + versioned `SparseMemoryOverlay` binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleOverlayBinding {
    /// 64 lowercase hex SHA-256 of the immutable pretrained Zen 7 PLE table (`E_0`).
    pub ple_table_sha256: String,
    /// Optional 64 lowercase hex SHA-256 of the versioned `SparseMemoryOverlay` content.
    pub overlay_content_sha256: Option<String>,
    /// Monotone MVCC revision of the mounted `SparseMemoryOverlay` (0 if base-only).
    pub overlay_rev: u32,
    /// Canonical sorted authorized memory namespaces active during state generation.
    pub authorized_namespaces: Vec<String>,
    /// Canonical sorted mounted bank IDs active in the overlay snapshot.
    pub mounted_bank_ids: Vec<String>,
}

impl PleOverlayBinding {
    pub fn new(
        ple_table_sha256: impl Into<String>,
        overlay_content_sha256: Option<String>,
        overlay_rev: u32,
        authorized_namespaces: Vec<String>,
        mounted_bank_ids: Vec<String>,
    ) -> Self {
        let mut binding = Self {
            ple_table_sha256: ple_table_sha256.into(),
            overlay_content_sha256,
            overlay_rev,
            authorized_namespaces,
            mounted_bank_ids,
        };
        canonicalize_string_vec(&mut binding.authorized_namespaces);
        canonicalize_string_vec(&mut binding.mounted_bank_ids);
        binding
    }

    pub fn validate(&self) -> Result<(), HybridStateError> {
        if !is_valid_sha256_hex(&self.ple_table_sha256) {
            return Err(HybridStateError::Validation(format!(
                "invalid ple_table_sha256 `{}` (expected 64 lowercase hex)",
                self.ple_table_sha256
            )));
        }
        if let Some(ref overlay_sha) = self.overlay_content_sha256 {
            if !is_valid_sha256_hex(overlay_sha) {
                return Err(HybridStateError::Validation(format!(
                    "invalid overlay_content_sha256 `{overlay_sha}` (expected 64 lowercase hex)"
                )));
            }
        }
        Ok(())
    }

    /// Deterministic domain-separated SHA-256 binding digest over PLE table, overlay content,
    /// MVCC revision, canonical authorized namespaces, and mounted banks.
    pub fn binding_digest(&self) -> String {
        let mut ns = self.authorized_namespaces.clone();
        canonicalize_string_vec(&mut ns);
        let mut banks = self.mounted_bank_ids.clone();
        canonicalize_string_vec(&mut banks);

        let mut h = Sha256::new();
        h.update(PLE_BINDING_DOMAIN_TAG);
        sha256_update_str(&mut h, &self.ple_table_sha256);
        sha256_update_opt_str(&mut h, self.overlay_content_sha256.as_deref());
        h.update(self.overlay_rev.to_le_bytes());
        sha256_update_str_slice(&mut h, &ns);
        sha256_update_str_slice(&mut h, &banks);
        hex_lower_32(&h.finalize().into())
    }
}

/// Plane 6: `SwitchLinear` SKU + `CompressedDeltaBundle` (`delta_bundle:<sha256>`) + base lineage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterStateBinding {
    /// Active `SwitchLinear` MoE LoRA SKU (e.g. `"zen7-coder"`, `"zen7-cyber"`), or `None` for base.
    pub switch_linear_sku: Option<String>,
    /// Active `CompressedDeltaBundle` reference formatted strictly as `delta_bundle:<64-hex-sha256>`.
    pub delta_bundle_ref: Option<String>,
    /// Canonical Zen 7 base weight SHA-256 (`parent_base_sha256`) enforced fail-closed.
    pub parent_base_sha256: String,
    /// Optional LoRA rank metadata.
    pub adapter_rank: Option<u32>,
}

impl AdapterStateBinding {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        if !is_valid_sha256_hex(&self.parent_base_sha256) {
            return Err(HybridStateError::Validation(format!(
                "invalid adapter parent_base_sha256 `{}` (expected 64 lowercase hex)",
                self.parent_base_sha256
            )));
        }
        if let Some(ref sku) = self.switch_linear_sku {
            if sku.trim().is_empty() {
                return Err(HybridStateError::Validation(
                    "switch_linear_sku cannot be empty when Some".to_string(),
                ));
            }
        }
        if let Some(ref bundle_ref) = self.delta_bundle_ref {
            let Some(hex_part) = bundle_ref.strip_prefix("delta_bundle:") else {
                return Err(HybridStateError::Validation(format!(
                    "delta_bundle_ref `{bundle_ref}` must have prefix `delta_bundle:<64-hex-sha256>`"
                )));
            };
            if !is_valid_sha256_hex(hex_part) {
                return Err(HybridStateError::Validation(format!(
                    "delta_bundle_ref `{bundle_ref}` has invalid 64-hex SHA-256"
                )));
            }
        }
        Ok(())
    }

    /// Deterministic domain-separated SHA-256 digest binding SKU, delta bundle, base lineage, and rank.
    pub fn binding_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(ADAPTER_BINDING_DOMAIN_TAG);
        sha256_update_opt_str(&mut h, self.switch_linear_sku.as_deref());
        sha256_update_opt_str(&mut h, self.delta_bundle_ref.as_deref());
        sha256_update_str(&mut h, &self.parent_base_sha256);
        match self.adapter_rank {
            None => h.update([0u8]),
            Some(r) => {
                h.update([1u8]);
                h.update(r.to_le_bytes());
            }
        }
        hex_lower_32(&h.finalize().into())
    }
}

/// Plane 7: Speculative execution cursor, draft checkpoint lineage, and rollback epoch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeStatePlane {
    /// Exact count of verified/accepted tokens committed so far.
    pub accepted_token_cursor: u64,
    /// Stable draft checkpoint lineage identifier across prefill/decode nodes.
    pub draft_checkpoint_id: String,
    /// Monotone rollback epoch for exact cross-node speculative commit/rollback.
    pub rollback_epoch: u64,
    /// Uncommitted speculative draft token IDs staged beyond `accepted_token_cursor`.
    pub pending_draft_tokens: Vec<u32>,
    /// 64 lowercase hex SHA-256 binding the verified accepted prefix up to `accepted_token_cursor`.
    pub verified_prefix_sha256: String,
}

impl SpeculativeStatePlane {
    pub fn validate(&self) -> Result<(), HybridStateError> {
        if self.draft_checkpoint_id.trim().is_empty() {
            return Err(HybridStateError::Validation(
                "speculative draft_checkpoint_id must be non-empty".to_string(),
            ));
        }
        if !is_valid_sha256_hex(&self.verified_prefix_sha256) {
            return Err(HybridStateError::Validation(format!(
                "invalid speculative verified_prefix_sha256 `{}`",
                self.verified_prefix_sha256
            )));
        }
        Ok(())
    }
}

/// Tenant, project, and authorized memory namespace isolation scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TenantScope {
    pub org_id: String,
    pub project_id: Option<String>,
    /// Sorted, deduplicated authorized memory namespaces.
    pub memory_namespaces: Vec<String>,
}

impl TenantScope {
    pub fn new(
        org_id: impl Into<String>,
        project_id: Option<String>,
        mut memory_namespaces: Vec<String>,
    ) -> Self {
        canonicalize_string_vec(&mut memory_namespaces);
        Self {
            org_id: org_id.into(),
            project_id,
            memory_namespaces,
        }
    }

    pub fn canonical_namespaces(&self) -> Vec<String> {
        let mut ns = self.memory_namespaces.clone();
        canonicalize_string_vec(&mut ns);
        ns
    }
}

/// Half-open token position range `[start, end)` covered by a hybrid-state snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PositionRange {
    pub start: u64,
    pub end: u64,
}

/// Fail-closed reason explaining why a cached hybrid state cannot be reused or migrated.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum StateIncompatibilityReason {
    #[error("state format version mismatch: expected {expected}, got {actual}")]
    FormatVersionMismatch { expected: u32, actual: u32 },
    #[error("GDN recurrent dtype {found:?} violates strict Zen 7 F32 precision floor")]
    SubF32GdnPrecision { found: StateDType },
    #[error("model_sha256 mismatch: expected {expected}, got {actual}")]
    ModelMismatch { expected: String, actual: String },
    #[error("tokenizer_sha256 mismatch: expected {expected}, got {actual}")]
    TokenizerMismatch { expected: String, actual: String },
    #[error("weight_revision mismatch: expected `{expected}`, got `{actual}`")]
    WeightRevisionMismatch { expected: String, actual: String },
    #[error("cross-tenant cache reuse denied: snapshot org `{expected_org}` != requester org `{requester_org}`")]
    TenantMismatch {
        expected_org: String,
        requester_org: String,
    },
    #[error("cross-project cache reuse denied: snapshot project `{expected_project:?}` != requester project `{requester_project:?}`")]
    ProjectMismatch {
        expected_project: Option<String>,
        requester_project: Option<String>,
    },
    #[error("unauthorized memory namespaces: requester lacks access to {missing_namespaces:?}")]
    UnauthorizedMemoryNamespace { missing_namespaces: Vec<String> },
    #[error("active memory namespace set mismatch: snapshot {expected:?} != request {actual:?}")]
    MemoryNamespaceSetMismatch {
        expected: Vec<String>,
        actual: Vec<String>,
    },
    #[error("prefix_tokens_sha256 mismatch: expected {expected}, got {actual}")]
    PrefixTokensMismatch { expected: String, actual: String },
    #[error("position_range mismatch: expected {:?}, got {:?}", expected, actual)]
    PositionRangeMismatch {
        expected: PositionRange,
        actual: PositionRange,
    },
    #[error("kv_dtype mismatch: expected {expected:?}, got {actual:?}")]
    KvDTypeMismatch {
        expected: StateDType,
        actual: StateDType,
    },
    #[error("PLE/memory overlay digest mismatch: expected {expected}, got {actual}")]
    PleOverlayDigestMismatch { expected: String, actual: String },
    #[error("adapter digest mismatch: expected {expected}, got {actual}")]
    AdapterDigestMismatch { expected: String, actual: String },
    #[error("loop_pass_count mismatch: expected {expected}, got {actual}")]
    LoopPassCountMismatch { expected: u32, actual: u32 },
    #[error("invalid hybrid-state contract field: {0}")]
    InvalidContractField(String),
}

/// Cryptographic identity and fail-closed admission contract for a Zen 7 hybrid-state snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridStateContractKey {
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub weight_revision: String,
    pub authorized_tenant_scope: TenantScope,
    pub prefix_tokens_sha256: String,
    pub position_range: PositionRange,
    pub state_format_version: u32,
    /// MUST be [`StateDType::F32`] per PR #270; any sub-F32 dtype is rejected fail-closed.
    pub gdn_dtype: StateDType,
    pub kv_dtype: StateDType,
    pub ple_digest: String,
    pub adapter_digest: String,
    pub loop_pass_count: u32,
}

impl HybridStateContractKey {
    /// Validates every cryptographic and precision invariant fail-closed.
    pub fn validate(&self) -> Result<(), StateIncompatibilityReason> {
        if self.state_format_version != HZHS_FORMAT_VERSION {
            return Err(StateIncompatibilityReason::FormatVersionMismatch {
                expected: HZHS_FORMAT_VERSION,
                actual: self.state_format_version,
            });
        }
        if !self.gdn_dtype.meets_f32_floor() {
            return Err(StateIncompatibilityReason::SubF32GdnPrecision {
                found: self.gdn_dtype,
            });
        }
        if self.loop_pass_count == 0 {
            return Err(StateIncompatibilityReason::InvalidContractField(
                "loop_pass_count must be >= 1".to_string(),
            ));
        }
        if self.authorized_tenant_scope.org_id.trim().is_empty() {
            return Err(StateIncompatibilityReason::InvalidContractField(
                "authorized_tenant_scope.org_id must be non-empty".to_string(),
            ));
        }
        if self.weight_revision.trim().is_empty() {
            return Err(StateIncompatibilityReason::InvalidContractField(
                "weight_revision must be non-empty".to_string(),
            ));
        }
        if self.position_range.start > self.position_range.end {
            return Err(StateIncompatibilityReason::InvalidContractField(format!(
                "invalid position_range {}..{}",
                self.position_range.start, self.position_range.end
            )));
        }
        for (name, hex_val) in [
            ("model_sha256", &self.model_sha256),
            ("tokenizer_sha256", &self.tokenizer_sha256),
            ("prefix_tokens_sha256", &self.prefix_tokens_sha256),
            ("ple_digest", &self.ple_digest),
            ("adapter_digest", &self.adapter_digest),
        ] {
            if !is_valid_sha256_hex(hex_val) {
                return Err(StateIncompatibilityReason::InvalidContractField(format!(
                    "{name} `{hex_val}` is not a valid 64 lowercase hex SHA-256"
                )));
            }
        }
        Ok(())
    }

    /// Computes a deterministic, length-prefixed, domain-separated SHA-256 digest over all
    /// 12 contract bindings (with `memory_namespaces` canonicalized in sorted order).
    pub fn contract_digest(&self) -> String {
        let canonical_ns = self.authorized_tenant_scope.canonical_namespaces();
        let mut h = Sha256::new();
        h.update(CONTRACT_DOMAIN_TAG);
        sha256_update_str(&mut h, &self.model_sha256);
        sha256_update_str(&mut h, &self.tokenizer_sha256);
        sha256_update_str(&mut h, &self.weight_revision);
        sha256_update_str(&mut h, &self.authorized_tenant_scope.org_id);
        sha256_update_opt_str(&mut h, self.authorized_tenant_scope.project_id.as_deref());
        sha256_update_str_slice(&mut h, &canonical_ns);
        sha256_update_str(&mut h, &self.prefix_tokens_sha256);
        h.update(self.position_range.start.to_le_bytes());
        h.update(self.position_range.end.to_le_bytes());
        h.update(self.state_format_version.to_le_bytes());
        h.update([self.gdn_dtype.wire_tag()]);
        h.update([self.kv_dtype.wire_tag()]);
        sha256_update_str(&mut h, &self.ple_digest);
        sha256_update_str(&mut h, &self.adapter_digest);
        h.update(self.loop_pass_count.to_le_bytes());
        hex_lower_32(&h.finalize().into())
    }

    /// Fail-closed admission check determining whether `self` (cached snapshot key) can be
    /// safely shared with `other` (requested execution key) by `requester_scope`.
    ///
    /// Guarantees ZERO unauthorized cross-tenant or cross-project reuse and rejects ANY
    /// mismatch on model, tokenizer, revision, scope, prefix, position, adapter, memory
    /// overlay, loop passes, KV dtype, format version, or sub-F32 GDN state.
    pub fn can_share_with(
        &self,
        other: &Self,
        requester_scope: &TenantScope,
    ) -> Result<(), StateIncompatibilityReason> {
        self.validate()?;
        other.validate()?;

        // 1. Strict tenant/project authorization check on requester_scope first (zero leakage).
        if self.authorized_tenant_scope.org_id != requester_scope.org_id {
            return Err(StateIncompatibilityReason::TenantMismatch {
                expected_org: self.authorized_tenant_scope.org_id.clone(),
                requester_org: requester_scope.org_id.clone(),
            });
        }
        if self.authorized_tenant_scope.org_id != other.authorized_tenant_scope.org_id {
            return Err(StateIncompatibilityReason::TenantMismatch {
                expected_org: self.authorized_tenant_scope.org_id.clone(),
                requester_org: other.authorized_tenant_scope.org_id.clone(),
            });
        }
        if self.authorized_tenant_scope.project_id != requester_scope.project_id {
            return Err(StateIncompatibilityReason::ProjectMismatch {
                expected_project: self.authorized_tenant_scope.project_id.clone(),
                requester_project: requester_scope.project_id.clone(),
            });
        }
        if self.authorized_tenant_scope.project_id != other.authorized_tenant_scope.project_id {
            return Err(StateIncompatibilityReason::ProjectMismatch {
                expected_project: self.authorized_tenant_scope.project_id.clone(),
                requester_project: other.authorized_tenant_scope.project_id.clone(),
            });
        }

        let self_ns = self.authorized_tenant_scope.canonical_namespaces();
        let req_ns = requester_scope.canonical_namespaces();
        let other_ns = other.authorized_tenant_scope.canonical_namespaces();

        let missing: Vec<String> = self_ns
            .iter()
            .filter(|ns| !req_ns.contains(ns))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Err(StateIncompatibilityReason::UnauthorizedMemoryNamespace {
                missing_namespaces: missing,
            });
        }
        if self_ns != other_ns {
            return Err(StateIncompatibilityReason::MemoryNamespaceSetMismatch {
                expected: self_ns,
                actual: other_ns,
            });
        }

        // 2. Exact execution contract bindings.
        if self.model_sha256 != other.model_sha256 {
            return Err(StateIncompatibilityReason::ModelMismatch {
                expected: self.model_sha256.clone(),
                actual: other.model_sha256.clone(),
            });
        }
        if self.tokenizer_sha256 != other.tokenizer_sha256 {
            return Err(StateIncompatibilityReason::TokenizerMismatch {
                expected: self.tokenizer_sha256.clone(),
                actual: other.tokenizer_sha256.clone(),
            });
        }
        if self.weight_revision != other.weight_revision {
            return Err(StateIncompatibilityReason::WeightRevisionMismatch {
                expected: self.weight_revision.clone(),
                actual: other.weight_revision.clone(),
            });
        }
        if self.prefix_tokens_sha256 != other.prefix_tokens_sha256 {
            return Err(StateIncompatibilityReason::PrefixTokensMismatch {
                expected: self.prefix_tokens_sha256.clone(),
                actual: other.prefix_tokens_sha256.clone(),
            });
        }
        if self.position_range != other.position_range {
            return Err(StateIncompatibilityReason::PositionRangeMismatch {
                expected: self.position_range,
                actual: other.position_range,
            });
        }
        if self.kv_dtype != other.kv_dtype {
            return Err(StateIncompatibilityReason::KvDTypeMismatch {
                expected: self.kv_dtype,
                actual: other.kv_dtype,
            });
        }
        if self.ple_digest != other.ple_digest {
            return Err(StateIncompatibilityReason::PleOverlayDigestMismatch {
                expected: self.ple_digest.clone(),
                actual: other.ple_digest.clone(),
            });
        }
        if self.adapter_digest != other.adapter_digest {
            return Err(StateIncompatibilityReason::AdapterDigestMismatch {
                expected: self.adapter_digest.clone(),
                actual: other.adapter_digest.clone(),
            });
        }
        if self.loop_pass_count != other.loop_pass_count {
            return Err(StateIncompatibilityReason::LoopPassCountMismatch {
                expected: self.loop_pass_count,
                actual: other.loop_pass_count,
            });
        }

        Ok(())
    }
}

/// Complete 7-plane Zen 7 distributed hybrid-state snapshot transferable across cluster nodes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridStateSnapshot {
    pub key: HybridStateContractKey,
    pub attention_kv: AttentionKvPlane,
    pub gdn_recurrent: GdnRecurrentPlane,
    pub qsa_sparse_history: QsaSparseHistoryPlane,
    pub conv1d_state: Conv1dStatePlane,
    pub ple_overlay: PleOverlayBinding,
    pub adapter_state: AdapterStateBinding,
    pub speculative: SpeculativeStatePlane,
}

/// Errors returned by hybrid-state validation, wire codec, migration, and store operations.
#[derive(Debug, Error)]
pub enum HybridStateError {
    #[error("contract admission rejected: {0}")]
    Incompatible(#[from] StateIncompatibilityReason),
    #[error(
        "GDN recurrent state layer {layer_index:?} has dtype {dtype:?}, violating strict F32 floor"
    )]
    SubF32GdnRecurrentState {
        layer_index: Option<u32>,
        dtype: StateDType,
    },
    #[error("hybrid-state validation failed: {0}")]
    Validation(String),
    #[error("HZHS wire format error: {0}")]
    WireFormat(String),
    #[error("HZHS integrity check failed: payload SHA-256 mismatch (corrupted or tampered state)")]
    IntegrityChecksumMismatch,
    #[error("HZHS payload size {declared_bytes} exceeds anti-OOM limit {limit_bytes}")]
    PayloadExceedsLimit {
        declared_bytes: u64,
        limit_bytes: usize,
    },
    #[error("target node `{node_id}` cannot execute migrated hybrid state: {reason}")]
    TargetNodeIncompatible { node_id: String, reason: String },
    #[error("snapshot not found for contract digest `{0}`")]
    NotFound(String),
    #[error("speculative epoch error: {0}")]
    SpeculativeEpoch(String),
    #[error("air-gapped local store I/O error: {0}")]
    Io(String),
}

impl HybridStateSnapshot {
    /// Validates all 7 planes and cross-checks cryptographic bindings against `self.key`.
    pub fn validate(&self) -> Result<(), HybridStateError> {
        self.key.validate()?;
        self.attention_kv.validate(self.key.kv_dtype)?;
        self.gdn_recurrent.validate()?;
        self.qsa_sparse_history.validate()?;
        self.conv1d_state.validate()?;
        self.ple_overlay.validate()?;
        self.adapter_state.validate()?;
        self.speculative.validate()?;

        let ple_digest = self.ple_overlay.binding_digest();
        if ple_digest != self.key.ple_digest {
            return Err(HybridStateError::Validation(format!(
                "ple_overlay.binding_digest()={ple_digest} != key.ple_digest={}",
                self.key.ple_digest
            )));
        }

        let adapter_digest = self.adapter_state.binding_digest();
        if adapter_digest != self.key.adapter_digest {
            return Err(HybridStateError::Validation(format!(
                "adapter_state.binding_digest()={adapter_digest} != key.adapter_digest={}",
                self.key.adapter_digest
            )));
        }

        if self.adapter_state.parent_base_sha256 != self.key.model_sha256 {
            return Err(HybridStateError::Validation(format!(
                "adapter_state.parent_base_sha256={} != key.model_sha256={} (fail-closed base lineage mismatch)",
                self.adapter_state.parent_base_sha256, self.key.model_sha256
            )));
        }

        let mut ple_ns = self.ple_overlay.authorized_namespaces.clone();
        canonicalize_string_vec(&mut ple_ns);
        let key_ns = self.key.authorized_tenant_scope.canonical_namespaces();
        if ple_ns != key_ns {
            return Err(HybridStateError::Validation(format!(
                "ple_overlay.authorized_namespaces={ple_ns:?} != key.authorized_tenant_scope.memory_namespaces={key_ns:?}"
            )));
        }

        Ok(())
    }

    /// Estimated RAM/VRAM footprint of all state planes on a target decode node.
    pub fn estimated_memory_bytes(&self) -> u64 {
        self.attention_kv
            .byte_size()
            .saturating_add(self.gdn_recurrent.byte_size())
            .saturating_add(self.qsa_sparse_history.byte_size())
            .saturating_add(self.conv1d_state.byte_size())
            .saturating_add(
                u64::try_from(self.speculative.pending_draft_tokens.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(4),
            )
    }

    /// Serializes this snapshot into the deterministic `HZHS` v1 binary wire format
    /// with explicit magic, version, payload length, and SHA-256 payload integrity digest.
    pub fn to_bytes(&self) -> Result<Vec<u8>, HybridStateError> {
        self.validate()?;

        let mut payload = WireWriter::new();
        write_contract_key(&mut payload, &self.key)?;
        write_attention_kv_plane(&mut payload, &self.attention_kv)?;
        write_gdn_plane(&mut payload, &self.gdn_recurrent)?;
        write_qsa_plane(&mut payload, &self.qsa_sparse_history)?;
        write_conv1d_plane(&mut payload, &self.conv1d_state)?;
        write_ple_binding(&mut payload, &self.ple_overlay)?;
        write_adapter_binding(&mut payload, &self.adapter_state)?;
        write_speculative_plane(&mut payload, &self.speculative)?;

        let payload_bytes = payload.into_bytes();
        if payload_bytes.len() > MAX_HZHS_PAYLOAD_BYTES {
            return Err(HybridStateError::PayloadExceedsLimit {
                declared_bytes: u64::try_from(payload_bytes.len()).unwrap_or(u64::MAX),
                limit_bytes: MAX_HZHS_PAYLOAD_BYTES,
            });
        }

        let payload_len_u64 = u64::try_from(payload_bytes.len())
            .map_err(|_| HybridStateError::WireFormat("payload length exceeds u64".to_string()))?;
        let digest: [u8; 32] = Sha256::digest(&payload_bytes).into();

        let mut out = Vec::with_capacity(HZHS_HEADER_BYTES + payload_bytes.len());
        out.extend_from_slice(HZHS_MAGIC);
        out.extend_from_slice(&HZHS_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&payload_len_u64.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&0u32.to_le_bytes()); // flags (reserved, must be 0)
        out.extend_from_slice(&payload_bytes);
        Ok(out)
    }

    /// Deserializes and verifies an `HZHS` v1 binary snapshot using the default anti-OOM limit.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridStateError> {
        Self::from_bytes_with_limit(bytes, MAX_HZHS_PAYLOAD_BYTES)
    }

    /// Deserializes and verifies an `HZHS` v1 binary snapshot with an explicit anti-OOM byte limit.
    pub fn from_bytes_with_limit(
        bytes: &[u8],
        max_payload_bytes: usize,
    ) -> Result<Self, HybridStateError> {
        if bytes.len() < HZHS_HEADER_BYTES {
            return Err(HybridStateError::WireFormat(format!(
                "truncated HZHS header: got {} bytes, need at least {HZHS_HEADER_BYTES}",
                bytes.len()
            )));
        }
        if &bytes[0..4] != HZHS_MAGIC {
            return Err(HybridStateError::WireFormat(
                "invalid HZHS magic header".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != HZHS_FORMAT_VERSION {
            return Err(HybridStateError::Incompatible(
                StateIncompatibilityReason::FormatVersionMismatch {
                    expected: HZHS_FORMAT_VERSION,
                    actual: version,
                },
            ));
        }
        let declared_len = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let limit_u64 = u64::try_from(max_payload_bytes).unwrap_or(u64::MAX);
        if declared_len > limit_u64 {
            return Err(HybridStateError::PayloadExceedsLimit {
                declared_bytes: declared_len,
                limit_bytes: max_payload_bytes,
            });
        }
        let flags = u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]);
        if flags != 0 {
            return Err(HybridStateError::WireFormat(format!(
                "unsupported non-zero HZHS flags: 0x{flags:08x}"
            )));
        }

        let payload_len =
            usize::try_from(declared_len).map_err(|_| HybridStateError::PayloadExceedsLimit {
                declared_bytes: declared_len,
                limit_bytes: max_payload_bytes,
            })?;
        let expected_total = HZHS_HEADER_BYTES.checked_add(payload_len).ok_or_else(|| {
            HybridStateError::WireFormat("total frame length overflow".to_string())
        })?;
        if bytes.len() != expected_total {
            return Err(HybridStateError::WireFormat(format!(
                "HZHS frame length mismatch: header declares {expected_total} total bytes, got {}",
                bytes.len()
            )));
        }

        let payload = &bytes[HZHS_HEADER_BYTES..];
        let expected_digest = &bytes[16..48];
        let actual_digest: [u8; 32] = Sha256::digest(payload).into();
        if actual_digest.as_slice() != expected_digest {
            return Err(HybridStateError::IntegrityChecksumMismatch);
        }

        let mut reader = WireReader::new(payload);
        let key = read_contract_key(&mut reader)?;
        let attention_kv = read_attention_kv_plane(&mut reader)?;
        let gdn_recurrent = read_gdn_plane(&mut reader)?;
        let qsa_sparse_history = read_qsa_plane(&mut reader)?;
        let conv1d_state = read_conv1d_plane(&mut reader)?;
        let ple_overlay = read_ple_binding(&mut reader)?;
        let adapter_state = read_adapter_binding(&mut reader)?;
        let speculative = read_speculative_plane(&mut reader)?;

        if reader.remaining() != 0 {
            return Err(HybridStateError::WireFormat(format!(
                "unexpected {} trailing bytes in HZHS payload",
                reader.remaining()
            )));
        }

        let snapshot = Self {
            key,
            attention_kv,
            gdn_recurrent,
            qsa_sparse_history,
            conv1d_state,
            ple_overlay,
            adapter_state,
            speculative,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }
}

/// Capabilities advertised by a target cluster node receiving a migrated hybrid-state snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCapabilities {
    pub node_id: String,
    pub backend: ComputeBackend,
    pub avail_memory_bytes: u64,
    pub supported_kv_dtypes: Vec<StateDType>,
    /// Must be `true` to accept Zen 7 GDN recurrent F32 state.
    pub supports_f32_gdn: bool,
    pub loaded_model_sha256: String,
    pub loaded_tokenizer_sha256: String,
    pub loaded_weight_revision: String,
    pub loaded_ple_table_sha256: String,
    pub loaded_adapter_skus: Vec<String>,
    pub loaded_delta_bundles: Vec<String>,
    pub max_loop_pass_count: u32,
    pub is_airgapped: bool,
}

impl NodeCapabilities {
    /// Verifies fail-closed that this target node can faithfully continue decoding `snapshot`.
    pub fn verify_can_host(&self, snapshot: &HybridStateSnapshot) -> Result<(), HybridStateError> {
        let reject = |reason: String| HybridStateError::TargetNodeIncompatible {
            node_id: self.node_id.clone(),
            reason,
        };

        if !self.supports_f32_gdn {
            return Err(reject(
                "target node does not support mandatory F32 GDN recurrent state".to_string(),
            ));
        }
        if !self.supported_kv_dtypes.contains(&snapshot.key.kv_dtype) {
            return Err(reject(format!(
                "target node does not support kv_dtype {:?}",
                snapshot.key.kv_dtype
            )));
        }
        if self.loaded_model_sha256 != snapshot.key.model_sha256 {
            return Err(reject(format!(
                "loaded_model_sha256={} != snapshot.model_sha256={}",
                self.loaded_model_sha256, snapshot.key.model_sha256
            )));
        }
        if self.loaded_tokenizer_sha256 != snapshot.key.tokenizer_sha256 {
            return Err(reject(format!(
                "loaded_tokenizer_sha256={} != snapshot.tokenizer_sha256={}",
                self.loaded_tokenizer_sha256, snapshot.key.tokenizer_sha256
            )));
        }
        if self.loaded_weight_revision != snapshot.key.weight_revision {
            return Err(reject(format!(
                "loaded_weight_revision=`{}` != snapshot.weight_revision=`{}`",
                self.loaded_weight_revision, snapshot.key.weight_revision
            )));
        }
        if self.loaded_ple_table_sha256 != snapshot.ple_overlay.ple_table_sha256 {
            return Err(reject(format!(
                "loaded_ple_table_sha256={} != snapshot.ple_table_sha256={}",
                self.loaded_ple_table_sha256, snapshot.ple_overlay.ple_table_sha256
            )));
        }
        if let Some(ref sku) = snapshot.adapter_state.switch_linear_sku {
            if !self.loaded_adapter_skus.contains(sku) {
                return Err(reject(format!(
                    "required SwitchLinear adapter SKU `{sku}` is not mounted on target node"
                )));
            }
        }
        if let Some(ref bundle) = snapshot.adapter_state.delta_bundle_ref {
            if !self.loaded_delta_bundles.contains(bundle) {
                return Err(reject(format!(
                    "required CompressedDeltaBundle `{bundle}` is not mounted on target node"
                )));
            }
        }
        if self.max_loop_pass_count < snapshot.key.loop_pass_count {
            return Err(reject(format!(
                "target max_loop_pass_count={} < required loop_pass_count={}",
                self.max_loop_pass_count, snapshot.key.loop_pass_count
            )));
        }
        let needed_mem = snapshot.estimated_memory_bytes();
        if self.avail_memory_bytes < needed_mem {
            return Err(reject(format!(
                "insufficient memory on target node: avail={} < snapshot_bytes={needed_mem}",
                self.avail_memory_bytes
            )));
        }
        Ok(())
    }
}

/// Verified handoff receipt produced when migrating hybrid state from Node A to Node B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationReceipt {
    pub contract_digest: String,
    pub target_node_id: String,
    pub target_backend: ComputeBackend,
    pub wire_bytes_len: usize,
    pub payload_sha256: String,
    pub verified_epoch: u64,
    pub snapshot: HybridStateSnapshot,
}

#[derive(Clone, Debug)]
struct SpeculativeLineage {
    committed_epoch: u64,
    committed_contract_digest: String,
    committed_snapshot: HybridStateSnapshot,
    staged_by_epoch: BTreeMap<u64, HybridStateSnapshot>,
}

/// In-memory + optional air-gapped local filesystem cache store for Zen 7 distributed
/// hybrid-state snapshots, cross-node migration verification, and speculative commit/rollback.
pub struct DistributedHybridStateStore {
    storage_dir: Option<PathBuf>,
    snapshots: HashMap<String, HybridStateSnapshot>,
    lineages: HashMap<String, SpeculativeLineage>,
}

impl DistributedHybridStateStore {
    /// Creates a pure in-memory store (zero disk or network I/O).
    pub fn in_memory() -> Self {
        Self {
            storage_dir: None,
            snapshots: HashMap::new(),
            lineages: HashMap::new(),
        }
    }

    /// Creates a store backed by an air-gapped local or cluster-shared filesystem directory.
    pub fn with_directory(dir: impl AsRef<Path>) -> Result<Self, HybridStateError> {
        let path = dir.as_ref().to_path_buf();
        fs::create_dir_all(&path).map_err(|e| {
            HybridStateError::Io(format!("create_dir_all({}): {e}", path.display()))
        })?;
        Ok(Self {
            storage_dir: Some(path),
            snapshots: HashMap::new(),
            lineages: HashMap::new(),
        })
    }

    /// Validates, serializes (`HZHS` v1), and stores a committed snapshot.
    /// Returns the deterministic 64-hex `contract_digest`.
    pub fn put_snapshot(
        &mut self,
        snapshot: HybridStateSnapshot,
    ) -> Result<String, HybridStateError> {
        snapshot.validate()?;
        let wire = snapshot.to_bytes()?;
        let digest = snapshot.key.contract_digest();

        if let Some(ref dir) = self.storage_dir {
            write_atomic_hzhs(dir, &digest, &wire)?;
        }

        let ckpt_id = snapshot.speculative.draft_checkpoint_id.clone();
        let epoch = snapshot.speculative.rollback_epoch;
        self.snapshots.insert(digest.clone(), snapshot.clone());
        self.lineages.insert(
            ckpt_id,
            SpeculativeLineage {
                committed_epoch: epoch,
                committed_contract_digest: digest.clone(),
                committed_snapshot: snapshot,
                staged_by_epoch: BTreeMap::new(),
            },
        );
        Ok(digest)
    }

    /// Stages a speculative snapshot at `snapshot.speculative.rollback_epoch > committed_epoch`
    /// for exact cross-node commit or rollback.
    pub fn stage_speculative(
        &mut self,
        snapshot: HybridStateSnapshot,
    ) -> Result<u64, HybridStateError> {
        snapshot.validate()?;
        let ckpt_id = snapshot.speculative.draft_checkpoint_id.clone();
        let epoch = snapshot.speculative.rollback_epoch;

        let lineage = self.lineages.get_mut(&ckpt_id).ok_or_else(|| {
            HybridStateError::SpeculativeEpoch(format!(
                "cannot stage speculative epoch {epoch}: no committed baseline for draft_checkpoint_id `{ckpt_id}`"
            ))
        })?;

        if epoch <= lineage.committed_epoch {
            return Err(HybridStateError::SpeculativeEpoch(format!(
                "staged epoch {epoch} must be strictly greater than committed epoch {}",
                lineage.committed_epoch
            )));
        }

        // Enforce immutable provenance invariants between baseline and speculative draft.
        let base = &lineage.committed_snapshot.key;
        let next = &snapshot.key;
        if base.model_sha256 != next.model_sha256
            || base.tokenizer_sha256 != next.tokenizer_sha256
            || base.weight_revision != next.weight_revision
            || base.authorized_tenant_scope != next.authorized_tenant_scope
            || base.ple_digest != next.ple_digest
            || base.adapter_digest != next.adapter_digest
            || base.loop_pass_count != next.loop_pass_count
        {
            return Err(HybridStateError::SpeculativeEpoch(
                "speculative snapshot provenance/tenant/overlay/adapter bindings diverged from committed baseline"
                    .to_string(),
            ));
        }

        lineage.staged_by_epoch.insert(epoch, snapshot);
        Ok(epoch)
    }

    /// Commits all staged speculative snapshots matching `epoch`, promoting them to active
    /// committed state (clearing `pending_draft_tokens` and persisting `HZHS` v1 to disk if
    /// configured). Fails closed if no staged snapshot exists at `epoch`.
    pub fn commit(&mut self, epoch: u64) -> Result<Vec<String>, HybridStateError> {
        let mut committed_digests = Vec::new();
        let ckpt_ids: Vec<String> = self
            .lineages
            .iter()
            .filter(|(_, l)| l.staged_by_epoch.contains_key(&epoch))
            .map(|(k, _)| k.clone())
            .collect();

        if ckpt_ids.is_empty() {
            return Err(HybridStateError::SpeculativeEpoch(format!(
                "no staged speculative snapshot found for commit epoch {epoch}"
            )));
        }

        for ckpt_id in ckpt_ids {
            if let Some(lineage) = self.lineages.get_mut(&ckpt_id) {
                if let Some(mut staged) = lineage.staged_by_epoch.remove(&epoch) {
                    // Promote draft tokens as accepted upon commit.
                    staged.speculative.accepted_token_cursor =
                        staged.speculative.accepted_token_cursor.saturating_add(
                            u64::try_from(staged.speculative.pending_draft_tokens.len())
                                .unwrap_or(0),
                        );
                    staged.speculative.pending_draft_tokens.clear();
                    staged.speculative.verified_prefix_sha256 =
                        staged.key.prefix_tokens_sha256.clone();

                    let wire = staged.to_bytes()?;
                    let new_digest = staged.key.contract_digest();
                    if let Some(ref dir) = self.storage_dir {
                        write_atomic_hzhs(dir, &new_digest, &wire)?;
                    }
                    self.snapshots.insert(new_digest.clone(), staged.clone());

                    lineage.committed_epoch = epoch;
                    lineage.committed_contract_digest = new_digest.clone();
                    lineage.committed_snapshot = staged;
                    // Drop any older superseded staged epochs <= committed epoch.
                    lineage.staged_by_epoch.retain(|&e, _| e > epoch);
                    committed_digests.push(new_digest);
                }
            }
        }

        Ok(committed_digests)
    }

    /// Rolls back all staged speculative snapshots at `>= epoch` across active lineages,
    /// restoring the exact committed pre-speculative baseline snapshots.
    pub fn rollback(&mut self, epoch: u64) -> Result<Vec<HybridStateSnapshot>, HybridStateError> {
        let mut restored = Vec::new();

        for lineage in self.lineages.values_mut() {
            let had_staged = lineage.staged_by_epoch.keys().any(|&e| e >= epoch);
            if had_staged {
                if epoch <= lineage.committed_epoch {
                    return Err(HybridStateError::SpeculativeEpoch(format!(
                        "cannot roll back to epoch {epoch} <= already committed epoch {}",
                        lineage.committed_epoch
                    )));
                }
                lineage.staged_by_epoch.retain(|&e, _| e < epoch);
                // Re-ensure committed snapshot is active in memory and on disk.
                let digest = lineage.committed_contract_digest.clone();
                let baseline = lineage.committed_snapshot.clone();
                if let Some(ref dir) = self.storage_dir {
                    let wire = baseline.to_bytes()?;
                    write_atomic_hzhs(dir, &digest, &wire)?;
                }
                self.snapshots.insert(digest, baseline.clone());
                restored.push(baseline);
            }
        }

        if restored.is_empty() {
            return Err(HybridStateError::SpeculativeEpoch(format!(
                "no staged speculative snapshot >= epoch {epoch} to roll back"
            )));
        }

        Ok(restored)
    }

    /// Returns the currently active committed snapshot for a `draft_checkpoint_id`.
    pub fn active_committed_for_checkpoint(
        &self,
        draft_checkpoint_id: &str,
    ) -> Option<&HybridStateSnapshot> {
        self.lineages
            .get(draft_checkpoint_id)
            .map(|l| &l.committed_snapshot)
    }

    /// Retrieves, verifies (`HZHS` v1 integrity + contract admission + tenant isolation +
    /// target node capability checks), and produces a [`MigrationReceipt`] for cross-node handoff.
    pub fn migrate_and_verify(
        &mut self,
        expected_key: &HybridStateContractKey,
        target_node_caps: &NodeCapabilities,
        requester_scope: &TenantScope,
    ) -> Result<MigrationReceipt, HybridStateError> {
        expected_key.validate()?;
        let digest = expected_key.contract_digest();

        // Load from in-memory cache or fall back to air-gapped local filesystem `.hzhs`.
        let (snapshot, wire_bytes) = if let Some(cached) = self.snapshots.get(&digest) {
            let wire = cached.to_bytes()?;
            // Round-trip verify via from_bytes to guarantee wire + checksum + validation invariants.
            let verified = HybridStateSnapshot::from_bytes(&wire)?;
            (verified, wire)
        } else if let Some(ref dir) = self.storage_dir {
            let path = dir.join(format!("{digest}.hzhs"));
            let wire = fs::read(&path).map_err(|_| HybridStateError::NotFound(digest.clone()))?;
            let verified = HybridStateSnapshot::from_bytes(&wire)?;
            self.snapshots.insert(digest.clone(), verified.clone());
            (verified, wire)
        } else {
            return Err(HybridStateError::NotFound(digest));
        };

        // Fail-closed contract & zero-cross-tenant admission check.
        snapshot.key.can_share_with(expected_key, requester_scope)?;
        // Fail-closed target node capability verification.
        target_node_caps.verify_can_host(&snapshot)?;

        let payload_sha256 = hex_lower_32(wire_bytes[16..48].try_into().map_err(|_| {
            HybridStateError::WireFormat("invalid header digest slice".to_string())
        })?);

        Ok(MigrationReceipt {
            contract_digest: digest,
            target_node_id: target_node_caps.node_id.clone(),
            target_backend: target_node_caps.backend,
            wire_bytes_len: wire_bytes.len(),
            payload_sha256,
            verified_epoch: snapshot.speculative.rollback_epoch,
            snapshot,
        })
    }
}

/// Deterministically hashes a token sequence into a 64 lowercase hex SHA-256 prefix digest.
pub fn hash_token_ids(tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(TOKEN_PREFIX_DOMAIN_TAG);
    let len_u64 = u64::try_from(tokens.len()).unwrap_or(u64::MAX);
    h.update(len_u64.to_le_bytes());
    for &t in tokens {
        h.update(t.to_le_bytes());
    }
    hex_lower_32(&h.finalize().into())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn canonicalize_string_vec(v: &mut Vec<String>) {
    v.sort();
    v.dedup();
}

fn sha256_update_str(h: &mut Sha256, s: &str) {
    let len_u64 = u64::try_from(s.len()).unwrap_or(u64::MAX);
    h.update(len_u64.to_le_bytes());
    h.update(s.as_bytes());
}

fn sha256_update_opt_str(h: &mut Sha256, opt: Option<&str>) {
    match opt {
        None => h.update([0u8]),
        Some(s) => {
            h.update([1u8]);
            sha256_update_str(h, s);
        }
    }
}

fn sha256_update_str_slice(h: &mut Sha256, items: &[String]) {
    let len_u64 = u64::try_from(items.len()).unwrap_or(u64::MAX);
    h.update(len_u64.to_le_bytes());
    for item in items {
        sha256_update_str(h, item);
    }
}

fn hex_lower_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(char::from(LUT[usize::from(b >> 4)]));
        out.push(char::from(LUT[usize::from(b & 0x0f)]));
    }
    out
}

fn write_atomic_hzhs(dir: &Path, digest: &str, bytes: &[u8]) -> Result<(), HybridStateError> {
    let final_path = dir.join(format!("{digest}.hzhs"));
    let tmp_path = dir.join(format!("{digest}.hzhs.tmp"));
    let mut file = fs::File::create(&tmp_path)
        .map_err(|e| HybridStateError::Io(format!("create({}): {e}", tmp_path.display())))?;
    file.write_all(bytes)
        .map_err(|e| HybridStateError::Io(format!("write({}): {e}", tmp_path.display())))?;
    file.sync_all()
        .map_err(|e| HybridStateError::Io(format!("sync({}): {e}", tmp_path.display())))?;
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        HybridStateError::Io(format!(
            "rename({} -> {}): {e}",
            tmp_path.display(),
            final_path.display()
        ))
    })?;
    Ok(())
}

// ============================================================================
// Deterministic Bounded Binary Wire Codec (`HZHS` v1)
// ============================================================================

struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_bytes(&mut self, bytes: &[u8], limit: usize) -> Result<(), HybridStateError> {
        if bytes.len() > limit {
            return Err(HybridStateError::WireFormat(format!(
                "field byte length {} exceeds limit {limit}",
                bytes.len()
            )));
        }
        let len_u32 = u32::try_from(bytes.len()).map_err(|_| {
            HybridStateError::WireFormat("byte field length exceeds u32".to_string())
        })?;
        self.write_u32(len_u32);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn write_str(&mut self, s: &str) -> Result<(), HybridStateError> {
        self.write_bytes(s.as_bytes(), MAX_HZHS_STRING_BYTES)
    }

    fn write_opt_str(&mut self, opt: Option<&str>) -> Result<(), HybridStateError> {
        match opt {
            None => {
                self.write_u8(0);
                Ok(())
            }
            Some(s) => {
                self.write_u8(1);
                self.write_str(s)
            }
        }
    }

    fn write_str_vec(&mut self, items: &[String]) -> Result<(), HybridStateError> {
        if items.len() > MAX_HZHS_VEC_ITEMS {
            return Err(HybridStateError::WireFormat(
                "string vector exceeds MAX_HZHS_VEC_ITEMS".to_string(),
            ));
        }
        let len_u32 = u32::try_from(items.len())
            .map_err(|_| HybridStateError::WireFormat("vec length exceeds u32".to_string()))?;
        self.write_u32(len_u32);
        for item in items {
            self.write_str(item)?;
        }
        Ok(())
    }

    fn write_u32_vec(&mut self, items: &[u32]) -> Result<(), HybridStateError> {
        if items.len() > MAX_HZHS_VEC_ITEMS {
            return Err(HybridStateError::WireFormat(
                "u32 vector exceeds MAX_HZHS_VEC_ITEMS".to_string(),
            ));
        }
        let len_u32 = u32::try_from(items.len())
            .map_err(|_| HybridStateError::WireFormat("vec length exceeds u32".to_string()))?;
        self.write_u32(len_u32);
        for &v in items {
            self.write_u32(v);
        }
        Ok(())
    }
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], HybridStateError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            HybridStateError::WireFormat("wire reader offset overflow".to_string())
        })?;
        if end > self.buf.len() {
            return Err(HybridStateError::WireFormat(format!(
                "unexpected EOF: need {n} bytes, only {} remaining",
                self.remaining()
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, HybridStateError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, HybridStateError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, HybridStateError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_bytes(&mut self, limit: usize) -> Result<Vec<u8>, HybridStateError> {
        let len_u32 = self.read_u32()?;
        let len = usize::try_from(len_u32)
            .map_err(|_| HybridStateError::WireFormat("byte length exceeds usize".to_string()))?;
        if len > limit {
            return Err(HybridStateError::WireFormat(format!(
                "field length {len} exceeds anti-OOM limit {limit}"
            )));
        }
        if len > self.remaining() {
            return Err(HybridStateError::WireFormat(format!(
                "field length {len} exceeds remaining payload bytes {}",
                self.remaining()
            )));
        }
        Ok(self.take(len)?.to_vec())
    }

    fn read_str(&mut self) -> Result<String, HybridStateError> {
        let raw = self.read_bytes(MAX_HZHS_STRING_BYTES)?;
        String::from_utf8(raw)
            .map_err(|e| HybridStateError::WireFormat(format!("invalid UTF-8 string: {e}")))
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, HybridStateError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            other => Err(HybridStateError::WireFormat(format!(
                "invalid option tag {other}"
            ))),
        }
    }

    fn read_str_vec(&mut self) -> Result<Vec<String>, HybridStateError> {
        let count_u32 = self.read_u32()?;
        let count = usize::try_from(count_u32)
            .map_err(|_| HybridStateError::WireFormat("vec count exceeds usize".to_string()))?;
        if count > MAX_HZHS_VEC_ITEMS {
            return Err(HybridStateError::WireFormat(format!(
                "string vector count {count} exceeds anti-OOM limit {MAX_HZHS_VEC_ITEMS}"
            )));
        }
        // Each string needs at least 4 bytes for its length prefix.
        if count.saturating_mul(4) > self.remaining() {
            return Err(HybridStateError::WireFormat(
                "string vector count exceeds remaining payload capacity".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_str()?);
        }
        Ok(out)
    }

    fn read_u32_vec(&mut self) -> Result<Vec<u32>, HybridStateError> {
        let count_u32 = self.read_u32()?;
        let count = usize::try_from(count_u32)
            .map_err(|_| HybridStateError::WireFormat("u32 vec count exceeds usize".to_string()))?;
        if count > MAX_HZHS_VEC_ITEMS {
            return Err(HybridStateError::WireFormat(format!(
                "u32 vector count {count} exceeds anti-OOM limit {MAX_HZHS_VEC_ITEMS}"
            )));
        }
        if count.saturating_mul(4) > self.remaining() {
            return Err(HybridStateError::WireFormat(
                "u32 vector count exceeds remaining payload capacity".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_u32()?);
        }
        Ok(out)
    }

    fn read_layer_count(&mut self) -> Result<usize, HybridStateError> {
        let count_u32 = self.read_u32()?;
        let count = usize::try_from(count_u32)
            .map_err(|_| HybridStateError::WireFormat("layer count exceeds usize".to_string()))?;
        if count > MAX_HZHS_LAYERS {
            return Err(HybridStateError::WireFormat(format!(
                "layer count {count} exceeds anti-OOM limit {MAX_HZHS_LAYERS}"
            )));
        }
        Ok(count)
    }
}

fn write_contract_key(
    w: &mut WireWriter,
    key: &HybridStateContractKey,
) -> Result<(), HybridStateError> {
    w.write_str(&key.model_sha256)?;
    w.write_str(&key.tokenizer_sha256)?;
    w.write_str(&key.weight_revision)?;
    w.write_str(&key.authorized_tenant_scope.org_id)?;
    w.write_opt_str(key.authorized_tenant_scope.project_id.as_deref())?;
    let canonical_ns = key.authorized_tenant_scope.canonical_namespaces();
    w.write_str_vec(&canonical_ns)?;
    w.write_str(&key.prefix_tokens_sha256)?;
    w.write_u64(key.position_range.start);
    w.write_u64(key.position_range.end);
    w.write_u32(key.state_format_version);
    w.write_u8(key.gdn_dtype.wire_tag());
    w.write_u8(key.kv_dtype.wire_tag());
    w.write_str(&key.ple_digest)?;
    w.write_str(&key.adapter_digest)?;
    w.write_u32(key.loop_pass_count);
    Ok(())
}

fn read_contract_key(r: &mut WireReader<'_>) -> Result<HybridStateContractKey, HybridStateError> {
    let model_sha256 = r.read_str()?;
    let tokenizer_sha256 = r.read_str()?;
    let weight_revision = r.read_str()?;
    let org_id = r.read_str()?;
    let project_id = r.read_opt_str()?;
    let memory_namespaces = r.read_str_vec()?;
    let prefix_tokens_sha256 = r.read_str()?;
    let start = r.read_u64()?;
    let end = r.read_u64()?;
    let state_format_version = r.read_u32()?;
    let gdn_dtype = StateDType::from_wire_tag(r.read_u8()?)?;
    let kv_dtype = StateDType::from_wire_tag(r.read_u8()?)?;
    let ple_digest = r.read_str()?;
    let adapter_digest = r.read_str()?;
    let loop_pass_count = r.read_u32()?;

    Ok(HybridStateContractKey {
        model_sha256,
        tokenizer_sha256,
        weight_revision,
        authorized_tenant_scope: TenantScope::new(org_id, project_id, memory_namespaces),
        prefix_tokens_sha256,
        position_range: PositionRange { start, end },
        state_format_version,
        gdn_dtype,
        kv_dtype,
        ple_digest,
        adapter_digest,
        loop_pass_count,
    })
}

fn write_attention_kv_plane(
    w: &mut WireWriter,
    plane: &AttentionKvPlane,
) -> Result<(), HybridStateError> {
    if plane.layers.len() > MAX_HZHS_LAYERS {
        return Err(HybridStateError::WireFormat(
            "attention KV layer count exceeds MAX_HZHS_LAYERS".to_string(),
        ));
    }
    w.write_u32(u32::try_from(plane.layers.len()).unwrap_or(u32::MAX));
    for l in &plane.layers {
        w.write_u32(l.layer_index);
        w.write_u32(l.num_kv_heads);
        w.write_u32(l.head_dim);
        w.write_u32(l.seq_len);
        w.write_u8(l.dtype.wire_tag());
        match l.layout {
            KvLayout::Bhsd => w.write_u8(1),
            KvLayout::Bshd => w.write_u8(2),
            KvLayout::PagedBlocks { block_size } => {
                w.write_u8(3);
                w.write_u32(block_size);
            }
        }
        w.write_bytes(&l.k_bytes, MAX_HZHS_TENSOR_BYTES)?;
        w.write_bytes(&l.v_bytes, MAX_HZHS_TENSOR_BYTES)?;
        w.write_u32_vec(&l.paged_block_ids)?;
    }
    Ok(())
}

fn read_attention_kv_plane(r: &mut WireReader<'_>) -> Result<AttentionKvPlane, HybridStateError> {
    let count = r.read_layer_count()?;
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_index = r.read_u32()?;
        let num_kv_heads = r.read_u32()?;
        let head_dim = r.read_u32()?;
        let seq_len = r.read_u32()?;
        let dtype = StateDType::from_wire_tag(r.read_u8()?)?;
        let layout = match r.read_u8()? {
            1 => KvLayout::Bhsd,
            2 => KvLayout::Bshd,
            3 => KvLayout::PagedBlocks {
                block_size: r.read_u32()?,
            },
            other => {
                return Err(HybridStateError::WireFormat(format!(
                    "unknown KvLayout wire tag {other}"
                )));
            }
        };
        let k_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        let v_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        let paged_block_ids = r.read_u32_vec()?;
        layers.push(AttentionKvLayerState {
            layer_index,
            num_kv_heads,
            head_dim,
            seq_len,
            dtype,
            layout,
            k_bytes,
            v_bytes,
            paged_block_ids,
        });
    }
    Ok(AttentionKvPlane { layers })
}

fn write_gdn_plane(w: &mut WireWriter, plane: &GdnRecurrentPlane) -> Result<(), HybridStateError> {
    if plane.layers.len() > MAX_HZHS_LAYERS {
        return Err(HybridStateError::WireFormat(
            "GDN layer count exceeds MAX_HZHS_LAYERS".to_string(),
        ));
    }
    w.write_u32(u32::try_from(plane.layers.len()).unwrap_or(u32::MAX));
    for l in &plane.layers {
        w.write_u32(l.layer_index);
        w.write_u32(l.num_heads);
        w.write_u32(l.key_dim);
        w.write_u32(l.value_dim);
        w.write_u8(l.dtype.wire_tag());
        w.write_bytes(&l.state_bytes, MAX_HZHS_TENSOR_BYTES)?;
    }
    Ok(())
}

fn read_gdn_plane(r: &mut WireReader<'_>) -> Result<GdnRecurrentPlane, HybridStateError> {
    let count = r.read_layer_count()?;
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_index = r.read_u32()?;
        let num_heads = r.read_u32()?;
        let key_dim = r.read_u32()?;
        let value_dim = r.read_u32()?;
        let dtype = StateDType::from_wire_tag(r.read_u8()?)?;
        let state_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        layers.push(GdnRecurrentLayerState {
            layer_index,
            num_heads,
            key_dim,
            value_dim,
            dtype,
            state_bytes,
        });
    }
    Ok(GdnRecurrentPlane { layers })
}

fn write_qsa_plane(
    w: &mut WireWriter,
    plane: &QsaSparseHistoryPlane,
) -> Result<(), HybridStateError> {
    if plane.layers.len() > MAX_HZHS_LAYERS {
        return Err(HybridStateError::WireFormat(
            "QSA layer count exceeds MAX_HZHS_LAYERS".to_string(),
        ));
    }
    w.write_u32(u32::try_from(plane.layers.len()).unwrap_or(u32::MAX));
    for l in &plane.layers {
        w.write_u32(l.layer_index);
        w.write_u32(l.window_size);
        w.write_u32(l.key_budget);
        w.write_u32(l.index_dim);
        w.write_u32_vec(&l.selected_positions)?;
        w.write_bytes(&l.importance_scores_bytes, MAX_HZHS_TENSOR_BYTES)?;
        w.write_u8(l.key_summary_dtype.wire_tag());
        w.write_bytes(&l.key_summary_bytes, MAX_HZHS_TENSOR_BYTES)?;
    }
    Ok(())
}

fn read_qsa_plane(r: &mut WireReader<'_>) -> Result<QsaSparseHistoryPlane, HybridStateError> {
    let count = r.read_layer_count()?;
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_index = r.read_u32()?;
        let window_size = r.read_u32()?;
        let key_budget = r.read_u32()?;
        let index_dim = r.read_u32()?;
        let selected_positions = r.read_u32_vec()?;
        let importance_scores_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        let key_summary_dtype = StateDType::from_wire_tag(r.read_u8()?)?;
        let key_summary_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        layers.push(QsaSparseLayerState {
            layer_index,
            window_size,
            key_budget,
            index_dim,
            selected_positions,
            importance_scores_bytes,
            key_summary_dtype,
            key_summary_bytes,
        });
    }
    Ok(QsaSparseHistoryPlane { layers })
}

fn write_conv1d_plane(
    w: &mut WireWriter,
    plane: &Conv1dStatePlane,
) -> Result<(), HybridStateError> {
    if plane.layers.len() > MAX_HZHS_LAYERS {
        return Err(HybridStateError::WireFormat(
            "Conv1D layer count exceeds MAX_HZHS_LAYERS".to_string(),
        ));
    }
    w.write_u32(u32::try_from(plane.layers.len()).unwrap_or(u32::MAX));
    for l in &plane.layers {
        w.write_u32(l.layer_index);
        w.write_u32(l.channels);
        w.write_u32(l.kernel_size);
        w.write_u32(l.ring_cursor);
        w.write_u8(l.dtype.wire_tag());
        w.write_bytes(&l.tail_bytes, MAX_HZHS_TENSOR_BYTES)?;
    }
    Ok(())
}

fn read_conv1d_plane(r: &mut WireReader<'_>) -> Result<Conv1dStatePlane, HybridStateError> {
    let count = r.read_layer_count()?;
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_index = r.read_u32()?;
        let channels = r.read_u32()?;
        let kernel_size = r.read_u32()?;
        let ring_cursor = r.read_u32()?;
        let dtype = StateDType::from_wire_tag(r.read_u8()?)?;
        let tail_bytes = r.read_bytes(MAX_HZHS_TENSOR_BYTES)?;
        layers.push(Conv1dLayerState {
            layer_index,
            channels,
            kernel_size,
            ring_cursor,
            dtype,
            tail_bytes,
        });
    }
    Ok(Conv1dStatePlane { layers })
}

fn write_ple_binding(w: &mut WireWriter, ple: &PleOverlayBinding) -> Result<(), HybridStateError> {
    w.write_str(&ple.ple_table_sha256)?;
    w.write_opt_str(ple.overlay_content_sha256.as_deref())?;
    w.write_u32(ple.overlay_rev);
    let mut ns = ple.authorized_namespaces.clone();
    canonicalize_string_vec(&mut ns);
    w.write_str_vec(&ns)?;
    let mut banks = ple.mounted_bank_ids.clone();
    canonicalize_string_vec(&mut banks);
    w.write_str_vec(&banks)?;
    Ok(())
}

fn read_ple_binding(r: &mut WireReader<'_>) -> Result<PleOverlayBinding, HybridStateError> {
    let ple_table_sha256 = r.read_str()?;
    let overlay_content_sha256 = r.read_opt_str()?;
    let overlay_rev = r.read_u32()?;
    let authorized_namespaces = r.read_str_vec()?;
    let mounted_bank_ids = r.read_str_vec()?;
    Ok(PleOverlayBinding::new(
        ple_table_sha256,
        overlay_content_sha256,
        overlay_rev,
        authorized_namespaces,
        mounted_bank_ids,
    ))
}

fn write_adapter_binding(
    w: &mut WireWriter,
    adapter: &AdapterStateBinding,
) -> Result<(), HybridStateError> {
    w.write_opt_str(adapter.switch_linear_sku.as_deref())?;
    w.write_opt_str(adapter.delta_bundle_ref.as_deref())?;
    w.write_str(&adapter.parent_base_sha256)?;
    match adapter.adapter_rank {
        None => w.write_u8(0),
        Some(rank) => {
            w.write_u8(1);
            w.write_u32(rank);
        }
    }
    Ok(())
}

fn read_adapter_binding(r: &mut WireReader<'_>) -> Result<AdapterStateBinding, HybridStateError> {
    let switch_linear_sku = r.read_opt_str()?;
    let delta_bundle_ref = r.read_opt_str()?;
    let parent_base_sha256 = r.read_str()?;
    let adapter_rank = match r.read_u8()? {
        0 => None,
        1 => Some(r.read_u32()?),
        other => {
            return Err(HybridStateError::WireFormat(format!(
                "invalid adapter_rank option tag {other}"
            )));
        }
    };
    Ok(AdapterStateBinding {
        switch_linear_sku,
        delta_bundle_ref,
        parent_base_sha256,
        adapter_rank,
    })
}

fn write_speculative_plane(
    w: &mut WireWriter,
    spec: &SpeculativeStatePlane,
) -> Result<(), HybridStateError> {
    w.write_u64(spec.accepted_token_cursor);
    w.write_str(&spec.draft_checkpoint_id)?;
    w.write_u64(spec.rollback_epoch);
    w.write_u32_vec(&spec.pending_draft_tokens)?;
    w.write_str(&spec.verified_prefix_sha256)?;
    Ok(())
}

fn read_speculative_plane(
    r: &mut WireReader<'_>,
) -> Result<SpeculativeStatePlane, HybridStateError> {
    let accepted_token_cursor = r.read_u64()?;
    let draft_checkpoint_id = r.read_str()?;
    let rollback_epoch = r.read_u64()?;
    let pending_draft_tokens = r.read_u32_vec()?;
    let verified_prefix_sha256 = r.read_str()?;
    Ok(SpeculativeStatePlane {
        accepted_token_cursor,
        draft_checkpoint_id,
        rollback_epoch,
        pending_draft_tokens,
        verified_prefix_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_sha(fill: char) -> String {
        std::iter::repeat(fill).take(64).collect()
    }

    fn sample_snapshot(org_id: &str, project_id: Option<&str>, epoch: u64) -> HybridStateSnapshot {
        let model_sha = hex_sha('a');
        let tokenizer_sha = hex_sha('b');
        let ple_table_sha = hex_sha('c');
        let overlay_sha = hex_sha('d');
        let delta_bundle_sha = hex_sha('e');
        let tokens: Vec<u32> = vec![101, 202, 303, 404];
        let prefix_sha = hash_token_ids(&tokens);

        let namespaces = vec!["ns.finance".to_string(), "ns.core".to_string()];
        let scope = TenantScope::new(org_id, project_id.map(str::to_owned), namespaces.clone());

        let ple_overlay = PleOverlayBinding::new(
            ple_table_sha,
            Some(overlay_sha),
            7,
            namespaces,
            vec!["bank-alpha".to_string(), "bank-beta".to_string()],
        );

        let adapter_state = AdapterStateBinding {
            switch_linear_sku: Some("zen7-coder".to_string()),
            delta_bundle_ref: Some(format!("delta_bundle:{delta_bundle_sha}")),
            parent_base_sha256: model_sha.clone(),
            adapter_rank: Some(32),
        };

        let key = HybridStateContractKey {
            model_sha256: model_sha,
            tokenizer_sha256: tokenizer_sha,
            weight_revision: "zen7-35b-a3b-r1".to_string(),
            authorized_tenant_scope: scope,
            prefix_tokens_sha256: prefix_sha.clone(),
            position_range: PositionRange { start: 0, end: 4 },
            state_format_version: HZHS_FORMAT_VERSION,
            gdn_dtype: StateDType::F32,
            kv_dtype: StateDType::BF16,
            ple_digest: ple_overlay.binding_digest(),
            adapter_digest: adapter_state.binding_digest(),
            loop_pass_count: 2,
        };

        // 2 heads * 4 seq_len * 4 head_dim * 2 bytes (BF16) = 64 bytes
        let attention_kv = AttentionKvPlane {
            layers: vec![AttentionKvLayerState {
                layer_index: 3,
                num_kv_heads: 2,
                head_dim: 4,
                seq_len: 4,
                dtype: StateDType::BF16,
                layout: KvLayout::Bhsd,
                k_bytes: vec![0x12u8; 64],
                v_bytes: vec![0x34u8; 64],
                paged_block_ids: vec![0, 1],
            }],
        };

        // 2 heads * 2 key_dim * 2 value_dim = 8 f32 elements
        let gdn_values = vec![0.25f32, -0.5, 1.0, 2.5, -1.25, 0.75, 0.125, 3.0];
        let gdn_recurrent = GdnRecurrentPlane {
            layers: vec![
                GdnRecurrentLayerState::from_f32_slice(0, 2, 2, 2, &gdn_values).expect("f32 gdn"),
            ],
        };

        let mut scores_bytes = Vec::new();
        for score in [0.95f32, 0.80f32] {
            scores_bytes.extend_from_slice(&score.to_le_bytes());
        }
        // 2 selected positions * 4 index_dim * 2 bytes (BF16) = 16 bytes
        let qsa_sparse_history = QsaSparseHistoryPlane {
            layers: vec![QsaSparseLayerState {
                layer_index: 7,
                window_size: 128,
                key_budget: 32,
                index_dim: 4,
                selected_positions: vec![0, 3],
                importance_scores_bytes: scores_bytes,
                key_summary_dtype: StateDType::BF16,
                key_summary_bytes: vec![0x5Au8; 16],
            }],
        };

        // 4 channels * 4 kernel_size = 16 f32 elements
        let conv_vals: Vec<f32> = (0..16)
            .map(|i| f32::from(u8::try_from(i).unwrap()) * 0.1)
            .collect();
        let conv1d_state = Conv1dStatePlane {
            layers: vec![
                Conv1dLayerState::from_f32_slice(0, 4, 4, 3, &conv_vals).expect("f32 conv1d")
            ],
        };

        let speculative = SpeculativeStatePlane {
            accepted_token_cursor: 4,
            draft_checkpoint_id: "req-zen7-ckpt-001".to_string(),
            rollback_epoch: epoch,
            pending_draft_tokens: Vec::new(),
            verified_prefix_sha256: prefix_sha,
        };

        HybridStateSnapshot {
            key,
            attention_kv,
            gdn_recurrent,
            qsa_sparse_history,
            conv1d_state,
            ple_overlay,
            adapter_state,
            speculative,
        }
    }

    fn decode_node_caps(snap: &HybridStateSnapshot, backend: ComputeBackend) -> NodeCapabilities {
        NodeCapabilities {
            node_id: format!("decode-{backend:?}").to_lowercase(),
            backend,
            avail_memory_bytes: 128 * 1024 * 1024 * 1024,
            supported_kv_dtypes: vec![StateDType::BF16, StateDType::F32, StateDType::Fp8E4M3],
            supports_f32_gdn: true,
            loaded_model_sha256: snap.key.model_sha256.clone(),
            loaded_tokenizer_sha256: snap.key.tokenizer_sha256.clone(),
            loaded_weight_revision: snap.key.weight_revision.clone(),
            loaded_ple_table_sha256: snap.ple_overlay.ple_table_sha256.clone(),
            loaded_adapter_skus: vec!["zen7-coder".to_string()],
            loaded_delta_bundles: snap
                .adapter_state
                .delta_bundle_ref
                .iter()
                .cloned()
                .collect(),
            max_loop_pass_count: 4,
            is_airgapped: true,
        }
    }

    #[test]
    fn full_seven_plane_hzhs_round_trip_and_determinism() {
        let snap = sample_snapshot("org-acme", Some("proj-alpha"), 1);
        let bytes1 = snap.to_bytes().expect("serialize 1");
        let bytes2 = snap.to_bytes().expect("serialize 2");

        // Wire format must be 100% deterministic byte-for-byte.
        assert_eq!(bytes1, bytes2);
        assert_eq!(&bytes1[0..4], HZHS_MAGIC);

        let decoded = HybridStateSnapshot::from_bytes(&bytes1).expect("deserialize");
        assert_eq!(decoded, snap);
        assert_eq!(
            decoded.gdn_recurrent.layers[0].to_f32_vec().unwrap(),
            vec![0.25f32, -0.5, 1.0, 2.5, -1.25, 0.75, 0.125, 3.0]
        );
    }

    #[test]
    fn single_bit_flip_anywhere_in_wire_rejected_fail_closed() {
        let snap = sample_snapshot("org-acme", Some("proj-alpha"), 1);
        let original = snap.to_bytes().expect("serialize");

        // Flip a bit in the payload -> SHA-256 mismatch.
        let mut corrupted_payload = original.clone();
        let mid = HZHS_HEADER_BYTES + (original.len() - HZHS_HEADER_BYTES) / 2;
        corrupted_payload[mid] ^= 0x01;
        let err = HybridStateSnapshot::from_bytes(&corrupted_payload).unwrap_err();
        assert!(matches!(err, HybridStateError::IntegrityChecksumMismatch));

        // Flip a bit in the magic header -> WireFormat error.
        let mut corrupted_magic = original.clone();
        corrupted_magic[0] ^= 0x80;
        assert!(matches!(
            HybridStateSnapshot::from_bytes(&corrupted_magic),
            Err(HybridStateError::WireFormat(_))
        ));

        // Flip a bit in the checksum itself -> IntegrityChecksumMismatch.
        let mut corrupted_digest = original.clone();
        corrupted_digest[20] ^= 0x04;
        assert!(matches!(
            HybridStateSnapshot::from_bytes(&corrupted_digest),
            Err(HybridStateError::IntegrityChecksumMismatch)
        ));

        // Anti-OOM payload limit check BEFORE allocation.
        let err_oom = HybridStateSnapshot::from_bytes_with_limit(&original, 16).unwrap_err();
        assert!(matches!(
            err_oom,
            HybridStateError::PayloadExceedsLimit { .. }
        ));
    }

    #[test]
    fn gdn_recurrent_plane_strictly_enforces_f32_floor_fail_closed() {
        for bad_dtype in [
            StateDType::BF16,
            StateDType::F16,
            StateDType::Fp8E4M3,
            StateDType::Int8,
            StateDType::Int4,
        ] {
            let mut snap = sample_snapshot("org-acme", Some("proj-alpha"), 1);
            snap.key.gdn_dtype = bad_dtype;
            assert!(
                matches!(
                    snap.validate(),
                    Err(HybridStateError::Incompatible(
                        StateIncompatibilityReason::SubF32GdnPrecision { found }
                    )) if found == bad_dtype
                ),
                "contract key MUST reject sub-F32 GDN dtype {bad_dtype:?}"
            );

            // Even if contract key claims F32, a plane layer carrying sub-F32 MUST fail closed.
            let mut snap2 = sample_snapshot("org-acme", Some("proj-alpha"), 1);
            snap2.gdn_recurrent.layers[0].dtype = bad_dtype;
            assert!(
                matches!(
                    snap2.validate(),
                    Err(HybridStateError::SubF32GdnRecurrentState {
                        layer_index: Some(0),
                        dtype
                    }) if dtype == bad_dtype
                ),
                "GDN plane MUST reject sub-F32 layer dtype {bad_dtype:?}"
            );
        }
    }

    #[test]
    fn fail_closed_zero_unauthorized_cross_tenant_project_adapter_revision_overlay_reuse() {
        let snap = sample_snapshot("org-acme", Some("proj-alpha"), 1);
        let ok_scope = snap.key.authorized_tenant_scope.clone();

        // Identical contract + authorized scope succeeds (even if namespaces supplied unsorted!).
        let mut unsorted_scope = TenantScope {
            org_id: "org-acme".to_string(),
            project_id: Some("proj-alpha".to_string()),
            memory_namespaces: vec!["ns.finance".to_string(), "ns.core".to_string()],
        };
        assert!(snap.key.can_share_with(&snap.key, &unsorted_scope).is_ok());

        // 1. Cross-tenant reuse -> REJECTED.
        unsorted_scope.org_id = "org-rival".to_string();
        assert!(matches!(
            snap.key.can_share_with(&snap.key, &unsorted_scope),
            Err(StateIncompatibilityReason::TenantMismatch { .. })
        ));

        // 2. Cross-project reuse within same org -> REJECTED.
        let other_proj_scope = TenantScope::new(
            "org-acme",
            Some("proj-beta".to_string()),
            vec!["ns.core".to_string(), "ns.finance".to_string()],
        );
        assert!(matches!(
            snap.key.can_share_with(&snap.key, &other_proj_scope),
            Err(StateIncompatibilityReason::ProjectMismatch { .. })
        ));

        // 3. Missing authorized memory namespace -> REJECTED.
        let partial_ns_scope = TenantScope::new(
            "org-acme",
            Some("proj-alpha".to_string()),
            vec!["ns.core".to_string()],
        );
        assert!(matches!(
            snap.key.can_share_with(&snap.key, &partial_ns_scope),
            Err(StateIncompatibilityReason::UnauthorizedMemoryNamespace { .. })
        ));

        // 4. Cross-adapter mismatch -> REJECTED.
        let mut other_adapter = snap.key.clone();
        other_adapter.adapter_digest = hex_sha('9');
        assert!(matches!(
            snap.key.can_share_with(&other_adapter, &ok_scope),
            Err(StateIncompatibilityReason::AdapterDigestMismatch { .. })
        ));

        // 5. Cross-revision mismatch -> REJECTED.
        let mut other_rev = snap.key.clone();
        other_rev.weight_revision = "zen7-35b-a3b-r2".to_string();
        assert!(matches!(
            snap.key.can_share_with(&other_rev, &ok_scope),
            Err(StateIncompatibilityReason::WeightRevisionMismatch { .. })
        ));

        // 6. Cross-memory-overlay mismatch -> REJECTED.
        let mut other_overlay = snap.key.clone();
        other_overlay.ple_digest = hex_sha('8');
        assert!(matches!(
            snap.key.can_share_with(&other_overlay, &ok_scope),
            Err(StateIncompatibilityReason::PleOverlayDigestMismatch { .. })
        ));

        // 7. Model, tokenizer, prefix, position, loop_pass_count mismatches -> ALL REJECTED.
        let mut other_model = snap.key.clone();
        other_model.model_sha256 = hex_sha('1');
        assert!(matches!(
            snap.key.can_share_with(&other_model, &ok_scope),
            Err(StateIncompatibilityReason::ModelMismatch { .. })
        ));

        let mut other_tok = snap.key.clone();
        other_tok.tokenizer_sha256 = hex_sha('2');
        assert!(matches!(
            snap.key.can_share_with(&other_tok, &ok_scope),
            Err(StateIncompatibilityReason::TokenizerMismatch { .. })
        ));

        let mut other_prefix = snap.key.clone();
        other_prefix.prefix_tokens_sha256 = hash_token_ids(&[101, 202, 303, 999]);
        assert!(matches!(
            snap.key.can_share_with(&other_prefix, &ok_scope),
            Err(StateIncompatibilityReason::PrefixTokensMismatch { .. })
        ));

        let mut other_pos = snap.key.clone();
        other_pos.position_range = PositionRange { start: 0, end: 5 };
        assert!(matches!(
            snap.key.can_share_with(&other_pos, &ok_scope),
            Err(StateIncompatibilityReason::PositionRangeMismatch { .. })
        ));

        let mut other_loop = snap.key.clone();
        other_loop.loop_pass_count = 3;
        assert!(matches!(
            snap.key.can_share_with(&other_loop, &ok_scope),
            Err(StateIncompatibilityReason::LoopPassCountMismatch { .. })
        ));
    }

    #[test]
    fn prefill_dgx_to_decode_metal_migration_and_speculative_commit_rollback() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut store = DistributedHybridStateStore::with_directory(tmp.path()).expect("store");

        // 1. Node A (DGX CUDA/NVFP4) prefills tokens [0..4] at epoch 1 and stores snapshot.
        let baseline = sample_snapshot("org-acme", Some("proj-alpha"), 1);
        let baseline_digest = store.put_snapshot(baseline.clone()).expect("put baseline");

        // 2. Node B (RA Apple Metal) migrates and verifies exact contract compatibility.
        let metal_caps = decode_node_caps(&baseline, ComputeBackend::Metal);
        let receipt = store
            .migrate_and_verify(
                &baseline.key,
                &metal_caps,
                &baseline.key.authorized_tenant_scope,
            )
            .expect("migrate to Metal");
        assert_eq!(receipt.contract_digest, baseline_digest);
        assert_eq!(receipt.target_backend, ComputeBackend::Metal);
        assert_eq!(receipt.verified_epoch, 1);
        assert_eq!(receipt.snapshot, baseline);

        // 3. Target node lacking F32 GDN support or adapter SKU is rejected fail-closed.
        let mut bad_caps = metal_caps.clone();
        bad_caps.supports_f32_gdn = false;
        assert!(matches!(
            store.migrate_and_verify(
                &baseline.key,
                &bad_caps,
                &baseline.key.authorized_tenant_scope
            ),
            Err(HybridStateError::TargetNodeIncompatible { .. })
        ));

        // 4. Node B stages speculative draft at epoch 2 with 2 pending tokens -> then ROLLBACK.
        let mut draft_epoch2 = baseline.clone();
        draft_epoch2.speculative.rollback_epoch = 2;
        draft_epoch2.speculative.pending_draft_tokens = vec![505, 606];
        draft_epoch2.key.position_range = PositionRange { start: 0, end: 6 };
        draft_epoch2.key.prefix_tokens_sha256 = hash_token_ids(&[101, 202, 303, 404, 505, 606]);
        // Mutate GDN state for speculative branch.
        draft_epoch2.gdn_recurrent.layers[0] = GdnRecurrentLayerState::from_f32_slice(
            0,
            2,
            2,
            2,
            &[9.0f32, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
        )
        .unwrap();

        store
            .stage_speculative(draft_epoch2.clone())
            .expect("stage epoch 2");
        let rolled_back = store.rollback(2).expect("rollback epoch 2");
        assert_eq!(rolled_back.len(), 1);
        assert_eq!(rolled_back[0], baseline);
        assert_eq!(
            store
                .active_committed_for_checkpoint("req-zen7-ckpt-001")
                .unwrap()
                .speculative
                .rollback_epoch,
            1
        );

        // 5. Node B stages speculative draft at epoch 3 -> COMMIT succeeds and persists to disk.
        let mut draft_epoch3 = draft_epoch2;
        draft_epoch3.speculative.rollback_epoch = 3;
        draft_epoch3.speculative.pending_draft_tokens = vec![707, 808];
        draft_epoch3.key.prefix_tokens_sha256 = hash_token_ids(&[101, 202, 303, 404, 707, 808]);
        store
            .stage_speculative(draft_epoch3.clone())
            .expect("stage epoch 3");

        let committed = store.commit(3).expect("commit epoch 3");
        assert_eq!(committed.len(), 1);
        let active = store
            .active_committed_for_checkpoint("req-zen7-ckpt-001")
            .unwrap();
        assert_eq!(active.speculative.rollback_epoch, 3);
        assert_eq!(active.speculative.accepted_token_cursor, 6);
        assert!(active.speculative.pending_draft_tokens.is_empty());

        // 6. Fresh air-gapped store opened on same directory loads & verifies committed epoch 3 from disk!
        let mut cold_node_store =
            DistributedHybridStateStore::with_directory(tmp.path()).expect("cold store");
        let rocm_caps = decode_node_caps(active, ComputeBackend::Rocm);
        let disk_receipt = cold_node_store
            .migrate_and_verify(&active.key, &rocm_caps, &active.key.authorized_tenant_scope)
            .expect("cold reload from disk");
        assert_eq!(disk_receipt.verified_epoch, 3);
        assert_eq!(disk_receipt.snapshot, *active);
    }

    #[test]
    fn adapter_binding_rejects_mismatched_base_or_bad_delta_bundle_prefix() {
        let mut bad_prefix = sample_snapshot("org-acme", None, 1);
        bad_prefix.adapter_state.delta_bundle_ref = Some(hex_sha('e'));
        bad_prefix.key.adapter_digest = bad_prefix.adapter_state.binding_digest();
        assert!(matches!(
            bad_prefix.validate(),
            Err(HybridStateError::Validation(_))
        ));

        let mut bad_base = sample_snapshot("org-acme", None, 1);
        bad_base.adapter_state.parent_base_sha256 = hex_sha('f');
        bad_base.key.adapter_digest = bad_base.adapter_state.binding_digest();
        assert!(matches!(
            bad_base.validate(),
            Err(HybridStateError::Validation(_))
        ));
    }
}
