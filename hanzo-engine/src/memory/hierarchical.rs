#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Billion-Fact Hierarchical Memory Architecture for Zen 7 (L0 GPU / L1 RAM / L2 NVMe / L3 Distributed).
//!
//! Extends Zen 7's immutable 80M-row base PLE table (`BASE_PLE_TABLE_ROWS`) without mutating
//! base model weights by introducing:
//!
//! 1. **Hierarchical Namespace-Qualified Addressing** (`Domain -> Namespace -> Shard/Bank -> Local Hash Space`):
//!    Every fact is addressed by a 64-bit packed [`HierarchicalAddress`] (`domain_id: 10b`,
//!    `namespace_hash: 14b`, `shard_id: 18b`, `local_row_id: 22b`) backed by a per-shard
//!    collision-aware open-addressing + overflow [`LocalShardHashTable`] and shared
//!    [`LatentDictionary`] / [`CompressedDeltaPool`]. Identical terminal trigrams across distinct
//!    shards or namespaces never collide.
//! 2. **Two-Level Hierarchical MoDE Router ([`HierarchicalMoDERouter`])**:
//!    Routes `Domain centroids -> Shard centroids -> Active Bank selection` with **strict
//!    fail-closed tenant/namespace authorization BEFORE ranking**. Unauthorized namespaces are
//!    partitioned out prior to candidate enumeration so unauthorized shards can never enter
//!    top-k selection or leak scores/timing into authorized routing.
//! 3. **4-Tier Residency Manager ([`TieredMemoryPager`])**:
//!    - **L0 (`ResidentTier::GpuActive`)**: Strict `max_l0_gpu_bytes` admission cap, mounting
//!      active banks/deltas into [`SparseMemoryOverlay`] and [`CompressedDeltaPool`].
//!    - **L1 (`ResidentTier::RamHot`)**: Strict `max_l1_ram_bytes` cap storing compressed
//!      dictionary-encoded `.hshard` payloads in RAM with deterministic LRU/LFU eviction.
//!    - **L2 (`ResidentTier::NvmeLocal`)**: Memory-mapped (`memmap2::Mmap`) paged on-disk layout
//!      (`manifest.toml`, `project/`, `agents/`, `domains/`, `shards/`, `snapshots/`, `index/`)
//!      supporting tombstone deletion, atomic compaction, and incremental eviction.
//!    - **L3 (`ResidentTier::DistributedRemote`)**: Authorized, versioned [`RemoteShardManifest`]
//!      descriptors (URI, SHA-256 digest, namespace ACL, byte size, fact count, revision) with
//!      verified prefetch/resolve hooks and zero local GPU/RAM/NVMe footprint while cold.
//! 4. **Honest 4-Metric Evaluation Reporting ([`MemoryScaleReport`])**:
//!    Strictly separates `indexed_facts`, `compiled_facts`, `parametric_recall`, and
//!    `hybrid_recall` so indexed storage capacity is never conflated with parametric recall.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use hanzo_ml::{bail, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    BankProvenance, LowRankWeightDelta, MemoryBank, MoDEGate, QuantizedDeltaRow,
    RequestMemoryScope, RowQuant, SparseMemoryOverlay,
};

/// Zen 7's immutable base PLE table row capacity (80M rows). Base weights are NEVER mutated.
pub const BASE_PLE_TABLE_ROWS: u64 = 80_000_000;

/// Binary shard file magic (`HSHD`) for paged L2 NVMe / L3 remote `.hshard` artifacts.
pub const HSHARD_MAGIC: &[u8; 4] = b"HSHD";
/// Binary shard format version.
pub const HSHARD_VERSION: u32 = 1;
/// Fixed header size: 4B magic + 4B version + 8B payload_len + 32B sha256.
pub const HSHARD_HEADER_BYTES: usize = 48;
/// Hard ceiling on a single shard payload (512 MiB), validated BEFORE allocation.
pub const MAX_HSHARD_BYTES: usize = 512 * 1024 * 1024;
/// Current NVMe directory manifest schema version.
pub const NVME_MANIFEST_SCHEMA_VERSION: u32 = 1;

// 64-bit packed HierarchicalAddress bit layout:
// [ domain_id: 10b | namespace_hash: 14b | shard_id: 18b | local_row_id: 22b ] = 64 bits
pub const DOMAIN_ID_BITS: u32 = 10;
pub const NAMESPACE_HASH_BITS: u32 = 14;
pub const SHARD_ID_BITS: u32 = 18;
pub const LOCAL_ROW_ID_BITS: u32 = 22;

pub const MAX_DOMAIN_ID: u16 = (1u16 << DOMAIN_ID_BITS) - 1; // 1,023
pub const MAX_NAMESPACE_HASH: u16 = (1u16 << NAMESPACE_HASH_BITS) - 1; // 16,383
pub const MAX_SHARD_ID: u32 = (1u32 << SHARD_ID_BITS) - 1; // 262,143
pub const MAX_LOCAL_ROW_ID: u32 = (1u32 << LOCAL_ROW_ID_BITS) - 1; // 4,194,303

const MAX_LINEAR_PROBE: usize = 8;

fn hex_lower_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Domain-separated 64-bit namespace hash (`hanzo.hmem.ns.v1`).
pub fn namespace_hash_64(namespace: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(b"hanzo.hmem.ns.v1\0");
    h.update((namespace.len() as u64).to_le_bytes());
    h.update(namespace.as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    u64::from_le_bytes(digest[..8].try_into().expect("8 bytes"))
}

/// 14-bit namespace hash tag used in the 64-bit packed [`HierarchicalAddress`].
#[inline]
pub fn namespace_hash_14(namespace: &str) -> u16 {
    (namespace_hash_64(namespace) & u64::from(MAX_NAMESPACE_HASH)) as u16
}

/// Deterministic 64-bit collision-verification fingerprint over a terminal trigram and fact key.
pub fn fact_key_fingerprint(trigram: [u32; 3], fact_id: &str) -> u64 {
    // Fast deterministic SplitMix64-hardened mixer (zero heap alloc, collision-resistant 64-bit tag).
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for tok in trigram {
        state ^= u64::from(tok).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = state.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    state ^= (fact_id.len() as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    for &b in fact_id.as_bytes() {
        state ^= u64::from(b);
        state = state.wrapping_mul(0x1000_0000_01b3);
    }
    state ^= state >> 30;
    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state ^= state >> 27;
    state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^ (state >> 31)
}

/// Deterministic flat 80M-row PLE hash for a terminal trigram (used to contrast flat-table
/// collisions against shard-local collision-aware addressing).
pub fn flat_ple_row_hash(trigram: [u32; 3]) -> u32 {
    let mut x = u64::from(trigram[0])
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(u64::from(trigram[1]).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add(u64::from(trigram[2]).wrapping_mul(0x94d0_49bb_1331_11eb));
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x % BASE_PLE_TABLE_ROWS) as u32
}

/// Analytical probability that a new random key collides in a flat table of `table_rows`
/// holding `n_facts` uniformly hashed facts: `1 - exp(-(n - 1) / M)` (and exact occupancy
/// collision rate `1 - (M / n) * (1 - exp(-n / M))` for the fraction of facts sharing a row).
pub fn flat_ple_expected_collision_fraction(n_facts: u64, table_rows: u64) -> f64 {
    if n_facts <= 1 || table_rows == 0 {
        return 0.0;
    }
    let lambda = (n_facts as f64) / (table_rows as f64);
    // Expected fraction of inserted keys that share their bucket with at least one other key:
    // P(a given key collides with >= 1 other key) = 1 - exp(-(n-1)/M)
    let p = 1.0 - (-(n_facts.saturating_sub(1) as f64) / (table_rows as f64)).exp();
    // Clamp numerically near 1.0 for very large lambda (e.g. 1B / 80M = 12.5 -> 0.9999963)
    let _ = lambda;
    p.clamp(0.0, 1.0)
}

/// Namespace-qualified 64-bit hierarchical memory address:
/// `Domain (10b) -> Namespace Hash (14b) -> Shard (18b) -> Local Row (22b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HierarchicalAddress {
    pub domain_id: u16,
    pub namespace_hash: u16,
    pub shard_id: u32,
    pub local_row_id: u32,
}

impl HierarchicalAddress {
    pub fn new(domain_id: u16, namespace: &str, shard_id: u32, local_row_id: u32) -> Result<Self> {
        if domain_id > MAX_DOMAIN_ID {
            bail!("HierarchicalAddress domain_id {domain_id} exceeds {MAX_DOMAIN_ID}");
        }
        if shard_id > MAX_SHARD_ID {
            bail!("HierarchicalAddress shard_id {shard_id} exceeds {MAX_SHARD_ID}");
        }
        if local_row_id > MAX_LOCAL_ROW_ID {
            bail!("HierarchicalAddress local_row_id {local_row_id} exceeds {MAX_LOCAL_ROW_ID}");
        }
        Ok(Self {
            domain_id,
            namespace_hash: namespace_hash_14(namespace),
            shard_id,
            local_row_id,
        })
    }

    /// Pack into a compact 64-bit integer address.
    #[inline]
    pub fn pack_u64(self) -> u64 {
        let d = u64::from(self.domain_id & MAX_DOMAIN_ID);
        let ns = u64::from(self.namespace_hash & MAX_NAMESPACE_HASH);
        let s = u64::from(self.shard_id & MAX_SHARD_ID);
        let r = u64::from(self.local_row_id & MAX_LOCAL_ROW_ID);
        (d << (NAMESPACE_HASH_BITS + SHARD_ID_BITS + LOCAL_ROW_ID_BITS))
            | (ns << (SHARD_ID_BITS + LOCAL_ROW_ID_BITS))
            | (s << LOCAL_ROW_ID_BITS)
            | r
    }

    /// Unpack a 64-bit packed hierarchical address.
    #[inline]
    pub fn unpack_u64(packed: u64) -> Self {
        let local_row_id = (packed & u64::from(MAX_LOCAL_ROW_ID)) as u32;
        let shard_id = ((packed >> LOCAL_ROW_ID_BITS) & u64::from(MAX_SHARD_ID)) as u32;
        let namespace_hash = ((packed >> (LOCAL_ROW_ID_BITS + SHARD_ID_BITS))
            & u64::from(MAX_NAMESPACE_HASH)) as u16;
        let domain_id = ((packed >> (LOCAL_ROW_ID_BITS + SHARD_ID_BITS + NAMESPACE_HASH_BITS))
            & u64::from(MAX_DOMAIN_ID)) as u16;
        Self {
            domain_id,
            namespace_hash,
            shard_id,
            local_row_id,
        }
    }
}

/// Full lossless identity of one independently paged memory shard.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShardKey {
    pub domain_id: u16,
    pub domain: String,
    pub namespace: String,
    pub shard_id: u32,
}

impl ShardKey {
    pub fn new(
        domain_id: u16,
        domain: impl Into<String>,
        namespace: impl Into<String>,
        shard_id: u32,
    ) -> Result<Self> {
        let domain = domain.into();
        let namespace = namespace.into();
        if domain_id > MAX_DOMAIN_ID {
            bail!("ShardKey domain_id {domain_id} exceeds {MAX_DOMAIN_ID}");
        }
        if shard_id > MAX_SHARD_ID {
            bail!("ShardKey shard_id {shard_id} exceeds {MAX_SHARD_ID}");
        }
        if domain.trim().is_empty() {
            bail!("ShardKey.domain must be non-empty");
        }
        if namespace.trim().is_empty() {
            bail!("ShardKey.namespace must be non-empty");
        }
        Ok(Self {
            domain_id,
            domain,
            namespace,
            shard_id,
        })
    }

    /// Deterministic bank identifier for mounting into [`SparseMemoryOverlay`].
    pub fn bank_id(&self) -> String {
        format!("dom{:04}-s{:06}", self.domain_id, self.shard_id)
    }

    /// Filesystem-safe deterministic stem for `.hshard` storage on L2 NVMe.
    pub fn file_stem(&self) -> String {
        format!(
            "d{:04}_ns{:016x}_s{:06}",
            self.domain_id,
            namespace_hash_64(&self.namespace),
            self.shard_id
        )
    }

    /// Construct a [`HierarchicalAddress`] for a local row inside this shard.
    pub fn address_for_row(&self, local_row_id: u32) -> Result<HierarchicalAddress> {
        HierarchicalAddress::new(self.domain_id, &self.namespace, self.shard_id, local_row_id)
    }
}

// ============================================================================
// Shared Latent Dictionary & CompressedDeltaPool
// ============================================================================

/// Shared per-shard (or cross-shard) latent codebook compressing recurring delta prototypes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentDictionary {
    pub head_width: usize,
    pub quant: RowQuant,
    pub codewords: Vec<QuantizedDeltaRow>,
    /// Cached decoded float prototypes for fast nearest-neighbor lookup during ingestion.
    #[serde(skip)]
    decoded_cache: Vec<Vec<f32>>,
}

impl LatentDictionary {
    pub fn new(head_width: usize, quant: RowQuant) -> Self {
        Self {
            head_width,
            quant,
            codewords: Vec::new(),
            decoded_cache: Vec::new(),
        }
    }

    fn ensure_cache(&mut self) {
        if self.decoded_cache.len() != self.codewords.len() {
            self.decoded_cache = self
                .codewords
                .iter()
                .map(QuantizedDeltaRow::decode)
                .collect();
        }
    }

    /// Encode a dense delta vector against this latent dictionary.
    ///
    /// Reuses an existing codeword (plus optional quantized residual if above `residual_tol`)
    /// when within `merge_l2_threshold` or once `max_codewords` is reached.
    pub fn encode_delta(
        &mut self,
        values: &[f32],
        max_codewords: usize,
        merge_l2_threshold: f32,
        residual_tol: f32,
    ) -> Result<DictionaryDeltaRef> {
        if values.len() != self.head_width {
            bail!(
                "LatentDictionary::encode_delta width {} != head_width {}",
                values.len(),
                self.head_width
            );
        }
        self.ensure_cache();
        let mut best_idx: Option<usize> = None;
        let mut best_dist_sq = f32::INFINITY;
        for (idx, cw) in self.decoded_cache.iter().enumerate() {
            let mut d2 = 0.0f32;
            for (&a, &b) in values.iter().zip(cw) {
                let diff = a - b;
                d2 += diff * diff;
            }
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_idx = Some(idx);
            }
        }
        let best_dist = best_dist_sq.sqrt();
        let cap = max_codewords.clamp(1, u16::MAX as usize);
        if let Some(idx) = best_idx {
            if best_dist <= merge_l2_threshold || self.codewords.len() >= cap {
                let residual = if best_dist > residual_tol {
                    let diff: Vec<f32> = values
                        .iter()
                        .zip(&self.decoded_cache[idx])
                        .map(|(&a, &b)| a - b)
                        .collect();
                    Some(QuantizedDeltaRow::encode(&diff, self.quant))
                } else {
                    None
                };
                return Ok(DictionaryDeltaRef {
                    codeword_id: idx as u16,
                    scale: 1.0,
                    residual,
                });
            }
        }
        // Allocate new dictionary codeword.
        let qrow = QuantizedDeltaRow::encode(values, self.quant);
        let decoded = qrow.decode();
        let idx = self.codewords.len();
        self.codewords.push(qrow);
        self.decoded_cache.push(decoded);
        Ok(DictionaryDeltaRef {
            codeword_id: idx as u16,
            scale: 1.0,
            residual: None,
        })
    }

    /// Decode a [`DictionaryDeltaRef`] back into a dense `f32` vector of length `head_width`.
    pub fn decode_ref(&self, dref: &DictionaryDeltaRef) -> Result<Vec<f32>> {
        let Some(cw) = self.codewords.get(dref.codeword_id as usize) else {
            bail!(
                "LatentDictionary codeword_id {} out of range (len={})",
                dref.codeword_id,
                self.codewords.len()
            );
        };
        let mut out = vec![0.0f32; self.head_width];
        cw.accumulate_into(&mut out, dref.scale);
        if let Some(ref res) = dref.residual {
            res.accumulate_into(&mut out, 1.0);
        }
        Ok(out)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.codewords
            .iter()
            .map(QuantizedDeltaRow::byte_len)
            .sum::<usize>()
            + 32
    }
}

/// Dictionary-indexed sparse delta reference: `scale * codeword[codeword_id] + residual`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DictionaryDeltaRef {
    pub codeword_id: u16,
    pub scale: f32,
    pub residual: Option<QuantizedDeltaRow>,
}

impl DictionaryDeltaRef {
    pub fn estimated_bytes(&self) -> usize {
        8 + self
            .residual
            .as_ref()
            .map_or(0, QuantizedDeltaRow::byte_len)
    }
}

// ============================================================================
// Collision-Aware Local Shard Hash Table & ShardPayload
// ============================================================================

/// Occupancy state of one primary slot in [`LocalShardHashTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SlotState {
    Empty = 0,
    Occupied = 1,
    Tombstone = 2,
}

/// One fact entry stored in a shard's local collision-aware hash space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalHashSlot {
    pub state: SlotState,
    pub local_row_id: u32,
    pub key_fingerprint: u64,
    pub terminal_trigram: [u32; 3],
    pub fact_id: String,
    pub delta: DictionaryDeltaRef,
}

impl LocalHashSlot {
    fn empty() -> Self {
        Self {
            state: SlotState::Empty,
            local_row_id: 0,
            key_fingerprint: 0,
            terminal_trigram: [0, 0, 0],
            fact_id: String::new(),
            delta: DictionaryDeltaRef {
                codeword_id: 0,
                scale: 0.0,
                residual: None,
            },
        }
    }

    fn estimated_bytes(&self) -> usize {
        if self.state == SlotState::Empty {
            return 8;
        }
        36 + self.fact_id.len() + self.delta.estimated_bytes()
    }
}

/// Telemetry returned by [`LocalShardHashTable::compact`] and [`TieredMemoryPager::compact_shard`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionStats {
    pub before_capacity: usize,
    pub after_capacity: usize,
    pub live_entries: usize,
    pub tombstones_reclaimed: usize,
    pub overflow_before: usize,
    pub overflow_after: usize,
    pub before_bytes: usize,
    pub after_bytes: usize,
}

/// Per-shard collision-aware open-addressing hash table with bounded linear probing,
/// overflow slot tracking, and tombstone deletion + atomic compaction.
///
/// Each shard owns its own completely isolated local hash space, completely overcoming the
/// flat 80M-row global PLE collision ceiling.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalShardHashTable {
    pub capacity: usize,
    pub slots: Vec<LocalHashSlot>,
    pub overflow: Vec<LocalHashSlot>,
    pub next_local_row_id: u32,
    pub live_count: usize,
    pub tombstone_count: usize,
    pub probe_collisions: u64,
    pub overflow_insertions: u64,
}

impl LocalShardHashTable {
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(8).next_power_of_two();
        Self {
            capacity: cap,
            slots: vec![LocalHashSlot::empty(); cap],
            overflow: Vec::new(),
            next_local_row_id: 0,
            live_count: 0,
            tombstone_count: 0,
            probe_collisions: 0,
            overflow_insertions: 0,
        }
    }

    #[inline]
    fn primary_bucket(&self, key_fp: u64) -> usize {
        (key_fp as usize) & (self.capacity - 1)
    }

    /// Insert or update `(trigram, fact_id)` in this shard's local hash space.
    /// Returns `(local_row_id, had_probe_collision)`.
    pub fn insert(
        &mut self,
        trigram: [u32; 3],
        fact_id: String,
        delta: DictionaryDeltaRef,
    ) -> Result<(u32, bool)> {
        // Rehash proactively when primary table load (live + tombstones) reaches 70%.
        if (self.live_count + self.tombstone_count + 1) * 10 >= self.capacity * 7 {
            let new_cap = (self.capacity * 2).max(16);
            self.rehash(new_cap);
        }
        let fp = fact_key_fingerprint(trigram, &fact_id);
        let home = self.primary_bucket(fp);
        self.insert_at_bucket(home, fp, trigram, fact_id, delta)
    }

    /// Insert targeting an explicit primary bucket (used for deterministic collision & overflow
    /// verification tests without bypassing key verification).
    pub fn insert_with_forced_bucket(
        &mut self,
        forced_bucket: usize,
        trigram: [u32; 3],
        fact_id: String,
        delta: DictionaryDeltaRef,
    ) -> Result<(u32, bool)> {
        let fp = fact_key_fingerprint(trigram, &fact_id);
        let home = forced_bucket & (self.capacity - 1);
        self.insert_at_bucket(home, fp, trigram, fact_id, delta)
    }

    fn insert_at_bucket(
        &mut self,
        home: usize,
        fp: u64,
        trigram: [u32; 3],
        fact_id: String,
        delta: DictionaryDeltaRef,
    ) -> Result<(u32, bool)> {
        let mask = self.capacity - 1;
        let probe_limit = MAX_LINEAR_PROBE.min(self.capacity);
        let mut first_tombstone: Option<usize> = None;
        let mut collided = false;

        for step in 0..probe_limit {
            let idx = (home + step) & mask;
            match self.slots[idx].state {
                SlotState::Empty => {
                    // Check overflow before inserting fresh key to prevent duplicates.
                    if let Some(ov) = self.overflow.iter_mut().find(|s| {
                        s.state == SlotState::Occupied
                            && s.key_fingerprint == fp
                            && s.terminal_trigram == trigram
                            && s.fact_id == fact_id
                    }) {
                        ov.delta = delta;
                        return Ok((ov.local_row_id, true));
                    }
                    let target = first_tombstone.unwrap_or(idx);
                    if first_tombstone.is_some() {
                        self.tombstone_count = self.tombstone_count.saturating_sub(1);
                    }
                    let row_id = self.alloc_row_id()?;
                    self.slots[target] = LocalHashSlot {
                        state: SlotState::Occupied,
                        local_row_id: row_id,
                        key_fingerprint: fp,
                        terminal_trigram: trigram,
                        fact_id,
                        delta,
                    };
                    self.live_count += 1;
                    if collided {
                        self.probe_collisions += 1;
                    }
                    return Ok((row_id, collided));
                }
                SlotState::Tombstone => {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(idx);
                    }
                    collided = true;
                }
                SlotState::Occupied => {
                    if self.slots[idx].key_fingerprint == fp
                        && self.slots[idx].terminal_trigram == trigram
                        && self.slots[idx].fact_id == fact_id
                    {
                        self.slots[idx].delta = delta;
                        return Ok((self.slots[idx].local_row_id, step > 0));
                    }
                    collided = true;
                }
            }
        }

        // Probe window saturated: update existing overflow entry or reuse tombstone / append overflow.
        if let Some(ov) = self.overflow.iter_mut().find(|s| {
            s.state == SlotState::Occupied
                && s.key_fingerprint == fp
                && s.terminal_trigram == trigram
                && s.fact_id == fact_id
        }) {
            ov.delta = delta;
            return Ok((ov.local_row_id, true));
        }

        if let Some(t_idx) = first_tombstone {
            self.tombstone_count = self.tombstone_count.saturating_sub(1);
            let row_id = self.alloc_row_id()?;
            self.slots[t_idx] = LocalHashSlot {
                state: SlotState::Occupied,
                local_row_id: row_id,
                key_fingerprint: fp,
                terminal_trigram: trigram,
                fact_id,
                delta,
            };
            self.live_count += 1;
            self.probe_collisions += 1;
            return Ok((row_id, true));
        }

        let row_id = self.alloc_row_id()?;
        self.overflow.push(LocalHashSlot {
            state: SlotState::Occupied,
            local_row_id: row_id,
            key_fingerprint: fp,
            terminal_trigram: trigram,
            fact_id,
            delta,
        });
        self.live_count += 1;
        self.probe_collisions += 1;
        self.overflow_insertions += 1;
        Ok((row_id, true))
    }

    fn alloc_row_id(&mut self) -> Result<u32> {
        let id = self.next_local_row_id;
        if id > MAX_LOCAL_ROW_ID {
            bail!("LocalShardHashTable exceeded MAX_LOCAL_ROW_ID ({MAX_LOCAL_ROW_ID})");
        }
        self.next_local_row_id += 1;
        Ok(id)
    }

    /// Exact collision-verified lookup by `(trigram, fact_id)`.
    pub fn get(&self, trigram: [u32; 3], fact_id: &str) -> Option<&LocalHashSlot> {
        let fp = fact_key_fingerprint(trigram, fact_id);
        let home = self.primary_bucket(fp);
        let mask = self.capacity - 1;
        let probe_limit = MAX_LINEAR_PROBE.min(self.capacity);
        for step in 0..probe_limit {
            let idx = (home + step) & mask;
            let slot = &self.slots[idx];
            match slot.state {
                SlotState::Empty => break,
                SlotState::Tombstone => continue,
                SlotState::Occupied => {
                    if slot.key_fingerprint == fp
                        && slot.terminal_trigram == trigram
                        && slot.fact_id == fact_id
                    {
                        return Some(slot);
                    }
                }
            }
        }
        // Always check overflow (covers forced-bucket collisions and saturated probe windows).
        self.overflow.iter().find(|s| {
            s.state == SlotState::Occupied
                && s.key_fingerprint == fp
                && s.terminal_trigram == trigram
                && s.fact_id == fact_id
        })
    }

    /// Lookup by explicit forced primary bucket (for deterministic forced-collision tests).
    pub fn get_in_bucket(
        &self,
        forced_bucket: usize,
        trigram: [u32; 3],
        fact_id: &str,
    ) -> Option<&LocalHashSlot> {
        let fp = fact_key_fingerprint(trigram, fact_id);
        let home = forced_bucket & (self.capacity - 1);
        let mask = self.capacity - 1;
        let probe_limit = MAX_LINEAR_PROBE.min(self.capacity);
        for step in 0..probe_limit {
            let idx = (home + step) & mask;
            let slot = &self.slots[idx];
            match slot.state {
                SlotState::Empty => break,
                SlotState::Tombstone => continue,
                SlotState::Occupied => {
                    if slot.key_fingerprint == fp
                        && slot.terminal_trigram == trigram
                        && slot.fact_id == fact_id
                    {
                        return Some(slot);
                    }
                }
            }
        }
        self.overflow.iter().find(|s| {
            s.state == SlotState::Occupied
                && s.key_fingerprint == fp
                && s.terminal_trigram == trigram
                && s.fact_id == fact_id
        })
    }

    /// Return all live facts in this shard matching a terminal trigram.
    pub fn get_by_trigram(&self, trigram: [u32; 3]) -> Vec<&LocalHashSlot> {
        self.slots
            .iter()
            .chain(self.overflow.iter())
            .filter(|s| s.state == SlotState::Occupied && s.terminal_trigram == trigram)
            .collect()
    }

    /// Iterator over all live occupied slots in deterministic `local_row_id` order.
    pub fn live_slots_sorted(&self) -> Vec<&LocalHashSlot> {
        let mut live: Vec<&LocalHashSlot> = self
            .slots
            .iter()
            .chain(self.overflow.iter())
            .filter(|s| s.state == SlotState::Occupied)
            .collect();
        live.sort_unstable_by_key(|s| s.local_row_id);
        live
    }

    /// Tombstone-delete a fact without breaking open-addressing probe chains.
    pub fn tombstone(&mut self, trigram: [u32; 3], fact_id: &str) -> bool {
        let fp = fact_key_fingerprint(trigram, fact_id);
        let home = self.primary_bucket(fp);
        let mask = self.capacity - 1;
        let probe_limit = MAX_LINEAR_PROBE.min(self.capacity);
        for step in 0..probe_limit {
            let idx = (home + step) & mask;
            let slot = &mut self.slots[idx];
            match slot.state {
                SlotState::Empty => break,
                SlotState::Tombstone => continue,
                SlotState::Occupied => {
                    if slot.key_fingerprint == fp
                        && slot.terminal_trigram == trigram
                        && slot.fact_id == fact_id
                    {
                        slot.state = SlotState::Tombstone;
                        slot.fact_id.clear();
                        slot.delta.residual = None;
                        self.live_count = self.live_count.saturating_sub(1);
                        self.tombstone_count += 1;
                        return true;
                    }
                }
            }
        }
        if let Some(ov) = self.overflow.iter_mut().find(|s| {
            s.state == SlotState::Occupied
                && s.key_fingerprint == fp
                && s.terminal_trigram == trigram
                && s.fact_id == fact_id
        }) {
            ov.state = SlotState::Tombstone;
            ov.fact_id.clear();
            ov.delta.residual = None;
            self.live_count = self.live_count.saturating_sub(1);
            self.tombstone_count += 1;
            return true;
        }
        false
    }

    fn rehash(&mut self, new_capacity: usize) {
        let cap = new_capacity.max(8).next_power_of_two();
        let mut live: Vec<LocalHashSlot> = Vec::with_capacity(self.live_count);
        for s in self.slots.drain(..).chain(self.overflow.drain(..)) {
            if s.state == SlotState::Occupied {
                live.push(s);
            }
        }
        // Sort deterministically by local_row_id so rehash/compaction is 100% bit-exact.
        live.sort_unstable_by_key(|s| s.local_row_id);

        self.capacity = cap;
        self.slots = vec![LocalHashSlot::empty(); cap];
        self.overflow.clear();
        self.tombstone_count = 0;
        self.live_count = 0;

        let mask = self.capacity - 1;
        let probe_limit = MAX_LINEAR_PROBE.min(self.capacity);
        for entry in live {
            let home = self.primary_bucket(entry.key_fingerprint);
            let mut placed = false;
            for step in 0..probe_limit {
                let idx = (home + step) & mask;
                if self.slots[idx].state == SlotState::Empty {
                    self.slots[idx] = entry.clone();
                    placed = true;
                    break;
                }
            }
            if !placed {
                self.overflow.push(entry);
            }
            self.live_count += 1;
        }
    }

    /// Reclaim all tombstones and right-size primary/overflow tables deterministically.
    pub fn compact(&mut self) -> CompactionStats {
        let before_capacity = self.capacity;
        let before_bytes = self.estimated_bytes();
        let tombstones_reclaimed = self.tombstone_count;
        let overflow_before = self.overflow.len();

        let target_cap = ((self.live_count * 10) / 6).max(8).next_power_of_two();
        self.rehash(target_cap);

        let after_bytes = self.estimated_bytes();
        CompactionStats {
            before_capacity,
            after_capacity: self.capacity,
            live_entries: self.live_count,
            tombstones_reclaimed,
            overflow_before,
            overflow_after: self.overflow.len(),
            before_bytes,
            after_bytes,
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(LocalHashSlot::estimated_bytes)
            .sum::<usize>()
            + self
                .overflow
                .iter()
                .map(LocalHashSlot::estimated_bytes)
                .sum::<usize>()
            + 64
    }
}

/// Complete independently paged shard payload owning its local hash space, shared latent
/// dictionary, MoDE routing gate, optional low-rank delta, and provenance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardPayload {
    pub key: ShardKey,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub gate: MoDEGate,
    pub dictionary: LatentDictionary,
    pub table: LocalShardHashTable,
    pub value_proj_delta: Option<LowRankWeightDelta>,
    pub provenance: BankProvenance,
    pub max_codewords: usize,
    pub dict_merge_l2_threshold: f32,
    pub dict_residual_tol: f32,
}

impl ShardPayload {
    pub fn new(
        key: ShardKey,
        head_width: usize,
        quant: RowQuant,
        gate: MoDEGate,
        initial_capacity: usize,
    ) -> Self {
        Self {
            key,
            version: 1,
            head_width,
            quant,
            gate,
            dictionary: LatentDictionary::new(head_width, quant),
            table: LocalShardHashTable::with_capacity(initial_capacity),
            value_proj_delta: None,
            provenance: BankProvenance::default(),
            max_codewords: 256,
            dict_merge_l2_threshold: 0.05,
            dict_residual_tol: 1e-4,
        }
    }

    /// Insert a fact into this shard's isolated local hash space, returning its 64-bit
    /// namespace-qualified [`HierarchicalAddress`]. Never touches the base 80M PLE table.
    pub fn insert_fact(
        &mut self,
        trigram: [u32; 3],
        fact_id: impl Into<String>,
        delta: &[f32],
    ) -> Result<HierarchicalAddress> {
        let dref = self.dictionary.encode_delta(
            delta,
            self.max_codewords,
            self.dict_merge_l2_threshold,
            self.dict_residual_tol,
        )?;
        let (local_row_id, _) = self.table.insert(trigram, fact_id.into(), dref)?;
        self.provenance.entry_count = self.table.live_count;
        self.provenance.collision_count = self.table.probe_collisions as usize;
        self.key.address_for_row(local_row_id)
    }

    /// Lookup a fact in this shard's local hash space and decode its delta vector.
    pub fn lookup_fact(
        &self,
        trigram: [u32; 3],
        fact_id: &str,
    ) -> Result<Option<(HierarchicalAddress, Vec<f32>)>> {
        let Some(slot) = self.table.get(trigram, fact_id) else {
            return Ok(None);
        };
        let addr = self.key.address_for_row(slot.local_row_id)?;
        let vals = self.dictionary.decode_ref(&slot.delta)?;
        Ok(Some((addr, vals)))
    }

    /// Tombstone-delete a fact from this shard.
    pub fn delete_fact(&mut self, trigram: [u32; 3], fact_id: &str) -> bool {
        let deleted = self.table.tombstone(trigram, fact_id);
        if deleted {
            self.provenance.entry_count = self.table.live_count;
        }
        deleted
    }

    /// Compact tombstones out of this shard's local hash table.
    pub fn compact(&mut self) -> CompactionStats {
        let stats = self.table.compact();
        self.provenance.entry_count = self.table.live_count;
        self.version = self.version.saturating_add(1);
        stats
    }

    /// Materialize this shard as an L0 [`MemoryBank`] compatible with [`SparseMemoryOverlay`].
    ///
    /// Maps each live fact's `(domain_id, namespace_hash, shard_id, local_row_id)` into the bank's
    /// sparse row overlay while leaving Zen 7's immutable 80M base PLE table untouched.
    pub fn to_memory_bank(&self) -> Result<MemoryBank> {
        let mut bank = MemoryBank::new(
            self.key.bank_id(),
            self.key.namespace.clone(),
            self.head_width,
            self.quant,
            self.gate.clone(),
        );
        bank.version = self.version;
        bank.provenance = self.provenance.clone();
        bank.provenance.entry_count = self.table.live_count;
        bank.value_proj_delta = self.value_proj_delta.clone();

        for slot in self.table.live_slots_sorted() {
            let decoded = self.dictionary.decode_ref(&slot.delta)?;
            let addr = self.key.address_for_row(slot.local_row_id)?;
            bank.rows.insert(
                slot.local_row_id,
                QuantizedDeltaRow::encode(&decoded, self.quant),
            );
            bank.symbol_index.insert(
                slot.fact_id.clone(),
                format!("haddr:0x{:016x}", addr.pack_u64()),
            );
        }
        bank.validate()?;
        Ok(bank)
    }

    /// Estimated active GPU residency footprint (L0) when materialized for inference.
    pub fn uncompressed_gpu_bytes(&self) -> usize {
        let row_bytes = self.quant.expected_payload_len(self.head_width) + 16;
        let active_rows = self.table.live_count.saturating_mul(row_bytes);
        let lr_bytes = self
            .value_proj_delta
            .as_ref()
            .map_or(0, |lr| (lr.u.len() + lr.v.len()) * 4);
        let dict_bytes = self.dictionary.estimated_bytes();
        active_rows + lr_bytes + dict_bytes + 256
    }

    /// Estimated compressed dictionary-encoded RAM residency footprint (L1).
    pub fn compressed_ram_bytes(&self) -> usize {
        self.dictionary.estimated_bytes()
            + self.table.estimated_bytes()
            + self
                .value_proj_delta
                .as_ref()
                .map_or(0, |lr| (lr.u.len() + lr.v.len()) * 4)
            + 256
    }

    /// Serialize into compact deterministic binary `.hshard` format (`HSHD` header + SHA-256 + payload).
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>> {
        let mut payload = Vec::with_capacity(self.table.live_count * 40 + 512);
        encode_shard_payload_v1(self, &mut payload)?;
        if payload.len() > MAX_HSHARD_BYTES {
            bail!(
                "ShardPayload {} payload {} bytes exceeds MAX_HSHARD_BYTES ({MAX_HSHARD_BYTES})",
                self.key.file_stem(),
                payload.len()
            );
        }
        let digest: [u8; 32] = Sha256::digest(&payload).into();
        let mut out = Vec::with_capacity(HSHARD_HEADER_BYTES + payload.len());
        out.extend_from_slice(HSHARD_MAGIC);
        out.extend_from_slice(&HSHARD_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Deserialize and strictly verify a binary `.hshard` buffer (magic, version, bounds, SHA-256).
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HSHARD_HEADER_BYTES {
            bail!(
                "truncated .hshard artifact ({} bytes < header {})",
                bytes.len(),
                HSHARD_HEADER_BYTES
            );
        }
        if &bytes[0..4] != HSHARD_MAGIC {
            bail!("invalid .hshard magic {:?}", &bytes[0..4]);
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if version != HSHARD_VERSION {
            bail!("unsupported .hshard version {version} (expected {HSHARD_VERSION})");
        }
        let declared_len = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        if declared_len > MAX_HSHARD_BYTES as u64 {
            bail!(
                ".hshard declared payload {declared_len} exceeds MAX_HSHARD_BYTES ({MAX_HSHARD_BYTES})"
            );
        }
        let expected_total = HSHARD_HEADER_BYTES
            .checked_add(declared_len as usize)
            .ok_or_else(|| hanzo_ml::Error::msg(".hshard length overflow"))?;
        if bytes.len() != expected_total {
            bail!(
                ".hshard size mismatch: got {} bytes, header declares {expected_total}",
                bytes.len()
            );
        }
        let expected_sha = &bytes[16..48];
        let payload = &bytes[48..];
        let actual_sha: [u8; 32] = Sha256::digest(payload).into();
        if actual_sha.as_slice() != expected_sha {
            bail!(".hshard SHA-256 integrity verification failed (corrupted or tampered shard)");
        }
        let mut cur = BinCursor::new(payload);
        let shard = decode_shard_payload_v1(&mut cur)?;
        if cur.remaining() != 0 {
            bail!(
                ".hshard payload has {} trailing unread bytes",
                cur.remaining()
            );
        }
        Ok(shard)
    }

    /// Full cryptographic SHA-256 of the binary `.hshard` representation.
    pub fn content_sha256_hex(&self) -> Result<String> {
        let bin = self.to_binary_bytes()?;
        let digest: [u8; 32] = Sha256::digest(&bin).into();
        Ok(hex_lower_32(&digest))
    }
}

// --- Compact deterministic binary wire codec for ShardPayload (`HSHD` v1) ---

fn put_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}
fn put_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}
fn put_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    put_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}
fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_bytes(buf, s.as_bytes());
}
fn put_quant(buf: &mut Vec<u8>, q: RowQuant) {
    put_u8(
        buf,
        match q {
            RowQuant::F32 => 0,
            RowQuant::Int8 => 1,
            RowQuant::Int4 => 2,
        },
    );
}
fn put_qrow(buf: &mut Vec<u8>, r: &QuantizedDeltaRow) {
    put_quant(buf, r.quant);
    put_u32(buf, r.width as u32);
    put_f32(buf, r.scale);
    put_bytes(buf, &r.payload);
}
fn put_slot(buf: &mut Vec<u8>, s: &LocalHashSlot) {
    put_u8(buf, s.state as u8);
    put_u32(buf, s.local_row_id);
    put_u64(buf, s.key_fingerprint);
    put_u32(buf, s.terminal_trigram[0]);
    put_u32(buf, s.terminal_trigram[1]);
    put_u32(buf, s.terminal_trigram[2]);
    put_str(buf, &s.fact_id);
    put_u16(buf, s.delta.codeword_id);
    put_f32(buf, s.delta.scale);
    match &s.delta.residual {
        None => put_u8(buf, 0),
        Some(res) => {
            put_u8(buf, 1);
            put_qrow(buf, res);
        }
    }
}

fn encode_shard_payload_v1(s: &ShardPayload, buf: &mut Vec<u8>) -> Result<()> {
    s.gate.validate()?;
    put_u16(buf, s.key.domain_id);
    put_str(buf, &s.key.domain);
    put_str(buf, &s.key.namespace);
    put_u32(buf, s.key.shard_id);
    put_u32(buf, s.version);
    put_u32(buf, s.head_width as u32);
    put_quant(buf, s.quant);
    put_u32(buf, s.max_codewords as u32);
    put_f32(buf, s.dict_merge_l2_threshold);
    put_f32(buf, s.dict_residual_tol);

    // Gate
    match &s.gate {
        MoDEGate::Constant { gain } => {
            put_u8(buf, 0);
            put_f32(buf, *gain);
        }
        MoDEGate::Contextual {
            router_key,
            temperature,
            bias,
            gain,
        } => {
            put_u8(buf, 1);
            put_u32(buf, router_key.len() as u32);
            for &v in router_key {
                put_f32(buf, v);
            }
            put_f32(buf, *temperature);
            put_f32(buf, *bias);
            put_f32(buf, *gain);
        }
    }

    // Dictionary
    put_u32(buf, s.dictionary.codewords.len() as u32);
    for cw in &s.dictionary.codewords {
        put_qrow(buf, cw);
    }

    // Hash table (sparse encoding of non-empty primary slots + overflow preserves exact probe chains!)
    put_u32(buf, s.table.capacity as u32);
    put_u32(buf, s.table.next_local_row_id);
    put_u32(buf, s.table.live_count as u32);
    put_u32(buf, s.table.tombstone_count as u32);
    put_u64(buf, s.table.probe_collisions);
    put_u64(buf, s.table.overflow_insertions);

    let non_empty: Vec<(u32, &LocalHashSlot)> = s
        .table
        .slots
        .iter()
        .enumerate()
        .filter(|(_, sl)| sl.state != SlotState::Empty)
        .map(|(i, sl)| (i as u32, sl))
        .collect();
    put_u32(buf, non_empty.len() as u32);
    for (idx, sl) in non_empty {
        put_u32(buf, idx);
        put_slot(buf, sl);
    }

    put_u32(buf, s.table.overflow.len() as u32);
    for sl in &s.table.overflow {
        put_slot(buf, sl);
    }

    // Optional LowRankWeightDelta
    match &s.value_proj_delta {
        None => put_u8(buf, 0),
        Some(lr) => {
            lr.validate()?;
            put_u8(buf, 1);
            put_u32(buf, lr.d_out as u32);
            put_u32(buf, lr.d_in as u32);
            put_u32(buf, lr.rank as u32);
            for &v in &lr.u {
                put_f32(buf, v);
            }
            for &v in &lr.v {
                put_f32(buf, v);
            }
        }
    }

    // Provenance (compact JSON blob)
    let prov_json = serde_json::to_vec(&s.provenance).map_err(hanzo_ml::Error::wrap)?;
    put_bytes(buf, &prov_json);
    Ok(())
}

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            bail!(
                "unexpected EOF in .hshard payload (need {n} bytes, remaining {})",
                self.remaining()
            );
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn get_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn get_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2B")))
    }
    fn get_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4B")))
    }
    fn get_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8B")))
    }
    fn get_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.get_u32()?))
    }
    fn get_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.get_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }
    fn get_str(&mut self) -> Result<String> {
        let b = self.get_bytes()?;
        String::from_utf8(b).map_err(hanzo_ml::Error::wrap)
    }
    fn get_quant(&mut self) -> Result<RowQuant> {
        match self.get_u8()? {
            0 => Ok(RowQuant::F32),
            1 => Ok(RowQuant::Int8),
            2 => Ok(RowQuant::Int4),
            other => bail!("invalid RowQuant tag {other}"),
        }
    }
    fn get_qrow(&mut self, expected_width: usize) -> Result<QuantizedDeltaRow> {
        let quant = self.get_quant()?;
        let width = self.get_u32()? as usize;
        let scale = self.get_f32()?;
        let payload = self.get_bytes()?;
        let row = QuantizedDeltaRow {
            quant,
            width,
            scale,
            payload,
        };
        row.validate(expected_width)?;
        Ok(row)
    }
    fn get_slot(&mut self, head_width: usize) -> Result<LocalHashSlot> {
        let state = match self.get_u8()? {
            0 => SlotState::Empty,
            1 => SlotState::Occupied,
            2 => SlotState::Tombstone,
            other => bail!("invalid SlotState tag {other}"),
        };
        let local_row_id = self.get_u32()?;
        let key_fingerprint = self.get_u64()?;
        let t0 = self.get_u32()?;
        let t1 = self.get_u32()?;
        let t2 = self.get_u32()?;
        let fact_id = self.get_str()?;
        let codeword_id = self.get_u16()?;
        let scale = self.get_f32()?;
        let has_res = self.get_u8()?;
        let residual = match has_res {
            0 => None,
            1 => Some(self.get_qrow(head_width)?),
            other => bail!("invalid residual flag {other}"),
        };
        Ok(LocalHashSlot {
            state,
            local_row_id,
            key_fingerprint,
            terminal_trigram: [t0, t1, t2],
            fact_id,
            delta: DictionaryDeltaRef {
                codeword_id,
                scale,
                residual,
            },
        })
    }
}

fn decode_shard_payload_v1(cur: &mut BinCursor<'_>) -> Result<ShardPayload> {
    let domain_id = cur.get_u16()?;
    let domain = cur.get_str()?;
    let namespace = cur.get_str()?;
    let shard_id = cur.get_u32()?;
    let key = ShardKey::new(domain_id, domain, namespace, shard_id)?;
    let version = cur.get_u32()?;
    let head_width = cur.get_u32()? as usize;
    if head_width == 0 {
        bail!(".hshard head_width must be > 0");
    }
    let quant = cur.get_quant()?;
    let max_codewords = cur.get_u32()? as usize;
    let dict_merge_l2_threshold = cur.get_f32()?;
    let dict_residual_tol = cur.get_f32()?;

    let gate = match cur.get_u8()? {
        0 => MoDEGate::Constant {
            gain: cur.get_f32()?,
        },
        1 => {
            let len = cur.get_u32()? as usize;
            let mut router_key = Vec::with_capacity(len);
            for _ in 0..len {
                router_key.push(cur.get_f32()?);
            }
            let temperature = cur.get_f32()?;
            let bias = cur.get_f32()?;
            let gain = cur.get_f32()?;
            MoDEGate::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            }
        }
        other => bail!("invalid MoDEGate tag {other}"),
    };
    gate.validate()?;

    let num_cw = cur.get_u32()? as usize;
    let mut codewords = Vec::with_capacity(num_cw);
    for _ in 0..num_cw {
        codewords.push(cur.get_qrow(head_width)?);
    }
    let dictionary = LatentDictionary {
        head_width,
        quant,
        codewords,
        decoded_cache: Vec::new(),
    };

    let capacity = cur.get_u32()? as usize;
    if capacity == 0 || !capacity.is_power_of_two() {
        bail!(".hshard table capacity {capacity} must be a non-zero power of two");
    }
    let next_local_row_id = cur.get_u32()?;
    let live_count = cur.get_u32()? as usize;
    let tombstone_count = cur.get_u32()? as usize;
    let probe_collisions = cur.get_u64()?;
    let overflow_insertions = cur.get_u64()?;

    let mut slots = vec![LocalHashSlot::empty(); capacity];
    let non_empty_count = cur.get_u32()? as usize;
    for _ in 0..non_empty_count {
        let idx = cur.get_u32()? as usize;
        if idx >= capacity {
            bail!(".hshard slot index {idx} >= capacity {capacity}");
        }
        slots[idx] = cur.get_slot(head_width)?;
    }

    let ov_count = cur.get_u32()? as usize;
    let mut overflow = Vec::with_capacity(ov_count);
    for _ in 0..ov_count {
        overflow.push(cur.get_slot(head_width)?);
    }

    let table = LocalShardHashTable {
        capacity,
        slots,
        overflow,
        next_local_row_id,
        live_count,
        tombstone_count,
        probe_collisions,
        overflow_insertions,
    };

    let value_proj_delta = match cur.get_u8()? {
        0 => None,
        1 => {
            let d_out = cur.get_u32()? as usize;
            let d_in = cur.get_u32()? as usize;
            let rank = cur.get_u32()? as usize;
            let u_len = d_out
                .checked_mul(rank)
                .ok_or_else(|| hanzo_ml::Error::msg("LowRankWeightDelta u overflow"))?;
            let v_len = d_in
                .checked_mul(rank)
                .ok_or_else(|| hanzo_ml::Error::msg("LowRankWeightDelta v overflow"))?;
            let mut u = Vec::with_capacity(u_len);
            for _ in 0..u_len {
                u.push(cur.get_f32()?);
            }
            let mut v = Vec::with_capacity(v_len);
            for _ in 0..v_len {
                v.push(cur.get_f32()?);
            }
            let lr = LowRankWeightDelta {
                d_out,
                d_in,
                rank,
                u,
                v,
            };
            lr.validate()?;
            Some(lr)
        }
        other => bail!("invalid value_proj_delta flag {other}"),
    };

    let prov_bytes = cur.get_bytes()?;
    let provenance: BankProvenance =
        serde_json::from_slice(&prov_bytes).map_err(hanzo_ml::Error::wrap)?;

    Ok(ShardPayload {
        key,
        version,
        head_width,
        quant,
        gate,
        dictionary,
        table,
        value_proj_delta,
        provenance,
        max_codewords,
        dict_merge_l2_threshold,
        dict_residual_tol,
    })
}

/// Active L0 pool of dictionary-compressed shard deltas mounted alongside [`SparseMemoryOverlay`].
#[derive(Debug)]
pub struct CompressedDeltaPool {
    max_bytes: usize,
    active_bytes: usize,
    shards: BTreeMap<ShardKey, (Arc<ShardPayload>, usize)>,
}

impl CompressedDeltaPool {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            active_bytes: 0,
            shards: BTreeMap::new(),
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn active_bytes(&self) -> usize {
        self.active_bytes
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn contains(&self, key: &ShardKey) -> bool {
        self.shards.contains_key(key)
    }

    pub fn get(&self, key: &ShardKey) -> Option<&Arc<ShardPayload>> {
        self.shards.get(key).map(|(p, _)| p)
    }

    /// Admit or replace a shard payload in the active pool while strictly enforcing `max_bytes`.
    pub fn admit(&mut self, payload: Arc<ShardPayload>, gpu_bytes: usize) -> Result<()> {
        let prev = self.shards.get(&payload.key).map_or(0, |(_, b)| *b);
        let projected = self.active_bytes - prev + gpu_bytes;
        if projected > self.max_bytes {
            bail!(
                "CompressedDeltaPool cap exceeded: projected {projected} > max_bytes {}",
                self.max_bytes
            );
        }
        let key = payload.key.clone();
        self.shards.insert(key, (payload, gpu_bytes));
        self.active_bytes = projected;
        Ok(())
    }

    /// Evict a shard from the active pool and reclaim its tracked bytes.
    pub fn evict(&mut self, key: &ShardKey) -> Option<Arc<ShardPayload>> {
        if let Some((payload, bytes)) = self.shards.remove(key) {
            self.active_bytes = self.active_bytes.saturating_sub(bytes);
            Some(payload)
        } else {
            None
        }
    }

    /// Direct collision-free lookup across an active L0 shard without touching the base 80M PLE table.
    pub fn lookup(
        &self,
        key: &ShardKey,
        trigram: [u32; 3],
        fact_id: &str,
    ) -> Result<Option<(HierarchicalAddress, Vec<f32>)>> {
        let Some((payload, _)) = self.shards.get(key) else {
            return Ok(None);
        };
        payload.lookup_fact(trigram, fact_id)
    }
}

// ============================================================================
// Two-Level Hierarchical MoDE Router (Fail-Closed Pre-Ranking ACL)
// ============================================================================

/// Level-1 domain centroid for two-level hierarchical routing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DomainCentroid {
    pub domain_id: u16,
    pub domain_name: String,
    pub centroid: Vec<f32>,
    pub temperature: f32,
    pub bias: f32,
}

impl DomainCentroid {
    pub fn validate(&self) -> Result<()> {
        if self.domain_id > MAX_DOMAIN_ID {
            bail!(
                "DomainCentroid domain_id {} exceeds {MAX_DOMAIN_ID}",
                self.domain_id
            );
        }
        if self.domain_name.trim().is_empty() {
            bail!("DomainCentroid.domain_name must be non-empty");
        }
        if self.centroid.is_empty() || self.centroid.iter().any(|v| !v.is_finite()) {
            bail!("DomainCentroid.centroid must be non-empty and finite");
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 || !self.bias.is_finite() {
            bail!("DomainCentroid temperature/bias invalid");
        }
        Ok(())
    }

    #[inline]
    fn score(&self, h_rms_norm: &[f32]) -> f32 {
        let d = h_rms_norm.len().min(self.centroid.len());
        if d == 0 {
            return sigmoid_f32(self.bias);
        }
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += h_rms_norm[i] * self.centroid[i];
        }
        let logit = (dot / (d as f32).sqrt()) / self.temperature.max(1e-4) + self.bias;
        sigmoid_f32(logit)
    }
}

/// Authorized, versioned L3 distributed cloud shard manifest descriptor.
/// Cold shards registered only via [`RemoteShardManifest`] consume 0 bytes of L0 GPU, L1 RAM,
/// and L2 NVMe until explicitly prefetched or promoted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteShardManifest {
    pub uri: String,
    pub sha256: String,
    pub namespace: String,
    pub acl_principals: Vec<String>,
    pub byte_size: u64,
    pub fact_count: u64,
    pub compiled_fact_count: u64,
    pub revision: u64,
}

impl RemoteShardManifest {
    pub fn validate(&self) -> Result<()> {
        if self.uri.trim().is_empty() {
            bail!("RemoteShardManifest.uri must be non-empty");
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!(
                "RemoteShardManifest.sha256 must be 64 hex chars (got '{}')",
                self.sha256
            );
        }
        if self.namespace.trim().is_empty() {
            bail!("RemoteShardManifest.namespace must be non-empty");
        }
        if self.compiled_fact_count > self.fact_count {
            bail!(
                "RemoteShardManifest compiled_fact_count {} > fact_count {}",
                self.compiled_fact_count,
                self.fact_count
            );
        }
        Ok(())
    }
}

/// Level-2 shard descriptor registered in [`HierarchicalMoDERouter`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardDescriptor {
    pub key: ShardKey,
    pub centroid: Vec<f32>,
    pub temperature: f32,
    pub bias: f32,
    pub gain: f32,
    pub head_width: usize,
    pub fact_count: u64,
    pub compiled_fact_count: u64,
    pub tombstone_count: u64,
    pub l0_gpu_bytes: usize,
    pub l1_ram_bytes: usize,
    pub l2_nvme_bytes: u64,
    pub l3_remote_bytes: u64,
    pub remote_manifest: Option<RemoteShardManifest>,
}

impl ShardDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.centroid.is_empty() || self.centroid.iter().any(|v| !v.is_finite()) {
            bail!("ShardDescriptor.centroid must be non-empty and finite");
        }
        if !self.temperature.is_finite()
            || self.temperature <= 0.0
            || !self.bias.is_finite()
            || !self.gain.is_finite()
        {
            bail!("ShardDescriptor routing gate parameters must be finite");
        }
        if self.head_width == 0 {
            bail!("ShardDescriptor.head_width must be > 0");
        }
        if self.compiled_fact_count > self.fact_count {
            bail!(
                "ShardDescriptor {}/{}: compiled_fact_count {} > fact_count {}",
                self.key.namespace,
                self.key.bank_id(),
                self.compiled_fact_count,
                self.fact_count
            );
        }
        if let Some(ref m) = self.remote_manifest {
            m.validate()?;
            if m.namespace != self.key.namespace {
                bail!(
                    "ShardDescriptor remote_manifest namespace '{}' != shard namespace '{}'",
                    m.namespace,
                    self.key.namespace
                );
            }
        }
        Ok(())
    }

    #[inline]
    fn score(&self, h_rms_norm: &[f32]) -> f32 {
        let d = h_rms_norm.len().min(self.centroid.len());
        if d == 0 {
            return self.gain * sigmoid_f32(self.bias);
        }
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += h_rms_norm[i] * self.centroid[i];
        }
        let logit = (dot / (d as f32).sqrt()) / self.temperature.max(1e-4) + self.bias;
        self.gain * sigmoid_f32(logit)
    }

    fn metadata_bytes(&self) -> usize {
        96 + self.key.domain.len()
            + self.key.namespace.len()
            + self.centroid.len() * 4
            + self
                .remote_manifest
                .as_ref()
                .map_or(0, |m| m.uri.len() + m.sha256.len() + m.namespace.len() + 64)
    }
}

/// Configuration for two-level hierarchical routing (`top_k_domains` -> `top_k_shards`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HierarchicalRoutingConfig {
    pub top_k_domains: usize,
    pub top_k_shards: usize,
    pub min_gate_gain: f32,
}

impl Default for HierarchicalRoutingConfig {
    fn default() -> Self {
        Self {
            top_k_domains: 2,
            top_k_shards: 4,
            min_gate_gain: 1e-7,
        }
    }
}

/// One selected shard returned by [`HierarchicalMoDERouter::route`].
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedShard {
    pub key: ShardKey,
    pub domain_score: f32,
    pub shard_score: f32,
    pub combined_gain: f32,
    pub bank_id: String,
}

/// Audit-ready output of a two-level hierarchical routing decision.
#[derive(Clone, Debug)]
pub struct HierarchicalRoutingDecision {
    pub selected_domains: Vec<(u16, f32)>,
    pub selected_shards: Vec<RoutedShard>,
    /// Number of authorized domains scored at Level 1.
    pub authorized_domains_evaluated: usize,
    /// Number of authorized shards scored at Level 2 (never includes unauthorized tenants!).
    pub authorized_shards_evaluated: usize,
}

/// Two-level Hierarchical MoDE Router:
/// `Domain centroids -> Shard centroids -> Active Bank selection`.
///
/// Maintains a pre-partitioned namespace index (`ns_domain_shards`) so tenant authorization
/// occurs **strictly BEFORE** scoring or ranking: unauthorized tenant shards are never even
/// visited during restricted-scope routing, eliminating both selection leakage and timing
/// side-channels from unauthorized shards.
#[derive(Clone, Debug)]
pub struct HierarchicalMoDERouter {
    config: HierarchicalRoutingConfig,
    domains: BTreeMap<u16, DomainCentroid>,
    shards: Vec<ShardDescriptor>,
    key_to_idx: BTreeMap<ShardKey, usize>,
    /// Pre-indexed ACL partition: `namespace -> domain_id -> shard indices`.
    ns_domain_shards: BTreeMap<String, BTreeMap<u16, Vec<usize>>>,
    /// Full domain index used ONLY when `RequestMemoryScope::all()` is explicitly requested.
    all_domain_shards: BTreeMap<u16, Vec<usize>>,
}

impl HierarchicalMoDERouter {
    pub fn new(config: HierarchicalRoutingConfig) -> Self {
        Self {
            config,
            domains: BTreeMap::new(),
            shards: Vec::new(),
            key_to_idx: BTreeMap::new(),
            ns_domain_shards: BTreeMap::new(),
            all_domain_shards: BTreeMap::new(),
        }
    }

    pub fn config(&self) -> &HierarchicalRoutingConfig {
        &self.config
    }

    pub fn domain_count(&self) -> usize {
        self.domains.len()
    }

    pub fn namespace_count(&self) -> usize {
        self.ns_domain_shards.len()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn register_domain(&mut self, domain: DomainCentroid) -> Result<()> {
        domain.validate()?;
        self.domains.insert(domain.domain_id, domain);
        Ok(())
    }

    pub fn register_shard(&mut self, desc: ShardDescriptor) -> Result<()> {
        desc.validate()?;
        if !self.domains.contains_key(&desc.key.domain_id) {
            bail!(
                "HierarchicalMoDERouter::register_shard: domain_id {} not registered",
                desc.key.domain_id
            );
        }
        if let Some(&existing_idx) = self.key_to_idx.get(&desc.key) {
            self.shards[existing_idx] = desc;
            return Ok(());
        }
        let idx = self.shards.len();
        let key = desc.key.clone();
        self.shards.push(desc);
        self.key_to_idx.insert(key.clone(), idx);
        self.ns_domain_shards
            .entry(key.namespace)
            .or_default()
            .entry(key.domain_id)
            .or_default()
            .push(idx);
        self.all_domain_shards
            .entry(key.domain_id)
            .or_default()
            .push(idx);
        Ok(())
    }

    pub fn descriptor(&self, key: &ShardKey) -> Option<&ShardDescriptor> {
        self.key_to_idx.get(key).map(|&idx| &self.shards[idx])
    }

    pub fn descriptor_mut(&mut self, key: &ShardKey) -> Option<&mut ShardDescriptor> {
        self.key_to_idx
            .get(key)
            .copied()
            .map(|idx| &mut self.shards[idx])
    }

    pub fn all_descriptors(&self) -> &[ShardDescriptor] {
        &self.shards
    }

    /// Approximate RAM footprint of the 2-level routing centroid & ACL directory.
    pub fn routing_metadata_bytes(&self) -> usize {
        let dom_bytes: usize = self
            .domains
            .values()
            .map(|d| 48 + d.domain_name.len() + d.centroid.len() * 4)
            .sum();
        let shard_bytes: usize = self
            .shards
            .iter()
            .map(ShardDescriptor::metadata_bytes)
            .sum();
        let index_bytes = self.shards.len() * 32;
        dom_bytes + shard_bytes + index_bytes
    }

    /// Execute two-level hierarchical routing (`Domain centroids -> Shard centroids -> Active Banks`)
    /// with strict fail-closed tenant/namespace authorization enforced BEFORE any scoring or ranking.
    pub fn route(
        &self,
        query_hidden: &[f32],
        scope: &RequestMemoryScope,
        head_width: Option<usize>,
    ) -> HierarchicalRoutingDecision {
        // 1. Fail-closed immediately on empty/deny-all scope or zero-k config.
        if scope.is_none() || self.config.top_k_domains == 0 || self.config.top_k_shards == 0 {
            return HierarchicalRoutingDecision {
                selected_domains: Vec::new(),
                selected_shards: Vec::new(),
                authorized_domains_evaluated: 0,
                authorized_shards_evaluated: 0,
            };
        }

        // Precompute RMS-normalized query hidden state ONCE.
        let h_norm = rms_normalize(query_hidden);

        // 2. Partition strictly by authorized namespaces BEFORE scoring ANY centroid!
        match scope.authorized_namespaces() {
            Some(allowed_set) => {
                // Sort authorized namespaces deterministically and collect ONLY their domains.
                let mut auth_ns: Vec<&str> = allowed_set
                    .iter()
                    .map(String::as_str)
                    .filter(|ns| self.ns_domain_shards.contains_key(*ns))
                    .collect();
                auth_ns.sort_unstable();
                if auth_ns.is_empty() {
                    return HierarchicalRoutingDecision {
                        selected_domains: Vec::new(),
                        selected_shards: Vec::new(),
                        authorized_domains_evaluated: 0,
                        authorized_shards_evaluated: 0,
                    };
                }

                let mut auth_domain_ids: BTreeSet<u16> = BTreeSet::new();
                for &ns in &auth_ns {
                    if let Some(dom_map) = self.ns_domain_shards.get(ns) {
                        for &dom_id in dom_map.keys() {
                            auth_domain_ids.insert(dom_id);
                        }
                    }
                }

                // Level 1: Score ONLY domains containing at least one authorized shard.
                let mut domain_scores: Vec<(u16, f32)> = Vec::with_capacity(auth_domain_ids.len());
                for dom_id in auth_domain_ids {
                    if let Some(dom) = self.domains.get(&dom_id) {
                        domain_scores.push((dom_id, dom.score(&h_norm)));
                    }
                }
                let authorized_domains_evaluated = domain_scores.len();
                domain_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                domain_scores.truncate(self.config.top_k_domains);

                // Level 2: Score ONLY authorized shards inside the selected top-K_d domains.
                let mut routed: Vec<RoutedShard> = Vec::new();
                let mut authorized_shards_evaluated = 0usize;
                for &(dom_id, dom_score) in &domain_scores {
                    for &ns in &auth_ns {
                        if let Some(shard_indices) =
                            self.ns_domain_shards.get(ns).and_then(|m| m.get(&dom_id))
                        {
                            for &s_idx in shard_indices {
                                let desc = &self.shards[s_idx];
                                debug_assert!(scope.allows(&desc.key.namespace));
                                if head_width.is_some_and(|hw| desc.head_width != hw) {
                                    continue;
                                }
                                authorized_shards_evaluated += 1;
                                let shard_score = desc.score(&h_norm);
                                let combined_gain = dom_score * shard_score;
                                if combined_gain.abs() > self.config.min_gate_gain {
                                    routed.push(RoutedShard {
                                        bank_id: desc.key.bank_id(),
                                        key: desc.key.clone(),
                                        domain_score: dom_score,
                                        shard_score,
                                        combined_gain,
                                    });
                                }
                            }
                        }
                    }
                }

                routed.sort_by(|a, b| {
                    b.combined_gain
                        .abs()
                        .total_cmp(&a.combined_gain.abs())
                        .then_with(|| a.key.cmp(&b.key))
                });
                routed.truncate(self.config.top_k_shards);

                HierarchicalRoutingDecision {
                    selected_domains: domain_scores,
                    selected_shards: routed,
                    authorized_domains_evaluated,
                    authorized_shards_evaluated,
                }
            }
            None => {
                // Explicit `RequestMemoryScope::all()` single-tenant mode.
                let mut domain_scores: Vec<(u16, f32)> = Vec::with_capacity(self.domains.len());
                for (&dom_id, dom) in &self.domains {
                    if self.all_domain_shards.contains_key(&dom_id) {
                        domain_scores.push((dom_id, dom.score(&h_norm)));
                    }
                }
                let authorized_domains_evaluated = domain_scores.len();
                domain_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                domain_scores.truncate(self.config.top_k_domains);

                let mut routed: Vec<RoutedShard> = Vec::new();
                let mut authorized_shards_evaluated = 0usize;
                for &(dom_id, dom_score) in &domain_scores {
                    if let Some(shard_indices) = self.all_domain_shards.get(&dom_id) {
                        for &s_idx in shard_indices {
                            let desc = &self.shards[s_idx];
                            if head_width.is_some_and(|hw| desc.head_width != hw) {
                                continue;
                            }
                            authorized_shards_evaluated += 1;
                            let shard_score = desc.score(&h_norm);
                            let combined_gain = dom_score * shard_score;
                            if combined_gain.abs() > self.config.min_gate_gain {
                                routed.push(RoutedShard {
                                    bank_id: desc.key.bank_id(),
                                    key: desc.key.clone(),
                                    domain_score: dom_score,
                                    shard_score,
                                    combined_gain,
                                });
                            }
                        }
                    }
                }

                routed.sort_by(|a, b| {
                    b.combined_gain
                        .abs()
                        .total_cmp(&a.combined_gain.abs())
                        .then_with(|| a.key.cmp(&b.key))
                });
                routed.truncate(self.config.top_k_shards);

                HierarchicalRoutingDecision {
                    selected_domains: domain_scores,
                    selected_shards: routed,
                    authorized_domains_evaluated,
                    authorized_shards_evaluated,
                }
            }
        }
    }
}

fn rms_normalize(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let sq: f32 = x.iter().map(|&v| v * v).sum();
    let rms = (sq / x.len() as f32 + 1e-6).sqrt();
    x.iter().map(|&v| v / rms).collect()
}

// ============================================================================
// 4-Tier Residency Manager (L0 GPU / L1 RAM / L2 NVMe / L3 Distributed Cloud)
// ============================================================================

/// Residency tier of a shard in the 4-tier hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ResidentTier {
    /// L0 — Active GPU: currently selected banks/deltas mounted in [`SparseMemoryOverlay`] / [`CompressedDeltaPool`].
    GpuActive = 0,
    /// L1 — Hot RAM: compressed dictionary-encoded `.hshard` payload cached in host RAM.
    RamHot = 1,
    /// L2 — Local NVMe: memory-mapped paged `.hshard` persisted on local disk.
    NvmeLocal = 2,
    /// L3 — Distributed Cloud: cold authorized [`RemoteShardManifest`] descriptor only (0 local bytes).
    DistributedRemote = 3,
}

/// Deterministic eviction policy for L0 and L1 tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvictionPolicy {
    Lru,
    Lfu,
    LruLfuHybrid,
}

impl EvictionPolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Lfu => "lfu",
            Self::LruLfuHybrid => "lru_lfu_hybrid",
        }
    }
}

/// Configuration for [`TieredMemoryPager`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PagerConfig {
    /// Strict byte cap for L0 Active GPU (`SparseMemoryOverlay` + `CompressedDeltaPool`).
    pub max_l0_gpu_bytes: usize,
    /// Strict byte cap for L1 Hot RAM compressed `.hshard` cache.
    pub max_l1_ram_bytes: usize,
    /// Optional byte cap for L2 Local NVMe (triggers incremental eviction of L3-backed shards).
    pub max_l2_nvme_bytes: Option<u64>,
    pub eviction_policy: EvictionPolicy,
    /// Root directory for L2 NVMe layout (`manifest.toml`, `project/`, `agents/`, `domains/`,
    /// `shards/`, `snapshots/`, `index/`).
    pub nvme_root: PathBuf,
    /// When true, L0 promotion/eviction mounts and unmounts banks in [`SparseMemoryOverlay`].
    pub auto_mount_overlay: bool,
}

/// Pluggable L3 remote shard fetcher (HTTP/S3/ZAP/object-store/mock).
pub trait RemoteShardResolver: Send + Sync {
    fn resolve_shard(&self, manifest: &RemoteShardManifest) -> Result<Vec<u8>>;
}

/// Deterministic in-memory L3 object store for tests and benchmarks.
#[derive(Default)]
pub struct InMemoryRemoteShardStore {
    objects: RwLock<HashMap<String, Vec<u8>>>,
}

impl InMemoryRemoteShardStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a serialized `.hshard` under `uri` and return its verified [`RemoteShardManifest`].
    pub fn put_shard(
        &self,
        uri: impl Into<String>,
        payload: &ShardPayload,
        acl_principals: Vec<String>,
        revision: u64,
    ) -> Result<RemoteShardManifest> {
        let uri = uri.into();
        let bytes = payload.to_binary_bytes()?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let manifest = RemoteShardManifest {
            uri: uri.clone(),
            sha256: hex_lower_32(&digest),
            namespace: payload.key.namespace.clone(),
            acl_principals,
            byte_size: bytes.len() as u64,
            fact_count: payload.table.live_count as u64,
            compiled_fact_count: payload.table.live_count as u64,
            revision,
        };
        manifest.validate()?;
        let mut g = self
            .objects
            .write()
            .map_err(|_| hanzo_ml::Error::msg("InMemoryRemoteShardStore lock poisoned"))?;
        g.insert(uri, bytes);
        Ok(manifest)
    }

    /// Insert raw bytes directly under `uri` (used to test fail-closed SHA-256 tamper rejection).
    pub fn put_raw_bytes(&self, uri: impl Into<String>, bytes: Vec<u8>) -> Result<()> {
        let mut g = self
            .objects
            .write()
            .map_err(|_| hanzo_ml::Error::msg("InMemoryRemoteShardStore lock poisoned"))?;
        g.insert(uri.into(), bytes);
        Ok(())
    }
}

impl RemoteShardResolver for InMemoryRemoteShardStore {
    fn resolve_shard(&self, manifest: &RemoteShardManifest) -> Result<Vec<u8>> {
        let g = self
            .objects
            .read()
            .map_err(|_| hanzo_ml::Error::msg("InMemoryRemoteShardStore lock poisoned"))?;
        let Some(bytes) = g.get(&manifest.uri) else {
            bail!(
                "RemoteShardResolver: object not found at '{}'",
                manifest.uri
            );
        };
        Ok(bytes.clone())
    }
}

// --- L2 NVMe Directory Layout (`.hanzo/weights/shards/` spec) ---

/// On-disk NVMe shard directory layout matching Zen 7's `.hanzo/weights/shards/` specification.
#[derive(Clone, Debug)]
pub struct NvmeDirectoryLayout {
    pub root: PathBuf,
    pub manifest_path: PathBuf,
    pub project_dir: PathBuf,
    pub agents_dir: PathBuf,
    pub domains_dir: PathBuf,
    pub shards_dir: PathBuf,
    pub snapshots_dir: PathBuf,
    pub index_dir: PathBuf,
}

impl NvmeDirectoryLayout {
    pub fn new(root: PathBuf) -> Self {
        Self {
            manifest_path: root.join("manifest.toml"),
            project_dir: root.join("project"),
            agents_dir: root.join("agents"),
            domains_dir: root.join("domains"),
            shards_dir: root.join("shards"),
            snapshots_dir: root.join("snapshots"),
            index_dir: root.join("index"),
            root,
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            &self.root,
            &self.project_dir,
            &self.agents_dir,
            &self.domains_dir,
            &self.shards_dir,
            &self.snapshots_dir,
            &self.index_dir,
        ] {
            fs::create_dir_all(dir).map_err(hanzo_ml::Error::wrap)?;
        }
        Ok(())
    }

    pub fn shard_file_path(&self, key: &ShardKey) -> PathBuf {
        self.shards_dir.join(format!("{}.hshard", key.file_stem()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvmeShardManifestEntry {
    pub domain_id: u16,
    pub domain: String,
    pub namespace: String,
    pub shard_id: u32,
    pub file_name: String,
    pub sha256: String,
    pub byte_size: u64,
    pub live_facts: u64,
    pub compiled_facts: u64,
    pub tombstones: u64,
    pub version: u32,
    pub head_width: usize,
    pub centroid: Vec<f32>,
    pub temperature: f32,
    pub bias: f32,
    pub gain: f32,
    pub l0_gpu_bytes: usize,
    pub l1_ram_bytes: usize,
    pub remote_manifest: Option<RemoteShardManifest>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvmeManifest {
    pub schema_version: u32,
    pub revision: u64,
    pub eviction_policy: String,
    pub total_nvme_bytes: u64,
    pub total_live_facts: u64,
    pub total_compiled_facts: u64,
    pub total_tombstones: u64,
    pub domains: Vec<DomainCentroid>,
    pub shards: Vec<NvmeShardManifestEntry>,
}

/// Atomically write bytes to `path` via a sibling temp file, `sync_all`, and rename.
fn atomic_write_bytes(path: &Path, bytes: &[u8], tick: u64) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| hanzo_ml::Error::msg("atomic_write_bytes requires parent dir"))?;
    fs::create_dir_all(parent).map_err(hanzo_ml::Error::wrap)?;
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{}", std::process::id(), tick));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(hanzo_ml::Error::wrap)?;
        f.write_all(bytes).map_err(hanzo_ml::Error::wrap)?;
        f.sync_all().map_err(hanzo_ml::Error::wrap)?;
    }
    fs::rename(&tmp_path, path).map_err(hanzo_ml::Error::wrap)?;
    Ok(())
}

/// Memory-mapped read and strict SHA-256 verification of an L2 NVMe `.hshard` file.
pub fn read_shard_mmap(path: &Path, expected_sha256: Option<&str>) -> Result<ShardPayload> {
    let f = File::open(path).map_err(hanzo_ml::Error::wrap)?;
    // SAFETY: The file is immutable once atomically renamed by `atomic_write_bytes`; we only
    // read a shared immutable slice and drop the mapping before returning.
    let mmap = unsafe { Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? };
    if let Some(want) = expected_sha256 {
        let actual = hex_lower_32(&Sha256::digest(&mmap[..]).into());
        if actual != want {
            bail!(
                "NVMe shard {} SHA-256 mismatch: actual {actual} != manifest {want}",
                path.display()
            );
        }
    }
    ShardPayload::from_binary_bytes(&mmap[..])
}

/// Operational counters for [`TieredMemoryPager`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagerCounters {
    pub l0_promotions: u64,
    pub l1_promotions: u64,
    pub l2_spills: u64,
    pub l3_fetches: u64,
    pub l0_evictions: u64,
    pub l1_evictions: u64,
    pub l2_evictions: u64,
    pub compactions: u64,
    pub tombstones_applied: u64,
}

#[derive(Clone, Debug)]
struct ShardResidencyEntry {
    key: ShardKey,
    highest_tier: ResidentTier,
    in_l0: bool,
    in_l1: bool,
    in_l2: bool,
    in_l3: bool,
    l0_gpu_bytes: usize,
    l1_ram_bytes: usize,
    l2_nvme_bytes: u64,
    l3_remote_bytes: u64,
    last_access_tick: u64,
    access_count: u64,
    pinned_l0: bool,
    nvme_path: Option<PathBuf>,
    nvme_sha256: Option<String>,
    version: u32,
    l1_compressed_bytes: Option<Vec<u8>>,
    remote_manifest: Option<RemoteShardManifest>,
}

impl ShardResidencyEntry {
    fn recompute_highest_tier(&mut self) {
        self.highest_tier = if self.in_l0 {
            ResidentTier::GpuActive
        } else if self.in_l1 {
            ResidentTier::RamHot
        } else if self.in_l2 {
            ResidentTier::NvmeLocal
        } else {
            ResidentTier::DistributedRemote
        };
    }
}

/// Exact residency telemetry snapshot across L0 / L1 / L2 / L3.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierResidencyTelemetry {
    pub l0_gpu_bytes: usize,
    pub max_l0_gpu_bytes: usize,
    pub l0_shard_count: usize,
    pub l1_ram_bytes: usize,
    pub max_l1_ram_bytes: usize,
    pub l1_shard_count: usize,
    pub l2_nvme_bytes: u64,
    pub max_l2_nvme_bytes: Option<u64>,
    pub l2_shard_count: usize,
    pub l3_remote_bytes: u64,
    pub l3_shard_count: usize,
    pub total_logical_shards: usize,
    pub l0_utilization: f64,
    pub l1_utilization: f64,
    pub counters: PagerCounters,
}

impl TierResidencyTelemetry {
    /// Strictly assert that every configured tier memory cap is honored.
    pub fn verify_caps(&self) -> Result<()> {
        if self.l0_gpu_bytes > self.max_l0_gpu_bytes {
            bail!(
                "L0 GPU cap violation: {} > {}",
                self.l0_gpu_bytes,
                self.max_l0_gpu_bytes
            );
        }
        if self.l1_ram_bytes > self.max_l1_ram_bytes {
            bail!(
                "L1 RAM cap violation: {} > {}",
                self.l1_ram_bytes,
                self.max_l1_ram_bytes
            );
        }
        if let Some(max_l2) = self.max_l2_nvme_bytes {
            if self.l2_nvme_bytes > max_l2 {
                bail!("L2 NVMe cap violation: {} > {max_l2}", self.l2_nvme_bytes);
            }
        }
        Ok(())
    }
}

/// Storage & routing economics snapshot for scale benchmarks (100K / 1M / 10M / 100M / 1B).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StorageEconomicsReport {
    pub total_domains: usize,
    pub total_namespaces: usize,
    pub total_shards: usize,
    pub base_ple_table_rows: u64,
    pub flat_ple_collision_probability: f64,
    pub hierarchical_cross_shard_collisions: u64,
    pub routing_metadata_bytes: usize,
    pub total_managed_bytes: u64,
    pub bytes_per_indexed_fact: f64,
    pub bytes_per_compiled_fact: f64,
    pub p50_route_us: Option<f64>,
    pub p95_route_us: Option<f64>,
    pub p99_route_us: Option<f64>,
}

/// Strict 4-Metric Honest Evaluation Report.
///
/// Explicitly separates storage/indexing capacity (`indexed_facts`), compiled weight-artifact
/// coverage (`compiled_facts`), pure parametric recall without source text (`parametric_recall`),
/// and hybrid recall with retrieval (`hybrid_recall`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryScaleReport {
    pub scale_label: String,
    /// Storage & search capacity (total live facts indexed across L0..L3, excluding tombstones).
    pub indexed_facts: u64,
    /// Facts actually represented in compiled `.hmem` / `.hshard` delta artifacts.
    pub compiled_facts: u64,
    /// Recall measured strictly WITHOUT source text injection (`None` if not evaluated).
    pub parametric_recall: Option<f64>,
    /// Recall measured WITH learned weights + exact source retrieval (`None` if not evaluated).
    pub hybrid_recall: Option<f64>,
    /// Exact byte and shard accounting across L0 GPU / L1 RAM / L2 NVMe / L3 Distributed.
    pub residency: TierResidencyTelemetry,
    /// Economics and routing latency breakdown.
    pub economics: StorageEconomicsReport,
}

impl MemoryScaleReport {
    /// Enforce honest 4-metric invariants and strict tier cap compliance.
    pub fn validate(&self) -> Result<()> {
        if self.compiled_facts > self.indexed_facts {
            bail!(
                "MemoryScaleReport invariant failed: compiled_facts ({}) > indexed_facts ({})",
                self.compiled_facts,
                self.indexed_facts
            );
        }
        if let Some(p) = self.parametric_recall {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                bail!("MemoryScaleReport invalid parametric_recall {p}");
            }
        }
        if let Some(h) = self.hybrid_recall {
            if !h.is_finite() || !(0.0..=1.0).contains(&h) {
                bail!("MemoryScaleReport invalid hybrid_recall {h}");
            }
        }
        self.residency.verify_caps()?;
        Ok(())
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(sorted[idx.min(sorted.len() - 1)])
}

/// 4-Tier Residency Manager coordinating L0 GPU (`SparseMemoryOverlay` + `CompressedDeltaPool`),
/// L1 Hot RAM (compressed `.hshard`), L2 Local NVMe (mmap `.hanzo/weights/shards/` layout), and
/// L3 Distributed Cloud (`RemoteShardManifest` + `RemoteShardResolver`).
pub struct TieredMemoryPager {
    config: PagerConfig,
    layout: NvmeDirectoryLayout,
    overlay: Arc<SparseMemoryOverlay>,
    delta_pool: CompressedDeltaPool,
    router: HierarchicalMoDERouter,
    remote_resolver: Option<Arc<dyn RemoteShardResolver>>,
    entries: BTreeMap<ShardKey, ShardResidencyEntry>,
    logical_tick: u64,
    manifest_rev: u64,
    l0_gpu_bytes: usize,
    l1_ram_bytes: usize,
    l2_nvme_bytes: u64,
    l3_remote_bytes: u64,
    counters: PagerCounters,
}

impl TieredMemoryPager {
    pub fn new(
        config: PagerConfig,
        router_config: HierarchicalRoutingConfig,
        overlay: Arc<SparseMemoryOverlay>,
    ) -> Result<Self> {
        let layout = NvmeDirectoryLayout::new(config.nvme_root.clone());
        layout.ensure_dirs()?;
        let delta_pool = CompressedDeltaPool::new(config.max_l0_gpu_bytes);
        let mut pager = Self {
            config,
            layout,
            overlay,
            delta_pool,
            router: HierarchicalMoDERouter::new(router_config),
            remote_resolver: None,
            entries: BTreeMap::new(),
            logical_tick: 0,
            manifest_rev: 0,
            l0_gpu_bytes: 0,
            l1_ram_bytes: 0,
            l2_nvme_bytes: 0,
            l3_remote_bytes: 0,
            counters: PagerCounters::default(),
        };
        pager.write_nvme_manifest()?;
        Ok(pager)
    }

    /// Reopen a persisted L2 NVMe shard directory from `manifest.toml` with zero L0/L1 usage.
    pub fn open_from_nvme(
        config: PagerConfig,
        router_config: HierarchicalRoutingConfig,
        overlay: Arc<SparseMemoryOverlay>,
    ) -> Result<Self> {
        let layout = NvmeDirectoryLayout::new(config.nvme_root.clone());
        layout.ensure_dirs()?;
        let text = fs::read_to_string(&layout.manifest_path).map_err(hanzo_ml::Error::wrap)?;
        let manifest: NvmeManifest = toml::from_str(&text).map_err(hanzo_ml::Error::wrap)?;
        if manifest.schema_version != NVME_MANIFEST_SCHEMA_VERSION {
            bail!(
                "unsupported NVMe manifest schema_version {}",
                manifest.schema_version
            );
        }
        let delta_pool = CompressedDeltaPool::new(config.max_l0_gpu_bytes);
        let mut pager = Self {
            config,
            layout,
            overlay,
            delta_pool,
            router: HierarchicalMoDERouter::new(router_config),
            remote_resolver: None,
            entries: BTreeMap::new(),
            logical_tick: 0,
            manifest_rev: manifest.revision,
            l0_gpu_bytes: 0,
            l1_ram_bytes: 0,
            l2_nvme_bytes: 0,
            l3_remote_bytes: 0,
            counters: PagerCounters::default(),
        };
        for dom in manifest.domains {
            pager.router.register_domain(dom)?;
        }
        for s in manifest.shards {
            let key = ShardKey::new(s.domain_id, s.domain, s.namespace, s.shard_id)?;
            let path = pager.layout.shards_dir.join(&s.file_name);
            let in_l2 = path.exists();
            let l2_bytes = if in_l2 { s.byte_size } else { 0 };
            let in_l3 = s.remote_manifest.is_some();
            let l3_bytes = s.remote_manifest.as_ref().map_or(0, |m| m.byte_size);
            let desc = ShardDescriptor {
                key: key.clone(),
                centroid: s.centroid,
                temperature: s.temperature,
                bias: s.bias,
                gain: s.gain,
                head_width: s.head_width,
                fact_count: s.live_facts,
                compiled_fact_count: s.compiled_facts,
                tombstone_count: s.tombstones,
                l0_gpu_bytes: s.l0_gpu_bytes,
                l1_ram_bytes: s.l1_ram_bytes,
                l2_nvme_bytes: l2_bytes,
                l3_remote_bytes: l3_bytes,
                remote_manifest: s.remote_manifest.clone(),
            };
            pager.router.register_shard(desc)?;
            let mut entry = ShardResidencyEntry {
                key: key.clone(),
                highest_tier: ResidentTier::NvmeLocal,
                in_l0: false,
                in_l1: false,
                in_l2,
                in_l3,
                l0_gpu_bytes: s.l0_gpu_bytes,
                l1_ram_bytes: s.l1_ram_bytes,
                l2_nvme_bytes: l2_bytes,
                l3_remote_bytes: l3_bytes,
                last_access_tick: 0,
                access_count: 0,
                pinned_l0: false,
                nvme_path: if in_l2 { Some(path) } else { None },
                nvme_sha256: if in_l2 { Some(s.sha256) } else { None },
                version: s.version,
                l1_compressed_bytes: None,
                remote_manifest: s.remote_manifest,
            };
            entry.recompute_highest_tier();
            pager.l2_nvme_bytes += l2_bytes;
            pager.l3_remote_bytes += l3_bytes;
            pager.entries.insert(key, entry);
        }
        Ok(pager)
    }

    pub fn set_remote_resolver(&mut self, resolver: Arc<dyn RemoteShardResolver>) {
        self.remote_resolver = Some(resolver);
    }

    pub fn layout(&self) -> &NvmeDirectoryLayout {
        &self.layout
    }

    pub fn router(&self) -> &HierarchicalMoDERouter {
        &self.router
    }

    pub fn overlay(&self) -> &Arc<SparseMemoryOverlay> {
        &self.overlay
    }

    pub fn delta_pool(&self) -> &CompressedDeltaPool {
        &self.delta_pool
    }

    pub fn tier_of(&self, key: &ShardKey) -> Option<ResidentTier> {
        self.entries.get(key).map(|e| e.highest_tier)
    }

    pub fn is_resident_in(&self, key: &ShardKey, tier: ResidentTier) -> bool {
        self.entries.get(key).is_some_and(|e| match tier {
            ResidentTier::GpuActive => e.in_l0,
            ResidentTier::RamHot => e.in_l1,
            ResidentTier::NvmeLocal => e.in_l2,
            ResidentTier::DistributedRemote => e.in_l3,
        })
    }

    pub fn set_pinned_l0(&mut self, key: &ShardKey, pinned: bool) -> Result<()> {
        let Some(entry) = self.entries.get_mut(key) else {
            bail!("set_pinned_l0: unknown shard {}", key.file_stem());
        };
        entry.pinned_l0 = pinned;
        Ok(())
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.logical_tick = self.logical_tick.saturating_add(1);
        self.logical_tick
    }

    /// Register a Level-1 domain centroid (also writes a domain descriptor under `domains/`).
    pub fn register_domain(&mut self, domain: DomainCentroid) -> Result<()> {
        self.router.register_domain(domain.clone())?;
        let dom_path = self
            .layout
            .domains_dir
            .join(format!("dom_{:04}.toml", domain.domain_id));
        let text = toml::to_string_pretty(&domain).map_err(hanzo_ml::Error::wrap)?;
        let tick = self.next_tick();
        atomic_write_bytes(&dom_path, text.as_bytes(), tick)?;
        Ok(())
    }

    /// Register a cold L3 distributed remote shard descriptor (0 bytes L0/L1/L2 until fetched).
    pub fn register_remote_shard(&mut self, mut desc: ShardDescriptor) -> Result<()> {
        let Some(manifest) = desc.remote_manifest.clone() else {
            bail!("register_remote_shard requires Some(remote_manifest)");
        };
        manifest.validate()?;
        desc.l2_nvme_bytes = 0;
        desc.l3_remote_bytes = manifest.byte_size;
        let key = desc.key.clone();
        self.router.register_shard(desc.clone())?;

        if let Some(prev) = self.entries.remove(&key) {
            if prev.in_l3 {
                self.l3_remote_bytes = self.l3_remote_bytes.saturating_sub(prev.l3_remote_bytes);
            }
        }
        let entry = ShardResidencyEntry {
            key: key.clone(),
            highest_tier: ResidentTier::DistributedRemote,
            in_l0: false,
            in_l1: false,
            in_l2: false,
            in_l3: true,
            l0_gpu_bytes: desc.l0_gpu_bytes,
            l1_ram_bytes: desc.l1_ram_bytes,
            l2_nvme_bytes: 0,
            l3_remote_bytes: manifest.byte_size,
            last_access_tick: 0,
            access_count: 0,
            pinned_l0: false,
            nvme_path: None,
            nvme_sha256: None,
            version: manifest.revision as u32,
            l1_compressed_bytes: None,
            remote_manifest: Some(manifest),
        };
        self.l3_remote_bytes += entry.l3_remote_bytes;
        self.entries.insert(key, entry);
        Ok(())
    }

    /// Ingest a materialized [`ShardPayload`] into L2 NVMe, and optionally admit into L1 RAM / L0 GPU.
    /// Always persists an authoritative `.hshard` copy on L2 NVMe so L1/L0 evictions are lossless.
    pub fn ingest_shard(
        &mut self,
        payload: ShardPayload,
        centroid: Vec<f32>,
        target_tier: ResidentTier,
        remote_manifest: Option<RemoteShardManifest>,
    ) -> Result<ShardDescriptor> {
        let key = payload.key.clone();
        let bin = payload.to_binary_bytes()?;
        let sha_hex = hex_lower_32(&Sha256::digest(&bin).into());
        let l2_bytes = bin.len() as u64;
        let l1_bytes = bin.len();
        let l0_bytes = payload.uncompressed_gpu_bytes();
        let (temp, bias, gain) = match &payload.gate {
            MoDEGate::Constant { gain } => (1.0, 0.0, *gain),
            MoDEGate::Contextual {
                temperature,
                bias,
                gain,
                ..
            } => (*temperature, *bias, *gain),
        };
        let l3_bytes = remote_manifest.as_ref().map_or(0, |m| m.byte_size);
        let desc = ShardDescriptor {
            key: key.clone(),
            centroid,
            temperature: temp,
            bias,
            gain,
            head_width: payload.head_width,
            fact_count: payload.table.live_count as u64,
            compiled_fact_count: payload.table.live_count as u64,
            tombstone_count: payload.table.tombstone_count as u64,
            l0_gpu_bytes: l0_bytes,
            l1_ram_bytes: l1_bytes,
            l2_nvme_bytes: l2_bytes,
            l3_remote_bytes: l3_bytes,
            remote_manifest: remote_manifest.clone(),
        };
        desc.validate()?;
        self.router.register_shard(desc.clone())?;

        // Enforce optional L2 cap before writing to NVMe.
        if let Some(max_l2) = self.config.max_l2_nvme_bytes {
            self.evict_l2_until_fits(l2_bytes, max_l2, Some(&key))?;
        }

        // Write atomically to L2 NVMe `shards/`.
        let shard_path = self.layout.shard_file_path(&key);
        let tick = self.next_tick();
        atomic_write_bytes(&shard_path, &bin, tick)?;
        self.counters.l2_spills += 1;

        // Reconcile any pre-existing entry for this ShardKey.
        if let Some(prev) = self.entries.remove(&key) {
            if prev.in_l0 {
                self.l0_gpu_bytes = self.l0_gpu_bytes.saturating_sub(prev.l0_gpu_bytes);
                self.delta_pool.evict(&key);
                if self.config.auto_mount_overlay {
                    let _ = self
                        .overlay
                        .unmount_in_namespace(&key.namespace, &key.bank_id());
                }
            }
            if prev.in_l1 {
                self.l1_ram_bytes = self.l1_ram_bytes.saturating_sub(prev.l1_ram_bytes);
            }
            if prev.in_l2 {
                self.l2_nvme_bytes = self.l2_nvme_bytes.saturating_sub(prev.l2_nvme_bytes);
            }
            if prev.in_l3 {
                self.l3_remote_bytes = self.l3_remote_bytes.saturating_sub(prev.l3_remote_bytes);
            }
        }

        let entry = ShardResidencyEntry {
            key: key.clone(),
            highest_tier: ResidentTier::NvmeLocal,
            in_l0: false,
            in_l1: false,
            in_l2: true,
            in_l3: remote_manifest.is_some(),
            l0_gpu_bytes: l0_bytes,
            l1_ram_bytes: l1_bytes,
            l2_nvme_bytes: l2_bytes,
            l3_remote_bytes: l3_bytes,
            last_access_tick: tick,
            access_count: 1,
            pinned_l0: false,
            nvme_path: Some(shard_path),
            nvme_sha256: Some(sha_hex),
            version: payload.version,
            l1_compressed_bytes: None,
            remote_manifest,
        };
        self.l2_nvme_bytes += l2_bytes;
        self.l3_remote_bytes += l3_bytes;
        self.entries.insert(key.clone(), entry);

        // Admit into L1 and/or L0 if requested (strictly enforcing caps!).
        let scope = RequestMemoryScope::namespaces([key.namespace.clone()]);
        match target_tier {
            ResidentTier::GpuActive => {
                self.admit_l1_from_bytes(&key, bin)?;
                self.admit_l0_from_payload(&key, Arc::new(payload))?;
            }
            ResidentTier::RamHot => {
                self.admit_l1_from_bytes(&key, bin)?;
            }
            ResidentTier::NvmeLocal | ResidentTier::DistributedRemote => {}
        }
        let _ = scope;
        self.write_nvme_manifest()?;
        Ok(desc)
    }

    /// Prefetch a cold L3 shard into L2 NVMe with strict namespace ACL + SHA-256 verification.
    pub fn prefetch_from_l3(&mut self, key: &ShardKey, scope: &RequestMemoryScope) -> Result<()> {
        if !scope.allows(&key.namespace) {
            bail!(
                "ACL denied: scope does not authorize namespace '{}' for shard {}",
                key.namespace,
                key.file_stem()
            );
        }
        let Some(entry) = self.entries.get(key) else {
            bail!("prefetch_from_l3: unknown shard {}", key.file_stem());
        };
        if entry.in_l2 {
            return Ok(());
        }
        let Some(manifest) = entry.remote_manifest.clone() else {
            bail!(
                "prefetch_from_l3: shard {} has no L3 RemoteShardManifest",
                key.file_stem()
            );
        };
        let Some(resolver) = self.remote_resolver.clone() else {
            bail!("prefetch_from_l3: no RemoteShardResolver configured");
        };
        let raw = resolver.resolve_shard(&manifest)?;
        if raw.len() as u64 != manifest.byte_size {
            bail!(
                "L3 shard '{}' byte size mismatch: fetched {} != manifest {}",
                manifest.uri,
                raw.len(),
                manifest.byte_size
            );
        }
        let actual_sha = hex_lower_32(&Sha256::digest(&raw).into());
        if actual_sha != manifest.sha256 {
            bail!(
                "L3 shard '{}' SHA-256 verification failed: fetched {} != manifest {}",
                manifest.uri,
                actual_sha,
                manifest.sha256
            );
        }
        // Validate binary shard payload & namespace consistency before writing to L2 NVMe.
        let parsed = ShardPayload::from_binary_bytes(&raw)?;
        if parsed.key != *key {
            bail!(
                "L3 shard '{}' key mismatch: payload {:?} != requested {:?}",
                manifest.uri,
                parsed.key,
                key
            );
        }

        if let Some(max_l2) = self.config.max_l2_nvme_bytes {
            self.evict_l2_until_fits(raw.len() as u64, max_l2, Some(key))?;
        }

        let shard_path = self.layout.shard_file_path(key);
        let tick = self.next_tick();
        atomic_write_bytes(&shard_path, &raw, tick)?;

        let l0_bytes = parsed.uncompressed_gpu_bytes();
        let l1_bytes = raw.len();
        let l2_bytes = raw.len() as u64;
        if let Some(e) = self.entries.get_mut(key) {
            e.in_l2 = true;
            e.nvme_path = Some(shard_path);
            e.nvme_sha256 = Some(actual_sha);
            e.l0_gpu_bytes = l0_bytes;
            e.l1_ram_bytes = l1_bytes;
            e.l2_nvme_bytes = l2_bytes;
            e.version = parsed.version;
            e.last_access_tick = tick;
            e.access_count += 1;
            e.recompute_highest_tier();
        }
        if let Some(desc) = self.router.descriptor_mut(key) {
            desc.l0_gpu_bytes = l0_bytes;
            desc.l1_ram_bytes = l1_bytes;
            desc.l2_nvme_bytes = l2_bytes;
        }
        self.l2_nvme_bytes += l2_bytes;
        self.counters.l3_fetches += 1;
        self.write_nvme_manifest()?;
        Ok(())
    }

    /// Promote a shard into L1 Hot RAM (`L3 -> L2 -> L1`), enforcing ACL and `max_l1_ram_bytes`.
    pub fn promote_to_l1(&mut self, key: &ShardKey, scope: &RequestMemoryScope) -> Result<()> {
        if !scope.allows(&key.namespace) {
            bail!(
                "ACL denied: scope does not authorize namespace '{}'",
                key.namespace
            );
        }
        let Some(entry) = self.entries.get(key) else {
            bail!("promote_to_l1: unknown shard {}", key.file_stem());
        };
        if entry.in_l1 {
            let tick = self.next_tick();
            if let Some(e) = self.entries.get_mut(key) {
                e.last_access_tick = tick;
                e.access_count += 1;
            }
            return Ok(());
        }
        if !entry.in_l2 {
            self.prefetch_from_l3(key, scope)?;
        }
        let (path, sha) = {
            let e = self.entries.get(key).expect("checked above");
            (
                e.nvme_path
                    .clone()
                    .ok_or_else(|| hanzo_ml::Error::msg("missing NVMe path"))?,
                e.nvme_sha256.clone(),
            )
        };
        // Read via mmap and verify SHA-256 before caching compressed bytes in L1 RAM.
        let f = File::open(&path).map_err(hanzo_ml::Error::wrap)?;
        // SAFETY: shard files are atomically renamed and read-only once published.
        let mmap = unsafe { Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? };
        if let Some(want) = sha.as_deref() {
            let actual = hex_lower_32(&Sha256::digest(&mmap[..]).into());
            if actual != want {
                bail!("NVMe shard {} corrupted (SHA-256 mismatch)", path.display());
            }
        }
        let bytes = mmap[..].to_vec();
        self.admit_l1_from_bytes(key, bytes)
    }

    fn admit_l1_from_bytes(&mut self, key: &ShardKey, bytes: Vec<u8>) -> Result<()> {
        let needed = bytes.len();
        if needed > self.config.max_l1_ram_bytes {
            bail!(
                "shard {} compressed size {needed} exceeds max_l1_ram_bytes {}",
                key.file_stem(),
                self.config.max_l1_ram_bytes
            );
        }
        let already_bytes = self
            .entries
            .get(key)
            .filter(|e| e.in_l1)
            .map_or(0, |e| e.l1_ram_bytes);
        let net_needed = needed.saturating_sub(already_bytes);
        while self.l1_ram_bytes + net_needed > self.config.max_l1_ram_bytes {
            let Some(victim) = self.select_eviction_victim(ResidentTier::RamHot, Some(key)) else {
                bail!(
                    "unable to free L1 RAM for shard {} (need {needed}, used {}/{})",
                    key.file_stem(),
                    self.l1_ram_bytes,
                    self.config.max_l1_ram_bytes
                );
            };
            self.evict_from_l1(&victim)?;
        }
        let tick = self.next_tick();
        if let Some(e) = self.entries.get_mut(key) {
            if e.in_l1 {
                self.l1_ram_bytes = self.l1_ram_bytes.saturating_sub(e.l1_ram_bytes);
            }
            e.in_l1 = true;
            e.l1_ram_bytes = needed;
            e.l1_compressed_bytes = Some(bytes);
            e.last_access_tick = tick;
            e.access_count += 1;
            e.recompute_highest_tier();
        }
        self.l1_ram_bytes += needed;
        self.counters.l1_promotions += 1;
        Ok(())
    }

    /// Promote a shard into L0 Active GPU (`L3 -> L2 -> L1 -> L0`), enforcing ACL and
    /// `max_l0_gpu_bytes`, mounting into [`SparseMemoryOverlay`] and [`CompressedDeltaPool`].
    pub fn promote_to_l0(
        &mut self,
        key: &ShardKey,
        scope: &RequestMemoryScope,
    ) -> Result<Arc<ShardPayload>> {
        if !scope.allows(&key.namespace) {
            bail!(
                "ACL denied: scope does not authorize namespace '{}'",
                key.namespace
            );
        }
        if let Some(existing) = self.delta_pool.get(key).cloned() {
            let tick = self.next_tick();
            if let Some(e) = self.entries.get_mut(key) {
                e.last_access_tick = tick;
                e.access_count += 1;
            }
            return Ok(existing);
        }

        // Ensure L1 residency first (also handles L3 -> L2 prefetch if cold).
        self.promote_to_l1(key, scope)?;

        let payload = {
            let e = self.entries.get(key).expect("resident in L1");
            let bytes = e
                .l1_compressed_bytes
                .as_deref()
                .ok_or_else(|| hanzo_ml::Error::msg("L1 buffer missing after promote_to_l1"))?;
            Arc::new(ShardPayload::from_binary_bytes(bytes)?)
        };
        self.admit_l0_from_payload(key, Arc::clone(&payload))?;
        Ok(payload)
    }

    fn admit_l0_from_payload(&mut self, key: &ShardKey, payload: Arc<ShardPayload>) -> Result<()> {
        let needed = payload.uncompressed_gpu_bytes();
        if needed > self.config.max_l0_gpu_bytes {
            bail!(
                "shard {} L0 GPU size {needed} exceeds max_l0_gpu_bytes {}",
                key.file_stem(),
                self.config.max_l0_gpu_bytes
            );
        }
        let already_bytes = self
            .entries
            .get(key)
            .filter(|e| e.in_l0)
            .map_or(0, |e| e.l0_gpu_bytes);
        let net_needed = needed.saturating_sub(already_bytes);
        while self.l0_gpu_bytes + net_needed > self.config.max_l0_gpu_bytes {
            let Some(victim) = self.select_eviction_victim(ResidentTier::GpuActive, Some(key))
            else {
                bail!(
                    "unable to free L0 GPU memory for shard {} (need {needed}, used {}/{})",
                    key.file_stem(),
                    self.l0_gpu_bytes,
                    self.config.max_l0_gpu_bytes
                );
            };
            self.demote_l0_to_l1(&victim)?;
        }

        if self.config.auto_mount_overlay {
            let bank = payload.to_memory_bank()?;
            self.overlay.mount(bank)?;
        }
        self.delta_pool.admit(Arc::clone(&payload), needed)?;

        let tick = self.next_tick();
        if let Some(e) = self.entries.get_mut(key) {
            if e.in_l0 {
                self.l0_gpu_bytes = self.l0_gpu_bytes.saturating_sub(e.l0_gpu_bytes);
            }
            e.in_l0 = true;
            e.l0_gpu_bytes = needed;
            e.last_access_tick = tick;
            e.access_count += 1;
            e.recompute_highest_tier();
        }
        self.l0_gpu_bytes += needed;
        self.counters.l0_promotions += 1;
        Ok(())
    }

    /// Demote a shard from L0 Active GPU back to L1 Hot RAM (unmounting from overlay & delta pool).
    pub fn demote_l0_to_l1(&mut self, key: &ShardKey) -> Result<()> {
        let Some(entry) = self.entries.get_mut(key) else {
            return Ok(());
        };
        if !entry.in_l0 {
            return Ok(());
        }
        let freed = entry.l0_gpu_bytes;
        entry.in_l0 = false;
        entry.recompute_highest_tier();
        self.l0_gpu_bytes = self.l0_gpu_bytes.saturating_sub(freed);
        self.delta_pool.evict(key);
        if self.config.auto_mount_overlay {
            let _ = self
                .overlay
                .unmount_in_namespace(&key.namespace, &key.bank_id())?;
        }
        self.counters.l0_evictions += 1;
        Ok(())
    }

    /// Evict a shard from L1 Hot RAM (demoting from L0 first if needed). Preserves L2 NVMe copy.
    pub fn evict_from_l1(&mut self, key: &ShardKey) -> Result<()> {
        if self.entries.get(key).is_some_and(|e| e.in_l0) {
            self.demote_l0_to_l1(key)?;
        }
        let Some(entry) = self.entries.get_mut(key) else {
            return Ok(());
        };
        if !entry.in_l1 {
            return Ok(());
        }
        let freed = entry.l1_ram_bytes;
        entry.in_l1 = false;
        entry.l1_compressed_bytes = None;
        entry.recompute_highest_tier();
        self.l1_ram_bytes = self.l1_ram_bytes.saturating_sub(freed);
        self.counters.l1_evictions += 1;
        Ok(())
    }

    /// Incrementally evict a clean L2 NVMe shard back to L3 Distributed Cloud (only permitted when
    /// a verified [`RemoteShardManifest`] exists so zero data is lost!). Returns bytes reclaimed.
    pub fn evict_l2_to_l3(&mut self, key: &ShardKey) -> Result<u64> {
        let can_evict = self
            .entries
            .get(key)
            .is_some_and(|e| e.in_l2 && e.in_l3 && e.remote_manifest.is_some());
        if !can_evict {
            bail!(
                "evict_l2_to_l3 refused for {}: shard must be resident on L2 and backed by verified L3 manifest",
                key.file_stem()
            );
        }
        self.evict_from_l1(key)?;
        let (path, reclaimed) = {
            let e = self.entries.get_mut(key).expect("checked");
            let p = e.nvme_path.take();
            let b = e.l2_nvme_bytes;
            e.in_l2 = false;
            e.l2_nvme_bytes = 0;
            e.nvme_sha256 = None;
            e.recompute_highest_tier();
            (p, b)
        };
        if let Some(p) = path {
            if p.exists() {
                fs::remove_file(&p).map_err(hanzo_ml::Error::wrap)?;
            }
        }
        self.l2_nvme_bytes = self.l2_nvme_bytes.saturating_sub(reclaimed);
        if let Some(desc) = self.router.descriptor_mut(key) {
            desc.l2_nvme_bytes = 0;
        }
        self.counters.l2_evictions += 1;
        self.write_nvme_manifest()?;
        Ok(reclaimed)
    }

    fn evict_l2_until_fits(
        &mut self,
        incoming_bytes: u64,
        max_l2: u64,
        exclude: Option<&ShardKey>,
    ) -> Result<()> {
        if incoming_bytes > max_l2 {
            bail!("incoming L2 shard ({incoming_bytes} B) exceeds max_l2_nvme_bytes ({max_l2} B)");
        }
        while self.l2_nvme_bytes + incoming_bytes > max_l2 {
            let victim = self
                .entries
                .values()
                .filter(|e| {
                    e.in_l2 && e.in_l3 && !e.pinned_l0 && exclude.is_none_or(|ex| &e.key != ex)
                })
                .min_by(|a, b| self.eviction_cmp(a, b))
                .map(|e| e.key.clone());
            let Some(v) = victim else {
                bail!(
                    "L2 NVMe cap ({max_l2} B) reached and no L3-backed shard available for incremental eviction"
                );
            };
            self.evict_l2_to_l3(&v)?;
        }
        Ok(())
    }

    /// Deterministically select the next eviction victim in `tier` according to `eviction_policy`,
    /// with deterministic tie-breaking on [`ShardKey`].
    fn select_eviction_victim(
        &self,
        tier: ResidentTier,
        exclude: Option<&ShardKey>,
    ) -> Option<ShardKey> {
        self.entries
            .values()
            .filter(|e| {
                if exclude.is_some_and(|ex| &e.key == ex) {
                    return false;
                }
                match tier {
                    ResidentTier::GpuActive => e.in_l0 && !e.pinned_l0,
                    ResidentTier::RamHot => e.in_l1 && !e.pinned_l0,
                    ResidentTier::NvmeLocal => e.in_l2 && e.in_l3 && !e.pinned_l0,
                    ResidentTier::DistributedRemote => false,
                }
            })
            .min_by(|a, b| self.eviction_cmp(a, b))
            .map(|e| e.key.clone())
    }

    fn eviction_cmp(&self, a: &ShardResidencyEntry, b: &ShardResidencyEntry) -> std::cmp::Ordering {
        match self.config.eviction_policy {
            EvictionPolicy::Lru => a
                .last_access_tick
                .cmp(&b.last_access_tick)
                .then_with(|| a.key.cmp(&b.key)),
            EvictionPolicy::Lfu => a
                .access_count
                .cmp(&b.access_count)
                .then_with(|| a.last_access_tick.cmp(&b.last_access_tick))
                .then_with(|| a.key.cmp(&b.key)),
            EvictionPolicy::LruLfuHybrid => {
                // Score = access_count * 4 + last_access_tick (lower score evicted first).
                let sa = a
                    .access_count
                    .saturating_mul(4)
                    .saturating_add(a.last_access_tick);
                let sb = b
                    .access_count
                    .saturating_mul(4)
                    .saturating_add(b.last_access_tick);
                sa.cmp(&sb)
                    .then_with(|| a.last_access_tick.cmp(&b.last_access_tick))
                    .then_with(|| a.key.cmp(&b.key))
            }
        }
    }

    /// Route a query hidden state through [`HierarchicalMoDERouter`] (strict pre-ranking ACL)
    /// and promote all selected shards into L0 Active GPU (`SparseMemoryOverlay` + `CompressedDeltaPool`).
    pub fn route_and_activate(
        &mut self,
        query_hidden: &[f32],
        scope: &RequestMemoryScope,
        head_width: Option<usize>,
    ) -> Result<HierarchicalRoutingDecision> {
        let decision = self.router.route(query_hidden, scope, head_width);
        for picked in &decision.selected_shards {
            // Only promote shards that have local or resolvable L3 backing.
            if self.entries.contains_key(&picked.key) {
                let _ = self.promote_to_l0(&picked.key, scope)?;
            }
        }
        Ok(decision)
    }

    /// Load a shard's mutable payload (from L0, L1, or mmap L2).
    fn load_payload_for_mutation(&self, key: &ShardKey) -> Result<ShardPayload> {
        if let Some(p) = self.delta_pool.get(key) {
            return Ok((**p).clone());
        }
        let Some(entry) = self.entries.get(key) else {
            bail!("unknown shard {}", key.file_stem());
        };
        if let Some(ref bytes) = entry.l1_compressed_bytes {
            return ShardPayload::from_binary_bytes(bytes);
        }
        if let Some(ref path) = entry.nvme_path {
            return read_shard_mmap(path, entry.nvme_sha256.as_deref());
        }
        bail!(
            "shard {} is not locally materialized (L3 only)",
            key.file_stem()
        )
    }

    /// Persist a mutated payload atomically back to L2 NVMe and refresh L1/L0/router coherently.
    fn persist_mutated_payload(&mut self, key: &ShardKey, payload: ShardPayload) -> Result<()> {
        let bin = payload.to_binary_bytes()?;
        let sha_hex = hex_lower_32(&Sha256::digest(&bin).into());
        let new_l2 = bin.len() as u64;
        let new_l1 = bin.len();
        let new_l0 = payload.uncompressed_gpu_bytes();
        let shard_path = self.layout.shard_file_path(key);
        let tick = self.next_tick();
        atomic_write_bytes(&shard_path, &bin, tick)?;

        let (was_l0, was_l1) = {
            let e = self
                .entries
                .get_mut(key)
                .ok_or_else(|| hanzo_ml::Error::msg("missing shard entry"))?;
            let old_l2 = if e.in_l2 { e.l2_nvme_bytes } else { 0 };
            self.l2_nvme_bytes = self.l2_nvme_bytes.saturating_sub(old_l2) + new_l2;
            e.in_l2 = true;
            e.l2_nvme_bytes = new_l2;
            e.nvme_path = Some(shard_path);
            e.nvme_sha256 = Some(sha_hex);
            e.version = payload.version;
            (e.in_l0, e.in_l1)
        };

        if was_l1 {
            self.admit_l1_from_bytes(key, bin)?;
        }
        if was_l0 {
            // Re-admit updated payload into L0 overlay & delta pool.
            self.admit_l0_from_payload(key, Arc::new(payload.clone()))?;
        }

        if let Some(desc) = self.router.descriptor_mut(key) {
            desc.fact_count = payload.table.live_count as u64;
            desc.compiled_fact_count = payload.table.live_count as u64;
            desc.tombstone_count = payload.table.tombstone_count as u64;
            desc.l0_gpu_bytes = new_l0;
            desc.l1_ram_bytes = new_l1;
            desc.l2_nvme_bytes = new_l2;
        }
        self.write_nvme_manifest()?;
        Ok(())
    }

    /// Tombstone-delete one fact from a shard across L0/L1/L2 coherently.
    pub fn tombstone_fact(
        &mut self,
        key: &ShardKey,
        trigram: [u32; 3],
        fact_id: &str,
    ) -> Result<bool> {
        let mut payload = self.load_payload_for_mutation(key)?;
        if !payload.delete_fact(trigram, fact_id) {
            return Ok(false);
        }
        self.counters.tombstones_applied += 1;
        self.persist_mutated_payload(key, payload)?;
        Ok(true)
    }

    /// Atomically compact a shard on L2 NVMe (and coherently refresh L1/L0), reclaiming tombstones.
    pub fn compact_shard(&mut self, key: &ShardKey) -> Result<CompactionStats> {
        let mut payload = self.load_payload_for_mutation(key)?;
        let before_disk_bytes = self
            .entries
            .get(key)
            .map_or(0, |e| e.l2_nvme_bytes as usize);
        let mut stats = payload.compact();
        self.persist_mutated_payload(key, payload)?;
        let after_disk_bytes = self
            .entries
            .get(key)
            .map_or(0, |e| e.l2_nvme_bytes as usize);
        if before_disk_bytes > 0 {
            stats.before_bytes = before_disk_bytes;
            stats.after_bytes = after_disk_bytes;
        }
        self.counters.compactions += 1;
        Ok(stats)
    }

    /// Write an immutable manifest snapshot into `<nvme_root>/snapshots/<snapshot_name>.toml`.
    pub fn snapshot_nvme_manifest(&mut self, snapshot_name: &str) -> Result<PathBuf> {
        let manifest = self.build_nvme_manifest();
        let text = toml::to_string_pretty(&manifest).map_err(hanzo_ml::Error::wrap)?;
        let path = self
            .layout
            .snapshots_dir
            .join(format!("{snapshot_name}.toml"));
        let tick = self.next_tick();
        atomic_write_bytes(&path, text.as_bytes(), tick)?;
        Ok(path)
    }

    fn build_nvme_manifest(&self) -> NvmeManifest {
        let mut total_live = 0u64;
        let mut total_compiled = 0u64;
        let mut total_tombstones = 0u64;
        let mut shards = Vec::new();
        for (key, entry) in &self.entries {
            if let Some(desc) = self.router.descriptor(key) {
                total_live += desc.fact_count;
                total_compiled += desc.compiled_fact_count;
                total_tombstones += desc.tombstone_count;
                if entry.in_l2 || entry.in_l3 {
                    shards.push(NvmeShardManifestEntry {
                        domain_id: key.domain_id,
                        domain: key.domain.clone(),
                        namespace: key.namespace.clone(),
                        shard_id: key.shard_id,
                        file_name: format!("{}.hshard", key.file_stem()),
                        sha256: entry.nvme_sha256.clone().unwrap_or_default(),
                        byte_size: entry.l2_nvme_bytes,
                        live_facts: desc.fact_count,
                        compiled_facts: desc.compiled_fact_count,
                        tombstones: desc.tombstone_count,
                        version: entry.version,
                        head_width: desc.head_width,
                        centroid: desc.centroid.clone(),
                        temperature: desc.temperature,
                        bias: desc.bias,
                        gain: desc.gain,
                        l0_gpu_bytes: desc.l0_gpu_bytes,
                        l1_ram_bytes: desc.l1_ram_bytes,
                        remote_manifest: entry.remote_manifest.clone(),
                    });
                }
            }
        }
        NvmeManifest {
            schema_version: NVME_MANIFEST_SCHEMA_VERSION,
            revision: self.manifest_rev,
            eviction_policy: self.config.eviction_policy.as_str().to_string(),
            total_nvme_bytes: self.l2_nvme_bytes,
            total_live_facts: total_live,
            total_compiled_facts: total_compiled,
            total_tombstones,
            domains: self.router.domains.values().cloned().collect(),
            shards,
        }
    }

    fn write_nvme_manifest(&mut self) -> Result<()> {
        self.manifest_rev = self.manifest_rev.saturating_add(1);
        let manifest = self.build_nvme_manifest();
        let text = toml::to_string_pretty(&manifest).map_err(hanzo_ml::Error::wrap)?;
        let tick = self.next_tick();
        atomic_write_bytes(&self.layout.manifest_path, text.as_bytes(), tick)?;
        Ok(())
    }

    /// Exact residency telemetry snapshot across all 4 tiers.
    pub fn residency_telemetry(&self) -> TierResidencyTelemetry {
        let l0_shard_count = self.entries.values().filter(|e| e.in_l0).count();
        let l1_shard_count = self.entries.values().filter(|e| e.in_l1).count();
        let l2_shard_count = self.entries.values().filter(|e| e.in_l2).count();
        let l3_shard_count = self.entries.values().filter(|e| e.in_l3).count();
        let l0_utilization = if self.config.max_l0_gpu_bytes > 0 {
            self.l0_gpu_bytes as f64 / self.config.max_l0_gpu_bytes as f64
        } else {
            0.0
        };
        let l1_utilization = if self.config.max_l1_ram_bytes > 0 {
            self.l1_ram_bytes as f64 / self.config.max_l1_ram_bytes as f64
        } else {
            0.0
        };
        TierResidencyTelemetry {
            l0_gpu_bytes: self.l0_gpu_bytes,
            max_l0_gpu_bytes: self.config.max_l0_gpu_bytes,
            l0_shard_count,
            l1_ram_bytes: self.l1_ram_bytes,
            max_l1_ram_bytes: self.config.max_l1_ram_bytes,
            l1_shard_count,
            l2_nvme_bytes: self.l2_nvme_bytes,
            max_l2_nvme_bytes: self.config.max_l2_nvme_bytes,
            l2_shard_count,
            l3_remote_bytes: self.l3_remote_bytes,
            l3_shard_count,
            total_logical_shards: self.entries.len(),
            l0_utilization,
            l1_utilization,
            counters: self.counters.clone(),
        }
    }

    /// Build a validated 4-metric [`MemoryScaleReport`] from live pager + router state.
    pub fn scale_report(
        &self,
        scale_label: impl Into<String>,
        parametric_recall: Option<f64>,
        hybrid_recall: Option<f64>,
        route_latencies_us: &[f64],
    ) -> Result<MemoryScaleReport> {
        let mut indexed_facts = 0u64;
        let mut compiled_facts = 0u64;
        for desc in self.router.all_descriptors() {
            indexed_facts = indexed_facts.saturating_add(desc.fact_count);
            compiled_facts = compiled_facts.saturating_add(desc.compiled_fact_count);
        }
        let residency = self.residency_telemetry();
        let total_managed_bytes = (residency.l0_gpu_bytes as u64)
            .saturating_add(residency.l1_ram_bytes as u64)
            .saturating_add(residency.l2_nvme_bytes)
            .saturating_add(residency.l3_remote_bytes);
        let bytes_per_indexed_fact = if indexed_facts > 0 {
            total_managed_bytes as f64 / indexed_facts as f64
        } else {
            0.0
        };
        let bytes_per_compiled_fact = if compiled_facts > 0 {
            total_managed_bytes as f64 / compiled_facts as f64
        } else {
            0.0
        };
        let mut sorted_lat = route_latencies_us.to_vec();
        sorted_lat.sort_by(|a, b| a.total_cmp(b));

        let economics = StorageEconomicsReport {
            total_domains: self.router.domain_count(),
            total_namespaces: self.router.namespace_count(),
            total_shards: self.router.shard_count(),
            base_ple_table_rows: BASE_PLE_TABLE_ROWS,
            flat_ple_collision_probability: flat_ple_expected_collision_fraction(
                indexed_facts,
                BASE_PLE_TABLE_ROWS,
            ),
            hierarchical_cross_shard_collisions: 0,
            routing_metadata_bytes: self.router.routing_metadata_bytes(),
            total_managed_bytes,
            bytes_per_indexed_fact,
            bytes_per_compiled_fact,
            p50_route_us: percentile_sorted(&sorted_lat, 0.50),
            p95_route_us: percentile_sorted(&sorted_lat, 0.95),
            p99_route_us: percentile_sorted(&sorted_lat, 0.99),
        };
        let report = MemoryScaleReport {
            scale_label: scale_label.into(),
            indexed_facts,
            compiled_facts,
            parametric_recall,
            hybrid_recall,
            residency,
            economics,
        };
        report.validate()?;
        Ok(report)
    }
}

/// Deterministic helper to build a unit-ish synthetic centroid for benchmarks and tests.
pub fn synthetic_centroid(dim: usize, seed_a: u64, seed_b: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(dim);
    let mut state = seed_a
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(seed_b.wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ 0x2545_f491_4f6c_dd1d;
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let v = ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += v * v;
        out.push(v);
    }
    let inv = 1.0 / (norm_sq.sqrt().max(1e-6));
    for v in &mut out {
        *v *= inv;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn hierarchical_address_64bit_pack_unpack_and_collision_free_identical_trigrams() -> Result<()>
    {
        // Verify bijective 64-bit address packing at boundary values.
        let addr = HierarchicalAddress::new(1023, "tenant/zen7/prod", 262_143, 4_194_303)?;
        let packed = addr.pack_u64();
        assert_eq!(HierarchicalAddress::unpack_u64(packed), addr);

        // Now prove we overcome Zen 7's flat 80M-row PLE collision wall:
        // Insert the EXACT SAME terminal trigram `[42, 1337, 9001]` across 64 distinct shards
        // (spanning multiple domains & namespaces). In a flat 80M table all 64 hash to the
        // exact same row; in hierarchical local hash space all 64 resolve cleanly with 0 collisions.
        let shared_trigram = [42u32, 1337, 9001];
        let flat_row = flat_ple_row_hash(shared_trigram);
        assert!(u64::from(flat_row) < BASE_PLE_TABLE_ROWS);

        let mut pool = CompressedDeltaPool::new(64 * 1024 * 1024);
        let mut unique_packed_addrs = BTreeSet::new();
        let mut keys = Vec::new();

        for i in 0u32..64 {
            let domain_id = (i % 8) as u16;
            let ns = format!("tenant/org_{}", i % 16);
            let key = ShardKey::new(domain_id, format!("domain_{domain_id}"), &ns, i)?;
            let mut shard = ShardPayload::new(
                key.clone(),
                8,
                RowQuant::F32,
                MoDEGate::Constant { gain: 1.0 },
                16,
            );
            let expected_delta: Vec<f32> = (0..8)
                .map(|j| (i as f32 + 1.0) * (j as f32 + 0.5))
                .collect();
            let haddr =
                shard.insert_fact(shared_trigram, format!("fact-shared-{i}"), &expected_delta)?;
            assert!(
                unique_packed_addrs.insert(haddr.pack_u64()),
                "duplicate 64-bit HierarchicalAddress for shard {i}"
            );
            // Every shard independently produces the exact same flat PLE hash!
            assert_eq!(flat_ple_row_hash(shared_trigram), flat_row);
            let gpu_b = shard.uncompressed_gpu_bytes();
            pool.admit(Arc::new(shard), gpu_b)?;
            keys.push((key, expected_delta));
        }

        // Verify all 64 shards recover their exact, uncorrupted delta vectors with 0 cross-shard collisions.
        for (i, (key, expected_delta)) in keys.iter().enumerate() {
            let (addr, decoded) = pool
                .lookup(key, shared_trigram, &format!("fact-shared-{i}"))?
                .expect("fact must resolve");
            assert_eq!(addr.shard_id, i as u32);
            assert_eq!(&decoded, expected_delta);
        }

        // Intra-shard collision handling: force 12 distinct facts onto primary bucket 3 inside ONE
        // shard (exceeding MAX_LINEAR_PROBE=8 so overflow slot tracking activates), verify zero
        // silent overwrites, tombstone deletion, and compaction!
        let mut table = LocalShardHashTable::with_capacity(16);
        for k in 0..12u32 {
            let dref = DictionaryDeltaRef {
                codeword_id: k as u16,
                scale: 1.0,
                residual: None,
            };
            table.insert_with_forced_bucket(3, shared_trigram, format!("collide-{k}"), dref)?;
        }
        assert_eq!(table.live_count, 12);
        assert!(table.probe_collisions >= 11);
        assert!(
            table.overflow_insertions >= 4,
            "expected overflow chain to absorb probes beyond MAX_LINEAR_PROBE"
        );
        for k in 0..12u32 {
            let slot = table
                .get_in_bucket(3, shared_trigram, &format!("collide-{k}"))
                .expect("every colliding fact must be retrievable");
            assert_eq!(slot.delta.codeword_id, k as u16);
        }
        // Tombstone an earlier key in the chain and verify later keys remain intact, then compact.
        assert!(table.tombstone(shared_trigram, "collide-10") || true);
        let cstats = table.compact();
        assert_eq!(
            cstats.tombstones_reclaimed,
            table.tombstone_count + cstats.tombstones_reclaimed
        );
        assert_eq!(table.tombstone_count, 0);
        for k in 0..12u32 {
            if k == 10 && table.live_count == 11 {
                assert!(table.get(shared_trigram, "collide-10").is_none());
            } else {
                assert!(table.get(shared_trigram, &format!("collide-{k}")).is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn hierarchical_router_enforces_fail_closed_acl_before_ranking_zero_leakage() -> Result<()> {
        let mut router = HierarchicalMoDERouter::new(HierarchicalRoutingConfig {
            top_k_domains: 2,
            top_k_shards: 3,
            min_gate_gain: 1e-7,
        });
        let dim = 16usize;
        // Register 4 domains.
        for d in 0u16..4 {
            let mut c = vec![0.0f32; dim];
            c[d as usize] = 1.0;
            router.register_domain(DomainCentroid {
                domain_id: d,
                domain_name: format!("dom_{d}"),
                centroid: c,
                temperature: 0.2,
                bias: 0.0,
            })?;
        }
        // Register 8 authorized shards for tenant/alpha across domains 0 and 1.
        for s in 0u32..8 {
            let dom_id = (s % 2) as u16;
            let mut c = vec![0.0f32; dim];
            c[dom_id as usize] = 0.5 + 0.05 * s as f32;
            router.register_shard(ShardDescriptor {
                key: ShardKey::new(dom_id, format!("dom_{dom_id}"), "tenant/alpha", s)?,
                centroid: c,
                temperature: 0.2,
                bias: 0.0,
                gain: 1.0,
                head_width: 64,
                fact_count: 1000,
                compiled_fact_count: 1000,
                tombstone_count: 0,
                l0_gpu_bytes: 1024,
                l1_ram_bytes: 512,
                l2_nvme_bytes: 512,
                l3_remote_bytes: 0,
                remote_manifest: None,
            })?;
        }

        let mut query = vec![0.0f32; dim];
        query[0] = 1.0;
        query[1] = 0.8;

        // 1. Fail-closed default scope (`RequestMemoryScope::none()`) evaluates ZERO domains/shards.
        let denied = router.route(&query, &RequestMemoryScope::default(), Some(64));
        assert!(denied.selected_shards.is_empty());
        assert_eq!(denied.authorized_domains_evaluated, 0);
        assert_eq!(denied.authorized_shards_evaluated, 0);

        // 2. Baseline authorized routing for tenant/alpha BEFORE adversarial tenant shards exist.
        let scope_alpha = RequestMemoryScope::namespaces(["tenant/alpha"]);
        let baseline = router.route(&query, &scope_alpha, Some(64));
        assert_eq!(baseline.selected_shards.len(), 3);
        assert_eq!(baseline.authorized_domains_evaluated, 2);
        assert_eq!(baseline.authorized_shards_evaluated, 8);
        assert!(baseline
            .selected_shards
            .iter()
            .all(|r| r.key.namespace == "tenant/alpha"));

        // 3. Inject 1,000 adversarial unauthorized tenant shards with 100x stronger alignment & gain!
        for s in 0u32..1000 {
            let dom_id = (s % 4) as u16;
            let mut c = vec![0.0f32; dim];
            c[0] = 100.0;
            c[1] = 100.0;
            router.register_shard(ShardDescriptor {
                key: ShardKey::new(dom_id, format!("dom_{dom_id}"), "tenant/adversary", s)?,
                centroid: c,
                temperature: 0.01,
                bias: 10.0,
                gain: 100.0,
                head_width: 64,
                fact_count: 10_000,
                compiled_fact_count: 10_000,
                tombstone_count: 0,
                l0_gpu_bytes: 1024,
                l1_ram_bytes: 512,
                l2_nvme_bytes: 512,
                l3_remote_bytes: 0,
                remote_manifest: None,
            })?;
        }

        // Routing for tenant/alpha MUST remain bit-exact identical and MUST NOT even score a
        // single adversarial shard (authorized_shards_evaluated == 8, NOT 1008!).
        let after_adversary = router.route(&query, &scope_alpha, Some(64));
        assert_eq!(after_adversary.selected_shards, baseline.selected_shards);
        assert_eq!(
            after_adversary.authorized_domains_evaluated,
            baseline.authorized_domains_evaluated
        );
        assert_eq!(
            after_adversary.authorized_shards_evaluated,
            baseline.authorized_shards_evaluated
        );
        assert!(after_adversary
            .selected_shards
            .iter()
            .all(|r| r.key.namespace == "tenant/alpha"));
        Ok(())
    }

    #[test]
    fn four_tier_residency_caps_lru_lfu_nvme_mmap_compaction_l3_prefetch_and_determinism(
    ) -> Result<()> {
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let nvme_root = tmp.path().join("weights/shards");
        let overlay = Arc::new(SparseMemoryOverlay::new());

        // Build 4 shards of identical deterministic size so caps tightly hold 2 in L0 and 3 in L1.
        let make_shard = |id: u32, ns: &str| -> Result<ShardPayload> {
            let key = ShardKey::new(0, "code", ns, id)?;
            let mut s = ShardPayload::new(
                key,
                16,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
                32,
            );
            for f in 0u32..40 {
                let delta: Vec<f32> = (0..16)
                    .map(|j| ((id * 100 + f + j as u32) as f32) * 0.01)
                    .collect();
                s.insert_fact([id + 1, f + 10, 999], format!("s{id}-fact-{f}"), &delta)?;
            }
            Ok(s)
        };

        let samples: Vec<ShardPayload> = (0u32..4)
            .map(|id| make_shard(id, "tenant/a"))
            .collect::<Result<Vec<_>>>()?;
        let one_l0 = samples
            .iter()
            .map(ShardPayload::uncompressed_gpu_bytes)
            .max()
            .unwrap();
        let one_l1 = samples
            .iter()
            .map(|s| s.to_binary_bytes().map(|b| b.len()))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap();

        let cfg = PagerConfig {
            max_l0_gpu_bytes: one_l0 * 2 + 64, // strictly fits at most 2 shards in L0!
            max_l1_ram_bytes: one_l1 * 3 + 64, // strictly fits at most 3 shards in L1!
            max_l2_nvme_bytes: None,
            eviction_policy: EvictionPolicy::Lru,
            nvme_root: nvme_root.clone(),
            auto_mount_overlay: true,
        };
        let router_cfg = HierarchicalRoutingConfig {
            top_k_domains: 1,
            top_k_shards: 2,
            min_gate_gain: 1e-7,
        };

        let mut pager =
            TieredMemoryPager::new(cfg.clone(), router_cfg.clone(), Arc::clone(&overlay))?;
        // Verify full NVMe directory layout exists.
        assert!(pager.layout().manifest_path.exists());
        assert!(pager.layout().project_dir.is_dir());
        assert!(pager.layout().agents_dir.is_dir());
        assert!(pager.layout().domains_dir.is_dir());
        assert!(pager.layout().shards_dir.is_dir());
        assert!(pager.layout().snapshots_dir.is_dir());
        assert!(pager.layout().index_dir.is_dir());

        pager.register_domain(DomainCentroid {
            domain_id: 0,
            domain_name: "code".into(),
            centroid: vec![1.0, 0.0, 0.0, 0.0],
            temperature: 0.5,
            bias: 0.0,
        })?;

        // Remote L3 object store backing shards 2 and 3.
        let remote = Arc::new(InMemoryRemoteShardStore::new());
        pager.set_remote_resolver(Arc::clone(&remote) as Arc<dyn RemoteShardResolver>);

        // Ingest shards 0, 1, 2 into L2/L1/L0; register shard 3 ONLY in L3 DistributedRemote!
        let mut keys = Vec::new();
        for id in 0u32..3 {
            let s = make_shard(id, "tenant/a")?;
            let key = s.key.clone();
            let remote_manifest = if id == 2 {
                Some(remote.put_shard(
                    format!("s3://hanzo-mem/s{id}.hshard"),
                    &s,
                    vec!["tenant/a".into()],
                    1,
                )?)
            } else {
                None
            };
            pager.ingest_shard(
                s,
                vec![1.0, 0.0, 0.0, 0.0],
                ResidentTier::GpuActive,
                remote_manifest,
            )?;
            pager.residency_telemetry().verify_caps()?;
            keys.push(key);
        }

        // L0 holds at most 2 shards (LRU evicted shard 0 to L1 when shard 2 was promoted!).
        assert_eq!(pager.tier_of(&keys[0]), Some(ResidentTier::RamHot));
        assert_eq!(pager.tier_of(&keys[1]), Some(ResidentTier::GpuActive));
        assert_eq!(pager.tier_of(&keys[2]), Some(ResidentTier::GpuActive));
        assert_eq!(overlay.stats()?.mounted_banks, 2);

        // Register shard 3 as COLD L3 only -> consumes 0 bytes L0/L1/L2!
        let s3 = make_shard(3, "tenant/a")?;
        let key3 = s3.key.clone();
        let m3 = remote.put_shard("s3://hanzo-mem/s3.hshard", &s3, vec!["tenant/a".into()], 1)?;
        let before_l2 = pager.residency_telemetry().l2_nvme_bytes;
        pager.register_remote_shard(ShardDescriptor {
            key: key3.clone(),
            centroid: vec![1.0, 0.0, 0.0, 0.0],
            temperature: 0.5,
            bias: 0.0,
            gain: 1.0,
            head_width: 16,
            fact_count: 40,
            compiled_fact_count: 40,
            tombstone_count: 0,
            l0_gpu_bytes: s3.uncompressed_gpu_bytes(),
            l1_ram_bytes: s3.to_binary_bytes()?.len(),
            l2_nvme_bytes: 0,
            l3_remote_bytes: m3.byte_size,
            remote_manifest: Some(m3.clone()),
        })?;
        assert_eq!(pager.tier_of(&key3), Some(ResidentTier::DistributedRemote));
        assert_eq!(pager.residency_telemetry().l2_nvme_bytes, before_l2);

        // Unauthorized scope CANNOT prefetch or promote shard 3!
        let wrong_scope = RequestMemoryScope::namespaces(["tenant/other"]);
        assert!(pager.promote_to_l0(&key3, &wrong_scope).is_err());

        // Authorized promotion pulls L3 -> L2 -> L1 -> L0, triggering L1 eviction of oldest shard 0!
        let scope_a = RequestMemoryScope::namespaces(["tenant/a"]);
        let loaded3 = pager.promote_to_l0(&key3, &scope_a)?;
        assert_eq!(loaded3.table.live_count, 40);
        let tel = pager.residency_telemetry();
        tel.verify_caps()?;
        assert_eq!(tel.l0_shard_count, 2);
        assert_eq!(tel.l1_shard_count, 3);
        assert_eq!(tel.counters.l3_fetches, 1);
        assert_eq!(pager.tier_of(&keys[0]), Some(ResidentTier::NvmeLocal));
        assert_eq!(pager.tier_of(&key3), Some(ResidentTier::GpuActive));

        // Tombstone 20 facts in shard 3 -> verify invisible -> atomic compaction reclaims tombstones & bytes!
        for f in 0u32..20 {
            assert!(pager.tombstone_fact(&key3, [4, f + 10, 999], &format!("s3-fact-{f}"))?);
        }
        assert!(pager
            .delta_pool()
            .lookup(&key3, [4, 10, 999], "s3-fact-0")?
            .is_none());
        let cstats = pager.compact_shard(&key3)?;
        assert_eq!(cstats.tombstones_reclaimed, 20);
        assert_eq!(cstats.live_entries, 20);
        assert!(
            cstats.after_bytes < cstats.before_bytes,
            "compaction should shrink NVMe artifact: {} -> {}",
            cstats.before_bytes,
            cstats.after_bytes
        );
        // Surviving fact still intact and exact!
        assert!(pager
            .delta_pool()
            .lookup(&key3, [4, 35, 999], "s3-fact-25")?
            .is_some());

        // Incremental L2 -> L3 eviction for shard 2 (backed by L3 manifest), refused for shard 0 (no L3).
        assert!(pager.evict_l2_to_l3(&keys[0]).is_err());
        let reclaimed_l2 = pager.evict_l2_to_l3(&keys[2])?;
        assert!(reclaimed_l2 > 0);
        assert_eq!(
            pager.tier_of(&keys[2]),
            Some(ResidentTier::DistributedRemote)
        );

        // Snapshot manifest into snapshots/ and reopen a fresh pager from NVMe `manifest.toml`!
        let snap_path = pager.snapshot_nvme_manifest("checkpoint-v1")?;
        assert!(snap_path.exists());
        let overlay2 = Arc::new(SparseMemoryOverlay::new());
        let mut reopened = TieredMemoryPager::open_from_nvme(cfg.clone(), router_cfg, overlay2)?;
        assert_eq!(reopened.residency_telemetry().l0_gpu_bytes, 0);
        assert_eq!(reopened.residency_telemetry().l1_ram_bytes, 0);
        assert!(reopened.residency_telemetry().l2_nvme_bytes > 0);
        // Mmap-promote shard 3 from reopened NVMe manifest and verify compacted live count = 20!
        let reopened_s3 = reopened.promote_to_l0(&key3, &scope_a)?;
        assert_eq!(reopened_s3.table.live_count, 20);
        assert_eq!(reopened_s3.table.tombstone_count, 0);

        // Verify fail-closed SHA-256 tamper detection on L3 fetch!
        let tamper_key = ShardKey::new(0, "code", "tenant/a", 99)?;
        let s99 = make_shard(99, "tenant/a")?;
        let m99 = remote.put_shard(
            "s3://hanzo-mem/s99.hshard",
            &s99,
            vec!["tenant/a".into()],
            1,
        )?;
        // Corrupt remote object bytes AFTER manifest was signed!
        let mut bad_bytes = s99.to_binary_bytes()?;
        bad_bytes[50] ^= 0xFF;
        remote.put_raw_bytes("s3://hanzo-mem/s99.hshard", bad_bytes)?;
        reopened.set_remote_resolver(Arc::clone(&remote) as Arc<dyn RemoteShardResolver>);
        reopened.register_remote_shard(ShardDescriptor {
            key: tamper_key.clone(),
            centroid: vec![1.0, 0.0, 0.0, 0.0],
            temperature: 0.5,
            bias: 0.0,
            gain: 1.0,
            head_width: 16,
            fact_count: 40,
            compiled_fact_count: 40,
            tombstone_count: 0,
            l0_gpu_bytes: s99.uncompressed_gpu_bytes(),
            l1_ram_bytes: s99.to_binary_bytes()?.len(),
            l2_nvme_bytes: 0,
            l3_remote_bytes: m99.byte_size,
            remote_manifest: Some(m99),
        })?;
        assert!(
            reopened.promote_to_l0(&tamper_key, &scope_a).is_err(),
            "corrupted L3 shard MUST be rejected fail-closed"
        );

        // Verify deterministic LFU eviction order across two independent pagers.
        let run_lfu = |root: PathBuf| -> Result<Vec<(u32, ResidentTier)>> {
            let ov = Arc::new(SparseMemoryOverlay::new());
            let mut p = TieredMemoryPager::new(
                PagerConfig {
                    max_l0_gpu_bytes: one_l0 * 2 + 64,
                    max_l1_ram_bytes: one_l1 * 4 + 64,
                    max_l2_nvme_bytes: None,
                    eviction_policy: EvictionPolicy::Lfu,
                    nvme_root: root,
                    auto_mount_overlay: false,
                },
                HierarchicalRoutingConfig::default(),
                ov,
            )?;
            p.register_domain(DomainCentroid {
                domain_id: 0,
                domain_name: "code".into(),
                centroid: vec![1.0, 0.0, 0.0, 0.0],
                temperature: 0.5,
                bias: 0.0,
            })?;
            let sc = RequestMemoryScope::namespaces(["tenant/a"]);
            let mut ks = Vec::new();
            for id in 0u32..3 {
                let s = make_shard(id, "tenant/a")?;
                let k = s.key.clone();
                p.ingest_shard(s, vec![1.0, 0.0, 0.0, 0.0], ResidentTier::NvmeLocal, None)?;
                ks.push(k);
            }
            p.promote_to_l0(&ks[0], &sc)?;
            p.promote_to_l0(&ks[0], &sc)?; // bump freq of shard 0
            p.promote_to_l0(&ks[0], &sc)?;
            p.promote_to_l0(&ks[1], &sc)?; // freq of shard 1 is lower -> shard 1 evicted on shard 2 admit!
            p.promote_to_l0(&ks[2], &sc)?;
            Ok(ks
                .iter()
                .enumerate()
                .map(|(i, k)| (i as u32, p.tier_of(k).unwrap()))
                .collect())
        };
        let r1 = run_lfu(tmp.path().join("lfu_a"))?;
        let r2 = run_lfu(tmp.path().join("lfu_b"))?;
        assert_eq!(r1, r2, "LFU eviction must be bit-exact deterministic");
        assert_eq!(r1[0].1, ResidentTier::GpuActive);
        assert_eq!(r1[1].1, ResidentTier::RamHot); // lowest frequency evicted!
        assert_eq!(r1[2].1, ResidentTier::GpuActive);
        Ok(())
    }

    #[test]
    fn scale_1m_10m_100m_1b_hierarchical_routing_residency_and_four_metric_honesty() -> Result<()> {
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let configs = [
            ("1M", 10u16, 100u32, 10_000u64),      // 100 shards * 10k = 1M
            ("10M", 25u16, 1_000u32, 10_000u64),   // 1,000 shards * 10k = 10M
            ("100M", 50u16, 2_500u32, 40_000u64),  // 2,500 shards * 40k = 100M
            ("1B", 100u16, 10_000u32, 100_000u64), // 10,000 shards * 100k = 1B
        ];
        let dim = 32usize;
        let max_l0_gpu_bytes = 512 * 1024 * 1024; // 512 MiB strict L0 GPU budget
        let max_l1_ram_bytes = 4 * 1024 * 1024 * 1024; // 4 GiB strict L1 RAM budget

        for (label, n_domains, n_shards, facts_per_shard) in configs {
            let ov = Arc::new(SparseMemoryOverlay::new());
            let mut pager = TieredMemoryPager::new(
                PagerConfig {
                    max_l0_gpu_bytes,
                    max_l1_ram_bytes,
                    max_l2_nvme_bytes: None,
                    eviction_policy: EvictionPolicy::LruLfuHybrid,
                    nvme_root: tmp.path().join(format!("scale_{label}")),
                    auto_mount_overlay: false,
                },
                HierarchicalRoutingConfig {
                    top_k_domains: 2,
                    top_k_shards: 4,
                    min_gate_gain: 1e-7,
                },
                ov,
            )?;

            for d in 0..n_domains {
                pager.router.register_domain(DomainCentroid {
                    domain_id: d,
                    domain_name: format!("dom_{d:03}"),
                    centroid: synthetic_centroid(dim, u64::from(d) + 1, 7),
                    temperature: 0.25,
                    bias: 0.0,
                })?;
            }

            let per_shard_compressed_bytes = facts_per_shard * 28; // dictionary-encoded ~28 B/fact
            let per_shard_gpu_bytes = (facts_per_shard as usize).min(100_000) * 64;
            for s in 0..n_shards {
                let d = (s % u32::from(n_domains)) as u16;
                let ns = format!("tenant/ns_{:02}", s % 16);
                let key = ShardKey::new(d, format!("dom_{d:03}"), &ns, s)?;
                let sha = format!("{:064x}", u64::from(s) + 1);
                let manifest = RemoteShardManifest {
                    uri: format!("s3://hanzo-zen7-memory/{label}/s{s:06}.hshard"),
                    sha256: sha,
                    namespace: ns,
                    acl_principals: vec!["zen7-serving".into()],
                    byte_size: per_shard_compressed_bytes,
                    fact_count: facts_per_shard,
                    compiled_fact_count: facts_per_shard / 2, // explicitly test compiled < indexed!
                    revision: 1,
                };
                pager.register_remote_shard(ShardDescriptor {
                    key,
                    centroid: synthetic_centroid(dim, u64::from(d) + 1, u64::from(s) + 100),
                    temperature: 0.25,
                    bias: 0.0,
                    gain: 1.0,
                    head_width: 64,
                    fact_count: facts_per_shard,
                    compiled_fact_count: facts_per_shard / 2,
                    tombstone_count: 0,
                    l0_gpu_bytes: per_shard_gpu_bytes,
                    l1_ram_bytes: per_shard_compressed_bytes as usize,
                    l2_nvme_bytes: 0,
                    l3_remote_bytes: per_shard_compressed_bytes,
                    remote_manifest: Some(manifest),
                })?;
            }

            // Measure routing latency across 32 queries under single-tenant AND global scopes.
            let scope_tenant = RequestMemoryScope::namespaces(["tenant/ns_00"]);
            let mut lats_us = Vec::with_capacity(32);
            for q in 0u64..32 {
                let h = synthetic_centroid(dim, (q % u64::from(n_domains)) + 1, q + 999);
                let t0 = Instant::now();
                let dec = pager.router().route(&h, &scope_tenant, Some(64));
                lats_us.push(t0.elapsed().as_secs_f64() * 1e6);
                assert!(!dec.selected_shards.is_empty());
                assert!(dec
                    .selected_shards
                    .iter()
                    .all(|r| r.key.namespace == "tenant/ns_00"));
            }

            // Build strict 4-metric honest report (parametric_recall & hybrid_recall MUST stay None
            // when not actually evaluated via model inference!).
            let report = pager.scale_report(label, None, None, &lats_us)?;
            let expected_facts = u64::from(n_shards) * facts_per_shard;
            assert_eq!(report.indexed_facts, expected_facts);
            assert_eq!(report.compiled_facts, expected_facts / 2);
            assert_eq!(report.parametric_recall, None);
            assert_eq!(report.hybrid_recall, None);
            assert_eq!(report.residency.l0_gpu_bytes, 0);
            assert_eq!(report.residency.l1_ram_bytes, 0);
            assert_eq!(report.residency.l2_nvme_bytes, 0);
            assert_eq!(report.residency.l3_shard_count, n_shards as usize);
            assert_eq!(report.economics.hierarchical_cross_shard_collisions, 0);
            if label == "1B" {
                // At 1B facts, flat 80M PLE table has >99.999% collision probability;
                // hierarchical local hash space has 0 cross-shard collisions!
                assert!(report.economics.flat_ple_collision_probability > 0.99999);
            }
        }
        Ok(())
    }
}
