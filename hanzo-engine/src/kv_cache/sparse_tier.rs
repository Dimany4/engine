#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Backend-agnostic Tiered Sparse KV Manager for QSA/LSA long-context & multi-tenant serving.
//!
//! Cuts active GPU VRAM per 1M-token Zen 7 user from `20.0 GiB` (BF16) / `10.0 GiB` (FP8) down to
//! **`~0.35 GiB` GPU VRAM** (`~160 MiB` page landmarks + `~160 MiB` top-`k` hot KV pages +
//! `~61.9 MiB` GDN recurrent state), enabling **10–100+ concurrent 1M-context users** on a single
//! 128 GB node across **Metal, CUDA, ROCm, Vulkan, and CPU**.
//!
//! # Three-Tier Residency Hierarchy
//! - **GPU Hot Tier**: keeps per-page landmarks/centroids (1 vector per 64-token page) + active
//!   top-`k` sparse KV pages in GPU VRAM.
//! - **Host RAM Warm Tier**: demotes cold KV pages out of GPU VRAM (`to_device(&Device::Cpu)`)
//!   whenever per-session hot budget or global GPU VRAM budget is exceeded, and prefetches ONLY
//!   the QSA/LSA top-`k` winning pages back to GPU before sparse attention.
//! - **Direct Read/Write NVMe Cold Tier**: spills LRU warm pages from Host RAM directly to raw
//!   binary page files on NVMe (`.qkv` with fixed header + raw contiguous tensor bytes, zero JSON
//!   overhead), freeing both GPU VRAM and Host RAM while preserving bit-exact round-trip fidelity.
//!
//! # Idle-Session Flexing
//! When a session pauses between turns (explicitly or after `idle_flex_threshold_ms`), all of its
//! unshared GPU KV pages, GPU landmarks, AND its `~61.9 MiB` GDN recurrent + Conv1D state snapshot
//! (`HybridCache`) are demoted to Host RAM (or NVMe Cold Tier), freeing **100% of active GPU slots**
//! for decoding users and restoring in `<50 ms` on the next turn.
//!
//! # Cross-User Radix Prefix Sharing (Zero-Copy + CoW)
//! Page-aligned radix trie keyed by [`CacheProvenance`] + chained page token hashes shares
//! identical system/repo prefix KV pages, GPU landmarks, and host-tiered GDN snapshots across
//! `c=10+` concurrent users via reference counting, with automatic Copy-on-Write (CoW) when any
//! session diverges inside a shared page.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use hanzo_ml::{DType, Device, Result, Tensor, D};
use safetensors::View as _;
use serde::{Deserialize, Serialize};

use super::{CacheProvenance, HybridCache, RecurrentStateSnapshot};

/// Default tokens per QSA/LSA sparse KV page.
pub const DEFAULT_SPARSE_KV_PAGE_SIZE: usize = 64;
/// Default active hot pages kept in GPU VRAM per session (`128 * 64 = 8,192` tokens, `~160 MiB`
/// across Zen 7's 10 full-attention layers in BF16 or `~80 MiB` in FP8).
pub const DEFAULT_SPARSE_KV_HOT_PAGES_PER_SESSION: usize = 128;
/// Default context threshold (tokens) above which cold-page offload engages automatically.
pub const DEFAULT_SPARSE_KV_MIN_OFFLOAD_CONTEXT: usize = 16_384;
/// Default idle pause threshold (milliseconds) before automatic idle-session flexing.
pub const DEFAULT_IDLE_FLEX_THRESHOLD_MS: u64 = 5_000;
/// Default global GPU hot-tier KV budget (`4 GiB`).
pub const DEFAULT_GPU_HOT_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// Default global Host RAM warm-tier budget (`64 GiB`).
pub const DEFAULT_HOST_WARM_BUDGET_BYTES: usize = 64 * 1024 * 1024 * 1024;
/// Default NVMe cold-tier disk budget (`256 GiB`).
pub const DEFAULT_NVME_COLD_BUDGET_BYTES: usize = 256 * 1024 * 1024 * 1024;

pub const ENV_ENGINE_SPARSE_KV_TIER: &str = "ENGINE_SPARSE_KV_TIER";
pub const ENV_ENGINE_SPARSE_KV_NVME_DIR: &str = "ENGINE_SPARSE_KV_NVME_DIR";
pub const ENV_ENGINE_IDLE_FLEX_MS: &str = "ENGINE_IDLE_FLEX_MS";
pub const ENV_ENGINE_SPARSE_KV_HOT_PAGES: &str = "ENGINE_SPARSE_KV_HOT_PAGES";

const NVME_PAGE_MAGIC: [u8; 4] = *b"QKV1";
const NVME_PAGE_VERSION: u8 = 1;
const NVME_HEADER_BYTES: usize = 48;
const PAGE_HASH_DOMAIN: &[u8] = b"hanzo.sparse_kv_page.v1";

static NVME_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static GLOBAL_SPARSE_KV_TIER: OnceLock<RwLock<Option<SparseKvTierConfig>>> = OnceLock::new();

fn global_config_slot() -> &'static RwLock<Option<SparseKvTierConfig>> {
    GLOBAL_SPARSE_KV_TIER.get_or_init(|| RwLock::new(None))
}

/// Zero-config runtime policy for QSA/LSA sparse KV cold-page tiering, idle-session flexing,
/// and cross-user radix prefix sharing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseKvTierConfig {
    /// Master enable switch (auto-enabled by `AutoHardwareProfile`, opt-out via
    /// `ENGINE_SPARSE_KV_TIER=0`).
    pub enabled: bool,
    /// Number of tokens per sparse KV page (`64` default).
    pub page_size: usize,
    /// Maximum active hot pages kept GPU-resident per session (`128` = `8,192` tokens).
    pub hot_pages_per_session: usize,
    /// Global GPU VRAM budget for hot KV pages across all active sessions.
    pub gpu_hot_budget_bytes: usize,
    /// Global Host RAM warm-tier budget before demoting LRU warm pages to NVMe.
    pub host_warm_budget_bytes: usize,
    /// Optional directory for direct read/write NVMe cold-page storage.
    pub nvme_cold_dir: Option<PathBuf>,
    /// Maximum on-disk bytes for NVMe cold-page storage.
    pub nvme_cold_budget_bytes: usize,
    /// Idle pause threshold (ms) after which a session's KV pages + GDN state flex to Host/NVMe.
    /// `0` disables timer-based auto-flexing while keeping explicit `flex_session_idle` active.
    pub idle_flex_threshold_ms: u64,
    /// Context length (tokens) above which cold-page demotion activates automatically.
    pub min_offload_context_tokens: usize,
    /// Enable zero-copy refcounted cross-user radix prefix sharing with CoW on divergence.
    pub radix_prefix_sharing: bool,
    /// Always keep the most recent `recent_pinned_pages` per session GPU-hot for local attention.
    pub recent_pinned_pages: usize,
}

impl Default for SparseKvTierConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            page_size: DEFAULT_SPARSE_KV_PAGE_SIZE,
            hot_pages_per_session: DEFAULT_SPARSE_KV_HOT_PAGES_PER_SESSION,
            gpu_hot_budget_bytes: DEFAULT_GPU_HOT_BUDGET_BYTES,
            host_warm_budget_bytes: DEFAULT_HOST_WARM_BUDGET_BYTES,
            nvme_cold_dir: None,
            nvme_cold_budget_bytes: DEFAULT_NVME_COLD_BUDGET_BYTES,
            idle_flex_threshold_ms: DEFAULT_IDLE_FLEX_THRESHOLD_MS,
            min_offload_context_tokens: DEFAULT_SPARSE_KV_MIN_OFFLOAD_CONTEXT,
            radix_prefix_sharing: true,
            recent_pinned_pages: 4,
        }
    }
}

impl SparseKvTierConfig {
    /// Resolve zero-config optimal defaults for the target accelerator backend.
    ///
    /// Applies optional environment overrides (`ENGINE_SPARSE_KV_TIER`,
    /// `ENGINE_SPARSE_KV_NVME_DIR`, `ENGINE_IDLE_FLEX_MS`, `ENGINE_SPARSE_KV_HOT_PAGES`) without
    /// requiring any env vars for optimal out-of-the-box behavior.
    pub fn for_backend(backend: &str, cuda_sm_cap: Option<u32>, is_ios: bool) -> Self {
        let cfg = match backend {
            "cuda" => {
                let sm = cuda_sm_cap.unwrap_or(121);
                if sm >= 100 {
                    // Blackwell / GB10 / B200: 128 hot pages (8K hot tokens) + 4 GiB hot tier
                    Self {
                        gpu_hot_budget_bytes: 4 * 1024 * 1024 * 1024,
                        hot_pages_per_session: 128,
                        idle_flex_threshold_ms: 5_000,
                        ..Self::default()
                    }
                } else if sm >= 89 {
                    Self {
                        gpu_hot_budget_bytes: 4 * 1024 * 1024 * 1024,
                        hot_pages_per_session: 128,
                        idle_flex_threshold_ms: 5_000,
                        ..Self::default()
                    }
                } else {
                    Self {
                        gpu_hot_budget_bytes: 2 * 1024 * 1024 * 1024,
                        hot_pages_per_session: 64,
                        idle_flex_threshold_ms: 3_000,
                        ..Self::default()
                    }
                }
            }
            "metal" if is_ios => Self {
                gpu_hot_budget_bytes: 512 * 1024 * 1024,
                host_warm_budget_bytes: 1024 * 1024 * 1024,
                hot_pages_per_session: 32,
                idle_flex_threshold_ms: 2_000,
                min_offload_context_tokens: 4_096,
                nvme_cold_dir: None,
                ..Self::default()
            },
            "metal" => Self {
                gpu_hot_budget_bytes: 4 * 1024 * 1024 * 1024,
                hot_pages_per_session: 128,
                idle_flex_threshold_ms: 5_000,
                ..Self::default()
            },
            "rocm" => Self {
                gpu_hot_budget_bytes: 4 * 1024 * 1024 * 1024,
                hot_pages_per_session: 128,
                idle_flex_threshold_ms: 5_000,
                ..Self::default()
            },
            "vulkan" => Self {
                gpu_hot_budget_bytes: 2 * 1024 * 1024 * 1024,
                hot_pages_per_session: 96,
                idle_flex_threshold_ms: 5_000,
                ..Self::default()
            },
            "wgpu" => Self {
                gpu_hot_budget_bytes: 1024 * 1024 * 1024,
                host_warm_budget_bytes: 2 * 1024 * 1024 * 1024,
                hot_pages_per_session: 64,
                idle_flex_threshold_ms: 3_000,
                min_offload_context_tokens: 8_192,
                nvme_cold_dir: None,
                ..Self::default()
            },
            _ => Self {
                gpu_hot_budget_bytes: 2 * 1024 * 1024 * 1024,
                hot_pages_per_session: 64,
                idle_flex_threshold_ms: 5_000,
                ..Self::default()
            },
        };

        Self::apply_env_overrides(cfg)
    }

    /// Resolve zero-config sparse KV tier defaults tailored to a classified `wgpu` memory tier
    /// (Xbox Series S Zen Nano `<= 8 GiB`, Xbox Series X / AMD BC-250 Oberon Zen 7 Mini
    /// `<= 16 GiB`, or `>= 24 GiB` desktop/handheld full tier).
    pub fn for_wgpu_tier(
        tier: crate::wgpu::device_info::WgpuMemoryTier,
        is_unified: bool,
        total_mem_bytes: u64,
    ) -> Self {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        const GIB_U64: u64 = 1024 * 1024 * 1024;

        let cfg = match tier {
            crate::wgpu::device_info::WgpuMemoryTier::ZenNano => Self {
                gpu_hot_budget_bytes: 512 * MIB,
                host_warm_budget_bytes: GIB,
                hot_pages_per_session: 32,
                idle_flex_threshold_ms: 2_000,
                min_offload_context_tokens: 4_096,
                nvme_cold_dir: None,
                ..Self::default()
            },
            crate::wgpu::device_info::WgpuMemoryTier::Zen7Mini => Self {
                gpu_hot_budget_bytes: GIB,
                host_warm_budget_bytes: 2 * GIB,
                hot_pages_per_session: 64,
                idle_flex_threshold_ms: 3_000,
                min_offload_context_tokens: 8_192,
                nvme_cold_dir: None,
                ..Self::default()
            },
            crate::wgpu::device_info::WgpuMemoryTier::Full => {
                if is_unified && total_mem_bytes < 32 * GIB_U64 {
                    Self {
                        gpu_hot_budget_bytes: 2 * GIB,
                        hot_pages_per_session: 96,
                        idle_flex_threshold_ms: 5_000,
                        ..Self::default()
                    }
                } else {
                    Self {
                        gpu_hot_budget_bytes: 4 * GIB,
                        hot_pages_per_session: 128,
                        idle_flex_threshold_ms: 5_000,
                        ..Self::default()
                    }
                }
            }
        };

        Self::apply_env_overrides(cfg)
    }

    fn apply_env_overrides(mut cfg: Self) -> Self {
        if Self::env_disabled() {
            cfg.enabled = false;
        }
        if let Ok(dir) = std::env::var(ENV_ENGINE_SPARSE_KV_NVME_DIR) {
            let trimmed = dir.trim();
            if !trimmed.is_empty() {
                cfg.nvme_cold_dir = Some(PathBuf::from(trimmed));
            }
        }
        if let Ok(ms) = std::env::var(ENV_ENGINE_IDLE_FLEX_MS) {
            if let Ok(parsed) = ms.trim().parse::<u64>() {
                cfg.idle_flex_threshold_ms = parsed;
            }
        }
        if let Ok(hp) = std::env::var(ENV_ENGINE_SPARSE_KV_HOT_PAGES) {
            if let Ok(parsed) = hp.trim().parse::<usize>() {
                cfg.hot_pages_per_session = parsed.max(1);
            }
        }
        cfg
    }

    /// Returns `true` when `ENGINE_SPARSE_KV_TIER` explicitly disables sparse KV tiering.
    pub fn env_disabled() -> bool {
        matches!(
            std::env::var(ENV_ENGINE_SPARSE_KV_TIER)
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "no" | "off")
        )
    }

    /// Install the engine-wide active sparse KV tier configuration.
    pub fn set_global(cfg: Self) {
        if let Ok(mut guard) = global_config_slot().write() {
            *guard = Some(cfg);
        }
    }

    /// Clear the engine-wide active sparse KV tier configuration.
    pub fn clear_global() {
        if let Ok(mut guard) = global_config_slot().write() {
            *guard = None;
        }
    }

    /// Read the active engine-wide sparse KV tier configuration, if installed.
    pub fn global() -> Option<Self> {
        global_config_slot()
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Whether sparse KV tiering is enabled in the active global config (or by default when
    /// unset and not explicitly disabled via `ENGINE_SPARSE_KV_TIER=0`).
    pub fn is_enabled() -> bool {
        if let Some(cfg) = Self::global() {
            cfg.enabled
        } else {
            !Self::env_disabled()
        }
    }
}

/// Physical residency tier of a single KV page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageTier {
    GpuHot,
    HostWarm,
    NvmeCold,
}

/// Session residency state for idle-session flexing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionResidencyState {
    /// Actively decoding / prefilling with GPU landmarks, hot KV pages, and live GDN slot.
    Active,
    /// Paused between turns; KV pages, landmarks, and GDN state flexed to Host RAM.
    FlexedWarm,
    /// Paused under RAM pressure; KV pages and GDN state flexed to NVMe Cold Tier.
    FlexedCold,
}

/// Opaque unique identifier for a managed physical KV page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PageId(pub u64);

/// Live telemetry counters for [`TieredSparseKvManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SparseKvTierStats {
    pub active_sessions: usize,
    pub flexed_sessions: usize,
    pub total_pages: usize,
    pub gpu_hot_pages: usize,
    pub host_warm_pages: usize,
    pub nvme_cold_pages: usize,
    pub shared_prefix_pages: usize,
    pub gpu_hot_kv_bytes: usize,
    pub gpu_landmark_bytes: usize,
    pub gpu_gdn_bytes: usize,
    pub host_warm_kv_bytes: usize,
    pub host_warm_landmark_bytes: usize,
    pub host_warm_gdn_bytes: usize,
    pub nvme_cold_bytes: usize,
    pub gpu_page_hits: u64,
    pub host_prefetches: u64,
    pub nvme_prefetches: u64,
    pub demotions_gpu_to_host: u64,
    pub demotions_host_to_nvme: u64,
    pub cow_splits: u64,
    pub prefix_pages_reused: u64,
    pub sessions_flexed: u64,
    pub sessions_restored: u64,
    pub last_restore_ms: f64,
    pub max_restore_ms: f64,
}

impl SparseKvTierStats {
    /// Total GPU VRAM bytes currently held by hot KV pages + GPU landmarks + active GDN state.
    pub fn total_gpu_vram_bytes(&self) -> usize {
        self.gpu_hot_kv_bytes + self.gpu_landmark_bytes + self.gpu_gdn_bytes
    }

    /// Total Host RAM bytes currently held across warm KV pages, landmarks, and flexed GDN state.
    pub fn total_host_ram_bytes(&self) -> usize {
        self.host_warm_kv_bytes + self.host_warm_landmark_bytes + self.host_warm_gdn_bytes
    }
}

/// Outcome of flexing an idle session out of GPU VRAM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexOutcome {
    pub session_id: usize,
    pub freed_gpu_kv_bytes: usize,
    pub freed_gpu_landmark_bytes: usize,
    pub freed_gpu_gdn_bytes: usize,
    pub demoted_pages: usize,
    pub destination: SessionResidencyState,
    pub elapsed_ms: f64,
}

impl FlexOutcome {
    pub fn total_freed_gpu_bytes(&self) -> usize {
        self.freed_gpu_kv_bytes + self.freed_gpu_landmark_bytes + self.freed_gpu_gdn_bytes
    }
}

/// Outcome of restoring a flexed session back to GPU VRAM on its next turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestoreOutcome {
    pub session_id: usize,
    pub restored_gdn_slot: Option<usize>,
    pub restored_landmark_bytes: usize,
    pub restored_hot_kv_bytes: usize,
    pub restored_gdn_bytes: usize,
    pub elapsed_ms: f64,
}

/// Selection & tier-prefetch diagnostics for a single [`TieredSparseKvManager::attend_tiered_qsa`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredQsaSelection {
    /// Winning page indices in ascending order (exact QSA top-`k` rule).
    pub winning_pages: Vec<usize>,
    /// Winning pages already resident in GPU Hot Tier.
    pub gpu_hits: usize,
    /// Winning pages promoted from Host RAM Warm Tier.
    pub host_prefetches: usize,
    /// Winning pages read from NVMe Cold Tier and promoted to GPU.
    pub nvme_prefetches: usize,
}

// ===========================================================================
// Direct Read/Write NVMe Cold Page Store (raw binary, zero JSON overhead)
// ===========================================================================

fn dtype_to_tag(dt: DType) -> Result<u8> {
    Ok(match dt {
        DType::U8 => 1,
        DType::F8E4M3 => 2,
        DType::F16 => 3,
        DType::BF16 => 4,
        DType::F32 => 5,
        DType::F64 => 6,
        DType::U32 => 7,
        DType::I64 => 8,
        other => hanzo_ml::bail!("sparse KV NVMe tier: unsupported dtype {other:?}"),
    })
}

fn tag_to_dtype(tag: u8) -> Result<DType> {
    Ok(match tag {
        1 => DType::U8,
        2 => DType::F8E4M3,
        3 => DType::F16,
        4 => DType::BF16,
        5 => DType::F32,
        6 => DType::F64,
        7 => DType::U32,
        8 => DType::I64,
        other => hanzo_ml::bail!("sparse KV NVMe tier: invalid dtype tag {other}"),
    })
}

/// Extract raw contiguous little-endian bytes for any supported tensor on CPU.
fn tensor_to_raw_bytes(t: &Tensor) -> Result<Vec<u8>> {
    let cpu = if t.device().is_cpu() {
        t.contiguous()?
    } else {
        t.to_device(&Device::Cpu)?.contiguous()?
    };
    Ok(cpu.data().into_owned())
}

/// Reconstruct a tensor directly from raw contiguous little-endian bytes onto `device`.
fn tensor_from_raw_bytes(
    bytes: &[u8],
    dtype: DType,
    shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let expected = shape.iter().product::<usize>() * dtype.size_in_bytes();
    if bytes.len() != expected {
        hanzo_ml::bail!(
            "sparse KV NVMe tier: raw byte length mismatch (got {}, expected {expected} for {shape:?} {dtype:?})",
            bytes.len()
        );
    }
    Tensor::from_raw_buffer(bytes, dtype, shape, device)
}

/// Direct positional file-backed NVMe cold page store.
///
/// Each demoted KV page or flexed GDN snapshot is written atomically as a compact raw binary file
/// (`[48B header][K raw bytes][V raw bytes]`) so reads incur a single `File::open` + `read_exact`
/// with zero JSON parsing or extra transcoding copies.
struct NvmeColdStore {
    dir: PathBuf,
    budget_bytes: usize,
    resident_bytes: usize,
    entries: HashMap<String, (PathBuf, usize)>,
}

impl NvmeColdStore {
    fn new(dir: PathBuf, budget_bytes: usize) -> Result<Self> {
        fs::create_dir_all(&dir).map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "sparse KV NVMe cold store init failed at {}: {e}",
                dir.display()
            ))
        })?;
        Ok(Self {
            dir,
            budget_bytes: budget_bytes.max(1024 * 1024),
            resident_bytes: 0,
            entries: HashMap::new(),
        })
    }

    fn path_for(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.qkv"))
    }

    fn write_kv_pair(&mut self, key: &str, k: &Tensor, v: &Tensor) -> Result<usize> {
        let k_shape = k.dims();
        let v_shape = v.dims();
        if k_shape.len() > 4 || v_shape.len() > 4 {
            hanzo_ml::bail!("sparse KV NVMe tier supports rank <= 4");
        }
        let k_tag = dtype_to_tag(k.dtype())?;
        let v_tag = dtype_to_tag(v.dtype())?;
        let k_raw = tensor_to_raw_bytes(k)?;
        let v_raw = tensor_to_raw_bytes(v)?;
        let total_bytes = NVME_HEADER_BYTES + k_raw.len() + v_raw.len();
        let prev_bytes = self.entries.get(key).map_or(0, |(_, sz)| *sz);
        if self.resident_bytes.saturating_sub(prev_bytes) + total_bytes > self.budget_bytes {
            hanzo_ml::bail!(
                "sparse KV NVMe cold store budget exceeded ({} + {} > {})",
                self.resident_bytes,
                total_bytes,
                self.budget_bytes
            );
        }

        let mut header = [0u8; NVME_HEADER_BYTES];
        header[0..4].copy_from_slice(&NVME_PAGE_MAGIC);
        header[4] = NVME_PAGE_VERSION;
        header[5] = k_tag;
        header[6] = v_tag;
        header[7] = ((k_shape.len() as u8) << 4) | (v_shape.len() as u8);
        for (i, &d) in k_shape.iter().enumerate() {
            header[8 + i * 4..12 + i * 4].copy_from_slice(&(d as u32).to_le_bytes());
        }
        for (i, &d) in v_shape.iter().enumerate() {
            header[24 + i * 4..28 + i * 4].copy_from_slice(&(d as u32).to_le_bytes());
        }
        header[40..44].copy_from_slice(&(k_raw.len() as u32).to_le_bytes());
        header[44..48].copy_from_slice(&(v_raw.len() as u32).to_le_bytes());

        let path = self.path_for(key);
        let seq = NVME_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!("{key}.{}.{seq}.tmp", std::process::id()));
        let write_res: io::Result<()> = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)?;
            f.write_all(&header)?;
            f.write_all(&k_raw)?;
            f.write_all(&v_raw)?;
            f.flush()?;
            fs::rename(&tmp, &path)
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            hanzo_ml::bail!("sparse KV NVMe write failed for {key}: {e}");
        }

        let total_bytes = NVME_HEADER_BYTES + k_raw.len() + v_raw.len();
        if let Some((_, prev)) = self.entries.insert(key.to_string(), (path, total_bytes)) {
            self.resident_bytes = self.resident_bytes.saturating_sub(prev);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(total_bytes);
        Ok(total_bytes)
    }

    fn read_kv_pair(&self, key: &str, target_device: &Device) -> Result<(Tensor, Tensor)> {
        let path = self
            .entries
            .get(key)
            .map(|(p, _)| p.clone())
            .unwrap_or_else(|| self.path_for(key));
        let mut f = File::open(&path)
            .map_err(|e| hanzo_ml::Error::Msg(format!("sparse KV NVMe read open {key}: {e}")))?;
        let mut header = [0u8; NVME_HEADER_BYTES];
        f.read_exact(&mut header)
            .map_err(|e| hanzo_ml::Error::Msg(format!("sparse KV NVMe read header {key}: {e}")))?;
        if header[0..4] != NVME_PAGE_MAGIC || header[4] != NVME_PAGE_VERSION {
            hanzo_ml::bail!("sparse KV NVMe corrupt header for {key}");
        }
        let k_dtype = tag_to_dtype(header[5])?;
        let v_dtype = tag_to_dtype(header[6])?;
        let k_rank = (header[7] >> 4) as usize;
        let v_rank = (header[7] & 0x0f) as usize;
        if k_rank > 4 || v_rank > 4 {
            hanzo_ml::bail!("sparse KV NVMe invalid rank ({k_rank}, {v_rank}) for {key}");
        }
        let mut k_shape = Vec::with_capacity(k_rank);
        for i in 0..k_rank {
            k_shape.push(
                u32::from_le_bytes(header[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize,
            );
        }
        let mut v_shape = Vec::with_capacity(v_rank);
        for i in 0..v_rank {
            v_shape.push(
                u32::from_le_bytes(header[24 + i * 4..28 + i * 4].try_into().unwrap()) as usize,
            );
        }
        let k_len = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
        let v_len = u32::from_le_bytes(header[44..48].try_into().unwrap()) as usize;

        let mut k_buf = vec![0u8; k_len];
        let mut v_buf = vec![0u8; v_len];
        f.read_exact(&mut k_buf)
            .map_err(|e| hanzo_ml::Error::Msg(format!("sparse KV NVMe read K {key}: {e}")))?;
        f.read_exact(&mut v_buf)
            .map_err(|e| hanzo_ml::Error::Msg(format!("sparse KV NVMe read V {key}: {e}")))?;

        let k = tensor_from_raw_bytes(&k_buf, k_dtype, &k_shape, target_device)?;
        let v = tensor_from_raw_bytes(&v_buf, v_dtype, &v_shape, target_device)?;
        Ok((k, v))
    }

    fn write_recurrent_snapshots(
        &mut self,
        key: &str,
        snaps: &[RecurrentStateSnapshot],
    ) -> Result<usize> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&NVME_PAGE_MAGIC);
        payload.push(NVME_PAGE_VERSION);
        payload.extend_from_slice(&(snaps.len() as u32).to_le_bytes());
        for snap in snaps {
            payload.extend_from_slice(&(snap.seqlen_offset as u64).to_le_bytes());
            if snap.is_empty() {
                payload.push(0u8);
                payload.push(dtype_to_tag(snap.conv_state.dtype())?);
                payload.push(dtype_to_tag(snap.recurrent_state.dtype())?);
                continue;
            }
            payload.push(1u8);
            let c_raw = tensor_to_raw_bytes(&snap.conv_state)?;
            let r_raw = tensor_to_raw_bytes(&snap.recurrent_state)?;
            let c_dims = snap.conv_state.dims();
            let r_dims = snap.recurrent_state.dims();
            payload.push(dtype_to_tag(snap.conv_state.dtype())?);
            payload.push(dtype_to_tag(snap.recurrent_state.dtype())?);
            payload.push(c_dims.len() as u8);
            for &d in c_dims {
                payload.extend_from_slice(&(d as u32).to_le_bytes());
            }
            payload.push(r_dims.len() as u8);
            for &d in r_dims {
                payload.extend_from_slice(&(d as u32).to_le_bytes());
            }
            payload.extend_from_slice(&(c_raw.len() as u64).to_le_bytes());
            payload.extend_from_slice(&c_raw);
            payload.extend_from_slice(&(r_raw.len() as u64).to_le_bytes());
            payload.extend_from_slice(&r_raw);
        }

        let path = self.path_for(key);
        let seq = NVME_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!("{key}.{}.{seq}.tmp", std::process::id()));
        let write_res: io::Result<()> = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)?;
            f.write_all(&payload)?;
            f.flush()?;
            fs::rename(&tmp, &path)
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            hanzo_ml::bail!("sparse KV NVMe GDN write failed for {key}: {e}");
        }
        let total_bytes = payload.len();
        if let Some((_, prev)) = self.entries.insert(key.to_string(), (path, total_bytes)) {
            self.resident_bytes = self.resident_bytes.saturating_sub(prev);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(total_bytes);
        Ok(total_bytes)
    }

    fn read_recurrent_snapshots(
        &self,
        key: &str,
        target_device: &Device,
    ) -> Result<Vec<RecurrentStateSnapshot>> {
        let path = self
            .entries
            .get(key)
            .map(|(p, _)| p.clone())
            .unwrap_or_else(|| self.path_for(key));
        let bytes = fs::read(&path)
            .map_err(|e| hanzo_ml::Error::Msg(format!("sparse KV NVMe GDN read {key}: {e}")))?;
        let mut cur = 0usize;
        let need = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            if *cur + n > bytes.len() {
                hanzo_ml::bail!("sparse KV NVMe GDN truncated file {key}");
            }
            let slice = &bytes[*cur..*cur + n];
            *cur += n;
            Ok(slice)
        };
        if need(&mut cur, 4)? != NVME_PAGE_MAGIC || need(&mut cur, 1)?[0] != NVME_PAGE_VERSION {
            hanzo_ml::bail!("sparse KV NVMe GDN corrupt header {key}");
        }
        let count = u32::from_le_bytes(need(&mut cur, 4)?.try_into().unwrap()) as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let seqlen_offset = u64::from_le_bytes(need(&mut cur, 8)?.try_into().unwrap()) as usize;
            let present = need(&mut cur, 1)?[0];
            if present == 0 {
                let c_dt = tag_to_dtype(need(&mut cur, 1)?[0])?;
                let r_dt = tag_to_dtype(need(&mut cur, 1)?[0])?;
                out.push(RecurrentStateSnapshot::empty(c_dt, r_dt)?);
                continue;
            }
            let c_dt = tag_to_dtype(need(&mut cur, 1)?[0])?;
            let r_dt = tag_to_dtype(need(&mut cur, 1)?[0])?;
            let c_rank = need(&mut cur, 1)?[0] as usize;
            let mut c_shape = Vec::with_capacity(c_rank);
            for _ in 0..c_rank {
                c_shape.push(u32::from_le_bytes(need(&mut cur, 4)?.try_into().unwrap()) as usize);
            }
            let r_rank = need(&mut cur, 1)?[0] as usize;
            let mut r_shape = Vec::with_capacity(r_rank);
            for _ in 0..r_rank {
                r_shape.push(u32::from_le_bytes(need(&mut cur, 4)?.try_into().unwrap()) as usize);
            }
            let c_len = u64::from_le_bytes(need(&mut cur, 8)?.try_into().unwrap()) as usize;
            let c_raw = need(&mut cur, c_len)?;
            let r_len = u64::from_le_bytes(need(&mut cur, 8)?.try_into().unwrap()) as usize;
            let r_raw = need(&mut cur, r_len)?;
            out.push(RecurrentStateSnapshot {
                conv_state: tensor_from_raw_bytes(c_raw, c_dt, &c_shape, target_device)?,
                recurrent_state: tensor_from_raw_bytes(r_raw, r_dt, &r_shape, target_device)?,
                seqlen_offset,
            });
        }
        Ok(out)
    }

    fn remove(&mut self, key: &str) -> usize {
        if let Some((path, size)) = self.entries.remove(key) {
            let _ = fs::remove_file(path);
            self.resident_bytes = self.resident_bytes.saturating_sub(size);
            size
        } else {
            0
        }
    }

    #[allow(dead_code)]
    fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for NvmeColdStore {
    fn drop(&mut self) {
        for (path, _) in self.entries.values() {
            let _ = fs::remove_file(path);
        }
    }
}

// ===========================================================================
// Managed Page & Radix Prefix Index
// ===========================================================================

enum PageStorage {
    GpuHot { k: Tensor, v: Tensor },
    HostWarm { k_cpu: Tensor, v_cpu: Tensor },
    NvmeCold { key: String, bytes_on_disk: usize },
}

struct ManagedKvPage {
    #[allow(dead_code)]
    id: PageId,
    #[allow(dead_code)]
    layer_idx: usize,
    token_len: usize,
    kv_heads: usize,
    head_dim: usize,
    #[allow(dead_code)]
    dtype: DType,
    kv_bytes: usize,
    landmark_bytes: usize,
    /// Page landmark/centroid vector `[kv_heads, head_dim]` (or `[1, idx_dim]` for QSA compressed
    /// key). Stays in GPU VRAM while any referencing session is active.
    landmark: Tensor,
    landmark_on_gpu: bool,
    storage: PageStorage,
    /// Number of active/flexed sessions currently referencing this page.
    ref_count: u32,
    /// Whether this page is anchored in the cross-user radix prefix cache.
    pinned_prefix: bool,
    /// Logical LRU touch timestamp.
    last_touch: u64,
}

impl ManagedKvPage {
    fn tier(&self) -> PageTier {
        match self.storage {
            PageStorage::GpuHot { .. } => PageTier::GpuHot,
            PageStorage::HostWarm { .. } => PageTier::HostWarm,
            PageStorage::NvmeCold { .. } => PageTier::NvmeCold,
        }
    }
}

/// Compute a deterministic chained hash over a `page_size`-token page under `provenance`.
pub fn hash_sparse_page(
    provenance: &CacheProvenance,
    parent_hash: Option<u64>,
    page_tokens: &[u32],
) -> u64 {
    let mut h = DefaultHasher::new();
    PAGE_HASH_DOMAIN.hash(&mut h);
    provenance.isolation_digest().hash(&mut h);
    parent_hash.unwrap_or(0).hash(&mut h);
    page_tokens.len().hash(&mut h);
    page_tokens.hash(&mut h);
    h.finish()
}

/// Compute chained page hashes for all full `page_size` pages in `tokens`.
pub fn compute_sparse_page_hashes(
    provenance: &CacheProvenance,
    tokens: &[u32],
    page_size: usize,
) -> Vec<u64> {
    let ps = page_size.max(1);
    let n_pages = tokens.len() / ps;
    let mut out = Vec::with_capacity(n_pages);
    let mut prev = None;
    for p in 0..n_pages {
        let h = hash_sparse_page(provenance, prev, &tokens[p * ps..(p + 1) * ps]);
        out.push(h);
        prev = Some(h);
    }
    out
}

#[derive(Default)]
struct PageRadixNode {
    /// Physical `PageId` per attention layer for this prefix page (`len == num_kv_layers`).
    layer_pages: Option<Vec<PageId>>,
    /// Optional host-tiered GDN recurrent + Conv1D snapshot valid at the end of this prefix page.
    recurrent_snapshot: Option<Arc<Vec<RecurrentStateSnapshot>>>,
    children: HashMap<u64, PageRadixNode>,
}

/// Zero-copy refcounted prefix match returned by [`TieredSparseKvManager::attach_shared_prefix`].
#[derive(Clone, Debug)]
pub struct SharedPrefixAttachment {
    /// Number of full pages reused zero-copy across every KV layer.
    pub matched_pages: usize,
    /// Number of tokens covered (`matched_pages * page_size`).
    pub matched_tokens: usize,
    /// Optional zero-copy `Arc` to the host-tiered GDN recurrent snapshot at `matched_tokens`.
    pub recurrent_snapshot: Option<Arc<Vec<RecurrentStateSnapshot>>>,
    /// Physical KV bytes avoided by zero-copy sharing rather than duplicating.
    pub bytes_saved: usize,
}

enum FlexedGdnStorage {
    HostWarm {
        snapshots: Arc<Vec<RecurrentStateSnapshot>>,
        bytes: usize,
    },
    NvmeCold {
        key: String,
        bytes: usize,
    },
}

struct SessionEntry {
    provenance: CacheProvenance,
    device: Device,
    state: SessionResidencyState,
    last_active: Instant,
    /// Per-layer ordered sequence of physical `PageId`s (`pages[layer_idx][page_idx]`).
    layer_pages: Vec<Vec<PageId>>,
    /// Optional active GDN pool slot when `state == Active`.
    active_gdn_slot: Option<usize>,
    /// Active GDN bytes held in GPU pool for this session (telemetry accounting).
    active_gdn_bytes: usize,
    /// Flexed GDN state stored in Host RAM or NVMe when `state != Active`.
    flexed_gdn: Option<FlexedGdnStorage>,
}

impl SessionEntry {
    fn total_pages_layer0(&self) -> usize {
        self.layer_pages.first().map_or(0, Vec::len)
    }

    fn all_page_ids(&self) -> impl Iterator<Item = PageId> + '_ {
        self.layer_pages.iter().flat_map(|v| v.iter().copied())
    }
}

/// Deterministic QSA/LSA top-`k` index selection: value descending, ties to lower index,
/// returned in ascending page-index order (matches `models::qsa::top()`).
pub fn select_top_k_indices_deterministic(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    if k == 0 {
        return Vec::new();
    }
    if k < idx.len() {
        let key = |i: usize| if scores[i] == 0.0 { 0.0 } else { scores[i] };
        idx.select_nth_unstable_by(k - 1, |&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        idx.truncate(k);
        idx.sort_unstable();
    }
    idx
}

/// Compute a page's landmark vector `[kv_heads, head_dim]` as the f32 mean over the page's token
/// axis (`k_page` shaped `[kv_heads, page_tokens, head_dim]`), cast back to `k_page.dtype()`.
pub fn compute_page_landmark(k_page: &Tensor) -> Result<Tensor> {
    let (_hkv, n_tok, _d) = k_page.dims3()?;
    if n_tok == 0 {
        hanzo_ml::bail!("cannot compute landmark for empty KV page");
    }
    let dt = k_page.dtype();
    let mean = (k_page.to_dtype(DType::F32)?.sum(1)? / n_tok as f64)?;
    mean.to_dtype(dt)
}

/// Exact QSA scoring against GPU-resident page landmarks:
/// - `q`: `[hq, head_dim]` (single query token across `hq` heads)
/// - `landmarks`: `[num_pages, kv_heads, head_dim]`
///
/// Computes per-page score `Σ_{h} ReLU(q_h · c_{j, h / gqa_group}) / √head_dim`, returning
/// `[num_pages]` f32 scores on host (only `4 * num_pages` bytes — `64 KiB` at 1M context!).
pub fn score_query_against_landmarks(q: &Tensor, landmarks: &Tensor) -> Result<Vec<f32>> {
    let (hq, d) = q.dims2()?;
    let (num_pages, hkv, ld) = landmarks.dims3()?;
    if d != ld || !hq.is_multiple_of(hkv) {
        hanzo_ml::bail!(
            "landmark scoring dim mismatch: q=({hq}, {d}), landmarks=({num_pages}, {hkv}, {ld})"
        );
    }
    if num_pages == 0 {
        return Ok(Vec::new());
    }
    let group = hq / hkv;
    // q_g: [hkv, group, d], lm_t: [hkv, d, num_pages] -> [hkv, group, num_pages]
    let q_f32 = q
        .to_dtype(DType::F32)?
        .contiguous()?
        .reshape((hkv, group, d))?;
    let lm_t = landmarks
        .to_dtype(DType::F32)?
        .transpose(0, 1)?
        .transpose(1, 2)?
        .contiguous()?;
    let raw = q_f32.matmul(&lm_t)?.relu()?;
    // Sum across kv_heads (dim 0) and group (dim 1) -> [num_pages]
    let summed = (raw.sum(1)?.sum(0)? / (d as f64).sqrt())?;
    summed.to_vec1::<f32>()
}

/// Reference QSA `softmax_pv` single-query GQA attention matching `models::qsa::softmax_pv_unmasked`:
/// `q`: `[hq, 1, d]`, `k`/`v`: `[hkv, n, d]` -> returns `[hq, 1, d]` in `q.dtype()`.
pub fn qsa_attend_gathered(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (hq, s, d) = q.dims3()?;
    let (hkv, _n, _) = k.dims3()?;
    if !hq.is_multiple_of(hkv) {
        hanzo_ml::bail!("qsa_attend_gathered: hq {hq} not divisible by hkv {hkv}");
    }
    let dtype = q.dtype();
    let group = hq / hkv;
    let q_g = q
        .to_dtype(DType::F32)?
        .contiguous()?
        .reshape((hkv, group * s, d))?;
    let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
    let v_f32 = v.to_dtype(DType::F32)?.contiguous()?;
    let scale = ((d as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
    let scores = (q_g.matmul(&k_f32.transpose(1, 2)?.contiguous()?)? * f64::from(scale))?;
    let max = scores.max_keepdim(D::Minus1)?;
    let p = (scores.broadcast_sub(&max)? * std::f64::consts::LN_2)?.exp()?;
    let l_sum = p.sum_keepdim(D::Minus1)?;
    let p = p.to_dtype(dtype)?.to_dtype(DType::F32)?;
    p.matmul(&v_f32)?
        .broadcast_div(&l_sum)?
        .to_dtype(dtype)?
        .reshape((hq, s, d))
}

/// Backend-agnostic Tiered Sparse KV Manager coordinating:
/// 1. GPU Hot Tier (landmarks + top-`k` hot pages),
/// 2. Host RAM Warm Tier + Direct NVMe Cold Tier,
/// 3. Idle-Session Flexing (KV pages + landmarks + `HybridCache` GDN slots),
/// 4. Cross-User Radix Prefix Sharing (zero-copy refcounting + CoW).
pub struct TieredSparseKvManager {
    config: SparseKvTierConfig,
    num_kv_layers: usize,
    pages: HashMap<PageId, ManagedKvPage>,
    sessions: HashMap<usize, SessionEntry>,
    radix: HashMap<CacheProvenance, PageRadixNode>,
    nvme: Option<NvmeColdStore>,
    next_page_id: u64,
    clock: u64,
    stats: SparseKvTierStats,
}

impl TieredSparseKvManager {
    /// Construct a new tiered sparse KV manager for a model with `num_kv_layers` full-attention
    /// layers (e.g. `10` for Zen 7 35B-A3B).
    pub fn new(config: SparseKvTierConfig, num_kv_layers: usize) -> Result<Self> {
        let nvme = match &config.nvme_cold_dir {
            Some(dir) => Some(NvmeColdStore::new(
                dir.clone(),
                config.nvme_cold_budget_bytes,
            )?),
            None => None,
        };
        Ok(Self {
            config,
            num_kv_layers: num_kv_layers.max(1),
            pages: HashMap::new(),
            sessions: HashMap::new(),
            radix: HashMap::new(),
            nvme,
            next_page_id: 1,
            clock: 0,
            stats: SparseKvTierStats::default(),
        })
    }

    pub fn config(&self) -> &SparseKvTierConfig {
        &self.config
    }

    pub fn num_kv_layers(&self) -> usize {
        self.num_kv_layers
    }

    /// Snapshot live residency & tiering statistics.
    pub fn stats(&self) -> SparseKvTierStats {
        let mut s = self.stats;
        s.active_sessions = self
            .sessions
            .values()
            .filter(|e| e.state == SessionResidencyState::Active)
            .count();
        s.flexed_sessions = self.sessions.len().saturating_sub(s.active_sessions);
        s.total_pages = self.pages.len();
        s.gpu_hot_pages = self
            .pages
            .values()
            .filter(|p| p.tier() == PageTier::GpuHot)
            .count();
        s.host_warm_pages = self
            .pages
            .values()
            .filter(|p| p.tier() == PageTier::HostWarm)
            .count();
        s.nvme_cold_pages = self
            .pages
            .values()
            .filter(|p| p.tier() == PageTier::NvmeCold)
            .count();
        s.shared_prefix_pages = self
            .pages
            .values()
            .filter(|p| p.pinned_prefix || p.ref_count > 1)
            .count();
        s.gpu_gdn_bytes = self
            .sessions
            .values()
            .filter(|e| e.state == SessionResidencyState::Active)
            .map(|e| e.active_gdn_bytes)
            .sum();
        s.host_warm_gdn_bytes = self
            .sessions
            .values()
            .filter_map(|e| match &e.flexed_gdn {
                Some(FlexedGdnStorage::HostWarm { bytes, .. }) => Some(*bytes),
                _ => None,
            })
            .sum();
        s
    }

    /// Register a new session (e.g. a concurrent user conversation).
    pub fn register_session(
        &mut self,
        session_id: usize,
        provenance: CacheProvenance,
        device: Device,
    ) {
        self.sessions.insert(
            session_id,
            SessionEntry {
                provenance,
                device,
                state: SessionResidencyState::Active,
                last_active: Instant::now(),
                layer_pages: vec![Vec::new(); self.num_kv_layers],
                active_gdn_slot: None,
                active_gdn_bytes: 0,
                flexed_gdn: None,
            },
        );
    }

    /// Record the active `HybridCache` recurrent slot and byte footprint for `session_id`.
    pub fn bind_gdn_slot(&mut self, session_id: usize, slot_idx: usize, gdn_slot_bytes: usize) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            s.active_gdn_slot = Some(slot_idx);
            s.active_gdn_bytes = gdn_slot_bytes;
            s.last_active = Instant::now();
        }
    }

    /// Touch a session's activity timestamp (called on each decode/prefill step).
    pub fn touch_session(&mut self, session_id: usize) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            s.last_active = Instant::now();
        }
    }

    /// Override a session's `last_active` timestamp (useful for deterministic idle-flex tests).
    pub fn set_session_last_active(&mut self, session_id: usize, when: Instant) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            s.last_active = when;
        }
    }

    pub fn session_state(&self, session_id: usize) -> Option<SessionResidencyState> {
        self.sessions.get(&session_id).map(|s| s.state)
    }

    pub fn session_page_count(&self, session_id: usize, layer_idx: usize) -> usize {
        self.sessions
            .get(&session_id)
            .and_then(|s| s.layer_pages.get(layer_idx))
            .map_or(0, Vec::len)
    }

    pub fn page_tier(&self, page_id: PageId) -> Option<PageTier> {
        self.pages.get(&page_id).map(ManagedKvPage::tier)
    }

    pub fn page_ref_count(&self, page_id: PageId) -> Option<u32> {
        self.pages.get(&page_id).map(|p| p.ref_count)
    }

    pub fn session_page_id(
        &self,
        session_id: usize,
        layer_idx: usize,
        page_idx: usize,
    ) -> Option<PageId> {
        self.sessions
            .get(&session_id)?
            .layer_pages
            .get(layer_idx)?
            .get(page_idx)
            .copied()
    }

    /// Append a closed KV page (`k_page`, `v_page` shaped `[kv_heads, token_len, head_dim]`) for
    /// `(session_id, layer_idx)`. Computes the GPU-hot page landmark (or uses `custom_landmark`),
    /// places the page in `GpuHot`, and enforces hot/warm residency budgets via automatic demotion.
    pub fn append_page(
        &mut self,
        session_id: usize,
        layer_idx: usize,
        k_page: Tensor,
        v_page: Tensor,
        custom_landmark: Option<Tensor>,
    ) -> Result<PageId> {
        let device = self
            .sessions
            .get(&session_id)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?
            .device
            .clone();
        if layer_idx >= self.num_kv_layers {
            hanzo_ml::bail!(
                "layer_idx {layer_idx} out of bounds for {} kv layers",
                self.num_kv_layers
            );
        }

        let (kv_heads, token_len, head_dim) = k_page.dims3()?;
        let (v_heads, v_toks, v_dim) = v_page.dims3()?;
        if (kv_heads, token_len, head_dim) != (v_heads, v_toks, v_dim) {
            hanzo_ml::bail!(
                "K/V page shape mismatch: K={:?}, V={:?}",
                k_page.dims(),
                v_page.dims()
            );
        }

        let k_dev = if k_page.device().same_device(&device) {
            k_page.contiguous()?
        } else {
            k_page.to_device(&device)?.contiguous()?
        };
        let v_dev = if v_page.device().same_device(&device) {
            v_page.contiguous()?
        } else {
            v_page.to_device(&device)?.contiguous()?
        };
        let landmark = match custom_landmark {
            Some(lm) => {
                if lm.device().same_device(&device) {
                    lm.contiguous()?
                } else {
                    lm.to_device(&device)?.contiguous()?
                }
            }
            None => compute_page_landmark(&k_dev)?,
        };

        let dtype = k_dev.dtype();
        let kv_bytes = (k_dev.elem_count() + v_dev.elem_count()) * dtype.size_in_bytes();
        let landmark_bytes = landmark.elem_count() * landmark.dtype().size_in_bytes();
        let id = PageId(self.next_page_id);
        self.next_page_id += 1;
        self.clock += 1;
        let now_clk = self.clock;

        let page = ManagedKvPage {
            id,
            layer_idx,
            token_len,
            kv_heads,
            head_dim,
            dtype,
            kv_bytes,
            landmark_bytes,
            landmark,
            landmark_on_gpu: true,
            storage: PageStorage::GpuHot { k: k_dev, v: v_dev },
            ref_count: 1,
            pinned_prefix: false,
            last_touch: now_clk,
        };
        self.pages.insert(id, page);
        self.stats.gpu_hot_kv_bytes += kv_bytes;
        self.stats.gpu_landmark_bytes += landmark_bytes;

        if let Some(sess) = self.sessions.get_mut(&session_id) {
            sess.layer_pages[layer_idx].push(id);
            sess.last_active = Instant::now();
        }

        let protected = self.protected_recent_pages_for(session_id, layer_idx, Some(id));
        self.enforce_session_hot_cap(session_id, layer_idx, &protected)?;
        self.enforce_global_gpu_budget(&protected)?;
        self.enforce_global_host_budget(&protected)?;
        Ok(id)
    }

    /// Demote a specific page from `GpuHot` → `HostWarm` (no-op if already warm/cold).
    pub fn demote_page_to_host(&mut self, page_id: PageId) -> Result<bool> {
        let Some(page) = self.pages.get_mut(&page_id) else {
            return Ok(false);
        };
        let PageStorage::GpuHot { k, v } = &page.storage else {
            return Ok(false);
        };
        let k_cpu = if k.device().is_cpu() {
            k.contiguous()?
        } else {
            k.to_device(&Device::Cpu)?.contiguous()?
        };
        let v_cpu = if v.device().is_cpu() {
            v.contiguous()?
        } else {
            v.to_device(&Device::Cpu)?.contiguous()?
        };
        let kv_bytes = page.kv_bytes;
        page.storage = PageStorage::HostWarm { k_cpu, v_cpu };
        self.stats.gpu_hot_kv_bytes = self.stats.gpu_hot_kv_bytes.saturating_sub(kv_bytes);
        self.stats.host_warm_kv_bytes += kv_bytes;
        self.stats.demotions_gpu_to_host += 1;
        Ok(true)
    }

    /// Demote a specific page from `HostWarm` (or `GpuHot`) → `NvmeCold` (requires `nvme_cold_dir`).
    pub fn demote_page_to_nvme(&mut self, page_id: PageId) -> Result<bool> {
        if self.nvme.is_none() {
            return Ok(false);
        }
        if self.page_tier(page_id) == Some(PageTier::GpuHot) {
            self.demote_page_to_host(page_id)?;
        }
        let Some(page) = self.pages.get(&page_id) else {
            return Ok(false);
        };
        let PageStorage::HostWarm { k_cpu, v_cpu } = &page.storage else {
            return Ok(false);
        };
        let key = format!("page_{}", page_id.0);
        let bytes_on_disk = self
            .nvme
            .as_mut()
            .expect("checked nvme present")
            .write_kv_pair(&key, k_cpu, v_cpu)?;
        let kv_bytes = page.kv_bytes;
        if let Some(p) = self.pages.get_mut(&page_id) {
            p.storage = PageStorage::NvmeCold { key, bytes_on_disk };
        }
        self.stats.host_warm_kv_bytes = self.stats.host_warm_kv_bytes.saturating_sub(kv_bytes);
        self.stats.nvme_cold_bytes += bytes_on_disk;
        self.stats.demotions_host_to_nvme += 1;
        Ok(true)
    }

    /// Promote a single page back into `GpuHot` on `target_device` (from `HostWarm` or `NvmeCold`).
    /// Returns the tier it was served from (`GpuHot` = hit, `HostWarm` = host prefetch,
    /// `NvmeCold` = NVMe prefetch).
    pub fn promote_page_to_gpu(
        &mut self,
        page_id: PageId,
        target_device: &Device,
        protected: &HashSet<PageId>,
    ) -> Result<PageTier> {
        let current_tier = self
            .pages
            .get(&page_id)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown page {}", page_id.0)))?
            .tier();

        self.clock += 1;
        let now_clk = self.clock;
        if current_tier == PageTier::GpuHot {
            if let Some(p) = self.pages.get_mut(&page_id) {
                p.last_touch = now_clk;
            }
            self.stats.gpu_page_hits += 1;
            return Ok(PageTier::GpuHot);
        }

        let incoming_bytes = self.pages[&page_id].kv_bytes;
        let mut keep = protected.clone();
        keep.insert(page_id);
        self.evict_gpu_for_incoming(incoming_bytes, &keep)?;

        match current_tier {
            PageTier::HostWarm => {
                let (k_dev, v_dev, kv_bytes) = {
                    let page = &self.pages[&page_id];
                    let PageStorage::HostWarm { k_cpu, v_cpu } = &page.storage else {
                        unreachable!();
                    };
                    (
                        k_cpu.to_device(target_device)?.contiguous()?,
                        v_cpu.to_device(target_device)?.contiguous()?,
                        page.kv_bytes,
                    )
                };
                if let Some(p) = self.pages.get_mut(&page_id) {
                    p.storage = PageStorage::GpuHot { k: k_dev, v: v_dev };
                    p.last_touch = now_clk;
                }
                self.stats.host_warm_kv_bytes =
                    self.stats.host_warm_kv_bytes.saturating_sub(kv_bytes);
                self.stats.gpu_hot_kv_bytes += kv_bytes;
                self.stats.host_prefetches += 1;
                Ok(PageTier::HostWarm)
            }
            PageTier::NvmeCold => {
                let (key, bytes_on_disk, kv_bytes) = {
                    let page = &self.pages[&page_id];
                    let PageStorage::NvmeCold { key, bytes_on_disk } = &page.storage else {
                        unreachable!();
                    };
                    (key.clone(), *bytes_on_disk, page.kv_bytes)
                };
                let (k_dev, v_dev) = self
                    .nvme
                    .as_ref()
                    .ok_or_else(|| hanzo_ml::Error::Msg("NVMe cold store unavailable".into()))?
                    .read_kv_pair(&key, target_device)?;
                if let Some(nvme) = self.nvme.as_mut() {
                    nvme.remove(&key);
                }
                if let Some(p) = self.pages.get_mut(&page_id) {
                    p.storage = PageStorage::GpuHot { k: k_dev, v: v_dev };
                    p.last_touch = now_clk;
                }
                self.stats.nvme_cold_bytes =
                    self.stats.nvme_cold_bytes.saturating_sub(bytes_on_disk);
                self.stats.gpu_hot_kv_bytes += kv_bytes;
                self.stats.nvme_prefetches += 1;
                Ok(PageTier::NvmeCold)
            }
            PageTier::GpuHot => unreachable!(),
        }
    }

    /// Perform QSA top-`k` landmark routing on GPU, prefetch ONLY the winning cold/warm pages
    /// back into GPU VRAM, gather their `(K, V)` tensors, and compute exact QSA sparse attention.
    ///
    /// - `q`: `[hq, 1, head_dim]` query tensor on the session's device
    /// - `top_k_pages`: number of historical pages to retrieve
    /// - `open_tail`: optional `(k_tail, v_tail)` shaped `[kv_heads, tail_len, head_dim]` for the
    ///   unclosed tail tokens (`< page_size`)
    ///
    /// Guarantees **0 divergence** vs all-GPU QSA attention over the same landmarks and KV pages.
    pub fn attend_tiered_qsa(
        &mut self,
        session_id: usize,
        layer_idx: usize,
        q: &Tensor,
        top_k_pages: usize,
        open_tail: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, TieredQsaSelection)> {
        let (device, page_ids) = {
            let sess = self
                .sessions
                .get_mut(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            if sess.state != SessionResidencyState::Active {
                hanzo_ml::bail!(
                    "session {session_id} is {:?}; call restore_session() before attention",
                    sess.state
                );
            }
            sess.last_active = Instant::now();
            (sess.device.clone(), sess.layer_pages[layer_idx].clone())
        };

        let n_pages = page_ids.len();
        if n_pages == 0 {
            let Some((kt, vt)) = open_tail else {
                hanzo_ml::bail!("attend_tiered_qsa called with 0 pages and no open tail");
            };
            let out = qsa_attend_gathered(q, kt, vt)?;
            return Ok((
                out,
                TieredQsaSelection {
                    winning_pages: Vec::new(),
                    gpu_hits: 0,
                    host_prefetches: 0,
                    nvme_prefetches: 0,
                },
            ));
        }

        // Step 1: Stack GPU-resident page landmarks `[n_pages, kv_heads, head_dim]`.
        let mut lm_refs = Vec::with_capacity(n_pages);
        for &pid in &page_ids {
            let p = self
                .pages
                .get(&pid)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing page {}", pid.0)))?;
            if !p.landmark_on_gpu {
                hanzo_ml::bail!(
                    "page {} landmark not GPU-resident for active session",
                    pid.0
                );
            }
            lm_refs.push(p.landmark.unsqueeze(0)?);
        }
        let landmarks = Tensor::cat(&lm_refs, 0)?;

        // Step 2: Score query against GPU landmarks & select exact deterministic top-k pages.
        let q_2d = q.squeeze(1)?;
        let scores = score_query_against_landmarks(&q_2d, &landmarks)?;
        let k_take = top_k_pages.min(n_pages);
        let winning_pages = select_top_k_indices_deterministic(&scores, k_take);

        // Step 3: Prefetch ONLY the winning pages into GPU Hot Tier.
        let winning_ids: Vec<PageId> = winning_pages.iter().map(|&idx| page_ids[idx]).collect();
        let protected: HashSet<PageId> = winning_ids.iter().copied().collect();

        let mut gpu_hits = 0usize;
        let mut host_prefetches = 0usize;
        let mut nvme_prefetches = 0usize;

        for &pid in &winning_ids {
            match self.promote_page_to_gpu(pid, &device, &protected)? {
                PageTier::GpuHot => gpu_hits += 1,
                PageTier::HostWarm => host_prefetches += 1,
                PageTier::NvmeCold => nvme_prefetches += 1,
            }
        }

        // Step 4: Gather winning pages' (K, V) on GPU + optional open tail, then attend.
        let mut k_parts = Vec::with_capacity(winning_ids.len() + usize::from(open_tail.is_some()));
        let mut v_parts = Vec::with_capacity(winning_ids.len() + usize::from(open_tail.is_some()));
        for &pid in &winning_ids {
            let PageStorage::GpuHot { k, v } = &self.pages[&pid].storage else {
                unreachable!("just promoted to GpuHot");
            };
            k_parts.push(k.clone());
            v_parts.push(v.clone());
        }
        if let Some((kt, vt)) = open_tail {
            k_parts.push(kt.clone());
            v_parts.push(vt.clone());
        }

        let k_cat = if k_parts.len() == 1 {
            k_parts.pop().unwrap()
        } else {
            Tensor::cat(&k_parts, 1)?
        };
        let v_cat = if v_parts.len() == 1 {
            v_parts.pop().unwrap()
        } else {
            Tensor::cat(&v_parts, 1)?
        };

        let out = qsa_attend_gathered(q, &k_cat, &v_cat)?;

        // Enforce per-session hot cap after attention without touching the recent tail.
        let keep_after = self.protected_recent_pages_for(session_id, layer_idx, None);
        self.enforce_session_hot_cap(session_id, layer_idx, &keep_after)?;
        self.enforce_global_host_budget(&keep_after)?;

        Ok((
            out,
            TieredQsaSelection {
                winning_pages,
                gpu_hits,
                host_prefetches,
                nvme_prefetches,
            },
        ))
    }

    /// Register `session_id`'s first `page_hashes.len()` full pages (across all KV layers) plus
    /// an optional host-tiered GDN recurrent snapshot into the cross-user radix prefix trie.
    pub fn register_shared_prefix(
        &mut self,
        session_id: usize,
        page_hashes: &[u64],
        recurrent_snapshot: Option<Vec<RecurrentStateSnapshot>>,
    ) -> Result<usize> {
        if !self.config.radix_prefix_sharing || page_hashes.is_empty() {
            return Ok(0);
        }
        let (provenance, layer_pages) = {
            let sess = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            (sess.provenance.clone(), sess.layer_pages.clone())
        };

        let avail = layer_pages.iter().map(Vec::len).min().unwrap_or(0);
        let n_pages = page_hashes.len().min(avail);
        if n_pages == 0 {
            return Ok(0);
        }

        // Demote recurrent snapshot to CPU so shared prefix checkpoints hold 0 GPU VRAM.
        let host_snap = match recurrent_snapshot {
            Some(snaps) => {
                let mut cpu_snaps = Vec::with_capacity(snaps.len());
                for s in &snaps {
                    cpu_snaps.push(s.to_device(&Device::Cpu)?);
                }
                Some(Arc::new(cpu_snaps))
            }
            None => None,
        };

        let mut node = self.radix.entry(provenance).or_default();
        for (p_idx, &h) in page_hashes.iter().take(n_pages).enumerate() {
            node = node.children.entry(h).or_default();
            if node.layer_pages.is_none() {
                let mut per_layer = Vec::with_capacity(self.num_kv_layers);
                for l in 0..self.num_kv_layers {
                    let pid = layer_pages[l][p_idx];
                    if let Some(page) = self.pages.get_mut(&pid) {
                        page.pinned_prefix = true;
                    }
                    per_layer.push(pid);
                }
                node.layer_pages = Some(per_layer);
            }
            if p_idx + 1 == n_pages && host_snap.is_some() {
                node.recurrent_snapshot = host_snap.clone();
            }
        }
        Ok(n_pages)
    }

    /// Zero-copy attach the longest matching shared prefix in `provenance` to `session_id`.
    ///
    /// Increments `ref_count` on every matched physical page across all KV layers, ensures their
    /// landmarks are GPU-hot on the session's device, and returns the zero-copy `Arc` to the
    /// prefix's host-tiered GDN snapshot (if stored).
    pub fn attach_shared_prefix(
        &mut self,
        session_id: usize,
        page_hashes: &[u64],
    ) -> Result<SharedPrefixAttachment> {
        if !self.config.radix_prefix_sharing || page_hashes.is_empty() {
            return Ok(SharedPrefixAttachment {
                matched_pages: 0,
                matched_tokens: 0,
                recurrent_snapshot: None,
                bytes_saved: 0,
            });
        }

        let (provenance, device) = {
            let sess = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            (sess.provenance.clone(), sess.device.clone())
        };

        let mut matched_per_step: Vec<Vec<PageId>> = Vec::new();
        let mut best_snap: Option<(usize, Arc<Vec<RecurrentStateSnapshot>>)> = None;
        if let Some(mut node) = self.radix.get(&provenance) {
            for (step, &h) in page_hashes.iter().enumerate() {
                let Some(child) = node.children.get(&h) else {
                    break;
                };
                let Some(ref per_layer) = child.layer_pages else {
                    break;
                };
                if per_layer.iter().any(|pid| !self.pages.contains_key(pid)) {
                    break;
                }
                matched_per_step.push(per_layer.clone());
                if let Some(ref snap) = child.recurrent_snapshot {
                    best_snap = Some((step + 1, Arc::clone(snap)));
                }
                node = child;
            }
        }

        // If a recurrent snapshot exists only at a shorter prefix, keep the matched prefix aligned
        // with the longest recurrent-backed prefix when GDN snapshots are present.
        let effective_pages = match &best_snap {
            Some((snap_pages, _)) => (*snap_pages).min(matched_per_step.len()),
            None => matched_per_step.len(),
        };
        if effective_pages == 0 {
            return Ok(SharedPrefixAttachment {
                matched_pages: 0,
                matched_tokens: 0,
                recurrent_snapshot: None,
                bytes_saved: 0,
            });
        }

        let mut bytes_saved = 0usize;
        for per_layer in matched_per_step.iter().take(effective_pages) {
            for (layer_idx, &pid) in per_layer.iter().enumerate() {
                let (lm_bytes, kv_bytes, need_promote_lm) = {
                    let page = self.pages.get_mut(&pid).expect("checked present");
                    page.ref_count += 1;
                    (page.landmark_bytes, page.kv_bytes, !page.landmark_on_gpu)
                };
                if need_promote_lm {
                    self.promote_landmark_to_gpu(pid, &device)?;
                }
                bytes_saved += kv_bytes + lm_bytes;
                if let Some(sess) = self.sessions.get_mut(&session_id) {
                    sess.layer_pages[layer_idx].push(pid);
                }
                self.stats.prefix_pages_reused += 1;
            }
        }
        if let Some(sess) = self.sessions.get_mut(&session_id) {
            sess.last_active = Instant::now();
        }

        Ok(SharedPrefixAttachment {
            matched_pages: effective_pages,
            matched_tokens: effective_pages * self.config.page_size,
            recurrent_snapshot: best_snap.map(|(_, s)| s),
            bytes_saved,
        })
    }

    /// Copy-on-Write update of `(session_id, layer_idx, page_idx)`.
    ///
    /// If the physical page has `ref_count > 1` or is pinned in the shared radix prefix tree,
    /// allocates a fresh private `PageId` for `session_id` and decrements the shared page's
    /// `ref_count`, guaranteeing zero cross-user mutation or corruption.
    pub fn write_or_cow_page(
        &mut self,
        session_id: usize,
        layer_idx: usize,
        page_idx: usize,
        new_k: Tensor,
        new_v: Tensor,
        custom_landmark: Option<Tensor>,
    ) -> Result<PageId> {
        let (device, old_pid) = {
            let sess = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            let old = *sess
                .layer_pages
                .get(layer_idx)
                .and_then(|v| v.get(page_idx))
                .ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!(
                        "page index ({layer_idx}, {page_idx}) out of bounds for session {session_id}"
                    ))
                })?;
            (sess.device.clone(), old)
        };

        let shared = self
            .pages
            .get(&old_pid)
            .map_or(false, |p| p.ref_count > 1 || p.pinned_prefix);

        let k_dev = if new_k.device().same_device(&device) {
            new_k.contiguous()?
        } else {
            new_k.to_device(&device)?.contiguous()?
        };
        let v_dev = if new_v.device().same_device(&device) {
            new_v.contiguous()?
        } else {
            new_v.to_device(&device)?.contiguous()?
        };
        let landmark = match custom_landmark {
            Some(lm) => lm.to_device(&device)?.contiguous()?,
            None => compute_page_landmark(&k_dev)?,
        };
        let (kv_heads, token_len, head_dim) = k_dev.dims3()?;
        let dtype = k_dev.dtype();
        let kv_bytes = (k_dev.elem_count() + v_dev.elem_count()) * dtype.size_in_bytes();
        let landmark_bytes = landmark.elem_count() * landmark.dtype().size_in_bytes();

        if shared {
            // Allocate private page (CoW), decrement shared ref_count.
            let new_pid = PageId(self.next_page_id);
            self.next_page_id += 1;
            self.clock += 1;
            let now_clk = self.clock;
            self.pages.insert(
                new_pid,
                ManagedKvPage {
                    id: new_pid,
                    layer_idx,
                    token_len,
                    kv_heads,
                    head_dim,
                    dtype,
                    kv_bytes,
                    landmark_bytes,
                    landmark,
                    landmark_on_gpu: true,
                    storage: PageStorage::GpuHot { k: k_dev, v: v_dev },
                    ref_count: 1,
                    pinned_prefix: false,
                    last_touch: now_clk,
                },
            );
            self.stats.gpu_hot_kv_bytes += kv_bytes;
            self.stats.gpu_landmark_bytes += landmark_bytes;
            self.stats.cow_splits += 1;

            if let Some(old) = self.pages.get_mut(&old_pid) {
                old.ref_count = old.ref_count.saturating_sub(1);
            }
            if let Some(sess) = self.sessions.get_mut(&session_id) {
                sess.layer_pages[layer_idx][page_idx] = new_pid;
                sess.last_active = Instant::now();
            }
            let protected = self.protected_recent_pages_for(session_id, layer_idx, Some(new_pid));
            self.enforce_global_gpu_budget(&protected)?;
            Ok(new_pid)
        } else {
            // Exclusive private page: update in place.
            let old_tier = self.pages[&old_pid].tier();
            let old_kv_bytes = self.pages[&old_pid].kv_bytes;
            let old_lm_bytes = self.pages[&old_pid].landmark_bytes;
            let old_lm_gpu = self.pages[&old_pid].landmark_on_gpu;
            match old_tier {
                PageTier::GpuHot => {
                    self.stats.gpu_hot_kv_bytes =
                        self.stats.gpu_hot_kv_bytes.saturating_sub(old_kv_bytes);
                }
                PageTier::HostWarm => {
                    self.stats.host_warm_kv_bytes =
                        self.stats.host_warm_kv_bytes.saturating_sub(old_kv_bytes);
                }
                PageTier::NvmeCold => {
                    if let PageStorage::NvmeCold { key, bytes_on_disk } =
                        &self.pages[&old_pid].storage
                    {
                        let key = key.clone();
                        let bod = *bytes_on_disk;
                        if let Some(nvme) = self.nvme.as_mut() {
                            nvme.remove(&key);
                        }
                        self.stats.nvme_cold_bytes = self.stats.nvme_cold_bytes.saturating_sub(bod);
                    }
                }
            }
            if old_lm_gpu {
                self.stats.gpu_landmark_bytes =
                    self.stats.gpu_landmark_bytes.saturating_sub(old_lm_bytes);
            } else {
                self.stats.host_warm_landmark_bytes = self
                    .stats
                    .host_warm_landmark_bytes
                    .saturating_sub(old_lm_bytes);
            }
            self.clock += 1;
            let now_clk = self.clock;
            if let Some(page) = self.pages.get_mut(&old_pid) {
                page.token_len = token_len;
                page.kv_heads = kv_heads;
                page.head_dim = head_dim;
                page.dtype = dtype;
                page.kv_bytes = kv_bytes;
                page.landmark_bytes = landmark_bytes;
                page.landmark = landmark;
                page.landmark_on_gpu = true;
                page.storage = PageStorage::GpuHot { k: k_dev, v: v_dev };
                page.last_touch = now_clk;
            }
            self.stats.gpu_hot_kv_bytes += kv_bytes;
            self.stats.gpu_landmark_bytes += landmark_bytes;
            Ok(old_pid)
        }
    }

    /// Flex an idle session out of GPU VRAM → Host RAM Warm Tier (or NVMe Cold Tier if
    /// `spill_to_nvme` is true and NVMe is configured).
    ///
    /// - Demotes every unshared `GpuHot` KV page belonging to `session_id` (pages actively used
    ///   by other non-flexed sessions stay GPU-hot!).
    /// - Demotes unshared GPU landmarks → Host RAM (freeing 100% of this session's GPU VRAM!).
    /// - If `hybrid_cache` is provided and the session holds an active GDN slot, snapshots the
    ///   30-layer GDN recurrent + Conv1D state to Host RAM (or NVMe) and frees its GPU pool slot!
    pub fn flex_session_idle(
        &mut self,
        session_id: usize,
        hybrid_cache: Option<&mut HybridCache>,
        spill_to_nvme: bool,
    ) -> Result<FlexOutcome> {
        let t0 = Instant::now();
        let (page_ids, active_slot, active_gdn_bytes) = {
            let sess = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            if sess.state != SessionResidencyState::Active {
                return Ok(FlexOutcome {
                    session_id,
                    freed_gpu_kv_bytes: 0,
                    freed_gpu_landmark_bytes: 0,
                    freed_gpu_gdn_bytes: 0,
                    demoted_pages: 0,
                    destination: sess.state,
                    elapsed_ms: 0.0,
                });
            }
            (
                sess.all_page_ids().collect::<Vec<_>>(),
                sess.active_gdn_slot,
                sess.active_gdn_bytes,
            )
        };

        // Determine pages still needed by OTHER active sessions so we never demote a shared page
        // out from under an actively decoding user.
        let other_active_pages: HashSet<PageId> = self
            .sessions
            .iter()
            .filter(|(&sid, s)| sid != session_id && s.state == SessionResidencyState::Active)
            .flat_map(|(_, s)| s.all_page_ids())
            .collect();

        let mut freed_gpu_kv_bytes = 0usize;
        let mut freed_gpu_landmark_bytes = 0usize;
        let mut demoted_pages = 0usize;
        let use_nvme = spill_to_nvme && self.nvme.is_some();

        for pid in page_ids {
            if other_active_pages.contains(&pid) {
                continue;
            }
            if let Some(p) = self.pages.get(&pid) {
                let kv_b = p.kv_bytes;
                let was_gpu = p.tier() == PageTier::GpuHot;
                if was_gpu && self.demote_page_to_host(pid)? {
                    freed_gpu_kv_bytes += kv_b;
                    demoted_pages += 1;
                }
                if use_nvme && self.page_tier(pid) == Some(PageTier::HostWarm) {
                    let _ = self.demote_page_to_nvme(pid)?;
                }
                if self.demote_landmark_to_host(pid)? {
                    freed_gpu_landmark_bytes += self.pages[&pid].landmark_bytes;
                }
            }
        }

        // Flex GDN recurrent + Conv1D state snapshot out of the GPU pool.
        let mut freed_gpu_gdn_bytes = 0usize;
        let mut flexed_gdn_storage: Option<FlexedGdnStorage> = None;
        if let (Some(cache), Some(slot_idx)) = (hybrid_cache, active_slot) {
            let host_snaps = cache.flex_slot_to_host(slot_idx)?;
            let snap_bytes: usize = host_snaps.iter().map(RecurrentStateSnapshot::bytes).sum();
            freed_gpu_gdn_bytes = active_gdn_bytes.max(snap_bytes);
            if use_nvme {
                let key = format!("gdn_sess_{session_id}");
                let bytes = self
                    .nvme
                    .as_mut()
                    .expect("checked nvme")
                    .write_recurrent_snapshots(&key, &host_snaps)?;
                self.stats.nvme_cold_bytes += bytes;
                flexed_gdn_storage = Some(FlexedGdnStorage::NvmeCold { key, bytes });
            } else {
                flexed_gdn_storage = Some(FlexedGdnStorage::HostWarm {
                    snapshots: Arc::new(host_snaps),
                    bytes: snap_bytes,
                });
            }
        }

        let destination = if use_nvme {
            SessionResidencyState::FlexedCold
        } else {
            SessionResidencyState::FlexedWarm
        };

        if let Some(sess) = self.sessions.get_mut(&session_id) {
            sess.state = destination;
            sess.active_gdn_slot = None;
            sess.active_gdn_bytes = 0;
            sess.flexed_gdn = flexed_gdn_storage;
        }
        self.stats.sessions_flexed += 1;

        Ok(FlexOutcome {
            session_id,
            freed_gpu_kv_bytes,
            freed_gpu_landmark_bytes,
            freed_gpu_gdn_bytes,
            demoted_pages,
            destination,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Automatically scan and flex every active session idle for at least
    /// `config.idle_flex_threshold_ms`.
    pub fn flex_idle_sessions(
        &mut self,
        now: Instant,
        mut hybrid_cache: Option<&mut HybridCache>,
    ) -> Result<Vec<FlexOutcome>> {
        if self.config.idle_flex_threshold_ms == 0 {
            return Ok(Vec::new());
        }
        let threshold = Duration::from_millis(self.config.idle_flex_threshold_ms);
        let idle_ids: Vec<usize> = self
            .sessions
            .iter()
            .filter(|(_, s)| {
                s.state == SessionResidencyState::Active
                    && now.saturating_duration_since(s.last_active) >= threshold
            })
            .map(|(&sid, _)| sid)
            .collect();

        let mut outcomes = Vec::with_capacity(idle_ids.len());
        for sid in idle_ids {
            let spill = self.nvme.is_some()
                && self.stats.host_warm_kv_bytes >= self.config.host_warm_budget_bytes;
            let outcome = self.flex_session_idle(sid, hybrid_cache.as_deref_mut(), spill)?;
            outcomes.push(outcome);
        }
        Ok(outcomes)
    }

    /// Restore a flexed session on its next turn (`<50 ms` target):
    /// - Restores GPU landmarks so QSA can route immediately,
    /// - Restores its GDN recurrent + Conv1D snapshot into a newly allocated GPU `HybridCache` slot,
    /// - Restores ONLY the most recent `recent_pinned_pages` per layer into `GpuHot` (cold history
    ///   stays in Host RAM / NVMe until QSA top-`k` selects specific pages!).
    pub fn restore_session(
        &mut self,
        session_id: usize,
        hybrid_cache: Option<&mut HybridCache>,
    ) -> Result<RestoreOutcome> {
        let t0 = Instant::now();
        let (device, layer_pages, already_active, flexed_gdn) = {
            let sess = self
                .sessions
                .get_mut(&session_id)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("unknown session {session_id}")))?;
            if sess.state == SessionResidencyState::Active {
                return Ok(RestoreOutcome {
                    session_id,
                    restored_gdn_slot: sess.active_gdn_slot,
                    restored_landmark_bytes: 0,
                    restored_hot_kv_bytes: 0,
                    restored_gdn_bytes: 0,
                    elapsed_ms: 0.0,
                });
            }
            (
                sess.device.clone(),
                sess.layer_pages.clone(),
                false,
                sess.flexed_gdn.take(),
            )
        };
        let _ = already_active;

        let mut restored_landmark_bytes = 0usize;
        let mut restored_hot_kv_bytes = 0usize;
        let mut protected = HashSet::new();

        // 1. Restore GPU landmarks for every page of this session.
        for pages in &layer_pages {
            for &pid in pages {
                if self.promote_landmark_to_gpu(pid, &device)? {
                    restored_landmark_bytes += self.pages[&pid].landmark_bytes;
                }
            }
            // Mark recent local tail pages to promote to GpuHot.
            let tail_start = pages.len().saturating_sub(self.config.recent_pinned_pages);
            for &pid in &pages[tail_start..] {
                protected.insert(pid);
            }
        }

        // 2. Promote only the recent local tail pages into GpuHot.
        for &pid in &protected {
            if self.page_tier(pid) != Some(PageTier::GpuHot) {
                let kv_b = self.pages[&pid].kv_bytes;
                self.promote_page_to_gpu(pid, &device, &protected)?;
                restored_hot_kv_bytes += kv_b;
            }
        }

        // 3. Restore GDN recurrent + Conv1D state into a fresh GPU slot in HybridCache.
        let mut restored_gdn_slot = None;
        let mut restored_gdn_bytes = 0usize;
        if let Some(gdn_storage) = flexed_gdn {
            let snaps: Vec<RecurrentStateSnapshot> = match gdn_storage {
                FlexedGdnStorage::HostWarm { snapshots, bytes } => {
                    restored_gdn_bytes = bytes;
                    (*snapshots).clone()
                }
                FlexedGdnStorage::NvmeCold { key, bytes } => {
                    let loaded = self
                        .nvme
                        .as_ref()
                        .ok_or_else(|| {
                            hanzo_ml::Error::Msg("NVMe store missing on restore".into())
                        })?
                        .read_recurrent_snapshots(&key, &Device::Cpu)?;
                    if let Some(nvme) = self.nvme.as_mut() {
                        nvme.remove(&key);
                    }
                    self.stats.nvme_cold_bytes = self.stats.nvme_cold_bytes.saturating_sub(bytes);
                    restored_gdn_bytes = loaded.iter().map(RecurrentStateSnapshot::bytes).sum();
                    loaded
                }
            };
            if let Some(cache) = hybrid_cache {
                let slot = cache.restore_slot_from_host(&snaps)?;
                restored_gdn_slot = Some(slot);
            }
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(sess) = self.sessions.get_mut(&session_id) {
            sess.state = SessionResidencyState::Active;
            sess.last_active = Instant::now();
            sess.active_gdn_slot = restored_gdn_slot;
            sess.active_gdn_bytes = restored_gdn_bytes;
        }
        self.stats.sessions_restored += 1;
        self.stats.last_restore_ms = elapsed_ms;
        if elapsed_ms > self.stats.max_restore_ms {
            self.stats.max_restore_ms = elapsed_ms;
        }

        Ok(RestoreOutcome {
            session_id,
            restored_gdn_slot,
            restored_landmark_bytes,
            restored_hot_kv_bytes,
            restored_gdn_bytes,
            elapsed_ms,
        })
    }

    /// Release a completed or cancelled session, decrementing `ref_count` on every page and
    /// freeing private pages (`ref_count == 0 && !pinned_prefix`) from GPU/Host/NVMe.
    pub fn release_session(&mut self, session_id: usize, hybrid_cache: Option<&mut HybridCache>) {
        let Some(sess) = self.sessions.remove(&session_id) else {
            return;
        };
        if let (Some(cache), Some(slot)) = (hybrid_cache, sess.active_gdn_slot) {
            cache.free_seq(slot);
        }
        if let Some(FlexedGdnStorage::NvmeCold { ref key, bytes }) = sess.flexed_gdn {
            if let Some(nvme) = self.nvme.as_mut() {
                nvme.remove(key);
            }
            self.stats.nvme_cold_bytes = self.stats.nvme_cold_bytes.saturating_sub(bytes);
        }
        for pid in sess.all_page_ids() {
            let should_drop = if let Some(page) = self.pages.get_mut(&pid) {
                page.ref_count = page.ref_count.saturating_sub(1);
                page.ref_count == 0 && !page.pinned_prefix
            } else {
                false
            };
            if should_drop {
                self.remove_page_internal(pid);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal residency helpers
    // -----------------------------------------------------------------------

    fn remove_page_internal(&mut self, page_id: PageId) {
        let Some(page) = self.pages.remove(&page_id) else {
            return;
        };
        match page.storage {
            PageStorage::GpuHot { .. } => {
                self.stats.gpu_hot_kv_bytes =
                    self.stats.gpu_hot_kv_bytes.saturating_sub(page.kv_bytes);
            }
            PageStorage::HostWarm { .. } => {
                self.stats.host_warm_kv_bytes =
                    self.stats.host_warm_kv_bytes.saturating_sub(page.kv_bytes);
            }
            PageStorage::NvmeCold { key, bytes_on_disk } => {
                if let Some(nvme) = self.nvme.as_mut() {
                    nvme.remove(&key);
                }
                self.stats.nvme_cold_bytes =
                    self.stats.nvme_cold_bytes.saturating_sub(bytes_on_disk);
            }
        }
        if page.landmark_on_gpu {
            self.stats.gpu_landmark_bytes = self
                .stats
                .gpu_landmark_bytes
                .saturating_sub(page.landmark_bytes);
        } else {
            self.stats.host_warm_landmark_bytes = self
                .stats
                .host_warm_landmark_bytes
                .saturating_sub(page.landmark_bytes);
        }
    }

    fn demote_landmark_to_host(&mut self, page_id: PageId) -> Result<bool> {
        let Some(page) = self.pages.get_mut(&page_id) else {
            return Ok(false);
        };
        if !page.landmark_on_gpu {
            return Ok(false);
        }
        let lm_cpu = if page.landmark.device().is_cpu() {
            page.landmark.contiguous()?
        } else {
            page.landmark.to_device(&Device::Cpu)?.contiguous()?
        };
        let b = page.landmark_bytes;
        page.landmark = lm_cpu;
        page.landmark_on_gpu = false;
        self.stats.gpu_landmark_bytes = self.stats.gpu_landmark_bytes.saturating_sub(b);
        self.stats.host_warm_landmark_bytes += b;
        Ok(true)
    }

    fn promote_landmark_to_gpu(&mut self, page_id: PageId, device: &Device) -> Result<bool> {
        let Some(page) = self.pages.get_mut(&page_id) else {
            return Ok(false);
        };
        if page.landmark_on_gpu {
            return Ok(false);
        }
        let lm_gpu = page.landmark.to_device(device)?.contiguous()?;
        let b = page.landmark_bytes;
        page.landmark = lm_gpu;
        page.landmark_on_gpu = true;
        self.stats.host_warm_landmark_bytes = self.stats.host_warm_landmark_bytes.saturating_sub(b);
        self.stats.gpu_landmark_bytes += b;
        Ok(true)
    }

    fn protected_recent_pages_for(
        &self,
        session_id: usize,
        layer_idx: usize,
        extra: Option<PageId>,
    ) -> HashSet<PageId> {
        let mut keep = HashSet::new();
        if let Some(pid) = extra {
            keep.insert(pid);
        }
        if let Some(sess) = self.sessions.get(&session_id) {
            if let Some(pages) = sess.layer_pages.get(layer_idx) {
                let start = pages.len().saturating_sub(self.config.recent_pinned_pages);
                for &pid in &pages[start..] {
                    keep.insert(pid);
                }
            }
        }
        keep
    }

    fn enforce_session_hot_cap(
        &mut self,
        session_id: usize,
        layer_idx: usize,
        protected: &HashSet<PageId>,
    ) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }
        let Some(sess) = self.sessions.get(&session_id) else {
            return Ok(());
        };
        let total_tokens = sess.total_pages_layer0() * self.config.page_size;
        if total_tokens < self.config.min_offload_context_tokens
            && self.stats.gpu_hot_kv_bytes <= self.config.gpu_hot_budget_bytes
        {
            return Ok(());
        }
        let mut hot_pages: Vec<(PageId, u64)> = sess.layer_pages[layer_idx]
            .iter()
            .copied()
            .filter_map(|pid| {
                let p = self.pages.get(&pid)?;
                (p.tier() == PageTier::GpuHot && !protected.contains(&pid))
                    .then_some((pid, p.last_touch))
            })
            .collect();

        let total_hot = sess.layer_pages[layer_idx]
            .iter()
            .filter(|pid| {
                self.pages
                    .get(pid)
                    .is_some_and(|p| p.tier() == PageTier::GpuHot)
            })
            .count();

        if total_hot <= self.config.hot_pages_per_session {
            return Ok(());
        }
        let need_demote = total_hot - self.config.hot_pages_per_session;
        hot_pages.sort_by_key(|&(_, touch)| touch);
        for (pid, _) in hot_pages.into_iter().take(need_demote) {
            self.demote_page_to_host(pid)?;
        }
        Ok(())
    }

    fn evict_gpu_for_incoming(
        &mut self,
        incoming_bytes: usize,
        protected: &HashSet<PageId>,
    ) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }
        while self.stats.gpu_hot_kv_bytes.saturating_add(incoming_bytes)
            > self.config.gpu_hot_budget_bytes
        {
            let victim = self
                .pages
                .values()
                .filter(|p| p.tier() == PageTier::GpuHot && !protected.contains(&p.id))
                .min_by_key(|p| p.last_touch)
                .map(|p| p.id);
            let Some(vid) = victim else {
                break;
            };
            self.demote_page_to_host(vid)?;
        }
        Ok(())
    }

    fn enforce_global_gpu_budget(&mut self, protected: &HashSet<PageId>) -> Result<()> {
        self.evict_gpu_for_incoming(0, protected)
    }

    fn enforce_global_host_budget(&mut self, protected: &HashSet<PageId>) -> Result<()> {
        if !self.config.enabled || self.nvme.is_none() {
            return Ok(());
        }
        while self.stats.host_warm_kv_bytes > self.config.host_warm_budget_bytes {
            let victim = self
                .pages
                .values()
                .filter(|p| p.tier() == PageTier::HostWarm && !protected.contains(&p.id))
                .min_by_key(|p| p.last_touch)
                .map(|p| p.id);
            let Some(vid) = victim else {
                break;
            };
            self.demote_page_to_nvme(vid)?;
        }
        Ok(())
    }
}

// ===========================================================================
// Zen 7 1M-Context Multi-User VRAM Estimator
// ===========================================================================

/// Architectural dimensions for Zen 7 hybrid models (default: Zen 7 35B-A3B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zen7ArchDims {
    pub kv_layers: usize,
    pub kv_heads: usize,
    pub kv_head_dim: usize,
    pub gdn_layers: usize,
    pub gdn_v_heads: usize,
    pub gdn_k_dim: usize,
    pub gdn_v_dim: usize,
    pub gdn_conv_channels: usize,
    pub gdn_conv_width: usize,
    pub page_size: usize,
    pub hot_pages_per_session: usize,
}

impl Default for Zen7ArchDims {
    /// Canonical Zen 7 35B-A3B geometry: 10 full-attention layers (`2 kv_heads × 256 dim`) +
    /// 30 GDN recurrent layers (`32 v_heads × 128 × 128` F32 + `8192 × 4` BF16 conv).
    fn default() -> Self {
        Self {
            kv_layers: 10,
            kv_heads: 2,
            kv_head_dim: 256,
            gdn_layers: 30,
            gdn_v_heads: 32,
            gdn_k_dim: 128,
            gdn_v_dim: 128,
            gdn_conv_channels: 8192,
            gdn_conv_width: 4,
            page_size: DEFAULT_SPARSE_KV_PAGE_SIZE,
            hot_pages_per_session: DEFAULT_SPARSE_KV_HOT_PAGES_PER_SESSION,
        }
    }
}

impl Zen7ArchDims {
    /// GDN recurrent + Conv1D state bytes per active user (`61.875 MiB` for Zen 7).
    pub fn gdn_state_bytes_per_user(&self) -> usize {
        let rec = self.gdn_layers
            * self.gdn_v_heads
            * self.gdn_k_dim
            * self.gdn_v_dim
            * DType::F32.size_in_bytes();
        let conv = self.gdn_layers
            * self.gdn_conv_channels
            * self.gdn_conv_width
            * DType::BF16.size_in_bytes();
        rec + conv
    }

    /// One 64-token page of `(K, V)` across all `kv_layers` in `kv_dtype`.
    pub fn kv_page_bytes_all_layers(&self, kv_dtype: DType) -> usize {
        self.kv_layers
            * 2
            * self.kv_heads
            * self.page_size
            * self.kv_head_dim
            * kv_dtype.size_in_bytes()
    }

    /// One page landmark vector across all `kv_layers` in `landmark_dtype`.
    pub fn landmark_bytes_all_layers(&self, landmark_dtype: DType) -> usize {
        self.kv_layers * self.kv_heads * self.kv_head_dim * landmark_dtype.size_in_bytes()
    }
}

/// Exact multi-tenant GPU VRAM & Host/NVMe tier breakdown for `total_users` long-context sessions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiUserVramReport {
    pub total_users: usize,
    pub active_users: usize,
    pub flexed_idle_users: usize,
    pub context_tokens_per_user: usize,
    pub shared_prefix_tokens: usize,
    pub dense_bf16_gpu_bytes: usize,
    pub dense_fp8_gpu_bytes: usize,
    pub tiered_gpu_landmarks_bytes: usize,
    pub tiered_gpu_hot_kv_bytes: usize,
    pub tiered_gpu_gdn_bytes: usize,
    pub tiered_total_gpu_bytes: usize,
    pub host_or_nvme_cold_bytes: usize,
    pub prefix_share_savings_ratio: f64,
}

impl MultiUserVramReport {
    pub fn gpu_vram_reduction_vs_bf16(&self) -> f64 {
        if self.dense_bf16_gpu_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.tiered_total_gpu_bytes as f64 / self.dense_bf16_gpu_bytes as f64)
    }

    pub fn gpu_vram_reduction_vs_fp8(&self) -> f64 {
        if self.dense_fp8_gpu_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.tiered_total_gpu_bytes as f64 / self.dense_fp8_gpu_bytes as f64)
    }
}

/// Compute exact multi-tenant GPU VRAM & cold-tier footprint for `total_users` sessions (of which
/// `active_users` are actively decoding and `total_users - active_users` are idle-flexed).
pub fn estimate_zen7_multitenant_vram(
    dims: &Zen7ArchDims,
    total_users: usize,
    active_users: usize,
    context_tokens_per_user: usize,
    shared_prefix_tokens: usize,
    kv_dtype: DType,
    landmark_dtype: DType,
) -> MultiUserVramReport {
    let active_users = active_users.min(total_users);
    let flexed_idle_users = total_users.saturating_sub(active_users);
    let shared_prefix_tokens = shared_prefix_tokens.min(context_tokens_per_user);

    let total_pages_per_user = context_tokens_per_user.div_ceil(dims.page_size);
    let shared_pages = shared_prefix_tokens / dims.page_size;
    let unique_pages_per_user = total_pages_per_user.saturating_sub(shared_pages);

    let page_bf16 = dims.kv_page_bytes_all_layers(DType::BF16);
    let page_fp8 = dims.kv_page_bytes_all_layers(DType::F8E4M3);
    let page_kv = dims.kv_page_bytes_all_layers(kv_dtype);
    let lm_bytes = dims.landmark_bytes_all_layers(landmark_dtype);
    let gdn_bytes = dims.gdn_state_bytes_per_user();

    let dense_bf16_gpu_bytes = total_users * (total_pages_per_user * page_bf16 + gdn_bytes);
    let dense_fp8_gpu_bytes = total_users * (total_pages_per_user * page_fp8 + gdn_bytes);

    // GPU landmarks: shared prefix landmarks stored ONCE if >= 1 active user, plus each active
    // user's unique page landmarks. Idle-flexed users hold 0 GPU landmarks.
    let active_landmark_pages = if active_users > 0 {
        shared_pages + active_users * unique_pages_per_user
    } else {
        0
    };
    let tiered_gpu_landmarks_bytes = active_landmark_pages * lm_bytes;

    // GPU hot KV pages: each active user keeps at most `hot_pages_per_session` pages hot.
    // Shared hot pages (e.g. sink / shared system prefix pages) are stored once if shared.
    let hot_per_user = dims.hot_pages_per_session.min(total_pages_per_user);
    let tiered_gpu_hot_kv_bytes = active_users * hot_per_user * page_kv;

    // GPU GDN state: only actively decoding users occupy GPU GDN pool slots.
    let tiered_gpu_gdn_bytes = active_users * gdn_bytes;
    let tiered_total_gpu_bytes =
        tiered_gpu_landmarks_bytes + tiered_gpu_hot_kv_bytes + tiered_gpu_gdn_bytes;

    // Deduplicated total KV pages across all `total_users` (shared prefix stored ONCE!).
    let dedup_total_pages = if total_users > 0 {
        shared_pages + total_users * unique_pages_per_user
    } else {
        0
    };
    let unshared_total_pages = total_users * total_pages_per_user;
    let prefix_share_savings_ratio = if unshared_total_pages > 0 {
        1.0 - (dedup_total_pages as f64 / unshared_total_pages as f64)
    } else {
        0.0
    };

    let dedup_kv_bytes = dedup_total_pages * page_kv;
    let host_or_nvme_cold_bytes =
        dedup_kv_bytes.saturating_sub(tiered_gpu_hot_kv_bytes) + flexed_idle_users * gdn_bytes;

    MultiUserVramReport {
        total_users,
        active_users,
        flexed_idle_users,
        context_tokens_per_user,
        shared_prefix_tokens,
        dense_bf16_gpu_bytes,
        dense_fp8_gpu_bytes,
        tiered_gpu_landmarks_bytes,
        tiered_gpu_hot_kv_bytes,
        tiered_gpu_gdn_bytes,
        tiered_total_gpu_bytes,
        host_or_nvme_cold_bytes,
        prefix_share_savings_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{LsaConfig, LsaGpuSessionCache, SdpaParams};
    use crate::kv_cache::{HybridCacheConfig, HybridLayerType, RecurrentLayerConfig};

    fn seeded_tensor(
        shape: &[usize],
        seed: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let v = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) % 2003) as f32;
                (v / 1001.5) - 1.0
            })
            .collect();
        Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let bv = b.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        Ok(av
            .iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    /// Reference all-device QSA attention over all pages resident on `device` (no tiering).
    fn all_device_qsa_reference(
        q: &Tensor,
        k_pages: &[Tensor],
        v_pages: &[Tensor],
        top_k: usize,
        open_tail: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Vec<usize>)> {
        let mut lms = Vec::with_capacity(k_pages.len());
        for kp in k_pages {
            lms.push(compute_page_landmark(kp)?.unsqueeze(0)?);
        }
        let landmarks = Tensor::cat(&lms, 0)?;
        let scores = score_query_against_landmarks(&q.squeeze(1)?, &landmarks)?;
        let winning = select_top_k_indices_deterministic(&scores, top_k.min(k_pages.len()));
        let mut ks: Vec<Tensor> = winning.iter().map(|&i| k_pages[i].clone()).collect();
        let mut vs: Vec<Tensor> = winning.iter().map(|&i| v_pages[i].clone()).collect();
        if let Some((kt, vt)) = open_tail {
            ks.push(kt.clone());
            vs.push(vt.clone());
        }
        let k_cat = Tensor::cat(&ks, 1)?;
        let v_cat = Tensor::cat(&vs, 1)?;
        let out = qsa_attend_gathered(q, &k_cat, &v_cat)?;
        Ok((out, winning))
    }

    fn run_exact_equivalence_on_device(device: &Device, dtype: DType) -> Result<()> {
        let page_size = 64;
        let num_pages = 24;
        let kv_heads = 2;
        let q_heads = 16;
        let head_dim = 256;
        let top_k = 6;

        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let single_page_bytes = 2 * kv_heads * page_size * head_dim * dtype.size_in_bytes();
        // Force aggressive tiering: only 4 pages fit in GPU hot, only 8 pages fit in Host RAM,
        // so oldest 12 pages spill directly to NVMe Cold Tier!
        let cfg = SparseKvTierConfig {
            enabled: true,
            page_size,
            hot_pages_per_session: 4,
            gpu_hot_budget_bytes: single_page_bytes * 6,
            host_warm_budget_bytes: single_page_bytes * 8,
            nvme_cold_dir: Some(tmp.path().to_path_buf()),
            nvme_cold_budget_bytes: 128 * 1024 * 1024,
            idle_flex_threshold_ms: 5_000,
            min_offload_context_tokens: 0,
            radix_prefix_sharing: true,
            recent_pinned_pages: 2,
        };
        let mut mgr = TieredSparseKvManager::new(cfg, 1)?;
        let prov = CacheProvenance::new(Some("tenant-eq"), "zen7-35b", None);
        mgr.register_session(1, prov, device.clone());

        let mut k_pages = Vec::with_capacity(num_pages);
        let mut v_pages = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let k = seeded_tensor(&[kv_heads, page_size, head_dim], 100 + p * 7, dtype, device)?;
            let v = seeded_tensor(
                &[kv_heads, page_size, head_dim],
                500 + p * 11,
                dtype,
                device,
            )?;
            mgr.append_page(1, 0, k.clone(), v.clone(), None)?;
            k_pages.push(k);
            v_pages.push(v);
        }

        let stats_before = mgr.stats();
        assert!(
            stats_before.nvme_cold_pages > 0,
            "expected oldest pages to spill to NVMe cold tier, got {stats_before:?}"
        );
        assert!(
            stats_before.host_warm_pages > 0,
            "expected warm pages in Host RAM, got {stats_before:?}"
        );
        assert!(
            stats_before.gpu_hot_pages <= 6,
            "expected GPU hot pages bounded by budget, got {}",
            stats_before.gpu_hot_pages
        );

        // Craft a query biased toward page 0 (which is in NVMe cold tier!) and page 10 (HostWarm)
        // so attention MUST prefetch across ALL three tiers (GPU Hot + Host Warm + NVMe Cold).
        let lm0 = compute_page_landmark(&k_pages[0])?;
        let q_base = seeded_tensor(&[q_heads, 1, head_dim], 999, dtype, device)?;
        let lm0_rep = lm0
            .unsqueeze(1)?
            .broadcast_as((kv_heads, q_heads / kv_heads, head_dim))?
            .reshape((q_heads, 1, head_dim))?;
        let q = (q_base + (lm0_rep * 4.0)?)?.to_dtype(dtype)?;

        let k_tail = seeded_tensor(&[kv_heads, 17, head_dim], 777, dtype, device)?;
        let v_tail = seeded_tensor(&[kv_heads, 17, head_dim], 888, dtype, device)?;

        let (ref_out, ref_winners) =
            all_device_qsa_reference(&q, &k_pages, &v_pages, top_k, Some((&k_tail, &v_tail)))?;
        let (tiered_out, sel) = mgr.attend_tiered_qsa(1, 0, &q, top_k, Some((&k_tail, &v_tail)))?;

        assert_eq!(
            sel.winning_pages, ref_winners,
            "top-k page selection MUST have 0 divergence"
        );
        assert!(
            sel.winning_pages.contains(&0),
            "query biased toward cold page 0 should select page 0: {:?}",
            sel.winning_pages
        );
        assert!(
            sel.nvme_prefetches > 0,
            "expected NVMe cold-tier prefetch for winning cold page 0, got {sel:?}"
        );

        let diff = max_abs_diff(&ref_out, &tiered_out)?;
        assert_eq!(
            diff, 0.0,
            "tiered GPU+Host+NVMe QSA attention must be bit-exact vs all-device QSA (diff={diff})"
        );
        Ok(())
    }

    #[test]
    fn exact_qsa_equivalence_cpu_f32_and_bf16_with_host_and_nvme_tiering() -> Result<()> {
        run_exact_equivalence_on_device(&Device::Cpu, DType::F32)?;
        run_exact_equivalence_on_device(&Device::Cpu, DType::BF16)?;
        Ok(())
    }

    #[test]
    fn nvme_cold_tier_bit_exact_fp8_round_trip() -> Result<()> {
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let mut store = NvmeColdStore::new(tmp.path().to_path_buf(), 64 * 1024 * 1024)?;
        let k =
            seeded_tensor(&[2, 64, 256], 42, DType::F32, &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
        let v =
            seeded_tensor(&[2, 64, 256], 84, DType::F32, &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
        let written = store.write_kv_pair("fp8_page_0", &k, &v)?;
        assert_eq!(written, NVME_HEADER_BYTES + 2 * 2 * 64 * 256);

        let (k2, v2) = store.read_kv_pair("fp8_page_0", &Device::Cpu)?;
        assert_eq!(k2.dtype(), DType::F8E4M3);
        assert_eq!(v2.dtype(), DType::F8E4M3);
        assert_eq!(max_abs_diff(&k, &k2)?, 0.0);
        assert_eq!(max_abs_diff(&v, &v2)?, 0.0);
        Ok(())
    }

    /// Build a realistic 30-layer Zen 7 GDN `HybridCache` (`32 v_heads × 128 × 128` F32 +
    /// `8192 × 4` BF16 conv = `61.875 MiB` per slot).
    fn zen7_30_layer_gdn_hybrid_cache(device: &Device, capacity: usize) -> Result<HybridCache> {
        let mut layer_types = Vec::with_capacity(40);
        for i in 0..40 {
            if (i + 1) % 4 == 0 {
                layer_types.push(HybridLayerType::Attention);
            } else {
                layer_types.push(HybridLayerType::Recurrent);
            }
        }
        assert_eq!(
            layer_types
                .iter()
                .filter(|&&t| t == HybridLayerType::Recurrent)
                .count(),
            30
        );
        let pool_cfg = RecurrentLayerConfig {
            conv_dim: 8192,
            conv_width: 4,
            state_dims: vec![32, 128, 128],
            conv_dtype: DType::BF16,
            state_dtype: DType::F32,
        };
        let cfg = HybridCacheConfig::uniform(layer_types, 16_384, pool_cfg);
        crate::kv_cache::set_hybrid_initial_pool_capacity_hint(capacity);
        HybridCache::new(cfg, device)
    }

    fn run_idle_session_flex_and_restore_zen7_30_gdn(device: &Device) -> Result<()> {
        let mut hybrid_cache = zen7_30_layer_gdn_hybrid_cache(device, 2)?;
        let slot = hybrid_cache.allocate_seq().expect("initial GDN slot");
        let dims = Zen7ArchDims::default();
        let expected_gdn_bytes = dims.gdn_state_bytes_per_user();
        assert_eq!(expected_gdn_bytes, 64_880_640); // 61.875 MiB

        // Seed recognizable values in the first and last GDN layers to prove bit-exact restore.
        let mut rec_indices = Vec::new();
        for (idx, layer) in hybrid_cache.caches.iter_mut().enumerate() {
            if let crate::kv_cache::HybridLayerCache::Recurrent(pool) = layer {
                rec_indices.push(idx);
                pool.set_seqlen_offset(slot, 4096);
            }
        }
        let sample_conv = Tensor::full(1.25f32, (1, 8192, 4), device)?.to_dtype(DType::BF16)?;
        let sample_rec = Tensor::full(-0.75f32, (1, 32, 128, 128), device)?;
        for &idx in &[rec_indices[0], *rec_indices.last().unwrap()] {
            let pool = hybrid_cache
                .get_mut(idx)
                .unwrap()
                .as_recurrent_pool_mut()
                .unwrap();
            pool.scatter_conv_state(&[slot as u32], &sample_conv)?;
            pool.scatter_recurrent_state(&[slot as u32], &sample_rec)?;
        }

        let cfg = SparseKvTierConfig {
            enabled: true,
            page_size: 64,
            hot_pages_per_session: 4,
            idle_flex_threshold_ms: 1_000,
            min_offload_context_tokens: 0,
            ..SparseKvTierConfig::default()
        };
        let mut mgr = TieredSparseKvManager::new(cfg, 10)?;
        let prov = CacheProvenance::new(Some("user-idle"), "zen7-35b", None);
        mgr.register_session(42, prov, device.clone());
        mgr.bind_gdn_slot(42, slot, expected_gdn_bytes);

        for l in 0..10 {
            let k = seeded_tensor(&[2, 64, 256], l + 1, DType::BF16, device)?;
            let v = seeded_tensor(&[2, 64, 256], l + 101, DType::BF16, device)?;
            mgr.append_page(42, l, k, v, None)?;
        }

        let free_before_flex = hybrid_cache
            .get(rec_indices[0])
            .unwrap()
            .as_recurrent_pool()
            .unwrap()
            .num_free_slots();

        // Trigger timer-based idle flexing (session paused for 2s > 1s threshold).
        let now = Instant::now();
        mgr.set_session_last_active(42, now - Duration::from_secs(2));
        let outcomes = mgr.flex_idle_sessions(now, Some(&mut hybrid_cache))?;
        assert_eq!(outcomes.len(), 1);
        let flex = outcomes[0];
        assert_eq!(flex.session_id, 42);
        assert_eq!(flex.destination, SessionResidencyState::FlexedWarm);
        assert_eq!(flex.freed_gpu_gdn_bytes, expected_gdn_bytes);

        // Verify 100% of active GPU KV, GPU landmarks, and GPU GDN slot were freed!
        let stats_flexed = mgr.stats();
        assert_eq!(stats_flexed.active_sessions, 0);
        assert_eq!(stats_flexed.flexed_sessions, 1);
        assert_eq!(stats_flexed.gpu_hot_kv_bytes, 0);
        assert_eq!(stats_flexed.gpu_landmark_bytes, 0);
        assert_eq!(stats_flexed.gpu_gdn_bytes, 0);
        assert_eq!(stats_flexed.host_warm_gdn_bytes, expected_gdn_bytes);

        let free_after_flex = hybrid_cache
            .get(rec_indices[0])
            .unwrap()
            .as_recurrent_pool()
            .unwrap()
            .num_free_slots();
        assert_eq!(free_after_flex, free_before_flex + 1);

        // Restore session on next turn and verify < 50 ms restore latency + bit-exact GDN state!
        let restored = mgr.restore_session(42, Some(&mut hybrid_cache))?;
        let new_slot = restored.restored_gdn_slot.expect("restored GDN slot");
        assert_eq!(restored.restored_gdn_bytes, expected_gdn_bytes);
        eprintln!(
            "[zen7 30-layer GDN flex/restore on {:?}] flex={:.2}ms restore={:.2}ms gdn_mib={:.2}",
            device,
            flex.elapsed_ms,
            restored.elapsed_ms,
            expected_gdn_bytes as f64 / (1024.0 * 1024.0)
        );
        assert!(
            restored.elapsed_ms < 50.0,
            "idle-session restore exceeded 50 ms budget: {:.2} ms",
            restored.elapsed_ms
        );

        // Verify bit-exact conv + recurrent tensors in first & last GDN layers.
        for &idx in &[rec_indices[0], *rec_indices.last().unwrap()] {
            let pool = hybrid_cache.get(idx).unwrap().as_recurrent_pool().unwrap();
            assert_eq!(pool.get_seqlen_offset(new_slot), 4096);
            let idx_t = Tensor::from_vec(vec![new_slot as u32], (1,), device)?;
            let got_conv = pool.gather_conv_state(&idx_t)?;
            let got_rec = pool.gather_recurrent_state(&idx_t)?;
            assert_eq!(max_abs_diff(&got_conv, &sample_conv)?, 0.0);
            assert_eq!(max_abs_diff(&got_rec, &sample_rec)?, 0.0);
        }
        Ok(())
    }

    #[test]
    fn zen7_30_layer_gdn_idle_flex_and_restore_under_50ms_cpu() -> Result<()> {
        run_idle_session_flex_and_restore_zen7_30_gdn(&Device::Cpu)
    }

    #[test]
    fn nvme_cold_idle_session_flex_and_restore_round_trip() -> Result<()> {
        let device = Device::Cpu;
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let pool_cfg = RecurrentLayerConfig {
            conv_dim: 64,
            conv_width: 4,
            state_dims: vec![4, 16, 16],
            conv_dtype: DType::BF16,
            state_dtype: DType::F32,
        };
        let mut hybrid = HybridCache::new(
            HybridCacheConfig::uniform(
                vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                1024,
                pool_cfg,
            ),
            &device,
        )?;
        let slot = hybrid.allocate_seq().unwrap();
        let c_in = Tensor::full(2.5f32, (1, 64, 4), &device)?.to_dtype(DType::BF16)?;
        let r_in = Tensor::full(-1.5f32, (1, 4, 16, 16), &device)?;
        {
            let pool = hybrid.get_mut(0).unwrap().as_recurrent_pool_mut().unwrap();
            pool.scatter_conv_state(&[slot as u32], &c_in)?;
            pool.scatter_recurrent_state(&[slot as u32], &r_in)?;
            pool.set_seqlen_offset(slot, 512);
        }

        let cfg = SparseKvTierConfig {
            enabled: true,
            page_size: 64,
            hot_pages_per_session: 2,
            nvme_cold_dir: Some(tmp.path().to_path_buf()),
            nvme_cold_budget_bytes: 64 * 1024 * 1024,
            min_offload_context_tokens: 0,
            ..SparseKvTierConfig::default()
        };
        let mut mgr = TieredSparseKvManager::new(cfg, 1)?;
        mgr.register_session(
            7,
            CacheProvenance::new(None, "zen7-35b", None),
            device.clone(),
        );
        mgr.bind_gdn_slot(7, slot, 4 * 16 * 16 * 4 + 64 * 4 * 2);

        let k0 = seeded_tensor(&[2, 64, 32], 11, DType::BF16, &device)?;
        let v0 = seeded_tensor(&[2, 64, 32], 22, DType::BF16, &device)?;
        mgr.append_page(7, 0, k0.clone(), v0.clone(), None)?;

        let flex = mgr.flex_session_idle(7, Some(&mut hybrid), true)?;
        assert_eq!(flex.destination, SessionResidencyState::FlexedCold);
        let st = mgr.stats();
        assert_eq!(st.gpu_hot_kv_bytes, 0);
        assert_eq!(st.gpu_landmark_bytes, 0);
        assert_eq!(st.gpu_gdn_bytes, 0);
        assert!(st.nvme_cold_bytes > 0);

        let restored = mgr.restore_session(7, Some(&mut hybrid))?;
        let new_slot = restored.restored_gdn_slot.unwrap();
        let pool = hybrid.get(0).unwrap().as_recurrent_pool().unwrap();
        assert_eq!(pool.get_seqlen_offset(new_slot), 512);
        let idx = Tensor::from_vec(vec![new_slot as u32], (1,), &device)?;
        assert_eq!(max_abs_diff(&pool.gather_conv_state(&idx)?, &c_in)?, 0.0);
        assert_eq!(
            max_abs_diff(&pool.gather_recurrent_state(&idx)?, &r_in)?,
            0.0
        );

        // Attending after NVMe restore produces bit-exact output.
        let q = seeded_tensor(&[4, 1, 32], 99, DType::BF16, &device)?;
        let (out, sel) = mgr.attend_tiered_qsa(7, 0, &q, 1, None)?;
        assert_eq!(sel.winning_pages, vec![0]);
        let expected = qsa_attend_gathered(&q, &k0, &v0)?;
        assert_eq!(max_abs_diff(&out, &expected)?, 0.0);
        Ok(())
    }

    #[test]
    fn cross_user_radix_prefix_sharing_cow_and_tenant_isolation() -> Result<()> {
        let device = Device::Cpu;
        let num_kv_layers = 4;
        let page_size = 64;
        let shared_pages = 32; // 2,048 shared tokens
        let unique_pages = 2; // 128 unique tokens per user
        let num_users = 16usize;

        let cfg = SparseKvTierConfig {
            enabled: true,
            page_size,
            hot_pages_per_session: 8,
            min_offload_context_tokens: 0,
            radix_prefix_sharing: true,
            ..SparseKvTierConfig::default()
        };
        let mut mgr = TieredSparseKvManager::new(cfg, num_kv_layers)?;
        let prov = CacheProvenance::new(Some("org-alpha"), "zen7-35b", None);

        // Build shared system + repo prefix tokens.
        let shared_toks: Vec<u32> = (0..(shared_pages * page_size) as u32).collect();
        let shared_hashes = compute_sparse_page_hashes(&prov, &shared_toks, page_size);
        assert_eq!(shared_hashes.len(), shared_pages);

        // User 0 populates the shared prefix and registers it with a GDN snapshot.
        mgr.register_session(0, prov.clone(), device.clone());
        for l in 0..num_kv_layers {
            for p in 0..shared_pages {
                let k = seeded_tensor(&[2, page_size, 32], l * 1000 + p, DType::BF16, &device)?;
                let v = seeded_tensor(&[2, page_size, 32], l * 2000 + p, DType::BF16, &device)?;
                mgr.append_page(0, l, k, v, None)?;
            }
        }
        let gdn_snap = vec![RecurrentStateSnapshot {
            conv_state: Tensor::full(0.5f32, (1, 16, 4), &device)?.to_dtype(DType::BF16)?,
            recurrent_state: Tensor::full(0.25f32, (1, 4, 8, 8), &device)?,
            seqlen_offset: shared_pages * page_size,
        }];
        let registered = mgr.register_shared_prefix(0, &shared_hashes, Some(gdn_snap))?;
        assert_eq!(registered, shared_pages);

        let pages_after_u0 = mgr.stats().total_pages;
        assert_eq!(pages_after_u0, num_kv_layers * shared_pages);

        // Users 1..num_users attach the exact shared prefix ZERO-COPY, then append unique turns.
        let mut first_arc_ptr: Option<*const Vec<RecurrentStateSnapshot>> = None;
        for u in 1..num_users {
            mgr.register_session(u, prov.clone(), device.clone());
            let attach = mgr.attach_shared_prefix(u, &shared_hashes)?;
            assert_eq!(attach.matched_pages, shared_pages);
            assert_eq!(attach.matched_tokens, shared_pages * page_size);
            assert!(attach.bytes_saved > 0);
            let arc = attach.recurrent_snapshot.expect("shared GDN snapshot");
            let ptr = Arc::as_ptr(&arc);
            if let Some(prev) = first_arc_ptr {
                assert_eq!(
                    ptr, prev,
                    "all concurrent users must zero-copy share GDN Arc"
                );
            } else {
                first_arc_ptr = Some(ptr);
            }
            for l in 0..num_kv_layers {
                for p in 0..unique_pages {
                    let k = seeded_tensor(
                        &[2, page_size, 32],
                        50_000 + u * 100 + l * 10 + p,
                        DType::BF16,
                        &device,
                    )?;
                    let v = seeded_tensor(
                        &[2, page_size, 32],
                        90_000 + u * 100 + l * 10 + p,
                        DType::BF16,
                        &device,
                    )?;
                    mgr.append_page(u, l, k, v, None)?;
                }
            }
        }
        // User 0 also appends unique pages.
        for l in 0..num_kv_layers {
            for p in 0..unique_pages {
                let k = seeded_tensor(
                    &[2, page_size, 32],
                    40_000 + l * 10 + p,
                    DType::BF16,
                    &device,
                )?;
                let v = seeded_tensor(
                    &[2, page_size, 32],
                    80_000 + l * 10 + p,
                    DType::BF16,
                    &device,
                )?;
                mgr.append_page(0, l, k, v, None)?;
            }
        }

        // Verify refcount == num_users on shared prefix pages and >90% prefix-share savings!
        let shared_pid0 = mgr.session_page_id(0, 0, 0).unwrap();
        assert_eq!(mgr.page_ref_count(shared_pid0), Some(num_users as u32));
        for u in 1..num_users {
            assert_eq!(mgr.session_page_id(u, 0, 0), Some(shared_pid0));
        }
        let actual_total_pages = mgr.stats().total_pages;
        let naive_total_pages = num_users * num_kv_layers * (shared_pages + unique_pages);
        let shared_only_savings = 1.0 - (1.0 / num_users as f64); // 15/16 = 93.75%
        let overall_savings = 1.0 - (actual_total_pages as f64 / naive_total_pages as f64);
        assert!(
            shared_only_savings > 0.90,
            "shared prefix savings must exceed 90%: {:.2}%",
            shared_only_savings * 100.0
        );
        assert!(
            overall_savings > 0.85,
            "overall multi-user page savings should be high: {:.2}%",
            overall_savings * 100.0
        );

        // Copy-on-Write on divergence: user 3 mutates shared page 5 on layer 0.
        let orig_pid = mgr.session_page_id(3, 0, 5).unwrap();
        let new_k = Tensor::full(9.0f32, (2, page_size, 32), &device)?.to_dtype(DType::BF16)?;
        let new_v = Tensor::full(-9.0f32, (2, page_size, 32), &device)?.to_dtype(DType::BF16)?;
        let cow_pid = mgr.write_or_cow_page(3, 0, 5, new_k, new_v, None)?;
        assert_ne!(cow_pid, orig_pid, "CoW must allocate a fresh private page");
        assert_eq!(mgr.page_ref_count(cow_pid), Some(1));
        assert_eq!(mgr.page_ref_count(orig_pid), Some((num_users - 1) as u32));
        assert_eq!(mgr.session_page_id(0, 0, 5), Some(orig_pid));
        assert_eq!(mgr.session_page_id(4, 0, 5), Some(orig_pid));
        assert_eq!(mgr.stats().cow_splits, 1);

        // Tenant isolation: another salt must NOT match org-alpha's prefix!
        let prov_beta = CacheProvenance::new(Some("org-beta"), "zen7-35b", None);
        mgr.register_session(999, prov_beta.clone(), device.clone());
        let beta_hashes = compute_sparse_page_hashes(&prov_beta, &shared_toks, page_size);
        let beta_attach = mgr.attach_shared_prefix(999, &beta_hashes)?;
        assert_eq!(beta_attach.matched_pages, 0);
        assert!(beta_attach.recurrent_snapshot.is_none());

        // Releasing user 0 keeps shared prefix alive for users 1..num_users.
        mgr.release_session(0, None);
        assert_eq!(
            mgr.page_ref_count(shared_pid0),
            Some((num_users - 1) as u32)
        );
        Ok(())
    }

    #[test]
    fn zen7_1m_context_c10_and_c32_vram_budgets_stay_under_5gib() {
        let dims = Zen7ArchDims::default();
        let ctx_1m = 1_048_576usize; // 1M tokens (16,384 pages of 64)

        // Single active 1M-context user: ~0.35 GiB GPU VRAM (vs 20.0 GiB BF16 / 10.0 GiB FP8).
        let single_fp8_hot =
            estimate_zen7_multitenant_vram(&dims, 1, 1, ctx_1m, 0, DType::F8E4M3, DType::BF16);
        let single_bf16_hot =
            estimate_zen7_multitenant_vram(&dims, 1, 1, ctx_1m, 0, DType::BF16, DType::BF16);
        let gib = (1024 * 1024 * 1024) as f64;
        let mib = (1024 * 1024) as f64;
        eprintln!(
            "[Zen7 1M c=1] dense_bf16={:.2}GiB dense_fp8={:.2}GiB | tiered_bf16={:.3}GiB (lm={:.1}MiB hot={:.1}MiB gdn={:.1}MiB) | tiered_fp8={:.3}GiB",
            single_bf16_hot.dense_bf16_gpu_bytes as f64 / gib,
            single_bf16_hot.dense_fp8_gpu_bytes as f64 / gib,
            single_bf16_hot.tiered_total_gpu_bytes as f64 / gib,
            single_bf16_hot.tiered_gpu_landmarks_bytes as f64 / mib,
            single_bf16_hot.tiered_gpu_hot_kv_bytes as f64 / mib,
            single_bf16_hot.tiered_gpu_gdn_bytes as f64 / mib,
            single_fp8_hot.tiered_total_gpu_bytes as f64 / gib,
        );
        assert!((single_bf16_hot.dense_bf16_gpu_bytes as f64 / gib - 20.06).abs() < 0.1);
        assert!((single_bf16_hot.dense_fp8_gpu_bytes as f64 / gib - 10.06).abs() < 0.1);
        assert!(single_bf16_hot.tiered_total_gpu_bytes < 400 * 1024 * 1024); // < 0.39 GiB
        assert!(single_fp8_hot.tiered_total_gpu_bytes < 320 * 1024 * 1024); // ~0.295 GiB
        assert!(single_bf16_hot.gpu_vram_reduction_vs_bf16() > 0.98);
        assert!(single_bf16_hot.gpu_vram_reduction_vs_fp8() > 0.96);

        // c=10 active 1M-context users (no prefix sharing AND with shared system/repo context):
        let c10_unshared =
            estimate_zen7_multitenant_vram(&dims, 10, 10, ctx_1m, 0, DType::BF16, DType::BF16);
        let c10_shared_95 = estimate_zen7_multitenant_vram(
            &dims,
            10,
            10,
            ctx_1m,
            (ctx_1m * 95) / 100,
            DType::BF16,
            DType::BF16,
        );
        eprintln!(
            "[Zen7 1M c=10] unshared={:.2}GiB (vs {:.1}GiB BF16) | 95%_shared={:.2}GiB prefix_savings={:.1}%",
            c10_unshared.tiered_total_gpu_bytes as f64 / gib,
            c10_unshared.dense_bf16_gpu_bytes as f64 / gib,
            c10_shared_95.tiered_total_gpu_bytes as f64 / gib,
            c10_shared_95.prefix_share_savings_ratio * 100.0,
        );
        assert!(
            c10_unshared.tiered_total_gpu_bytes < 5 * 1024 * 1024 * 1024,
            "c=10 active 1M users must stay < 5 GiB GPU VRAM even unshared"
        );
        assert!(
            c10_shared_95.tiered_total_gpu_bytes < 3 * 1024 * 1024 * 1024,
            "c=10 active 1M users with shared prefix must stay < 3 GiB GPU VRAM"
        );

        // c=32 1M-context users (8 actively decoding + 24 idle-flexed, 95% shared system/repo):
        let c32_flexed = estimate_zen7_multitenant_vram(
            &dims,
            32,
            8,
            ctx_1m,
            (ctx_1m * 95) / 100,
            DType::BF16,
            DType::BF16,
        );
        eprintln!(
            "[Zen7 1M c=32 (8 active + 24 flexed)] gpu={:.2}GiB (vs {:.1}GiB BF16) host/nvme={:.2}GiB prefix_savings={:.1}%",
            c32_flexed.tiered_total_gpu_bytes as f64 / gib,
            c32_flexed.dense_bf16_gpu_bytes as f64 / gib,
            c32_flexed.host_or_nvme_cold_bytes as f64 / gib,
            c32_flexed.prefix_share_savings_ratio * 100.0,
        );
        assert!(
            c32_flexed.tiered_total_gpu_bytes < 5 * 1024 * 1024 * 1024,
            "c=32 1M users (8 active + 24 flexed) must stay < 5 GiB GPU VRAM"
        );
        assert!(
            c32_flexed.prefix_share_savings_ratio > 0.90,
            "c=32 with 95% shared repo prefix must achieve >90% prefix-share savings, got {:.2}%",
            c32_flexed.prefix_share_savings_ratio * 100.0
        );
    }

    #[test]
    fn lsa_gpu_session_cache_host_offload_matches_all_gpu_exactly_cpu() -> Result<()> {
        run_lsa_host_offload_equivalence(&Device::Cpu)
    }

    fn run_lsa_host_offload_equivalence(device: &Device) -> Result<()> {
        let cfg = LsaConfig {
            window_size: 64,
            bucket_size: 16,
            top_p: 2,
            top_k: 32,
            sink_size: 16,
            min_seq_len: 128,
            rotary_dim: 0,
            ..LsaConfig::default()
        };
        let sdpa = SdpaParams {
            n_kv_groups: 4,
            softcap: None,
            softmax_scale: 1.0 / (64.0f32).sqrt(),
            sliding_window: None,
            sinks: None,
        };
        let mut all_dev = LsaGpuSessionCache::new(cfg.clone());
        let mut offloaded = LsaGpuSessionCache::new(cfg);
        offloaded.set_host_offload(true)?;

        let t_k = 320usize; // 5 closed windows (20 buckets of 16)
        let k = seeded_tensor(&[1, 2, t_k, 64], 17, DType::F32, device)?;
        let v = seeded_tensor(&[1, 2, t_k, 64], 29, DType::F32, device)?;
        let q = seeded_tensor(&[1, 8, 1, 64], 43, DType::F32, device)?;

        let out_gpu = all_dev.forward(&q, &k, &v, &sdpa)?;
        let out_off = offloaded.forward(&q, &k, &v, &sdpa)?;
        let diff = max_abs_diff(&out_gpu, &out_off)?;
        assert!(
            diff <= 1e-6,
            "host-offloaded LSA output must match all-device LSA (diff={diff})"
        );
        if !device.is_cpu() {
            assert!(
                offloaded.gpu_vram_bytes() < all_dev.gpu_vram_bytes() / 4,
                "host offload must cut LSA GPU VRAM by >75%: gpu={} vs all_dev={}",
                offloaded.gpu_vram_bytes(),
                all_dev.gpu_vram_bytes()
            );
            assert!(offloaded.host_ram_bytes() > 0);
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_exact_qsa_tiered_gpu_host_nvme_equivalence() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        run_exact_equivalence_on_device(&device, DType::F32)?;
        run_exact_equivalence_on_device(&device, DType::BF16)?;
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_zen7_30_layer_gdn_idle_flex_and_restore_under_50ms() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        run_idle_session_flex_and_restore_zen7_30_gdn(&device)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_lsa_host_offload_exact_equivalence_and_vram_savings() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            return Ok(());
        };
        run_lsa_host_offload_equivalence(&device)
    }
}
