/// This is the lower-level manager of the cache. It manages swapping and copying the blocks and
/// actually allocates the KV cache for the CPU and GPU. It is used by the LLMEngine to execute
/// operations issued by the scheduler.
mod attention_backend;
/// Content-addressable block hashing for prefix caching (a chain hash per block).
pub mod block_hash;
/// Flat block pool with LRU free list for KV cache block management.
pub mod block_pool;
mod cache_engine;
mod config;
/// Encoder output cache for multimodal models (vision/audio encoder outputs).
pub mod encoder_cache;
/// KV Cache Manager: high-level block allocation, prefix cache lookups, per-request tracking.
pub mod kv_cache_manager;
#[cfg(test)]
mod kv_isolation;
pub(crate) mod layers;
mod scheduler;
pub const _PAD_SLOT_ID: i64 = -1;

pub use attention_backend::AttentionBackendKind;
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub use attention_backend::{
    FLASHINFER_DECODE_MAX_HEAD_SIZE, STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE,
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub use attention_backend::{
    FLASHINFER_PREFILL_MAX_HEAD_SIZE, FLASHINFER_TENSOR_CORE_DECODE_ENABLED,
    FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE,
};
pub use cache_engine::{CacheConfig, CacheEngine, PagedCacheType};
pub use config::{IndexEntries, KvCacheLayout, KvLayers, ModelConfigLike, ModelConfigMetadata};
use hanzo_ml::{DType, Device};
pub use kv_cache_manager::KVCacheManager;
pub use layers::PagedAttention;
pub use scheduler::{
    PagedAttentionScheduler, PagedAttentionSchedulerConfig, PagedAttentionSchedulerOutput,
};

use crate::MemoryUsage;
use tracing::info;

pub const DEFAULT_PAGED_ATTENTION_BLOCK_SIZE: usize = 32;

/// All memory counts in MB. Default for block size is 32.
#[derive(Clone, Copy)]
pub struct PagedAttentionConfig {
    pub(crate) block_size: Option<usize>,
    pub(crate) mem_gpu: MemoryGpuConfig,
    pub(crate) cache_type: PagedCacheType,
}

impl PagedAttentionConfig {
    pub fn new(
        block_size: Option<usize>,
        mem_gpu: MemoryGpuConfig,
        cache_type: PagedCacheType,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            block_size,
            mem_gpu,
            cache_type,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttentionImplementation {
    Eager,
    PagedAttention,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass)]
pub enum MemoryGpuConfig {
    MbAmount(usize),
    Utilization(f32),
    ContextSize(usize),
}

// See `pagedattention.cu` CALL_V1_LAUNCHER_BLOCK_SIZE
const SUPPORTED_BLOCK_SIZE: &[usize] = &[8, 16, 32];

const SIZE_IN_MB: usize = 1024 * 1024;

#[cfg(test)]
macro_rules! ctxt_to_blocks {
    ($context_len:expr, $dtype_size:expr, $block_size:expr, $config:expr) => {
        $context_len * $dtype_size * $config.kv_cache_elements_per_token()
    };
}

/// What a unified-memory plan is asked to size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvRequest {
    /// The automatic path: the working set (`demand` tokens), at least one context (`floor`
    /// tokens), within what fits.
    Auto { demand: usize, floor: usize },
    /// An explicit context of this many tokens: it fits or it is an error.
    Tokens(usize),
    /// An explicit KV budget in bytes: it fits or it is an error.
    Bytes(usize),
}

/// The KV cache bytes a unified-memory device gives the paged cache. The ceiling is the device's
/// budget (`IGPU_MEMORY_FRACTION` of physical RAM, already applied by [`MemoryUsage`]); charged
/// against it are the weights, the fixed non-KV memory (recurrent states, prefix snapshots,
/// activations, runtime) and the KV. There is no second reserve on top of the fraction. An
/// explicit request that does not fit is an error naming the shortfall, never a silent cap.
pub(crate) fn plan_unified(
    ceiling: usize,
    weights: usize,
    fixed: usize,
    request: KvRequest,
    per_token: usize,
) -> anyhow::Result<usize> {
    const GIB: f64 = (1u64 << 30) as f64;
    let room = ceiling as i128 - weights as i128 - fixed as i128;
    let short = |need: usize| {
        anyhow::anyhow!(
            "unified memory: {:.2} GiB of KV does not fit; the {:.2} GiB ceiling holds {:.2} GiB of weights and {:.2} GiB fixed, {:.2} GiB short (raise IGPU_MEMORY_FRACTION or ask for less)",
            need as f64 / GIB,
            ceiling as f64 / GIB,
            weights as f64 / GIB,
            fixed as f64 / GIB,
            (need as i128 - room) as f64 / GIB,
        )
    };
    let need = match request {
        KvRequest::Tokens(t) => t * per_token,
        KvRequest::Bytes(b) => b,
        KvRequest::Auto { demand, floor } => {
            let room_bytes = room.max(0) as usize;
            let want = (demand * per_token).min(room_bytes).max(floor * per_token);
            if (want as i128) > room {
                return Err(short(want));
            }
            return Ok(want);
        }
    };
    if (need as i128) > room {
        return Err(short(need));
    }
    Ok(need)
}

/// Memory values are in MBs or a percentage in [0,1]. Specify block size or the default is 32.
///
/// `model_weight_size_in_bytes`: total model weight footprint. When provided, the per-device
/// share (divided by number of devices for tensor parallelism) is subtracted from the KV cache
/// memory budget. Pass `Some(total_model_size_in_bytes)` when calling **before** model loading
/// (e.g. during device mapping) so the KV cache estimate reflects memory that will actually
/// remain after the weights are loaded. Post-loading callers should pass `None` since
/// `get_memory_available()` already reflects the loaded model.
///
/// `max_num_tokens`: on UNIFIED-memory devices (Metal, ROCm/Vulkan APUs, integrated/coherent
/// CUDA), caps the KV cache to this many tokens = the actual concurrent working set
/// (`max_seq_len * max_batch_size` = context * concurrency). Unlike discrete VRAM where unused
/// memory is otherwise wasted, wired KV buffers here compete with the model, OS, and compute for
/// one shared physical pool, so KV is sized to DEMAND, not capacity -- more concurrent
/// sessions/agents raise `max_batch_size` and grow KV automatically, always bounded by the
/// post-model/OS-reserve ceiling. On discrete CUDA this is ignored. Falls back to one context.
/// Resolves `PagedCacheType::Auto` using the hardware memory budget: constrained Vulkan devices
/// (`<= 16.5 GiB`, e.g. 16 GB unified-memory consoles/laptops or 8–12 GB discrete GPUs) auto-select
/// `Int8` KV cache out of the box without any env vars or manual config flags.
pub(crate) fn resolve_cache_type_for_budget(
    requested: PagedCacheType,
    is_vulkan: bool,
    total_vram_gib: f64,
) -> PagedCacheType {
    if matches!(requested, PagedCacheType::Auto) && is_vulkan {
        crate::kv_cache::KvPhasePolicy::recommended_for_vulkan_budget(total_vram_gib)
            .paged_cache_type_for_decode(0)
    } else {
        requested
    }
}

#[allow(clippy::too_many_arguments)]
pub fn calculate_cache_config(
    mem_gpu: MemoryGpuConfig,
    block_size: Option<usize>,
    dtype: DType,
    cache_type: PagedCacheType,
    config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
    silent: bool,
    model_weight_size_in_bytes: Option<usize>,
    max_num_tokens: Option<usize>,
) -> anyhow::Result<CacheConfig> {
    let block_size = block_size.unwrap_or(DEFAULT_PAGED_ATTENTION_BLOCK_SIZE);
    if !SUPPORTED_BLOCK_SIZE.contains(&block_size) {
        anyhow::bail!("Block size must be in {SUPPORTED_BLOCK_SIZE:?}, got {block_size}");
    }
    if config.kv_layers().is_empty() {
        anyhow::bail!("Model has no layer that holds a KV cache; disable PagedAttention.");
    }
    let cache_type = if matches!(cache_type, PagedCacheType::Auto) && device.is_vulkan() {
        let total_gib = MemoryUsage
            .query(device)
            .map(|m| m.total() as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(f64::INFINITY);
        let resolved = resolve_cache_type_for_budget(cache_type, true, total_gib);
        if !matches!(resolved, PagedCacheType::Auto) && !silent {
            info!(
                "Vulkan memory budget {total_gib:.1} GiB <= 16.5 GiB: auto-selected {resolved:?} KV cache."
            );
        }
        resolved
    } else {
        cache_type
    };
    let act_dtype = dtype;
    let dtype = cache_type.to_dtype(act_dtype);
    let per_token_bytes = cache_type.bytes_per_token(config, act_dtype);
    if per_token_bytes == 0 {
        anyhow::bail!("Model KV cache bytes per token is 0; disable PagedAttention.");
    }

    // For tensor parallelism, each device holds a fraction of the model weights. Approximate it like this.
    let num_devices = layer_devices.len().max(1);
    let model_weight_per_device_mb =
        model_weight_size_in_bytes.unwrap_or(0) / num_devices / SIZE_IN_MB;

    // A budget the caller named is an instruction, not a hint: the demand floor below applies only
    // to the automatic path.
    let mem_gpu_request = mem_gpu;

    let mut min_mem_gpu = usize::MAX;
    for dev in layer_devices {
        let device = dev.as_ref().unwrap_or(device);

        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let mem_gpu = match mem_gpu {
            MemoryGpuConfig::MbAmount(v) => v,
            MemoryGpuConfig::Utilization(f) => {
                let mem = MemoryUsage.query(device)?;
                let total = mem.total() as f32 / SIZE_IN_MB as f32;
                if model_weight_size_in_bytes.is_some() {
                    // Pre-loading: compute budget from total memory and known model size.
                    (total * f - model_weight_per_device_mb as f32).max(0.0) as usize
                } else {
                    let used = (mem.total() - mem.available()) as f32 / SIZE_IN_MB as f32;
                    (total * f - used).max(0.0) as usize
                }
            }
            MemoryGpuConfig::ContextSize(toks) => {
                // ContextSize is demand-driven (bytes needed for N tokens), not a memory budget, so model weight does not apply here.
                (toks * per_token_bytes) / SIZE_IN_MB
            }
        };
        min_mem_gpu = min_mem_gpu.min(mem_gpu);
    }

    // Unified-memory devices share physical RAM with the OS/CPU, so KV-cache wired buffers compete
    // for it: grabbing ~90% (the discrete-VRAM default) hangs or thrashes the allocation
    // (ROCm/WSL: an 88 GB alloc never returns; the Grace-Blackwell GB10 over-commits its 128 GB
    // unified pool). Cap KV to the model context instead. This covers Metal, the ROCm/Vulkan APUs,
    // AND integrated/coherent CUDA -- `is_integrated_gpu` reads CU_DEVICE_ATTRIBUTE_INTEGRATED, which
    // is 1 on Jetson and Grace-class parts (GB10/GH200). Discrete-VRAM CUDA keeps the ~90% path
    // (unused VRAM is otherwise wasted, so max request concurrency is the right default there).
    // `is_integrated_gpu` covers Metal, integrated/coherent CUDA (GB10/GH200/Jetson), AND
    // integrated/unified Vulkan iGPUs/APUs (Core Ultra Xe2/Xe3, AMD 8060S) while keeping discrete
    // Vulkan VRAM cards (Intel Arc B580 12GB, Arc Pro B50 16GB, Arc Pro B60 24GB) on the discrete
    // VRAM path.
    #[allow(unused_mut, unused_variables)]
    let mut mem_gpu = min_mem_gpu;
    // `is_integrated_gpu` distinguishes unified-memory ROCm APUs (MI300A, Strix Halo gfx1151)
    // from discrete Instinct HBM cards (MI210/MI250X/MI300X/MI325X/MI350X/MI355X) and discrete
    // Radeon cards so discrete HBM stays on the discrete-VRAM allocation path.
    let unified_memory = crate::utils::normal::is_integrated_gpu(device);
    // `is_integrated_gpu` accurately distinguishes unified APUs/iGPUs (Metal, CUDA GB10/GH200,
    // ROCm MI300A & Strix Halo, Vulkan Core Ultra Xe2/Xe3 & AMD 8060S) from discrete HBM/VRAM GPUs.
    if unified_memory {
        // One pool holds the weights, the fixed working set and the KV, so the KV is planned
        // against the device budget (the fraction), sized to demand on the automatic path.
        let per_token = per_token_bytes;
        let mem = MemoryUsage.query(device)?;
        let (ceiling, weights) = match model_weight_size_in_bytes {
            Some(w) => (mem.total(), w / num_devices),
            // After loading, what is allocated already holds the weights.
            None => (mem.available(), 0),
        };
        let request = match mem_gpu_request {
            MemoryGpuConfig::ContextSize(t) => KvRequest::Tokens(t),
            MemoryGpuConfig::MbAmount(mb) => KvRequest::Bytes(mb * SIZE_IN_MB),
            MemoryGpuConfig::Utilization(_) => KvRequest::Auto {
                demand: max_num_tokens
                    .unwrap_or(config.max_seq_len())
                    .max(config.max_seq_len()),
                floor: max_num_tokens.map_or(config.max_seq_len(), |m| m.min(config.max_seq_len())),
            },
        };
        let kv = plan_unified(ceiling, weights, 0, request, per_token)?;
        let target = kv / SIZE_IN_MB;
        if target != mem_gpu && !silent {
            info!(
                "Unified memory: KV cache {} MB -> {} MB ({} max-context sequences).",
                mem_gpu,
                target,
                (kv / (per_token * config.max_seq_len()).max(1)).max(1),
            );
        }
        mem_gpu = target;
    }

    let num_gpu_blocks = (mem_gpu * SIZE_IN_MB) / (block_size * per_token_bytes);
    if num_gpu_blocks == 0 {
        anyhow::bail!("Num GPU blocks is 0. This means there is not enough memory. Either reduce the memory amount/utilization/context size or disable PagedAttention.");
    }

    if model_weight_size_in_bytes.is_none() {
        // Post-weight-load actual KV cache allocation: atomically enforce physical-memory
        // admission (never counting swap) and update the process lease BEFORE allocating tensors.
        crate::utils::memory_admission::admit_kv_allocation(device, mem_gpu * SIZE_IN_MB)?;
    }

    if !silent {
        info!("Allocating {mem_gpu} MB for PagedAttention KV cache per GPU");
        info!("PagedAttention KV cache type is {cache_type:?} (storage {dtype:?}, {per_token_bytes} B/tok)");
        info!("Using PagedAttention with block size {block_size} and {num_gpu_blocks} GPU blocks: available context length is {} tokens", num_gpu_blocks*block_size);
    }
    Ok(CacheConfig {
        block_size,
        num_gpu_blocks,
        cache_type,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GB10: MemTotal 127,600,508 KiB. Serving Qwen3.8-Flash-Next at 1,048,576 bf16 tokens with 8
    /// sequences: 77,632,650,240 B of weights, 27,456 B of KV per token, and fixed memory of 8 x
    /// 2 x 116,379,648 B of recurrent state plus 1 GiB of prefix snapshots and 3.5 GiB runtime.
    fn gb10(fraction: f64) -> anyhow::Result<usize> {
        let mem_total = 127_600_508usize * 1024;
        let ceiling = (mem_total as f64 * fraction) as usize;
        let fixed = 8 * 2 * 116_379_648 + (1 << 30) + (7 << 29);
        plan_unified(
            ceiling,
            77_632_650_240,
            fixed,
            KvRequest::Tokens(1_048_576),
            27_456,
        )
        .map(|kv| ceiling - 77_632_650_240 - fixed - kv)
    }

    #[test]
    fn vulkan_budget_auto_selects_int8_kv_out_of_box() {
        assert_eq!(
            resolve_cache_type_for_budget(PagedCacheType::Auto, true, 16.0),
            PagedCacheType::Int8
        );
        assert_eq!(
            resolve_cache_type_for_budget(PagedCacheType::Auto, true, 12.0),
            PagedCacheType::Int8
        );
        assert_eq!(
            resolve_cache_type_for_budget(PagedCacheType::Auto, true, 128.0),
            PagedCacheType::Auto
        );
        assert_eq!(
            resolve_cache_type_for_budget(PagedCacheType::F8E4M3, true, 16.0),
            PagedCacheType::F8E4M3
        );
        assert_eq!(
            resolve_cache_type_for_budget(PagedCacheType::Auto, false, 16.0),
            PagedCacheType::Auto
        );
    }

    #[test]
    fn unified_plan_fits_1m_at_090() {
        let left = gb10(0.90).expect("1M fits at 0.90");
        assert!(
            left >= 4 << 30,
            "only {:.2} GiB of ceiling left",
            left as f64 / (1u64 << 30) as f64
        );
    }

    #[test]
    fn unified_plan_refuses_1m_at_085() {
        let err = gb10(0.85).expect_err("1M must not fit at 0.85").to_string();
        assert!(err.contains("1.91 GiB short"), "{err}");
    }

    #[test]
    fn unified_plan_auto_is_demand_capped() {
        // demand below room: the demand; demand above room: the room; floor above room: error
        let r = plan_unified(
            100,
            20,
            10,
            KvRequest::Auto {
                demand: 5,
                floor: 2,
            },
            4,
        )
        .unwrap();
        assert_eq!(r, 20);
        let r = plan_unified(
            100,
            20,
            10,
            KvRequest::Auto {
                demand: 50,
                floor: 2,
            },
            4,
        )
        .unwrap();
        assert_eq!(r, 70);
        assert!(plan_unified(
            100,
            20,
            10,
            KvRequest::Auto {
                demand: 50,
                floor: 20
            },
            4
        )
        .is_err());
        assert!(plan_unified(100, 20, 10, KvRequest::Bytes(71), 4).is_err());
        assert_eq!(
            plan_unified(100, 20, 10, KvRequest::Bytes(70), 4).unwrap(),
            70
        );
    }

    /// Qwen3.5-27B shape: 64 decoder layers, 4 KV heads of 128, of which 16 are full attention.
    fn dense() -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: 262144,
            num_layers: 64,
            hidden_size: 4096,
            num_kv_heads: 4,
            num_attn_heads: 32,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
        }
    }

    fn hybrid() -> KvLayers<ModelConfigMetadata> {
        KvLayers::new(dense(), (0..64).filter(|i| (i + 1) % 4 == 0).collect())
    }

    fn blocks(config: &dyn ModelConfigLike, mem_gpu: MemoryGpuConfig) -> usize {
        calculate_cache_config(
            mem_gpu,
            Some(32),
            DType::BF16,
            PagedCacheType::Auto,
            config,
            &Device::Cpu,
            &[None],
            true,
            None,
            None,
        )
        .unwrap()
        .num_gpu_blocks
    }

    #[test]
    fn hybrid_caches_only_its_attention_layers() {
        assert_eq!(hybrid().kv_layers().len(), 16);
        assert_eq!(
            blocks(&hybrid(), MemoryGpuConfig::MbAmount(8192)),
            4 * blocks(&dense(), MemoryGpuConfig::MbAmount(8192))
        );
    }

    #[test]
    fn hybrid_context_costs_a_quarter_of_the_bytes() {
        let bytes =
            |config: &dyn ModelConfigLike| ctxt_to_blocks!(262144usize, 2usize, 32usize, config);
        // 16 layers x 2 (K,V) x 4 kv heads x 128 head dim x 2 bytes = 32 KB/token.
        assert_eq!(bytes(&hybrid()), 262144 * 32 * 1024);
        assert_eq!(bytes(&dense()), 4 * bytes(&hybrid()));
    }

    /// zen6 shape: 48 decoder layers with gated attention (2 KV heads of 256) at every
    /// fourth, and after them each attention layer's QSA index cache (1 head of 128) at
    /// `48 + layer`, read by that layer.
    pub(super) struct Indexed;

    impl Indexed {
        const DEPTH: usize = 48;

        fn attention() -> impl Iterator<Item = usize> {
            (0..Self::DEPTH).filter(|i| (i + 1) % 4 == 0)
        }
    }

    impl ModelConfigLike for Indexed {
        fn max_seq_len(&self) -> usize {
            262144
        }
        fn num_layers(&self) -> usize {
            Self::DEPTH
        }
        fn hidden_size(&self) -> usize {
            2560
        }
        fn num_kv_heads(&self) -> usize {
            2
        }
        fn num_attn_heads(&self) -> usize {
            24
        }
        fn k_head_dim(&self) -> usize {
            256
        }
        fn v_head_dim(&self) -> usize {
            256
        }
        fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
            if layer_idx < Self::DEPTH {
                2
            } else {
                1
            }
        }
        fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
            if layer_idx < Self::DEPTH {
                256
            } else {
                128
            }
        }
        fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
            self.k_head_dim_for_layer(layer_idx)
        }
        fn kv_layers(&self) -> Vec<usize> {
            Self::attention()
                .chain(Self::attention().map(|l| Self::DEPTH + l))
                .collect()
        }
        fn kv_reader(&self, layer_idx: usize) -> Option<usize> {
            Some(layer_idx % Self::DEPTH)
        }
    }

    /// The budget as it was before entries were sized per layer: every entry charged the model's
    /// one `2 * kv_heads * max(k, v)`, or its MLA latent row.
    fn uniform(config: &ModelConfigMetadata, mb: usize) -> usize {
        let row = match config.kv_cache_layout {
            KvCacheLayout::Mla {
                kv_lora_rank,
                kpe_head_dim,
            } => kv_lora_rank + kpe_head_dim,
            _ => 2 * config.num_kv_heads * config.k_head_dim.max(config.v_head_dim),
        };
        let entries = config.kv_layers().len();
        mb * SIZE_IN_MB / 2 / 32 / entries / row
    }

    #[test]
    fn uniform_models_keep_their_block_counts() {
        let mla = ModelConfigMetadata {
            num_layers: 61,
            kv_cache_layout: KvCacheLayout::Mla {
                kv_lora_rank: 512,
                kpe_head_dim: 64,
            },
            ..dense()
        };
        // Absorbed-MLA GGUF shape: one head, K wider than V.
        let absorbed = ModelConfigMetadata {
            num_kv_heads: 1,
            k_head_dim: 576,
            v_head_dim: 512,
            ..dense()
        };
        for config in [&dense(), &mla, &absorbed] {
            for mb in [7, 8192, 12345, 65536] {
                assert_eq!(
                    blocks(config, MemoryGpuConfig::MbAmount(mb)),
                    uniform(config, mb)
                );
            }
        }
        for mb in [7, 8192, 12345] {
            let hybrid = hybrid();
            let entries = hybrid.kv_layers().len();
            assert_eq!(
                blocks(&hybrid, MemoryGpuConfig::MbAmount(mb)),
                mb * SIZE_IN_MB / 2 / 32 / entries / (2 * 4 * 128)
            );
        }
        for toks in [4096, 100_003, 262144] {
            let mb = toks * 2 * 64 * (2 * 4 * 128) / SIZE_IN_MB;
            assert_eq!(
                blocks(&dense(), MemoryGpuConfig::ContextSize(toks)),
                uniform(&dense(), mb)
            );
        }
    }

    #[test]
    fn mixed_cache_charges_each_entry_its_own_size() {
        // 12 x 2 (K,V) x 2 heads x 256 + 12 x 2 x 1 head x 128 elements per token.
        let row = 12 * 1024 + 12 * 256;
        assert_eq!(Indexed.kv_layers().len(), 24);
        assert_eq!(Indexed.kv_cache_elements_per_token(), row);
        for mb in [7, 8192, 12345] {
            let charged = blocks(&Indexed, MemoryGpuConfig::MbAmount(mb));
            assert_eq!(charged, mb * SIZE_IN_MB / 2 / 32 / row);
            // Charging all 24 entries the attention layers' 1024 would have lost 3/8 of them.
            assert!(charged > mb * SIZE_IN_MB / 2 / 32 / 24 / 1024);
        }

        // What the engine allocates for those blocks is exactly what the budget charged.
        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 3,
            cache_type: PagedCacheType::Auto,
        };
        let engine = CacheEngine::new(&Indexed, &cache, DType::BF16, &Device::Cpu, vec![]).unwrap();
        let held: usize = engine
            .get_kv_cache()
            .iter()
            .map(|(k, v)| k.elem_count() + v.elem_count())
            .sum();
        assert_eq!(held, 3 * 32 * row);
    }

    #[test]
    fn lazy_looped_cache_engine_allocates_pass0_only_until_higher_passes_requested() {
        // Zen7-Coder-35B-A3B shape: 40 base layers (10 full attn at 3,7,...,39), loop span 12..28
        // (width 16, 4 full attn per pass), max_passes = 9 -> 168 cache layers, 42 attn + 42 index.
        let base_layers = 40usize;
        let span_start = 12usize;
        let span_width = 16usize;
        let max_passes = 9usize;
        let cache_layers = base_layers + (max_passes - 1) * span_width;
        let is_attn = |l: usize| (l + 1) % 4 == 0;
        let mut attn_layers: Vec<usize> = (0..base_layers).filter(|&l| is_attn(l)).collect();
        for p in 1..max_passes {
            for off in 0..span_width {
                if is_attn(span_start + off) {
                    attn_layers.push(base_layers + (p - 1) * span_width + off);
                }
            }
        }
        assert_eq!(attn_layers.len(), 42);

        let cfg = KvLayers::indexed(
            ModelConfigMetadata {
                max_seq_len: 1_048_576,
                num_layers: cache_layers,
                hidden_size: 2048,
                num_kv_heads: 2,
                num_attn_heads: 16,
                sliding_window: None,
                k_head_dim: 256,
                v_head_dim: 256,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            &attn_layers,
            IndexEntries {
                num_layers: cache_layers,
                width: 128,
            },
        )
        .with_loop_span(base_layers, span_width);

        assert_eq!(cfg.kv_layers().len(), 84);
        // 42 * (2*2*256) + 42 * (2*1*128) = 42 * 1280 = 53,760 elements = 105 KiB/tok in BF16.
        assert_eq!(cfg.kv_cache_elements_per_token() * 2, 105 * 1024);

        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 4,
            cache_type: PagedCacheType::Auto,
        };
        let engine = CacheEngine::new(&cfg, &cache, DType::BF16, &Device::Cpu, vec![]).unwrap();
        let tokens = cache.num_gpu_blocks * cache.block_size;

        // Startup (passes=1): ONLY pass 0 (10 attn + 10 index = 25 KiB/tok) allocated; passes 1..8 = 0 B.
        assert_eq!(engine.allocated_bytes(), tokens * 25 * 1024);
        engine.ensure_passes(1).unwrap();
        assert_eq!(engine.allocated_bytes(), tokens * 25 * 1024);

        // Requesting passes=3 materializes ONLY pass 1 & pass 2 (+20 KiB/tok -> 45 KiB/tok).
        engine.ensure_passes(3).unwrap();
        assert_eq!(engine.allocated_bytes(), tokens * 45 * 1024);

        // Requesting passes=9 materializes all 9 passes (105 KiB/tok).
        engine.ensure_passes(9).unwrap();
        assert_eq!(engine.allocated_bytes(), tokens * 105 * 1024);

        // Unified memory 128 GB (ceiling=120 GiB, weights=20.84 GiB) with max_passes=9 (105 KiB/tok):
        // Explicit 65,536 context fits at 6.72 GiB, and Auto with floor=4096 caps cleanly to room
        // instead of crashing at 105 GiB.
        let ceiling = 120usize << 30;
        let weights = (20.84 * (1u64 << 30) as f64) as usize;
        let per_token = 105 * 1024;
        let kv_64k = plan_unified(ceiling, weights, 0, KvRequest::Tokens(65_536), per_token)
            .expect("64K context must fit on 128 GB unified memory");
        assert_eq!(kv_64k, 65_536 * per_token);
        let kv_auto = plan_unified(
            ceiling,
            weights,
            0,
            KvRequest::Auto {
                demand: 1_048_576,
                floor: 4096,
            },
            per_token,
        )
        .expect("Auto unified plan must fit room instead of OOMing at 105 GiB");
        assert_eq!(kv_auto, ceiling - weights);
    }

    #[test]
    fn zen7_q4_and_q3_cache_engine_allocate_exact_compressed_bytes() {
        // Zen 7 full-attention KV: 10 layers x 2 kv_heads x 256 head_dim.
        let zen7 = KvLayers::new(
            ModelConfigMetadata {
                max_seq_len: 1_048_576,
                num_layers: 40,
                hidden_size: 2048,
                num_kv_heads: 2,
                num_attn_heads: 16,
                sliding_window: None,
                k_head_dim: 256,
                v_head_dim: 256,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            (0..40).filter(|i| (i + 1) % 4 == 0).collect(),
        );
        assert_eq!(zen7.kv_layers().len(), 10);

        let bf16_bpt = PagedCacheType::Auto.bytes_per_token(&zen7, DType::BF16);
        let fp8_bpt = PagedCacheType::F8E4M3.bytes_per_token(&zen7, DType::BF16);
        let q4_bpt = PagedCacheType::Q4.bytes_per_token(&zen7, DType::BF16);
        let q3_bpt = PagedCacheType::Q3.bytes_per_token(&zen7, DType::BF16);

        assert_eq!(bf16_bpt, 20_480); // 20.00 GiB / 1M tokens
        assert_eq!(fp8_bpt, 10_240); // 10.00 GiB / 1M tokens
        assert_eq!(q4_bpt, 5_440); // 5.3125 GiB / 1M tokens
        assert_eq!(q3_bpt, 3_680); // 3.59375 GiB / 1M tokens

        assert!(fp8_bpt as f64 / q4_bpt as f64 >= 1.85);
        assert!(bf16_bpt as f64 / q4_bpt as f64 >= 3.70);
        assert!(fp8_bpt as f64 / q3_bpt as f64 >= 2.70);
        assert!(bf16_bpt as f64 / q3_bpt as f64 >= 5.50);

        // Verify CacheEngine allocates the exact byte counts predicted by bytes_per_token.
        for (cache_type, expected_bpt) in
            [(PagedCacheType::Q4, q4_bpt), (PagedCacheType::Q3, q3_bpt)]
        {
            let cfg = CacheConfig {
                block_size: 32,
                num_gpu_blocks: 4,
                cache_type,
            };
            let engine = CacheEngine::new(&zen7, &cfg, DType::BF16, &Device::Cpu, vec![]).unwrap();
            assert_eq!(engine.allocated_bytes(), 4 * 32 * expected_bpt);
        }

        // Verify calculate_cache_config yields >= 3.7x (Q4) and >= 5.5x (Q3) more blocks in same VRAM.
        let blocks_for = |ct: PagedCacheType| {
            calculate_cache_config(
                MemoryGpuConfig::MbAmount(4096),
                Some(32),
                DType::BF16,
                ct,
                &zen7,
                &Device::Cpu,
                &[None],
                true,
                None,
                None,
            )
            .unwrap()
            .num_gpu_blocks
        };
        let b_bf16 = blocks_for(PagedCacheType::Auto);
        let b_fp8 = blocks_for(PagedCacheType::F8E4M3);
        let b_q4 = blocks_for(PagedCacheType::Q4);
        let b_q3 = blocks_for(PagedCacheType::Q3);
        assert!(b_q4 as f64 / b_fp8 as f64 >= 1.85);
        assert!(b_q4 as f64 / b_bf16 as f64 >= 3.70);
        assert!(b_q3 as f64 / b_fp8 as f64 >= 2.70);
        assert!(b_q3 as f64 / b_bf16 as f64 >= 5.50);
    }
}
