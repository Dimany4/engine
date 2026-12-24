//! PagedAttention configuration options
//!
//! Unified design replacing the confusing 5-flag system with clear semantics.

use clap::{Args, ValueEnum};
use hanzo_engine::PagedCacheType;
use serde::Deserialize;

/// Cache and attention configuration
#[derive(Args, Clone, Deserialize, Default)]
pub struct CacheOptions {
    #[command(flatten)]
    pub paged_attn: PagedAttentionOptions,

    /// Device / memory preset (`auto`, `nano` [256M SSD], `mobile` [1G SSD], `mini` [2G SSD],
    /// `pro` [8G SSD], `console` [16G UMA], `handheld` [24G UMA], `desktop`; aliases `ultra`,
    /// `laptop`, `workstation`). Overridden by explicit `--mem-budget`.
    #[arg(long = "low-mem", default_value = "auto", value_parser = parse_low_mem_profile)]
    #[serde(default)]
    pub low_mem: LowMemPreset,

    /// Explicit expert-cache RAM budget for extreme low-memory MoE streaming (e.g. `256M`, `512M`, `2G`).
    /// Setting this automatically enables disk-streaming routed experts under a bounded LRU cache.
    #[arg(long = "mem-budget", value_parser = parse_byte_size)]
    #[serde(default)]
    pub mem_budget: Option<u64>,

    /// Stream routed MoE expert banks from disk through a bounded LRU cache (auto-enabled by `--mem-budget`).
    #[arg(long = "stream-experts", default_value_t = false)]
    #[serde(default)]
    pub stream_experts: bool,

    /// Bypass OS file page cache (`F_NOCACHE` / `MADV_DONTNEED`) for deterministic low-RAM runs & benchmarks.
    #[arg(long = "no-page-cache", default_value_t = false)]
    #[serde(default)]
    pub no_page_cache: bool,

    /// Evict model weight files from the OS page cache before load (rootless cold-cache benchmarking).
    #[arg(long = "evict-page-cache", default_value_t = false)]
    #[serde(default)]
    pub evict_page_cache: bool,

    /// Dynamically shrink/grow SSD expert LRU cache under live OS RAM pressure (consumer APUs).
    #[arg(long = "adaptive-memory", default_value_t = false)]
    #[serde(default)]
    pub adaptive_memory: bool,

    /// Cauchy-Schwarz bucketed vocabulary head tolerance (`0` = lossless exact greedy/top-k early
    /// exit; `0 < eps <= 0.5` = certified TV-bounded softmax `TV(p_approx, p_exact) <= eps`).
    #[arg(long = "vocab-prune-eps", value_parser = parse_vocab_prune_eps)]
    #[serde(default)]
    pub vocab_prune_eps: Option<f32>,
}

impl CacheOptions {
    /// Apply low-memory expert streaming, page-cache, and vocab-head pruning flags.
    pub fn apply_low_memory_settings(&self) {
        self.low_mem.into_ml().apply();
        if self.no_page_cache {
            hanzo_ml::quantized::expert_stream::set_no_page_cache(true);
        }
        if self.evict_page_cache {
            hanzo_ml::quantized::expert_stream::set_evict_page_cache(true);
        }
        if self.adaptive_memory {
            hanzo_ml::quantized::expert_stream::set_adaptive_memory(true);
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        }
        if let Some(bytes) = self.mem_budget {
            hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(bytes));
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        } else if self.stream_experts {
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        }
        hanzo_engine::set_vocab_prune_eps(self.vocab_prune_eps);
    }
}

pub fn parse_vocab_prune_eps(raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid --vocab-prune-eps `{raw}` (expected float in 0.0..=0.5)"))?;
    if !v.is_finite() || !(0.0..=0.5).contains(&v) {
        return Err(format!(
            "--vocab-prune-eps must be finite and in 0.0..=0.5, got {v}"
        ));
    }
    Ok(v)
}

/// Parse human-readable byte sizes (`256M`, `512MiB`, `2G`, `1.5GB`, or raw bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LowMemPreset {
    #[default]
    Auto,
    Ultra,
    Mobile,
    Laptop,
    Workstation,
    Console,
    Handheld,
    Desktop,
}

impl LowMemPreset {
    pub const fn into_ml(self) -> hanzo_ml::quantized::expert_stream::LowMemoryProfile {
        use hanzo_ml::quantized::expert_stream::LowMemoryProfile;
        match self {
            Self::Auto => LowMemoryProfile::Auto,
            Self::Ultra => LowMemoryProfile::Ultra,
            Self::Mobile => LowMemoryProfile::Mobile,
            Self::Laptop => LowMemoryProfile::Laptop,
            Self::Workstation => LowMemoryProfile::Workstation,
            Self::Console => LowMemoryProfile::Console,
            Self::Handheld => LowMemoryProfile::Handheld,
            Self::Desktop => LowMemoryProfile::Desktop,
        }
    }
}

pub fn parse_low_mem_profile(raw: &str) -> Result<LowMemPreset, String> {
    use hanzo_ml::quantized::expert_stream::LowMemoryProfile;
    Ok(match LowMemoryProfile::parse(raw)? {
        LowMemoryProfile::Auto => LowMemPreset::Auto,
        LowMemoryProfile::Ultra => LowMemPreset::Ultra,
        LowMemoryProfile::Mobile => LowMemPreset::Mobile,
        LowMemoryProfile::Laptop => LowMemPreset::Laptop,
        LowMemoryProfile::Workstation => LowMemPreset::Workstation,
        LowMemoryProfile::Console => LowMemPreset::Console,
        LowMemoryProfile::Handheld => LowMemPreset::Handheld,
        LowMemoryProfile::Desktop => LowMemPreset::Desktop,
    })
}

pub fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return Err("memory budget cannot be empty".into());
    }
    let (num_str, mult): (&str, f64) = if let Some(v) = s.strip_suffix("GIB").or_else(|| s.strip_suffix("GB")).or_else(|| s.strip_suffix('G')) {
        (v, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("MIB").or_else(|| s.strip_suffix("MB")).or_else(|| s.strip_suffix('M')) {
        (v, 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("KIB").or_else(|| s.strip_suffix("KB")).or_else(|| s.strip_suffix('K')) {
        (v, 1024.0)
    } else if let Some(v) = s.strip_suffix('B') {
        (v, 1.0)
    } else {
        (s.as_str(), 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid byte size `{raw}` (expected e.g. `256M`, `2G`)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("byte size `{raw}` must be > 0"));
    }
    Ok((val * mult) as u64)
}

/// PagedAttention configuration
#[derive(Args, Clone, Deserialize)]
pub struct PagedAttentionOptions {
    /// PagedAttention mode
    /// - auto: enabled on CUDA, disabled on Metal/CPU (default)
    /// - on: force enable (fails if unsupported)
    /// - off: force disable
    #[arg(long = "paged-attn", default_value = "auto", value_enum)]
    #[serde(default)]
    pub mode: PagedAttnMode,

    /// Allocate KV cache for this context length.
    /// If not specified, defaults to using 90% of available VRAM.
    #[arg(long = "pa-context-len")]
    pub context_len: Option<usize>,

    /// GPU memory to allocate in MBs (alternative to context-len)
    #[arg(long = "pa-memory-mb", conflicts_with = "context_len")]
    pub memory_mb: Option<usize>,

    /// GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb)
    #[arg(long = "pa-memory-fraction", conflicts_with_all = ["context_len", "memory_mb"])]
    pub memory_fraction: Option<f32>,

    /// Tokens per block (default: 32 on CUDA)
    #[arg(long = "pa-block-size")]
    pub block_size: Option<usize>,

    /// KV cache quantization type (`auto`, `fp8`/`f8e4m3`, `int8`, `q4`/`int4`, `q3`/`turboquant`/`polar`)
    #[arg(
        long = "pa-cache-type",
        visible_alias = "kv-cache-dtype",
        default_value = "auto",
        value_parser = parse_cache_type
    )]
    #[serde(default, alias = "kv_cache_dtype")]
    pub cache_type: PagedCacheType,
}

impl Default for PagedAttentionOptions {
    fn default() -> Self {
        Self {
            mode: PagedAttnMode::Auto,
            context_len: None,
            memory_mb: None,
            memory_fraction: None,
            block_size: None,
            cache_type: PagedCacheType::Auto,
        }
    }
}

/// PagedAttention operation mode
#[derive(Clone, Copy, ValueEnum, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PagedAttnMode {
    /// Automatic: enabled on CUDA, disabled on Metal/CPU
    #[default]
    Auto,
    /// Force enable (error if device doesn't support it)
    On,
    /// Force disable
    Off,
}

impl PagedAttentionOptions {
    /// Convert to the flags expected by ServerBuilder
    pub fn into_builder_flags(self) -> PagedAttnBuilderFlags {
        let enable = match self.mode {
            PagedAttnMode::Auto => None,
            PagedAttnMode::On => Some(true),
            PagedAttnMode::Off => Some(false),
        };

        (
            enable,
            self.memory_mb,
            self.memory_fraction,
            self.context_len,
            self.block_size,
            self.cache_type,
        )
    }
}

fn parse_cache_type(s: &str) -> Result<PagedCacheType, String> {
    s.parse()
}

/// PagedAttention builder flags type alias
pub type PagedAttnBuilderFlags = (
    Option<bool>,   // paged_attn enable flag
    Option<usize>,  // gpu_mem (MBs)
    Option<f32>,    // gpu_mem_usage (fraction)
    Option<usize>,  // context_len
    Option<usize>,  // block_size
    PagedCacheType, // cache_type
);

#[cfg(test)]
mod byte_size_tests {
    use super::parse_byte_size;

    #[test]
    fn parse_byte_size_handles_units() {
        assert_eq!(parse_byte_size("256M").unwrap(), 256 * 1024 * 1024);
        assert_eq!(parse_byte_size("2G").unwrap(), 2 * 1024 * 1024 * 1024);
        assert_eq!(parse_byte_size("1.5GB").unwrap(), 1_610_612_736);
        assert_eq!(parse_byte_size("4096").unwrap(), 4096);
        assert!(parse_byte_size("0G").is_err());
        assert!(parse_byte_size("abc").is_err());
    }
}
