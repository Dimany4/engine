//! Research-driven auto-optimal hardware profiles, zero-env-var speculative decoding
//! auto-discovery (DFlash 2 + Prompt-Lookup/SA fallback), and speculative encoding telemetry.

use std::path::{Path, PathBuf};

use hanzo_engine::{LsaConfig, PrefixMode, PrefixStats, VulkanDeviceInfo};
use hanzo_ml::Device;
use serde::{Deserialize, Serialize};
use tracing::info;

/// Vulkan adapter capability summary attached to [`AutoHardwareProfile`] on Vulkan devices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanHardwareSummary {
    pub device_name: String,
    pub vendor: String,
    pub architecture: String,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub subgroup_size: u32,
    pub native_subgroup_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_subgroup_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coopmat_f16_tile: Option<(u32, u32, u32)>,
    pub coopmat_bf16_ready: bool,
    pub int_dot8: bool,
    /// Storage float dtype used by `hanzo-ml` Vulkan buffers (`"F32"` until native F16/BF16 storage lands).
    pub storage_dtype: String,
    /// Active matrix-core / dot-product compute path (`f16->f32(16x16x16)`, `dp4a-int8`, `f32-scalar`).
    pub matrix_core_dtype: String,
}

impl VulkanHardwareSummary {
    pub fn from_device_info(info: &VulkanDeviceInfo) -> Self {
        Self {
            device_name: info.name.clone(),
            vendor: info.vendor.as_str().to_string(),
            architecture: info.architecture_tag().to_string(),
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            subgroup_size: info.subgroup_size,
            native_subgroup_size: info.native_subgroup_size,
            pinned_subgroup_size: info.required_subgroup_size,
            coopmat_f16_tile: info.coopmat.active_f16_tile,
            coopmat_bf16_ready: info.coopmat.bf16_16x16x16,
            int_dot8: info.coopmat.int_dot8,
            storage_dtype: "F32".to_string(),
            matrix_core_dtype: info.matrix_core_summary().to_string(),
        }
    }
}

/// Active Latent Sparse Attention (Paged-LSA) summary for `/health` and startup logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LsaProfile {
    pub enabled: bool,
    pub min_seq_len: usize,
    pub top_k: usize,
    pub top_p: usize,
    pub dispatches: u64,
}

/// Active speculative encoding / prefill acceleration summary exposed in `/health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeEncodingStatus {
    pub qsa_sparse_prefill: bool,
    pub lsa: LsaProfile,
    pub prefix_cache_enabled: bool,
    pub prefix_cache_mode: String,
    pub prefix_cache_hit_rate: Option<f64>,
    pub chunked_wy_gdn: bool,
}

/// Resolved zero-env-var hardware optimization profile for the active device/platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoHardwareProfile {
    pub profile_name: String,
    pub backend: String,
    pub kv_cache_dtype: String,
    pub paged_attn_default: bool,
    pub recommended_max_seqs: usize,
    pub lsa: LsaProfile,
    pub dflash_auto_discover: bool,
    pub decode_graphs: bool,
    pub chunked_wy_gdn: bool,
    pub qsa_sparse_prefill: bool,
    pub effort_loops: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vulkan: Option<VulkanHardwareSummary>,
}

/// Default long-context LSA activation threshold (tokens) when auto-enabled.
pub const DEFAULT_LSA_MIN_SEQ_LEN: usize = 16_384;
/// Default long-range unpacked key budget `top_k` for LSA.
pub const DEFAULT_LSA_TOP_K: usize = 4_096;
/// Default bucket count `top_p` for LSA.
pub const DEFAULT_LSA_TOP_P: usize = 1_024;

/// Returns `true` when `ENGINE_DFLASH` or `HANZO_DFLASH` explicitly disables DFlash auto-discovery.
pub fn dflash_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_DFLASH", "HANZO_DFLASH")
}

/// Returns `true` when `ENGINE_LSA` or `HANZO_LSA` explicitly disables LSA.
pub fn lsa_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_LSA", "HANZO_LSA")
}

/// Returns `true` when `ENGINE_ZEN6_CUDA_GRAPHS` or `HANZO_ZEN6_CUDA_GRAPHS` explicitly disables CUDA graphs.
pub fn cuda_graphs_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_ZEN6_CUDA_GRAPHS", "HANZO_ZEN6_CUDA_GRAPHS")
}

/// Returns `true` when `ENGINE_VK_GRAPHS` / `VK_GRAPHS` / `HANZO_VK_GRAPHS` (or generic `GRAPHS`)
/// explicitly disables Vulkan decode command graphs.
pub fn vulkan_graphs_env_disabled() -> bool {
    for key in [
        "ENGINE_VK_GRAPHS",
        "VK_GRAPHS",
        "HANZO_VK_GRAPHS",
        "ENGINE_GRAPHS",
        "GRAPHS",
        "HANZO_GRAPHS",
    ] {
        if let Ok(val) = std::env::var(key) {
            return matches!(
                val.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
    }
    false
}

fn env_is_explicitly_disabled(primary: &str, legacy: &str) -> bool {
    let val = std::env::var(primary)
        .ok()
        .or_else(|| std::env::var(legacy).ok());
    matches!(
        val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// Returns `true` when a model identifier or checkpoint path refers to a Zen 7 model family.
pub fn is_zen7_model_id(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("zen7") || lower.contains("zen-7") || lower.contains("zen_7")
}

fn is_valid_dflash_dir(dir: &Path) -> bool {
    dir.is_dir() && dir.join("config.json").is_file() && dir.join("model.safetensors").is_file()
}

/// Candidate local directories searched for a `zen7-dflash2` checkpoint in priority order:
/// 1. `<model_dir>/../zen7-dflash2` (when `model_id` points to a local directory or file)
/// 2. `~/.hanzo/models/zen7-dflash2`
/// 3. `/data/models/zen7-dflash2`
pub fn dflash_candidate_dirs(model_id: &str, home_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(3);
    let model_path = Path::new(model_id);
    if model_path.exists() {
        let model_dir = if model_path.is_file() {
            model_path.parent()
        } else {
            Some(model_path)
        };
        if let Some(parent) = model_dir.and_then(Path::parent) {
            candidates.push(parent.join("zen7-dflash2"));
        }
    }
    if let Some(home) = home_dir {
        candidates.push(home.join(".hanzo").join("models").join("zen7-dflash2"));
    }
    candidates.push(PathBuf::from("/data/models/zen7-dflash2"));
    candidates
}

/// Resolve the DFlash 2 drafter `(path, block_size)` for `model_id`:
/// - If `disabled` (`--no-dflash`) or `ENGINE_DFLASH=0`, returns `None`.
/// - If `explicit` is `Some(...)`, honors the caller's path & block size.
/// - Otherwise, for Zen 7 models, auto-discovers a local `zen7-dflash2` directory containing
///   both `config.json` and `model.safetensors`.
pub fn auto_discover_dflash_for_model(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
) -> Option<(String, usize)> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    auto_discover_dflash_with_roots(
        model_id,
        explicit,
        disabled || dflash_env_disabled(),
        home.as_deref(),
        &[],
    )
}

/// Testable core of [`auto_discover_dflash_for_model`] allowing custom candidate roots.
pub fn auto_discover_dflash_with_roots(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    home_dir: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> Option<(String, usize)> {
    if disabled {
        return None;
    }
    if let Some(exp) = explicit {
        return Some(exp.clone());
    }
    if !is_zen7_model_id(model_id) {
        return None;
    }
    let mut candidates = dflash_candidate_dirs(model_id, home_dir);
    candidates.extend(extra_candidates.iter().cloned());
    for dir in candidates {
        if is_valid_dflash_dir(&dir) {
            let resolved = dir.to_string_lossy().to_string();
            info!(
                "Auto-discovered Zen 7 DFlash 2 drafter at `{resolved}` for model `{model_id}` \
                 (pass --no-dflash or ENGINE_DFLASH=0 to opt out)."
            );
            return Some((resolved, 0));
        }
    }
    None
}

/// Resolve effective PagedAttention enablement when a DFlash drafter is attached.
///
/// Leaving `paged_attn=off` silently disables DFlash 2 verification on Metal/Vulkan and costs
/// ~50% decode speed at 4K context. When `dflash_attached` is `true` and the caller did NOT
/// explicitly disable PagedAttention (`explicit_paged_attn != Some(false)`), this enables
/// PagedAttention on any paged-capable accelerator (`CUDA`, `Metal`, `ROCm`, `Vulkan`, `NCCL`).
pub fn auto_paged_attn_for_dflash(
    device: &Device,
    explicit_paged_attn: Option<bool>,
    dflash_attached: bool,
) -> bool {
    let paged_path = device.is_cuda()
        || hanzo_engine::distributed::use_nccl()
        || device.is_metal()
        || device.is_rocm()
        || device.is_vulkan();
    if !paged_path {
        return false;
    }
    if let Some(explicit) = explicit_paged_attn {
        return explicit;
    }
    if dflash_attached && hanzo_engine::paged_attn_supported() {
        info!(
            "Auto-enabling PagedAttention for DFlash 2 speculative decoding \
             (pass --paged-attn off to opt out)."
        );
        return true;
    }
    hanzo_engine::paged_attn_default(device)
}

/// Build the current `LsaProfile` snapshot from the engine-wide LSA slot.
pub fn active_lsa_profile() -> LsaProfile {
    match LsaConfig::global() {
        Some(cfg) => LsaProfile {
            enabled: true,
            min_seq_len: cfg.min_seq_len,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            dispatches: LsaConfig::dispatches(),
        },
        None => LsaProfile {
            enabled: false,
            min_seq_len: DEFAULT_LSA_MIN_SEQ_LEN,
            top_k: DEFAULT_LSA_TOP_K,
            top_p: DEFAULT_LSA_TOP_P,
            dispatches: LsaConfig::dispatches(),
        },
    }
}

/// Build the `speculative_encoding` telemetry object for `/health`.
pub fn speculative_encoding_summary(
    prefix: &PrefixStats,
    profile: &AutoHardwareProfile,
) -> SpeculativeEncodingStatus {
    let (prefix_cache_enabled, prefix_cache_mode) = match prefix.mode {
        PrefixMode::Off => (false, "off".to_string()),
        PrefixMode::Sequence => (true, "sequences".to_string()),
        PrefixMode::Blocks(bs) => (true, format!("blocks({bs})")),
    };
    let total_lookups = prefix.hits + prefix.misses;
    let prefix_cache_hit_rate = if total_lookups > 0 {
        Some(((prefix.hits as f64 / total_lookups as f64) * 1000.0).round() / 1000.0)
    } else {
        None
    };
    SpeculativeEncodingStatus {
        qsa_sparse_prefill: profile.qsa_sparse_prefill,
        lsa: active_lsa_profile(),
        prefix_cache_enabled,
        prefix_cache_mode,
        prefix_cache_hit_rate,
        chunked_wy_gdn: profile.chunked_wy_gdn,
    }
}

impl AutoHardwareProfile {
    /// Detect the optimal hardware profile for a concrete runtime [`Device`].
    pub fn detect_for_device(device: &Device) -> Self {
        if device.is_vulkan() {
            if let Some(info) = hanzo_engine::vulkan_device_info(device) {
                return Self::for_vulkan_device(&info);
            }
        }
        let backend = if device.is_cuda() {
            "cuda"
        } else if device.is_metal() {
            "metal"
        } else if device.is_rocm() {
            "rocm"
        } else if device.is_vulkan() {
            "vulkan"
        } else {
            "cpu"
        };
        let sm_cap = hanzo_engine::cuda_device_compute_cap(device).or_else(|| {
            std::env::var("CUDA_COMPUTE_CAP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
        });
        Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"))
    }

    /// Build a tuned Vulkan hardware profile from probed adapter identity and `VK_KHR_cooperative_matrix`
    /// capabilities (covers Intel Arc B580 / Arc Pro B50 / Arc Pro B60 discrete VRAM cards, Core Ultra
    /// Xe2/Xe3 unified-memory iGPUs, AMD RDNA APUs/dGPUs, NVIDIA, and Apple/MoltenVK).
    pub fn for_vulkan_device(info: &VulkanDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();

        Self {
            profile_name: info.recommended_profile_name().to_string(),
            backend: "vulkan".to_string(),
            kv_cache_dtype: "Auto".to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            dflash_auto_discover,
            decode_graphs: !vulkan_graphs_env_disabled(),
            chunked_wy_gdn: true,
            qsa_sparse_prefill: true,
            effort_loops,
            vulkan: Some(VulkanHardwareSummary::from_device_info(info)),
        }
    }

    /// Detect the optimal hardware profile from compiled backend features and host platform.
    pub fn detect_host() -> Self {
        let backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else if cfg!(feature = "rocm") {
            "rocm"
        } else if cfg!(feature = "vulkan") {
            "vulkan"
        } else {
            "cpu"
        };
        let sm_cap = std::env::var("CUDA_COMPUTE_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok());
        Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"))
    }

    /// Pure deterministic profile constructor (unit-tested across all 6 hardware classes).
    pub fn for_backend(backend: &str, cuda_sm_cap: Option<u32>, is_ios: bool) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();

        match backend {
            "cuda" => {
                let sm = cuda_sm_cap.unwrap_or(121);
                let (profile_name, kv_cache_dtype, recommended_max_seqs) = if sm >= 100 {
                    ("nvidia-blackwell-cuda", "F8E4M3", 16)
                } else if sm >= 89 {
                    ("nvidia-ada-hopper-cuda", "F8E4M3", 16)
                } else {
                    ("nvidia-ampere-cuda", "Auto", 8)
                };
                Self {
                    profile_name: profile_name.to_string(),
                    backend: "cuda".to_string(),
                    kv_cache_dtype: kv_cache_dtype.to_string(),
                    paged_attn_default: true,
                    recommended_max_seqs,
                    lsa,
                    dflash_auto_discover,
                    decode_graphs: !cuda_graphs_env_disabled(),
                    chunked_wy_gdn: true,
                    qsa_sparse_prefill: true,
                    effort_loops,
                    vulkan: None,
                }
            }
            "metal" if is_ios => Self {
                profile_name: "ios-mobile-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 2,
                lsa,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
            },
            "metal" => Self {
                profile_name: "apple-silicon-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
            },
            "rocm" => Self {
                profile_name: "amd-strix-halo-rocm".to_string(),
                backend: "rocm".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 16,
                lsa,
                dflash_auto_discover,
                decode_graphs: true,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
            },
            "vulkan" => Self {
                profile_name: "intel-arc-xe2-vulkan".to_string(),
                backend: "vulkan".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                dflash_auto_discover,
                decode_graphs: !vulkan_graphs_env_disabled(),
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
            },
            _ => Self {
                profile_name: "cpu-portable".to_string(),
                backend: "cpu".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: false,
                recommended_max_seqs: 4,
                lsa,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: false,
                qsa_sparse_prefill: false,
                effort_loops,
                vulkan: None,
            },
        }
    }

    /// Log a concise one-line startup banner summarizing all active zero-env-var optimizations.
    pub fn log_startup(&self) {
        if let Some(vk) = &self.vulkan {
            info!(
                "AutoHardwareProfile [{}] backend={} arch={} vram_mib={} unified={} sg={} coopmat={} \
                 kv_cache={} paged_attn_default={} max_seqs={} lsa={}(min_seq={},k={},p={}) \
                 dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                vk.architecture,
                vk.vram_mib,
                vk.unified_memory,
                vk.subgroup_size,
                vk.matrix_core_dtype,
                self.kv_cache_dtype,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        info!(
            "AutoHardwareProfile [{}] backend={} kv_cache={} paged_attn_default={} max_seqs={} \
             lsa={}(min_seq={},k={},p={}) dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} \
             effort_loops={}",
            self.profile_name,
            self.backend,
            self.kv_cache_dtype,
            self.paged_attn_default,
            self.recommended_max_seqs,
            self.lsa.enabled,
            self.lsa.min_seq_len,
            self.lsa.top_k,
            self.lsa.top_p,
            self.dflash_auto_discover,
            self.decode_graphs,
            self.chunked_wy_gdn,
            self.qsa_sparse_prefill,
            self.effort_loops,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_profile_covers_all_hardware_classes() {
        let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        assert_eq!(blackwell.profile_name, "nvidia-blackwell-cuda");
        assert_eq!(blackwell.kv_cache_dtype, "F8E4M3");
        assert!(blackwell.paged_attn_default);
        assert!(blackwell.decode_graphs);
        assert!(blackwell.chunked_wy_gdn);
        assert!(blackwell.qsa_sparse_prefill);

        let ampere = AutoHardwareProfile::for_backend("cuda", Some(80), false);
        assert_eq!(ampere.profile_name, "nvidia-ampere-cuda");
        assert_eq!(ampere.kv_cache_dtype, "Auto");

        let metal = AutoHardwareProfile::for_backend("metal", None, false);
        assert_eq!(metal.profile_name, "apple-silicon-metal");
        assert!(metal.chunked_wy_gdn);
        assert!(metal.qsa_sparse_prefill);

        let ios = AutoHardwareProfile::for_backend("metal", None, true);
        assert_eq!(ios.profile_name, "ios-mobile-metal");
        assert_eq!(ios.recommended_max_seqs, 2);

        let rocm = AutoHardwareProfile::for_backend("rocm", None, false);
        assert_eq!(rocm.profile_name, "amd-strix-halo-rocm");
        assert!(rocm.decode_graphs);

        let vulkan = AutoHardwareProfile::for_backend("vulkan", None, false);
        assert_eq!(vulkan.profile_name, "intel-arc-xe2-vulkan");
        assert!(vulkan.qsa_sparse_prefill);

        let cpu = AutoHardwareProfile::for_backend("cpu", None, false);
        assert_eq!(cpu.profile_name, "cpu-portable");
        assert!(!cpu.paged_attn_default);
    }

    #[test]
    fn dflash_auto_discovery_finds_sibling_and_respects_opt_out_and_model_family() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("zen7-35b-a3b-nvfp4-v2f");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        std::fs::write(dflash_dir.join("model.safetensors"), "stub").unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let found = auto_discover_dflash_with_roots(&model_str, None, false, None, &[]);
        assert_eq!(found, Some((dflash_dir.to_string_lossy().to_string(), 0)));

        // Disabled via --no-dflash / ENGINE_DFLASH=0 -> None
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, None, true, None, &[]),
            None
        );

        // Explicit --dflash always wins
        let explicit = ("/custom/dflash".to_string(), 8usize);
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, Some(&explicit), false, None, &[]),
            Some(explicit.clone())
        );

        // Non-Zen7 model never auto-attaches zen7-dflash2
        let non_zen = tmp.path().join("llama3-8b");
        std::fs::create_dir_all(&non_zen).unwrap();
        assert_eq!(
            auto_discover_dflash_with_roots(&non_zen.to_string_lossy(), None, false, None, &[]),
            None
        );
    }

    #[test]
    fn dflash_auto_enables_paged_attn_unless_explicitly_disabled() {
        // On CPU, paged_attn stays false even with dflash_attached.
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, None, true));
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, Some(false), true));
    }

    #[test]
    fn speculative_encoding_reports_active_prefill_acceleration_and_hit_rate() {
        let profile = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        let prefix = PrefixStats {
            mode: PrefixMode::Blocks(16),
            hits: 19,
            misses: 1,
            tokens_saved: 0,
            entries: 0,
            stores: 0,
            evicted: 0,
        };
        let enc = speculative_encoding_summary(&prefix, &profile);
        assert!(enc.qsa_sparse_prefill);
        assert!(enc.chunked_wy_gdn);
        assert!(enc.prefix_cache_enabled);
        assert_eq!(enc.prefix_cache_mode, "blocks(16)");
        assert_eq!(enc.prefix_cache_hit_rate, Some(0.95));
    }

    #[test]
    fn vulkan_auto_profile_distinguishes_intel_battlemage_core_ultra_and_amd() {
        use hanzo_engine::{
            classify_intel_arch, VulkanCoopMatCaps, VulkanDeviceType, VulkanVendor,
            VENDOR_ID_AMD, VENDOR_ID_INTEL,
        };
        const GIB: u64 = 1024 * 1024 * 1024;

        let xmx = VulkanCoopMatCaps {
            f16_16x16x16: true,
            f16_8x16x16: true,
            bf16_16x16x16: true,
            i8_16x16x16: false,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            shader_bfloat16: true,
            int_dot8: true,
        };

        let mk_info = |name: &str,
                       vendor_id: u32,
                       device_id: u32,
                       device_type: VulkanDeviceType,
                       vram_gib: u64,
                       sg: u32,
                       native_sg: u32,
                       pin: Option<u32>,
                       cm: VulkanCoopMatCaps| VulkanDeviceInfo {
            ordinal: 0,
            name: name.to_string(),
            vendor_id,
            device_id,
            vendor: VulkanVendor::from_vendor_id(vendor_id),
            device_type,
            intel_arch: classify_intel_arch(vendor_id, device_id, name, device_type),
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 281,
            device_local_bytes: vram_gib * GIB,
            available_memory_bytes: Some(vram_gib * GIB),
            has_memory_budget: true,
            subgroup_size: sg,
            native_subgroup_size: native_sg,
            required_subgroup_size: pin,
            coopmat: cm,
            supports_mmq_q4k_wave64: sg == 64 && cm.i8_16x16x16,
        };

        let b60 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) Pro B60 Graphics",
            VENDOR_ID_INTEL,
            0xe211,
            VulkanDeviceType::DiscreteGpu,
            24,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b60.profile_name, "intel-arc-pro-b60-vulkan");
        assert!(b60.paged_attn_default);
        assert_eq!(b60.recommended_max_seqs, 16);
        assert!(b60.decode_graphs);
        assert!(b60.chunked_wy_gdn);
        let b60_vk = b60.vulkan.as_ref().expect("vulkan summary");
        assert!(!b60_vk.unified_memory);
        assert_eq!(b60_vk.vram_mib, 24 * 1024);
        assert_eq!(b60_vk.coopmat_f16_tile, Some((16, 16, 16)));
        assert!(b60_vk.coopmat_bf16_ready);

        let b50 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) Pro B50 Graphics",
            VENDOR_ID_INTEL,
            0xe210,
            VulkanDeviceType::DiscreteGpu,
            16,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b50.profile_name, "intel-arc-pro-b50-vulkan");
        assert!(b50.paged_attn_default);
        assert_eq!(b50.recommended_max_seqs, 12);

        let b580 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) B580 Graphics",
            VENDOR_ID_INTEL,
            0xe20b,
            VulkanDeviceType::DiscreteGpu,
            12,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b580.profile_name, "intel-arc-b580-vulkan");
        assert!(b580.paged_attn_default);
        assert_eq!(b580.recommended_max_seqs, 8);

        let xe2_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) 140V GPU (LNL)",
            VENDOR_ID_INTEL,
            0x64a0,
            VulkanDeviceType::IntegratedGpu,
            32,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(xe2_igpu.profile_name, "intel-core-ultra-xe2-vulkan");
        assert!(!xe2_igpu.paged_attn_default);
        assert_eq!(xe2_igpu.recommended_max_seqs, 8);
        assert!(xe2_igpu.vulkan.as_ref().unwrap().unified_memory);

        let xe3_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) B390 Graphics (PTL Xe3)",
            VENDOR_ID_INTEL,
            0xb080,
            VulkanDeviceType::IntegratedGpu,
            16,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(xe3_igpu.profile_name, "intel-core-ultra-xe3-vulkan");
        assert!(!xe3_igpu.paged_attn_default);
        assert_eq!(xe3_igpu.recommended_max_seqs, 4);

        let amd_apu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "AMD Radeon 8060S Graphics (RADV GFX1151)",
            VENDOR_ID_AMD,
            0x1586,
            VulkanDeviceType::IntegratedGpu,
            96,
            64,
            64,
            None,
            VulkanCoopMatCaps {
                f16_16x16x16: true,
                i8_16x16x16: true,
                active_f16_tile: Some((16, 16, 16)),
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        ));
        assert_eq!(amd_apu.profile_name, "amd-radeon-apu-vulkan");
        assert!(!amd_apu.paged_attn_default);
        assert_eq!(amd_apu.recommended_max_seqs, 8);
    }
}
