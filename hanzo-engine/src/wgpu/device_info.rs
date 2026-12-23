//! `wgpu` (DirectX 12 / Xbox Series X|S Dev Mode / Vulkan / Metal / WebGPU) adapter
//! classification, memory-tier auto-tuning, and startup banner formatting.
//!
//! Mirrors [`crate::vulkan::device_info::VulkanDeviceInfo`] and
//! [`crate::rocm::device_info::RocmDeviceInfo`] with zero-env-var auto-tuning across:
//! - Xbox Series S / low-VRAM Dev Mode (`<= 8 GiB` unified/budget -> Zen Nano tier, eager attention)
//! - Xbox Series X / AMD BC-250 Oberon / 13.5–16 GiB unified (`<= 16 GiB` -> Zen 7 Mini tier)
//! - Desktop & Handheld DX12/Vulkan/Metal `wgpu` GPUs (`>= 24 GiB`, or `>= 20 GiB` runtime unified
//!   budget -> Full tier: ROG Ally X, Strix Halo, Apple Silicon, discrete NVIDIA/AMD/Intel GPUs)

use hanzo_ml::Device;
use hanzo_quant::log::once_log_info;
use serde::{Deserialize, Serialize};

/// GiB in bytes.
const GIB: u64 = 1024 * 1024 * 1024;
/// MiB in bytes.
const MIB: u64 = 1024 * 1024;

/// Low-VRAM / Xbox Series S Dev Mode ceiling (`<= 8 GiB`).
pub const WGPU_NANO_TIER_MAX_BYTES: u64 = 8 * GIB;
/// Mid-VRAM / Xbox Series X & AMD BC-250 Oberon ceiling (`<= 16 GiB`).
pub const WGPU_MINI_TIER_MAX_BYTES: u64 = 16 * GIB;
/// Full-tier threshold (`>= 20 GiB`, covering both raw `>= 24 GiB` desktop/handheld GPUs and
/// `MemoryUsage::query`'s 85% unified-memory budget of a 24 GiB ROG Ally X at ~20.4 GiB).
pub const WGPU_FULL_TIER_MIN_BYTES: u64 = 20 * GIB;

/// Hardware memory/concurrency tier for `wgpu` adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WgpuMemoryTier {
    /// `<= 8 GiB` unified/budget (Xbox Series S / Dev Mode / low-VRAM): conservative KV/seqs tier
    /// matching Zen Nano with eager attention to save VRAM.
    ZenNano,
    /// `> 8 GiB` and `<= 16 GiB` (Xbox Series X / AMD BC-250 Oberon / 13.5–16 GiB unified /
    /// mid-VRAM discrete): Zen 7 Mini tier with bounded KV budget.
    Zen7Mini,
    /// `>= 24 GiB` (or `>= 20 GiB` unified runtime budget) desktop/handheld DX12/Vulkan/Metal
    /// `wgpu` GPUs (ROG Ally X, Strix Halo, Apple Silicon, discrete RTX/Radeon/Arc): full tier.
    Full,
}

impl WgpuMemoryTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZenNano => "zen-nano",
            Self::Zen7Mini => "zen7-mini",
            Self::Full => "full",
        }
    }
}

/// Normalize a `wgpu` backend name (`"Dx12"`, `"Vulkan"`, `"Metal"`, `"BrowserWebGpu"`, `"Gl"`,
/// etc.) into a canonical lowercase slug.
pub fn normalize_wgpu_backend(backend_name: &str) -> &'static str {
    match backend_name.trim().to_ascii_lowercase().as_str() {
        "dx12" | "d3d12" | "directx12" | "direct3d12" => "dx12",
        "vulkan" | "vk" => "vulkan",
        "metal" | "mtl" => "metal",
        "browserwebgpu" | "webgpu" | "wasm" => "webgpu",
        "gl" | "opengl" | "gles" => "gl",
        _ => "wgpu",
    }
}

fn is_xbox_series_s_name(lower: &str) -> bool {
    lower.contains("xbox series s") || lower.contains("lockhart")
}

fn is_xbox_series_x_name(lower: &str) -> bool {
    lower.contains("xbox series x")
        || lower.contains("anaconda")
        || (lower.contains("scarlett") && !lower.contains("lockhart"))
}

fn is_amd_bc250_oberon_name(lower: &str) -> bool {
    lower.contains("bc-250")
        || lower.contains("bc250")
        || lower.contains("oberon")
        || lower.contains("cyan_skillfish")
        || lower.contains("cyan skillfish")
        || lower.contains("gfx1013")
}

fn is_amd_strix_halo_name(lower: &str) -> bool {
    lower.contains("strix halo")
        || lower.contains("8060s")
        || lower.contains("8050s")
        || lower.contains("gfx1151")
}

fn is_rog_ally_x_name(lower: &str) -> bool {
    lower.contains("rog ally") || lower.contains("ally x") || lower.contains("z1 extreme")
}

fn is_amd_handheld_apu_name(lower: &str) -> bool {
    is_rog_ally_x_name(lower)
        || lower.contains("z2 extreme")
        || lower.contains("780m")
        || lower.contains("880m")
        || lower.contains("890m")
        || lower.contains("phoenix")
        || lower.contains("hawk point")
        || lower.contains("strix point")
        || lower.contains("gfx1150")
}

/// Runtime identity, backend metadata, and auto-tuned capability classification for a `wgpu`
/// adapter (`Device::Wgpu`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgpuDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    /// Normalized graphics API beneath `wgpu` (`"dx12"`, `"vulkan"`, `"metal"`, `"webgpu"`, `"gl"`, `"wgpu"`).
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub unified_memory: bool,
    pub shader_f16: bool,
    /// Total VRAM or unified memory budget in bytes (`0` if unavailable).
    pub total_mem_bytes: u64,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u32,
    pub tier: WgpuMemoryTier,
}

/// Pure, platform-independent `wgpu` hardware classifier testable on macOS/Linux/Windows without
/// attaching a physical DX12/Xbox/Vulkan GPU.
pub fn classify_wgpu_device(
    adapter_name: &str,
    backend_name: &str,
    total_mem_bytes: usize,
    is_unified: bool,
    supports_f16: bool,
) -> WgpuDeviceInfo {
    let backend = normalize_wgpu_backend(backend_name).to_string();
    let lower = adapter_name.to_ascii_lowercase();
    let mem_bytes = u64::try_from(total_mem_bytes).unwrap_or(u64::MAX);

    // Console APUs (Xbox Series X|S, AMD BC-250 / Oberon) are always unified memory even if a
    // driver/wrapper reports DeviceType::Other or DiscreteGpu.
    let is_series_s = is_xbox_series_s_name(&lower)
        || (lower.contains("xbox") && mem_bytes > 0 && mem_bytes <= WGPU_NANO_TIER_MAX_BYTES);
    let is_series_x = !is_series_s
        && (is_xbox_series_x_name(&lower)
            || (lower.contains("xbox") && mem_bytes <= WGPU_MINI_TIER_MAX_BYTES));
    let is_bc250 = is_amd_bc250_oberon_name(&lower);
    let effective_unified = is_unified || is_series_s || is_series_x || is_bc250;

    let tier = if is_series_s {
        // Xbox Series S / Lockhart (10 GiB physical, ~5-8 GiB Dev Mode app budget) -> Zen Nano tier.
        WgpuMemoryTier::ZenNano
    } else if is_series_x || is_bc250 {
        // Xbox Series X (16 GiB physical, ~13.5 GiB Dev Mode) & AMD BC-250 Oberon (16 GiB unified)
        // -> Zen 7 Mini tier unless explicitly constrained <= 8 GiB.
        if mem_bytes > 0 && mem_bytes <= WGPU_NANO_TIER_MAX_BYTES {
            WgpuMemoryTier::ZenNano
        } else {
            WgpuMemoryTier::Zen7Mini
        }
    } else if mem_bytes == 0 {
        // Unknown memory query: default to bounded Zen 7 Mini tier so desktop GPUs are never
        // misclassified as low-VRAM Xbox Series S while staying safe against OOM.
        WgpuMemoryTier::Zen7Mini
    } else if mem_bytes <= WGPU_NANO_TIER_MAX_BYTES {
        WgpuMemoryTier::ZenNano
    } else if mem_bytes >= WGPU_FULL_TIER_MIN_BYTES {
        WgpuMemoryTier::Full
    } else {
        // (8 GiB, 20 GiB) — covers 12–16 GiB discrete/unified adapters cleanly.
        WgpuMemoryTier::Zen7Mini
    };

    let device_type = if effective_unified {
        "IntegratedGpu"
    } else {
        "DiscreteGpu"
    };

    WgpuDeviceInfo {
        ordinal: 0,
        name: adapter_name.to_string(),
        backend,
        device_type: device_type.to_string(),
        vendor_id: 0,
        device_id: 0,
        driver: String::new(),
        unified_memory: effective_unified,
        shader_f16: supports_f16,
        total_mem_bytes: mem_bytes,
        max_buffer_size: 0,
        max_storage_buffer_binding_size: 0,
        tier,
    }
}

impl WgpuDeviceInfo {
    pub const fn is_unified_memory(&self) -> bool {
        self.unified_memory
    }

    pub const fn vram_mib(&self) -> u64 {
        self.total_mem_bytes / MIB
    }

    pub fn is_xbox_series_s(&self) -> bool {
        let lower = self.name.to_ascii_lowercase();
        is_xbox_series_s_name(&lower)
            || (lower.contains("xbox")
                && self.total_mem_bytes > 0
                && self.total_mem_bytes <= WGPU_NANO_TIER_MAX_BYTES)
    }

    pub fn is_xbox_series_x(&self) -> bool {
        let lower = self.name.to_ascii_lowercase();
        !self.is_xbox_series_s()
            && (is_xbox_series_x_name(&lower)
                || (lower.contains("xbox") && self.total_mem_bytes <= WGPU_MINI_TIER_MAX_BYTES))
    }

    pub fn is_amd_bc250_oberon(&self) -> bool {
        is_amd_bc250_oberon_name(&self.name.to_ascii_lowercase())
    }

    pub fn is_amd_strix_halo(&self) -> bool {
        is_amd_strix_halo_name(&self.name.to_ascii_lowercase())
    }

    pub fn is_rog_ally_x(&self) -> bool {
        is_rog_ally_x_name(&self.name.to_ascii_lowercase())
    }

    /// Compute precision label surfaced in `AutoHardwareProfile` / `/health`.
    pub const fn compute_dtype(&self) -> &'static str {
        if self.shader_f16 {
            "F16"
        } else {
            "F32"
        }
    }

    /// Recommended hardware profile slug for `AutoHardwareProfile` and `/health`.
    pub fn recommended_profile_name(&self) -> String {
        let lower = self.name.to_ascii_lowercase();
        let b = self.backend.as_str();
        if self.is_xbox_series_s() {
            return format!("xbox-series-s-wgpu-{b}");
        }
        if self.is_xbox_series_x() {
            return format!("xbox-series-x-wgpu-{b}");
        }
        if self.is_amd_bc250_oberon() {
            return format!("amd-bc250-oberon-wgpu-{b}");
        }
        if self.is_amd_strix_halo() {
            return format!("amd-strix-halo-wgpu-{b}");
        }
        if self.is_rog_ally_x() {
            return format!("amd-rog-ally-x-wgpu-{b}");
        }
        if lower.contains("apple") || (b == "metal" && self.unified_memory) {
            return format!("apple-silicon-wgpu-{b}");
        }
        if self.unified_memory {
            if is_amd_handheld_apu_name(&lower) {
                return format!("amd-handheld-apu-wgpu-{b}");
            }
            return match self.tier {
                WgpuMemoryTier::ZenNano => format!("wgpu-low-vram-{b}"),
                WgpuMemoryTier::Zen7Mini => format!("wgpu-unified-16g-{b}"),
                WgpuMemoryTier::Full => {
                    if lower.contains("amd") || lower.contains("radeon") {
                        format!("amd-radeon-apu-wgpu-{b}")
                    } else if lower.contains("intel") || lower.contains("arc") {
                        format!("intel-igpu-wgpu-{b}")
                    } else {
                        format!("wgpu-unified-{b}")
                    }
                }
            };
        }
        // Discrete desktop wgpu GPU
        if lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("rtx")
            || lower.contains("gtx")
            || lower.contains("quadro")
        {
            format!("nvidia-desktop-wgpu-{b}")
        } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("radv") {
            format!("amd-desktop-wgpu-{b}")
        } else if lower.contains("intel") || lower.contains("arc") {
            format!("intel-desktop-wgpu-{b}")
        } else {
            format!("wgpu-discrete-{b}")
        }
    }

    /// Recommended KV cache dtype label for this `wgpu` tier:
    /// - `ZenNano` (`<= 8 GiB`, Xbox Series S / Dev Mode): `"Q4"` (conservative 4-bit KV to save VRAM)
    /// - `Zen7Mini` (`<= 16 GiB`, Xbox Series X / AMD BC-250 Oberon): `"Int8"` (compact bounded KV)
    /// - `Full` (`>= 24 GiB` desktop / handheld): `"Auto"` (full precision until long-context promotion)
    pub const fn recommended_kv_cache_dtype(&self) -> &'static str {
        match self.tier {
            WgpuMemoryTier::ZenNano => "Q4",
            WgpuMemoryTier::Zen7Mini => "Int8",
            WgpuMemoryTier::Full => "Auto",
        }
    }

    /// Recommended concurrent sequence cap tuned to memory tier, unified vs discrete memory,
    /// and `SHADER_F16` support (F32-only fallback halves activation headroom).
    pub const fn recommended_max_seqs(&self) -> usize {
        match self.tier {
            WgpuMemoryTier::ZenNano => 2,
            WgpuMemoryTier::Zen7Mini => 4,
            WgpuMemoryTier::Full => {
                if !self.unified_memory {
                    if self.shader_f16 {
                        16
                    } else {
                        8
                    }
                } else if self.total_mem_bytes >= 64 * GIB {
                    if self.shader_f16 {
                        12
                    } else {
                        6
                    }
                } else if self.shader_f16 {
                    8
                } else {
                    4
                }
            }
        }
    }

    /// Never force CUDA/ROCm/Metal-only PagedAttention kernels on `wgpu`; keeps eager attention
    /// to save VRAM on low-memory consoles and avoid unsupported paged-attn kernels.
    pub const fn paged_attn_default(&self) -> bool {
        false
    }

    /// Never force CUDA/ROCm/Vulkan-only decode graphs on `wgpu`.
    pub const fn decode_graphs_default(&self) -> bool {
        false
    }

    /// Keep eager prefill on `ZenNano` (`<= 8 GiB` Xbox Series S / Dev Mode) to minimize scratch
    /// VRAM; enable QSA sparse prefill on `Zen7Mini` and `Full` tiers.
    pub const fn qsa_sparse_prefill_default(&self) -> bool {
        !matches!(self.tier, WgpuMemoryTier::ZenNano)
    }

    /// Disable automatic DFlash 2 drafter discovery on `ZenNano` (`<= 8 GiB` consoles) where a
    /// drafter checkpoint would exhaust the VRAM budget.
    pub const fn dflash_auto_discover_default(&self) -> bool {
        !matches!(self.tier, WgpuMemoryTier::ZenNano)
    }

    /// Recommended prefill token chunk size for DX12 / Vulkan TDR watchdog liveness.
    pub fn recommended_prefill_chunk(&self) -> usize {
        match self.tier {
            WgpuMemoryTier::ZenNano => 1024,
            WgpuMemoryTier::Zen7Mini => {
                if self.is_xbox_series_x() || self.is_amd_bc250_oberon() {
                    1024
                } else {
                    2048
                }
            }
            WgpuMemoryTier::Full => {
                if self.unified_memory && self.total_mem_bytes <= 24 * GIB {
                    2048
                } else {
                    4096
                }
            }
        }
    }

    /// Format a clear, single-line startup identity banner mirroring `VulkanDeviceInfo::format_banner`.
    pub fn format_banner(&self) -> String {
        let mem_kind = if self.unified_memory {
            "unified"
        } else {
            "discrete"
        };
        let vram_gib = self.total_mem_bytes / GIB;
        let vram_rem_mib = (self.total_mem_bytes % GIB) / MIB;
        let mem_str = if self.total_mem_bytes == 0 {
            "unknown".to_string()
        } else if vram_rem_mib == 0 {
            format!("{vram_gib} GiB")
        } else {
            let tenths = (self.vram_mib() * 10 + 512) / 1024;
            format!("{}.{} GiB", tenths / 10, tenths % 10)
        };
        format!(
            "Wgpu device selected: wgpu:{} \"{}\" (backend={}, tier={}, type={}, mem={}, shader_f16={}, prefill_chunk={})",
            self.ordinal,
            self.name,
            self.backend,
            self.tier.as_str(),
            mem_kind,
            mem_str,
            self.shader_f16,
            self.recommended_prefill_chunk(),
        )
    }
}

/// Query runtime identity & auto-tuned capabilities for a concrete [`Device::Wgpu`] handle.
#[cfg(feature = "wgpu")]
pub fn wgpu_device_info(device: &Device) -> Option<WgpuDeviceInfo> {
    let Device::Wgpu(wgpu_dev) = device else {
        return None;
    };
    let hanzo_ml::DeviceLocation::Wgpu { gpu_id } = device.location() else {
        return None;
    };
    let adapter = wgpu_dev.adapter_info();
    let mem = crate::utils::memory_usage::MemoryUsage.query(device).ok();
    let total_mem_bytes = mem.map(|m| m.total()).unwrap_or(0);
    let is_unified = mem
        .map(|m| m.is_unified())
        .unwrap_or_else(|| wgpu_dev.is_integrated());

    let mut info = classify_wgpu_device(
        &adapter.name,
        &adapter.backend,
        total_mem_bytes,
        is_unified,
        wgpu_dev.supports_shader_f16(),
    );
    info.ordinal = gpu_id;
    info.device_type = adapter.device_type.clone();
    info.vendor_id = adapter.vendor;
    info.device_id = adapter.device;
    info.driver = adapter.driver.clone();
    info.max_buffer_size = wgpu_dev.max_buffer_size();
    info.max_storage_buffer_binding_size = wgpu_dev.max_storage_buffer_binding_size();
    Some(info)
}

/// Non-wgpu build stub: always returns `None`.
#[cfg(not(feature = "wgpu"))]
pub fn wgpu_device_info(_device: &Device) -> Option<WgpuDeviceInfo> {
    None
}

/// Log a single-line startup banner for the active `wgpu` adapter once at startup
/// (mirrors `log_selected_vulkan_device` and `log_selected_rocm_device`).
pub fn log_selected_wgpu_device(device: &Device) {
    let Some(info) = wgpu_device_info(device) else {
        return;
    };
    once_log_info(info.format_banner());
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_USIZE: usize = 1024 * 1024 * 1024;

    #[test]
    fn wgpu_classifies_xbox_series_s_dx12_low_vram_nano_tier() {
        let series_s = classify_wgpu_device(
            "AMD Radeon Graphics (Xbox Series S)",
            "Dx12",
            8 * GIB_USIZE,
            true,
            true,
        );
        assert!(series_s.is_xbox_series_s());
        assert!(!series_s.is_xbox_series_x());
        assert!(series_s.is_unified_memory());
        assert_eq!(series_s.backend, "dx12");
        assert_eq!(series_s.tier, WgpuMemoryTier::ZenNano);
        assert_eq!(series_s.recommended_profile_name(), "xbox-series-s-wgpu-dx12");
        assert_eq!(series_s.recommended_kv_cache_dtype(), "Q4");
        assert_eq!(series_s.recommended_max_seqs(), 2);
        assert_eq!(series_s.recommended_prefill_chunk(), 1024);
        assert!(!series_s.paged_attn_default());
        assert!(!series_s.decode_graphs_default());
        assert!(!series_s.qsa_sparse_prefill_default());
        assert!(!series_s.dflash_auto_discover_default());
        assert_eq!(series_s.compute_dtype(), "F16");

        // Lockhart Dev Mode reporting 5 GiB app memory cap or 10 GiB raw physical RAM
        // still classifies as ZenNano.
        let lockhart =
            classify_wgpu_device("Microsoft Lockhart GPU", "D3D12", 5 * GIB_USIZE, true, true);
        assert!(lockhart.is_xbox_series_s());
        assert_eq!(lockhart.tier, WgpuMemoryTier::ZenNano);
        assert_eq!(lockhart.recommended_max_seqs(), 2);

        let generic_low_vram = classify_wgpu_device(
            "AMD Radeon Graphics",
            "Dx12",
            6 * GIB_USIZE,
            true,
            true,
        );
        assert_eq!(generic_low_vram.tier, WgpuMemoryTier::ZenNano);
        assert_eq!(generic_low_vram.recommended_profile_name(), "wgpu-low-vram-dx12");
        assert_eq!(generic_low_vram.recommended_kv_cache_dtype(), "Q4");
        assert!(!generic_low_vram.paged_attn_default());
    }

    #[test]
    fn wgpu_classifies_xbox_series_x_dx12_mini_tier() {
        for mem_bytes in [13_500_000_000usize, 14 * GIB_USIZE, 16 * GIB_USIZE] {
            let series_x = classify_wgpu_device(
                "AMD Radeon Graphics (Xbox Series X)",
                "Dx12",
                mem_bytes,
                true,
                true,
            );
            assert!(series_x.is_xbox_series_x());
            assert!(!series_x.is_xbox_series_s());
            assert!(series_x.is_unified_memory());
            assert_eq!(series_x.backend, "dx12");
            assert_eq!(series_x.tier, WgpuMemoryTier::Zen7Mini);
            assert_eq!(
                series_x.recommended_profile_name(),
                "xbox-series-x-wgpu-dx12"
            );
            assert_eq!(series_x.recommended_kv_cache_dtype(), "Int8");
            assert_eq!(series_x.recommended_max_seqs(), 4);
            assert_eq!(series_x.recommended_prefill_chunk(), 1024);
            assert!(!series_x.paged_attn_default());
            assert!(!series_x.decode_graphs_default());
            assert!(series_x.qsa_sparse_prefill_default());
            assert!(series_x.dflash_auto_discover_default());
        }
    }

    #[test]
    fn wgpu_classifies_amd_bc250_oberon_vulkan_mini_tier() {
        for name in [
            "AMD BC-250 (Oberon)",
            "AMD Radeon Graphics (RADV CYAN_SKILLFISH2)",
            "AMD Oberon GFX1013",
        ] {
            let bc250 = classify_wgpu_device(name, "Vulkan", 16 * GIB_USIZE, true, true);
            assert!(bc250.is_amd_bc250_oberon(), "name={name}");
            assert!(bc250.is_unified_memory(), "name={name}");
            assert_eq!(bc250.backend, "vulkan");
            assert_eq!(bc250.tier, WgpuMemoryTier::Zen7Mini);
            assert_eq!(
                bc250.recommended_profile_name(),
                "amd-bc250-oberon-wgpu-vulkan"
            );
            assert_eq!(bc250.recommended_kv_cache_dtype(), "Int8");
            assert_eq!(bc250.recommended_max_seqs(), 4);
            assert_eq!(bc250.recommended_prefill_chunk(), 1024);
            assert!(!bc250.paged_attn_default());
            assert!(!bc250.decode_graphs_default());
            assert!(bc250.qsa_sparse_prefill_default());
        }
    }

    #[test]
    fn wgpu_classifies_rog_ally_x_and_strix_halo_full_tier() {
        // ROG Ally X (24 GiB unified, DX12)
        let ally_x = classify_wgpu_device(
            "AMD Radeon 780M Graphics (ROG Ally X)",
            "Dx12",
            24 * GIB_USIZE,
            true,
            true,
        );
        assert!(ally_x.is_rog_ally_x());
        assert!(ally_x.is_unified_memory());
        assert_eq!(ally_x.tier, WgpuMemoryTier::Full);
        assert_eq!(ally_x.recommended_profile_name(), "amd-rog-ally-x-wgpu-dx12");
        assert_eq!(ally_x.recommended_kv_cache_dtype(), "Auto");
        assert_eq!(ally_x.recommended_max_seqs(), 8);
        assert_eq!(ally_x.recommended_prefill_chunk(), 2048);
        assert!(!ally_x.paged_attn_default());
        assert!(!ally_x.decode_graphs_default());

        // Runtime 85% budget of 24 GiB unified (~20.4 GiB) still lands in Full tier.
        let ally_x_runtime_budget = classify_wgpu_device(
            "AMD Radeon 780M Graphics (ROG Ally X)",
            "Vulkan",
            (24 * GIB_USIZE * 85) / 100,
            true,
            true,
        );
        assert_eq!(ally_x_runtime_budget.tier, WgpuMemoryTier::Full);
        assert_eq!(ally_x_runtime_budget.recommended_max_seqs(), 8);

        // Strix Halo (96 GiB / 128 GiB unified, Vulkan)
        let strix_halo = classify_wgpu_device(
            "AMD Radeon 8060S Graphics (RADV GFX1151)",
            "Vulkan",
            96 * GIB_USIZE,
            true,
            true,
        );
        assert!(strix_halo.is_amd_strix_halo());
        assert!(strix_halo.is_unified_memory());
        assert_eq!(strix_halo.tier, WgpuMemoryTier::Full);
        assert_eq!(
            strix_halo.recommended_profile_name(),
            "amd-strix-halo-wgpu-vulkan"
        );
        assert_eq!(strix_halo.recommended_kv_cache_dtype(), "Auto");
        assert_eq!(strix_halo.recommended_max_seqs(), 12);
        assert_eq!(strix_halo.recommended_prefill_chunk(), 4096);
        assert!(!strix_halo.paged_attn_default());
        assert!(!strix_halo.decode_graphs_default());
    }

    #[test]
    fn wgpu_classifies_discrete_desktop_dx12_vulkan_and_metal_adapters() {
        let rtx4090_dx12 = classify_wgpu_device(
            "NVIDIA GeForce RTX 4090",
            "Dx12",
            24 * GIB_USIZE,
            false,
            true,
        );
        assert!(!rtx4090_dx12.is_unified_memory());
        assert_eq!(rtx4090_dx12.backend, "dx12");
        assert_eq!(rtx4090_dx12.tier, WgpuMemoryTier::Full);
        assert_eq!(
            rtx4090_dx12.recommended_profile_name(),
            "nvidia-desktop-wgpu-dx12"
        );
        assert_eq!(rtx4090_dx12.recommended_kv_cache_dtype(), "Auto");
        assert_eq!(rtx4090_dx12.recommended_max_seqs(), 16);
        assert_eq!(rtx4090_dx12.recommended_prefill_chunk(), 4096);
        assert!(!rtx4090_dx12.paged_attn_default());
        assert!(!rtx4090_dx12.decode_graphs_default());

        let rx7900xtx_vk = classify_wgpu_device(
            "AMD Radeon RX 7900 XTX",
            "Vulkan",
            24 * GIB_USIZE,
            false,
            true,
        );
        assert_eq!(rx7900xtx_vk.tier, WgpuMemoryTier::Full);
        assert_eq!(
            rx7900xtx_vk.recommended_profile_name(),
            "amd-desktop-wgpu-vulkan"
        );
        assert_eq!(rx7900xtx_vk.recommended_max_seqs(), 16);

        let arc_b60_dx12 = classify_wgpu_device(
            "Intel(R) Arc(TM) Pro B60 Graphics",
            "Dx12",
            24 * GIB_USIZE,
            false,
            true,
        );
        assert_eq!(arc_b60_dx12.tier, WgpuMemoryTier::Full);
        assert_eq!(
            arc_b60_dx12.recommended_profile_name(),
            "intel-desktop-wgpu-dx12"
        );
        assert_eq!(arc_b60_dx12.recommended_max_seqs(), 16);

        // No SHADER_F16 support -> F32 compute dtype and conservative concurrency clamp.
        let rtx_no_f16 = classify_wgpu_device(
            "NVIDIA GeForce RTX 4090",
            "Vulkan",
            24 * GIB_USIZE,
            false,
            false,
        );
        assert_eq!(rtx_no_f16.compute_dtype(), "F32");
        assert_eq!(rtx_no_f16.recommended_max_seqs(), 8);

        // Apple Silicon via wgpu Metal (36 GiB unified).
        let apple_metal =
            classify_wgpu_device("Apple M4 Max", "Metal", 36 * GIB_USIZE, true, true);
        assert!(apple_metal.is_unified_memory());
        assert_eq!(apple_metal.tier, WgpuMemoryTier::Full);
        assert_eq!(
            apple_metal.recommended_profile_name(),
            "apple-silicon-wgpu-metal"
        );
        assert_eq!(apple_metal.recommended_max_seqs(), 8);
        assert!(!apple_metal.paged_attn_default());
        assert!(!apple_metal.decode_graphs_default());

        // Unknown memory (0 bytes) falls back to safe bounded Zen7Mini rather than Series S.
        let unknown_mem =
            classify_wgpu_device("NVIDIA GeForce RTX 4080", "Dx12", 0, false, true);
        assert_eq!(unknown_mem.tier, WgpuMemoryTier::Zen7Mini);
        assert_eq!(
            unknown_mem.recommended_profile_name(),
            "nvidia-desktop-wgpu-dx12"
        );
        assert!(unknown_mem.format_banner().contains("mem=unknown"));

        // Non-wgpu device returns None for wgpu_device_info.
        assert!(wgpu_device_info(&Device::Cpu).is_none());
    }
}
