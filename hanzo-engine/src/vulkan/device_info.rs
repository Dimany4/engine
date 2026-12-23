//! Vulkan physical-device identity, VRAM/unified-memory classification, and
//! `VK_KHR_cooperative_matrix` / subgroup capability introspection.
//!
//! Mirrors [`crate::utils::normal::CudaDeviceSelectionInfo`] for Vulkan adapters with first-class
//! support for Intel Arc Battlemage (`B580`, `Arc Pro B60 24GB`, `Arc Pro B50 16GB`, `B70`),
//! Intel Core Ultra `Xe2`/`Xe3` iGPUs (Lunar Lake, Arrow Lake, Panther Lake), AMD RDNA APUs and
//! discrete GPUs, NVIDIA Vulkan, and Apple/MoltenVK.

use hanzo_ml::Device;
use serde::{Deserialize, Serialize};

use hanzo_quant::log::once_log_info;

/// PCI/Khronos vendor IDs for common Vulkan GPU vendors.
pub const VENDOR_ID_INTEL: u32 = 0x8086;
pub const VENDOR_ID_AMD: u32 = 0x1002;
pub const VENDOR_ID_NVIDIA: u32 = 0x10de;
pub const VENDOR_ID_APPLE: u32 = 0x106b;
pub const VENDOR_ID_ARM: u32 = 0x13b5;
pub const VENDOR_ID_QUALCOMM: u32 = 0x5143;

/// Khronos `VK_COMPONENT_TYPE_BFLOAT16_KHR` (`VK_KHR_shader_bfloat16`, extension #142).
#[cfg(feature = "vulkan")]
const VK_COMPONENT_TYPE_BFLOAT16_KHR_RAW: i32 = 1_000_141_000;

/// GiB in bytes.
const GIB: u64 = 1024 * 1024 * 1024;
/// MiB in bytes.
const MIB: u64 = 1024 * 1024;

/// Normalized GPU vendor parsed from `VkPhysicalDeviceProperties::vendorID`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VulkanVendor {
    Intel,
    Amd,
    Nvidia,
    Apple,
    Arm,
    Qualcomm,
    Other(u32),
}

impl VulkanVendor {
    pub const fn from_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            VENDOR_ID_INTEL => Self::Intel,
            VENDOR_ID_AMD => Self::Amd,
            VENDOR_ID_NVIDIA => Self::Nvidia,
            VENDOR_ID_APPLE => Self::Apple,
            VENDOR_ID_ARM => Self::Arm,
            VENDOR_ID_QUALCOMM => Self::Qualcomm,
            other => Self::Other(other),
        }
    }

    /// Classify a Vulkan adapter vendor using `VkPhysicalDeviceProperties::vendorID` first,
    /// falling back to `deviceName` driver/family tokens when a wrapper or Mesa ICD reports a
    /// non-standard/zero vendor ID.
    pub fn from_vendor_id_and_name(vendor_id: u32, name: &str) -> Self {
        match Self::from_vendor_id(vendor_id) {
            Self::Other(_) => {
                let lower = name.to_ascii_lowercase();
                if is_arm_mali_name(&lower) {
                    Self::Arm
                } else if is_qualcomm_adreno_name(&lower) || lower.contains("qualcomm") {
                    Self::Qualcomm
                } else if lower.contains("radeon")
                    || lower.contains("radv")
                    || lower.contains("amd")
                {
                    Self::Amd
                } else if lower.contains("nvidia")
                    || lower.contains("geforce")
                    || lower.contains("quadro")
                    || lower.contains("rtx")
                {
                    Self::Nvidia
                } else if lower.contains("apple") {
                    Self::Apple
                } else if lower.contains("intel") || lower.contains("(anv") {
                    Self::Intel
                } else {
                    Self::Other(vendor_id)
                }
            }
            known => known,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Intel => "intel",
            Self::Amd => "amd",
            Self::Nvidia => "nvidia",
            Self::Apple => "apple",
            Self::Arm => "arm",
            Self::Qualcomm => "qualcomm",
            Self::Other(_) => "other",
        }
    }
}

/// Returns `true` when an adapter name identifies an ARM Mali / Immortalis GPU or Mesa PanVK / Panfrost driver.
fn is_arm_mali_name(lower: &str) -> bool {
    lower.contains("mali")
        || lower.contains("immortalis")
        || lower.contains("panvk")
        || lower.contains("panfrost")
}

/// Returns `true` when an adapter name identifies a Qualcomm Adreno GPU or Mesa Turnip / Freedreno driver.
fn is_qualcomm_adreno_name(lower: &str) -> bool {
    lower.contains("adreno") || lower.contains("turnip") || lower.contains("freedreno")
}

/// Physical device class parsed from `VkPhysicalDeviceProperties::deviceType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanDeviceType {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

impl VulkanDeviceType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiscreteGpu => "discrete_gpu",
            Self::IntegratedGpu => "integrated_gpu",
            Self::VirtualGpu => "virtual_gpu",
            Self::Cpu => "cpu",
            Self::Other => "other",
        }
    }
}

/// Intel GPU microarchitecture family relevant to Vulkan subgroup pinning, XMX DPAS, and memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntelGpuArch {
    /// Xe3 (Panther Lake / Core Ultra Series 3 / Arc B390 / Celestial).
    Xe3,
    /// Discrete Xe2-HPG Battlemage (Arc B580 12GB, B570 10GB, Arc Pro B50 16GB, B60 24GB, B70).
    Xe2BattlemageDiscrete,
    /// Integrated Xe2-LPG / Xe-LPG+ (Core Ultra Lunar Lake Arc 140V/130V, Arrow Lake Arc 140T/130T).
    Xe2Integrated,
    /// Xe-HPG / Xe-LPG Alchemist & Meteor Lake (Arc A770/A750/A580/A380, Core Ultra Series 1).
    XeAlchemist,
    /// Unclassified Intel GPU (older Gen12 / Iris Xe / unknown PCI ID).
    OtherIntel,
}

impl IntelGpuArch {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Xe3 => "intel-xe3",
            Self::Xe2BattlemageDiscrete => "intel-xe2-battlemage",
            Self::Xe2Integrated => "intel-xe2-igpu",
            Self::XeAlchemist => "intel-xe-alchemist",
            Self::OtherIntel => "intel-xe",
        }
    }
}

/// `VK_KHR_cooperative_matrix` + precision capability summary for a Vulkan GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanCoopMatCaps {
    /// Subgroup-scoped `16x16x16` `FP16 x FP16 -> FP32` cooperative matrix supported
    /// (Intel Xe2/Xe3 SIMD32 XMX DPAS, AMD RDNA3/3.5 WMMA, NVIDIA Tensor Core MMA).
    pub f16_16x16x16: bool,
    /// Subgroup-scoped `8x16x16` `FP16 x FP16 -> FP32` cooperative matrix supported
    /// (Intel Xe2/Xe3 SIMD16 XMX DPAS; advertised ahead of 16x16x16 on Mesa ANV).
    pub f16_8x16x16: bool,
    /// Subgroup-scoped `16x16x16` `BF16 x BF16 -> FP32/BF16` cooperative matrix supported
    /// (`VK_KHR_shader_bfloat16` + `VK_KHR_cooperative_matrix`, ready for upstream BF16 lowering).
    pub bf16_16x16x16: bool,
    /// Subgroup-scoped `16x16x16` `SINT8 x SINT8 -> SINT32` cooperative matrix supported.
    pub i8_16x16x16: bool,
    /// Active FP16 cooperative-matrix tile `(M, N, K)` enabled on the live `hanzo_ml::VulkanDevice`.
    pub active_f16_tile: Option<(u32, u32, u32)>,
    /// `shaderFloat16` + `storageBuffer16BitAccess` available.
    pub shader_float16: bool,
    /// `VK_KHR_shader_bfloat16` advertised.
    pub shader_bfloat16: bool,
    /// `SPV_KHR_integer_dot_product` (dp4a int8 4x8) active.
    pub int_dot8: bool,
}

/// Runtime identity and hardware capabilities of a selected Vulkan physical device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vendor: VulkanVendor,
    pub device_type: VulkanDeviceType,
    pub intel_arch: Option<IntelGpuArch>,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub api_version_patch: u32,
    /// Sum of `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` heaps (VRAM on discrete GPUs; system/GTT aperture on iGPUs).
    pub device_local_bytes: u64,
    /// Live available bytes across `DEVICE_LOCAL` heaps via `VK_EXT_memory_budget`, if advertised.
    pub available_memory_bytes: Option<u64>,
    pub has_memory_budget: bool,
    /// Effective compute subgroup size (e.g. `32` on Intel Arc/Xe pinned via `VK_EXT_subgroup_size_control`,
    /// `64` on AMD Wave64).
    pub subgroup_size: u32,
    /// Native driver-reported subgroup size prior to pinning (e.g. `16` on Intel Xe2/Xe3, `8` on Alchemist).
    pub native_subgroup_size: u32,
    /// Pinned `requiredSubgroupSize`, when active (`Some(32)` on Intel Arc / Core Ultra).
    pub required_subgroup_size: Option<u32>,
    pub coopmat: VulkanCoopMatCaps,
    /// True iff Wave64 INT8 16x16x16 `mmq_q4k*` SPIR-V artifacts are supported (AMD RDNA3/3.5 Wave64 only).
    pub supports_mmq_q4k_wave64: bool,
}

/// Classify Intel GPU microarchitecture from PCI vendor/device IDs, adapter name, and Vulkan device type.
pub fn classify_intel_arch(
    vendor_id: u32,
    device_id: u32,
    name: &str,
    device_type: VulkanDeviceType,
) -> Option<IntelGpuArch> {
    if vendor_id != VENDOR_ID_INTEL {
        return None;
    }
    let lower = name.to_ascii_lowercase();

    // 1. Xe3 (Panther Lake / Core Ultra Series 3 / Arc B390 / Celestial): PCI 0xb080..=0xb0bf or name match.
    if (0xb080..=0xb0bf).contains(&device_id)
        || lower.contains("xe3")
        || lower.contains("panther lake")
        || lower.contains("(ptl)")
        || lower.contains("b390")
        || lower.contains("b370")
        || lower.contains("celestial")
    {
        return Some(IntelGpuArch::Xe3);
    }

    // 2. Discrete Xe2-HPG Battlemage (Arc B580 / B570 / Arc Pro B50 / B60 / B70): PCI 0xe200..=0xe2ff
    //    or explicit Battlemage product names.
    if (0xe200..=0xe2ff).contains(&device_id)
        || lower.contains("battlemage")
        || lower.contains("(bmg)")
        || lower.contains("b580")
        || lower.contains("b570")
        || lower.contains("pro b60")
        || lower.contains("pro b50")
        || lower.contains("pro b70")
    {
        return Some(IntelGpuArch::Xe2BattlemageDiscrete);
    }

    // 3. Integrated Xe2-LPG / Xe-LPG+ Core Ultra (Lunar Lake Arc 140V/130V, Arrow Lake Arc 140T/130T).
    if (0x6400..=0x64ff).contains(&device_id)
        || matches!(device_id, 0x7d41 | 0x7d51 | 0x7d67 | 0x7dd1)
        || lower.contains("xe2")
        || lower.contains("lunar lake")
        || lower.contains("(lnl)")
        || lower.contains("arrow lake")
        || lower.contains("(arl)")
        || lower.contains("140v")
        || lower.contains("130v")
        || lower.contains("140t")
        || lower.contains("130t")
    {
        return Some(if device_type == VulkanDeviceType::DiscreteGpu {
            IntelGpuArch::Xe2BattlemageDiscrete
        } else {
            IntelGpuArch::Xe2Integrated
        });
    }

    // 4. Alchemist (DG2 discrete Arc A-series) and Meteor Lake Xe-LPG.
    if (0x5690..=0x56c2).contains(&device_id)
        || matches!(device_id, 0x7d40 | 0x7d45 | 0x7d55 | 0x7dd5)
        || lower.contains("alchemist")
        || lower.contains("(dg2)")
        || lower.contains("a770")
        || lower.contains("a750")
        || lower.contains("a580")
        || lower.contains("a380")
        || lower.contains("a310")
        || lower.contains("pro a60")
        || lower.contains("pro a50")
        || lower.contains("pro a40")
        || lower.contains("meteor lake")
        || lower.contains("(mtl)")
    {
        return Some(IntelGpuArch::XeAlchemist);
    }

    Some(IntelGpuArch::OtherIntel)
}

impl VulkanDeviceInfo {
    /// Returns `true` when this Vulkan adapter shares host physical RAM (integrated GPU / APU).
    /// Discrete cards (e.g. Intel Arc B580 / Arc Pro B50 / Arc Pro B60, discrete AMD/NVIDIA) return `false`.
    pub const fn is_unified_memory(&self) -> bool {
        match self.device_type {
            VulkanDeviceType::IntegratedGpu => true,
            VulkanDeviceType::DiscreteGpu => false,
            // Apple Silicon over MoltenVK and ARM/Qualcomm SoC GPUs share unified RAM
            // even if a driver reports Other/VirtualGpu.
            VulkanDeviceType::VirtualGpu | VulkanDeviceType::Other => {
                matches!(
                    self.vendor,
                    VulkanVendor::Apple | VulkanVendor::Arm | VulkanVendor::Qualcomm
                )
            }
            VulkanDeviceType::Cpu => true,
        }
    }

    /// Returns `true` for AMD GFX1013 (RDNA 2 console UMA APU), which lacks hardware
    /// `v_dot4_i32_i8` and WMMA and requires conservative prefill chunks.
    pub const fn is_amd_gfx1013(&self) -> bool {
        matches!(self.vendor, VulkanVendor::Amd)
            && matches!(self.device_id, 0x13F8..=0x13FE | 0x143F)
    }

    /// Returns `true` for compact AMD RDNA 3.5 handheld / mobile UMA APUs (<= 24 GiB UMA).
    pub const fn is_amd_rdna35_handheld(&self) -> bool {
        matches!(self.vendor, VulkanVendor::Amd)
            && !self.is_amd_gfx1013()
            && self.is_unified_memory()
            && self.device_local_bytes <= 24 * GIB
    }

    /// Returns `true` for high-capacity AMD RDNA 3.5 workstation UMA APUs (Strix Halo / > 24 GiB UMA).
    pub const fn is_amd_strix_halo(&self) -> bool {
        matches!(self.vendor, VulkanVendor::Amd)
            && !self.is_amd_gfx1013()
            && self.is_unified_memory()
            && self.device_local_bytes > 24 * GIB
    }

    /// Recommended maximum prefill token chunk size for Vulkan watchdog / TDR liveness.
    /// Clamps GFX1013 (RDNA 2 console APU) to 1024 tokens to avoid amdgpu 10s ring-timeout TDR.
    pub const fn recommended_prefill_chunk(&self) -> usize {
        if self.is_amd_gfx1013() {
            1024
        } else if self.is_unified_memory() && self.device_local_bytes <= 24 * GIB {
            2048
        } else {
            4096
        }
    }

    /// Returns `true` for discrete Intel Arc GPUs (Battlemage / Alchemist) or Core Ultra Xe2/Xe3 iGPUs.
    pub const fn is_intel(&self) -> bool {
        matches!(self.vendor, VulkanVendor::Intel)
    }

    /// Total `DEVICE_LOCAL` heap capacity in MiB.
    pub const fn vram_mib(&self) -> u64 {
        self.device_local_bytes / MIB
    }

    /// Recommended hardware profile slug for `AutoHardwareProfile` and `/health`.
    pub fn recommended_profile_name(&self) -> &'static str {
        match self.vendor {
            VulkanVendor::Intel => match self.intel_arch {
                Some(IntelGpuArch::Xe2BattlemageDiscrete) => {
                    let lower = self.name.to_ascii_lowercase();
                    if lower.contains("b70") {
                        "intel-arc-pro-b70-vulkan"
                    } else if lower.contains("b60") || self.device_local_bytes >= 20 * GIB {
                        "intel-arc-pro-b60-vulkan"
                    } else if lower.contains("b50") || self.device_local_bytes >= 14 * GIB {
                        "intel-arc-pro-b50-vulkan"
                    } else {
                        "intel-arc-b580-vulkan"
                    }
                }
                Some(IntelGpuArch::Xe3) => {
                    if self.is_unified_memory() {
                        "intel-core-ultra-xe3-vulkan"
                    } else {
                        "intel-arc-xe3-vulkan"
                    }
                }
                Some(IntelGpuArch::Xe2Integrated) => "intel-core-ultra-xe2-vulkan",
                Some(IntelGpuArch::XeAlchemist) => "intel-arc-alchemist-vulkan",
                Some(IntelGpuArch::OtherIntel) | None => {
                    if self.is_unified_memory() {
                        "intel-xe-igpu-vulkan"
                    } else {
                        "intel-arc-vulkan"
                    }
                }
            },
            VulkanVendor::Amd => {
                if self.is_amd_gfx1013() {
                    "amd-rdna2-console-vulkan"
                } else if self.is_unified_memory() {
                    "amd-radeon-apu-vulkan"
                } else {
                    "amd-radeon-vulkan"
                }
            }
            VulkanVendor::Nvidia => "nvidia-vulkan",
            VulkanVendor::Apple => "apple-silicon-vulkan",
            VulkanVendor::Arm => {
                if is_arm_mali_name(&self.name.to_ascii_lowercase()) {
                    "arm-mali-vulkan"
                } else {
                    "arm-vulkan"
                }
            }
            VulkanVendor::Qualcomm => {
                if is_qualcomm_adreno_name(&self.name.to_ascii_lowercase()) {
                    "qualcomm-adreno-vulkan"
                } else {
                    "qualcomm-vulkan"
                }
            }
            VulkanVendor::Other(_) => "vulkan-generic",
        }
    }

    /// Architecture tag for compiled-graph plan cache keys and `/health` telemetry.
    pub fn architecture_tag(&self) -> &'static str {
        if let Some(arch) = self.intel_arch {
            return arch.as_str();
        }
        match self.vendor {
            VulkanVendor::Amd => {
                if self.subgroup_size == 64 {
                    "amd-rdna-w64"
                } else {
                    "amd-rdna-w32"
                }
            }
            VulkanVendor::Nvidia => "nvidia-w32",
            VulkanVendor::Apple => "apple-w32",
            VulkanVendor::Arm => {
                if is_arm_mali_name(&self.name.to_ascii_lowercase()) {
                    "arm-mali"
                } else {
                    "arm-vulkan"
                }
            }
            VulkanVendor::Qualcomm => {
                if is_qualcomm_adreno_name(&self.name.to_ascii_lowercase()) {
                    "qualcomm-adreno"
                } else {
                    "qualcomm-vulkan"
                }
            }
            VulkanVendor::Intel => "intel-xe",
            VulkanVendor::Other(_) => "vulkan-generic",
        }
    }

    /// Driver capability tag for [`crate::models::compiled_graph::detect_hw_profile`].
    pub fn compiled_graph_driver_tag(&self) -> &'static str {
        match self.subgroup_size {
            8 => return "vulkan-spirv-w8",
            16 => return "vulkan-spirv-w16",
            32 => {}
            64 => return "vulkan-spirv-w64",
            _ => return "vulkan-spirv-generic",
        }
        match (
            self.vendor,
            self.intel_arch,
            self.coopmat.active_f16_tile.is_some(),
        ) {
            (VulkanVendor::Intel, Some(IntelGpuArch::Xe3), true) => "vulkan-intel-xe3-xmx-w32",
            (VulkanVendor::Intel, Some(IntelGpuArch::Xe3), false) => "vulkan-intel-xe3-w32",
            (VulkanVendor::Intel, Some(IntelGpuArch::Xe2BattlemageDiscrete), true) => {
                "vulkan-intel-bmg-xmx-w32"
            }
            (VulkanVendor::Intel, Some(IntelGpuArch::Xe2Integrated), true) => {
                "vulkan-intel-xe2-xmx-w32"
            }
            (VulkanVendor::Intel, _, true) => "vulkan-intel-xmx-w32",
            (VulkanVendor::Intel, _, false) => "vulkan-intel-w32",
            _ => "vulkan-spirv-w32",
        }
    }

    /// Recommended concurrent sequence cap tuned to dedicated VRAM vs unified-memory pool size.
    pub const fn recommended_max_seqs(&self) -> usize {
        if self.is_unified_memory() {
            if self.is_amd_gfx1013() {
                2
            } else if self.device_local_bytes >= 32 * GIB {
                8
            } else {
                4
            }
        } else {
            // Discrete GPUs: scale concurrency with dedicated VRAM (B60 24GB -> 16, B50 16GB -> 12, B580 12GB -> 8).
            if self.device_local_bytes >= 20 * GIB {
                16
            } else if self.device_local_bytes >= 14 * GIB {
                12
            } else if self.device_local_bytes >= 10 * GIB {
                8
            } else {
                4
            }
        }
    }

    /// Whether PagedAttention should default ON for this Vulkan device when the caller does not
    /// explicitly specify `--paged-attn`.
    ///
    /// Discrete high-VRAM GPUs (e.g. Intel Arc B580 12GB, Arc Pro B50 16GB, Arc Pro B60 24GB)
    /// benefit from paged KV blocks to serve multiple concurrent sequences without contiguous
    /// fragmentation. Unified-memory APUs / iGPUs (Core Ultra Xe2/Xe3, AMD Radeon 8060S) keep
    /// contiguous KV cache by default (avoiding the v1 scalar paged-attn decode regression on APUs)
    /// unless DFlash 2 or `--paged-attn on` enables it.
    pub const fn paged_attn_default(&self) -> bool {
        !self.is_unified_memory() && self.device_local_bytes >= 10 * GIB
    }

    /// Active matrix-core compute precision summary for startup banners and `/health`.
    pub const fn matrix_core_summary(&self) -> &'static str {
        if self.coopmat.active_f16_tile.is_some() {
            if self.coopmat.bf16_16x16x16 {
                "f16->f32(16x16x16,bf16-hw-ready)"
            } else {
                "f16->f32(16x16x16)"
            }
        } else if self.coopmat.int_dot8 {
            "dp4a-int8"
        } else {
            "f32-scalar"
        }
    }

    /// Format a clear, single-line startup banner mirroring `CudaDeviceSelectionInfo::format_banner`.
    pub fn format_banner(&self) -> String {
        let mem_kind = if self.is_unified_memory() {
            "unified"
        } else {
            "discrete"
        };
        let vram_gib = self.device_local_bytes / GIB;
        let vram_rem_mib = (self.device_local_bytes % GIB) / MIB;
        let mem_str = if vram_rem_mib == 0 {
            format!("{vram_gib} GiB")
        } else {
            let tenths = (self.vram_mib() * 10 + 512) / 1024;
            format!("{}.{} GiB", tenths / 10, tenths % 10)
        };
        let sg_str = match self.required_subgroup_size {
            Some(pin) => format!(
                "sg={} (native={}, pinned={pin})",
                self.subgroup_size, self.native_subgroup_size
            ),
            None => format!("sg={}", self.subgroup_size),
        };
        format!(
            "Vulkan device selected: vulkan:{} \"{}\" (vendor=0x{:04x}, device=0x{:04x}, arch={}, type={}, vram={}, vk={}.{}.{}, {}, coopmat={}, int_dot8={})",
            self.ordinal,
            self.name,
            self.vendor_id,
            self.device_id,
            self.architecture_tag(),
            mem_kind,
            mem_str,
            self.api_version_major,
            self.api_version_minor,
            self.api_version_patch,
            sg_str,
            self.matrix_core_summary(),
            self.coopmat.int_dot8,
        )
    }
}

/// Probe the `ordinal`-th non-CPU Vulkan physical device (matching `hanzo-ml`'s adapter ordering)
/// and merge live capability queries from `hanzo_ml::VulkanDevice` when provided.
#[cfg(feature = "vulkan")]
pub fn query_vulkan_device_info(
    ordinal: usize,
    live: Option<&hanzo_ml::VulkanDevice>,
) -> Option<VulkanDeviceInfo> {
    use ash::vk;
    use std::ffi::CStr;

    unsafe {
        let entry = ash::Entry::load().ok()?;
        let app_13 = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_13),
                None,
            )
            .or_else(|_| {
                let app_11 =
                    vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
                entry.create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app_11),
                    None,
                )
            })
            .ok()?;

        let result = (|| -> Option<VulkanDeviceInfo> {
            let mut gpus = Vec::new();
            for pd in instance.enumerate_physical_devices().ok()? {
                let p = instance.get_physical_device_properties(pd);
                let name = CStr::from_ptr(p.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let is_cpu = p.device_type == vk::PhysicalDeviceType::CPU
                    || name.to_ascii_lowercase().contains("llvmpipe");
                if !is_cpu {
                    gpus.push((pd, p, name));
                }
            }
            let (pdev, props, name) = gpus.into_iter().nth(ordinal)?;

            let device_type = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => VulkanDeviceType::DiscreteGpu,
                vk::PhysicalDeviceType::INTEGRATED_GPU => VulkanDeviceType::IntegratedGpu,
                vk::PhysicalDeviceType::VIRTUAL_GPU => VulkanDeviceType::VirtualGpu,
                vk::PhysicalDeviceType::CPU => VulkanDeviceType::Cpu,
                _ => VulkanDeviceType::Other,
            };
            let vendor = VulkanVendor::from_vendor_id_and_name(props.vendor_id, &name);
            let intel_arch =
                classify_intel_arch(props.vendor_id, props.device_id, &name, device_type);

            let dev_exts = instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default();
            let has_ext = |target: &CStr| {
                dev_exts
                    .iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == target)
            };

            let has_mem_budget = has_ext(ash::ext::memory_budget::NAME);
            let has_cm_ext = has_ext(ash::khr::cooperative_matrix::NAME);
            let has_bf16_ext = has_ext(c"VK_KHR_shader_bfloat16");

            // Memory heaps: sum DEVICE_LOCAL heaps for total VRAM, and VK_EXT_memory_budget for live free.
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let heap_count =
                (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
            let mut device_local_bytes = 0u64;
            for heap in &mem_props.memory_heaps[..heap_count] {
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    device_local_bytes = device_local_bytes.saturating_add(heap.size);
                }
            }

            let available_memory_bytes = if has_mem_budget {
                let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
                let mut m2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                instance.get_physical_device_memory_properties2(pdev, &mut m2);
                let mut avail = 0u64;
                for i in 0..heap_count {
                    if mem_props.memory_heaps[i]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    {
                        avail = avail.saturating_add(
                            budget.heap_budget[i].saturating_sub(budget.heap_usage[i]),
                        );
                    }
                }
                Some(avail)
            } else {
                None
            };

            // Subgroup & feature queries.
            let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
                instance.get_physical_device_properties2(pdev, &mut p2);
            }
            let mut idot_feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut f16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut s16_feat = vk::PhysicalDevice16BitStorageFeatures::default();
            {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut idot_feat)
                    .push_next(&mut f16_feat)
                    .push_next(&mut s16_feat);
                instance.get_physical_device_features2(pdev, &mut f2);
            }

            let mut coopmat = VulkanCoopMatCaps {
                shader_float16: f16_feat.shader_float16 != 0
                    && s16_feat.storage_buffer16_bit_access != 0,
                shader_bfloat16: has_bf16_ext,
                int_dot8: live
                    .map(|d| d.has_int_dot8())
                    .unwrap_or(idot_feat.shader_integer_dot_product != 0),
                active_f16_tile: live.and_then(|d| d.coopmat_info()),
                ..Default::default()
            };

            if has_cm_ext {
                let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                let cm_props = cm
                    .get_physical_device_cooperative_matrix_properties(pdev)
                    .unwrap_or_default();
                let bf16_ty = vk::ComponentTypeKHR::from_raw(VK_COMPONENT_TYPE_BFLOAT16_KHR_RAW);
                for p in &cm_props {
                    if p.scope != vk::ScopeKHR::SUBGROUP {
                        continue;
                    }
                    let mnk = (p.m_size, p.n_size, p.k_size);
                    if p.a_type == vk::ComponentTypeKHR::FLOAT16
                        && p.b_type == vk::ComponentTypeKHR::FLOAT16
                        && p.c_type == vk::ComponentTypeKHR::FLOAT32
                        && p.result_type == vk::ComponentTypeKHR::FLOAT32
                    {
                        if mnk == (16, 16, 16) {
                            coopmat.f16_16x16x16 = true;
                        } else if mnk == (8, 16, 16) {
                            coopmat.f16_8x16x16 = true;
                        }
                    } else if p.a_type == bf16_ty
                        && p.b_type == bf16_ty
                        && (p.c_type == vk::ComponentTypeKHR::FLOAT32 || p.c_type == bf16_ty)
                        && (p.result_type == vk::ComponentTypeKHR::FLOAT32
                            || p.result_type == bf16_ty)
                        && mnk == (16, 16, 16)
                    {
                        coopmat.bf16_16x16x16 = true;
                    } else if p.a_type == vk::ComponentTypeKHR::SINT8
                        && p.b_type == vk::ComponentTypeKHR::SINT8
                        && p.c_type == vk::ComponentTypeKHR::SINT32
                        && p.result_type == vk::ComponentTypeKHR::SINT32
                        && mnk == (16, 16, 16)
                    {
                        coopmat.i8_16x16x16 = true;
                    }
                }
            }

            let native_subgroup_size = live
                .map(|d| d.native_subgroup_size())
                .unwrap_or(sg_props.subgroup_size);
            let subgroup_size = live
                .map(|d| d.subgroup_size())
                .unwrap_or(sg_props.subgroup_size);
            let required_subgroup_size = live.and_then(|d| d.required_subgroup_size());
            let supports_mmq_q4k_wave64 = live
                .map(|d| d.supports_mmq_q4k_wave64())
                .unwrap_or(subgroup_size == 64 && coopmat.i8_16x16x16);

            Some(VulkanDeviceInfo {
                ordinal,
                name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                vendor,
                device_type,
                intel_arch,
                api_version_major: vk::api_version_major(props.api_version),
                api_version_minor: vk::api_version_minor(props.api_version),
                api_version_patch: vk::api_version_patch(props.api_version),
                device_local_bytes,
                available_memory_bytes,
                has_memory_budget: has_mem_budget,
                subgroup_size,
                native_subgroup_size,
                required_subgroup_size,
                coopmat,
                supports_mmq_q4k_wave64,
            })
        })();

        instance.destroy_instance(None);
        result
    }
}

/// Query runtime identity & capabilities for a concrete [`Device::Vulkan`] handle.
#[cfg(feature = "vulkan")]
pub fn vulkan_device_info(device: &Device) -> Option<VulkanDeviceInfo> {
    let Device::Vulkan(vk_dev) = device else {
        return None;
    };
    let hanzo_ml::DeviceLocation::Vulkan { gpu_id } = device.location() else {
        return None;
    };
    query_vulkan_device_info(gpu_id, Some(vk_dev))
}

/// Non-Vulkan build stub: always returns `None`.
#[cfg(not(feature = "vulkan"))]
pub fn vulkan_device_info(_device: &Device) -> Option<VulkanDeviceInfo> {
    None
}

/// Returns `true` if a Vulkan device uses unified/integrated memory (e.g. Intel Core Ultra Xe2/Xe3
/// iGPU, AMD Strix Halo APU) and `false` for discrete VRAM cards (Intel Arc B580 / Arc Pro B50 / B60).
/// Conservatively returns `true` if the Vulkan physical-device probe is unavailable, preserving
/// legacy APU safety.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_device_is_unified(device: &Device) -> bool {
    vulkan_device_info(device)
        .map(|info| info.is_unified_memory())
        .unwrap_or(true)
}

/// Log the selected Vulkan GPU identity, VRAM/unified-memory class, subgroup pinning, and
/// `VK_KHR_cooperative_matrix` capabilities once at startup (mirrors `log_selected_cuda_device`).
pub fn log_selected_vulkan_device(device: &Device) {
    let Some(info) = vulkan_device_info(device) else {
        return;
    };
    once_log_info(info.format_banner());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_device(
        name: &str,
        vendor_id: u32,
        device_id: u32,
        device_type: VulkanDeviceType,
        vram_gib: u64,
        subgroup_size: u32,
        native_subgroup_size: u32,
        required_subgroup_size: Option<u32>,
        coopmat: VulkanCoopMatCaps,
    ) -> VulkanDeviceInfo {
        VulkanDeviceInfo {
            ordinal: 0,
            name: name.to_string(),
            vendor_id,
            device_id,
            vendor: VulkanVendor::from_vendor_id_and_name(vendor_id, name),
            device_type,
            intel_arch: classify_intel_arch(vendor_id, device_id, name, device_type),
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 281,
            device_local_bytes: vram_gib * GIB,
            available_memory_bytes: Some((vram_gib.saturating_sub(1)) * GIB),
            has_memory_budget: true,
            subgroup_size,
            native_subgroup_size,
            required_subgroup_size,
            coopmat,
            supports_mmq_q4k_wave64: subgroup_size == 64 && coopmat.i8_16x16x16,
        }
    }

    #[test]
    fn intel_battlemage_discrete_cards_classify_and_profile_cleanly() {
        let xmx_caps = VulkanCoopMatCaps {
            f16_16x16x16: true,
            f16_8x16x16: true,
            bf16_16x16x16: true,
            i8_16x16x16: false,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            shader_bfloat16: true,
            int_dot8: true,
        };

        let b580 = sample_device(
            "Intel(R) Arc(TM) B580 Graphics (BMG G21)",
            VENDOR_ID_INTEL,
            0xe20b,
            VulkanDeviceType::DiscreteGpu,
            12,
            32,
            16,
            Some(32),
            xmx_caps,
        );
        assert_eq!(b580.intel_arch, Some(IntelGpuArch::Xe2BattlemageDiscrete));
        assert!(!b580.is_unified_memory());
        assert_eq!(b580.recommended_profile_name(), "intel-arc-b580-vulkan");
        assert_eq!(b580.recommended_max_seqs(), 8);
        assert!(b580.paged_attn_default());
        assert_eq!(b580.compiled_graph_driver_tag(), "vulkan-intel-bmg-xmx-w32");
        assert!(!b580.supports_mmq_q4k_wave64);
        assert!(b580.format_banner().contains("type=discrete"));
        assert!(b580.format_banner().contains("vram=12 GiB"));
        assert!(b580.format_banner().contains("pinned=32"));

        let b60 = sample_device(
            "Intel(R) Arc(TM) Pro B60 Graphics",
            VENDOR_ID_INTEL,
            0xe211,
            VulkanDeviceType::DiscreteGpu,
            24,
            32,
            16,
            Some(32),
            xmx_caps,
        );
        assert_eq!(b60.intel_arch, Some(IntelGpuArch::Xe2BattlemageDiscrete));
        assert!(!b60.is_unified_memory());
        assert_eq!(b60.recommended_profile_name(), "intel-arc-pro-b60-vulkan");
        assert_eq!(b60.recommended_max_seqs(), 16);
        assert!(b60.paged_attn_default());

        let b50 = sample_device(
            "Intel(R) Arc(TM) Pro B50 Graphics",
            VENDOR_ID_INTEL,
            0xe210,
            VulkanDeviceType::DiscreteGpu,
            16,
            32,
            16,
            Some(32),
            xmx_caps,
        );
        assert_eq!(b50.intel_arch, Some(IntelGpuArch::Xe2BattlemageDiscrete));
        assert!(!b50.is_unified_memory());
        assert_eq!(b50.recommended_profile_name(), "intel-arc-pro-b50-vulkan");
        assert_eq!(b50.recommended_max_seqs(), 12);
        assert!(b50.paged_attn_default());
    }

    #[test]
    fn intel_core_ultra_xe2_and_xe3_igpus_use_unified_memory_profiles() {
        let xe2_igpu_caps = VulkanCoopMatCaps {
            f16_16x16x16: true,
            f16_8x16x16: true,
            bf16_16x16x16: true,
            i8_16x16x16: false,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            shader_bfloat16: true,
            int_dot8: true,
        };

        let lnl = sample_device(
            "Intel(R) Arc(TM) 140V GPU (LNL)",
            VENDOR_ID_INTEL,
            0x64a0,
            VulkanDeviceType::IntegratedGpu,
            32,
            32,
            16,
            Some(32),
            xe2_igpu_caps,
        );
        assert_eq!(lnl.intel_arch, Some(IntelGpuArch::Xe2Integrated));
        assert!(lnl.is_unified_memory());
        assert_eq!(
            lnl.recommended_profile_name(),
            "intel-core-ultra-xe2-vulkan"
        );
        assert_eq!(lnl.recommended_max_seqs(), 8);
        assert!(!lnl.paged_attn_default());
        assert_eq!(lnl.compiled_graph_driver_tag(), "vulkan-intel-xe2-xmx-w32");

        let ptl = sample_device(
            "Intel(R) Arc(TM) B390 Graphics (PTL Xe3)",
            VENDOR_ID_INTEL,
            0xb080,
            VulkanDeviceType::IntegratedGpu,
            16,
            32,
            16,
            Some(32),
            xe2_igpu_caps,
        );
        assert_eq!(ptl.intel_arch, Some(IntelGpuArch::Xe3));
        assert!(ptl.is_unified_memory());
        assert_eq!(
            ptl.recommended_profile_name(),
            "intel-core-ultra-xe3-vulkan"
        );
        assert_eq!(ptl.recommended_max_seqs(), 4);
        assert!(!ptl.paged_attn_default());
        assert_eq!(ptl.compiled_graph_driver_tag(), "vulkan-intel-xe3-xmx-w32");
    }

    #[test]
    fn non_intel_vulkan_gpus_preserve_vendor_and_memory_topology() {
        let amd_caps = VulkanCoopMatCaps {
            f16_16x16x16: true,
            f16_8x16x16: false,
            bf16_16x16x16: false,
            i8_16x16x16: true,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            shader_bfloat16: false,
            int_dot8: true,
        };
        let strix_halo = sample_device(
            "AMD Radeon 8060S Graphics (RADV GFX1151)",
            VENDOR_ID_AMD,
            0x1586,
            VulkanDeviceType::IntegratedGpu,
            96,
            64,
            64,
            None,
            amd_caps,
        );
        assert!(strix_halo.is_unified_memory());
        assert_eq!(
            strix_halo.recommended_profile_name(),
            "amd-radeon-apu-vulkan"
        );
        assert!(!strix_halo.paged_attn_default());
        assert!(strix_halo.supports_mmq_q4k_wave64);
        assert_eq!(strix_halo.compiled_graph_driver_tag(), "vulkan-spirv-w64");

        let rtx = sample_device(
            "NVIDIA GeForce RTX 5090",
            VENDOR_ID_NVIDIA,
            0x2b85,
            VulkanDeviceType::DiscreteGpu,
            32,
            32,
            32,
            None,
            VulkanCoopMatCaps {
                f16_16x16x16: true,
                active_f16_tile: Some((16, 16, 16)),
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        );
        assert!(!rtx.is_unified_memory());
        assert_eq!(rtx.recommended_profile_name(), "nvidia-vulkan");
        assert_eq!(rtx.recommended_max_seqs(), 16);
        assert!(rtx.paged_attn_default());
        assert!(!rtx.supports_mmq_q4k_wave64);

        // ARM Mali-G720 (vendor 0x13B5) — mobile/edge unified-memory GPU, subgroup=16
        let mali_g720 = sample_device(
            "Mali-G720-Immortalis MC12",
            VENDOR_ID_ARM,
            0xc801,
            VulkanDeviceType::IntegratedGpu,
            16,
            16,
            16,
            None,
            VulkanCoopMatCaps {
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        );
        assert_eq!(mali_g720.vendor, VulkanVendor::Arm);
        assert_eq!(mali_g720.vendor.as_str(), "arm");
        assert_eq!(mali_g720.intel_arch, None);
        assert!(mali_g720.is_unified_memory());
        assert_eq!(mali_g720.recommended_profile_name(), "arm-mali-vulkan");
        assert_eq!(mali_g720.architecture_tag(), "arm-mali");
        assert_eq!(mali_g720.compiled_graph_driver_tag(), "vulkan-spirv-w16");
        assert!(!mali_g720.paged_attn_default());

        // Qualcomm Adreno (vendor 0x5143) — Snapdragon / Adreno unified-memory GPU
        let adreno = sample_device(
            "Adreno (TM) 750",
            VENDOR_ID_QUALCOMM,
            0x43050a01,
            VulkanDeviceType::IntegratedGpu,
            12,
            64,
            64,
            None,
            VulkanCoopMatCaps {
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        );
        assert_eq!(adreno.vendor, VulkanVendor::Qualcomm);
        assert_eq!(adreno.vendor.as_str(), "qualcomm");
        assert_eq!(adreno.intel_arch, None);
        assert!(adreno.is_unified_memory());
        assert_eq!(adreno.recommended_profile_name(), "qualcomm-adreno-vulkan");
        assert_eq!(adreno.architecture_tag(), "qualcomm-adreno");
        assert_eq!(adreno.compiled_graph_driver_tag(), "vulkan-spirv-w64");
        assert!(!adreno.paged_attn_default());

        // AMD Radeon 780M (vendor 0x1002) — Phoenix RDNA3 APU
        let radeon_780m = sample_device(
            "AMD Radeon 780M (RADV PHOENIX)",
            VENDOR_ID_AMD,
            0x15bf,
            VulkanDeviceType::IntegratedGpu,
            16,
            64,
            64,
            None,
            amd_caps,
        );
        assert_eq!(radeon_780m.vendor, VulkanVendor::Amd);
        assert_eq!(radeon_780m.intel_arch, None);
        assert!(radeon_780m.is_unified_memory());
        assert_eq!(
            radeon_780m.recommended_profile_name(),
            "amd-radeon-apu-vulkan"
        );
        assert_eq!(radeon_780m.architecture_tag(), "amd-rdna-w64");
        assert!(!radeon_780m.paged_attn_default());

        // Apple Silicon over MoltenVK (vendor 0x106B)
        let apple = sample_device(
            "Apple M4 Max",
            VENDOR_ID_APPLE,
            0x0000,
            VulkanDeviceType::Other,
            64,
            32,
            32,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(apple.vendor, VulkanVendor::Apple);
        assert!(apple.is_unified_memory());
        assert_eq!(apple.recommended_profile_name(), "apple-silicon-vulkan");

        // Unknown vendor must fall back to vulkan-generic, NEVER intel-arc-xe2-vulkan
        let unknown = sample_device(
            "Mystery Edge GPU",
            0xffff,
            0x0001,
            VulkanDeviceType::IntegratedGpu,
            8,
            32,
            32,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(unknown.vendor, VulkanVendor::Other(0xffff));
        assert_eq!(unknown.recommended_profile_name(), "vulkan-generic");
        assert_eq!(unknown.architecture_tag(), "vulkan-generic");

        // Mesa PanVK / Panfrost / Immortalis & Turnip / Freedreno name-based classification
        // works with both standard vendor IDs and unknown/zero wrapper vendor IDs.
        let panvk_mali = sample_device(
            "Mali-G720 (PanVK)",
            VENDOR_ID_ARM,
            0xc801,
            VulkanDeviceType::IntegratedGpu,
            16,
            16,
            16,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(panvk_mali.vendor, VulkanVendor::Arm);
        assert_eq!(panvk_mali.recommended_profile_name(), "arm-mali-vulkan");
        assert_eq!(panvk_mali.architecture_tag(), "arm-mali");

        let immortalis = sample_device(
            "Immortalis-G720 (PanVK)",
            0,
            0,
            VulkanDeviceType::IntegratedGpu,
            16,
            16,
            16,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(immortalis.vendor, VulkanVendor::Arm);
        assert_eq!(immortalis.recommended_profile_name(), "arm-mali-vulkan");
        assert_eq!(immortalis.architecture_tag(), "arm-mali");

        let panfrost_fallback = sample_device(
            "Panfrost G720",
            0,
            0,
            VulkanDeviceType::VirtualGpu,
            8,
            16,
            16,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(panfrost_fallback.vendor, VulkanVendor::Arm);
        assert!(panfrost_fallback.is_unified_memory());
        assert_eq!(
            panfrost_fallback.recommended_profile_name(),
            "arm-mali-vulkan"
        );

        let turnip_adreno = sample_device(
            "Turnip Adreno (TM) 740",
            VENDOR_ID_QUALCOMM,
            0x43050a01,
            VulkanDeviceType::IntegratedGpu,
            12,
            64,
            64,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(turnip_adreno.vendor, VulkanVendor::Qualcomm);
        assert_eq!(
            turnip_adreno.recommended_profile_name(),
            "qualcomm-adreno-vulkan"
        );
        assert_eq!(turnip_adreno.architecture_tag(), "qualcomm-adreno");

        let freedreno_fallback = sample_device(
            "Freedreno X1-85",
            0,
            0,
            VulkanDeviceType::Other,
            16,
            64,
            64,
            None,
            VulkanCoopMatCaps::default(),
        );
        assert_eq!(freedreno_fallback.vendor, VulkanVendor::Qualcomm);
        assert!(freedreno_fallback.is_unified_memory());
        assert_eq!(
            freedreno_fallback.recommended_profile_name(),
            "qualcomm-adreno-vulkan"
        );
        assert_eq!(freedreno_fallback.architecture_tag(), "qualcomm-adreno");

        let radv_fallback = sample_device(
            "AMD Radeon 780M (RADV PHOENIX)",
            0,
            0,
            VulkanDeviceType::IntegratedGpu,
            16,
            64,
            64,
            None,
            amd_caps,
        );
        assert_eq!(radv_fallback.vendor, VulkanVendor::Amd);
        assert_eq!(
            radv_fallback.recommended_profile_name(),
            "amd-radeon-apu-vulkan"
        );
    }
}

#[cfg(test)]
mod console_handheld_tests {
    use super::*;

    #[test]
    fn rdna2_console_and_rdna35_handheld_profiles() {
        let rdna2_console = VulkanDeviceInfo {
            ordinal: 0,
            name: "AMD Radeon Graphics (RADV CYAN_SKILLFISH2)".into(),
            vendor_id: VENDOR_ID_AMD,
            device_id: 0x13FE,
            vendor: VulkanVendor::Amd,
            intel_arch: None,
            device_type: VulkanDeviceType::IntegratedGpu,
            api_version_major: 1,
            api_version_minor: 4,
            api_version_patch: 0,
            device_local_bytes: 16 * GIB,
            available_memory_bytes: Some(14 * GIB),
            has_memory_budget: true,
            subgroup_size: 64,
            native_subgroup_size: 64,
            required_subgroup_size: None,
            coopmat: VulkanCoopMatCaps::default(),
            supports_mmq_q4k_wave64: false,
        };
        assert!(rdna2_console.is_amd_gfx1013());
        assert_eq!(rdna2_console.recommended_profile_name(), "amd-rdna2-console-vulkan");
        assert_eq!(rdna2_console.recommended_prefill_chunk(), 1024);
        assert_eq!(rdna2_console.recommended_max_seqs(), 2);

        let rdna35_apu = VulkanDeviceInfo {
            ordinal: 0,
            name: "AMD Radeon 890M Graphics (RADV GFX1150)".into(),
            vendor_id: VENDOR_ID_AMD,
            device_id: 0x150E,
            vendor: VulkanVendor::Amd,
            intel_arch: None,
            device_type: VulkanDeviceType::IntegratedGpu,
            api_version_major: 1,
            api_version_minor: 4,
            api_version_patch: 0,
            device_local_bytes: 24 * GIB,
            available_memory_bytes: Some(16 * GIB),
            has_memory_budget: true,
            subgroup_size: 64,
            native_subgroup_size: 64,
            required_subgroup_size: None,
            coopmat: VulkanCoopMatCaps {
                f16_16x16x16: true,
                i8_16x16x16: true,
                active_f16_tile: Some((16, 16, 16)),
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
            supports_mmq_q4k_wave64: true,
        };
        assert!(!rdna35_apu.is_amd_gfx1013());
        assert_eq!(rdna35_apu.recommended_profile_name(), "amd-radeon-apu-vulkan");
        assert_eq!(rdna35_apu.recommended_prefill_chunk(), 2048);
        assert_eq!(rdna35_apu.recommended_max_seqs(), 4);
    }
}
