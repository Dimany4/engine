//! Vulkan quantized GEMM & `VK_KHR_cooperative_matrix` dispatch-readiness introspection.
//!
//! Surfaces the live `hanzo-ml` Vulkan matrix-core (Intel Xe2/Xe3 XMX SIMD32 16x16x16 DPAS,
//! AMD RDNA3/3.5 WMMA, NVIDIA Tensor Core MMA) and `SPV_KHR_integer_dot_product` (dp4a) capabilities
//! to quantization planners without coupling `hanzo-quant` to vendor-specific drivers.

use hanzo_ml::Device;
use serde::{Deserialize, Serialize};

use crate::IsqType;

/// Active quantized prefill GEMM path selected by `hanzo-ml`'s Vulkan backend for Q4_K / Q6_K.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanQuantPrefillPath {
    /// `VK_KHR_cooperative_matrix` 16x16x16 `FP16 x FP16 -> FP32` (`mul_mm_q{4,6}k_coopmat` /
    /// `bmm_coopmat_rb`): uses Intel Xe2/Xe3 XMX DPAS (with SIMD32 subgroup pinning), AMD RDNA3/3.5
    /// WMMA, or NVIDIA Tensor Cores.
    CoopMatF16,
    /// `SPV_KHR_integer_dot_product` (`OpSDotAccSat` int8 4x8, `mul_mm_q{4,6}k_tiled_dp4a`):
    /// fallback when cooperative matrix is absent or disabled (`VK_COOPMAT=0`).
    Dp4aInt8,
    /// Portable 2D tiled F32 GEMM (`mul_mm_q4k_tiled`): universal fallback on older/virtual drivers.
    TiledF32,
}

/// Snapshot of Vulkan quantization & matrix-core capabilities for a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanQuantCaps {
    /// Effective compute subgroup width (`32` on Intel Arc/Xe2/Xe3 pinned via
    /// `VK_EXT_subgroup_size_control` or NVIDIA; `64` on AMD Wave64).
    pub subgroup_size: u32,
    /// Native driver-reported subgroup width prior to pinning (`16` on Intel Xe2/Xe3, `8` on Alchemist).
    pub native_subgroup_size: u32,
    /// Pinned `requiredSubgroupSize`, if active (`Some(32)` on Intel Arc / Core Ultra).
    pub required_subgroup_size: Option<u32>,
    /// Active `VK_KHR_cooperative_matrix` `FP16 x FP16 -> FP32` tile `(M, N, K)`, if enabled.
    pub coopmat_f16_tile: Option<(u32, u32, u32)>,
    /// `SPV_KHR_integer_dot_product` (dp4a int8 4x8) supported.
    pub int_dot8: bool,
    /// True only on Wave64 devices with `SINT8 x SINT8 -> SINT32` 16x16x16 WMMA (`mmq_q4k*`).
    /// Always `false` on Wave32 devices (Intel Arc Battlemage / Core Ultra Xe2/Xe3, NVIDIA).
    pub supports_mmq_q4k_wave64: bool,
}

impl VulkanQuantCaps {
    /// Construct from explicit hardware probe values (unit-testable without a live Vulkan driver).
    pub const fn from_probe(
        subgroup_size: u32,
        native_subgroup_size: u32,
        required_subgroup_size: Option<u32>,
        coopmat_f16_tile: Option<(u32, u32, u32)>,
        int_dot8: bool,
        supports_mmq_q4k_wave64: bool,
    ) -> Self {
        Self {
            subgroup_size,
            native_subgroup_size,
            required_subgroup_size,
            coopmat_f16_tile,
            int_dot8,
            supports_mmq_q4k_wave64,
        }
    }

    /// Query live capabilities from a [`Device::Vulkan`] handle; returns `None` on non-Vulkan devices.
    #[cfg(feature = "vulkan")]
    pub fn from_device(device: &Device) -> Option<Self> {
        let Device::Vulkan(vk) = device else {
            return None;
        };
        Some(Self::from_probe(
            vk.subgroup_size(),
            vk.native_subgroup_size(),
            vk.required_subgroup_size(),
            vk.coopmat_info(),
            vk.has_int_dot8(),
            vk.supports_mmq_q4k_wave64(),
        ))
    }

    /// Non-Vulkan build stub: always returns `None`.
    #[cfg(not(feature = "vulkan"))]
    pub fn from_device(_device: &Device) -> Option<Self> {
        None
    }

    /// True when the device has an active 16x16x16 FP16 cooperative-matrix path on a 32/64-lane subgroup.
    pub const fn has_coopmat_f16_16x16x16(&self) -> bool {
        matches!(self.subgroup_size, 32 | 64)
            && matches!(self.coopmat_f16_tile, Some((16, 16, 16)))
    }

    /// Resolve the quantized prefill GEMM kernel path used for Q4_K / Q6_K matrices.
    pub const fn recommended_prefill_path(&self) -> VulkanQuantPrefillPath {
        if self.has_coopmat_f16_16x16x16() {
            VulkanQuantPrefillPath::CoopMatF16
        } else if self.int_dot8 {
            VulkanQuantPrefillPath::Dp4aInt8
        } else {
            VulkanQuantPrefillPath::TiledF32
        }
    }

    /// Recommended default in-situ quantization format for Vulkan GPUs.
    ///
    /// Q4K has both fused `VK_KHR_cooperative_matrix` prefill (`mul_mm_q4k_coopmat`), dp4a prefill
    /// (`mul_mm_q4k_tiled_dp4a`), subgroup-reduced decode matvec (`mul_mat_vec_q4k_cm`/`_sg`), and
    /// resident-VRAM indexed MoE dispatch in `hanzo-ml`.
    pub const fn recommended_isq_type(&self) -> IsqType {
        IsqType::Q4K
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intel_xe2_battlemage_uses_f16_coopmat_never_wave64_mmq() {
        let b60 = VulkanQuantCaps::from_probe(32, 16, Some(32), Some((16, 16, 16)), true, false);
        assert!(b60.has_coopmat_f16_16x16x16());
        assert!(!b60.supports_mmq_q4k_wave64);
        assert_eq!(
            b60.recommended_prefill_path(),
            VulkanQuantPrefillPath::CoopMatF16
        );
        assert_eq!(b60.recommended_isq_type(), IsqType::Q4K);
    }

    #[test]
    fn unpinned_simd16_intel_falls_back_cleanly_to_dp4a_or_tiled_f32() {
        let unpinned = VulkanQuantCaps::from_probe(16, 16, None, Some((8, 16, 16)), true, false);
        assert!(!unpinned.has_coopmat_f16_16x16x16());
        assert_eq!(
            unpinned.recommended_prefill_path(),
            VulkanQuantPrefillPath::Dp4aInt8
        );

        let basic = VulkanQuantCaps::from_probe(16, 16, None, None, false, false);
        assert_eq!(
            basic.recommended_prefill_path(),
            VulkanQuantPrefillPath::TiledF32
        );
    }

    #[test]
    fn amd_rdna35_wave64_preserves_coopmat_and_wave64_mmq() {
        let strix = VulkanQuantCaps::from_probe(64, 64, None, Some((16, 16, 16)), true, true);
        assert!(strix.has_coopmat_f16_16x16x16());
        assert!(strix.supports_mmq_q4k_wave64);
        assert_eq!(
            strix.recommended_prefill_path(),
            VulkanQuantPrefillPath::CoopMatF16
        );
    }

    #[test]
    fn cpu_device_returns_none_for_vulkan_quant_caps() {
        assert_eq!(VulkanQuantCaps::from_device(&Device::Cpu), None);
    }
}
