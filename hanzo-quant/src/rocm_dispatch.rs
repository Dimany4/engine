//! Pure algebraic AMD ROCm / Instinct GPU capability and kernel-dispatch model for `hanzo-quant`.
//!
//! Covers datacenter AMD Instinct CDNA generations (`CDNA2 gfx90a`, `CDNA3 gfx942`,
//! `CDNA4 gfx950`) and consumer/workstation RDNA generations (`RDNA3 gfx110x`,
//! `RDNA3.5 gfx115x` Strix Point/Halo, `RDNA4 gfx120x`).
//!
//! Hardware capability readiness (`supports_fp8_mfma`, `supports_mxfp4_mfma`,
//! `supports_bf16_mfma`) is deliberately separated from [`RocmCompiledKernels`], which records
//! only the HIP / rocBLAS kernels actually compiled and linked into this binary. When a
//! hardware-capable target does not yet have a compiled specialized HIP kernel (for example
//! CDNA4 MXFP4 MFMA or CDNA3/4 FP8 MFMA), [`select_rocm_plan`] falls back cleanly to a
//! compiled rocBLAS BF16/F16/F32 dequantize path rather than dispatching an unimplemented op.

use serde::{Deserialize, Serialize};

use crate::dispatch::GemmShape;

/// Minimum row count `M` where native block-FP8 MFMA tile reuse beats scalar/rocBLASLt paths.
pub const ROCM_BLOCK_FP8_MFMA_MIN_ROWS: usize = 2;

/// Minimum inner dimension `K` required by CDNA4 `gfx950` scaled MXFP4 MFMA (`16x16x128` / block-32).
pub const ROCM_MXFP4_MFMA_MIN_K: usize = 32;

/// AMD ROCm GPU microarchitecture generations covered by `hanzo-quant` dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RocmArch {
    /// CDNA2 datacenter (`gfx90a`: Instinct MI210, MI250, MI250X). Wave64, native BF16/FP16 MFMA.
    Cdna2,
    /// CDNA3 datacenter (`gfx942`: Instinct MI300X, MI300A, MI325X). Wave64, native FP8 + BF16 MFMA.
    Cdna3,
    /// CDNA4 datacenter (`gfx950`: Instinct MI350X, MI355X). Wave64, native MXFP4/FP6/FP8 + BF16 MFMA.
    Cdna4,
    /// RDNA3 (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`: RX 7900 XTX/XT, W7900, Phoenix). Wave32, FP16 WMMA.
    Rdna3,
    /// RDNA3.5 (`gfx1150`, `gfx1151`: Ryzen AI Max / Strix Halo Radeon 8060S, Strix Point). Wave32, FP16 WMMA.
    Rdna35,
    /// RDNA4 (`gfx1200`, `gfx1201`: RX 9070 / RX 9070 XT). Wave32, FP8 + FP16 WMMA.
    Rdna4,
    /// Unclassified or older AMDGPU target (e.g. `gfx908`, `gfx1030`).
    Other(String),
}

impl RocmArch {
    /// Parse a HIP `gcnArchName` or offload target string such as
    /// `"gfx942:sramecc+:xnack-"`, `"gfx950"`, `"gfx90a"`, `"gfx1151"`, or `"gfx1201"`.
    pub fn from_gcn_arch_name(raw: &str) -> Self {
        let base = strip_gcn_target_features(raw);
        match base.as_str() {
            "gfx90a" => Self::Cdna2,
            "gfx940" | "gfx941" | "gfx942" => Self::Cdna3,
            "gfx950" => Self::Cdna4,
            "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" => Self::Rdna3,
            "gfx1150" | "gfx1151" | "gfx1152" | "gfx1153" => Self::Rdna35,
            "gfx1200" | "gfx1201" => Self::Rdna4,
            _ => Self::Other(base),
        }
    }

    /// Parse a Linux KFD `gfx_target_version` integer (`major * 10000 + minor * 100 + stepping`),
    /// such as `90010` (`gfx90a`), `90402` (`gfx942`), `90500` (`gfx950`), `110501` (`gfx1151`),
    /// or `120001` (`gfx1201`).
    pub fn from_kfd_gfx_target_version(version: u32) -> Self {
        match kfd_gfx_target_version_to_name(version) {
            Some(name) => Self::from_gcn_arch_name(&name),
            None => Self::Other(format!("gfx_unknown_{version}")),
        }
    }

    /// Canonical representative `--offload-arch` target string for this generation.
    pub fn canonical_gfx_target(&self) -> &str {
        match self {
            Self::Cdna2 => "gfx90a",
            Self::Cdna3 => "gfx942",
            Self::Cdna4 => "gfx950",
            Self::Rdna3 => "gfx1100",
            Self::Rdna35 => "gfx1151",
            Self::Rdna4 => "gfx1201",
            Self::Other(s) => s.as_str(),
        }
    }

    /// Short human-readable architecture family name (used in startup banners and `/health`).
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::Cdna2 => "CDNA2",
            Self::Cdna3 => "CDNA3",
            Self::Cdna4 => "CDNA4",
            Self::Rdna3 => "RDNA3",
            Self::Rdna35 => "RDNA3.5",
            Self::Rdna4 => "RDNA4",
            Self::Other(_) => "ROCm",
        }
    }

    /// Returns `true` for AMD Instinct datacenter CDNA architectures (`CDNA2`, `CDNA3`, `CDNA4`).
    pub const fn is_cdna(&self) -> bool {
        matches!(self, Self::Cdna2 | Self::Cdna3 | Self::Cdna4)
    }

    /// Returns `true` for AMD Radeon RDNA architectures (`RDNA3`, `RDNA3.5`, `RDNA4`).
    pub const fn is_rdna(&self) -> bool {
        matches!(self, Self::Rdna3 | Self::Rdna35 | Self::Rdna4)
    }

    /// Native hardware wavefront width: 64 lanes on CDNA2/3/4, 32 lanes on RDNA3/3.5/4.
    pub const fn wavefront_size(&self) -> u32 {
        match self {
            Self::Cdna2 | Self::Cdna3 | Self::Cdna4 => 64,
            Self::Rdna3 | Self::Rdna35 | Self::Rdna4 => 32,
            Self::Other(_) => 64,
        }
    }

    /// Hardware native FP8 matrix-core readiness:
    /// - `CDNA3` (`gfx942`) & `CDNA4` (`gfx950`): FP8 MFMA (`v_mfma_f32_*_fp8_fp8`).
    /// - `RDNA4` (`gfx120x`): FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`).
    pub const fn supports_fp8_mfma(&self) -> bool {
        matches!(self, Self::Cdna3 | Self::Cdna4 | Self::Rdna4)
    }

    /// Hardware native block-scaled MXFP4 MFMA readiness (`CDNA4` `gfx950` only:
    /// `v_mfma_scale_f32_16x16x128_f8f6f4`).
    pub const fn supports_mxfp4_mfma(&self) -> bool {
        matches!(self, Self::Cdna4)
    }

    /// Hardware native BF16 MFMA readiness (`CDNA2`, `CDNA3`, `CDNA4`).
    pub const fn supports_bf16_mfma(&self) -> bool {
        matches!(self, Self::Cdna2 | Self::Cdna3 | Self::Cdna4)
    }

    /// Hardware native FP16 WMMA readiness (`RDNA3`, `RDNA3.5`, `RDNA4`).
    pub const fn supports_wmma_f16(&self) -> bool {
        matches!(self, Self::Rdna3 | Self::Rdna35 | Self::Rdna4)
    }

    /// Plan-cache driver capability tag for `hanzo-engine`'s compiled graph runtime.
    pub const fn compiled_graph_tag(&self) -> &'static str {
        match self {
            Self::Cdna4 => "rocm-cdna4-w64",
            Self::Cdna3 => "rocm-cdna3-w64",
            Self::Cdna2 => "rocm-cdna2-w64",
            Self::Rdna4 => "rocm-rdna4-w32",
            Self::Rdna35 => "rocm-rdna35-w32",
            Self::Rdna3 => "rocm-rdna3-w32",
            Self::Other(_) => "rocm-hip-w64",
        }
    }
}

/// Strip `:sramecc+:xnack-` target feature suffixes and normalize a `gcnArchName` to lowercase.
pub fn strip_gcn_target_features(raw: &str) -> String {
    raw.trim()
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Convert a Linux KFD `gfx_target_version` integer (`major * 10000 + minor * 100 + stepping`)
/// into a canonical `gfx<major><minor><stepping>` target string (using hex digits for minor and
/// stepping so `90010` formats as `"gfx90a"`, `90402` as `"gfx942"`, `90500` as `"gfx950"`,
/// `110501` as `"gfx1151"`, and `120001` as `"gfx1201"`).
pub fn kfd_gfx_target_version_to_name(version: u32) -> Option<String> {
    if version == 0 {
        return None;
    }
    let major = version / 10_000;
    let minor = (version / 100) % 100;
    let stepping = version % 100;
    if major == 0 {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{stepping:x}"))
}

/// Classify whether an AMD ROCm device is a unified-memory APU (CPU + GPU sharing one physical
/// memory pool) vs a discrete VRAM / HBM accelerator.
///
/// - `MI300A` (`gfx942` APU) and Strix Point / Strix Halo (`gfx1150`/`gfx1151`) are unified APUs.
/// - Discrete Instinct HBM cards (`MI210`, `MI250`, `MI250X`, `MI300X`, `MI325X`, `MI350X`,
///   `MI355X`) and discrete Radeon cards (`RX 7900 XTX`, `RX 9070 XT`, `W7900`) are discrete.
pub fn classify_rocm_is_unified_apu(
    arch: &RocmArch,
    gcn_arch_base: &str,
    device_name: &str,
    hip_integrated: Option<bool>,
) -> bool {
    let lower = device_name.to_ascii_lowercase();

    // Explicit discrete Instinct HBM SKUs are never unified APUs, even under virtualization/VF.
    if lower.contains("mi355")
        || lower.contains("mi350")
        || lower.contains("mi325")
        || lower.contains("mi300x")
        || lower.contains("mi250")
        || lower.contains("mi210")
    {
        return false;
    }

    // Explicit unified APUs: Instinct MI300A (CDNA3 APU) and Ryzen AI Strix Point/Halo (RDNA3.5).
    if lower.contains("mi300a")
        || matches!(arch, RocmArch::Rdna35)
        || matches!(
            gcn_arch_base,
            "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152" | "gfx1153"
        )
        || lower.contains("strix")
        || lower.contains("8060s")
        || lower.contains("8050s")
        || lower.contains("890m")
        || lower.contains("880m")
        || lower.contains("780m")
    {
        return true;
    }

    // Fall back to HIP's `hipDeviceProp_t::integrated` flag when available.
    hip_integrated.unwrap_or(false)
}

/// Hardware capabilities of a single AMD ROCm GPU.
///
/// Pure data struct with no HIP runtime dependency so every AMD Instinct & Radeon generation
/// can be unit-tested on any host OS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmGpuCaps {
    pub arch: RocmArch,
    pub gcn_arch_name: String,
    pub device_name: String,
    /// Native wavefront width (`64` for CDNA2/3/4, `32` for RDNA3/3.5/4).
    pub wavefront_size: u32,
    /// Total HBM / VRAM / unified aperture capacity in bytes.
    pub vram_bytes: u64,
    /// `true` for unified-memory APUs (`MI300A`, `Strix Halo` `gfx1150`/`gfx1151`);
    /// `false` for discrete HBM Instinct (`MI210`/`MI250X`/`MI300X`/`MI325X`/`MI350X`/`MI355X`)
    /// and discrete Radeon cards.
    pub is_unified_apu: bool,
    /// Hardware readiness for native FP8 matrix instructions (CDNA3 `gfx942`, CDNA4 `gfx950`, RDNA4 `gfx120x`).
    pub supports_fp8_mfma: bool,
    /// Hardware readiness for native MXFP4 matrix instructions (CDNA4 `gfx950`).
    pub supports_mxfp4_mfma: bool,
    /// Hardware readiness for native BF16 MFMA instructions (CDNA2 `gfx90a`, CDNA3 `gfx942`, CDNA4 `gfx950`).
    pub supports_bf16_mfma: bool,
}

impl RocmGpuCaps {
    /// Construct [`RocmGpuCaps`] deterministically from raw device metadata.
    pub fn from_device(
        gcn_arch_name: &str,
        device_name: &str,
        vram_bytes: u64,
        wavefront_size: Option<u32>,
        hip_integrated: Option<bool>,
    ) -> Self {
        let base = strip_gcn_target_features(gcn_arch_name);
        let arch = RocmArch::from_gcn_arch_name(&base);
        let is_unified_apu =
            classify_rocm_is_unified_apu(&arch, &base, device_name, hip_integrated);
        let wave = match wavefront_size {
            Some(32 | 64) => wavefront_size.unwrap(),
            _ => arch.wavefront_size(),
        };
        Self {
            supports_fp8_mfma: arch.supports_fp8_mfma(),
            supports_mxfp4_mfma: arch.supports_mxfp4_mfma(),
            supports_bf16_mfma: arch.supports_bf16_mfma(),
            wavefront_size: wave,
            vram_bytes,
            is_unified_apu,
            arch,
            gcn_arch_name: gcn_arch_name.trim().to_string(),
            device_name: device_name.trim().to_string(),
        }
    }

    /// Reference hardware profile for AMD Instinct MI355X (`CDNA4 gfx950`, 288 GiB HBM3E).
    pub fn mi355x() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx950",
            "AMD Instinct MI355X",
            288 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Instinct MI350X (`CDNA4 gfx950`, 288 GiB HBM3E).
    pub fn mi350x() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx950",
            "AMD Instinct MI350X",
            288 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Instinct MI325X (`CDNA3 gfx942`, 256 GiB HBM3E).
    pub fn mi325x() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx942:sramecc+:xnack-",
            "AMD Instinct MI325X",
            256 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Instinct MI300X (`CDNA3 gfx942`, 192 GiB HBM3).
    pub fn mi300x() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx942:sramecc+:xnack-",
            "AMD Instinct MI300X",
            192 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Instinct MI300A (`CDNA3 gfx942` unified APU, 128 GiB HBM3).
    pub fn mi300a() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx942:sramecc+:xnack-",
            "AMD Instinct MI300A",
            128 * GIB,
            Some(64),
            Some(true),
        )
    }

    /// Reference hardware profile for AMD Instinct MI250X (`CDNA2 gfx90a`, 64 GiB HBM2e per GCD).
    pub fn mi250x() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx90a:sramecc+:xnack-",
            "AMD Instinct MI250X",
            64 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Instinct MI210 (`CDNA2 gfx90a`, 64 GiB HBM2e).
    pub fn mi210() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx90a:sramecc+:xnack-",
            "AMD Instinct MI210",
            64 * GIB,
            Some(64),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Strix Halo Radeon 8060S (`RDNA3.5 gfx1151` unified APU).
    pub fn strix_halo() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx1151",
            "AMD Radeon 8060S Graphics",
            128 * GIB,
            Some(32),
            Some(true),
        )
    }

    /// Reference hardware profile for AMD Radeon RX 9070 XT (`RDNA4 gfx1201`, 16 GiB GDDR6).
    pub fn rx_9070_xt() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx1201",
            "AMD Radeon RX 9070 XT",
            16 * GIB,
            Some(32),
            Some(false),
        )
    }

    /// Reference hardware profile for AMD Radeon RX 7900 XTX (`RDNA3 gfx1100`, 24 GiB GDDR6).
    pub fn rx_7900_xtx() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self::from_device(
            "gfx1100",
            "AMD Radeon RX 7900 XTX",
            24 * GIB,
            Some(32),
            Some(false),
        )
    }
}

/// Compile-time inventory of ROCm/HIP kernels actually compiled and linked into this binary.
///
/// Explicitly separates *compiled kernels* from hardware capability flags in [`RocmGpuCaps`].
/// Specialized FP8 MFMA, rocBLASLt FP8, and CDNA4 MXFP4 MFMA kernels remain `false` in
/// [`Self::current()`] until their HIP / rocBLASLt FFI implementations are compiled and linked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RocmCompiledKernels {
    /// Standard rocBLAS dense GEMM (F32 / F16) via `hanzo-ml/rocm`.
    pub hip_rocblas: bool,
    /// Native rocBLAS BF16 MFMA GEMM (CDNA2/3/4) via `hanzo-ml/rocm`.
    pub hip_bf16_mfma: bool,
    /// Native rocBLAS / HIP FP16 WMMA GEMM (RDNA3/3.5/4) via `hanzo-ml/rocm`.
    pub hip_wmma_f16: bool,
    /// Compiled HIP GGUF quantized matmul / MMQ kernels (`hanzo-ml/rocm`).
    pub hip_gguf_mmq: bool,
    /// Compiled rocBLASLt FP8 GEMM FFI (not yet wired in `hanzo-quant`; `false` in `current()`).
    pub hip_rocblaslt_fp8: bool,
    /// Compiled custom FP8 MFMA / RDNA4 FP8 WMMA HIP kernel (not yet wired; `false` in `current()`).
    pub hip_fp8_mfma: bool,
    /// Compiled custom CDNA4 `gfx950` MXFP4 MFMA HIP kernel (not yet wired; `false` in `current()`).
    pub hip_mxfp4_mfma: bool,
}

impl RocmCompiledKernels {
    /// Honest compile-time inventory for the current binary.
    pub const fn current() -> Self {
        let rocm = cfg!(feature = "rocm");
        Self {
            hip_rocblas: rocm,
            hip_bf16_mfma: rocm,
            hip_wmma_f16: rocm,
            hip_gguf_mmq: rocm,
            // Hardware capability flags (`supports_fp8_mfma`, `supports_mxfp4_mfma`) are
            // tracked independently on `RocmGpuCaps`; these stay `false` until dedicated
            // HIP / rocBLASLt FFI kernels are compiled and linked.
            hip_rocblaslt_fp8: false,
            hip_fp8_mfma: false,
            hip_mxfp4_mfma: false,
        }
    }

    /// Full-kernel inventory for testing ideal dispatch plans across every AMD generation.
    pub const fn all_enabled() -> Self {
        Self {
            hip_rocblas: true,
            hip_bf16_mfma: true,
            hip_wmma_f16: true,
            hip_gguf_mmq: true,
            hip_rocblaslt_fp8: true,
            hip_fp8_mfma: true,
            hip_mxfp4_mfma: true,
        }
    }
}

/// Quantized / dense linear operation class dispatched by [`select_rocm_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmQuantOp {
    /// Block-scaled MXFP4 dense linear (`E2M1` + `E8M0` per-32 scales).
    Mxfp4Dense,
    /// Blockwise FP8 (`128x128` weight scales, `1x128` activation scales).
    BlockFp8Dense,
    /// Per-tensor / per-channel scalar FP8 (`E4M3`).
    ScalarFp8,
    /// GGUF quantized matmul / MMQ (`Q4_K`, `Q6_K`, `Q8_0`, etc.).
    GgufMmq,
    /// Dense BF16 linear projection.
    DenseBf16,
}

/// Concrete ROCm/HIP kernel plan selected by [`select_rocm_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmKernelPlan {
    /// CDNA4 `gfx950` native block-scaled MXFP4 MFMA (`v_mfma_scale_f32_16x16x128_f8f6f4`).
    Mxfp4Mfma,
    /// Native FP8 matrix core kernel (CDNA3 `gfx942` / CDNA4 `gfx950` MFMA or RDNA4 `gfx120x` WMMA).
    Fp8Mfma,
    /// rocBLASLt native FP8 GEMM (CDNA3 / CDNA4 / RDNA4).
    RocblasLtFp8,
    /// Native CDNA2/3/4 BF16 MFMA GEMM via rocBLAS.
    Bf16Mfma,
    /// Native RDNA3/3.5/4 FP16 WMMA GEMM via rocBLAS/HIP.
    WmmaF16,
    /// Wave64 GGUF quantized MMQ kernel (CDNA2/3/4).
    GgufMmqW64,
    /// Wave32 GGUF quantized MMQ kernel (RDNA3/3.5/4).
    GgufMmqW32,
    /// Fallback: dequantize weights to BF16 and execute via CDNA BF16 MFMA rocBLAS.
    DequantRocblasBf16,
    /// Fallback: dequantize weights to FP16 and execute via rocBLAS / WMMA FP16.
    DequantRocblasF16,
    /// Portable fallback: dequantize to FP32 and execute via rocBLAS/host fallback.
    DequantRocblasF32,
}

impl RocmKernelPlan {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4Mfma => "rocm_mxfp4_mfma",
            Self::Fp8Mfma => "rocm_fp8_mfma",
            Self::RocblasLtFp8 => "rocm_rocblaslt_fp8",
            Self::Bf16Mfma => "rocm_bf16_mfma",
            Self::WmmaF16 => "rocm_wmma_f16",
            Self::GgufMmqW64 => "rocm_gguf_mmq_w64",
            Self::GgufMmqW32 => "rocm_gguf_mmq_w32",
            Self::DequantRocblasBf16 => "rocm_dequant_rocblas_bf16",
            Self::DequantRocblasF16 => "rocm_dequant_rocblas_f16",
            Self::DequantRocblasF32 => "rocm_dequant_rocblas_f32",
        }
    }

    /// Returns `true` when this plan executes in native quantized/matrix-core format without
    /// upcasting quantized weights to a wider float buffer first.
    pub const fn is_native_quant_or_matrix(self) -> bool {
        !matches!(
            self,
            Self::DequantRocblasBf16 | Self::DequantRocblasF16 | Self::DequantRocblasF32
        )
    }
}

fn dequant_fallback(caps: &RocmGpuCaps, compiled: &RocmCompiledKernels) -> RocmKernelPlan {
    if caps.supports_bf16_mfma && compiled.hip_bf16_mfma {
        RocmKernelPlan::DequantRocblasBf16
    } else if compiled.hip_wmma_f16 || compiled.hip_rocblas {
        RocmKernelPlan::DequantRocblasF16
    } else {
        RocmKernelPlan::DequantRocblasF32
    }
}

/// Pure, total, side-effect-free ROCm kernel selection for `(caps, compiled, op, shape)`.
///
/// Guarantees that every selected plan is both hardware-supported on `caps` AND present in
/// `compiled`. When specialized FP8/MXFP4 kernels are not compiled into the binary, this cleanly
/// selects the fastest compiled rocBLAS BF16 (CDNA) / F16 (RDNA) / F32 fallback.
pub fn select_rocm_plan(
    caps: &RocmGpuCaps,
    compiled: &RocmCompiledKernels,
    op: RocmQuantOp,
    shape: GemmShape,
) -> RocmKernelPlan {
    match op {
        RocmQuantOp::Mxfp4Dense => {
            if caps.supports_mxfp4_mfma
                && compiled.hip_mxfp4_mfma
                && shape.m >= 1
                && shape.k >= ROCM_MXFP4_MFMA_MIN_K
            {
                RocmKernelPlan::Mxfp4Mfma
            } else {
                dequant_fallback(caps, compiled)
            }
        }
        RocmQuantOp::BlockFp8Dense => {
            if caps.supports_fp8_mfma {
                if compiled.hip_fp8_mfma && shape.m >= ROCM_BLOCK_FP8_MFMA_MIN_ROWS {
                    return RocmKernelPlan::Fp8Mfma;
                }
                if compiled.hip_rocblaslt_fp8 {
                    return RocmKernelPlan::RocblasLtFp8;
                }
                if compiled.hip_fp8_mfma {
                    return RocmKernelPlan::Fp8Mfma;
                }
            }
            dequant_fallback(caps, compiled)
        }
        RocmQuantOp::ScalarFp8 => {
            if caps.supports_fp8_mfma {
                if compiled.hip_rocblaslt_fp8 {
                    return RocmKernelPlan::RocblasLtFp8;
                }
                if compiled.hip_fp8_mfma {
                    return RocmKernelPlan::Fp8Mfma;
                }
            }
            dequant_fallback(caps, compiled)
        }
        RocmQuantOp::GgufMmq => {
            if compiled.hip_gguf_mmq {
                if caps.wavefront_size == 64 {
                    RocmKernelPlan::GgufMmqW64
                } else {
                    RocmKernelPlan::GgufMmqW32
                }
            } else {
                dequant_fallback(caps, compiled)
            }
        }
        RocmQuantOp::DenseBf16 => {
            if caps.supports_bf16_mfma && compiled.hip_bf16_mfma {
                RocmKernelPlan::Bf16Mfma
            } else if caps.arch.supports_wmma_f16() && compiled.hip_wmma_f16 {
                RocmKernelPlan::WmmaF16
            } else if compiled.hip_rocblas {
                RocmKernelPlan::DequantRocblasF16
            } else {
                RocmKernelPlan::DequantRocblasF32
            }
        }
    }
}

/// Select the ROCm kernel plan against the actual compiled kernel inventory of this binary.
pub fn select_rocm_plan_current(
    caps: &RocmGpuCaps,
    op: RocmQuantOp,
    shape: GemmShape,
) -> RocmKernelPlan {
    let compiled = RocmCompiledKernels::current();
    select_rocm_plan(caps, &compiled, op, shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_gcn_arch_names_and_feature_suffixes() {
        assert_eq!(RocmArch::from_gcn_arch_name("gfx90a"), RocmArch::Cdna2);
        assert_eq!(
            RocmArch::from_gcn_arch_name("gfx90a:sramecc+:xnack-"),
            RocmArch::Cdna2
        );
        assert_eq!(RocmArch::from_gcn_arch_name("gfx942"), RocmArch::Cdna3);
        assert_eq!(
            RocmArch::from_gcn_arch_name("GFX942:sramecc+:xnack-"),
            RocmArch::Cdna3
        );
        assert_eq!(RocmArch::from_gcn_arch_name("gfx950"), RocmArch::Cdna4);
        assert_eq!(
            RocmArch::from_gcn_arch_name("gfx950:sramecc+:xnack-"),
            RocmArch::Cdna4
        );
        for rdna3 in ["gfx1100", "gfx1101", "gfx1102", "gfx1103"] {
            assert_eq!(RocmArch::from_gcn_arch_name(rdna3), RocmArch::Rdna3);
        }
        for rdna35 in ["gfx1150", "gfx1151"] {
            assert_eq!(RocmArch::from_gcn_arch_name(rdna35), RocmArch::Rdna35);
        }
        for rdna4 in ["gfx1200", "gfx1201"] {
            assert_eq!(RocmArch::from_gcn_arch_name(rdna4), RocmArch::Rdna4);
        }
        assert_eq!(
            RocmArch::from_gcn_arch_name("gfx908:sramecc+"),
            RocmArch::Other("gfx908".to_string())
        );
    }

    #[test]
    fn parses_kfd_gfx_target_versions() {
        assert_eq!(
            kfd_gfx_target_version_to_name(90_010).as_deref(),
            Some("gfx90a")
        );
        assert_eq!(
            kfd_gfx_target_version_to_name(90_402).as_deref(),
            Some("gfx942")
        );
        assert_eq!(
            kfd_gfx_target_version_to_name(90_500).as_deref(),
            Some("gfx950")
        );
        assert_eq!(
            kfd_gfx_target_version_to_name(110_000).as_deref(),
            Some("gfx1100")
        );
        assert_eq!(
            kfd_gfx_target_version_to_name(110_501).as_deref(),
            Some("gfx1151")
        );
        assert_eq!(
            kfd_gfx_target_version_to_name(120_001).as_deref(),
            Some("gfx1201")
        );
        assert_eq!(kfd_gfx_target_version_to_name(0), None);

        assert_eq!(
            RocmArch::from_kfd_gfx_target_version(90_010),
            RocmArch::Cdna2
        );
        assert_eq!(
            RocmArch::from_kfd_gfx_target_version(90_402),
            RocmArch::Cdna3
        );
        assert_eq!(
            RocmArch::from_kfd_gfx_target_version(90_500),
            RocmArch::Cdna4
        );
        assert_eq!(
            RocmArch::from_kfd_gfx_target_version(110_501),
            RocmArch::Rdna35
        );
        assert_eq!(
            RocmArch::from_kfd_gfx_target_version(120_001),
            RocmArch::Rdna4
        );
    }

    #[test]
    fn gpu_caps_cover_every_instinct_and_radeon_generation() {
        let mi355x = RocmGpuCaps::mi355x();
        assert_eq!(mi355x.arch, RocmArch::Cdna4);
        assert_eq!(mi355x.wavefront_size, 64);
        assert!(!mi355x.is_unified_apu);
        assert!(mi355x.supports_mxfp4_mfma);
        assert!(mi355x.supports_fp8_mfma);
        assert!(mi355x.supports_bf16_mfma);
        assert_eq!(mi355x.arch.compiled_graph_tag(), "rocm-cdna4-w64");

        let mi350x = RocmGpuCaps::mi350x();
        assert_eq!(mi350x.arch, RocmArch::Cdna4);
        assert!(!mi350x.is_unified_apu);
        assert!(mi350x.supports_mxfp4_mfma);

        let mi325x = RocmGpuCaps::mi325x();
        assert_eq!(mi325x.arch, RocmArch::Cdna3);
        assert_eq!(mi325x.wavefront_size, 64);
        assert!(!mi325x.is_unified_apu);
        assert!(!mi325x.supports_mxfp4_mfma);
        assert!(mi325x.supports_fp8_mfma);
        assert!(mi325x.supports_bf16_mfma);
        assert_eq!(mi325x.arch.compiled_graph_tag(), "rocm-cdna3-w64");

        let mi300x = RocmGpuCaps::mi300x();
        assert_eq!(mi300x.arch, RocmArch::Cdna3);
        assert!(!mi300x.is_unified_apu);
        assert!(mi300x.supports_fp8_mfma);

        let mi300a = RocmGpuCaps::mi300a();
        assert_eq!(mi300a.arch, RocmArch::Cdna3);
        assert_eq!(mi300a.wavefront_size, 64);
        assert!(mi300a.is_unified_apu);
        assert!(mi300a.supports_fp8_mfma);
        assert!(mi300a.supports_bf16_mfma);

        let mi250x = RocmGpuCaps::mi250x();
        assert_eq!(mi250x.arch, RocmArch::Cdna2);
        assert_eq!(mi250x.wavefront_size, 64);
        assert!(!mi250x.is_unified_apu);
        assert!(!mi250x.supports_fp8_mfma);
        assert!(!mi250x.supports_mxfp4_mfma);
        assert!(mi250x.supports_bf16_mfma);
        assert_eq!(mi250x.arch.compiled_graph_tag(), "rocm-cdna2-w64");

        let mi210 = RocmGpuCaps::mi210();
        assert_eq!(mi210.arch, RocmArch::Cdna2);
        assert!(!mi210.is_unified_apu);
        assert!(mi210.supports_bf16_mfma);

        let halo = RocmGpuCaps::strix_halo();
        assert_eq!(halo.arch, RocmArch::Rdna35);
        assert_eq!(halo.wavefront_size, 32);
        assert!(halo.is_unified_apu);
        assert!(!halo.supports_fp8_mfma);
        assert!(!halo.supports_mxfp4_mfma);
        assert!(!halo.supports_bf16_mfma);
        assert_eq!(halo.arch.compiled_graph_tag(), "rocm-rdna35-w32");

        let rdna4 = RocmGpuCaps::rx_9070_xt();
        assert_eq!(rdna4.arch, RocmArch::Rdna4);
        assert_eq!(rdna4.wavefront_size, 32);
        assert!(!rdna4.is_unified_apu);
        assert!(rdna4.supports_fp8_mfma);
        assert!(!rdna4.supports_mxfp4_mfma);
        assert!(!rdna4.supports_bf16_mfma);
        assert_eq!(rdna4.arch.compiled_graph_tag(), "rocm-rdna4-w32");

        let rdna3 = RocmGpuCaps::rx_7900_xtx();
        assert_eq!(rdna3.arch, RocmArch::Rdna3);
        assert_eq!(rdna3.wavefront_size, 32);
        assert!(!rdna3.is_unified_apu);
        assert!(!rdna3.supports_fp8_mfma);
        assert!(!rdna3.supports_mxfp4_mfma);
        assert!(!rdna3.supports_bf16_mfma);
        assert_eq!(rdna3.arch.compiled_graph_tag(), "rocm-rdna3-w32");
    }

    #[test]
    fn select_rocm_plan_with_full_kernels_across_all_six_amd_generations() {
        let full = RocmCompiledKernels::all_enabled();
        let decode = GemmShape::new(1, 4096, 4096);
        let prefill = GemmShape::new(128, 4096, 4096);

        // CDNA4 (MI355X / MI350X gfx950): MXFP4 MFMA + FP8 MFMA + BF16 MFMA + Wave64 MMQ
        for caps in [RocmGpuCaps::mi355x(), RocmGpuCaps::mi350x()] {
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::Mxfp4Dense, decode),
                RocmKernelPlan::Mxfp4Mfma
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::BlockFp8Dense, prefill),
                RocmKernelPlan::Fp8Mfma
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::BlockFp8Dense, decode),
                RocmKernelPlan::RocblasLtFp8
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::ScalarFp8, prefill),
                RocmKernelPlan::RocblasLtFp8
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::GgufMmq, decode),
                RocmKernelPlan::GgufMmqW64
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::DenseBf16, prefill),
                RocmKernelPlan::Bf16Mfma
            );
        }

        // CDNA3 (MI325X / MI300X / MI300A gfx942): FP8 MFMA / rocBLASLt FP8, MXFP4 falls back to BF16 MFMA
        for caps in [
            RocmGpuCaps::mi325x(),
            RocmGpuCaps::mi300x(),
            RocmGpuCaps::mi300a(),
        ] {
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::Mxfp4Dense, prefill),
                RocmKernelPlan::DequantRocblasBf16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::BlockFp8Dense, prefill),
                RocmKernelPlan::Fp8Mfma
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::ScalarFp8, decode),
                RocmKernelPlan::RocblasLtFp8
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::GgufMmq, decode),
                RocmKernelPlan::GgufMmqW64
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::DenseBf16, prefill),
                RocmKernelPlan::Bf16Mfma
            );
        }

        // CDNA2 (MI250X / MI210 gfx90a): BF16 MFMA + Wave64 MMQ; FP8/MXFP4 dequant to BF16
        for caps in [RocmGpuCaps::mi250x(), RocmGpuCaps::mi210()] {
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::Mxfp4Dense, prefill),
                RocmKernelPlan::DequantRocblasBf16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::BlockFp8Dense, prefill),
                RocmKernelPlan::DequantRocblasBf16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::ScalarFp8, decode),
                RocmKernelPlan::DequantRocblasBf16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::GgufMmq, decode),
                RocmKernelPlan::GgufMmqW64
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::DenseBf16, prefill),
                RocmKernelPlan::Bf16Mfma
            );
        }

        // RDNA4 (RX 9070 XT gfx1201): FP8 WMMA/rocBLASLt + WMMA F16 + Wave32 MMQ
        let rdna4 = RocmGpuCaps::rx_9070_xt();
        assert_eq!(
            select_rocm_plan(&rdna4, &full, RocmQuantOp::Mxfp4Dense, prefill),
            RocmKernelPlan::DequantRocblasF16
        );
        assert_eq!(
            select_rocm_plan(&rdna4, &full, RocmQuantOp::BlockFp8Dense, prefill),
            RocmKernelPlan::Fp8Mfma
        );
        assert_eq!(
            select_rocm_plan(&rdna4, &full, RocmQuantOp::ScalarFp8, decode),
            RocmKernelPlan::RocblasLtFp8
        );
        assert_eq!(
            select_rocm_plan(&rdna4, &full, RocmQuantOp::GgufMmq, decode),
            RocmKernelPlan::GgufMmqW32
        );
        assert_eq!(
            select_rocm_plan(&rdna4, &full, RocmQuantOp::DenseBf16, prefill),
            RocmKernelPlan::WmmaF16
        );

        // RDNA3.5 (Strix Halo gfx1151) & RDNA3 (RX 7900 XTX gfx1100): WMMA F16 + Wave32 MMQ
        for caps in [RocmGpuCaps::strix_halo(), RocmGpuCaps::rx_7900_xtx()] {
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::Mxfp4Dense, prefill),
                RocmKernelPlan::DequantRocblasF16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::BlockFp8Dense, prefill),
                RocmKernelPlan::DequantRocblasF16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::ScalarFp8, decode),
                RocmKernelPlan::DequantRocblasF16
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::GgufMmq, decode),
                RocmKernelPlan::GgufMmqW32
            );
            assert_eq!(
                select_rocm_plan(&caps, &full, RocmQuantOp::DenseBf16, prefill),
                RocmKernelPlan::WmmaF16
            );
        }
    }

    #[test]
    fn select_rocm_plan_falls_back_honestly_when_specialized_kernels_not_compiled() {
        // Simulate a ROCm build with rocBLAS + GGUF MMQ compiled, but no FP8/MXFP4 HIP kernels yet.
        let baseline_rocm = RocmCompiledKernels {
            hip_rocblas: true,
            hip_bf16_mfma: true,
            hip_wmma_f16: true,
            hip_gguf_mmq: true,
            hip_rocblaslt_fp8: false,
            hip_fp8_mfma: false,
            hip_mxfp4_mfma: false,
        };
        let shape = GemmShape::new(64, 4096, 4096);

        // Even though MI355X hardware supports MXFP4 and FP8 MFMA, dispatch must fall back cleanly
        // to compiled BF16 MFMA when specialized kernels are absent.
        let mi355x = RocmGpuCaps::mi355x();
        assert!(mi355x.supports_mxfp4_mfma);
        assert!(mi355x.supports_fp8_mfma);
        assert_eq!(
            select_rocm_plan(&mi355x, &baseline_rocm, RocmQuantOp::Mxfp4Dense, shape),
            RocmKernelPlan::DequantRocblasBf16
        );
        assert_eq!(
            select_rocm_plan(&mi355x, &baseline_rocm, RocmQuantOp::BlockFp8Dense, shape),
            RocmKernelPlan::DequantRocblasBf16
        );
        assert_eq!(
            select_rocm_plan(&mi355x, &baseline_rocm, RocmQuantOp::DenseBf16, shape),
            RocmKernelPlan::Bf16Mfma
        );
        assert_eq!(
            select_rocm_plan(&mi355x, &baseline_rocm, RocmQuantOp::GgufMmq, shape),
            RocmKernelPlan::GgufMmqW64
        );

        // With zero compiled ROCm kernels (non-ROCm host build), every op falls back to F32.
        let empty = RocmCompiledKernels::default();
        assert_eq!(
            select_rocm_plan(&mi355x, &empty, RocmQuantOp::Mxfp4Dense, shape),
            RocmKernelPlan::DequantRocblasF32
        );
        assert_eq!(
            select_rocm_plan(&mi355x, &empty, RocmQuantOp::GgufMmq, shape),
            RocmKernelPlan::DequantRocblasF32
        );

        // Verify `current()` never falsely advertises uncompiled FP8/MXFP4 kernels.
        let cur = RocmCompiledKernels::current();
        assert!(!cur.hip_fp8_mfma);
        assert!(!cur.hip_rocblaslt_fp8);
        assert!(!cur.hip_mxfp4_mfma);
    }
}
