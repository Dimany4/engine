//! Pure algebraic GPU capability and kernel-dispatch model for `hanzo-quant`.
//!
//! Single source of truth for:
//! - Hardware capabilities ([`GpuCaps`]) queried once per CUDA device ordinal.
//! - Compiled kernel inventory ([`CompiledKernelSet`]) captured once from `build.rs` cfg flags.
//! - Runtime env overrides ([`DispatchOverrides`]) parsed once per process.
//! - Total, side-effect-free kernel selection: [`select_plan`].

use std::sync::OnceLock;

/// Environment variable disabling CUTLASS `sm_120a`/`sm_121a` block-FP8 GEMM in favor of SIMT.
pub const ENV_DISABLE_CUTLASS_FP8: &str = "HANZO_DISABLE_CUTLASS_FP8";
/// Environment variable disabling CUTLASS `sm_120a`/`sm_121a` NVFP4 GEMM/MoE in favor of WMMA/SIMT.
pub const ENV_DISABLE_CUTLASS_NVFP4: &str = "HANZO_DISABLE_CUTLASS_NVFP4";
/// Opt-in env variable enabling the CPU int8/dp4a reference path for MXFP4 (`MXFP4_DP4A=1`).
pub const ENV_MXFP4_DP4A: &str = "MXFP4_DP4A";

/// Minimum row count `M` to dispatch CUTLASS `sm_12x` block-FP8 GEMM.
///
/// At `M == 1`, `w8a8_warp` streams weights once at memory-bandwidth ceiling (~228 GB/s on GB10,
/// beating CUTLASS `SwapAb` by 7–8% on large projections); for `M >= 2`, CUTLASS reuses weight
/// tiles across rows for 2x–110x speedups.
pub const BLOCK_FP8_CUTLASS_MIN_ROWS: usize = 2;

/// Maximum row count `M` where SIMT block-FP8 uses `w8a8_warp` instead of `w8a8_tiled`.
pub const BLOCK_FP8_SIMT_WARP_MAX_ROWS: usize = 16;

/// Maximum work-item count (`tokens * topk`) where stacked NVFP4 MoE uses vecmat instead of
/// grouped WMMA.
pub const NVFP4_MOE_VECMAT_MAX_ROWS: usize = 64;

/// Maximum row count `M` where NVFP4 CUTLASS picks the weight-first `128x32x256` decode tile.
pub const NVFP4_CUTLASS_DECODE_MAX_ROWS: usize = 32;

/// NVIDIA SM architecture generations covered by `hanzo-quant` kernel dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmArch {
    /// Ampere datacenter (A100, `sm_80`).
    Sm80,
    /// Ampere workstation/consumer (A10, A40, RTX 3090, Orin, `sm_86`/`sm_87`).
    Sm86,
    /// Ada Lovelace (L40S, RTX 4090, `sm_89`). First generation with FP8 Tensor Cores.
    Sm89,
    /// Hopper (H100, H200, GH200, `sm_90`/`sm_90a`).
    Sm90,
    /// Blackwell datacenter (B200, GB200, `sm_100`/`sm_100a`; UMMA/tcgen05, NOT `sm_120` warp-MMA).
    Sm100,
    /// Blackwell Ultra (B300, GB300 / DGX Station GB300, `sm_103`/`sm_103a`; UMMA, NOT `sm_120` warp-MMA).
    Sm103,
    /// Blackwell IGX / Jetson Thor iGPU (`sm_110`/`sm_110a`; NOT `sm_120` warp-MMA).
    Sm110,
    /// Blackwell workstation/consumer (RTX 5090, RTX PRO 6000, `sm_120`/`sm_120a`).
    Sm120,
    /// Blackwell DGX Spark (GB10, `sm_121`/`sm_121a`).
    Sm121,
    /// Pre-Ampere or unrecognized compute capability.
    Other { major: u32, minor: u32 },
}

impl SmArch {
    /// All supported NVIDIA GPU generations in chronological order.
    pub const ALL_SUPPORTED: [Self; 9] = [
        Self::Sm80,
        Self::Sm86,
        Self::Sm89,
        Self::Sm90,
        Self::Sm100,
        Self::Sm103,
        Self::Sm110,
        Self::Sm120,
        Self::Sm121,
    ];

    /// Classify a `(major, minor)` CUDA compute capability into [`SmArch`].
    pub const fn from_cc(major: u32, minor: u32) -> Self {
        match (major, minor) {
            (8, 0) => Self::Sm80,
            (8, 6 | 7) => Self::Sm86,
            (8, 9) => Self::Sm89,
            (9, 0) => Self::Sm90,
            (10, 0) => Self::Sm100,
            (10, 3) => Self::Sm103,
            (11, 0) => Self::Sm110,
            (12, 0) => Self::Sm120,
            (12, 1) => Self::Sm121,
            _ => Self::Other { major, minor },
        }
    }

    /// Canonical `(major, minor)` compute capability for this architecture.
    pub const fn cc(self) -> (u32, u32) {
        match self {
            Self::Sm80 => (8, 0),
            Self::Sm86 => (8, 6),
            Self::Sm89 => (8, 9),
            Self::Sm90 => (9, 0),
            Self::Sm100 => (10, 0),
            Self::Sm103 => (10, 3),
            Self::Sm110 => (11, 0),
            Self::Sm120 => (12, 0),
            Self::Sm121 => (12, 1),
            Self::Other { major, minor } => (major, minor),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm80 => "sm_80",
            Self::Sm86 => "sm_86",
            Self::Sm89 => "sm_89",
            Self::Sm90 => "sm_90",
            Self::Sm100 => "sm_100",
            Self::Sm103 => "sm_103",
            Self::Sm110 => "sm_110",
            Self::Sm120 => "sm_120",
            Self::Sm121 => "sm_121",
            Self::Other { .. } => "sm_other",
        }
    }
}

/// Family-specific Blackwell SM12x CUTLASS cubin target (requires exact SM match at runtime).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutlassSm12x {
    Sm120a,
    Sm121a,
}

impl CutlassSm12x {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm120a => "sm_120a",
            Self::Sm121a => "sm_121a",
        }
    }

    pub const fn required_arch(self) -> SmArch {
        match self {
            Self::Sm120a => SmArch::Sm120,
            Self::Sm121a => SmArch::Sm121,
        }
    }
}

/// Tile schedule for Blackwell CUTLASS block-scaled NVFP4 dense GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4CutlassTile {
    /// Weight-first persistent `128x32x256` tile (`M <= 32`).
    DecodeDp32,
    /// Cooperative `128x128x128` tile (`M > 32`).
    Prefill,
}

impl Nvfp4CutlassTile {
    pub const fn for_rows(m: usize) -> Self {
        if m <= NVFP4_CUTLASS_DECODE_MAX_ROWS {
            Self::DecodeDp32
        } else {
            Self::Prefill
        }
    }
}

/// The three Blackwell `sm_12x` CUTLASS blockwise-FP8 tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockFp8CutlassTile {
    /// `128x32x128` cooperative with A and B swapped: weights fill the MMA's M (`M <= 64`).
    SwapAb,
    /// `64x128x128` pingpong (`65 <= M <= 256`).
    Pingpong,
    /// `128x128x128` cooperative (`M > 256`).
    Cooperative,
}

impl BlockFp8CutlassTile {
    pub const ALL: [Self; 3] = [Self::SwapAb, Self::Pingpong, Self::Cooperative];

    /// M alone decides: `<= 64` swap-AB, `<= 256` pingpong, else cooperative.
    pub const fn for_rows(m: usize) -> Self {
        if m <= 64 {
            Self::SwapAb
        } else if m <= 256 {
            Self::Pingpong
        } else {
            Self::Cooperative
        }
    }
}

/// Compile-time inventory of CUDA kernels linked into this binary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompiledKernelSet {
    pub cublaslt: bool,
    pub marlin: bool,
    pub scalar_fp8: bool,
    pub vector_fp8: bool,
    pub blockwise_fp8_simt: bool,
    pub blockwise_fp8_cutlass_sm120a: bool,
    pub blockwise_fp8_cutlass_sm121a: bool,
    pub mxfp4_lut: bool,
    pub mxfp4_wmma: bool,
    pub nvfp4_lut: bool,
    pub nvfp4_wmma: bool,
    pub nvfp4_cutlass_sm120a: bool,
    pub nvfp4_cutlass_sm121a: bool,
}

impl CompiledKernelSet {
    /// Inventory matching the actual `build.rs` `rustc-cfg` flags of this binary.
    pub const fn current() -> Self {
        Self {
            cublaslt: cfg!(feature = "cuda"),
            marlin: cfg!(all(feature = "cuda", has_marlin_kernels)),
            scalar_fp8: cfg!(all(feature = "cuda", has_scalar_fp8_kernels)),
            vector_fp8: cfg!(all(feature = "cuda", has_vector_fp8_kernels)),
            blockwise_fp8_simt: cfg!(all(feature = "cuda", has_blockwise_fp8_kernels)),
            blockwise_fp8_cutlass_sm120a: cfg!(all(
                feature = "cuda",
                has_blockwise_fp8_cutlass_kernels,
                blockwise_fp8_cutlass_sm = "120"
            )),
            blockwise_fp8_cutlass_sm121a: cfg!(all(
                feature = "cuda",
                has_blockwise_fp8_cutlass_kernels,
                blockwise_fp8_cutlass_sm = "121"
            )),
            mxfp4_lut: cfg!(all(feature = "cuda", has_mxfp4_kernels)),
            mxfp4_wmma: cfg!(all(feature = "cuda", has_mxfp4_wmma_kernels)),
            nvfp4_lut: cfg!(all(feature = "cuda", has_nvfp4_kernels)),
            nvfp4_wmma: cfg!(all(feature = "cuda", has_nvfp4_wmma_kernels)),
            nvfp4_cutlass_sm120a: cfg!(all(
                feature = "cuda",
                has_nvfp4_cutlass_kernels,
                nvfp4_cutlass_sm = "120"
            )),
            nvfp4_cutlass_sm121a: cfg!(all(
                feature = "cuda",
                has_nvfp4_cutlass_kernels,
                nvfp4_cutlass_sm = "121"
            )),
        }
    }

    /// Empty inventory (CPU / no CUDA kernels).
    pub const fn none() -> Self {
        Self {
            cublaslt: false,
            marlin: false,
            scalar_fp8: false,
            vector_fp8: false,
            blockwise_fp8_simt: false,
            blockwise_fp8_cutlass_sm120a: false,
            blockwise_fp8_cutlass_sm121a: false,
            mxfp4_lut: false,
            mxfp4_wmma: false,
            nvfp4_lut: false,
            nvfp4_wmma: false,
            nvfp4_cutlass_sm120a: false,
            nvfp4_cutlass_sm121a: false,
        }
    }

    /// Standard SM80+ CUDA kernel set without SM12x CUTLASS cubins.
    pub const fn cuda_without_cutlass() -> Self {
        Self {
            cublaslt: true,
            marlin: true,
            scalar_fp8: true,
            vector_fp8: true,
            blockwise_fp8_simt: true,
            blockwise_fp8_cutlass_sm120a: false,
            blockwise_fp8_cutlass_sm121a: false,
            mxfp4_lut: true,
            mxfp4_wmma: true,
            nvfp4_lut: true,
            nvfp4_wmma: true,
            nvfp4_cutlass_sm120a: false,
            nvfp4_cutlass_sm121a: false,
        }
    }

    /// Full CUDA kernel set including both `sm_120a` and `sm_121a` CUTLASS cubins.
    pub const fn all_cuda() -> Self {
        Self {
            blockwise_fp8_cutlass_sm120a: true,
            blockwise_fp8_cutlass_sm121a: true,
            nvfp4_cutlass_sm120a: true,
            nvfp4_cutlass_sm121a: true,
            ..Self::cuda_without_cutlass()
        }
    }

    /// Realistic single-SM build output matching `build.rs` for `arch`.
    pub const fn cuda_for_sm(arch: SmArch) -> Self {
        let base = Self::cuda_without_cutlass();
        match arch {
            SmArch::Sm120 => Self {
                blockwise_fp8_cutlass_sm120a: true,
                nvfp4_cutlass_sm120a: true,
                ..base
            },
            SmArch::Sm121 => Self {
                blockwise_fp8_cutlass_sm121a: true,
                nvfp4_cutlass_sm121a: true,
                ..base
            },
            SmArch::Other { major, .. } if major < 8 => Self {
                cublaslt: true,
                mxfp4_lut: true,
                nvfp4_lut: true,
                ..Self::none()
            },
            _ => base,
        }
    }

    pub const fn compiled_nvfp4_cutlass_label(self) -> Option<&'static str> {
        match (self.nvfp4_cutlass_sm120a, self.nvfp4_cutlass_sm121a) {
            (true, true) => Some("sm_120a+sm_121a"),
            (true, false) => Some("sm_120a"),
            (false, true) => Some("sm_121a"),
            (false, false) => None,
        }
    }

    pub const fn compiled_blockwise_fp8_cutlass_label(self) -> Option<&'static str> {
        match (
            self.blockwise_fp8_cutlass_sm120a,
            self.blockwise_fp8_cutlass_sm121a,
        ) {
            (true, true) => Some("sm_120a+sm_121a"),
            (true, false) => Some("sm_120a"),
            (false, true) => Some("sm_121a"),
            (false, false) => None,
        }
    }
}

/// Immutable per-device GPU capability descriptor computed once per CUDA device ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuCaps {
    pub arch: SmArch,
    pub major: u32,
    pub minor: u32,
    pub has_fp8_tc: bool,
    pub has_sm90a: bool,
    pub has_sm100a: bool,
    pub has_sm120a: bool,
    pub has_sm121a: bool,
    pub compiled_kernels: CompiledKernelSet,
}

impl GpuCaps {
    /// Construct [`GpuCaps`] purely from `(major, minor)` and a [`CompiledKernelSet`].
    pub const fn from_cc(major: u32, minor: u32, compiled_kernels: CompiledKernelSet) -> Self {
        let arch = SmArch::from_cc(major, minor);
        Self {
            arch,
            major,
            minor,
            has_fp8_tc: major > 8 || (major == 8 && minor >= 9),
            has_sm90a: major == 9 && minor == 0,
            has_sm100a: major == 10 && minor == 0,
            has_sm120a: major == 12 && minor == 0,
            has_sm121a: major == 12 && minor == 1,
            compiled_kernels,
        }
    }

    /// Construct [`GpuCaps`] for a known [`SmArch`] and [`CompiledKernelSet`].
    pub const fn for_arch(arch: SmArch, compiled_kernels: CompiledKernelSet) -> Self {
        let (major, minor) = arch.cc();
        Self::from_cc(major, minor, compiled_kernels)
    }

    /// Whether the device supports Ampere+ (SM >= 8.0) WMMA/Marlin/FP8-SIMT kernels.
    pub const fn has_ampere_tc(self) -> bool {
        self.major >= 8
    }

    /// Exact SM12x CUTLASS target usable for NVFP4 on this device, if compiled and matched.
    pub const fn matching_nvfp4_cutlass(self) -> Option<CutlassSm12x> {
        if self.has_sm120a && self.compiled_kernels.nvfp4_cutlass_sm120a {
            Some(CutlassSm12x::Sm120a)
        } else if self.has_sm121a && self.compiled_kernels.nvfp4_cutlass_sm121a {
            Some(CutlassSm12x::Sm121a)
        } else {
            None
        }
    }

    /// Exact SM12x CUTLASS target usable for block-FP8 on this device, if compiled and matched.
    pub const fn matching_blockwise_fp8_cutlass(self) -> Option<CutlassSm12x> {
        if self.has_sm120a && self.compiled_kernels.blockwise_fp8_cutlass_sm120a {
            Some(CutlassSm12x::Sm120a)
        } else if self.has_sm121a && self.compiled_kernels.blockwise_fp8_cutlass_sm121a {
            Some(CutlassSm12x::Sm121a)
        } else {
            None
        }
    }

    /// NVIDIA-recommended cuBLASLt workspace size: 32 MiB on Hopper+ (`major >= 9`), 4 MiB older.
    pub const fn cublaslt_workspace_bytes(self) -> usize {
        if self.major >= 9 {
            33_554_432
        } else {
            4_194_304
        }
    }
}

/// Quantized matrix operation family dispatched by [`select_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantOp {
    Nvfp4Dense,
    Nvfp4Moe,
    BlockFp8Dense,
    Mxfp4Dense,
    ScalarFp8,
    Marlin,
}

impl QuantOp {
    pub const ALL: [Self; 6] = [
        Self::Nvfp4Dense,
        Self::Nvfp4Moe,
        Self::BlockFp8Dense,
        Self::Mxfp4Dense,
        Self::ScalarFp8,
        Self::Marlin,
    ];
}

/// GEMM / MoE problem dimensions (`M` rows/work items, `N` output cols, `K` reduction dim).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl GemmShape {
    pub const fn new(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k }
    }
}

/// Runtime dispatch overrides parsed once from environment variables (or constructed directly in tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DispatchOverrides {
    /// Force SIMT block-FP8 instead of CUTLASS `sm_120a`/`sm_121a` (`HANZO_DISABLE_CUTLASS_FP8=1`).
    pub disable_cutlass_fp8: bool,
    /// Disable CUTLASS `sm_120a`/`sm_121a` NVFP4 (env `HANZO_DISABLE_CUTLASS_NVFP4=1`, or layer lacks calibrated `input_scale` / BF16+F16).
    pub disable_cutlass_nvfp4: bool,
    /// Opt-in CPU int8/dp4a reference path for MXFP4 (`MXFP4_DP4A=1`).
    pub mxfp4_dp4a_cpu_ref: bool,
    /// Inhibit cuBLASLt FP8 tensor-core path (e.g., `CUBLASLT_CONTROLLER` inhibited or unavailable).
    pub inhibit_cublaslt: bool,
}

impl DispatchOverrides {
    fn parse_flag(name: &str) -> bool {
        matches!(std::env::var(name).as_deref(), Ok("1" | "true" | "TRUE"))
    }

    /// Process-wide overrides read once from environment variables.
    pub fn from_env() -> Self {
        static ENV: OnceLock<DispatchOverrides> = OnceLock::new();
        *ENV.get_or_init(|| Self {
            disable_cutlass_fp8: Self::parse_flag(ENV_DISABLE_CUTLASS_FP8),
            disable_cutlass_nvfp4: Self::parse_flag(ENV_DISABLE_CUTLASS_NVFP4),
            mxfp4_dp4a_cpu_ref: std::env::var(ENV_MXFP4_DP4A).is_ok_and(|v| v == "1"),
            inhibit_cublaslt: false,
        })
    }
}

/// Concrete kernel execution plan returned by [`select_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelPlan {
    /// Blackwell `sm_120a`/`sm_121a` CUTLASS block-scaled W4A4 NVFP4 dense GEMM.
    CutlassNvfp4 {
        arch: CutlassSm12x,
        tile: Nvfp4CutlassTile,
    },
    /// Ampere+ WMMA tensor-core NVFP4 GEMM (falls back to vecmat inside kernel at `M <= 4`).
    Nvfp4Wmma,
    /// LUT-based SIMT CUDA NVFP4 GEMM.
    Nvfp4SimtLut,

    /// Blackwell `sm_120a`/`sm_121a` CUTLASS block-scaled NVFP4 fused MoE (`kernels/moe/nvfp4.cu`).
    CutlassNvfp4Moe { arch: CutlassSm12x },
    /// Stacked NVFP4 MoE grouped WMMA kernel (`work > 64`).
    Nvfp4MoeGroupedWmma,
    /// Stacked NVFP4 MoE indexed vecmat kernel (`work <= 64`).
    Nvfp4MoeVecmat,

    /// Blackwell `sm_120a`/`sm_121a` CUTLASS blockwise FP8 Tensor Core GEMM (`M >= 2`).
    CutlassBlockFp8 {
        arch: CutlassSm12x,
        tile: BlockFp8CutlassTile,
    },
    /// SIMT W8A8 block-FP8 warp-per-output kernel (`w8a8_warp`, `M <= 16`; wins at `M == 1` on `sm_12x`).
    BlockFp8SimtWarp,
    /// SIMT W8A8 block-FP8 32x32 tiled kernel (`w8a8_tiled`, `M > 16`).
    BlockFp8SimtTiled,

    /// Ampere+ WMMA tensor-core MXFP4 GEMM.
    Mxfp4Wmma,
    /// LUT-based SIMT CUDA MXFP4 GEMM.
    Mxfp4SimtLut,
    /// Opt-in CPU int8/dp4a reference path (`MXFP4_DP4A=1`).
    Mxfp4Dp4aCpuRef,

    /// cuBLASLt native FP8 Tensor Core GEMM (`sm_89` / `sm_90` / `sm_100` / `sm_120` / `sm_121`).
    CublasLtFp8,
    /// CUDA scalar FP8 conversion kernel + dense matmul fallback (`sm_80` / `sm_86`, or unaligned).
    ScalarFp8Dequant,

    /// Ampere+ Marlin INT4/INT8 Tensor Core GEMM (`sm_80+`).
    Marlin,
    /// Legacy GPTQ/AWQ CUDA GEMM or reconstruct+cuBLAS fallback.
    GptqFallback,

    /// Dense float dequantization + standard matmul fallback.
    DequantFallback,
}

impl KernelPlan {
    /// If this plan launches a family-specific SM12x CUTLASS cubin, return which one.
    pub const fn required_cutlass_sm12x(self) -> Option<CutlassSm12x> {
        match self {
            Self::CutlassNvfp4 { arch, .. }
            | Self::CutlassNvfp4Moe { arch }
            | Self::CutlassBlockFp8 { arch, .. } => Some(arch),
            _ => None,
        }
    }

    /// Prove that this plan is both hardware-compatible with `caps` and backed by compiled kernels.
    pub const fn is_compatible_with(self, caps: GpuCaps) -> bool {
        let k = caps.compiled_kernels;
        match self {
            Self::CutlassNvfp4 { arch, .. } | Self::CutlassNvfp4Moe { arch } => match arch {
                CutlassSm12x::Sm120a => caps.has_sm120a && k.nvfp4_cutlass_sm120a,
                CutlassSm12x::Sm121a => caps.has_sm121a && k.nvfp4_cutlass_sm121a,
            },
            Self::Nvfp4Wmma => caps.has_ampere_tc() && k.nvfp4_wmma,
            Self::Nvfp4SimtLut => k.nvfp4_lut,
            Self::Nvfp4MoeGroupedWmma => caps.has_ampere_tc() && k.nvfp4_lut && k.nvfp4_wmma,
            Self::Nvfp4MoeVecmat => k.nvfp4_lut,
            Self::CutlassBlockFp8 { arch, .. } => match arch {
                CutlassSm12x::Sm120a => caps.has_sm120a && k.blockwise_fp8_cutlass_sm120a,
                CutlassSm12x::Sm121a => caps.has_sm121a && k.blockwise_fp8_cutlass_sm121a,
            },
            Self::BlockFp8SimtWarp | Self::BlockFp8SimtTiled => {
                caps.has_ampere_tc() && k.blockwise_fp8_simt
            }
            Self::Mxfp4Wmma => caps.has_ampere_tc() && k.mxfp4_wmma,
            Self::Mxfp4SimtLut => k.mxfp4_lut,
            Self::Mxfp4Dp4aCpuRef => true,
            Self::CublasLtFp8 => caps.has_fp8_tc && k.cublaslt,
            Self::ScalarFp8Dequant => caps.has_ampere_tc() && k.scalar_fp8,
            Self::Marlin => caps.has_ampere_tc() && k.marlin,
            Self::GptqFallback | Self::DequantFallback => true,
        }
    }

    /// Canonical diagnostic backend name for structured logs and qualification reports.
    pub const fn backend_name(self) -> &'static str {
        match self {
            Self::CutlassNvfp4 {
                arch: CutlassSm12x::Sm120a,
                ..
            } => "cutlass_sm120a_blockscaled_w4a4",
            Self::CutlassNvfp4 {
                arch: CutlassSm12x::Sm121a,
                ..
            } => "cutlass_sm121a_blockscaled_w4a4",
            Self::Nvfp4Wmma => "cuda_nvfp4_wmma",
            Self::Nvfp4SimtLut => "cuda_nvfp4_lut",
            Self::CutlassNvfp4Moe {
                arch: CutlassSm12x::Sm120a,
            } => "fused_moe_nvfp4_cutlass_sm120a",
            Self::CutlassNvfp4Moe {
                arch: CutlassSm12x::Sm121a,
            } => "fused_moe_nvfp4_cutlass_sm121a",
            Self::Nvfp4MoeGroupedWmma | Self::Nvfp4MoeVecmat => {
                "cuda_stacked_nvfp4_moe_wmma_vecmat"
            }
            Self::CutlassBlockFp8 {
                arch: CutlassSm12x::Sm120a,
                ..
            } => "cutlass_sm120a_blockwise_fp8",
            Self::CutlassBlockFp8 {
                arch: CutlassSm12x::Sm121a,
                ..
            } => "cutlass_sm121a_blockwise_fp8",
            Self::BlockFp8SimtWarp => "cuda_blockwise_fp8_w8a8_warp",
            Self::BlockFp8SimtTiled => "cuda_blockwise_fp8_w8a8_tiled",
            Self::Mxfp4Wmma => "cuda_mxfp4_wmma",
            Self::Mxfp4SimtLut => "cuda_mxfp4_lut",
            Self::Mxfp4Dp4aCpuRef => "cpu_mxfp4_dp4a_ref",
            Self::CublasLtFp8 => "cublaslt_fp8",
            Self::ScalarFp8Dequant => "cuda_scalar_fp8_dequant",
            Self::Marlin => "cuda_marlin",
            Self::GptqFallback => "cuda_gptq_fallback",
            Self::DequantFallback => "dequant_dense_fallback",
        }
    }
}

/// Pure, total kernel-selection function over `(GpuCaps, QuantOp, GemmShape, DispatchOverrides)`.
///
/// Safety invariants guaranteed for every input:
/// - `Sm100` (B200/GB200 UMMA) NEVER selects `Sm120a`/`Sm121a` warp-MMA cubins.
/// - `Sm120` NEVER selects `Sm121a` cubins; `Sm121` NEVER selects `Sm120a` cubins.
/// - `Sm80`/`Sm86` NEVER select FP8 Tensor Core (`CublasLtFp8`) kernels.
/// - `BlockFp8Dense` at `M == 1` ALWAYS prefers `BlockFp8SimtWarp` (`w8a8_warp`) even on `Sm120`/`Sm121`.
/// - Returned plan ALWAYS satisfies `plan.is_compatible_with(caps)`.
pub const fn select_plan(
    caps: GpuCaps,
    op: QuantOp,
    shape: GemmShape,
    overrides: DispatchOverrides,
) -> KernelPlan {
    let k = caps.compiled_kernels;
    match op {
        QuantOp::Nvfp4Dense => {
            if !overrides.disable_cutlass_nvfp4
                && shape.n > 0
                && shape.k > 0
                && shape.n.is_multiple_of(32)
                && shape.k.is_multiple_of(64)
            {
                if let Some(arch) = caps.matching_nvfp4_cutlass() {
                    return KernelPlan::CutlassNvfp4 {
                        arch,
                        tile: Nvfp4CutlassTile::for_rows(shape.m),
                    };
                }
            }
            if shape.k > 0 && shape.k.is_multiple_of(32) {
                if caps.has_ampere_tc() && k.nvfp4_wmma {
                    KernelPlan::Nvfp4Wmma
                } else if k.nvfp4_lut {
                    KernelPlan::Nvfp4SimtLut
                } else {
                    KernelPlan::DequantFallback
                }
            } else {
                KernelPlan::DequantFallback
            }
        }

        QuantOp::Nvfp4Moe => {
            if !overrides.disable_cutlass_nvfp4
                && shape.n > 0
                && shape.k > 0
                && shape.n.is_multiple_of(128)
                && shape.k.is_multiple_of(128)
            {
                if let Some(arch) = caps.matching_nvfp4_cutlass() {
                    return KernelPlan::CutlassNvfp4Moe { arch };
                }
            }
            if k.nvfp4_lut && shape.k > 0 && shape.k.is_multiple_of(32) {
                if shape.m > NVFP4_MOE_VECMAT_MAX_ROWS && caps.has_ampere_tc() && k.nvfp4_wmma {
                    KernelPlan::Nvfp4MoeGroupedWmma
                } else {
                    KernelPlan::Nvfp4MoeVecmat
                }
            } else {
                KernelPlan::DequantFallback
            }
        }

        QuantOp::BlockFp8Dense => {
            if !overrides.disable_cutlass_fp8
                && shape.m >= BLOCK_FP8_CUTLASS_MIN_ROWS
                && shape.n > 0
                && shape.k > 0
                && shape.n.is_multiple_of(128)
                && shape.k.is_multiple_of(128)
            {
                if let Some(arch) = caps.matching_blockwise_fp8_cutlass() {
                    return KernelPlan::CutlassBlockFp8 {
                        arch,
                        tile: BlockFp8CutlassTile::for_rows(shape.m),
                    };
                }
            }
            if caps.has_ampere_tc() && k.blockwise_fp8_simt {
                if shape.m <= BLOCK_FP8_SIMT_WARP_MAX_ROWS {
                    KernelPlan::BlockFp8SimtWarp
                } else {
                    KernelPlan::BlockFp8SimtTiled
                }
            } else {
                KernelPlan::DequantFallback
            }
        }

        QuantOp::Mxfp4Dense => {
            if shape.k > 0 && shape.k.is_multiple_of(32) {
                if caps.has_ampere_tc() && k.mxfp4_wmma {
                    return KernelPlan::Mxfp4Wmma;
                } else if k.mxfp4_lut {
                    return KernelPlan::Mxfp4SimtLut;
                }
            }
            if overrides.mxfp4_dp4a_cpu_ref {
                KernelPlan::Mxfp4Dp4aCpuRef
            } else {
                KernelPlan::DequantFallback
            }
        }

        QuantOp::ScalarFp8 => {
            if caps.has_fp8_tc
                && k.cublaslt
                && !overrides.inhibit_cublaslt
                && shape.n > 0
                && shape.k > 0
                && shape.n.is_multiple_of(16)
                && shape.k.is_multiple_of(16)
            {
                KernelPlan::CublasLtFp8
            } else if caps.has_ampere_tc() && k.scalar_fp8 {
                KernelPlan::ScalarFp8Dequant
            } else {
                KernelPlan::DequantFallback
            }
        }

        QuantOp::Marlin => {
            let marlin_aligned = shape.n > 0
                && shape.k > 0
                && ((shape.n.is_multiple_of(64) && shape.k.is_multiple_of(128))
                    || (shape.n.is_multiple_of(128) && shape.k.is_multiple_of(64)));
            if caps.has_ampere_tc() && k.marlin && marlin_aligned {
                KernelPlan::Marlin
            } else {
                KernelPlan::GptqFallback
            }
        }
    }
}

// ================================================================================================
// Per-ordinal CUDA device capability cache & unified one-time SM audit logging
// ================================================================================================

#[cfg(feature = "cuda")]
mod cuda_runtime {
    use std::collections::{HashMap, HashSet};
    use std::sync::{Arc, Mutex, OnceLock};

    use hanzo_ml::cuda::cudarc::driver::{sys::CUdevice_attribute as Attr, CudaContext};
    use hanzo_ml::{CudaDevice, Device, Result};

    use super::{
        CompiledKernelSet, DispatchOverrides, GpuCaps, QuantOp, SmArch, BLOCK_FP8_CUTLASS_MIN_ROWS,
        ENV_DISABLE_CUTLASS_FP8, ENV_DISABLE_CUTLASS_NVFP4,
    };

    const FAST_SLOTS: usize = 64;

    #[derive(Clone, Copy)]
    struct DeviceMeta {
        caps: GpuCaps,
        sm_count: i32,
    }

    static FAST_CACHE: [OnceLock<DeviceMeta>; FAST_SLOTS] = [const { OnceLock::new() }; FAST_SLOTS];
    static OVERFLOW_CACHE: OnceLock<Mutex<HashMap<usize, DeviceMeta>>> = OnceLock::new();

    fn query_meta(ctx: &Arc<CudaContext>) -> DeviceMeta {
        let major = ctx
            .attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0)
            .max(0) as u32;
        let minor = ctx
            .attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0)
            .max(0) as u32;
        let sm_count = ctx
            .attribute(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(1)
            .max(1);
        DeviceMeta {
            caps: GpuCaps::from_cc(major, minor, CompiledKernelSet::current()),
            sm_count,
        }
    }

    fn meta_for_context(ctx: &Arc<CudaContext>) -> DeviceMeta {
        let ordinal = ctx.ordinal();
        if ordinal < FAST_SLOTS {
            *FAST_CACHE[ordinal].get_or_init(|| query_meta(ctx))
        } else {
            let map = OVERFLOW_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            let mut guard = map.lock().expect("GPU capability cache poisoned");
            *guard.entry(ordinal).or_insert_with(|| query_meta(ctx))
        }
    }

    /// Cached immutable [`GpuCaps`] for a CUDA device (lock-free after first query).
    pub fn gpu_caps(dev: &CudaDevice) -> GpuCaps {
        meta_for_context(dev.cuda_stream().context()).caps
    }

    /// Cached immutable [`GpuCaps`] for a raw [`CudaContext`] (used by `cublaslt::Workspace`).
    pub fn gpu_caps_for_context(ctx: &Arc<CudaContext>) -> GpuCaps {
        meta_for_context(ctx).caps
    }

    /// Cached immutable [`GpuCaps`] for a generic [`Device`], or `None` on non-CUDA devices.
    pub fn gpu_caps_for_device(device: &Device) -> Option<GpuCaps> {
        match device {
            Device::Cuda(dev) => Some(gpu_caps(dev)),
            _ => None,
        }
    }

    /// Cached multiprocessor count for a CUDA device.
    pub fn sm_count(dev: &CudaDevice) -> Result<i32> {
        Ok(meta_for_context(dev.cuda_stream().context()).sm_count)
    }

    /// Emit one diagnostic audit log per `(device_ordinal, QuantOp)` describing runtime SM
    /// compatibility against compiled CUTLASS cubins and env overrides.
    pub fn log_audit_once(dev: &CudaDevice, op: QuantOp) {
        static AUDITED: OnceLock<Mutex<HashSet<(usize, QuantOp)>>> = OnceLock::new();
        let ordinal = dev.cuda_stream().context().ordinal();
        let first = AUDITED
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
            .expect("dispatch audit lock poisoned")
            .insert((ordinal, op));
        if !first {
            return;
        }
        let caps = gpu_caps(dev);
        let overrides = DispatchOverrides::from_env();
        let (major, minor) = (caps.major, caps.minor);

        match op {
            QuantOp::Nvfp4Dense | QuantOp::Nvfp4Moe => {
                if overrides.disable_cutlass_nvfp4 {
                    tracing::info!(
                        "NVFP4 CUTLASS disabled via {ENV_DISABLE_CUTLASS_NVFP4}=1 on sm_{major}{minor}; using CUDA WMMA/vecmat"
                    );
                } else if let Some(arch) = caps.matching_nvfp4_cutlass() {
                    tracing::info!(
                        "NVFP4 Blackwell CUTLASS active: runtime sm_{major}{minor} matches compiled {} (block-scaled FP4 tensor cores)",
                        arch.as_str()
                    );
                } else if let Some(compiled) = caps.compiled_kernels.compiled_nvfp4_cutlass_label()
                {
                    if matches!(caps.arch, SmArch::Sm120 | SmArch::Sm121) {
                        tracing::warn!(
                            "NVFP4 SM mismatch: runtime sm_{major}{minor} does not match compiled {compiled} (family-specific cubins require exact SM match). Rebuild with `CUDA_COMPUTE_CAP={major}{minor}` for native CUTLASS FP4 tensor cores; falling back to CUDA WMMA/vecmat."
                        );
                    } else if matches!(caps.arch, SmArch::Sm100 | SmArch::Sm103 | SmArch::Sm110) {
                        let hw = match caps.arch {
                            SmArch::Sm100 => "B200/GB200",
                            SmArch::Sm103 => "B300/GB300",
                            _ => "IGX/Jetson Thor",
                        };
                        tracing::warn!(
                            "NVFP4 on {} ({hw}): compiled CUTLASS kernels target {compiled} (`cutlass::arch::Sm120`), not SM100/SM103/SM110; using CUDA WMMA/vecmat NVFP4 kernels.",
                            caps.arch.as_str(),
                        );
                    } else {
                        tracing::info!(
                            "NVFP4 on sm_{major}{minor}: using CUDA WMMA/vecmat NVFP4 kernels (compiled CUTLASS targets {compiled})"
                        );
                    }
                } else if matches!(caps.arch, SmArch::Sm120 | SmArch::Sm121) {
                    tracing::warn!(
                        "Blackwell sm_{major}{minor} detected, but this binary was compiled without CUTLASS block-scaled NVFP4 kernels. Rebuild on Linux with CUDA >= {} and `CUDA_COMPUTE_CAP={major}{minor}` for native FP4 tensor-core execution; using CUDA WMMA/vecmat fallback.",
                        if minor == 1 { "13.0" } else { "12.8" }
                    );
                } else if matches!(caps.arch, SmArch::Sm100 | SmArch::Sm103 | SmArch::Sm110) {
                    let hw = match caps.arch {
                        SmArch::Sm100 => "B200/GB200",
                        SmArch::Sm103 => "B300/GB300",
                        _ => "IGX/Jetson Thor",
                    };
                    tracing::warn!(
                        "Blackwell {} ({hw}) detected: SM100/SM103/SM110 UMMA block-scaled NVFP4 collectives are not yet compiled; using CUDA WMMA/vecmat NVFP4 kernels.",
                        caps.arch.as_str(),
                    );
                } else {
                    tracing::info!(
                        "NVFP4 on sm_{major}{minor}: using CUDA WMMA/vecmat NVFP4 kernels"
                    );
                }
            }

            QuantOp::BlockFp8Dense => {
                if overrides.disable_cutlass_fp8 {
                    let compiled = caps
                        .compiled_kernels
                        .compiled_blockwise_fp8_cutlass_label()
                        .unwrap_or("none");
                    tracing::info!(
                        "Block-FP8 CUTLASS ({compiled}) disabled via {ENV_DISABLE_CUTLASS_FP8}=1; using SIMT kernel"
                    );
                } else if let Some(arch) = caps.matching_blockwise_fp8_cutlass() {
                    tracing::info!(
                        "Block-FP8 CUTLASS Tensor Core active: runtime sm_{major}{minor} matches compiled {} (min_rows={BLOCK_FP8_CUTLASS_MIN_ROWS})",
                        arch.as_str()
                    );
                } else if let Some(compiled) =
                    caps.compiled_kernels.compiled_blockwise_fp8_cutlass_label()
                {
                    if matches!(caps.arch, SmArch::Sm120 | SmArch::Sm121) {
                        tracing::warn!(
                            "Block-FP8 CUTLASS SM mismatch: runtime sm_{major}{minor} does not match compiled {compiled} (family-specific cubins require exact SM match). Rebuild with `CUDA_COMPUTE_CAP={major}{minor}` for Tensor Core block-FP8; falling back to SIMT."
                        );
                    } else {
                        tracing::info!(
                            "Block-FP8 on sm_{major}{minor}: using SIMT block-FP8 kernel (compiled CUTLASS targets {compiled})"
                        );
                    }
                }
            }

            _ => {}
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_runtime::{
    gpu_caps, gpu_caps_for_context, gpu_caps_for_device, log_audit_once, sm_count,
};

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ROWS: [usize; 5] = [1, 2, 8, 64, 4096];
    const ALIGNED_N: usize = 2560;
    const ALIGNED_K: usize = 5120;

    /// Exhaustive matrix test across ALL 9 NVIDIA generations × ALL 6 QuantOps × M ∈ {1, 2, 8, 64, 4096}
    /// × 6 CompiledKernelSet configurations (all_cuda, per-SM build, without CUTLASS, cross-SM12x, none).
    #[test]
    fn exhaustive_matrix_hardware_and_cubin_invariants() {
        let sm120_only = CompiledKernelSet::cuda_for_sm(SmArch::Sm120);
        let sm121_only = CompiledKernelSet::cuda_for_sm(SmArch::Sm121);
        let kernel_sets = [
            ("all_cuda", CompiledKernelSet::all_cuda()),
            ("no_cutlass", CompiledKernelSet::cuda_without_cutlass()),
            ("sm120_only", sm120_only),
            ("sm121_only", sm121_only),
            ("none", CompiledKernelSet::none()),
        ];

        for &arch in &SmArch::ALL_SUPPORTED {
            let mut sets_for_arch = kernel_sets.to_vec();
            sets_for_arch.push(("native_sm", CompiledKernelSet::cuda_for_sm(arch)));

            for (set_name, kernels) in sets_for_arch {
                let caps = GpuCaps::for_arch(arch, kernels);
                for &op in &QuantOp::ALL {
                    for &m in &TEST_ROWS {
                        let shape = GemmShape::new(m, ALIGNED_N, ALIGNED_K);
                        let plan = select_plan(caps, op, shape, DispatchOverrides::default());

                        assert!(
                            plan.is_compatible_with(caps),
                            "incompatible plan {plan:?} for arch={arch:?} set={set_name} op={op:?} M={m}"
                        );
                        assert!(
                            !plan.backend_name().is_empty(),
                            "empty backend name for {plan:?}"
                        );

                        // Hard safety invariant 1: Sm100 (B200/GB200), Sm103 (B300/GB300), and
                        // Sm110 (IGX/Jetson Thor) NEVER receive SM12x warp-MMA cubins.
                        if matches!(arch, SmArch::Sm100 | SmArch::Sm103 | SmArch::Sm110) {
                            assert_eq!(
                                plan.required_cutlass_sm12x(),
                                None,
                                "{arch:?} MUST NEVER select SM12x cubin (got {plan:?} for set={set_name} op={op:?} M={m})"
                            );
                        }

                        // Hard safety invariant 2: Sm120 NEVER receives Sm121a cubins.
                        if arch == SmArch::Sm120 {
                            assert_ne!(
                                plan.required_cutlass_sm12x(),
                                Some(CutlassSm12x::Sm121a),
                                "Sm120 MUST NEVER select Sm121a cubin (got {plan:?} for set={set_name} op={op:?} M={m})"
                            );
                        }

                        // Hard safety invariant 3: Sm121 NEVER receives Sm120a cubins.
                        if arch == SmArch::Sm121 {
                            assert_ne!(
                                plan.required_cutlass_sm12x(),
                                Some(CutlassSm12x::Sm120a),
                                "Sm121 MUST NEVER select Sm120a cubin (got {plan:?} for set={set_name} op={op:?} M={m})"
                            );
                        }

                        // Hard safety invariant 4: Ampere (Sm80/Sm86) NEVER receives FP8 TC cublasLt.
                        if matches!(arch, SmArch::Sm80 | SmArch::Sm86) {
                            assert_ne!(
                                plan,
                                KernelPlan::CublasLtFp8,
                                "Ampere {arch:?} has no FP8 tensor cores (got CublasLtFp8 for set={set_name} op={op:?})"
                            );
                        }

                        // Hard safety invariant 5: Non-SM12x architectures NEVER receive SM12x cubins.
                        if !matches!(arch, SmArch::Sm120 | SmArch::Sm121) {
                            assert_eq!(
                                plan.required_cutlass_sm12x(),
                                None,
                                "{arch:?} MUST NEVER select SM12x cubin (got {plan:?})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sm120_and_sm121_cutlass_selection_and_m1_warp_rule() {
        for (arch, expected_cutlass) in [
            (SmArch::Sm120, CutlassSm12x::Sm120a),
            (SmArch::Sm121, CutlassSm12x::Sm121a),
        ] {
            let caps = GpuCaps::for_arch(arch, CompiledKernelSet::cuda_for_sm(arch));
            let ov = DispatchOverrides::default();

            // BlockFp8Dense: M=1 -> w8a8_warp; M>=2 -> CUTLASS with exact tile thresholds.
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(1, 2560, 5120),
                    ov
                ),
                KernelPlan::BlockFp8SimtWarp
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(2, 2560, 5120),
                    ov
                ),
                KernelPlan::CutlassBlockFp8 {
                    arch: expected_cutlass,
                    tile: BlockFp8CutlassTile::SwapAb,
                }
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(64, 2560, 5120),
                    ov
                ),
                KernelPlan::CutlassBlockFp8 {
                    arch: expected_cutlass,
                    tile: BlockFp8CutlassTile::SwapAb,
                }
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(65, 2560, 5120),
                    ov
                ),
                KernelPlan::CutlassBlockFp8 {
                    arch: expected_cutlass,
                    tile: BlockFp8CutlassTile::Pingpong,
                }
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(256, 2560, 5120),
                    ov
                ),
                KernelPlan::CutlassBlockFp8 {
                    arch: expected_cutlass,
                    tile: BlockFp8CutlassTile::Pingpong,
                }
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(4096, 2560, 5120),
                    ov
                ),
                KernelPlan::CutlassBlockFp8 {
                    arch: expected_cutlass,
                    tile: BlockFp8CutlassTile::Cooperative,
                }
            );

            // Nvfp4Dense: M<=32 -> DecodeDp32; M>32 -> Prefill.
            for m in [1, 2, 8, 32] {
                assert_eq!(
                    select_plan(caps, QuantOp::Nvfp4Dense, GemmShape::new(m, 2560, 5120), ov),
                    KernelPlan::CutlassNvfp4 {
                        arch: expected_cutlass,
                        tile: Nvfp4CutlassTile::DecodeDp32,
                    }
                );
            }
            for m in [33, 64, 4096] {
                assert_eq!(
                    select_plan(caps, QuantOp::Nvfp4Dense, GemmShape::new(m, 2560, 5120), ov),
                    KernelPlan::CutlassNvfp4 {
                        arch: expected_cutlass,
                        tile: Nvfp4CutlassTile::Prefill,
                    }
                );
            }

            // Nvfp4Moe -> CutlassNvfp4Moe with exact SM12x target.
            assert_eq!(
                select_plan(caps, QuantOp::Nvfp4Moe, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::CutlassNvfp4Moe {
                    arch: expected_cutlass,
                }
            );
        }
    }

    #[test]
    fn sm12x_without_matching_cubin_falls_back_cleanly() {
        let ov = DispatchOverrides::default();
        // Sm120 running a binary compiled ONLY for Sm121a:
        let sm120_with_121_bin =
            GpuCaps::for_arch(SmArch::Sm120, CompiledKernelSet::cuda_for_sm(SmArch::Sm121));
        assert_eq!(
            select_plan(
                sm120_with_121_bin,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::Nvfp4Wmma
        );
        assert_eq!(
            select_plan(
                sm120_with_121_bin,
                QuantOp::BlockFp8Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::BlockFp8SimtTiled
        );
        assert_eq!(
            select_plan(
                sm120_with_121_bin,
                QuantOp::Nvfp4Moe,
                GemmShape::new(8, 2560, 5120),
                ov
            ),
            KernelPlan::Nvfp4MoeVecmat
        );

        // Sm121 running a binary compiled ONLY for Sm120a:
        let sm121_with_120_bin =
            GpuCaps::for_arch(SmArch::Sm121, CompiledKernelSet::cuda_for_sm(SmArch::Sm120));
        assert_eq!(
            select_plan(
                sm121_with_120_bin,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::Nvfp4Wmma
        );
        assert_eq!(
            select_plan(
                sm121_with_120_bin,
                QuantOp::BlockFp8Dense,
                GemmShape::new(8, 2560, 5120),
                ov
            ),
            KernelPlan::BlockFp8SimtWarp
        );
        assert_eq!(
            select_plan(
                sm121_with_120_bin,
                QuantOp::Nvfp4Moe,
                GemmShape::new(128, 2560, 5120),
                ov
            ),
            KernelPlan::Nvfp4MoeGroupedWmma
        );
    }

    #[test]
    fn sm100_sm103_sm110_sm90_sm89_sm86_sm80_exact_plans() {
        let ov = DispatchOverrides::default();
        let all = CompiledKernelSet::all_cuda();

        // Sm100 (B200/GB200), Sm103 (B300/GB300), & Sm110 (IGX/Jetson Thor):
        // FP8 TC + Marlin + WMMA/SIMT, never SM12x CUTLASS.
        for arch in [SmArch::Sm100, SmArch::Sm103, SmArch::Sm110] {
            let caps = GpuCaps::for_arch(arch, all);
            assert!(caps.has_fp8_tc && !caps.has_sm120a && !caps.has_sm121a);
            assert_eq!(caps.has_sm100a, arch == SmArch::Sm100);
            assert_eq!(caps.cublaslt_workspace_bytes(), 33_554_432);
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::Nvfp4Dense,
                    GemmShape::new(64, 2560, 5120),
                    ov
                ),
                KernelPlan::Nvfp4Wmma
            );
            assert_eq!(
                select_plan(caps, QuantOp::Nvfp4Moe, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::Nvfp4MoeVecmat
            );
            assert_eq!(
                select_plan(caps, QuantOp::Nvfp4Moe, GemmShape::new(128, 2560, 5120), ov),
                KernelPlan::Nvfp4MoeGroupedWmma
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(8, 2560, 5120),
                    ov
                ),
                KernelPlan::BlockFp8SimtWarp
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::BlockFp8Dense,
                    GemmShape::new(64, 2560, 5120),
                    ov
                ),
                KernelPlan::BlockFp8SimtTiled
            );
            assert_eq!(
                select_plan(caps, QuantOp::ScalarFp8, GemmShape::new(64, 2560, 5120), ov),
                KernelPlan::CublasLtFp8
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::Mxfp4Dense,
                    GemmShape::new(64, 2560, 5120),
                    ov
                ),
                KernelPlan::Mxfp4Wmma
            );
            assert_eq!(
                select_plan(caps, QuantOp::Marlin, GemmShape::new(64, 2560, 5120), ov),
                KernelPlan::Marlin
            );
        }

        // Heterogeneous IGX Thor 7000 (Thor iGPU sm_110 + discrete RTX PRO 6000 sm_120)
        // sharing ONE sm_120a-compiled binary: each device gets its own safe plan.
        let sm120_bin = CompiledKernelSet::cuda_for_sm(SmArch::Sm120);
        let thor_igpu = GpuCaps::for_arch(SmArch::Sm110, sm120_bin);
        let rtx_pro_6000 = GpuCaps::for_arch(SmArch::Sm120, sm120_bin);
        assert_eq!(
            select_plan(
                thor_igpu,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::Nvfp4Wmma
        );
        assert_eq!(
            select_plan(
                thor_igpu,
                QuantOp::BlockFp8Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::BlockFp8SimtTiled
        );
        assert_eq!(
            select_plan(
                rtx_pro_6000,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::CutlassNvfp4 {
                arch: CutlassSm12x::Sm120a,
                tile: Nvfp4CutlassTile::Prefill,
            }
        );
        assert_eq!(
            select_plan(
                rtx_pro_6000,
                QuantOp::BlockFp8Dense,
                GemmShape::new(64, 2560, 5120),
                ov
            ),
            KernelPlan::CutlassBlockFp8 {
                arch: CutlassSm12x::Sm120a,
                tile: BlockFp8CutlassTile::SwapAb,
            }
        );

        // Sm90 (H100/H200) & Sm89 (L40S/4090): Hopper/Ada FP8 TC + Marlin + WMMA/SIMT.
        for arch in [SmArch::Sm90, SmArch::Sm89] {
            let caps = GpuCaps::for_arch(arch, all);
            assert!(caps.has_fp8_tc);
            assert_eq!(caps.has_sm90a, arch == SmArch::Sm90);
            assert_eq!(
                caps.cublaslt_workspace_bytes(),
                if arch == SmArch::Sm90 {
                    33_554_432
                } else {
                    4_194_304
                }
            );
            assert_eq!(
                select_plan(caps, QuantOp::ScalarFp8, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::CublasLtFp8
            );
            assert_eq!(
                select_plan(caps, QuantOp::Marlin, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::Marlin
            );
            assert_eq!(
                select_plan(
                    caps,
                    QuantOp::Nvfp4Dense,
                    GemmShape::new(64, 2560, 5120),
                    ov
                ),
                KernelPlan::Nvfp4Wmma
            );
        }

        // Sm80 (A100) & Sm86 (A10/3090): Ampere Marlin + WMMA + SIMT, no FP8 TC.
        for arch in [SmArch::Sm80, SmArch::Sm86] {
            let caps = GpuCaps::for_arch(arch, all);
            assert!(!caps.has_fp8_tc);
            assert_eq!(caps.cublaslt_workspace_bytes(), 4_194_304);
            assert_eq!(
                select_plan(caps, QuantOp::ScalarFp8, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::ScalarFp8Dequant
            );
            assert_eq!(
                select_plan(caps, QuantOp::Marlin, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::Marlin
            );
            assert_eq!(
                select_plan(caps, QuantOp::Nvfp4Dense, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::Nvfp4Wmma
            );
            assert_eq!(
                select_plan(caps, QuantOp::Mxfp4Dense, GemmShape::new(8, 2560, 5120), ov),
                KernelPlan::Mxfp4Wmma
            );
        }
    }

    #[test]
    fn overrides_and_unaligned_or_pre_ampere_shapes() {
        let sm121 = GpuCaps::for_arch(SmArch::Sm121, CompiledKernelSet::all_cuda());

        // Env overrides disable CUTLASS cleanly.
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::BlockFp8Dense,
                GemmShape::new(64, 2560, 5120),
                DispatchOverrides {
                    disable_cutlass_fp8: true,
                    ..Default::default()
                }
            ),
            KernelPlan::BlockFp8SimtTiled
        );
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 2560, 5120),
                DispatchOverrides {
                    disable_cutlass_nvfp4: true,
                    ..Default::default()
                }
            ),
            KernelPlan::Nvfp4Wmma
        );
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::ScalarFp8,
                GemmShape::new(64, 2560, 5120),
                DispatchOverrides {
                    inhibit_cublaslt: true,
                    ..Default::default()
                }
            ),
            KernelPlan::ScalarFp8Dequant
        );

        // Unaligned shapes fall back cleanly instead of selecting misaligned tensor-core kernels.
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::BlockFp8Dense,
                GemmShape::new(64, 192, 256),
                DispatchOverrides::default()
            ),
            KernelPlan::BlockFp8SimtTiled
        );
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 48, 32),
                DispatchOverrides::default()
            ),
            KernelPlan::Nvfp4Wmma
        );
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::Nvfp4Dense,
                GemmShape::new(64, 48, 16),
                DispatchOverrides::default()
            ),
            KernelPlan::DequantFallback
        );
        assert_eq!(
            select_plan(
                sm121,
                QuantOp::Marlin,
                GemmShape::new(8, 32, 32),
                DispatchOverrides::default()
            ),
            KernelPlan::GptqFallback
        );

        // Pre-Ampere (Turing sm_75): LUT-only for FP4, never WMMA/Marlin/FP8 TC.
        let sm75 = GpuCaps::from_cc(7, 5, CompiledKernelSet::all_cuda());
        assert_eq!(
            select_plan(
                sm75,
                QuantOp::Nvfp4Dense,
                GemmShape::new(8, 2560, 5120),
                DispatchOverrides::default()
            ),
            KernelPlan::Nvfp4SimtLut
        );
        assert_eq!(
            select_plan(
                sm75,
                QuantOp::Mxfp4Dense,
                GemmShape::new(8, 2560, 5120),
                DispatchOverrides::default()
            ),
            KernelPlan::Mxfp4SimtLut
        );
        assert_eq!(
            select_plan(
                sm75,
                QuantOp::Marlin,
                GemmShape::new(8, 2560, 5120),
                DispatchOverrides::default()
            ),
            KernelPlan::GptqFallback
        );
        assert_eq!(
            select_plan(
                sm75,
                QuantOp::BlockFp8Dense,
                GemmShape::new(8, 2560, 5120),
                DispatchOverrides::default()
            ),
            KernelPlan::DequantFallback
        );

        // CPU / no-CUDA MXFP4 with MXFP4_DP4A=1 selects Mxfp4Dp4aCpuRef.
        let cpu_like = GpuCaps::from_cc(0, 0, CompiledKernelSet::none());
        assert_eq!(
            select_plan(
                cpu_like,
                QuantOp::Mxfp4Dense,
                GemmShape::new(8, 256, 256),
                DispatchOverrides {
                    mxfp4_dp4a_cpu_ref: true,
                    ..Default::default()
                }
            ),
            KernelPlan::Mxfp4Dp4aCpuRef
        );
    }
}
