//! Native AMD ROCm/HIP Fused Indexed Sparse MoE Kernels & Wavefront-Aware Dispatch.
//!
//! Closes the native AMD GPU fused sparse MoE gap for 256-expert `top_k = 8` architectures
//! (Zen 7, Zen 8, Satori) across both dense (`F32`/`F16`/`BF16`) and MLX affine 4-bit
//! (`group_size = 64`) expert weights on:
//! - AMD Ryzen AI Strix Halo / Strix Point (`RDNA3.5`, `gfx1151`/`gfx1150`, Wave32)
//! - AMD Radeon `RDNA3` / `RDNA4` (`gfx1100`, `gfx1201`, Wave32)
//! - AMD Instinct `CDNA2` / `CDNA3` / `CDNA4` (`gfx90a`, `gfx942`, `gfx950`, Wave64)
//!
//! All indexing, SwiGLU activation + clamping, top-k weighted combine, and MLX affine Q4
//! group-64 dequantization contracts match `src/rocm/moe.hip.cpp` and share exact numerical
//! parity with [`crate::metal::moe::cpu_indexed_moe_reference`] and
//! [`crate::metal::moe::cpu_indexed_moe_q4_g64_reference`] so every invariant is verified on
//! CPU without dispatching to GPU hardware.

use hanzo_ml::{DType, Result};
use hanzo_quant::rocm_dispatch::RocmArch;

use crate::metal::moe::{
    cpu_indexed_moe_q4_g64_reference, cpu_indexed_moe_reference, MetalIndexedMoeConfig,
};

#[cfg(feature = "rocm")]
use half::{bf16, f16};
#[cfg(feature = "rocm")]
use hanzo_ml::rocm_backend::{RocmDevice, RocmStorage, RocmStorageSlice};
#[cfg(feature = "rocm")]
use hanzo_ml::{Device, Layout, Shape, Storage, Tensor};
#[cfg(feature = "rocm")]
use hanzo_quant::{AfqBits, AfqGroupSize, AfqInner};
#[cfg(feature = "rocm")]
use std::ffi::c_void;

/// Number of output rows computed per HIP threadblock (4 wavefronts per block).
pub const ROCM_INDEXED_MOE_ROWS_PER_BLOCK: usize = 4;

/// AMD RDNA3 / RDNA3.5 (`gfx1151` Strix Halo) / RDNA4 native wavefront width.
pub const ROCM_INDEXED_MOE_WAVEFRONT_RDNA: usize = 32;

/// AMD Instinct CDNA2 / CDNA3 / CDNA4 (`gfx90a`/`gfx942`/`gfx950`) native wavefront width.
pub const ROCM_INDEXED_MOE_WAVEFRONT_CDNA: usize = 64;

/// Threads per block for 1D/2D elementwise SwiGLU & weighted scatter-add combine kernels.
pub const ROCM_INDEXED_MOE_COMBINE_BLOCK: usize = 256;

/// Native group size for MLX affine 4-bit quantized expert weights (`Zen7-35B-A3B-mlx-4bit`).
pub const ROCM_INDEXED_MOE_Q4_GROUP_SIZE: usize = 64;

/// Number of 4-bit quantized weights packed LSB-first into each `u32` word.
pub const ROCM_INDEXED_MOE_Q4_PER_U32: usize = 8;

/// Environment variable that disables the native ROCm indexed-MoE dispatch path at runtime.
pub const ENV_DISABLE_ROCM_INDEXED_MOE: &str = "HANZO_DISABLE_ROCM_INDEXED_MOE";

/// Embedded HIP C++ source for native AMD ROCm indexed sparse MoE kernels.
pub const ROCM_INDEXED_MOE_SOURCE: &str = include_str!("moe.hip.cpp");

#[cfg(feature = "rocm")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub(super) fn rocm_indexed_moe_gemv_f32(
            x: *const c_void,
            weights: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_gemv_f16(
            x: *const c_void,
            weights: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_gemv_bf16(
            x: *const c_void,
            weights: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_act_f32(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_act_f16(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_act_bf16(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_combine_f32(
            gate: *const c_void,
            up: *const c_void,
            topk_weights: *const f32,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            apply_swiglu: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_combine_f16(
            gate: *const c_void,
            up: *const c_void,
            topk_weights: *const f32,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            apply_swiglu: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_swiglu_combine_bf16(
            gate: *const c_void,
            up: *const c_void,
            topk_weights: *const f32,
            out: *mut c_void,
            num_tokens: u32,
            top_k: u32,
            dim: u32,
            apply_swiglu: u32,
            has_limit: u32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_q4_group64_f32(
            x: *const c_void,
            w_q: *const u32,
            scales: *const c_void,
            biases: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            num_groups: u32,
            packed_words: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_q4_group64_f16(
            x: *const c_void,
            w_q: *const u32,
            scales: *const c_void,
            biases: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            num_groups: u32,
            packed_words: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;

        pub(super) fn rocm_indexed_moe_q4_group64_bf16(
            x: *const c_void,
            w_q: *const u32,
            scales: *const c_void,
            biases: *const c_void,
            topk_ids: *const u32,
            out: *mut c_void,
            num_tokens: u32,
            num_experts: u32,
            top_k: u32,
            out_dim: u32,
            in_dim: u32,
            num_groups: u32,
            packed_words: u32,
            input_per_route: u32,
            wavefront_size: u32,
            stream: i64,
        ) -> i32;
    }
}

/// Returns whether native AMD ROCm indexed sparse MoE kernels are compiled in and enabled.
///
/// This is a pure compile-time + environment-flag check and performs zero GPU probing.
pub fn rocm_indexed_moe_available() -> bool {
    if !cfg!(feature = "rocm") {
        return false;
    }
    !matches!(
        std::env::var(ENV_DISABLE_ROCM_INDEXED_MOE)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

/// Resolve the native HIP wavefront width (`32` for RDNA3/3.5 `gfx11xx` & RDNA4 `gfx12xx`,
/// `64` for Instinct CDNA `gfx9xx`) from a `gcnArchName` target string.
pub fn rocm_wavefront_size_for_arch(gcn_arch: &str) -> usize {
    RocmArch::from_gcn_arch_name(gcn_arch).wavefront_size() as usize
}

/// Comparison predicate opcode shared with `rocm_safe_cmp_mask` in `src/rocm/moe.hip.cpp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RocmSafeCmpOp {
    Gt = 0,
    Ge = 1,
    Lt = 2,
    Le = 3,
    Eq = 4,
    Ne = 5,
}

/// Geometry, fusion, and wavefront configuration for native AMD ROCm indexed sparse MoE execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RocmIndexedMoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// Optional SwiGLU clamp limit (`gate <= limit`, `up in [-limit, limit]`).
    pub swiglu_limit: Option<f32>,
    /// Group size for MLX affine 4-bit quantized expert weights (must be 64 for Q4_G64).
    pub q4_group_size: usize,
    /// Native wavefront width (`32` for RDNA3/3.5 `gfx1151`, `64` for CDNA `gfx90a`/`gfx942`/`gfx950`).
    pub wavefront_size: usize,
}

impl RocmIndexedMoeConfig {
    /// Construct a new ROCm indexed MoE configuration defaulting to Wave32 (`gfx1151` Strix Halo),
    /// MLX `group_size = 64`, and no SwiGLU clamp.
    pub fn new(
        num_experts: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Self {
        Self {
            num_experts,
            top_k,
            hidden_dim,
            intermediate_dim,
            swiglu_limit: None,
            q4_group_size: ROCM_INDEXED_MOE_Q4_GROUP_SIZE,
            wavefront_size: ROCM_INDEXED_MOE_WAVEFRONT_RDNA,
        }
    }

    /// Canonical Zen 7 / Zen 8 / Satori 256-expert `top_k = 8` geometry for Strix Halo (`gfx1151`, Wave32).
    pub fn zen7_default() -> Self {
        Self::new(256, 8, 2048, 512)
    }

    /// Canonical Zen 7 / Zen 8 / Satori 256-expert `top_k = 8` geometry for AMD Instinct CDNA (Wave64).
    pub fn zen7_cdna() -> Self {
        Self::zen7_default().with_wavefront_size(ROCM_INDEXED_MOE_WAVEFRONT_CDNA)
    }

    /// Configure an optional SwiGLU clamp limit (DeepSeek-V4 / Zen 7).
    #[must_use]
    pub fn with_swiglu_limit(mut self, swiglu_limit: Option<f32>) -> Self {
        self.swiglu_limit = swiglu_limit;
        self
    }

    /// Configure the affine 4-bit quantization group size.
    #[must_use]
    pub fn with_q4_group_size(mut self, q4_group_size: usize) -> Self {
        self.q4_group_size = q4_group_size;
        self
    }

    /// Configure the target HIP wavefront width (`32` for RDNA, `64` for CDNA).
    #[must_use]
    pub fn with_wavefront_size(mut self, wavefront_size: usize) -> Self {
        self.wavefront_size = wavefront_size;
        self
    }

    /// Configure wavefront width from a GCN architecture target string (e.g. `"gfx1151"`, `"gfx942"`).
    #[must_use]
    pub fn with_gcn_arch(mut self, gcn_arch: &str) -> Self {
        self.wavefront_size = rocm_wavefront_size_for_arch(gcn_arch);
        self
    }

    /// Configure wavefront width from a classified [`RocmArch`].
    #[must_use]
    pub fn for_rocm_arch(mut self, arch: &RocmArch) -> Self {
        self.wavefront_size = arch.wavefront_size() as usize;
        self
    }

    /// Convert into the backend-neutral reference configuration shared with [`crate::metal::moe`].
    pub fn to_reference_config(&self) -> MetalIndexedMoeConfig {
        MetalIndexedMoeConfig::new(
            self.num_experts,
            self.top_k,
            self.hidden_dim,
            self.intermediate_dim,
        )
        .with_swiglu_limit(self.swiglu_limit)
        .with_q4_group_size(self.q4_group_size)
    }

    /// Validate dense/general ROCm indexed MoE geometry, wavefront width, and parameter bounds.
    pub fn validate(&self) -> Result<()> {
        if self.num_experts == 0 {
            hanzo_ml::bail!("RocmIndexedMoeConfig: num_experts must be > 0");
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("RocmIndexedMoeConfig: top_k must be > 0");
        }
        if self.top_k > self.num_experts {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: top_k ({}) exceeds num_experts ({})",
                self.top_k,
                self.num_experts
            );
        }
        if self.hidden_dim == 0 || self.intermediate_dim == 0 {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: hidden_dim ({}) and intermediate_dim ({}) must be > 0",
                self.hidden_dim,
                self.intermediate_dim
            );
        }
        if self.wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_RDNA
            && self.wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_CDNA
        {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: wavefront_size ({}) must be 32 (RDNA) or 64 (CDNA)",
                self.wavefront_size
            );
        }
        for (name, val) in [
            ("num_experts", self.num_experts),
            ("top_k", self.top_k),
            ("hidden_dim", self.hidden_dim),
            ("intermediate_dim", self.intermediate_dim),
        ] {
            if u32::try_from(val).is_err() {
                hanzo_ml::bail!("RocmIndexedMoeConfig: {name} ({val}) overflows u32");
            }
        }
        if let Some(limit) = self.swiglu_limit {
            if !limit.is_finite() || limit <= 0.0 {
                hanzo_ml::bail!(
                    "RocmIndexedMoeConfig: swiglu_limit ({limit}) must be finite and > 0"
                );
            }
        }
        Ok(())
    }

    /// Validate MLX affine 4-bit (`group_size = 64`) ROCm indexed MoE geometry constraints.
    pub fn validate_q4(&self) -> Result<()> {
        self.validate()?;
        if self.q4_group_size != ROCM_INDEXED_MOE_Q4_GROUP_SIZE {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: Q4 kernel requires q4_group_size == {}, got {}",
                ROCM_INDEXED_MOE_Q4_GROUP_SIZE,
                self.q4_group_size
            );
        }
        if !self.hidden_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: hidden_dim ({}) must be a multiple of q4_group_size ({})",
                self.hidden_dim,
                self.q4_group_size
            );
        }
        if !self.intermediate_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "RocmIndexedMoeConfig: intermediate_dim ({}) must be a multiple of q4_group_size ({})",
                self.intermediate_dim,
                self.q4_group_size
            );
        }
        Ok(())
    }
}

/// HIP launch grid and block dimensions returned by [`RocmIndexedMoeDispatch`] planners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmDispatchGrid {
    pub grid: (usize, usize, usize),
    pub block: (usize, usize, usize),
}

#[cfg(feature = "rocm")]
fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val)
        .map_err(|_| hanzo_ml::Error::Msg(format!("ROCm indexed MoE: {label} ({val}) > u32::MAX")))
}

#[cfg(feature = "rocm")]
fn rocm_ptr_at(storage: &Storage, layout: &Layout, name: &str) -> Result<*const c_void> {
    let Storage::Rocm(rs) = storage else {
        hanzo_ml::bail!("ROCm indexed MoE: {name} must be a ROCm tensor");
    };
    let off = layout.start_offset();
    let ptr = match &rs.slice {
        RocmStorageSlice::F32(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::F16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::BF16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::U32(m) => unsafe { m.offset_ptr(off) },
        other => hanzo_ml::bail!(
            "ROCm indexed MoE: {name} unsupported ROCm dtype {:?}",
            other.dtype()
        ),
    };
    Ok(ptr as *const c_void)
}

#[cfg(feature = "rocm")]
fn alloc_rocm_uninit<S: Into<Shape>>(
    dev: &RocmDevice,
    shape: S,
    dtype: DType,
) -> Result<(RocmStorage, *mut c_void, Shape)> {
    let shape: Shape = shape.into();
    let elems = shape.elem_count();
    let storage = match dtype {
        DType::F32 => RocmStorage {
            slice: RocmStorageSlice::F32(dev.alloc::<f32>(elems)?),
            device: dev.clone(),
        },
        DType::F16 => RocmStorage {
            slice: RocmStorageSlice::F16(dev.alloc::<f16>(elems)?),
            device: dev.clone(),
        },
        DType::BF16 => RocmStorage {
            slice: RocmStorageSlice::BF16(dev.alloc::<bf16>(elems)?),
            device: dev.clone(),
        },
        other => hanzo_ml::bail!("ROCm indexed MoE: unsupported output dtype {other:?}"),
    };
    let ptr = match &storage.slice {
        RocmStorageSlice::F32(m) => m.as_ptr() as *mut c_void,
        RocmStorageSlice::F16(m) => m.as_ptr() as *mut c_void,
        RocmStorageSlice::BF16(m) => m.as_ptr() as *mut c_void,
        _ => unreachable!(),
    };
    Ok((storage, ptr, shape))
}

/// Dispatcher & wavefront-aware launch planner for native AMD ROCm indexed sparse MoE kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RocmIndexedMoeDispatch {
    config: RocmIndexedMoeConfig,
}

impl RocmIndexedMoeDispatch {
    /// Validate configuration and build a dispatcher.
    pub fn new(config: RocmIndexedMoeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Access the validated MoE geometry & wavefront configuration.
    pub fn config(&self) -> &RocmIndexedMoeConfig {
        &self.config
    }

    /// Resolve the dense indexed MoE GEMV HIP kernel symbol for `dtype`.
    pub fn gemv_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("rocm_indexed_moe_gemv_f32"),
            DType::F16 => Some("rocm_indexed_moe_gemv_f16"),
            DType::BF16 => Some("rocm_indexed_moe_gemv_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU activation HIP kernel symbol for `dtype`.
    pub fn swiglu_act_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("rocm_indexed_moe_swiglu_act_f32"),
            DType::F16 => Some("rocm_indexed_moe_swiglu_act_f16"),
            DType::BF16 => Some("rocm_indexed_moe_swiglu_act_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU + top-k weighted scatter-add combine HIP kernel symbol for `dtype`.
    pub fn swiglu_combine_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("rocm_indexed_moe_swiglu_combine_f32"),
            DType::F16 => Some("rocm_indexed_moe_swiglu_combine_f16"),
            DType::BF16 => Some("rocm_indexed_moe_swiglu_combine_bf16"),
            _ => None,
        }
    }

    /// Resolve the MLX affine Q4 `group_size = 64` indexed MoE HIP kernel symbol for `dtype`.
    pub fn q4_group64_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("rocm_indexed_moe_q4_group64_f32"),
            DType::F16 => Some("rocm_indexed_moe_q4_group64_f16"),
            DType::BF16 => Some("rocm_indexed_moe_q4_group64_bf16"),
            _ => None,
        }
    }

    /// Compute wavefront-aware HIP grid/block dimensions for indexed MoE GEMV (`f32`/`f16`/`bf16`).
    pub fn gemv_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
        wavefront_size: usize,
    ) -> Result<RocmDispatchGrid> {
        if num_tokens == 0 || top_k == 0 || out_dim == 0 {
            hanzo_ml::bail!(
                "RocmIndexedMoeDispatch: non-zero dims required (tokens={num_tokens}, top_k={top_k}, out_dim={out_dim})"
            );
        }
        if wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_RDNA
            && wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_CDNA
        {
            hanzo_ml::bail!(
                "RocmIndexedMoeDispatch: wavefront_size ({wavefront_size}) must be 32 or 64"
            );
        }
        Ok(RocmDispatchGrid {
            grid: (
                out_dim.div_ceil(ROCM_INDEXED_MOE_ROWS_PER_BLOCK),
                top_k,
                num_tokens,
            ),
            block: (wavefront_size, ROCM_INDEXED_MOE_ROWS_PER_BLOCK, 1),
        })
    }

    /// Compute wavefront-aware HIP grid/block dimensions for Q4 group-64 indexed MoE GEMV.
    pub fn q4_group64_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
        wavefront_size: usize,
    ) -> Result<RocmDispatchGrid> {
        Self::gemv_dispatch_grid(num_tokens, top_k, out_dim, wavefront_size)
    }

    /// Compute HIP grid/block dimensions for fused SwiGLU elementwise activation.
    pub fn swiglu_act_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        dim: usize,
    ) -> Result<RocmDispatchGrid> {
        let total = num_tokens
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(|| {
                hanzo_ml::Error::Msg("ROCm SwiGLU element count overflow".to_string())
            })?;
        if total == 0 {
            hanzo_ml::bail!(
                "RocmIndexedMoeDispatch: non-zero SwiGLU dims required (tokens={num_tokens}, top_k={top_k}, dim={dim})"
            );
        }
        Ok(RocmDispatchGrid {
            grid: (total.div_ceil(ROCM_INDEXED_MOE_COMBINE_BLOCK), 1, 1),
            block: (ROCM_INDEXED_MOE_COMBINE_BLOCK, 1, 1),
        })
    }

    /// Compute HIP grid/block dimensions for fused SwiGLU + top-k weighted scatter-add combine.
    pub fn swiglu_combine_dispatch_grid(num_tokens: usize, dim: usize) -> Result<RocmDispatchGrid> {
        if num_tokens == 0 || dim == 0 {
            hanzo_ml::bail!(
                "RocmIndexedMoeDispatch: non-zero combine dims required (tokens={num_tokens}, dim={dim})"
            );
        }
        Ok(RocmDispatchGrid {
            grid: (dim.div_ceil(ROCM_INDEXED_MOE_COMBINE_BLOCK), num_tokens, 1),
            block: (ROCM_INDEXED_MOE_COMBINE_BLOCK, 1, 1),
        })
    }

    /// Plan GEMV launch grid using this dispatcher's configured `top_k` and `wavefront_size`.
    pub fn plan_gemv(&self, num_tokens: usize, out_dim: usize) -> Result<RocmDispatchGrid> {
        Self::gemv_dispatch_grid(
            num_tokens,
            self.config.top_k,
            out_dim,
            self.config.wavefront_size,
        )
    }

    /// Plan Q4_G64 launch grid using this dispatcher's configured `top_k` and `wavefront_size`.
    pub fn plan_q4_group64(&self, num_tokens: usize, out_dim: usize) -> Result<RocmDispatchGrid> {
        Self::q4_group64_dispatch_grid(
            num_tokens,
            self.config.top_k,
            out_dim,
            self.config.wavefront_size,
        )
    }

    #[cfg(feature = "rocm")]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemv(
        &self,
        dev: &RocmDevice,
        x: &Tensor,
        weights: &Tensor,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        if Self::gemv_kernel_name(dtype).is_none() {
            hanzo_ml::bail!("Unsupported ROCm indexed MoE GEMV dtype: {dtype:?}");
        }
        let (out_storage, out_ptr, out_shape) =
            alloc_rocm_uninit(dev, (num_tokens, self.config.top_k, out_dim), dtype)?;

        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = weights.storage_and_layout();
        let (ids_s, ids_l) = topk_ids.storage_and_layout();
        let x_ptr = rocm_ptr_at(&xs, xl, "x")?;
        let w_ptr = rocm_ptr_at(&ws, wl, "weights")?;
        let ids_ptr = rocm_ptr_at(&ids_s, ids_l, "topk_ids")? as *const u32;

        let nt = to_u32(num_tokens, "num_tokens")?;
        let ne = to_u32(self.config.num_experts, "num_experts")?;
        let tk = to_u32(self.config.top_k, "top_k")?;
        let od = to_u32(out_dim, "out_dim")?;
        let id = to_u32(in_dim, "in_dim")?;
        let ipr = u32::from(input_per_route);
        let wf = to_u32(self.config.wavefront_size, "wavefront_size")?;
        let stream = dev.stream().as_raw() as i64;

        let status = unsafe {
            match dtype {
                DType::F32 => ffi::rocm_indexed_moe_gemv_f32(
                    x_ptr, w_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ipr, wf, stream,
                ),
                DType::F16 => ffi::rocm_indexed_moe_gemv_f16(
                    x_ptr, w_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ipr, wf, stream,
                ),
                DType::BF16 => ffi::rocm_indexed_moe_gemv_bf16(
                    x_ptr, w_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ipr, wf, stream,
                ),
                _ => unreachable!(),
            }
        };
        drop(xs);
        drop(ws);
        drop(ids_s);
        if status != 0 {
            hanzo_ml::bail!("rocm_indexed_moe_gemv HIP launch failed with status {status}");
        }
        Ok(Tensor::from_storage(
            Storage::Rocm(out_storage),
            out_shape,
            hanzo_ml::op::BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "rocm")]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_q4_group64(
        &self,
        dev: &RocmDevice,
        x: &Tensor,
        inner: &AfqInner<'_>,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        if Self::q4_group64_kernel_name(dtype).is_none() {
            hanzo_ml::bail!("Unsupported ROCm indexed MoE Q4_G64 dtype: {dtype:?}");
        }
        let (out_storage, out_ptr, out_shape) =
            alloc_rocm_uninit(dev, (num_tokens, self.config.top_k, out_dim), dtype)?;

        let w_q = inner.w_q.contiguous()?;
        let scales = inner.scales.contiguous()?;
        let biases = inner.biases.contiguous()?;

        let (xs, xl) = x.storage_and_layout();
        let (wqs, wql) = w_q.storage_and_layout();
        let (scs, scl) = scales.storage_and_layout();
        let (bis, bil) = biases.storage_and_layout();
        let (ids_s, ids_l) = topk_ids.storage_and_layout();

        let x_ptr = rocm_ptr_at(&xs, xl, "x")?;
        let wq_ptr = rocm_ptr_at(&wqs, wql, "w_q")? as *const u32;
        let sc_ptr = rocm_ptr_at(&scs, scl, "scales")?;
        let bi_ptr = rocm_ptr_at(&bis, bil, "biases")?;
        let ids_ptr = rocm_ptr_at(&ids_s, ids_l, "topk_ids")? as *const u32;

        let num_groups = in_dim / ROCM_INDEXED_MOE_Q4_GROUP_SIZE;
        let packed_words = in_dim / ROCM_INDEXED_MOE_Q4_PER_U32;
        let nt = to_u32(num_tokens, "num_tokens")?;
        let ne = to_u32(self.config.num_experts, "num_experts")?;
        let tk = to_u32(self.config.top_k, "top_k")?;
        let od = to_u32(out_dim, "out_dim")?;
        let id = to_u32(in_dim, "in_dim")?;
        let ng = to_u32(num_groups, "num_groups")?;
        let pw = to_u32(packed_words, "packed_words")?;
        let ipr = u32::from(input_per_route);
        let wf = to_u32(self.config.wavefront_size, "wavefront_size")?;
        let stream = dev.stream().as_raw() as i64;

        let status = unsafe {
            match dtype {
                DType::F32 => ffi::rocm_indexed_moe_q4_group64_f32(
                    x_ptr, wq_ptr, sc_ptr, bi_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ng, pw,
                    ipr, wf, stream,
                ),
                DType::F16 => ffi::rocm_indexed_moe_q4_group64_f16(
                    x_ptr, wq_ptr, sc_ptr, bi_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ng, pw,
                    ipr, wf, stream,
                ),
                DType::BF16 => ffi::rocm_indexed_moe_q4_group64_bf16(
                    x_ptr, wq_ptr, sc_ptr, bi_ptr, ids_ptr, out_ptr, nt, ne, tk, od, id, ng, pw,
                    ipr, wf, stream,
                ),
                _ => unreachable!(),
            }
        };
        drop(xs);
        drop(wqs);
        drop(scs);
        drop(bis);
        drop(ids_s);
        if status != 0 {
            hanzo_ml::bail!("rocm_indexed_moe_q4_group64 HIP launch failed with status {status}");
        }
        Ok(Tensor::from_storage(
            Storage::Rocm(out_storage),
            out_shape,
            hanzo_ml::op::BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "rocm")]
    fn dispatch_swiglu_act(
        &self,
        dev: &RocmDevice,
        gate: &Tensor,
        up: &Tensor,
        num_tokens: usize,
        dim: usize,
    ) -> Result<Tensor> {
        let dtype = gate.dtype();
        if Self::swiglu_act_kernel_name(dtype).is_none() {
            hanzo_ml::bail!("Unsupported ROCm indexed MoE SwiGLU dtype: {dtype:?}");
        }
        let (out_storage, out_ptr, out_shape) =
            alloc_rocm_uninit(dev, (num_tokens, self.config.top_k, dim), dtype)?;

        let (gs, gl) = gate.storage_and_layout();
        let (us, ul) = up.storage_and_layout();
        let g_ptr = rocm_ptr_at(&gs, gl, "gate")?;
        let u_ptr = rocm_ptr_at(&us, ul, "up")?;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let nt = to_u32(num_tokens, "num_tokens")?;
        let tk = to_u32(self.config.top_k, "top_k")?;
        let d = to_u32(dim, "dim")?;
        let stream = dev.stream().as_raw() as i64;

        let status = unsafe {
            match dtype {
                DType::F32 => ffi::rocm_indexed_moe_swiglu_act_f32(
                    g_ptr,
                    u_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                DType::F16 => ffi::rocm_indexed_moe_swiglu_act_f16(
                    g_ptr,
                    u_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                DType::BF16 => ffi::rocm_indexed_moe_swiglu_act_bf16(
                    g_ptr,
                    u_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                _ => unreachable!(),
            }
        };
        drop(gs);
        drop(us);
        if status != 0 {
            hanzo_ml::bail!("rocm_indexed_moe_swiglu_act HIP launch failed with status {status}");
        }
        Ok(Tensor::from_storage(
            Storage::Rocm(out_storage),
            out_shape,
            hanzo_ml::op::BackpropOp::none(),
            false,
        ))
    }

    /// Dispatch fused SwiGLU (when `apply_swiglu = true`) + top-k weighted scatter-add combine.
    #[cfg(feature = "rocm")]
    pub fn dispatch_swiglu_combine(
        &self,
        gate: &Tensor,
        up: &Tensor,
        topk_weights: &Tensor,
        apply_swiglu: bool,
    ) -> Result<Option<Tensor>> {
        let Device::Rocm(dev) = gate.device() else {
            return Ok(None);
        };
        let dtype = gate.dtype();
        if Self::swiglu_combine_kernel_name(dtype).is_none() || up.dtype() != dtype {
            return Ok(None);
        }
        let (num_tokens, top_k, dim) = gate.dims3()?;
        if top_k != self.config.top_k || up.dims() != [num_tokens, top_k, dim] {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(Tensor::zeros((0, dim), dtype, gate.device())?));
        }

        let gate = gate.contiguous()?;
        let up = up.contiguous()?;
        let tw_f32 = topk_weights
            .reshape((num_tokens, top_k))?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let (out_storage, out_ptr, out_shape) = alloc_rocm_uninit(dev, (num_tokens, dim), dtype)?;
        let (gs, gl) = gate.storage_and_layout();
        let (us, ul) = up.storage_and_layout();
        let (tws, twl) = tw_f32.storage_and_layout();
        let g_ptr = rocm_ptr_at(&gs, gl, "gate")?;
        let u_ptr = rocm_ptr_at(&us, ul, "up")?;
        let tw_ptr = rocm_ptr_at(&tws, twl, "topk_weights")? as *const f32;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let nt = to_u32(num_tokens, "num_tokens")?;
        let tk = to_u32(top_k, "top_k")?;
        let d = to_u32(dim, "dim")?;
        let apply = u32::from(apply_swiglu);
        let stream = dev.stream().as_raw() as i64;

        let status = unsafe {
            match dtype {
                DType::F32 => ffi::rocm_indexed_moe_swiglu_combine_f32(
                    g_ptr,
                    u_ptr,
                    tw_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    apply,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                DType::F16 => ffi::rocm_indexed_moe_swiglu_combine_f16(
                    g_ptr,
                    u_ptr,
                    tw_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    apply,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                DType::BF16 => ffi::rocm_indexed_moe_swiglu_combine_bf16(
                    g_ptr,
                    u_ptr,
                    tw_ptr,
                    out_ptr,
                    nt,
                    tk,
                    d,
                    apply,
                    has_limit,
                    swiglu_limit,
                    stream,
                ),
                _ => unreachable!(),
            }
        };
        drop(gs);
        drop(us);
        drop(tws);
        if status != 0 {
            hanzo_ml::bail!(
                "rocm_indexed_moe_swiglu_combine HIP launch failed with status {status}"
            );
        }
        Ok(Some(Tensor::from_storage(
            Storage::Rocm(out_storage),
            out_shape,
            hanzo_ml::op::BackpropOp::none(),
            false,
        )))
    }

    /// Execute dense (`F32`/`F16`/`BF16`) native AMD ROCm indexed sparse MoE forward:
    /// `gate -> up -> SwiGLU -> down -> top-k weighted combine`.
    #[cfg(feature = "rocm")]
    pub fn try_forward_unquantized(
        &self,
        xs_flat: &Tensor,
        gate_w: &Tensor,
        up_w: &Tensor,
        down_w: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Rocm(dev) = xs_flat.device() else {
            return Ok(None);
        };
        let dtype = xs_flat.dtype();
        if Self::gemv_kernel_name(dtype).is_none()
            || gate_w.dtype() != dtype
            || up_w.dtype() != dtype
            || down_w.dtype() != dtype
            || topk_ids.dtype() != DType::U32
        {
            return Ok(None);
        }

        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let (ge, gi, gh) = gate_w.dims3()?;
        let (ue, ui, uh) = up_w.dims3()?;
        let (de, dh, di) = down_w.dims3()?;
        if hidden_dim != self.config.hidden_dim
            || ge != self.config.num_experts
            || ue != self.config.num_experts
            || de != self.config.num_experts
            || gi != self.config.intermediate_dim
            || ui != self.config.intermediate_dim
            || di != self.config.intermediate_dim
            || gh != hidden_dim
            || uh != hidden_dim
            || dh != hidden_dim
        {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(xs_flat.zeros_like()?));
        }

        let xs_flat = xs_flat.contiguous()?;
        let gate_w = gate_w.contiguous()?;
        let up_w = up_w.contiguous()?;
        let down_w = down_w.contiguous()?;
        let topk_ids = topk_ids
            .reshape((num_tokens, self.config.top_k))?
            .contiguous()?;

        let gate = self.dispatch_gemv(
            dev,
            &xs_flat,
            &gate_w,
            &topk_ids,
            num_tokens,
            self.config.intermediate_dim,
            hidden_dim,
            false,
        )?;
        let up = self.dispatch_gemv(
            dev,
            &xs_flat,
            &up_w,
            &topk_ids,
            num_tokens,
            self.config.intermediate_dim,
            hidden_dim,
            false,
        )?;
        let hidden =
            self.dispatch_swiglu_act(dev, &gate, &up, num_tokens, self.config.intermediate_dim)?;
        let down = self.dispatch_gemv(
            dev,
            &hidden,
            &down_w,
            &topk_ids,
            num_tokens,
            hidden_dim,
            self.config.intermediate_dim,
            true,
        )?;
        self.dispatch_swiglu_combine(&down, &down, topk_weights, false)
    }

    /// Execute MLX affine 4-bit (`group_size = 64`) native AMD ROCm indexed sparse MoE forward:
    /// `q4_g64 gate -> q4_g64 up -> SwiGLU -> q4_g64 down -> top-k weighted combine`.
    #[cfg(feature = "rocm")]
    pub fn try_forward_q4_group64(
        &self,
        xs_flat: &Tensor,
        gate: &AfqInner<'_>,
        up: &AfqInner<'_>,
        down: &AfqInner<'_>,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Rocm(dev) = xs_flat.device() else {
            return Ok(None);
        };
        if self.config.validate_q4().is_err() {
            return Ok(None);
        }
        if gate.bits != AfqBits::Four
            || up.bits != AfqBits::Four
            || down.bits != AfqBits::Four
            || gate.group_size != AfqGroupSize::Med
            || up.group_size != AfqGroupSize::Med
            || down.group_size != AfqGroupSize::Med
            || gate.bias.is_some()
            || up.bias.is_some()
            || down.bias.is_some()
            || topk_ids.dtype() != DType::U32
        {
            return Ok(None);
        }

        let mm_dtype = gate.scales.dtype();
        if Self::q4_group64_kernel_name(mm_dtype).is_none()
            || gate.biases.dtype() != mm_dtype
            || up.scales.dtype() != mm_dtype
            || up.biases.dtype() != mm_dtype
            || down.scales.dtype() != mm_dtype
            || down.biases.dtype() != mm_dtype
            || gate.w_q.dtype() != DType::U32
            || up.w_q.dtype() != DType::U32
            || down.w_q.dtype() != DType::U32
        {
            return Ok(None);
        }

        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let e = self.config.num_experts;
        let inter = self.config.intermediate_dim;
        let h_packed = hidden_dim / ROCM_INDEXED_MOE_Q4_PER_U32;
        let h_groups = hidden_dim / ROCM_INDEXED_MOE_Q4_GROUP_SIZE;
        let i_packed = inter / ROCM_INDEXED_MOE_Q4_PER_U32;
        let i_groups = inter / ROCM_INDEXED_MOE_Q4_GROUP_SIZE;

        if hidden_dim != self.config.hidden_dim
            || gate.w_q.dims() != [e, inter, h_packed]
            || gate.scales.dims() != [e, inter, h_groups]
            || gate.biases.dims() != [e, inter, h_groups]
            || up.w_q.dims() != [e, inter, h_packed]
            || up.scales.dims() != [e, inter, h_groups]
            || up.biases.dims() != [e, inter, h_groups]
            || down.w_q.dims() != [e, hidden_dim, i_packed]
            || down.scales.dims() != [e, hidden_dim, i_groups]
            || down.biases.dims() != [e, hidden_dim, i_groups]
        {
            return Ok(None);
        }
        if num_tokens == 0 {
            return Ok(Some(xs_flat.zeros_like()?));
        }

        let orig_dtype = xs_flat.dtype();
        let x_mm = if orig_dtype == mm_dtype {
            xs_flat.contiguous()?
        } else {
            xs_flat.to_dtype(mm_dtype)?.contiguous()?
        };
        let topk_ids = topk_ids
            .reshape((num_tokens, self.config.top_k))?
            .contiguous()?;

        let gate_out = self.dispatch_q4_group64(
            dev, &x_mm, gate, &topk_ids, num_tokens, inter, hidden_dim, false,
        )?;
        let up_out = self.dispatch_q4_group64(
            dev, &x_mm, up, &topk_ids, num_tokens, inter, hidden_dim, false,
        )?;
        let hidden = self.dispatch_swiglu_act(dev, &gate_out, &up_out, num_tokens, inter)?;
        let down_out = self.dispatch_q4_group64(
            dev, &hidden, down, &topk_ids, num_tokens, hidden_dim, inter, true,
        )?;
        let combined =
            match self.dispatch_swiglu_combine(&down_out, &down_out, topk_weights, false)? {
                Some(t) => t,
                None => return Ok(None),
            };
        if combined.dtype() == orig_dtype {
            Ok(Some(combined))
        } else {
            Ok(Some(combined.to_dtype(orig_dtype)?))
        }
    }
}

// ============================================================================
// Shared Parity & Warp-Safe Helper References (Zero GPU Dispatch)
// ============================================================================

/// End-to-end dense ROCm indexed sparse MoE CPU reference delegating to the shared
/// [`cpu_indexed_moe_reference`] contract after validating ROCm geometry and wavefront config.
#[allow(clippy::too_many_arguments)]
pub fn rocm_cpu_indexed_moe_reference(
    config: &RocmIndexedMoeConfig,
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate()?;
    let ref_cfg = config.to_reference_config();
    cpu_indexed_moe_reference(
        &ref_cfg,
        x,
        gate_w,
        up_w,
        down_w,
        topk_ids,
        topk_weights,
        num_tokens,
    )
}

/// End-to-end Q4_G64 ROCm indexed sparse MoE CPU reference delegating to the shared
/// [`cpu_indexed_moe_q4_g64_reference`] contract after validating ROCm Q4 geometry and wavefront.
#[allow(clippy::too_many_arguments)]
pub fn rocm_cpu_indexed_moe_q4_g64_reference(
    config: &RocmIndexedMoeConfig,
    x: &[f32],
    gate_q: (&[u32], &[f32], &[f32]),
    up_q: (&[u32], &[f32], &[f32]),
    down_q: (&[u32], &[f32], &[f32]),
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate_q4()?;
    let ref_cfg = config.to_reference_config();
    cpu_indexed_moe_q4_g64_reference(
        &ref_cfg,
        x,
        gate_q,
        up_q,
        down_q,
        topk_ids,
        topk_weights,
        num_tokens,
    )
}

#[inline]
fn safe_fmax_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a > b {
        a
    } else {
        b
    }
}

/// CPU reference matching `rocm_safe_max_reduce` in `src/rocm/moe.hip.cpp` across a Wave32 or
/// Wave64 lane vector (IEEE NaN-skipping max reduction avoiding `gfx1151` missing cmp/max ops).
pub fn cpu_rocm_safe_max_reduce(lanes: &[f32], wavefront_size: usize) -> Result<f32> {
    if wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_RDNA
        && wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_CDNA
    {
        hanzo_ml::bail!(
            "cpu_rocm_safe_max_reduce: wavefront_size ({wavefront_size}) must be 32 or 64"
        );
    }
    if lanes.len() != wavefront_size {
        hanzo_ml::bail!(
            "cpu_rocm_safe_max_reduce: expected {wavefront_size} lanes, got {}",
            lanes.len()
        );
    }
    let mut acc = lanes[0];
    for &v in &lanes[1..] {
        acc = safe_fmax_f32(acc, v);
    }
    Ok(acc)
}

/// CPU reference matching `rocm_safe_cmp_mask` in `src/rocm/moe.hip.cpp` across a Wave32 or
/// Wave64 lane vector. On Wave32 (`gfx1151`), bits `32..64` are always guaranteed zero.
pub fn cpu_rocm_safe_cmp_mask(
    lhs: &[f32],
    rhs: &[f32],
    op: RocmSafeCmpOp,
    wavefront_size: usize,
) -> Result<u64> {
    if wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_RDNA
        && wavefront_size != ROCM_INDEXED_MOE_WAVEFRONT_CDNA
    {
        hanzo_ml::bail!(
            "cpu_rocm_safe_cmp_mask: wavefront_size ({wavefront_size}) must be 32 or 64"
        );
    }
    if lhs.len() != wavefront_size || rhs.len() != wavefront_size {
        hanzo_ml::bail!(
            "cpu_rocm_safe_cmp_mask: expected {wavefront_size} lanes, got lhs={} rhs={}",
            lhs.len(),
            rhs.len()
        );
    }
    let mut mask = 0u64;
    for lane in 0..wavefront_size {
        let a = lhs[lane];
        let b = rhs[lane];
        let pred = if a.is_nan() || b.is_nan() {
            op == RocmSafeCmpOp::Ne
        } else {
            match op {
                RocmSafeCmpOp::Gt => a > b,
                RocmSafeCmpOp::Ge => a >= b,
                RocmSafeCmpOp::Lt => a < b,
                RocmSafeCmpOp::Le => a <= b,
                RocmSafeCmpOp::Eq => a == b,
                RocmSafeCmpOp::Ne => a != b,
            }
        };
        if pred {
            mask |= 1u64 << lane;
        }
    }
    if wavefront_size == ROCM_INDEXED_MOE_WAVEFRONT_RDNA {
        mask &= 0xFFFF_FFFFu64;
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::moe::{dequantize_afq_q4_group64, pack_afq_q4_group64, swiglu_elem_f32};

    /// Deterministic PRNG so every CPU numerical test is 100% reproducible.
    struct Lcg(u64);

    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            #[allow(clippy::cast_precision_loss)]
            let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }

        fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length mismatch");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Independent naive FP64-accumulated MoE reference loop.
    #[allow(clippy::too_many_arguments)]
    fn naive_dense_moe_f64(
        x: &[f32],
        gate_w: &[f32],
        up_w: &[f32],
        down_w: &[f32],
        topk_ids: &[u32],
        topk_weights: &[f32],
        num_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_dim: usize,
        inter_dim: usize,
        swiglu_limit: Option<f32>,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_tokens * hidden_dim];
        for tok in 0..num_tokens {
            let mut acc = vec![0.0f64; hidden_dim];
            for slot in 0..top_k {
                let e = topk_ids[tok * top_k + slot] as usize;
                let rw = f64::from(topk_weights[tok * top_k + slot]);
                if e >= num_experts || rw == 0.0 {
                    continue;
                }
                let mut inter = vec![0.0f64; inter_dim];
                for i in 0..inter_dim {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for h in 0..hidden_dim {
                        let xv = f64::from(x[tok * hidden_dim + h]);
                        g += xv * f64::from(gate_w[(e * inter_dim + i) * hidden_dim + h]);
                        u += xv * f64::from(up_w[(e * inter_dim + i) * hidden_dim + h]);
                    }
                    if let Some(lim) = swiglu_limit {
                        let lim64 = f64::from(lim);
                        g = g.min(lim64);
                        u = u.clamp(-lim64, lim64);
                    }
                    inter[i] = (g / (1.0 + (-g).exp())) * u;
                }
                for h in 0..hidden_dim {
                    let mut d = 0.0f64;
                    for i in 0..inter_dim {
                        d += inter[i] * f64::from(down_w[(e * hidden_dim + h) * inter_dim + i]);
                    }
                    acc[h] += rw * d;
                }
            }
            for h in 0..hidden_dim {
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[tok * hidden_dim + h] = acc[h] as f32;
                }
            }
        }
        out
    }

    #[test]
    fn test_rocm_config_validation_and_zen7_presets() {
        let halo = RocmIndexedMoeConfig::zen7_default();
        assert_eq!(halo.num_experts, 256);
        assert_eq!(halo.top_k, 8);
        assert_eq!(halo.hidden_dim, 2048);
        assert_eq!(halo.intermediate_dim, 512);
        assert_eq!(halo.q4_group_size, 64);
        assert_eq!(halo.wavefront_size, 32);
        assert!(halo.validate().is_ok());
        assert!(halo.validate_q4().is_ok());

        let cdna = RocmIndexedMoeConfig::zen7_cdna();
        assert_eq!(cdna.wavefront_size, 64);
        assert!(cdna.validate().is_ok());
        assert!(cdna.validate_q4().is_ok());

        // Reject invalid geometries, wavefronts, and SwiGLU limits.
        assert!(RocmIndexedMoeConfig::new(0, 8, 64, 64).validate().is_err());
        assert!(RocmIndexedMoeConfig::new(8, 0, 64, 64).validate().is_err());
        assert!(RocmIndexedMoeConfig::new(4, 8, 64, 64).validate().is_err());
        assert!(RocmIndexedMoeConfig::new(8, 2, 0, 64).validate().is_err());
        assert!(RocmIndexedMoeConfig::new(8, 2, 64, 0).validate().is_err());
        assert!(halo.with_wavefront_size(16).validate().is_err());
        assert!(halo.with_wavefront_size(48).validate().is_err());
        assert!(halo.with_wavefront_size(128).validate().is_err());
        assert!(halo.with_swiglu_limit(Some(0.0)).validate().is_err());
        assert!(halo.with_swiglu_limit(Some(-2.0)).validate().is_err());
        assert!(halo.with_swiglu_limit(Some(f32::NAN)).validate().is_err());
        assert!(halo.with_swiglu_limit(Some(7.0)).validate().is_ok());

        // Q4_G64 validation rejects non-64 group size or unaligned hidden/inter dims.
        assert!(halo.with_q4_group_size(32).validate_q4().is_err());
        assert!(RocmIndexedMoeConfig::new(16, 4, 96, 64)
            .validate_q4()
            .is_err());
        assert!(RocmIndexedMoeConfig::new(16, 4, 64, 80)
            .validate_q4()
            .is_err());
    }

    #[test]
    fn test_rocm_wavefront_size_resolution_rdna_and_cdna() {
        // RDNA3 / RDNA3.5 (Strix Halo gfx1151) / RDNA4 -> Wave32
        for rdna in ["gfx1151", "gfx1150", "gfx1100", "gfx1103", "gfx1201"] {
            assert_eq!(
                rocm_wavefront_size_for_arch(rdna),
                32,
                "{rdna} must use Wave32"
            );
            assert_eq!(
                RocmIndexedMoeConfig::zen7_cdna()
                    .with_gcn_arch(rdna)
                    .wavefront_size,
                32
            );
        }

        // Instinct CDNA2 / CDNA3 / CDNA4 (with or without target features) -> Wave64
        for cdna in [
            "gfx90a",
            "gfx942",
            "gfx942:sramecc+:xnack-",
            "gfx950",
            "gfx950:sramecc+",
        ] {
            assert_eq!(
                rocm_wavefront_size_for_arch(cdna),
                64,
                "{cdna} must use Wave64"
            );
            assert_eq!(
                RocmIndexedMoeConfig::zen7_default()
                    .with_gcn_arch(cdna)
                    .wavefront_size,
                64
            );
        }

        assert_eq!(
            RocmIndexedMoeConfig::zen7_default()
                .for_rocm_arch(&RocmArch::Rdna35)
                .wavefront_size,
            32
        );
        assert_eq!(
            RocmIndexedMoeConfig::zen7_default()
                .for_rocm_arch(&RocmArch::Cdna3)
                .wavefront_size,
            64
        );
    }

    #[test]
    fn test_embedded_hip_contains_all_kernel_and_helper_symbols() {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for sym in [
                RocmIndexedMoeDispatch::gemv_kernel_name(dtype).unwrap(),
                RocmIndexedMoeDispatch::swiglu_act_kernel_name(dtype).unwrap(),
                RocmIndexedMoeDispatch::swiglu_combine_kernel_name(dtype).unwrap(),
                RocmIndexedMoeDispatch::q4_group64_kernel_name(dtype).unwrap(),
            ] {
                let host_needle = format!("extern \"C\" int32_t {sym}(");
                assert!(
                    ROCM_INDEXED_MOE_SOURCE.contains(&host_needle),
                    "missing HIP host entrypoint `{sym}` in src/rocm/moe.hip.cpp"
                );
                let kernel_needle = format!("void {sym}_kernel(");
                assert!(
                    ROCM_INDEXED_MOE_SOURCE.contains(&kernel_needle),
                    "missing HIP __global__ kernel `{sym}_kernel` in src/rocm/moe.hip.cpp"
                );
            }
        }

        // Verify warp-safe gfx1151 helpers and portable warpSize handling are present.
        for required in [
            "float rocm_safe_max_reduce(",
            "uint64_t rocm_safe_cmp_mask(",
            "extern \"C\" int32_t rocm_safe_row_max_cmp_f32(",
            "warpSize == 64",
            "warpSize == 32",
            "__shfl_xor",
            "__ballot",
        ] {
            assert!(
                ROCM_INDEXED_MOE_SOURCE.contains(required),
                "missing required HIP helper/symbol `{required}` in src/rocm/moe.hip.cpp"
            );
        }

        assert!(RocmIndexedMoeDispatch::gemv_kernel_name(DType::U32).is_none());
        assert!(RocmIndexedMoeDispatch::swiglu_combine_kernel_name(DType::U8).is_none());
        assert!(RocmIndexedMoeDispatch::q4_group64_kernel_name(DType::I64).is_none());
    }

    #[test]
    fn test_rocm_dispatch_grid_sizing_wave32_and_wave64() {
        // Strix Halo (gfx1151, Wave32): M=1, top_k=8, inter=512 -> grid=(128, 8, 1), block=(32, 4, 1)
        let halo_dispatch =
            RocmIndexedMoeDispatch::new(RocmIndexedMoeConfig::zen7_default()).unwrap();
        let g_halo = halo_dispatch.plan_gemv(1, 512).unwrap();
        assert_eq!(g_halo.grid, (128, 8, 1));
        assert_eq!(g_halo.block, (32, 4, 1));
        assert_eq!(halo_dispatch.plan_q4_group64(1, 512).unwrap(), g_halo);

        // CDNA Instinct (gfx942/gfx950, Wave64): M=1, top_k=8, inter=512 -> block=(64, 4, 1)
        let cdna_dispatch = RocmIndexedMoeDispatch::new(RocmIndexedMoeConfig::zen7_cdna()).unwrap();
        let g_cdna = cdna_dispatch.plan_gemv(1, 512).unwrap();
        assert_eq!(g_cdna.grid, (128, 8, 1));
        assert_eq!(g_cdna.block, (64, 4, 1));
        assert_eq!(cdna_dispatch.plan_q4_group64(1, 512).unwrap(), g_cdna);

        // Odd out_dim rounds up cleanly along grid.x.
        let g_odd = RocmIndexedMoeDispatch::gemv_dispatch_grid(3, 8, 513, 32).unwrap();
        assert_eq!(g_odd.grid, (129, 8, 3));
        assert_eq!(g_odd.block, (32, 4, 1));

        // SwiGLU activation & weighted combine grids.
        let g_act = RocmIndexedMoeDispatch::swiglu_act_dispatch_grid(2, 8, 512).unwrap();
        assert_eq!(g_act.grid, (32, 1, 1));
        assert_eq!(g_act.block, (256, 1, 1));

        let g_comb = RocmIndexedMoeDispatch::swiglu_combine_dispatch_grid(16, 2048).unwrap();
        assert_eq!(g_comb.grid, (8, 16, 1));
        assert_eq!(g_comb.block, (256, 1, 1));

        // Zero dimensions & unsupported wavefronts rejected.
        assert!(RocmIndexedMoeDispatch::gemv_dispatch_grid(0, 8, 512, 32).is_err());
        assert!(RocmIndexedMoeDispatch::gemv_dispatch_grid(1, 8, 512, 16).is_err());
        assert!(RocmIndexedMoeDispatch::swiglu_act_dispatch_grid(1, 0, 512).is_err());
        assert!(RocmIndexedMoeDispatch::swiglu_combine_dispatch_grid(1, 0).is_err());
    }

    #[test]
    fn test_zen7_256_expert_topk8_dense_parity_matches_metal_reference() {
        let mut rng = Lcg(0x0007_E256_1151);
        let rocm_cfg = RocmIndexedMoeConfig::new(256, 8, 64, 32).with_gcn_arch("gfx1151");
        let num_tokens = 2;

        let x = rng.vec_f32(num_tokens * rocm_cfg.hidden_dim, 0.5);
        let gate_w = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.intermediate_dim * rocm_cfg.hidden_dim,
            0.2,
        );
        let up_w = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.intermediate_dim * rocm_cfg.hidden_dim,
            0.2,
        );
        let down_w = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.hidden_dim * rocm_cfg.intermediate_dim,
            0.2,
        );

        let topk_ids = vec![
            0u32, 17, 63, 128, 179, 211, 240, 255, // tok 0
            5, 33, 77, 102, 155, 199, 224, 250, // tok 1
        ];
        let topk_weights = vec![
            0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, // tok 0
            0.25, 0.15, 0.14, 0.12, 0.11, 0.10, 0.08, 0.05, // tok 1
        ];

        let rocm_out = rocm_cpu_indexed_moe_reference(
            &rocm_cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        let shared_ref = cpu_indexed_moe_reference(
            &rocm_cfg.to_reference_config(),
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        let naive_f64 = naive_dense_moe_f64(
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &topk_weights,
            num_tokens,
            rocm_cfg.num_experts,
            rocm_cfg.top_k,
            rocm_cfg.hidden_dim,
            rocm_cfg.intermediate_dim,
            rocm_cfg.swiglu_limit,
        );

        assert_eq!(max_abs_diff(&rocm_out, &shared_ref), 0.0);
        let err = max_abs_diff(&rocm_out, &naive_f64);
        assert!(
            err < 1e-5,
            "Zen 7 256-expert top_k=8 ROCm dense parity error {err}"
        );
    }

    #[test]
    fn test_zen7_256_expert_topk8_q4_g64_parity_matches_metal_and_dequant_dense() {
        let mut rng = Lcg(0x0464_1151_0256);
        let rocm_cfg = RocmIndexedMoeConfig::new(256, 8, 128, 64).with_gcn_arch("gfx1151");
        let num_tokens = 2;

        let x = rng.vec_f32(num_tokens * rocm_cfg.hidden_dim, 0.5);
        let gate_fp = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.intermediate_dim * rocm_cfg.hidden_dim,
            0.2,
        );
        let up_fp = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.intermediate_dim * rocm_cfg.hidden_dim,
            0.2,
        );
        let down_fp = rng.vec_f32(
            rocm_cfg.num_experts * rocm_cfg.hidden_dim * rocm_cfg.intermediate_dim,
            0.2,
        );

        let (gq, gs, gb) = pack_afq_q4_group64(
            &gate_fp,
            rocm_cfg.num_experts,
            rocm_cfg.intermediate_dim,
            rocm_cfg.hidden_dim,
        )
        .unwrap();
        let (uq, us, ub) = pack_afq_q4_group64(
            &up_fp,
            rocm_cfg.num_experts,
            rocm_cfg.intermediate_dim,
            rocm_cfg.hidden_dim,
        )
        .unwrap();
        let (dq, ds, db) = pack_afq_q4_group64(
            &down_fp,
            rocm_cfg.num_experts,
            rocm_cfg.hidden_dim,
            rocm_cfg.intermediate_dim,
        )
        .unwrap();

        let topk_ids = vec![
            0u32, 31, 64, 95, 128, 160, 223, 255, // tok 0
            7, 42, 88, 111, 144, 199, 230, 254, // tok 1
        ];
        let topk_weights = vec![
            0.20f32, 0.16, 0.14, 0.13, 0.12, 0.10, 0.08, 0.07, // tok 0
            0.25, 0.15, 0.15, 0.12, 0.11, 0.09, 0.08, 0.05, // tok 1
        ];

        let rocm_q4 = rocm_cpu_indexed_moe_q4_g64_reference(
            &rocm_cfg,
            &x,
            (&gq, &gs, &gb),
            (&uq, &us, &ub),
            (&dq, &ds, &db),
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        let shared_q4 = cpu_indexed_moe_q4_g64_reference(
            &rocm_cfg.to_reference_config(),
            &x,
            (&gq, &gs, &gb),
            (&uq, &us, &ub),
            (&dq, &ds, &db),
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        assert_eq!(max_abs_diff(&rocm_q4, &shared_q4), 0.0);

        // Compare against dense MoE over explicitly dequantized AFQ Q4 weights.
        let gate_deq = dequantize_afq_q4_group64(
            &gq,
            &gs,
            &gb,
            rocm_cfg.num_experts,
            rocm_cfg.intermediate_dim,
            rocm_cfg.hidden_dim,
        )
        .unwrap();
        let up_deq = dequantize_afq_q4_group64(
            &uq,
            &us,
            &ub,
            rocm_cfg.num_experts,
            rocm_cfg.intermediate_dim,
            rocm_cfg.hidden_dim,
        )
        .unwrap();
        let down_deq = dequantize_afq_q4_group64(
            &dq,
            &ds,
            &db,
            rocm_cfg.num_experts,
            rocm_cfg.hidden_dim,
            rocm_cfg.intermediate_dim,
        )
        .unwrap();

        let dense_deq = rocm_cpu_indexed_moe_reference(
            &rocm_cfg,
            &x,
            &gate_deq,
            &up_deq,
            &down_deq,
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        let err = max_abs_diff(&rocm_q4, &dense_deq);
        assert!(
            err < 1e-5,
            "ROCm Q4_G64 Zen 7 256-expert top_k=8 parity error {err}"
        );
    }

    #[test]
    fn test_rocm_batched_odd_dims_and_swiglu_clamp_parity() {
        let mut rng = Lcg(0xCAFE_1151);
        // Non-multiple-of-4 hidden/inter dims verify scalar tail path + asymmetric SwiGLU clamp.
        let cfg = RocmIndexedMoeConfig::new(16, 4, 21, 15)
            .with_swiglu_limit(Some(1.75))
            .with_gcn_arch("gfx942");
        let num_tokens = 4;

        let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 2.5);
        let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.6);
        let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.6);
        let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.4);
        let topk_ids = vec![
            0u32, 3, 9, 15, // tok 0
            1, 4, 10, 14, // tok 1
            2, 5, 11, 13, // tok 2
            6, 7, 8, 12, // tok 3
        ];
        let topk_weights = vec![
            0.4f32, 0.3, 0.2, 0.1, // tok 0
            0.25, 0.25, 0.25, 0.25, // tok 1
            0.5, 0.2, 0.2, 0.1, // tok 2
            0.1, 0.2, 0.3, 0.4, // tok 3
        ];

        let got = rocm_cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();
        let want = naive_dense_moe_f64(
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &topk_weights,
            num_tokens,
            cfg.num_experts,
            cfg.top_k,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg.swiglu_limit,
        );
        let err = max_abs_diff(&got, &want);
        assert!(
            err < 1e-5,
            "ROCm clamped batched odd-dim parity error {err}"
        );

        // Asymmetric SwiGLU clamp: negative gate stays unclamped, up clamps symmetrically to [-lim, lim].
        let v = swiglu_elem_f32(-6.0, 9.0, Some(1.75));
        let expected = (-6.0f32 / (1.0 + 6.0f32.exp())) * 1.75f32;
        assert!((v - expected).abs() < 1e-6);
    }

    #[test]
    fn test_rocm_oob_expert_id_and_zero_weight_safety() {
        let mut rng = Lcg(0xB00B_0001);
        let cfg = RocmIndexedMoeConfig::new(4, 2, 64, 64);
        let x = rng.vec_f32(cfg.hidden_dim, 0.5);
        let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

        let (gq, gs, gb) = pack_afq_q4_group64(
            &gate_w,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let (uq, us, ub) =
            pack_afq_q4_group64(&up_w, cfg.num_experts, cfg.intermediate_dim, cfg.hidden_dim)
                .unwrap();
        let (dq, ds, db) = pack_afq_q4_group64(
            &down_w,
            cfg.num_experts,
            cfg.hidden_dim,
            cfg.intermediate_dim,
        )
        .unwrap();

        for bad_id in [4u32, u32::MAX] {
            let dense_oob = rocm_cpu_indexed_moe_reference(
                &cfg,
                &x,
                &gate_w,
                &up_w,
                &down_w,
                &[1u32, bad_id],
                &[0.8, 0.2],
                1,
            )
            .unwrap();
            let dense_zero_slot = rocm_cpu_indexed_moe_reference(
                &cfg,
                &x,
                &gate_w,
                &up_w,
                &down_w,
                &[1u32, 0u32],
                &[0.8, 0.0],
                1,
            )
            .unwrap();
            assert!(max_abs_diff(&dense_oob, &dense_zero_slot) < 1e-6);

            let q4_oob = rocm_cpu_indexed_moe_q4_g64_reference(
                &cfg,
                &x,
                (&gq, &gs, &gb),
                (&uq, &us, &ub),
                (&dq, &ds, &db),
                &[1u32, bad_id],
                &[0.8, 0.2],
                1,
            )
            .unwrap();
            let q4_zero_slot = rocm_cpu_indexed_moe_q4_g64_reference(
                &cfg,
                &x,
                (&gq, &gs, &gb),
                (&uq, &us, &ub),
                (&dq, &ds, &db),
                &[1u32, 0u32],
                &[0.8, 0.0],
                1,
            )
            .unwrap();
            assert!(max_abs_diff(&q4_oob, &q4_zero_slot) < 1e-6);
        }
    }

    #[test]
    fn test_rocm_duplicate_expert_ids_and_empty_tokens() {
        let mut rng = Lcg(0xD00D_0007);
        let cfg_dup = RocmIndexedMoeConfig::new(8, 2, 64, 64);
        let cfg_one = RocmIndexedMoeConfig::new(8, 1, 64, 64);
        let x = rng.vec_f32(64, 0.7);
        let gate_w = rng.vec_f32(8 * 64 * 64, 0.2);
        let up_w = rng.vec_f32(8 * 64 * 64, 0.2);
        let down_w = rng.vec_f32(8 * 64 * 64, 0.2);

        let dup = rocm_cpu_indexed_moe_reference(
            &cfg_dup,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[3u32, 3u32],
            &[0.3, 0.7],
            1,
        )
        .unwrap();
        let single = rocm_cpu_indexed_moe_reference(
            &cfg_one,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[3u32],
            &[1.0],
            1,
        )
        .unwrap();
        assert!(max_abs_diff(&dup, &single) < 1e-5);

        // Empty batch returns empty Vec cleanly.
        assert!(rocm_cpu_indexed_moe_reference(
            &cfg_dup,
            &[],
            &gate_w,
            &up_w,
            &down_w,
            &[],
            &[],
            0
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn test_rocm_safe_max_reduce_handles_nan_and_wave32_wave64() {
        // Wave32 (gfx1151): NaNs mixed with negative finite numbers must ignore NaN.
        let mut lanes32 = vec![-10.0f32; 32];
        lanes32[0] = f32::NAN;
        lanes32[13] = -2.25;
        lanes32[31] = f32::NAN;
        assert_eq!(cpu_rocm_safe_max_reduce(&lanes32, 32).unwrap(), -2.25);

        // Wave64 (CDNA): max in upper half lane 61 must reduce across both halves.
        let mut lanes64 = vec![f32::NEG_INFINITY; 64];
        lanes64[5] = 1.5;
        lanes64[33] = f32::NAN;
        lanes64[61] = 42.75;
        assert_eq!(cpu_rocm_safe_max_reduce(&lanes64, 64).unwrap(), 42.75);

        // All-NaN returns NaN cleanly; wrong lane length or wavefront returns Err.
        let all_nan = vec![f32::NAN; 32];
        assert!(cpu_rocm_safe_max_reduce(&all_nan, 32).unwrap().is_nan());
        assert!(cpu_rocm_safe_max_reduce(&lanes32, 64).is_err());
        assert!(cpu_rocm_safe_max_reduce(&lanes32, 16).is_err());
    }

    #[test]
    fn test_rocm_safe_cmp_mask_wave32_and_wave64_semantics() {
        // Wave32 (gfx1151): high 32 bits must always be 0; NaN is false for GT/GE/LT/LE/EQ and true for NE.
        let mut lhs32 = vec![0.0f32; 32];
        let rhs32 = vec![1.0f32; 32];
        lhs32[0] = 2.0; // >
        lhs32[7] = 1.0; // ==
        lhs32[19] = f32::NAN; // NaN
        lhs32[31] = 5.0; // >

        let gt32 = cpu_rocm_safe_cmp_mask(&lhs32, &rhs32, RocmSafeCmpOp::Gt, 32).unwrap();
        assert_eq!(gt32, (1u64 << 0) | (1u64 << 31));
        assert_eq!(gt32 >> 32, 0);

        let ge32 = cpu_rocm_safe_cmp_mask(&lhs32, &rhs32, RocmSafeCmpOp::Ge, 32).unwrap();
        assert_eq!(ge32, (1u64 << 0) | (1u64 << 7) | (1u64 << 31));

        let eq32 = cpu_rocm_safe_cmp_mask(&lhs32, &rhs32, RocmSafeCmpOp::Eq, 32).unwrap();
        assert_eq!(eq32, 1u64 << 7);

        let ne32 = cpu_rocm_safe_cmp_mask(&lhs32, &rhs32, RocmSafeCmpOp::Ne, 32).unwrap();
        assert_eq!(ne32, 0xFFFF_FFFFu64 & !(1u64 << 7));
        assert_ne!(ne32 & (1u64 << 19), 0, "NaN != rhs must set bit");

        // Wave64 (CDNA): upper lanes (32..64) produce full 64-bit ballot mask.
        let mut lhs64 = vec![0.0f32; 64];
        let rhs64 = vec![0.5f32; 64];
        lhs64[2] = 1.0;
        lhs64[63] = 1.0;
        let gt64 = cpu_rocm_safe_cmp_mask(&lhs64, &rhs64, RocmSafeCmpOp::Gt, 64).unwrap();
        assert_eq!(gt64, (1u64 << 2) | (1u64 << 63));

        // Mismatched lengths or invalid wavefront rejected.
        assert!(cpu_rocm_safe_cmp_mask(&lhs32, &rhs64, RocmSafeCmpOp::Gt, 32).is_err());
        assert!(cpu_rocm_safe_cmp_mask(&lhs32, &rhs32, RocmSafeCmpOp::Gt, 16).is_err());
    }

    #[test]
    fn test_rocm_availability_flag_matches_feature() {
        // Pure compile-time + env check; never touches GPU hardware.
        if std::env::var(ENV_DISABLE_ROCM_INDEXED_MOE).is_err() {
            assert_eq!(rocm_indexed_moe_available(), cfg!(feature = "rocm"));
        }
    }
}
