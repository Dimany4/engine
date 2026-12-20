//! Native Apple Metal Fused Sparse MoE Kernels & CPU Reference Implementations.
//!
//! Closes the native Apple Silicon GPU kernel gap for 256-expert `top_k = 8` sparse MoE
//! architectures (Zen 7, Zen 8, Satori) across both dense (`F32`/`F16`/`BF16`) and MLX
//! affine 4-bit (`group_size = 64`) expert weights.
//!
//! All indexing, SwiGLU activation + clamping, top-k weighted combine, and MLX affine Q4
//! group-64 dequantization contracts are shared identically between the Metal shaders in
//! `kernels/indexed_moe.metal` and the CPU reference implementations in this module so every
//! numerical invariant is verified on CPU without dispatching to the GPU.

use hanzo_ml::{DType, Result};

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};
#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
#[cfg(feature = "metal")]
use hanzo_ml::{Device, Shape, Storage, Tensor};
#[cfg(feature = "metal")]
use hanzo_quant::{AfqBits, AfqGroupSize, AfqInner};
#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};
#[cfg(feature = "metal")]
use std::collections::HashMap;
#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

/// Number of output rows computed per threadgroup (4 simdgroups x 32 lanes = 128 threads).
pub const METAL_INDEXED_MOE_ROWS_PER_TG: usize = 4;

/// Apple Silicon hardware SIMD-group width.
pub const METAL_INDEXED_MOE_SIMD_WIDTH: usize = 32;

/// Threads per threadgroup for 1D/2D elementwise SwiGLU & weighted combine kernels.
pub const METAL_INDEXED_MOE_COMBINE_TG: usize = 256;

/// Native group size for MLX affine 4-bit quantized expert weights (`Zen7-35B-A3B-mlx-4bit`).
pub const METAL_INDEXED_MOE_Q4_GROUP_SIZE: usize = 64;

/// Number of 4-bit quantized weights packed LSB-first into each `u32` word.
pub const METAL_INDEXED_MOE_Q4_PER_U32: usize = 8;

/// Environment variable that disables the native Metal indexed-MoE dispatch path at runtime.
pub const ENV_DISABLE_METAL_INDEXED_MOE: &str = "HANZO_DISABLE_METAL_INDEXED_MOE";

/// Embedded Metal Shading Language source for native Apple Silicon indexed sparse MoE kernels.
pub const METAL_INDEXED_MOE_SOURCE: &str = include_str!("kernels/indexed_moe.metal");

#[cfg(feature = "metal")]
static INDEXED_MOE_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
static INDEXED_MOE_PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

/// Returns whether native Apple Metal indexed sparse MoE kernels are compiled in and enabled.
///
/// This is a pure compile-time + environment-flag check and performs zero GPU probing.
pub fn metal_indexed_moe_available() -> bool {
    if !cfg!(feature = "metal") {
        return false;
    }
    !matches!(
        std::env::var(ENV_DISABLE_METAL_INDEXED_MOE)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

/// Geometry and fusion configuration for native Apple Metal indexed sparse MoE execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalIndexedMoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// Optional SwiGLU clamp limit (`gate <= limit`, `up in [-limit, limit]`).
    pub swiglu_limit: Option<f32>,
    /// Group size for MLX affine 4-bit quantized expert weights (must be 64 for Q4_G64).
    pub q4_group_size: usize,
}

impl MetalIndexedMoeConfig {
    /// Construct a new indexed MoE configuration with default MLX `group_size = 64` and no clamp.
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
            q4_group_size: METAL_INDEXED_MOE_Q4_GROUP_SIZE,
        }
    }

    /// Canonical Zen 7 / Zen 8 / Satori 256-expert `top_k = 8` sparse MoE geometry.
    pub fn zen7_default() -> Self {
        Self::new(256, 8, 2048, 512)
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

    /// Validate dense/general indexed MoE geometry and parameter bounds.
    pub fn validate(&self) -> Result<()> {
        if self.num_experts == 0 {
            hanzo_ml::bail!("MetalIndexedMoeConfig: num_experts must be > 0");
        }
        if self.top_k == 0 {
            hanzo_ml::bail!("MetalIndexedMoeConfig: top_k must be > 0");
        }
        if self.top_k > self.num_experts {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: top_k ({}) exceeds num_experts ({})",
                self.top_k,
                self.num_experts
            );
        }
        if self.hidden_dim == 0 || self.intermediate_dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: hidden_dim ({}) and intermediate_dim ({}) must be > 0",
                self.hidden_dim,
                self.intermediate_dim
            );
        }
        for (name, val) in [
            ("num_experts", self.num_experts),
            ("top_k", self.top_k),
            ("hidden_dim", self.hidden_dim),
            ("intermediate_dim", self.intermediate_dim),
        ] {
            if u32::try_from(val).is_err() {
                hanzo_ml::bail!("MetalIndexedMoeConfig: {name} ({val}) overflows u32");
            }
        }
        if let Some(limit) = self.swiglu_limit {
            if !limit.is_finite() || limit <= 0.0 {
                hanzo_ml::bail!(
                    "MetalIndexedMoeConfig: swiglu_limit ({limit}) must be finite and > 0"
                );
            }
        }
        Ok(())
    }

    /// Validate MLX affine 4-bit (`group_size = 64`) indexed MoE geometry constraints.
    pub fn validate_q4(&self) -> Result<()> {
        self.validate()?;
        if self.q4_group_size != METAL_INDEXED_MOE_Q4_GROUP_SIZE {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: Q4 kernel requires q4_group_size == {}, got {}",
                METAL_INDEXED_MOE_Q4_GROUP_SIZE,
                self.q4_group_size
            );
        }
        if !self.hidden_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: hidden_dim ({}) must be a multiple of q4_group_size ({})",
                self.hidden_dim,
                self.q4_group_size
            );
        }
        if !self.intermediate_dim.is_multiple_of(self.q4_group_size) {
            hanzo_ml::bail!(
                "MetalIndexedMoeConfig: intermediate_dim ({}) must be a multiple of q4_group_size ({})",
                self.intermediate_dim,
                self.q4_group_size
            );
        }
        Ok(())
    }
}

/// Threadgroup grid geometry returned by [`MetalIndexedMoeDispatch`] planners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalDispatchGrid {
    pub grid: (usize, usize, usize),
    pub threadgroup: (usize, usize, usize),
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeGemvParams {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    out_dim: u32,
    in_dim: u32,
    input_per_route: u32,
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeSwigluParams {
    num_tokens: u32,
    top_k: u32,
    dim: u32,
    apply_swiglu: u32,
    has_limit: u32,
    swiglu_limit: f32,
}

#[cfg(feature = "metal")]
#[repr(C)]
struct IndexedMoeQ4Group64Params {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    out_dim: u32,
    in_dim: u32,
    num_groups: u32,
    packed_words: u32,
    input_per_route: u32,
}

#[cfg(feature = "metal")]
fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val)
        .map_err(|_| hanzo_ml::Error::Msg(format!("Metal indexed MoE: {label} ({val}) > u32::MAX")))
}

#[cfg(feature = "metal")]
fn load_indexed_moe_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = INDEXED_MOE_LIBRARY.get() {
        return Ok(lib.clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(METAL_INDEXED_MOE_SOURCE, Some(&compile_options))
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to compile indexed MoE Metal kernels: {e}"))
        })?;
    Ok(INDEXED_MOE_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let lock = INDEXED_MOE_PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let map = lock.read().map_err(|e| {
            hanzo_ml::Error::Msg(format!("Indexed MoE Metal pipeline read lock: {e}"))
        })?;
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
    }
    let lib = load_indexed_moe_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!(
            "Failed to load indexed MoE Metal function '{name}': {e}"
        ))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!(
                "Failed to create indexed MoE Metal pipeline '{name}': {e}"
            ))
        })?;
    let mut map = lock
        .write()
        .map_err(|e| hanzo_ml::Error::Msg(format!("Indexed MoE Metal pipeline write lock: {e}")))?;
    map.insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

#[cfg(feature = "metal")]
fn metal_buffer_and_offset(tensor: &Tensor) -> Result<(Buffer, usize)> {
    let (storage, layout) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(m) => {
            let offset = layout.start_offset() * m.dtype().size_in_bytes();
            Ok((m.buffer().clone(), offset))
        }
        _ => hanzo_ml::bail!("Expected Metal tensor"),
    }
}

#[cfg(feature = "metal")]
fn alloc_metal_uninit<S: Into<Shape>>(
    dev: &hanzo_ml::MetalDevice,
    shape: S,
    dtype: DType,
    label: &'static str,
) -> Result<Tensor> {
    let shape: Shape = shape.into();
    let elems = shape.elem_count();
    let buf = dev.new_buffer(elems, dtype, label)?;
    let storage = hanzo_ml::MetalStorage::new(buf, dev.clone(), elems, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        shape,
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Dispatcher & planner for native Apple Metal indexed sparse MoE kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalIndexedMoeDispatch {
    config: MetalIndexedMoeConfig,
}

impl MetalIndexedMoeDispatch {
    /// Validate configuration and build a dispatcher.
    pub fn new(config: MetalIndexedMoeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Access the validated MoE geometry configuration.
    pub fn config(&self) -> &MetalIndexedMoeConfig {
        &self.config
    }

    /// Resolve the dense indexed MoE GEMV kernel symbol for `dtype`.
    pub fn gemv_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_gemv_f32"),
            DType::F16 => Some("indexed_moe_gemv_f16"),
            DType::BF16 => Some("indexed_moe_gemv_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU activation kernel symbol for `dtype`.
    pub fn swiglu_act_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_swiglu_act_f32"),
            DType::F16 => Some("indexed_moe_swiglu_act_f16"),
            DType::BF16 => Some("indexed_moe_swiglu_act_bf16"),
            _ => None,
        }
    }

    /// Resolve the fused SwiGLU + top-k weighted scatter-add combine kernel symbol for `dtype`.
    pub fn swiglu_combine_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_swiglu_combine"),
            DType::F16 => Some("indexed_moe_swiglu_combine_f16"),
            DType::BF16 => Some("indexed_moe_swiglu_combine_bf16"),
            _ => None,
        }
    }

    /// Resolve the MLX affine Q4 `group_size = 64` indexed MoE kernel symbol for `dtype`.
    pub fn q4_group64_kernel_name(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("indexed_moe_q4_group64"),
            DType::F16 => Some("indexed_moe_q4_group64_f16"),
            DType::BF16 => Some("indexed_moe_q4_group64_bf16"),
            _ => None,
        }
    }

    /// Compute threadgroup grid dimensions for indexed MoE GEMV (`f32`/`f16`/`bf16` or `q4_g64`).
    pub fn gemv_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
    ) -> Result<MetalDispatchGrid> {
        if num_tokens == 0 || top_k == 0 || out_dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero dims required (tokens={num_tokens}, top_k={top_k}, out_dim={out_dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (
                out_dim.div_ceil(METAL_INDEXED_MOE_ROWS_PER_TG),
                top_k,
                num_tokens,
            ),
            threadgroup: (
                METAL_INDEXED_MOE_SIMD_WIDTH,
                METAL_INDEXED_MOE_ROWS_PER_TG,
                1,
            ),
        })
    }

    /// Compute threadgroup grid dimensions for Q4 group-64 indexed MoE GEMV.
    pub fn q4_group64_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        out_dim: usize,
    ) -> Result<MetalDispatchGrid> {
        Self::gemv_dispatch_grid(num_tokens, top_k, out_dim)
    }

    /// Compute threadgroup grid dimensions for fused SwiGLU elementwise activation.
    pub fn swiglu_act_dispatch_grid(
        num_tokens: usize,
        top_k: usize,
        dim: usize,
    ) -> Result<MetalDispatchGrid> {
        let total = num_tokens
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(|| hanzo_ml::Error::Msg("SwiGLU element count overflow".to_string()))?;
        if total == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero SwiGLU dims required (tokens={num_tokens}, top_k={top_k}, dim={dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (total.div_ceil(METAL_INDEXED_MOE_COMBINE_TG), 1, 1),
            threadgroup: (METAL_INDEXED_MOE_COMBINE_TG, 1, 1),
        })
    }

    /// Compute threadgroup grid dimensions for fused SwiGLU + top-k weighted combine.
    pub fn swiglu_combine_dispatch_grid(
        num_tokens: usize,
        dim: usize,
    ) -> Result<MetalDispatchGrid> {
        if num_tokens == 0 || dim == 0 {
            hanzo_ml::bail!(
                "MetalIndexedMoeDispatch: non-zero combine dims required (tokens={num_tokens}, dim={dim})"
            );
        }
        Ok(MetalDispatchGrid {
            grid: (dim.div_ceil(METAL_INDEXED_MOE_COMBINE_TG), num_tokens, 1),
            threadgroup: (METAL_INDEXED_MOE_COMBINE_TG, 1, 1),
        })
    }

    #[cfg(feature = "metal")]
    fn dispatch_gemv(
        &self,
        dev: &hanzo_ml::MetalDevice,
        x: &Tensor,
        weights: &Tensor,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        let Some(kernel_name) = Self::gemv_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE GEMV dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, out_dim),
            dtype,
            "indexed_moe_gemv_out",
        )?;

        let (x_buf, x_off) = metal_buffer_and_offset(x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(weights)?;
        let (ids_buf, ids_off) = metal_buffer_and_offset(topk_ids)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let params = IndexedMoeGemvParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            num_experts: to_u32(self.config.num_experts, "num_experts")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(in_dim, "in_dim")?,
            input_per_route: u32::from(input_per_route),
        };
        let plan = Self::gemv_dispatch_grid(num_tokens, self.config.top_k, out_dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&w_buf), w_off);
        encoder.set_input_buffer(2, Some(&ids_buf), ids_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    #[cfg(feature = "metal")]
    fn dispatch_q4_group64(
        &self,
        dev: &hanzo_ml::MetalDevice,
        x: &Tensor,
        inner: &AfqInner<'_>,
        topk_ids: &Tensor,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        input_per_route: bool,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        let Some(kernel_name) = Self::q4_group64_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE Q4_G64 dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, out_dim),
            dtype,
            "indexed_moe_q4_g64_out",
        )?;

        let w_q = inner.w_q.contiguous()?;
        let scales = inner.scales.contiguous()?;
        let biases = inner.biases.contiguous()?;

        let (x_buf, x_off) = metal_buffer_and_offset(x)?;
        let (wq_buf, wq_off) = metal_buffer_and_offset(&w_q)?;
        let (sc_buf, sc_off) = metal_buffer_and_offset(&scales)?;
        let (bi_buf, bi_off) = metal_buffer_and_offset(&biases)?;
        let (ids_buf, ids_off) = metal_buffer_and_offset(topk_ids)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
        let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
        let params = IndexedMoeQ4Group64Params {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            num_experts: to_u32(self.config.num_experts, "num_experts")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(in_dim, "in_dim")?,
            num_groups: to_u32(num_groups, "num_groups")?,
            packed_words: to_u32(packed_words, "packed_words")?,
            input_per_route: u32::from(input_per_route),
        };
        let plan = Self::q4_group64_dispatch_grid(num_tokens, self.config.top_k, out_dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&wq_buf), wq_off);
        encoder.set_input_buffer(2, Some(&sc_buf), sc_off);
        encoder.set_input_buffer(3, Some(&bi_buf), bi_off);
        encoder.set_input_buffer(4, Some(&ids_buf), ids_off);
        encoder.set_output_buffer(5, Some(&out_buf), out_off);
        encoder.set_bytes(6, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    #[cfg(feature = "metal")]
    fn dispatch_swiglu_act(
        &self,
        dev: &hanzo_ml::MetalDevice,
        gate: &Tensor,
        up: &Tensor,
        num_tokens: usize,
        dim: usize,
    ) -> Result<Tensor> {
        let dtype = gate.dtype();
        let Some(kernel_name) = Self::swiglu_act_kernel_name(dtype) else {
            hanzo_ml::bail!("Unsupported Metal indexed MoE SwiGLU dtype: {dtype:?}");
        };
        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(
            dev,
            (num_tokens, self.config.top_k, dim),
            dtype,
            "indexed_moe_swiglu_act_out",
        )?;

        let (g_buf, g_off) = metal_buffer_and_offset(gate)?;
        let (u_buf, u_off) = metal_buffer_and_offset(up)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let params = IndexedMoeSwigluParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            top_k: to_u32(self.config.top_k, "top_k")?,
            dim: to_u32(dim, "dim")?,
            apply_swiglu: 1,
            has_limit,
            swiglu_limit,
        };
        let plan = Self::swiglu_act_dispatch_grid(num_tokens, self.config.top_k, dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&g_buf), g_off);
        encoder.set_input_buffer(1, Some(&u_buf), u_off);
        encoder.set_output_buffer(2, Some(&out_buf), out_off);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(out)
    }

    /// Dispatch fused SwiGLU (when `apply_swiglu = true`) + top-k weighted scatter-add combine.
    ///
    /// - `gate`: `[num_tokens, top_k, dim]`
    /// - `up`: `[num_tokens, top_k, dim]` (may alias `gate` when `apply_swiglu = false`)
    /// - `topk_weights`: `[num_tokens, top_k]` (cast to `F32` on Metal if needed)
    /// - Returns `[num_tokens, dim]` in `gate.dtype()`.
    #[cfg(feature = "metal")]
    pub fn dispatch_swiglu_combine(
        &self,
        gate: &Tensor,
        up: &Tensor,
        topk_weights: &Tensor,
        apply_swiglu: bool,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = gate.device() else {
            return Ok(None);
        };
        let dtype = gate.dtype();
        let Some(kernel_name) = Self::swiglu_combine_kernel_name(dtype) else {
            return Ok(None);
        };
        if up.dtype() != dtype {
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

        let pipeline = load_pipeline(dev.device(), kernel_name)?;
        let out = alloc_metal_uninit(dev, (num_tokens, dim), dtype, "indexed_moe_combine_out")?;

        let (g_buf, g_off) = metal_buffer_and_offset(&gate)?;
        let (u_buf, u_off) = metal_buffer_and_offset(&up)?;
        let (tw_buf, tw_off) = metal_buffer_and_offset(&tw_f32)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

        let (has_limit, swiglu_limit) = match self.config.swiglu_limit {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let params = IndexedMoeSwigluParams {
            num_tokens: to_u32(num_tokens, "num_tokens")?,
            top_k: to_u32(top_k, "top_k")?,
            dim: to_u32(dim, "dim")?,
            apply_swiglu: u32::from(apply_swiglu),
            has_limit,
            swiglu_limit,
        };
        let plan = Self::swiglu_combine_dispatch_grid(num_tokens, dim)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&g_buf), g_off);
        encoder.set_input_buffer(1, Some(&u_buf), u_off);
        encoder.set_input_buffer(2, Some(&tw_buf), tw_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: plan.grid.0,
                height: plan.grid.1,
                depth: plan.grid.2,
            },
            MTLSize {
                width: plan.threadgroup.0,
                height: plan.threadgroup.1,
                depth: plan.threadgroup.2,
            },
        );
        Ok(Some(out))
    }

    /// Execute dense (`F32`/`F16`/`BF16`) native Apple Metal indexed sparse MoE forward:
    /// `gate -> up -> SwiGLU -> down -> top-k weighted combine`.
    ///
    /// Returns `Ok(None)` if device, dtype, or tensor shapes are ineligible so the caller
    /// can fall back cleanly.
    #[cfg(feature = "metal")]
    pub fn try_forward_unquantized(
        &self,
        xs_flat: &Tensor,
        gate_w: &Tensor,
        up_w: &Tensor,
        down_w: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = xs_flat.device() else {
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

    /// Execute MLX affine 4-bit (`group_size = 64`) native Apple Metal indexed sparse MoE forward:
    /// `q4_g64 gate -> q4_g64 up -> SwiGLU -> q4_g64 down -> top-k weighted combine`.
    ///
    /// Returns `Ok(None)` if any projection is not bias-free AFQ 4-bit `group_size = 64` on Metal
    /// or if shapes/dtypes are ineligible.
    #[cfg(feature = "metal")]
    pub fn try_forward_q4_group64(
        &self,
        xs_flat: &Tensor,
        gate: &AfqInner<'_>,
        up: &AfqInner<'_>,
        down: &AfqInner<'_>,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Metal(dev) = xs_flat.device() else {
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
        let h_packed = hidden_dim / METAL_INDEXED_MOE_Q4_PER_U32;
        let h_groups = hidden_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
        let i_packed = inter / METAL_INDEXED_MOE_Q4_PER_U32;
        let i_groups = inter / METAL_INDEXED_MOE_Q4_GROUP_SIZE;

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
// Exact CPU Reference Implementations (Zero GPU Dispatch)
// ============================================================================

/// Scalar SwiGLU with optional asymmetric DeepSeek-V4 / Zen 7 clamp matching `indexed_moe.metal`.
#[inline]
pub fn swiglu_elem_f32(gate: f32, up: f32, swiglu_limit: Option<f32>) -> f32 {
    let (g, u) = match swiglu_limit {
        Some(limit) => (gate.min(limit), up.clamp(-limit, limit)),
        None => (gate, up),
    };
    let silu_g = g / (1.0f32 + (-g).exp());
    silu_g * u
}

/// Pack ENK FP32 expert weights `[num_experts, out_dim, in_dim]` into MLX affine 4-bit
/// `group_size = 64` representation (`w_q`, `scales`, `biases`) matching `hanzo-quant` AFQ.
pub fn pack_afq_q4_group64(
    weights: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "pack_afq_q4_group64: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let expected_len = num_experts
        .checked_mul(out_dim)
        .and_then(|v| v.checked_mul(in_dim))
        .ok_or_else(|| hanzo_ml::Error::Msg("pack_afq_q4_group64: size overflow".to_string()))?;
    if weights.len() != expected_len {
        hanzo_ml::bail!(
            "pack_afq_q4_group64: expected {} weights, got {}",
            expected_len,
            weights.len()
        );
    }

    let rows = num_experts * out_dim;
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;

    let mut w_q = vec![0u32; rows * packed_words];
    let mut scales = vec![0.0f32; rows * num_groups];
    let mut biases = vec![0.0f32; rows * num_groups];

    for row in 0..rows {
        let row_w = &weights[row * in_dim..(row + 1) * in_dim];
        let row_q = &mut w_q[row * packed_words..(row + 1) * packed_words];
        let row_s = &mut scales[row * num_groups..(row + 1) * num_groups];
        let row_b = &mut biases[row * num_groups..(row + 1) * num_groups];

        for g in 0..num_groups {
            let grp = &row_w
                [g * METAL_INDEXED_MOE_Q4_GROUP_SIZE..(g + 1) * METAL_INDEXED_MOE_Q4_GROUP_SIZE];
            let (min_v, max_v) = grp
                .iter()
                .fold((f32::MAX, f32::MIN), |(mn, mx), &v| (mn.min(v), mx.max(v)));
            let scale = if (max_v - min_v).abs() < 1e-12 {
                1.0f32
            } else {
                (max_v - min_v) / 15.0f32
            };
            let bias = min_v;
            row_s[g] = scale;
            row_b[g] = bias;

            for word_in_group in 0..8usize {
                let mut packed = 0u32;
                for nib in 0..8usize {
                    let elem = grp[word_in_group * 8 + nib];
                    let q_f = ((elem - bias) / scale).round().clamp(0.0, 15.0);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let q = (q_f as u32) & 0xFu32;
                    packed |= q << (nib * 4);
                }
                row_q[g * 8 + word_in_group] = packed;
            }
        }
    }

    Ok((w_q, scales, biases))
}

/// Dequantize MLX affine 4-bit `group_size = 64` expert weights back to FP32 ENK layout.
pub fn dequantize_afq_q4_group64(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "dequantize_afq_q4_group64: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let rows = num_experts * out_dim;
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
    if w_q.len() != rows * packed_words
        || scales.len() != rows * num_groups
        || biases.len() != rows * num_groups
    {
        hanzo_ml::bail!(
            "dequantize_afq_q4_group64: shape mismatch (w_q={}, scales={}, biases={})",
            w_q.len(),
            scales.len(),
            biases.len()
        );
    }

    let mut out = vec![0.0f32; rows * in_dim];
    for row in 0..rows {
        for g in 0..num_groups {
            let sc = scales[row * num_groups + g];
            let bi = biases[row * num_groups + g];
            for word_in_group in 0..8usize {
                let packed = w_q[row * packed_words + g * 8 + word_in_group];
                for nib in 0..8usize {
                    let q = (packed >> (nib * 4)) & 0xFu32;
                    #[allow(clippy::cast_precision_loss)]
                    let val = bi + (q as f32) * sc;
                    out[row * in_dim
                        + g * METAL_INDEXED_MOE_Q4_GROUP_SIZE
                        + word_in_group * 8
                        + nib] = val;
                }
            }
        }
    }
    Ok(out)
}

/// CPU reference for `indexed_moe_gemv_{f32,f16,bf16}` matching the MSL indexing and bounds contract.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_gemv_reference(
    x: &[f32],
    weights: &[f32],
    topk_ids: &[u32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    out_dim: usize,
    in_dim: usize,
    input_per_route: bool,
) -> Result<Vec<f32>> {
    let expected_x = if input_per_route {
        num_tokens * top_k * in_dim
    } else {
        num_tokens * in_dim
    };
    let expected_w = num_experts * out_dim * in_dim;
    let expected_ids = num_tokens * top_k;
    if x.len() != expected_x {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: x len {} != expected {expected_x}",
            x.len()
        );
    }
    if weights.len() != expected_w {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: weights len {} != expected {expected_w}",
            weights.len()
        );
    }
    if topk_ids.len() != expected_ids {
        hanzo_ml::bail!(
            "cpu_indexed_moe_gemv_reference: topk_ids len {} != expected {expected_ids}",
            topk_ids.len()
        );
    }

    let mut out = vec![0.0f32; num_tokens * top_k * out_dim];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            let route_idx = tok * top_k + slot;
            let expert_id = topk_ids[route_idx] as usize;
            let out_slice = &mut out[route_idx * out_dim..(route_idx + 1) * out_dim];
            if expert_id >= num_experts {
                out_slice.fill(0.0);
                continue;
            }
            let x_row = if input_per_route {
                &x[route_idx * in_dim..(route_idx + 1) * in_dim]
            } else {
                &x[tok * in_dim..(tok + 1) * in_dim]
            };
            let expert_w =
                &weights[expert_id * out_dim * in_dim..(expert_id + 1) * out_dim * in_dim];
            for (n, out_val) in out_slice.iter_mut().enumerate() {
                let w_row = &expert_w[n * in_dim..(n + 1) * in_dim];
                let mut acc = 0.0f32;
                for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                    acc = xv.mul_add(wv, acc);
                }
                *out_val = acc;
            }
        }
    }
    Ok(out)
}

/// CPU reference for `indexed_moe_swiglu_combine` (both `apply_swiglu = true` fused SwiGLU+combine
/// and `apply_swiglu = false` weighted scatter-add combine).
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_swiglu_combine_reference(
    gate: &[f32],
    up: &[f32],
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    dim: usize,
    apply_swiglu: bool,
    swiglu_limit: Option<f32>,
) -> Result<Vec<f32>> {
    let expected_vals = num_tokens * top_k * dim;
    let expected_tw = num_tokens * top_k;
    if gate.len() != expected_vals {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: gate len {} != expected {expected_vals}",
            gate.len()
        );
    }
    if apply_swiglu && up.len() != expected_vals {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: up len {} != expected {expected_vals}",
            up.len()
        );
    }
    if topk_weights.len() != expected_tw {
        hanzo_ml::bail!(
            "cpu_indexed_moe_swiglu_combine_reference: topk_weights len {} != expected {expected_tw}",
            topk_weights.len()
        );
    }

    let mut out = vec![0.0f32; num_tokens * dim];
    for tok in 0..num_tokens {
        for d in 0..dim {
            let mut acc = 0.0f32;
            for slot in 0..top_k {
                let w = topk_weights[tok * top_k + slot];
                if w == 0.0f32 {
                    continue;
                }
                let elem_idx = (tok * top_k + slot) * dim + d;
                let val = if apply_swiglu {
                    swiglu_elem_f32(gate[elem_idx], up[elem_idx], swiglu_limit)
                } else {
                    gate[elem_idx]
                };
                acc = w.mul_add(val, acc);
            }
            out[tok * dim + d] = acc;
        }
    }
    Ok(out)
}

/// Full end-to-end CPU reference for dense indexed sparse MoE (`gate -> up -> SwiGLU -> down -> combine`),
/// mirroring [`MetalIndexedMoeDispatch::try_forward_unquantized`] stage-for-stage.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_reference(
    config: &MetalIndexedMoeConfig,
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate()?;
    if num_tokens == 0 {
        if !x.is_empty() || !topk_ids.is_empty() || !topk_weights.is_empty() {
            hanzo_ml::bail!("cpu_indexed_moe_reference: non-empty slices for num_tokens == 0");
        }
        return Ok(Vec::new());
    }

    let gate = cpu_indexed_moe_gemv_reference(
        x,
        gate_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let up = cpu_indexed_moe_gemv_reference(
        x,
        up_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| swiglu_elem_f32(g, u, config.swiglu_limit))
        .collect();
    let down = cpu_indexed_moe_gemv_reference(
        &hidden,
        down_w,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.hidden_dim,
        config.intermediate_dim,
        true,
    )?;
    cpu_indexed_moe_swiglu_combine_reference(
        &down,
        &down,
        topk_weights,
        num_tokens,
        config.top_k,
        config.hidden_dim,
        false,
        config.swiglu_limit,
    )
}

/// CPU reference for `indexed_moe_q4_group64` matching the MSL fused affine dequant+dot formulation:
/// `acc += scale * sum(x * q) + bias * sum(x)` per 64-element group.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_q4_g64_gemv_reference(
    x: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    topk_ids: &[u32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    out_dim: usize,
    in_dim: usize,
    input_per_route: bool,
) -> Result<Vec<f32>> {
    if !in_dim.is_multiple_of(METAL_INDEXED_MOE_Q4_GROUP_SIZE) {
        hanzo_ml::bail!(
            "cpu_indexed_moe_q4_g64_gemv_reference: in_dim ({in_dim}) must be a multiple of {}",
            METAL_INDEXED_MOE_Q4_GROUP_SIZE
        );
    }
    let num_groups = in_dim / METAL_INDEXED_MOE_Q4_GROUP_SIZE;
    let packed_words = in_dim / METAL_INDEXED_MOE_Q4_PER_U32;
    let expected_x = if input_per_route {
        num_tokens * top_k * in_dim
    } else {
        num_tokens * in_dim
    };
    let rows = num_experts * out_dim;
    if x.len() != expected_x
        || w_q.len() != rows * packed_words
        || scales.len() != rows * num_groups
        || biases.len() != rows * num_groups
        || topk_ids.len() != num_tokens * top_k
    {
        hanzo_ml::bail!("cpu_indexed_moe_q4_g64_gemv_reference: buffer length mismatch");
    }

    let mut out = vec![0.0f32; num_tokens * top_k * out_dim];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            let route_idx = tok * top_k + slot;
            let expert_id = topk_ids[route_idx] as usize;
            let out_slice = &mut out[route_idx * out_dim..(route_idx + 1) * out_dim];
            if expert_id >= num_experts {
                out_slice.fill(0.0);
                continue;
            }
            let x_row = if input_per_route {
                &x[route_idx * in_dim..(route_idx + 1) * in_dim]
            } else {
                &x[tok * in_dim..(tok + 1) * in_dim]
            };

            for (n, out_val) in out_slice.iter_mut().enumerate() {
                let expert_row = expert_id * out_dim + n;
                let w_row = &w_q[expert_row * packed_words..(expert_row + 1) * packed_words];
                let s_row = &scales[expert_row * num_groups..(expert_row + 1) * num_groups];
                let b_row = &biases[expert_row * num_groups..(expert_row + 1) * num_groups];

                let mut acc = 0.0f32;
                for g in 0..num_groups {
                    let sc = s_row[g];
                    let bi = b_row[g];
                    for word_in_group in 0..8usize {
                        let packed = w_row[g * 8 + word_in_group];
                        let x_base = g * METAL_INDEXED_MOE_Q4_GROUP_SIZE + word_in_group * 8;
                        let mut qdot = 0.0f32;
                        let mut xsum = 0.0f32;
                        for nib in 0..8usize {
                            let xv = x_row[x_base + nib];
                            let q = (packed >> (nib * 4)) & 0xFu32;
                            #[allow(clippy::cast_precision_loss)]
                            {
                                qdot = xv.mul_add(q as f32, qdot);
                            }
                            xsum += xv;
                        }
                        acc = sc.mul_add(qdot, bi.mul_add(xsum, acc));
                    }
                }
                *out_val = acc;
            }
        }
    }
    Ok(out)
}

/// Full end-to-end CPU reference for MLX affine 4-bit (`group_size = 64`) indexed sparse MoE,
/// mirroring [`MetalIndexedMoeDispatch::try_forward_q4_group64`] stage-for-stage.
#[allow(clippy::too_many_arguments)]
pub fn cpu_indexed_moe_q4_g64_reference(
    config: &MetalIndexedMoeConfig,
    x: &[f32],
    gate_q: (&[u32], &[f32], &[f32]),
    up_q: (&[u32], &[f32], &[f32]),
    down_q: (&[u32], &[f32], &[f32]),
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
) -> Result<Vec<f32>> {
    config.validate_q4()?;
    if num_tokens == 0 {
        if !x.is_empty() || !topk_ids.is_empty() || !topk_weights.is_empty() {
            hanzo_ml::bail!(
                "cpu_indexed_moe_q4_g64_reference: non-empty slices for num_tokens == 0"
            );
        }
        return Ok(Vec::new());
    }

    let gate = cpu_indexed_moe_q4_g64_gemv_reference(
        x,
        gate_q.0,
        gate_q.1,
        gate_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let up = cpu_indexed_moe_q4_g64_gemv_reference(
        x,
        up_q.0,
        up_q.1,
        up_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.intermediate_dim,
        config.hidden_dim,
        false,
    )?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| swiglu_elem_f32(g, u, config.swiglu_limit))
        .collect();
    let down = cpu_indexed_moe_q4_g64_gemv_reference(
        &hidden,
        down_q.0,
        down_q.1,
        down_q.2,
        topk_ids,
        num_tokens,
        config.num_experts,
        config.top_k,
        config.hidden_dim,
        config.intermediate_dim,
        true,
    )?;
    cpu_indexed_moe_swiglu_combine_reference(
        &down,
        &down,
        topk_weights,
        num_tokens,
        config.top_k,
        config.hidden_dim,
        false,
        config.swiglu_limit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Completely independent naive dense FP64-accumulated MoE reference loop.
    #[allow(clippy::too_many_arguments)]
    fn naive_dense_moe(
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
    fn test_config_validation_and_zen7_default() {
        let zen7 = MetalIndexedMoeConfig::zen7_default();
        assert_eq!(zen7.num_experts, 256);
        assert_eq!(zen7.top_k, 8);
        assert_eq!(zen7.hidden_dim, 2048);
        assert_eq!(zen7.intermediate_dim, 512);
        assert_eq!(zen7.q4_group_size, 64);
        assert!(zen7.validate().is_ok());
        assert!(zen7.validate_q4().is_ok());

        // Invalid geometries must be rejected cleanly.
        assert!(MetalIndexedMoeConfig::new(0, 8, 64, 64).validate().is_err());
        assert!(MetalIndexedMoeConfig::new(8, 0, 64, 64).validate().is_err());
        assert!(MetalIndexedMoeConfig::new(4, 8, 64, 64).validate().is_err());
        assert!(MetalIndexedMoeConfig::new(8, 2, 0, 64).validate().is_err());
        assert!(MetalIndexedMoeConfig::new(8, 2, 64, 0).validate().is_err());
        assert!(zen7.with_swiglu_limit(Some(0.0)).validate().is_err());
        assert!(zen7.with_swiglu_limit(Some(-1.0)).validate().is_err());
        assert!(zen7.with_swiglu_limit(Some(f32::NAN)).validate().is_err());
        assert!(zen7.with_swiglu_limit(Some(7.0)).validate().is_ok());

        // Q4 validation rejects non-64 group size or unaligned hidden/inter dims.
        assert!(zen7.with_q4_group_size(32).validate_q4().is_err());
        assert!(MetalIndexedMoeConfig::new(16, 4, 96, 64)
            .validate_q4()
            .is_err());
        assert!(MetalIndexedMoeConfig::new(16, 4, 64, 80)
            .validate_q4()
            .is_err());
    }

    #[test]
    fn test_embedded_msl_contains_all_kernel_entrypoints() {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for sym in [
                MetalIndexedMoeDispatch::gemv_kernel_name(dtype).unwrap(),
                MetalIndexedMoeDispatch::swiglu_act_kernel_name(dtype).unwrap(),
                MetalIndexedMoeDispatch::swiglu_combine_kernel_name(dtype).unwrap(),
                MetalIndexedMoeDispatch::q4_group64_kernel_name(dtype).unwrap(),
            ] {
                let needle = format!("void {sym}(");
                assert!(
                    METAL_INDEXED_MOE_SOURCE.contains(&needle),
                    "missing MSL kernel symbol `{sym}` in indexed_moe.metal"
                );
            }
        }
        assert!(MetalIndexedMoeDispatch::gemv_kernel_name(DType::U32).is_none());
        assert!(MetalIndexedMoeDispatch::q4_group64_kernel_name(DType::U8).is_none());
    }

    #[test]
    fn test_dispatch_grid_sizing_zen7_decode_and_batched() {
        let zen7 = MetalIndexedMoeConfig::zen7_default();
        let dispatch = MetalIndexedMoeDispatch::new(zen7).unwrap();
        assert_eq!(dispatch.config(), &zen7);

        // Decode M=1, top_k=8, inter=512 -> 512/4 = 128 threadgroups along X.
        let g_gate = MetalIndexedMoeDispatch::gemv_dispatch_grid(1, 8, 512).unwrap();
        assert_eq!(g_gate.grid, (128, 8, 1));
        assert_eq!(g_gate.threadgroup, (32, 4, 1));
        assert_eq!(
            MetalIndexedMoeDispatch::q4_group64_dispatch_grid(1, 8, 512).unwrap(),
            g_gate
        );

        // Non-multiple-of-4 output dimension rounds up cleanly.
        let g_odd = MetalIndexedMoeDispatch::gemv_dispatch_grid(3, 8, 513).unwrap();
        assert_eq!(g_odd.grid, (129, 8, 3));
        assert_eq!(g_odd.threadgroup, (32, 4, 1));

        // Combine grid: M=16, hidden=2048 -> 2048/256 = 8 threadgroups x 16 tokens.
        let g_comb = MetalIndexedMoeDispatch::swiglu_combine_dispatch_grid(16, 2048).unwrap();
        assert_eq!(g_comb.grid, (8, 16, 1));
        assert_eq!(g_comb.threadgroup, (256, 1, 1));

        // Zero dimensions rejected.
        assert!(MetalIndexedMoeDispatch::gemv_dispatch_grid(0, 8, 512).is_err());
        assert!(MetalIndexedMoeDispatch::swiglu_act_dispatch_grid(1, 0, 512).is_err());
        assert!(MetalIndexedMoeDispatch::swiglu_combine_dispatch_grid(1, 0).is_err());
    }

    #[test]
    fn test_zen7_256_expert_topk8_decode_parity_vs_naive_dense() {
        let mut rng = Lcg(0x7E27_0256);
        let cfg = MetalIndexedMoeConfig::new(256, 8, 64, 32);
        let num_tokens = 1;

        let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.5);
        let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

        // Spread routes across the entire 0..255 expert table including edge indices 0 and 255.
        let topk_ids = vec![0u32, 17, 63, 128, 179, 211, 240, 255];
        let raw_w = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
        let topk_weights = raw_w.to_vec();

        let got = cpu_indexed_moe_reference(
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
        let want = naive_dense_moe(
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
        assert!(err < 1e-5, "Zen 7 256-expert top_k=8 parity error {err}");
    }

    #[test]
    fn test_batched_prefill_multi_token_routing_parity() {
        let mut rng = Lcg(42);
        // Non-multiple-of-4 dimensions test the scalar tail path contract too.
        let cfg = MetalIndexedMoeConfig::new(32, 4, 19, 13);
        let num_tokens = 5;

        let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.6);
        let gate_w = rng.vec_f32(
            cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim,
            0.25,
        );
        let up_w = rng.vec_f32(
            cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim,
            0.25,
        );
        let down_w = rng.vec_f32(
            cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim,
            0.25,
        );
        let topk_ids = vec![
            0, 5, 11, 31, // tok 0
            3, 7, 15, 29, // tok 1
            1, 2, 16, 17, // tok 2
            8, 9, 24, 25, // tok 3
            4, 12, 20, 28, // tok 4
        ];
        let topk_weights = vec![
            0.4, 0.3, 0.2, 0.1, // tok 0
            0.25, 0.25, 0.25, 0.25, // tok 1
            0.5, 0.2, 0.2, 0.1, // tok 2
            0.1, 0.2, 0.3, 0.4, // tok 3
            0.7, 0.1, 0.1, 0.1, // tok 4
        ];

        let got = cpu_indexed_moe_reference(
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
        let want = naive_dense_moe(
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
            None,
        );

        let err = max_abs_diff(&got, &want);
        assert!(err < 1e-5, "batched multi-token parity error {err}");
    }

    #[test]
    fn test_swiglu_combine_fusion_parity_with_and_without_clamp() {
        let mut rng = Lcg(99);
        let num_tokens = 3;
        let top_k = 8;
        let dim = 24;
        let gate = rng.vec_f32(num_tokens * top_k * dim, 4.0);
        let up = rng.vec_f32(num_tokens * top_k * dim, 4.0);
        let topk_weights = rng.vec_f32(num_tokens * top_k, 0.5);

        for limit in [None, Some(1.5f32)] {
            let fused = cpu_indexed_moe_swiglu_combine_reference(
                &gate,
                &up,
                &topk_weights,
                num_tokens,
                top_k,
                dim,
                true,
                limit,
            )
            .unwrap();

            // Reference: two-step activate then weighted sum.
            let activated: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| swiglu_elem_f32(g, u, limit))
                .collect();
            let two_step = cpu_indexed_moe_swiglu_combine_reference(
                &activated,
                &activated,
                &topk_weights,
                num_tokens,
                top_k,
                dim,
                false,
                None,
            )
            .unwrap();

            let err = max_abs_diff(&fused, &two_step);
            assert!(
                err < 1e-6,
                "SwiGLU combine fusion mismatch for limit={limit:?}: {err}"
            );
        }

        // Verify asymmetric clamp contract: negative gate is NOT clamped while up IS clamped to [-limit, limit].
        let v_neg_gate = swiglu_elem_f32(-5.0, -5.0, Some(1.5));
        let expected = (-5.0f32 / (1.0 + 5.0f32.exp())) * (-1.5f32);
        assert!((v_neg_gate - expected).abs() < 1e-6);
    }

    #[test]
    fn test_q4_group64_zen7_256_expert_topk8_parity_vs_dequant_dense() {
        let mut rng = Lcg(0x0464_0256);
        let cfg = MetalIndexedMoeConfig::new(256, 8, 128, 64);
        let num_tokens = 2;

        let x = rng.vec_f32(num_tokens * cfg.hidden_dim, 0.5);
        let gate_fp = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let up_fp = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let down_fp = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

        let (gq, gs, gb) = pack_afq_q4_group64(
            &gate_fp,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let (uq, us, ub) = pack_afq_q4_group64(
            &up_fp,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let (dq, ds, db) = pack_afq_q4_group64(
            &down_fp,
            cfg.num_experts,
            cfg.hidden_dim,
            cfg.intermediate_dim,
        )
        .unwrap();

        let topk_ids = vec![
            0, 31, 64, 95, 128, 160, 223, 255, // tok 0
            7, 42, 88, 111, 144, 199, 230, 254, // tok 1
        ];
        let topk_weights = vec![
            0.20, 0.16, 0.14, 0.13, 0.12, 0.10, 0.08, 0.07, // tok 0
            0.25, 0.15, 0.15, 0.12, 0.11, 0.09, 0.08, 0.05, // tok 1
        ];

        let q4_out = cpu_indexed_moe_q4_g64_reference(
            &cfg,
            &x,
            (&gq, &gs, &gb),
            (&uq, &us, &ub),
            (&dq, &ds, &db),
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();

        // Compare against dense MoE executed over explicitly dequantized AFQ Q4 weights.
        let gate_deq = dequantize_afq_q4_group64(
            &gq,
            &gs,
            &gb,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let up_deq = dequantize_afq_q4_group64(
            &uq,
            &us,
            &ub,
            cfg.num_experts,
            cfg.intermediate_dim,
            cfg.hidden_dim,
        )
        .unwrap();
        let down_deq = dequantize_afq_q4_group64(
            &dq,
            &ds,
            &db,
            cfg.num_experts,
            cfg.hidden_dim,
            cfg.intermediate_dim,
        )
        .unwrap();

        let dense_deq_out = cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_deq,
            &up_deq,
            &down_deq,
            &topk_ids,
            &topk_weights,
            num_tokens,
        )
        .unwrap();

        let err = max_abs_diff(&q4_out, &dense_deq_out);
        assert!(
            err < 1e-5,
            "Q4_G64 Zen 7 256-expert top_k=8 parity vs dequantized dense: {err}"
        );
    }

    #[test]
    fn test_q4_group64_pack_unpack_exact_affine_invariants() {
        // Group 0: exact 16-level grid [0..15] * 0.1 - 0.5 -> zero quantization error.
        // Group 1: constant group (all 0.375) -> scale = 1.0, bias = 0.375, all nibbles = 0.
        let mut weights = vec![0.0f32; 128];
        for i in 0..64 {
            let level = (i % 16) as f32;
            weights[i] = -0.5 + level * 0.1;
        }
        for v in &mut weights[64..128] {
            *v = 0.375;
        }

        let (w_q, scales, biases) = pack_afq_q4_group64(&weights, 1, 1, 128).unwrap();
        assert_eq!(w_q.len(), 16);
        assert_eq!(scales.len(), 2);
        assert_eq!(biases.len(), 2);

        // Verify LSB-first nibble packing for first word (levels 0..7).
        assert_eq!(w_q[0], 0x7654_3210u32);
        // Constant group must pack to all zeros with scale 1.0 and bias 0.375.
        assert_eq!(scales[1], 1.0);
        assert_eq!(biases[1], 0.375);
        assert!(w_q[8..16].iter().all(|&word| word == 0));

        let roundtrip = dequantize_afq_q4_group64(&w_q, &scales, &biases, 1, 1, 128).unwrap();
        let err = max_abs_diff(&weights, &roundtrip);
        assert!(err < 1e-6, "exact affine Q4 roundtrip error {err}");

        // Verify fused algebraic identity: scale * sum(x*q) + bias * sum(x) == sum(x * w_deq).
        let mut rng = Lcg(7);
        let x = rng.vec_f32(128, 1.0);
        let ids = [0u32];
        let fused = cpu_indexed_moe_q4_g64_gemv_reference(
            &x, &w_q, &scales, &biases, &ids, 1, 1, 1, 1, 128, false,
        )
        .unwrap();
        let dense =
            cpu_indexed_moe_gemv_reference(&x, &roundtrip, &ids, 1, 1, 1, 1, 128, false).unwrap();
        assert!(max_abs_diff(&fused, &dense) < 1e-5);
    }

    #[test]
    fn test_zero_routing_weights_and_partial_zero_weights() {
        let mut rng = Lcg(123);
        let cfg = MetalIndexedMoeConfig::new(8, 4, 16, 8);
        let x = rng.vec_f32(cfg.hidden_dim, 1.0);
        let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.3);
        let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.3);
        let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.3);
        let topk_ids = vec![0u32, 3, 5, 7];

        // All-zero weights produce exact zeros.
        let zeros = cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &[0.0, 0.0, 0.0, 0.0],
            1,
        )
        .unwrap();
        assert!(zeros.iter().all(|&v| v == 0.0));

        // Partial zero weights: routing [0.0, 0.6, 0.0, 0.4] must match 2-expert [3, 7] with [0.6, 0.4].
        let partial = cpu_indexed_moe_reference(
            &cfg,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &topk_ids,
            &[0.0, 0.6, 0.0, 0.4],
            1,
        )
        .unwrap();
        let cfg2 = MetalIndexedMoeConfig::new(8, 2, 16, 8);
        let active_only = cpu_indexed_moe_reference(
            &cfg2,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[3u32, 7],
            &[0.6, 0.4],
            1,
        )
        .unwrap();
        assert!(max_abs_diff(&partial, &active_only) < 1e-6);
    }

    #[test]
    fn test_out_of_bounds_expert_id_safety_yields_zero_contribution() {
        let mut rng = Lcg(555);
        let cfg = MetalIndexedMoeConfig::new(4, 2, 64, 64);
        let x = rng.vec_f32(cfg.hidden_dim, 0.5);
        let gate_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let up_w = rng.vec_f32(cfg.num_experts * cfg.intermediate_dim * cfg.hidden_dim, 0.2);
        let down_w = rng.vec_f32(cfg.num_experts * cfg.hidden_dim * cfg.intermediate_dim, 0.2);

        // Slot 1 has an invalid expert id (u32::MAX / num_experts) — must safely zero-contribute.
        for bad_id in [4u32, u32::MAX] {
            let dense_oob = cpu_indexed_moe_reference(
                &cfg,
                &x,
                &gate_w,
                &up_w,
                &down_w,
                &[2u32, bad_id],
                &[0.7, 0.3],
                1,
            )
            .unwrap();
            let dense_valid = cpu_indexed_moe_reference(
                &cfg,
                &x,
                &gate_w,
                &up_w,
                &down_w,
                &[2u32, 0u32],
                &[0.7, 0.0],
                1,
            )
            .unwrap();
            assert!(max_abs_diff(&dense_oob, &dense_valid) < 1e-6);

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
            let q4_oob = cpu_indexed_moe_q4_g64_reference(
                &cfg,
                &x,
                (&gq, &gs, &gb),
                (&uq, &us, &ub),
                (&dq, &ds, &db),
                &[2u32, bad_id],
                &[0.7, 0.3],
                1,
            )
            .unwrap();
            let q4_valid = cpu_indexed_moe_q4_g64_reference(
                &cfg,
                &x,
                (&gq, &gs, &gb),
                (&uq, &us, &ub),
                (&dq, &ds, &db),
                &[2u32, 0u32],
                &[0.7, 0.0],
                1,
            )
            .unwrap();
            assert!(max_abs_diff(&q4_oob, &q4_valid) < 1e-6);
        }
    }

    #[test]
    fn test_duplicate_expert_ids_in_topk_accumulate_additively() {
        let mut rng = Lcg(777);
        let cfg_dup = MetalIndexedMoeConfig::new(8, 2, 16, 12);
        let cfg_one = MetalIndexedMoeConfig::new(8, 1, 16, 12);
        let x = rng.vec_f32(16, 0.8);
        let gate_w = rng.vec_f32(8 * 12 * 16, 0.25);
        let up_w = rng.vec_f32(8 * 12 * 16, 0.25);
        let down_w = rng.vec_f32(8 * 16 * 12, 0.25);

        let dup = cpu_indexed_moe_reference(
            &cfg_dup,
            &x,
            &gate_w,
            &up_w,
            &down_w,
            &[5u32, 5u32],
            &[0.35, 0.65],
            1,
        )
        .unwrap();
        let single =
            cpu_indexed_moe_reference(&cfg_one, &x, &gate_w, &up_w, &down_w, &[5u32], &[1.0], 1)
                .unwrap();
        assert!(max_abs_diff(&dup, &single) < 1e-6);
    }

    #[test]
    fn test_empty_tokens_and_buffer_length_validation() {
        let cfg = MetalIndexedMoeConfig::new(4, 2, 64, 64);
        let w = vec![0.0f32; 4 * 64 * 64];
        let (wq, sc, bi) = pack_afq_q4_group64(&w, 4, 64, 64).unwrap();

        // num_tokens == 0 returns empty Vec cleanly.
        assert!(
            cpu_indexed_moe_reference(&cfg, &[], &w, &w, &w, &[], &[], 0)
                .unwrap()
                .is_empty()
        );
        assert!(cpu_indexed_moe_q4_g64_reference(
            &cfg,
            &[],
            (&wq, &sc, &bi),
            (&wq, &sc, &bi),
            (&wq, &sc, &bi),
            &[],
            &[],
            0
        )
        .unwrap()
        .is_empty());

        // Mismatched slice lengths return Err cleanly.
        assert!(
            cpu_indexed_moe_reference(&cfg, &[1.0], &w, &w, &w, &[0, 1], &[0.5, 0.5], 1).is_err()
        );
        assert!(cpu_indexed_moe_reference(
            &cfg,
            &vec![0.0f32; 64],
            &w[..10],
            &w,
            &w,
            &[0, 1],
            &[0.5, 0.5],
            1
        )
        .is_err());
        assert!(cpu_indexed_moe_swiglu_combine_reference(
            &[1.0; 4],
            &[1.0; 2],
            &[0.5, 0.5],
            1,
            2,
            2,
            true,
            None
        )
        .is_err());
    }

    #[test]
    fn test_metal_availability_flag_matches_feature() {
        // Pure compile-time + env check; never touches GPU hardware.
        if std::env::var(ENV_DISABLE_METAL_INDEXED_MOE).is_err() {
            assert_eq!(metal_indexed_moe_available(), cfg!(feature = "metal"));
        }
    }
}
