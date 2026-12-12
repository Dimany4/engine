//! Native Metal kernels for DFlash 2 block-diffusion speculative decoding:
//! - `dflash2_block_conv_metal`: fused dynamic 2-tap block convolution + optional residual
//! - `dflash2_topk_metal`: single-pass streaming top-k over full vocab logits (`[slots, vocab]`)
//! - `dflash2_greedy_walk_metal`: single-dispatch pairwise candidate path walk over all slots

#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::Tensor;
#[cfg(feature = "metal")]
use hanzo_ml::{DType, Device, Result, Storage};

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};

#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};

#[cfg(feature = "metal")]
use std::collections::HashMap;
#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

pub const DFLASH2_MAX_TOPK: usize = 128;
pub const DFLASH2_MAX_WALK_RANK: usize = 4096;

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub struct DFlash2BlockConvParams<'a> {
    pub x: &'a Tensor,
    pub dynamic: &'a Tensor,
    pub base_kernel: &'a Tensor,
    pub residual: Option<&'a Tensor>,
    pub kernel_size: usize,
    pub group_size: usize,
    pub half_idx: usize,
}

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub struct DFlash2GreedyWalkParams<'a> {
    pub topk_values: &'a Tensor,
    pub topk_indices: &'a Tensor,
    pub gate_hidden: &'a Tensor,
    pub pred_codebook: &'a Tensor,
    pub succ_codebook: &'a Tensor,
    pub anchor_token: u32,
}

#[cfg(feature = "metal")]
static DFLASH2_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
static DFLASH2_PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

#[cfg(feature = "metal")]
const DFLASH2_METAL_SOURCE: &str = include_str!("kernels/dflash2.metal");

#[cfg(feature = "metal")]
fn load_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = DFLASH2_LIBRARY.get() {
        return Ok(lib.clone());
    }
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    opts.setMathMode(MTLMathMode::Fast);
    let lib = device
        .new_library_with_source(DFLASH2_METAL_SOURCE, Some(&opts))
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to compile DFlash2 Metal kernels: {e}"))
        })?;
    Ok(DFLASH2_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let lock = DFLASH2_PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let map = lock
            .read()
            .map_err(|e| hanzo_ml::Error::Msg(format!("DFlash2 pipeline lock poisoned: {e}")))?;
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
    }
    let lib = load_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!(
            "Failed to load DFlash2 Metal function '{name}': {e}"
        ))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to create DFlash2 pipeline '{name}': {e}"))
        })?;
    let mut map = lock
        .write()
        .map_err(|e| hanzo_ml::Error::Msg(format!("DFlash2 pipeline lock poisoned: {e}")))?;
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
fn dtype_suffix(dt: DType) -> Result<&'static str> {
    match dt {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        other => hanzo_ml::bail!("dflash2 metal kernel unsupported dtype {other:?}"),
    }
}

#[repr(C)]
#[cfg(feature = "metal")]
struct BlockConvUniforms {
    slots: i32,
    hidden: i32,
    kernel_size: i32,
    group_size: i32,
    half_idx: i32,
    has_residual: i32,
}

#[repr(C)]
#[cfg(feature = "metal")]
struct TopkUniforms {
    nrows: i32,
    ncols: i32,
    k: i32,
}

#[repr(C)]
#[cfg(feature = "metal")]
struct GreedyWalkUniforms {
    anchor_token: u32,
    slots: i32,
    top_k: i32,
    rank: i32,
}

#[cfg(feature = "metal")]
pub fn dflash2_block_conv_metal(params: DFlash2BlockConvParams<'_>) -> Result<Tensor> {
    let x = params.x.contiguous()?;
    let dynamic = params.dynamic.contiguous()?;
    let base_kernel = params.base_kernel.contiguous()?;
    let residual = match params.residual {
        Some(r) => Some(r.contiguous()?),
        None => None,
    };

    let (slots, hidden) = x.dims2()?;
    let dt = x.dtype();
    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("dflash2_block_conv_metal expects Metal device");
    };

    let total = slots * hidden;
    let out = Tensor::zeros((slots, hidden), dt, x.device())?;
    if total == 0 {
        return Ok(out);
    }

    let kernel_name = format!("dflash2_block_conv_{}", dtype_suffix(dt)?);
    let pipeline = load_pipeline(dev.device(), &kernel_name)?;

    let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
    let (dyn_buf, dyn_off) = metal_buffer_and_offset(&dynamic)?;
    let (base_buf, base_off) = metal_buffer_and_offset(&base_kernel)?;
    let (res_buf, res_off, has_residual) = match &residual {
        Some(r) => {
            let (b, o) = metal_buffer_and_offset(r)?;
            (b, o, 1i32)
        }
        None => (x_buf.clone(), x_off, 0i32),
    };
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    let uniforms = BlockConvUniforms {
        slots: slots as i32,
        hidden: hidden as i32,
        kernel_size: params.kernel_size as i32,
        group_size: params.group_size as i32,
        half_idx: params.half_idx as i32,
        has_residual,
    };

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&x_buf), x_off);
    encoder.set_input_buffer(1, Some(&dyn_buf), dyn_off);
    encoder.set_input_buffer(2, Some(&base_buf), base_off);
    encoder.set_input_buffer(3, Some(&res_buf), res_off);
    encoder.set_output_buffer(4, Some(&out_buf), out_off);
    encoder.set_bytes(5, &uniforms);

    let threads_per_tg = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let grid = MTLSize {
        width: total.div_ceil(256),
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, threads_per_tg);
    Ok(out)
}

#[cfg(feature = "metal")]
pub fn dflash2_topk_metal(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let logits = logits.contiguous()?;
    let (nrows, ncols) = logits.dims2()?;
    if k == 0 || k > DFLASH2_MAX_TOPK {
        hanzo_ml::bail!("dflash2_topk_metal k={k} must be in 1..={DFLASH2_MAX_TOPK}");
    }
    let dt = logits.dtype();
    let Device::Metal(dev) = logits.device() else {
        hanzo_ml::bail!("dflash2_topk_metal expects Metal device");
    };

    let values = Tensor::zeros((nrows, k), DType::F32, logits.device())?;
    let indices = Tensor::zeros((nrows, k), DType::U32, logits.device())?;
    if nrows == 0 {
        return Ok((values, indices));
    }

    let kernel_name = format!("dflash2_topk_{}", dtype_suffix(dt)?);
    let pipeline = load_pipeline(dev.device(), &kernel_name)?;

    let (l_buf, l_off) = metal_buffer_and_offset(&logits)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&values)?;
    let (i_buf, i_off) = metal_buffer_and_offset(&indices)?;

    let uniforms = TopkUniforms {
        nrows: nrows as i32,
        ncols: ncols as i32,
        k: k as i32,
    };

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&l_buf), l_off);
    encoder.set_output_buffer(1, Some(&v_buf), v_off);
    encoder.set_output_buffer(2, Some(&i_buf), i_off);
    encoder.set_bytes(3, &uniforms);

    encoder.dispatch_thread_groups(
        MTLSize {
            width: nrows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((values, indices))
}

#[cfg(feature = "metal")]
pub fn dflash2_greedy_walk_metal(params: DFlash2GreedyWalkParams<'_>) -> Result<Tensor> {
    let topk_values = params.topk_values.contiguous()?;
    let topk_indices = params.topk_indices.contiguous()?;
    let gate_hidden = params.gate_hidden.contiguous()?;
    let pred_codebook = params.pred_codebook.contiguous()?;
    let succ_codebook = params.succ_codebook.contiguous()?;

    let (slots, top_k) = topk_values.dims2()?;
    let (gh_slots, rank) = gate_hidden.dims2()?;
    if gh_slots != slots {
        hanzo_ml::bail!("dflash2_greedy_walk_metal slots mismatch: {slots} vs {gh_slots}");
    }
    if top_k == 0 || top_k > DFLASH2_MAX_TOPK {
        hanzo_ml::bail!(
            "dflash2_greedy_walk_metal top_k={top_k} must be in 1..={DFLASH2_MAX_TOPK}"
        );
    }
    if rank == 0 || rank > DFLASH2_MAX_WALK_RANK {
        hanzo_ml::bail!(
            "dflash2_greedy_walk_metal rank={rank} must be in 1..={DFLASH2_MAX_WALK_RANK}"
        );
    }

    let dt = gate_hidden.dtype();
    if pred_codebook.dtype() != dt || succ_codebook.dtype() != dt {
        hanzo_ml::bail!(
            "dflash2_greedy_walk_metal dtype mismatch: gate={dt:?} pred={:?} succ={:?}",
            pred_codebook.dtype(),
            succ_codebook.dtype()
        );
    }

    let Device::Metal(dev) = gate_hidden.device() else {
        hanzo_ml::bail!("dflash2_greedy_walk_metal expects Metal device");
    };

    let out_tokens = Tensor::zeros((slots,), DType::U32, gate_hidden.device())?;
    if slots == 0 {
        return Ok(out_tokens);
    }

    let kernel_name = format!("dflash2_greedy_walk_{}", dtype_suffix(dt)?);
    let pipeline = load_pipeline(dev.device(), &kernel_name)?;

    let (tv_buf, tv_off) = metal_buffer_and_offset(&topk_values)?;
    let (ti_buf, ti_off) = metal_buffer_and_offset(&topk_indices)?;
    let (gh_buf, gh_off) = metal_buffer_and_offset(&gate_hidden)?;
    let (pc_buf, pc_off) = metal_buffer_and_offset(&pred_codebook)?;
    let (sc_buf, sc_off) = metal_buffer_and_offset(&succ_codebook)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out_tokens)?;

    let uniforms = GreedyWalkUniforms {
        anchor_token: params.anchor_token,
        slots: slots as i32,
        top_k: top_k as i32,
        rank: rank as i32,
    };

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&tv_buf), tv_off);
    encoder.set_input_buffer(1, Some(&ti_buf), ti_off);
    encoder.set_input_buffer(2, Some(&gh_buf), gh_off);
    encoder.set_input_buffer(3, Some(&pc_buf), pc_off);
    encoder.set_input_buffer(4, Some(&sc_buf), sc_off);
    encoder.set_output_buffer(5, Some(&out_buf), out_off);
    encoder.set_bytes(6, &uniforms);
    encoder
        .set_threadgroup_memory_length(0, (rank * std::mem::size_of::<f32>()).next_multiple_of(16));

    encoder.dispatch_thread_groups(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(out_tokens)
}
