//! Metal GDN kernels for Gated Delta Net recurrence, causal conv1d, and fused gating.
//!
//! Mirrors the CUDA implementations in `cuda/gdn.rs`.

#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
#[cfg(feature = "metal")]
use hanzo_ml::{DType, Device, Result, Storage, Tensor};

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

#[cfg(feature = "metal")]
static GDN_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
type Pipelines = HashMap<String, ComputePipeline>;

#[cfg(feature = "metal")]
static GDN_PIPELINES: OnceLock<RwLock<Pipelines>> = OnceLock::new();

#[cfg(feature = "metal")]
const GDN_METAL_SOURCE: &str = include_str!("kernels/gdn.metal");

#[cfg(feature = "metal")]
fn load_gdn_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = GDN_LIBRARY.get() {
        return Ok(lib.clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(GDN_METAL_SOURCE, Some(&compile_options))
        .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to compile GDN Metal kernels: {e}")))?;
    Ok(GDN_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let pipelines_lock = GDN_PIPELINES.get_or_init(|| RwLock::new(Pipelines::new()));

    // Check read lock first
    {
        let pipelines = pipelines_lock
            .read()
            .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to lock pipeline cache: {e}")))?;
        if let Some(pipeline) = pipelines.get(name) {
            return Ok(pipeline.clone());
        }
    }

    // Not found, compile and insert
    let lib = load_gdn_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!("Failed to load Metal function '{name}': {e}"))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to create pipeline for '{name}': {e}"))
        })?;

    let mut pipelines = pipelines_lock.write().map_err(|e| {
        hanzo_ml::Error::Msg(format!("Failed to lock pipeline cache for write: {e}"))
    })?;
    pipelines.insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

// Helper to extract Metal buffer and byte offset from a tensor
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

// ============================================================================
// Public API: gated_delta_rule_recurrence
// ============================================================================

/// Gated delta rule recurrence on Metal.
///
/// q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
/// state: [BH, K, V] (mutated in-place)
/// Returns: output [BH, S, V]
#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("gated_delta_rule_recurrence_metal: expected Metal device");
    };

    let kernel_name = match k_dim {
        128 => "gated_delta_rule_128_64",
        64 => "gated_delta_rule_64_64",
        _ => "gated_delta_rule_fallback",
    };
    let bv = 64usize;

    let pipeline = load_pipeline(dev.device(), kernel_name)?;

    // Allocate output without zero-fill (kernel writes every element unconditionally)
    let output = alloc_metal_uninit(dev, (bh, seq_len, v_dim), DType::F32, "gdn_out")?;

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&g_buf), g_off);
    encoder.set_input_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&state_buf), state_off);
    encoder.set_output_buffer(6, Some(&out_buf), out_off);

    let seq_len_i32 = seq_len as i32;
    let v_dim_i32 = v_dim as i32;

    if kernel_name == "gated_delta_rule_fallback" {
        let k_dim_i32 = k_dim as i32;
        encoder.set_bytes(7, &seq_len_i32);
        encoder.set_bytes(8, &k_dim_i32);
        encoder.set_bytes(9, &v_dim_i32);
        // Dynamic threadgroup memory: 2 * k_dim floats
        encoder.set_threadgroup_memory_length(0, 2 * k_dim * std::mem::size_of::<f32>());
    } else {
        encoder.set_bytes(7, &seq_len_i32);
        encoder.set_bytes(8, &v_dim_i32);
    }

    let grid_x = v_dim.div_ceil(bv);
    let thread_groups = MTLSize {
        width: grid_x,
        height: bh,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: bv,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok(output)
}

/// Fused GDN recurrence with per-step state trail recording on Metal (single dispatch for
/// speculative verification blocks such as DFlash 2 `block_size=8`).
///
/// Returns `(output [BH, S, V], trail_states [S, BH, K, V])`.
#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence_with_trail_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<(Tensor, Tensor)> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("gated_delta_rule_recurrence_with_trail_metal: expected Metal device");
    };

    let kernel_name = match k_dim {
        128 => "gated_delta_rule_with_trail_128_64",
        64 => "gated_delta_rule_with_trail_64_64",
        other => hanzo_ml::bail!(
            "gated_delta_rule_recurrence_with_trail_metal unsupported k_dim={other}"
        ),
    };
    let bv = 64usize;
    let pipeline = load_pipeline(dev.device(), kernel_name)?;

    let output = alloc_metal_uninit(dev, (bh, seq_len, v_dim), DType::F32, "gdn_trail_out")?;
    let trail_states = alloc_metal_uninit(
        dev,
        (seq_len, bh, k_dim, v_dim),
        DType::F32,
        "gdn_trail_states",
    )?;

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;
    let (trail_buf, trail_off) = metal_buffer_and_offset(&trail_states)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&g_buf), g_off);
    encoder.set_input_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&state_buf), state_off);
    encoder.set_output_buffer(6, Some(&out_buf), out_off);
    encoder.set_output_buffer(7, Some(&trail_buf), trail_off);

    let seq_len_i32 = seq_len as i32;
    let v_dim_i32 = v_dim as i32;
    let bh_i32 = bh as i32;
    encoder.set_bytes(8, &seq_len_i32);
    encoder.set_bytes(9, &v_dim_i32);
    encoder.set_bytes(10, &bh_i32);

    encoder.dispatch_thread_groups(
        MTLSize {
            width: v_dim.div_ceil(bv),
            height: bh,
            depth: 1,
        },
        MTLSize {
            width: bv,
            height: 1,
            depth: 1,
        },
    );

    Ok((output, trail_states))
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn gated_delta_rule_recurrence_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("gated_delta_rule_recurrence_metal requires the metal feature")
}

// ============================================================================
// Public API: chunked_gated_delta_rule_recurrence (prefill optimization)
// ============================================================================

/// Whether Metal Chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) is enabled
/// (default: `true`; set `HANZO_GDN_METAL_WY=0` to revert to row-parallel recurrence).
#[cfg(feature = "metal")]
pub fn metal_wy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_GDN_METAL_WY")
            .map(|val| val != "0" && val != "false")
            .unwrap_or(true)
    })
}

/// Chunked gated delta rule recurrence on Metal (prefill optimization).
///
/// For `k_dim == 128 && v_dim == 128` (Zen 7 / Qwen 3.5), dispatches the 2-stage
/// chunked WY recurrence (`chunk=16`) using native F32 `simdgroup_float8x8` MMA
/// (`gdn_wy_prepare_16_128` + `gdn_wy_scan_16_128`), unless `HANZO_GDN_METAL_WY=0`.
/// Falls back to `gated_delta_rule_rows_{128,64}_4` for other shapes or when disabled.
///
/// q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
/// state: [BH, K, V] (mutated in-place)
/// Returns: output [BH, S, V]
#[cfg(feature = "metal")]
pub fn chunked_gated_delta_rule_recurrence_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_metal: expected Metal device");
    };

    if metal_wy_enabled() && k_dim == 128 && v_dim == 128 && seq_len >= 16 {
        return chunked_wy_gated_delta_rule_16_128_metal(
            dev, &q, &k, &v, &g, &beta, state, false, bh, 1, seq_len, 1.0f32,
        );
    }

    // Four simdgroups per threadgroup, each covering four V rows (eight lanes per row).
    const NSG: usize = 4;
    let kernel_name = match k_dim {
        128 => "gated_delta_rule_rows_128_4",
        64 => "gated_delta_rule_rows_64_4",
        _ => {
            // Fallback to sequential kernel for unsupported k_dim
            return gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state);
        }
    };
    if v_dim % 4 != 0 {
        return gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state);
    }

    let pipeline = load_pipeline(dev.device(), kernel_name)?;

    // Allocate output without zero-fill (kernel writes every element unconditionally)
    let output = alloc_metal_uninit(dev, (bh, seq_len, v_dim), DType::F32, "gdn_out")?;

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&g_buf), g_off);
    encoder.set_input_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&state_buf), state_off);
    encoder.set_output_buffer(6, Some(&out_buf), out_off);

    let seq_len_i32 = seq_len as i32;
    let v_dim_i32 = v_dim as i32;
    encoder.set_bytes(7, &seq_len_i32);
    encoder.set_bytes(8, &v_dim_i32);

    let rows_per_group = 4 * NSG;
    let thread_groups = MTLSize {
        width: v_dim.div_ceil(rows_per_group),
        height: bh,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 32 * NSG,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok(output)
}

/// Layout-native 2-stage chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) on Metal.
///
/// Reads `q, k, v` directly in `[B, S, H, 128]` and `g, beta` in `[B, S, H]` (scaling `q` by
/// `1/sqrt(128)` inside the kernel), eliminating 6 full-tensor transpose+contiguous copies and
/// the `q * scale` launch per GDN layer. Mutates `state` `[B*H, 128, 128]` in place and returns
/// output `[B, S, H, 128]` F32.
#[cfg(feature = "metal")]
pub fn chunked_gated_delta_rule_recurrence_native_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (batch, seq_len, num_heads, k_dim) = q.dims4()?;
    let v_dim = v.dim(3)?;
    if k_dim != 128 || v_dim != 128 {
        hanzo_ml::bail!(
            "chunked_gated_delta_rule_recurrence_native_metal requires k_dim=v_dim=128, got ({k_dim}, {v_dim})"
        );
    }

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_native_metal: expected Metal device");
    };

    let qscale = 1.0f32 / (k_dim as f32).sqrt();
    chunked_wy_gated_delta_rule_16_128_metal(
        dev,
        &q,
        &k,
        &v,
        &g,
        &beta,
        state,
        true,
        batch * num_heads,
        num_heads,
        seq_len,
        qscale,
    )
}

/// 2-stage chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) using native F32
/// `simdgroup_float8x8` MMA on Apple Silicon.
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn chunked_wy_gated_delta_rule_16_128_metal(
    dev: &hanzo_ml::MetalDevice,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    native: bool,
    bh: usize,
    num_heads: usize,
    seq_len: usize,
    qscale: f32,
) -> Result<Tensor> {
    const CHUNK: usize = 16;
    const REC_FLOATS: usize = 548; // 256 (Tb) + 256 (D) + 36 (gates)

    let num_chunks = seq_len.div_ceil(CHUNK);

    let (prep_name, scan_name) = if native {
        ("gdn_wy_prepare_16_128_native", "gdn_wy_scan_16_128_native")
    } else {
        ("gdn_wy_prepare_16_128", "gdn_wy_scan_16_128")
    };
    let prep_pipeline = load_pipeline(dev.device(), prep_name)?;
    let scan_pipeline = load_pipeline(dev.device(), scan_name)?;

    let scratch = alloc_metal_uninit(dev, (bh, num_chunks, REC_FLOATS), DType::F32, "gdn_wy_rec")?;
    let output = if native {
        let batch = bh / num_heads;
        alloc_metal_uninit(
            dev,
            (batch, seq_len, num_heads, 128),
            DType::F32,
            "gdn_wy_out",
        )?
    } else {
        alloc_metal_uninit(dev, (bh, seq_len, 128), DType::F32, "gdn_wy_out")?
    };

    let (q_buf, q_off) = metal_buffer_and_offset(q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(beta)?;
    let (scratch_buf, scratch_off) = metal_buffer_and_offset(&scratch)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let seq_len_i32 = seq_len as i32;
    let num_chunks_i32 = num_chunks as i32;
    let num_heads_i32 = num_heads as i32;

    // Stage 1: prepare (Tb, D, gates) in parallel across all (chunk, bh).
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&prep_pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&g_buf), g_off);
        encoder.set_input_buffer(3, Some(&beta_buf), beta_off);
        encoder.set_output_buffer(4, Some(&scratch_buf), scratch_off);
        encoder.set_bytes(5, &seq_len_i32);
        encoder.set_bytes(6, &num_chunks_i32);
        encoder.set_bytes(7, &num_heads_i32);
        encoder.set_bytes(8, &qscale);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: num_chunks,
                height: bh,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    // Stage 2: scan chunks with resident simdgroup_float8x8 state tiles (4 TGs x 32 V-cols per bh).
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&scan_pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&v_buf), v_off);
        encoder.set_input_buffer(3, Some(&scratch_buf), scratch_off);
        encoder.set_output_buffer(4, Some(&state_buf), state_off);
        encoder.set_output_buffer(5, Some(&out_buf), out_off);
        encoder.set_bytes(6, &seq_len_i32);
        encoder.set_bytes(7, &num_chunks_i32);
        encoder.set_bytes(8, &num_heads_i32);
        encoder.set_bytes(9, &qscale);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: bh,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    Ok(output)
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn chunked_gated_delta_rule_recurrence_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_metal requires the metal feature")
}

/// Single decode step (seq_len==1) on Metal, mirroring `gdn_step_vulkan`.
///
/// Inputs are already flattened to the [BH, ..] layout (no per-token transpose): q,k [BH, K]; v
/// [BH, V]; g,beta [BH]; state [BH, K, V] (updated in place). q must already be 1/sqrt(K)-scaled.
/// Reuses the fused recurrence kernel with S=1, then returns y [BH, V]. The win over the general
/// `recurrence_metal` path is skipping `recurrence_flatten`/`recurrence_unflatten`'s transposes.
#[cfg(feature = "metal")]
pub fn gated_delta_rule_step_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (bh, k_dim) = q.dims2()?;
    let v_dim = v.dim(1)?;
    let q = q.reshape((bh, 1, k_dim))?;
    let k = k.reshape((bh, 1, k_dim))?;
    let v = v.reshape((bh, 1, v_dim))?;
    let g = g.reshape((bh, 1))?;
    let beta = beta.reshape((bh, 1))?;
    let y = gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state)?;
    y.reshape((bh, v_dim))
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn gated_delta_rule_step_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("gated_delta_rule_step_metal requires the metal feature")
}

// ============================================================================
// Public API: causal_conv1d
// ============================================================================

/// Causal conv1d on Metal (both update and full paths).
///
/// x (update): [B, conv_dim, 1] or (full): [B, conv_dim, S]
/// weight: [conv_dim, kernel_size]
/// conv_state: [B, conv_dim, kernel_size]
/// Returns: (output, new_conv_state)
#[cfg(feature = "metal")]
pub fn causal_conv1d_metal(
    x: &Tensor,
    weight: &Tensor,
    conv_state: &Tensor,
    is_update: bool,
    kernel_size: usize,
) -> Result<(Tensor, Tensor)> {
    let x = x.contiguous()?;
    let weight = weight.contiguous()?;
    let conv_state = conv_state.contiguous()?;

    let dtype = x.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!(
            "causal_conv1d_metal: unsupported dtype {dtype:?}, expected F16, BF16, or F32"
        ),
    };

    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("causal_conv1d_metal: expected Metal device");
    };

    if is_update {
        let batch_size = x.dim(0)?;
        let conv_dim = x.dim(1)?;

        let kernel_name = format!("causal_conv1d_update_{type_suffix}");
        let pipeline = load_pipeline(dev.device(), &kernel_name)?;

        let output = Tensor::zeros((batch_size, conv_dim, 1), dtype, x.device())?;
        let new_conv_state = conv_state.clone();

        let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
        let (cs_buf, cs_off) = metal_buffer_and_offset(&new_conv_state)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);

        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&w_buf), w_off);
        encoder.set_output_buffer(2, Some(&cs_buf), cs_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);

        let bs = batch_size as i32;
        let cd = conv_dim as i32;
        let ks = kernel_size as i32;
        encoder.set_bytes(4, &bs);
        encoder.set_bytes(5, &cd);
        encoder.set_bytes(6, &ks);

        let thread_groups = MTLSize {
            width: conv_dim.div_ceil(256),
            height: batch_size,
            depth: 1,
        };
        let threads_per_group = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(thread_groups, threads_per_group);

        Ok((output, new_conv_state))
    } else {
        let batch_size = x.dim(0)?;
        let conv_dim = x.dim(1)?;
        let seq_len = x.dim(2)?;

        // Full convolution kernel
        let conv_name = format!("causal_conv1d_full_{type_suffix}");
        let conv_pipeline = load_pipeline(dev.device(), &conv_name)?;

        let output = Tensor::zeros((batch_size, conv_dim, seq_len), dtype, x.device())?;

        let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

        {
            let encoder = dev.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder.as_ref();
            encoder.set_compute_pipeline_state(&conv_pipeline);

            encoder.set_input_buffer(0, Some(&x_buf), x_off);
            encoder.set_input_buffer(1, Some(&w_buf), w_off);
            encoder.set_output_buffer(2, Some(&out_buf), out_off);

            let bs = batch_size as i32;
            let cd = conv_dim as i32;
            let sl = seq_len as i32;
            let ks = kernel_size as i32;
            encoder.set_bytes(3, &bs);
            encoder.set_bytes(4, &cd);
            encoder.set_bytes(5, &sl);
            encoder.set_bytes(6, &ks);

            let thread_groups = MTLSize {
                width: conv_dim.div_ceil(256),
                height: seq_len,
                depth: batch_size,
            };
            let threads_per_group = MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_groups, threads_per_group);
        }

        // Save conv state kernel
        let save_name = format!("save_conv_state_{type_suffix}");
        let save_pipeline = load_pipeline(dev.device(), &save_name)?;

        let new_conv_state = Tensor::zeros((batch_size, conv_dim, kernel_size), dtype, x.device())?;
        let (cs_buf, cs_off) = metal_buffer_and_offset(&new_conv_state)?;

        {
            let encoder = dev.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder.as_ref();
            encoder.set_compute_pipeline_state(&save_pipeline);

            encoder.set_input_buffer(0, Some(&x_buf), x_off);
            encoder.set_output_buffer(1, Some(&cs_buf), cs_off);

            let bs = batch_size as i32;
            let cd = conv_dim as i32;
            let sl = seq_len as i32;
            let ks = kernel_size as i32;
            encoder.set_bytes(2, &bs);
            encoder.set_bytes(3, &cd);
            encoder.set_bytes(4, &sl);
            encoder.set_bytes(5, &ks);

            let thread_groups = MTLSize {
                width: conv_dim.div_ceil(256),
                height: batch_size,
                depth: 1,
            };
            let threads_per_group = MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_groups, threads_per_group);
        }

        Ok((output, new_conv_state))
    }
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn causal_conv1d_metal(
    _x: &hanzo_ml::Tensor,
    _weight: &hanzo_ml::Tensor,
    _conv_state: &hanzo_ml::Tensor,
    _is_update: bool,
    _kernel_size: usize,
) -> hanzo_ml::Result<(hanzo_ml::Tensor, hanzo_ml::Tensor)> {
    hanzo_ml::bail!("causal_conv1d_metal requires the metal feature")
}

// ============================================================================
// Public API: fused_gdn_gating
// ============================================================================

/// Fused GDN gating on Metal.
///
/// b, a: [total_elements] (f16/bf16)
/// a_log, dt_bias: [num_heads] (f32)
/// Returns: (beta, g) in same dtype as input
#[cfg(feature = "metal")]
pub fn fused_gdn_gating_metal(
    b: &Tensor,
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let b = b.contiguous()?;
    let a = a.contiguous()?;
    let a_log = a_log.contiguous()?;
    let dt_bias = dt_bias.contiguous()?;

    let dtype = b.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        _ => hanzo_ml::bail!(
            "fused_gdn_gating_metal: unsupported dtype {dtype:?}, expected F16 or BF16"
        ),
    };

    let total_elements = b.elem_count();
    let num_heads = a_log.elem_count();

    let Device::Metal(dev) = b.device() else {
        hanzo_ml::bail!("fused_gdn_gating_metal: expected Metal device");
    };

    let kernel_name = format!("fused_gdn_gating_{type_suffix}");
    let pipeline = load_pipeline(dev.device(), &kernel_name)?;

    let beta_out = Tensor::zeros(b.shape(), dtype, b.device())?;
    let g_out = Tensor::zeros(b.shape(), dtype, b.device())?;

    let (b_buf, b_off) = metal_buffer_and_offset(&b)?;
    let (a_buf, a_off) = metal_buffer_and_offset(&a)?;
    let (alog_buf, alog_off) = metal_buffer_and_offset(&a_log)?;
    let (dtb_buf, dtb_off) = metal_buffer_and_offset(&dt_bias)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta_out)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g_out)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&b_buf), b_off);
    encoder.set_input_buffer(1, Some(&a_buf), a_off);
    encoder.set_input_buffer(2, Some(&alog_buf), alog_off);
    encoder.set_input_buffer(3, Some(&dtb_buf), dtb_off);
    encoder.set_output_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&g_buf), g_off);

    let total = total_elements as i32;
    let heads = num_heads as i32;
    encoder.set_bytes(6, &total);
    encoder.set_bytes(7, &heads);

    let thread_groups = MTLSize {
        width: total_elements.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok((beta_out, g_out))
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn fused_gdn_gating_metal(
    _b: &hanzo_ml::Tensor,
    _a: &hanzo_ml::Tensor,
    _a_log: &hanzo_ml::Tensor,
    _dt_bias: &hanzo_ml::Tensor,
) -> hanzo_ml::Result<(hanzo_ml::Tensor, hanzo_ml::Tensor)> {
    hanzo_ml::bail!("fused_gdn_gating_metal requires the metal feature")
}

/// Fused GDN gating on Metal for GGUF checkpoints where `neg_exp_a = -exp(A_log)` is precomputed.
///
/// b, a: [total_elements] (f32)
/// neg_exp_a, dt_bias: [num_heads] (f32)
/// Returns: (beta, g) in f32
#[cfg(feature = "metal")]
pub fn fused_gdn_gating_neg_exp_metal(
    b: &Tensor,
    a: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let b = b.to_dtype(DType::F32)?.contiguous()?;
    let a = a.to_dtype(DType::F32)?.contiguous()?;
    let neg_exp_a = neg_exp_a.to_dtype(DType::F32)?.contiguous()?;
    let dt_bias = dt_bias.to_dtype(DType::F32)?.contiguous()?;

    let total_elements = b.elem_count();
    let num_heads = neg_exp_a.elem_count();

    let Device::Metal(dev) = b.device() else {
        hanzo_ml::bail!("fused_gdn_gating_neg_exp_metal: expected Metal device");
    };

    let pipeline = load_pipeline(dev.device(), "fused_gdn_gating_neg_exp_f32")?;

    let beta_out = Tensor::zeros(b.shape(), DType::F32, b.device())?;
    let g_out = Tensor::zeros(b.shape(), DType::F32, b.device())?;

    let (b_buf, b_off) = metal_buffer_and_offset(&b)?;
    let (a_buf, a_off) = metal_buffer_and_offset(&a)?;
    let (nea_buf, nea_off) = metal_buffer_and_offset(&neg_exp_a)?;
    let (dtb_buf, dtb_off) = metal_buffer_and_offset(&dt_bias)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta_out)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g_out)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&b_buf), b_off);
    encoder.set_input_buffer(1, Some(&a_buf), a_off);
    encoder.set_input_buffer(2, Some(&nea_buf), nea_off);
    encoder.set_input_buffer(3, Some(&dtb_buf), dtb_off);
    encoder.set_output_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&g_buf), g_off);

    let total = total_elements as i32;
    let heads = num_heads as i32;
    encoder.set_bytes(6, &total);
    encoder.set_bytes(7, &heads);

    let thread_groups = MTLSize {
        width: total_elements.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok((beta_out, g_out))
}

/// Whether to route Zen 7 fused Metal ops through the `hanzo-kernel` DSL lowered MSL
/// artifacts (`hanzo-ml/src/metal/dsl/*.metal`) instead of the hand-tuned `gdn.metal` peak path.
/// Per `hanzo-kernel`'s perf-gated migration policy, the hand-tuned peak path stays default on
/// Metal (73.9 vs 71.8 tok/s on M4 Max Zen 7 35B-A3B); set `HANZO_ZEN6_DSL=1` to force the
/// 100% DSL-lowered Zen6 path on Metal (all 22 Zen6 MSL artifacts remain committed & verified).
#[cfg(feature = "metal")]
fn use_zen6_dsl() -> bool {
    static USE_DSL: OnceLock<bool> = OnceLock::new();
    *USE_DSL.get_or_init(|| {
        matches!(
            std::env::var("HANZO_ZEN6_DSL").as_deref(),
            Ok("1") | Ok("true") | Ok("on") | Ok("dsl")
        )
    })
}

/// Allocate an uninitialized pooled Metal tensor without issuing a GPU zero-fill dispatch.
/// Safe whenever the caller's Metal kernel writes every output element unconditionally.
#[cfg(feature = "metal")]
fn alloc_metal_uninit<S: Into<hanzo_ml::Shape>>(
    dev: &hanzo_ml::MetalDevice,
    shape: S,
    dtype: DType,
    label: &'static str,
) -> Result<Tensor> {
    let shape: hanzo_ml::Shape = shape.into();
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

/// Fused hyper-connection gated mean on Metal: `(1/n) * sum_s sigmoid(g_s) * xn_s`.
/// xn, g: [b, s, n, h] -> returns [b, s, h] in xn's dtype.
#[cfg(feature = "metal")]
pub fn hyper_mean_metal(xn: &Tensor, g: &Tensor) -> Result<Tensor> {
    let (b, s, n, h) = xn.dims4()?;
    let dtype = xn.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("hyper_mean_metal: unsupported dtype {dtype:?}"),
    };
    let xn = xn.contiguous()?;
    let g = if g.dtype() == dtype {
        g.contiguous()?
    } else {
        g.to_dtype(dtype)?.contiguous()?
    };

    let Device::Metal(dev) = xn.device() else {
        hanzo_ml::bail!("hyper_mean_metal: expected Metal device");
    };
    let num_tokens = b * s;
    let out = alloc_metal_uninit(dev, (b, s, h), dtype, "hyper_mean")?;

    let (xn_buf, xn_off) = metal_buffer_and_offset(&xn)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.hyper_mean_dsl(
            dtype,
            (&xn_buf, xn_off),
            (&g_buf, g_off),
            (&out_buf, out_off),
            num_tokens,
            n,
            h,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("hyper_mean_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&xn_buf), xn_off);
    encoder.set_input_buffer(1, Some(&g_buf), g_off);
    encoder.set_output_buffer(2, Some(&out_buf), out_off);

    let nt_i = num_tokens as i32;
    let n_i = n as i32;
    let h_i = h as i32;
    encoder.set_bytes(3, &nt_i);
    encoder.set_bytes(4, &n_i);
    encoder.set_bytes(5, &h_i);

    let thread_groups = MTLSize {
        width: h.div_ceil(256),
        height: num_tokens,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused hyper-connection combine on Metal: `x_s + 2 * sigmoid(inj_s / n) * y`.
/// x: [b, s, n, h], y: [b, s, h], inj: [b, s, n] -> returns [b, s, n, h] in x's dtype.
#[cfg(feature = "metal")]
pub fn hyper_combine_metal(x: &Tensor, y: &Tensor, inj: &Tensor) -> Result<Tensor> {
    let (b, s, n, h) = x.dims4()?;
    let dtype = x.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("hyper_combine_metal: unsupported dtype {dtype:?}"),
    };
    let x = x.contiguous()?;
    let y = if y.dtype() == dtype {
        y.contiguous()?
    } else {
        y.to_dtype(dtype)?.contiguous()?
    };
    let inj = if inj.dtype() == dtype {
        inj.contiguous()?
    } else {
        inj.to_dtype(dtype)?.contiguous()?
    };

    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("hyper_combine_metal: expected Metal device");
    };
    let num_tokens = b * s;
    let out = alloc_metal_uninit(dev, (b, s, n, h), dtype, "hyper_combine")?;

    let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
    let (y_buf, y_off) = metal_buffer_and_offset(&y)?;
    let (inj_buf, inj_off) = metal_buffer_and_offset(&inj)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.hyper_combine_dsl(
            dtype,
            (&x_buf, x_off),
            (&y_buf, y_off),
            (&inj_buf, inj_off),
            (&out_buf, out_off),
            num_tokens,
            n,
            h,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("hyper_combine_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&x_buf), x_off);
    encoder.set_input_buffer(1, Some(&y_buf), y_off);
    encoder.set_input_buffer(2, Some(&inj_buf), inj_off);
    encoder.set_output_buffer(3, Some(&out_buf), out_off);

    let nt_i = num_tokens as i32;
    let n_i = n as i32;
    let h_i = h as i32;
    encoder.set_bytes(4, &nt_i);
    encoder.set_bytes(5, &n_i);
    encoder.set_bytes(6, &h_i);

    let thread_groups = MTLSize {
        width: h.div_ceil(256),
        height: n,
        depth: num_tokens,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused per-stream hyper-connection RMSNorm on Metal.
/// x: [b, s, n, h] (F16/BF16/F32), weight: [n, h] (F32) -> [b, s, n, h] in x's dtype.
#[cfg(feature = "metal")]
pub fn hyper_rms_norm_metal(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let (b, s, n, h) = x.dims4()?;
    let dtype = x.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("hyper_rms_norm_metal: unsupported dtype {dtype:?}"),
    };
    let x = x.contiguous()?;
    let weight = weight.to_dtype(DType::F32)?.contiguous()?;
    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("hyper_rms_norm_metal: expected Metal device");
    };
    let out = alloc_metal_uninit(dev, (b, s, n, h), dtype, "hyper_rms_norm")?;

    let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
    let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.hyper_rms_norm_dsl(
            dtype,
            (&x_buf, x_off),
            (&w_buf, w_off),
            (&out_buf, out_off),
            b * s,
            n,
            h,
            eps,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("hyper_rms_norm_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&x_buf), x_off);
    encoder.set_input_buffer(1, Some(&w_buf), w_off);
    encoder.set_output_buffer(2, Some(&out_buf), out_off);

    let n_i = n as i32;
    let h_i = h as i32;
    encoder.set_bytes(3, &n_i);
    encoder.set_bytes(4, &h_i);
    encoder.set_bytes(5, &eps);

    let thread_groups = MTLSize {
        width: n,
        height: b * s,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused `silu(r / n)` on Metal in f32, rounded once to r's dtype.
#[cfg(feature = "metal")]
pub fn hyper_silu_div_metal(r: &Tensor, n: usize) -> Result<Tensor> {
    let dtype = r.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("hyper_silu_div_metal: unsupported dtype {dtype:?}"),
    };
    let r = r.contiguous()?;
    let total = r.elem_count();
    let Device::Metal(dev) = r.device() else {
        hanzo_ml::bail!("hyper_silu_div_metal: expected Metal device");
    };
    let out = alloc_metal_uninit(dev, r.shape().clone(), dtype, "hyper_silu_div")?;

    let (r_buf, r_off) = metal_buffer_and_offset(&r)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;
    let inv_n = 1.0f32 / (n as f32);

    if use_zen6_dsl() {
        dev.hyper_silu_div_dsl(dtype, (&r_buf, r_off), (&out_buf, out_off), total, inv_n)?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("hyper_silu_div_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&r_buf), r_off);
    encoder.set_output_buffer(1, Some(&out_buf), out_off);

    let total_i = total as i32;
    encoder.set_bytes(2, &total_i);
    encoder.set_bytes(3, &inv_n);

    let thread_groups = MTLSize {
        width: total.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused MoE softmax + top-k + optional renormalize on Metal (E <= 512).
/// logits: [T, E] -> (indices [T, K] u32, scores [T, K] f32).
#[cfg(feature = "metal")]
pub fn moe_route_metal(logits: &Tensor, topk: usize, norm_topk: bool) -> Result<(Tensor, Tensor)> {
    let (num_tokens, num_experts) = logits.dims2()?;
    if num_experts > 512 {
        hanzo_ml::bail!("moe_route_metal: num_experts {num_experts} > 512");
    }
    let logits = logits.to_dtype(DType::F32)?.contiguous()?;
    let Device::Metal(dev) = logits.device() else {
        hanzo_ml::bail!("moe_route_metal: expected Metal device");
    };
    let indices = alloc_metal_uninit(dev, (num_tokens, topk), DType::U32, "moe_route_idx")?;
    let scores = alloc_metal_uninit(dev, (num_tokens, topk), DType::F32, "moe_route_sc")?;

    let (l_buf, l_off) = metal_buffer_and_offset(&logits)?;
    let (i_buf, i_off) = metal_buffer_and_offset(&indices)?;
    let (s_buf, s_off) = metal_buffer_and_offset(&scores)?;

    if use_zen6_dsl() {
        dev.moe_route_dsl(
            (&l_buf, l_off),
            (&i_buf, i_off),
            (&s_buf, s_off),
            num_tokens,
            num_experts,
            topk,
            norm_topk,
        )?;
        return Ok((indices, scores));
    }

    let pipeline = load_pipeline(dev.device(), "moe_route_f32")?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&l_buf), l_off);
    encoder.set_output_buffer(1, Some(&i_buf), i_off);
    encoder.set_output_buffer(2, Some(&s_buf), s_off);

    let e_i = num_experts as i32;
    let k_i = topk as i32;
    let norm_i: i32 = if norm_topk { 1 } else { 0 };
    encoder.set_bytes(3, &e_i);
    encoder.set_bytes(4, &k_i);
    encoder.set_bytes(5, &norm_i);

    let thread_groups = MTLSize {
        width: num_tokens,
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok((indices, scores))
}

/// Fused single-step GDN decode mixer on Metal (batch=1, seq=1, head_k_dim=128, head_v_dim=128).
/// Combines: gating (beta, decay) + L2-norm(q,k) + tile + in-place state recurrence + Gated RMSNorm.
/// Updates `state` IN PLACE and returns `[1, 1, num_v_heads * 128]` in `out_dtype`.
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_mixer_128_metal(
    mixed_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    z: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state: &mut Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    eps: f32,
    use_sigmoid: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    let type_suffix = match out_dtype {
        DType::F32 => "float",
        DType::BF16 => "bfloat16_t",
        DType::F16 => "half",
        _ => hanzo_ml::bail!("gdn_decode_mixer_128_metal: unsupported out_dtype {out_dtype:?}"),
    };
    let mixed_qkv = mixed_qkv.to_dtype(DType::F32)?.contiguous()?;
    let a = a.to_dtype(DType::F32)?.contiguous()?;
    let b = b.to_dtype(DType::F32)?.contiguous()?;
    let z = z.to_dtype(DType::F32)?.contiguous()?;
    let neg_exp_a = neg_exp_a.to_dtype(DType::F32)?.contiguous()?;
    let dt_bias = dt_bias.to_dtype(DType::F32)?.contiguous()?;
    let norm_w = norm_w.to_dtype(DType::F32)?.contiguous()?;

    let Device::Metal(dev) = mixed_qkv.device() else {
        hanzo_ml::bail!("gdn_decode_mixer_128_metal: expected Metal device");
    };
    let out = alloc_metal_uninit(dev, (1, 1, num_v_heads * 128), out_dtype, "gdn_mixer_128")?;

    let (qkv_buf, qkv_off) = metal_buffer_and_offset(&mixed_qkv)?;
    let (a_buf, a_off) = metal_buffer_and_offset(&a)?;
    let (b_buf, b_off) = metal_buffer_and_offset(&b)?;
    let (z_buf, z_off) = metal_buffer_and_offset(&z)?;
    let (nea_buf, nea_off) = metal_buffer_and_offset(&neg_exp_a)?;
    let (dtb_buf, dtb_off) = metal_buffer_and_offset(&dt_bias)?;
    let (nw_buf, nw_off) = metal_buffer_and_offset(&norm_w)?;
    let (st_buf, st_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.gdn_decode_mixer_128_dsl(
            out_dtype,
            (&qkv_buf, qkv_off),
            (&a_buf, a_off),
            (&b_buf, b_off),
            (&z_buf, z_off),
            (&nea_buf, nea_off),
            (&dtb_buf, dtb_off),
            (&nw_buf, nw_off),
            (&st_buf, st_off),
            (&out_buf, out_off),
            num_k_heads,
            num_v_heads,
            1,
            eps,
            use_sigmoid,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("gdn_decode_mixer_128_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&qkv_buf), qkv_off);
    encoder.set_input_buffer(1, Some(&a_buf), a_off);
    encoder.set_input_buffer(2, Some(&b_buf), b_off);
    encoder.set_input_buffer(3, Some(&z_buf), z_off);
    encoder.set_input_buffer(4, Some(&nea_buf), nea_off);
    encoder.set_input_buffer(5, Some(&dtb_buf), dtb_off);
    encoder.set_input_buffer(6, Some(&nw_buf), nw_off);
    encoder.set_output_buffer(7, Some(&st_buf), st_off);
    encoder.set_output_buffer(8, Some(&out_buf), out_off);

    let nk_i = num_k_heads as i32;
    let sig_i: i32 = if use_sigmoid { 1 } else { 0 };
    encoder.set_bytes(9, &nk_i);
    encoder.set_bytes(10, &eps);
    encoder.set_bytes(11, &sig_i);

    let thread_groups = MTLSize {
        width: num_v_heads,
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused per-head RMSNorm + partial NeoX RoPE on Metal.
/// x: [B, H, S, D], weight: [D] (f32), cos/sin: [B, S, half] -> [B, H, S, D] in x's dtype.
#[cfg(feature = "metal")]
pub fn qk_norm_partial_rope_metal(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, h, s, d) = x.dims4()?;
    let half_rot = cos.dim(2)?;
    if 2 * half_rot > 256 {
        hanzo_ml::bail!("qk_norm_partial_rope_metal: rot_dim {} > 256", 2 * half_rot);
    }
    let dtype = x.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("qk_norm_partial_rope_metal: unsupported dtype {dtype:?}"),
    };
    let x = x.contiguous()?;
    let weight = weight.to_dtype(DType::F32)?.contiguous()?;
    let cos = cos.to_dtype(DType::F32)?.contiguous()?;
    let sin = sin.to_dtype(DType::F32)?.contiguous()?;

    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("qk_norm_partial_rope_metal: expected Metal device");
    };
    let out = alloc_metal_uninit(dev, (b, h, s, d), dtype, "qk_norm_rope")?;

    let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
    let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
    let (c_buf, c_off) = metal_buffer_and_offset(&cos)?;
    let (s_buf, s_off) = metal_buffer_and_offset(&sin)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.qk_norm_partial_rope_dsl(
            dtype,
            (&x_buf, x_off),
            (&w_buf, w_off),
            (&c_buf, c_off),
            (&s_buf, s_off),
            (&out_buf, out_off),
            b,
            h,
            s,
            d,
            half_rot,
            eps,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("qk_norm_partial_rope_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&x_buf), x_off);
    encoder.set_input_buffer(1, Some(&w_buf), w_off);
    encoder.set_input_buffer(2, Some(&c_buf), c_off);
    encoder.set_input_buffer(3, Some(&s_buf), s_off);
    encoder.set_output_buffer(4, Some(&out_buf), out_off);

    let h_i = h as i32;
    let s_i = s as i32;
    let d_i = d as i32;
    let half_i = half_rot as i32;
    encoder.set_bytes(5, &h_i);
    encoder.set_bytes(6, &s_i);
    encoder.set_bytes(7, &d_i);
    encoder.set_bytes(8, &half_i);
    encoder.set_bytes(9, &eps);

    let thread_groups = MTLSize {
        width: h,
        height: s,
        depth: b,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

/// Fused `y * sigmoid(gate)` on Metal (same shape & dtype).
#[cfg(feature = "metal")]
pub fn mul_sigmoid_metal(y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let dtype = y.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!("mul_sigmoid_metal: unsupported dtype {dtype:?}"),
    };
    let y = y.contiguous()?;
    let gate = if gate.dtype() == dtype {
        gate.contiguous()?
    } else {
        gate.to_dtype(dtype)?.contiguous()?
    };
    let total = y.elem_count();
    let Device::Metal(dev) = y.device() else {
        hanzo_ml::bail!("mul_sigmoid_metal: expected Metal device");
    };
    let out = alloc_metal_uninit(dev, y.shape().clone(), dtype, "mul_sigmoid")?;

    let (y_buf, y_off) = metal_buffer_and_offset(&y)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&gate)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&out)?;

    if use_zen6_dsl() {
        dev.mul_sigmoid_dsl(
            dtype,
            (&y_buf, y_off),
            (&g_buf, g_off),
            (&out_buf, out_off),
            total,
        )?;
        return Ok(out);
    }

    let pipeline = load_pipeline(dev.device(), &format!("mul_sigmoid_{type_suffix}"))?;
    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&y_buf), y_off);
    encoder.set_input_buffer(1, Some(&g_buf), g_off);
    encoder.set_output_buffer(2, Some(&out_buf), out_off);

    let total_i = total as i32;
    encoder.set_bytes(3, &total_i);

    let thread_groups = MTLSize {
        width: total.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(out)
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::{
        chunked_gated_delta_rule_recurrence_metal, chunked_gated_delta_rule_recurrence_native_metal,
    };
    use hanzo_ml::{Device, Tensor};
    use std::time::Instant;

    struct Lcg(u64);
    impl Lcg {
        /// Uniform in [0, 1).
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u32 << 24) as f32
        }
    }

    /// The gated delta rule one position at a time, in f64: decay the state, correct the
    /// value by what the state already predicts for k, write the outer product, read with q.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
        state: &[f32],
        (bh, s, kd, vd): (usize, usize, usize, usize),
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out = vec![0f32; bh * s * vd];
        let mut st: Vec<f64> = state.iter().map(|&x| x as f64).collect();
        for h in 0..bh {
            let st_h = &mut st[h * kd * vd..(h + 1) * kd * vd];
            for t in 0..s {
                let row = h * s + t;
                let decay = (g[row] as f64).exp();
                for x in st_h.iter_mut() {
                    *x *= decay;
                }
                let kt = &k[row * kd..(row + 1) * kd];
                let qt = &q[row * kd..(row + 1) * kd];
                let mut delta = vec![0f64; vd];
                for (c, d) in delta.iter_mut().enumerate() {
                    let kv: f64 = (0..kd).map(|r| st_h[r * vd + c] * kt[r] as f64).sum();
                    *d = beta[row] as f64 * (v[row * vd + c] as f64 - kv);
                }
                for r in 0..kd {
                    for c in 0..vd {
                        st_h[r * vd + c] += kt[r] as f64 * delta[c];
                    }
                }
                for c in 0..vd {
                    let o: f64 = (0..kd).map(|r| st_h[r * vd + c] * qt[r] as f64).sum();
                    out[row * vd + c] = o as f32;
                }
            }
        }
        (out, st.iter().map(|&x| x as f32).collect())
    }

    fn inputs(rng: &mut Lcg, (bh, s, kd, vd): (usize, usize, usize, usize)) -> [Vec<f32>; 6] {
        let mut k: Vec<f32> = (0..bh * s * kd).map(|_| rng.unit() - 0.5).collect();
        for row in k.chunks_mut(kd) {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            row.iter_mut().for_each(|x| *x /= n);
        }
        let scale = 1.0 / (kd as f32).sqrt();
        let q = (0..bh * s * kd)
            .map(|_| (rng.unit() - 0.5) * scale)
            .collect();
        let v = (0..bh * s * vd).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let g = (0..bh * s).map(|_| -(0.01 + 0.5 * rng.unit())).collect();
        let beta = (0..bh * s).map(|_| 0.1 + 0.8 * rng.unit()).collect();
        let st = (0..bh * kd * vd)
            .map(|_| (rng.unit() - 0.5) * 0.1)
            .collect();
        [q, k, v, g, beta, st]
    }

    #[test]
    fn chunked_matches_sequential_reference() {
        let dev = Device::new_metal(0).unwrap();
        let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);
        // 33 and 515 end in a partial chunk; 64, 96, 2048 are exact multiples of 16.
        for s in [33usize, 64, 96, 515, 2048] {
            let dims = (6usize, s, 128usize, 128usize);
            let [q, k, v, g, beta, st] = inputs(&mut rng, dims);
            let (want_out, want_st) = reference(&q, &k, &v, &g, &beta, &st, dims);
            let (bh, s, kd, vd) = dims;
            let t =
                |x: &Vec<f32>, shape: &[usize]| Tensor::from_vec(x.clone(), shape, &dev).unwrap();
            let mut state = t(&st, &[bh, kd, vd]);
            let out = chunked_gated_delta_rule_recurrence_metal(
                &t(&q, &[bh, s, kd]),
                &t(&k, &[bh, s, kd]),
                &t(&v, &[bh, s, vd]),
                &t(&g, &[bh, s]),
                &t(&beta, &[bh, s]),
                &mut state,
            )
            .unwrap();
            let got_out: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
            let got_st: Vec<f32> = state.flatten_all().unwrap().to_vec1().unwrap();
            let err = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max)
            };
            let (eo, es) = (err(&got_out, &want_out), err(&got_st, &want_st));
            println!("seq={s:4}  max|out err|={eo:.2e}  max|state err|={es:.2e}");
            assert!(eo < 1e-3, "seq {s}: output differs by {eo}");
            assert!(es < 1e-3, "seq {s}: state differs by {es}");

            // Also verify layout-native [B, S, H, 128] (batch=2, heads=3, unscaled q).
            let (batch, nh) = (2usize, 3usize);
            let scale = 1.0f32 / (kd as f32).sqrt();
            let mut qn = vec![0f32; bh * s * kd];
            let mut kn = vec![0f32; bh * s * kd];
            let mut vn = vec![0f32; bh * s * vd];
            let mut gn = vec![0f32; bh * s];
            let mut bn = vec![0f32; bh * s];
            let mut want_nat = vec![0f32; bh * s * vd];
            for b_i in 0..batch {
                for h_i in 0..nh {
                    let bh_i = b_i * nh + h_i;
                    for t_i in 0..s {
                        let dst_gb = (b_i * s + t_i) * nh + h_i;
                        let src_gb = bh_i * s + t_i;
                        gn[dst_gb] = g[src_gb];
                        bn[dst_gb] = beta[src_gb];
                        for d_i in 0..kd {
                            qn[dst_gb * kd + d_i] = q[src_gb * kd + d_i] / scale;
                            kn[dst_gb * kd + d_i] = k[src_gb * kd + d_i];
                            vn[dst_gb * vd + d_i] = v[src_gb * vd + d_i];
                            want_nat[dst_gb * vd + d_i] = want_out[src_gb * vd + d_i];
                        }
                    }
                }
            }
            let mut st_nat = t(&st, &[bh, kd, vd]);
            let out_nat = chunked_gated_delta_rule_recurrence_native_metal(
                &t(&qn, &[batch, s, nh, kd]),
                &t(&kn, &[batch, s, nh, kd]),
                &t(&vn, &[batch, s, nh, vd]),
                &t(&gn, &[batch, s, nh]),
                &t(&bn, &[batch, s, nh]),
                &mut st_nat,
            )
            .unwrap();
            let got_nat: Vec<f32> = out_nat.flatten_all().unwrap().to_vec1().unwrap();
            let got_st_nat: Vec<f32> = st_nat.flatten_all().unwrap().to_vec1().unwrap();
            let (eon, esn) = (err(&got_nat, &want_nat), err(&got_st_nat, &want_st));
            println!("seq={s:4} (native)  max|out err|={eon:.2e}  max|state err|={esn:.2e}");
            assert!(eon < 1e-3, "seq {s} native: output differs by {eon}");
            assert!(esn < 1e-3, "seq {s} native: state differs by {esn}");
        }
    }

    /// Prefill-shaped BEFORE vs AFTER timing across Zen 7 (32 heads x 30 layers) and
    /// Bonsai 27B (48 heads x 48 layers) at seq_len = 512, 2048, 4096.
    #[test]
    #[ignore]
    fn chunked_prefill_timing() {
        let dev = Device::new_metal(0).unwrap();
        let mut rng = Lcg(7);
        for &(bh, layers, seqs) in &[
            (32usize, 30usize, [512usize, 2048, 4096].as_slice()),
            (48usize, 48usize, [515usize].as_slice()),
        ] {
            for &s in seqs {
                let dims = (bh, s, 128usize, 128usize);
                let [q, k, v, g, beta, st] = inputs(&mut rng, dims);
                let (bh, s, kd, vd) = dims;
                let t = |x: &Vec<f32>, shape: &[usize]| {
                    Tensor::from_vec(x.clone(), shape, &dev).unwrap()
                };
                let (qt, kt, vt, gt, bt) = (
                    t(&q, &[bh, s, kd]),
                    t(&k, &[bh, s, kd]),
                    t(&v, &[bh, s, vd]),
                    t(&g, &[bh, s]),
                    t(&beta, &[bh, s]),
                );
                let mut state = t(&st, &[bh, kd, vd]);
                for _ in 0..3 {
                    chunked_gated_delta_rule_recurrence_metal(&qt, &kt, &vt, &gt, &bt, &mut state)
                        .unwrap();
                }
                dev.synchronize().unwrap();
                let n = 10;
                let t0 = Instant::now();
                for _ in 0..n {
                    chunked_gated_delta_rule_recurrence_metal(&qt, &kt, &vt, &gt, &bt, &mut state)
                        .unwrap();
                }
                dev.synchronize().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
                println!(
                    "TIMING chunked GDN prefill bh={bh:2} seq={s:4}: {ms:.3} ms/layer  ({:.2} ms across {layers} layers)",
                    ms * layers as f64
                );
            }
        }
    }
}
