//! Fused zero-sync Metal QSA sparse prefill attention kernel.

#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};
#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
#[cfg(feature = "metal")]
use hanzo_ml::{DType, Device, Result, Storage, Tensor};
#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};
#[cfg(feature = "metal")]
use std::collections::HashMap;
#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

#[cfg(feature = "metal")]
static QSA_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
static QSA_PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

#[cfg(feature = "metal")]
const QSA_METAL_SOURCE: &str = include_str!("kernels/qsa.metal");

#[cfg(feature = "metal")]
#[repr(C)]
struct QsaSparsePrefillParams {
    sparse_n: u32,
    kv_stride: u32,
    blocks: u32,
    ratio: u32,
    pos_start: u32,
    fold: u32,
    scale: f32,
}

#[cfg(feature = "metal")]
#[repr(C)]
struct QsaSparsePrefillPagedParams {
    sparse_n: u32,
    kv_heads: u32,
    blocks: u32,
    ratio: u32,
    pos_start: u32,
    fold: u32,
    block_size: u32,
    k_layout: u32,
    v_layout: u32,
    x_vec: u32,
    scale: f32,
}

#[cfg(feature = "metal")]
fn load_qsa_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = QSA_LIBRARY.get() {
        return Ok(lib.clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(QSA_METAL_SOURCE, Some(&compile_options))
        .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to compile QSA Metal kernels: {e}")))?;
    Ok(QSA_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let lock = QSA_PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let map = lock
            .read()
            .map_err(|e| hanzo_ml::Error::Msg(format!("QSA Metal pipeline read lock: {e}")))?;
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
    }
    let lib = load_qsa_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!("Failed to load QSA Metal function '{name}': {e}"))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to create QSA Metal pipeline '{name}': {e}"))
        })?;
    let mut map = lock
        .write()
        .map_err(|e| hanzo_ml::Error::Msg(format!("QSA Metal pipeline write lock: {e}")))?;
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

/// Fused zero-sync Metal QSA sparse prefill attention over eager KV cache.
///
/// - `q`: `[heads, sparse_n, 256]` (BF16 or F16, contiguous)
/// - `k_cache`, `v_cache`: `[1, kv_heads, kv_stride, 256]` (same dtype as `q`, contiguous)
/// - `top_groups`: `[sparse_n, blocks]` (U32, ascending valid group ids, padded with `u32::MAX`)
/// - Returns `[heads, sparse_n, 256]` in `q`'s dtype, or `Ok(None)` if shape/dtype unsupported.
#[cfg(feature = "metal")]
pub fn try_qsa_sparse_prefill_eager_metal(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: &Tensor,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    let Device::Metal(dev) = q.device() else {
        return Ok(None);
    };
    let dtype = q.dtype();
    if k_cache.dtype() != dtype || v_cache.dtype() != dtype || top_groups.dtype() != DType::U32 {
        return Ok(None);
    }
    let kernel_name = match dtype {
        DType::BF16 => "qsa_sparse_prefill_bf16_hd256",
        DType::F16 => "qsa_sparse_prefill_f16_hd256",
        _ => return Ok(None),
    };
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let (kb, kv_heads, kv_stride, k_hd) = k_cache.dims4()?;
    let (vb, v_heads, v_stride, v_hd) = v_cache.dims4()?;
    let (tg_rows, blocks) = top_groups.dims2()?;
    if head_dim != 256
        || k_hd != 256
        || v_hd != 256
        || kb != 1
        || vb != 1
        || kv_heads != v_heads
        || kv_stride != v_stride
        || tg_rows != sparse_n
        || sparse_n == 0
        || ratio == 0
        || ratio > 8
        || heads % kv_heads != 0
    {
        return Ok(None);
    }
    let fold = heads / kv_heads;
    if fold == 0 || fold > 16 {
        return Ok(None);
    }

    let q = q.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let v_cache = v_cache.contiguous()?;
    let top_groups = top_groups.contiguous()?;

    let pipeline = load_pipeline(dev.device(), kernel_name)?;
    let elems = heads * sparse_n * head_dim;
    let out_buf = dev.new_buffer(elems, dtype, "qsa_sparse_prefill_out")?;
    let out_storage = hanzo_ml::MetalStorage::new(out_buf, dev.clone(), elems, dtype);
    let output = Tensor::from_storage(
        Storage::Metal(out_storage),
        (heads, sparse_n, head_dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    );

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k_cache)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v_cache)?;
    let (tg_buf, tg_off) = metal_buffer_and_offset(&top_groups)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let params = QsaSparsePrefillParams {
        sparse_n: sparse_n as u32,
        kv_stride: kv_stride as u32,
        blocks: blocks as u32,
        ratio: ratio as u32,
        pos_start: pos_start as u32,
        fold: fold as u32,
        scale: 1.0f32 / (head_dim as f32).sqrt(),
    };

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&tg_buf), tg_off);
    encoder.set_output_buffer(4, Some(&out_buf), out_off);
    encoder.set_bytes(5, &params);

    let thread_groups = MTLSize {
        width: sparse_n,
        height: kv_heads,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 32,
        height: fold,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    Ok(Some(output))
}

/// Fused zero-sync Metal QSA sparse prefill attention directly over a paged KV cache
/// (`Layout::Key`/`Layout::Value` or `Layout::Hnd`), supporting native BF16/F16 as well
/// as fused `F8E4M3` dequantization + scale.
///
/// - `q`: `[heads, sparse_n, 256]` (BF16 or F16)
/// - `k_cache`, `v_cache`: paged KV tensors (same dtype as `q`, or both `F8E4M3`)
/// - `top_groups`: `[sparse_n, blocks]` (U32, ascending valid group ids, padded with `u32::MAX`)
/// - `block_table`: `[num_logical_blocks]` (U32, on Metal)
/// - `k_layout`: `0` = Standard `Key [B,H,256/x,S,x]`, `2` = FlashInfer `Hnd [B,H,S,256]`
/// - `v_layout`: `1` = Standard `Value [B,H,256,S]`, `2` = FlashInfer `Hnd [B,H,S,256]`
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub fn try_qsa_sparse_prefill_paged_metal(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    top_groups: &Tensor,
    block_table: &Tensor,
    k_layout: u32,
    v_layout: u32,
    kv_heads: usize,
    block_size: usize,
    x_vec: usize,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    let Device::Metal(dev) = q.device() else {
        return Ok(None);
    };
    let dtype = q.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16)
        || k_cache.dtype() != v_cache.dtype()
        || top_groups.dtype() != DType::U32
        || block_table.dtype() != DType::U32
    {
        return Ok(None);
    }
    let is_fp8 = k_cache.dtype() == DType::F8E4M3;
    if !is_fp8 && k_cache.dtype() != dtype {
        return Ok(None);
    }
    let kernel_name = match (dtype, is_fp8) {
        (DType::BF16, false) => "qsa_sparse_prefill_paged_bf16_hd256",
        (DType::F16, false) => "qsa_sparse_prefill_paged_f16_hd256",
        (DType::BF16, true) => "qsa_sparse_prefill_paged_fp8_bf16_hd256",
        (DType::F16, true) => "qsa_sparse_prefill_paged_fp8_f16_hd256",
        _ => return Ok(None),
    };
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let (tg_rows, blocks) = top_groups.dims2()?;
    if head_dim != 256
        || tg_rows != sparse_n
        || sparse_n == 0
        || kv_heads == 0
        || block_size == 0
        || ratio == 0
        || ratio > 8
        || heads % kv_heads != 0
        || (k_layout == 0 && (x_vec == 0 || head_dim % x_vec != 0))
        || (k_layout != 0 && k_layout != 2)
        || (v_layout != 1 && v_layout != 2)
    {
        return Ok(None);
    }
    let fold = heads / kv_heads;
    if fold == 0 || fold > 16 {
        return Ok(None);
    }

    let q = q.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let v_cache = v_cache.contiguous()?;
    let top_groups = top_groups.contiguous()?;
    let block_table = block_table.contiguous()?;

    let pipeline = load_pipeline(dev.device(), kernel_name)?;
    let elems = heads * sparse_n * head_dim;
    let out_buf = dev.new_buffer(elems, dtype, "qsa_sparse_prefill_paged_out")?;
    let out_storage = hanzo_ml::MetalStorage::new(out_buf, dev.clone(), elems, dtype);
    let output = Tensor::from_storage(
        Storage::Metal(out_storage),
        (heads, sparse_n, head_dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    );

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k_cache)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v_cache)?;
    let (tg_buf, tg_off) = metal_buffer_and_offset(&top_groups)?;
    let (bt_buf, bt_off) = metal_buffer_and_offset(&block_table)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let params = QsaSparsePrefillPagedParams {
        sparse_n: sparse_n as u32,
        kv_heads: kv_heads as u32,
        blocks: blocks as u32,
        ratio: ratio as u32,
        pos_start: pos_start as u32,
        fold: fold as u32,
        block_size: block_size as u32,
        k_layout,
        v_layout,
        x_vec: x_vec.max(1) as u32,
        scale: 1.0f32 / (head_dim as f32).sqrt(),
    };

    let thread_groups = MTLSize {
        width: sparse_n,
        height: kv_heads,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 32,
        height: fold,
        depth: 1,
    };

    if is_fp8 {
        let resolve_scale = |sc: Option<&Tensor>| -> Result<Tensor> {
            match sc {
                Some(t) => {
                    let t = if t.device().same_device(q.device()) {
                        t.clone()
                    } else {
                        t.to_device(q.device())?
                    };
                    t.to_dtype(DType::F32)?.contiguous()
                }
                None => Tensor::ones((1,), DType::F32, q.device()),
            }
        };
        let ks_t = resolve_scale(k_scale)?;
        let vs_t = resolve_scale(v_scale)?;
        let (ks_buf, ks_off) = metal_buffer_and_offset(&ks_t)?;
        let (vs_buf, vs_off) = metal_buffer_and_offset(&vs_t)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&v_buf), v_off);
        encoder.set_input_buffer(3, Some(&ks_buf), ks_off);
        encoder.set_input_buffer(4, Some(&vs_buf), vs_off);
        encoder.set_input_buffer(5, Some(&tg_buf), tg_off);
        encoder.set_input_buffer(6, Some(&bt_buf), bt_off);
        encoder.set_output_buffer(7, Some(&out_buf), out_off);
        encoder.set_bytes(8, &params);
        encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    } else {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&v_buf), v_off);
        encoder.set_input_buffer(3, Some(&tg_buf), tg_off);
        encoder.set_input_buffer(4, Some(&bt_buf), bt_off);
        encoder.set_output_buffer(5, Some(&out_buf), out_off);
        encoder.set_bytes(6, &params);
        encoder.dispatch_thread_groups(thread_groups, threads_per_group);
    }

    Ok(Some(output))
}
