#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::too_many_arguments)]

#[cfg(feature = "cuda")]
use hanzo_ml::DType;
use hanzo_ml::{Result, Tensor};

/// Paged KV cache layout discriminator passed to `qsa_sparse_prefill_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaCudaPagedLayout {
    /// Standard paged KV: K `[B, kv_heads, HD/x, S, x]`, V `[B, kv_heads, HD, S]` (BF16/F16).
    Standard { x_vec: usize },
    /// Standard paged FP8 KV: K/V in `F8E4M3` with optional scalar/per-head F32 dequant scales.
    StandardFp8 { x_vec: usize },
    /// FlashInfer HND paged KV: K/V `[B, kv_heads, S, HD]` (BF16/F16).
    Hnd,
}

#[cfg(feature = "cuda")]
const QSA_LAYOUT_EAGER: i32 = 0;
#[cfg(feature = "cuda")]
const QSA_LAYOUT_PAGED_STD: i32 = 1;
#[cfg(feature = "cuda")]
const QSA_LAYOUT_PAGED_STD_FP8: i32 = 2;
#[cfg(feature = "cuda")]
const QSA_LAYOUT_PAGED_HND: i32 = 3;

/// Returns `true` unless `HANZO_QSA_CUDA_PREFILL=0` explicitly disables the fused CUDA kernel.
pub fn qsa_cuda_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_QSA_CUDA_PREFILL")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Fused zero-sync CUDA QSA sparse prefill/verify attention over an eager KV cache.
///
/// - `q`: `[heads, sparse_n, head_dim]` (BF16 or F16)
/// - `k_cache`, `v_cache`: `[1, kv_heads, kv_stride, head_dim]` (same dtype as `q`)
/// - `top_groups`: `[sparse_n, blocks]` (U32, ascending valid group ids, padded with `u32::MAX`)
#[cfg(feature = "cuda")]
pub fn try_qsa_sparse_prefill_eager_cuda(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: &Tensor,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    if !qsa_cuda_prefill_enabled() || !q.device().is_cuda() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16)
        || k_cache.dtype() != dtype
        || v_cache.dtype() != dtype
        || top_groups.dtype() != DType::U32
    {
        return Ok(None);
    }
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let (kb, kv_heads, kv_stride, k_hd) = k_cache.dims4()?;
    let (vb, v_heads, v_stride, v_hd) = v_cache.dims4()?;
    let (tg_rows, blocks) = top_groups.dims2()?;
    if !matches!(head_dim, 64 | 128 | 256)
        || k_hd != head_dim
        || v_hd != head_dim
        || kb != 1
        || vb != 1
        || kv_heads == 0
        || kv_heads != v_heads
        || kv_stride != v_stride
        || tg_rows != sparse_n
        || sparse_n == 0
        || ratio == 0
        || ratio > 16
        || !heads.is_multiple_of(kv_heads)
    {
        return Ok(None);
    }
    let fold = heads / kv_heads;
    if fold == 0 || fold > 16 {
        return Ok(None);
    }

    launch_qsa_cuda(
        q,
        k_cache,
        v_cache,
        top_groups,
        None,
        None,
        None,
        QSA_LAYOUT_EAGER,
        heads,
        kv_heads,
        head_dim,
        sparse_n,
        kv_stride,
        1,
        1,
        blocks,
        ratio,
        pos_start,
        fold,
    )
}

/// Fused zero-sync CUDA QSA sparse prefill/verify attention over a paged KV cache
/// (Standard BF16/F16, Standard `F8E4M3` with optional scales, or FlashInfer HND BF16/F16).
///
/// - `q`: `[heads, sparse_n, head_dim]` (BF16 or F16)
/// - `k_cache`, `v_cache`: paged KV tensors matching `layout`
/// - `top_groups`: `[sparse_n, blocks]` (U32, ascending valid group ids, padded with `u32::MAX`)
/// - `block_table`: `[num_logical_blocks]` (U32, CUDA-resident)
#[cfg(feature = "cuda")]
pub fn try_qsa_sparse_prefill_paged_cuda(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: &Tensor,
    block_table: &Tensor,
    layout: QsaCudaPagedLayout,
    block_size: usize,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    if !qsa_cuda_prefill_enabled() || !q.device().is_cuda() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16)
        || top_groups.dtype() != DType::U32
        || block_table.dtype() != DType::U32
        || block_table.rank() != 1
        || block_size == 0
    {
        return Ok(None);
    }
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let (tg_rows, blocks) = top_groups.dims2()?;
    if !matches!(head_dim, 64 | 128 | 256)
        || tg_rows != sparse_n
        || sparse_n == 0
        || ratio == 0
        || ratio > 16
    {
        return Ok(None);
    }

    let (cache_layout, kv_heads, x_vec) = match layout {
        QsaCudaPagedLayout::Standard { x_vec } => {
            if k_cache.dtype() != dtype || v_cache.dtype() != dtype {
                return Ok(None);
            }
            let (_, kh, chunks, ks, kx) = k_cache.dims5()?;
            let (_, vh, vhd, vs) = v_cache.dims4()?;
            if kh == 0
                || kh != vh
                || kx != x_vec
                || x_vec == 0
                || chunks * x_vec != head_dim
                || vhd != head_dim
                || ks != block_size
                || vs != block_size
            {
                return Ok(None);
            }
            (QSA_LAYOUT_PAGED_STD, kh, x_vec)
        }
        QsaCudaPagedLayout::StandardFp8 { x_vec } => {
            if k_cache.dtype() != DType::F8E4M3 || v_cache.dtype() != DType::F8E4M3 {
                return Ok(None);
            }
            let (_, kh, chunks, ks, kx) = k_cache.dims5()?;
            let (_, vh, vhd, vs) = v_cache.dims4()?;
            if kh == 0
                || kh != vh
                || kx != x_vec
                || x_vec == 0
                || chunks * x_vec != head_dim
                || vhd != head_dim
                || ks != block_size
                || vs != block_size
            {
                return Ok(None);
            }
            (QSA_LAYOUT_PAGED_STD_FP8, kh, x_vec)
        }
        QsaCudaPagedLayout::Hnd => {
            if k_cache.dtype() != dtype || v_cache.dtype() != dtype {
                return Ok(None);
            }
            let (_, kh, ks, khd) = k_cache.dims4()?;
            let (_, vh, vs, vhd) = v_cache.dims4()?;
            if kh == 0
                || kh != vh
                || khd != head_dim
                || vhd != head_dim
                || ks != block_size
                || vs != block_size
            {
                return Ok(None);
            }
            (QSA_LAYOUT_PAGED_HND, kh, 1)
        }
    };

    if !heads.is_multiple_of(kv_heads) {
        return Ok(None);
    }
    let fold = heads / kv_heads;
    if fold == 0 || fold > 16 {
        return Ok(None);
    }

    // Prepare optional FP8 dequantization scales as contiguous CUDA F32 tensors.
    let prep_scale = |sc_opt: Option<&Tensor>| -> Result<Option<Tensor>> {
        if cache_layout != QSA_LAYOUT_PAGED_STD_FP8 {
            return Ok(None);
        }
        let Some(sc) = sc_opt else {
            return Ok(None);
        };
        let elems = sc.elem_count();
        if elems != 1 && elems != kv_heads {
            return Ok(None);
        }
        let sc = if sc.device().same_device(q.device()) {
            sc.clone()
        } else {
            sc.to_device(q.device())?
        };
        let sc = if sc.dtype() == DType::F32 {
            sc
        } else {
            sc.to_dtype(DType::F32)?
        };
        Ok(Some(sc.contiguous()?))
    };

    if cache_layout == QSA_LAYOUT_PAGED_STD_FP8 {
        if let Some(sc) = k_scale {
            if sc.elem_count() != 1 && sc.elem_count() != kv_heads {
                return Ok(None);
            }
        }
        if let Some(sc) = v_scale {
            if sc.elem_count() != 1 && sc.elem_count() != kv_heads {
                return Ok(None);
            }
        }
    }
    let k_scale_f32 = prep_scale(k_scale)?;
    let v_scale_f32 = prep_scale(v_scale)?;

    let bt_dev = if block_table.device().same_device(q.device()) {
        block_table.contiguous()?
    } else {
        block_table.to_device(q.device())?.contiguous()?
    };

    launch_qsa_cuda(
        q,
        k_cache,
        v_cache,
        top_groups,
        Some(&bt_dev),
        k_scale_f32.as_ref(),
        v_scale_f32.as_ref(),
        cache_layout,
        heads,
        kv_heads,
        head_dim,
        sparse_n,
        0,
        block_size,
        x_vec,
        blocks,
        ratio,
        pos_start,
        fold,
    )
}

#[cfg(feature = "cuda")]
fn launch_qsa_cuda(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: &Tensor,
    block_table: Option<&Tensor>,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    cache_layout: i32,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sparse_n: usize,
    kv_stride: usize,
    block_size: usize,
    x_vec: usize,
    blocks: usize,
    ratio: usize,
    pos_start: usize,
    fold: usize,
) -> Result<Option<Tensor>> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let q = q.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let v_cache = v_cache.contiguous()?;
    let top_groups = top_groups.contiguous()?;

    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // Use split-KV when `sparse_n * kv_heads` is small (e.g. DFlash 2 S=8/16 verify) so
    // all GPU SMs remain occupied. For full prefill (`sparse_n * kv_heads >= 96`), a single
    // launch already saturates the GPU with zero extra scratch allocation.
    let num_splits: usize = if sparse_n * kv_heads < 96 && blocks >= 64 {
        (96usize / (sparse_n * kv_heads)).clamp(2, 8)
    } else {
        1
    };

    let (tg_s, tg_l) = top_groups.storage_and_layout();
    let tg_slice = match &*tg_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA top_groups"),
    };
    let tg_ptr = tg_slice
        .slice(tg_l.start_offset()..)
        .device_ptr(tg_slice.stream())
        .0 as *const u32;

    let bt_ptr: *const u32 = if let Some(bt) = block_table {
        let (bt_s, bt_l) = bt.storage_and_layout();
        let bt_slice = match &*bt_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA block_table"),
        };
        let ptr = bt_slice
            .slice(bt_l.start_offset()..)
            .device_ptr(bt_slice.stream())
            .0 as *const u32;
        ptr
    } else {
        core::ptr::null()
    };

    let (ks_ptr, ks_len): (*const f32, u32) = if let Some(ks) = k_scale {
        let (s, l) = ks.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA k_scale"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        (ptr, ks.elem_count() as u32)
    } else {
        (core::ptr::null(), 0u32)
    };

    let (vs_ptr, vs_len): (*const f32, u32) = if let Some(vs) = v_scale {
        let (s, l) = vs.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA v_scale"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        (ptr, vs.elem_count() as u32)
    } else {
        (core::ptr::null(), 0u32)
    };

    let raw_kv_ptr = |t: &Tensor| -> Result<*const c_void> {
        let (s, l) = t.storage_and_layout();
        let hanzo_ml::Storage::Cuda(c) = &*s else {
            hanzo_ml::bail!("qsa_sparse_prefill expects CUDA KV cache");
        };
        let off = l.start_offset();
        let ptr = match t.dtype() {
            DType::BF16 => {
                let sl = c.as_cuda_slice::<half::bf16>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            DType::F16 => {
                let sl = c.as_cuda_slice::<half::f16>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            DType::F8E4M3 => {
                let sl = c.as_cuda_slice::<float8::F8E4M3>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            dt => hanzo_ml::bail!("qsa_sparse_prefill unsupported KV dtype {dt:?}"),
        };
        Ok(ptr)
    };
    let k_ptr = raw_kv_ptr(&k_cache)?;
    let v_ptr = raw_kv_ptr(&v_cache)?;

    // Optional split-KV scratch allocations (only when num_splits > 1).
    let partial_o_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(heads * sparse_n * num_splits * head_dim) }?)
    } else {
        None
    };
    let partial_m_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(heads * sparse_n * num_splits) }?)
    } else {
        None
    };
    let partial_l_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(heads * sparse_n * num_splits) }?)
    } else {
        None
    };

    let po_ptr = partial_o_buf.as_ref().map_or(core::ptr::null_mut(), |b| {
        b.device_ptr(b.stream()).0 as *mut f32
    });
    let pm_ptr = partial_m_buf.as_ref().map_or(core::ptr::null_mut(), |b| {
        b.device_ptr(b.stream()).0 as *mut f32
    });
    let pl_ptr = partial_l_buf.as_ref().map_or(core::ptr::null_mut(), |b| {
        b.device_ptr(b.stream()).0 as *mut f32
    });

    let out_elems = heads * sparse_n * head_dim;

    match q.dtype() {
        DType::BF16 => {
            let (qs, ql) = q.storage_and_layout();
            let q_slice = match &*qs {
                hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<half::bf16>()?,
                _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA q"),
            };
            let q_ptr = q_slice
                .slice(ql.start_offset()..)
                .device_ptr(q_slice.stream())
                .0 as *const c_void;
            let out_buf = unsafe { dev.alloc::<half::bf16>(out_elems) }?;
            let out_ptr = out_buf.device_ptr(out_buf.stream()).0 as *mut c_void;
            unsafe {
                super::ffi::qsa_sparse_prefill_bf16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    po_ptr,
                    pm_ptr,
                    pl_ptr,
                    cache_layout,
                    head_dim as u32,
                    sparse_n as u32,
                    kv_heads as u32,
                    kv_stride as u32,
                    block_size as u32,
                    x_vec as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    num_splits as u32,
                    ks_len,
                    vs_len,
                    scale,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Some(Tensor::from_storage(
                hanzo_ml::Storage::Cuda(storage),
                (heads, sparse_n, head_dim),
                hanzo_ml::op::BackpropOp::none(),
                false,
            )))
        }
        DType::F16 => {
            let (qs, ql) = q.storage_and_layout();
            let q_slice = match &*qs {
                hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<half::f16>()?,
                _ => hanzo_ml::bail!("qsa_sparse_prefill expects CUDA q"),
            };
            let q_ptr = q_slice
                .slice(ql.start_offset()..)
                .device_ptr(q_slice.stream())
                .0 as *const c_void;
            let out_buf = unsafe { dev.alloc::<half::f16>(out_elems) }?;
            let out_ptr = out_buf.device_ptr(out_buf.stream()).0 as *mut c_void;
            unsafe {
                super::ffi::qsa_sparse_prefill_f16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    po_ptr,
                    pm_ptr,
                    pl_ptr,
                    cache_layout,
                    head_dim as u32,
                    sparse_n as u32,
                    kv_heads as u32,
                    kv_stride as u32,
                    block_size as u32,
                    x_vec as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    num_splits as u32,
                    ks_len,
                    vs_len,
                    scale,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Some(Tensor::from_storage(
                hanzo_ml::Storage::Cuda(storage),
                (heads, sparse_n, head_dim),
                hanzo_ml::op::BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Single-launch batched gather of prior raw index keys `[B, num_prior, dim]` from a 1-head
/// paged index V cache (`is_hnd = false`: Standard Value `[blocks, 1, dim, block_size]`,
/// `is_hnd = true`: FlashInfer HND `[blocks, 1, block_size, dim]`), zeroing rows where
/// `close_mask[b] == 0.0`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn qsa_gather_batched_index_values_cuda(
    v_cache: &Tensor,
    v_scale: Option<&Tensor>,
    block_tables: &Tensor,
    prior_tokens: &Tensor,
    close_mask: &Tensor,
    dim: usize,
    block_size: usize,
    table_stride: usize,
    is_hnd: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (batch_size, num_prior) = prior_tokens.dims2()?;
    let cache_dtype = match v_cache.dtype() {
        DType::F16 => 0i32,
        DType::BF16 => 1i32,
        DType::F32 => 2i32,
        DType::F8E4M3 => 3i32,
        other => hanzo_ml::bail!("qsa_gather_batched_index_values: unsupported cache dtype {other:?}"),
    };
    let out_dtype_code = match out_dtype {
        DType::F16 => 0i32,
        DType::BF16 => 1i32,
        DType::F32 => 2i32,
        other => hanzo_ml::bail!("qsa_gather_batched_index_values: unsupported out dtype {other:?}"),
    };
    let bt = block_tables.contiguous()?;
    let pt = prior_tokens.contiguous()?;
    let cm = if close_mask.dtype() == DType::F32 {
        close_mask.contiguous()?
    } else {
        close_mask.to_dtype(DType::F32)?.contiguous()?
    };
    let scale_f32 = match (cache_dtype == 3, v_scale) {
        (true, Some(sc)) => {
            let sc = if sc.device().same_device(v_cache.device()) {
                sc.clone()
            } else {
                sc.to_device(v_cache.device())?
            };
            Some(sc.to_dtype(DType::F32)?.contiguous()?)
        }
        _ => None,
    };

    let dev = v_cache.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let v_ptr = {
        let (s, l) = v_cache.storage_and_layout();
        let hanzo_ml::Storage::Cuda(c) = &*s else {
            hanzo_ml::bail!("qsa_gather_batched_index_values expects CUDA v_cache");
        };
        let off = l.start_offset();
        match v_cache.dtype() {
            DType::F16 => {
                let sl = c.as_cuda_slice::<half::f16>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            DType::BF16 => {
                let sl = c.as_cuda_slice::<half::bf16>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            DType::F32 => {
                let sl = c.as_cuda_slice::<f32>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            DType::F8E4M3 => {
                let sl = c.as_cuda_slice::<float8::F8E4M3>()?;
                sl.slice(off..).device_ptr(sl.stream()).0 as *const c_void
            }
            _ => unreachable!(),
        }
    };
    let vs_ptr = if let Some(ref sc) = scale_f32 {
        let (s, l) = sc.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("v_scale must be CUDA f32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        ptr
    } else {
        std::ptr::null()
    };
    let bt_ptr = {
        let (s, l) = bt.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("block_tables must be CUDA u32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };
    let pt_ptr = {
        let (s, l) = pt.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("prior_tokens must be CUDA u32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };
    let cm_ptr = {
        let (s, l) = cm.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("close_mask must be CUDA f32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        ptr
    };

    let out_elems = batch_size * num_prior * dim;
    let cache_layout = i32::from(is_hnd);

    macro_rules! launch_out {
        ($ty:ty) => {{
            let out_buf = unsafe { dev.alloc::<$ty>(out_elems) }?;
            unsafe {
                super::ffi::qsa_gather_batched_index_values(
                    v_ptr,
                    vs_ptr,
                    bt_ptr,
                    pt_ptr,
                    cm_ptr,
                    out_buf.device_ptr(out_buf.stream()).0 as *mut c_void,
                    batch_size as u32,
                    num_prior as u32,
                    dim as u32,
                    block_size as u32,
                    table_stride as u32,
                    cache_layout,
                    cache_dtype,
                    out_dtype_code,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Tensor::from_storage(
                hanzo_ml::Storage::Cuda(storage),
                (batch_size, num_prior, dim),
                hanzo_ml::op::BackpropOp::none(),
                false,
            ))
        }};
    }

    match out_dtype {
        DType::F16 => launch_out!(half::f16),
        DType::BF16 => launch_out!(half::bf16),
        DType::F32 => launch_out!(f32),
        _ => unreachable!(),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused, clippy::too_many_arguments)]
pub fn qsa_gather_batched_index_values_cuda(
    _v_cache: &Tensor,
    _v_scale: Option<&Tensor>,
    _block_tables: &Tensor,
    _prior_tokens: &Tensor,
    _close_mask: &Tensor,
    _dim: usize,
    _block_size: usize,
    _table_stride: usize,
    _is_hnd: bool,
    _out_dtype: hanzo_ml::DType,
) -> Result<Tensor> {
    hanzo_ml::bail!("qsa_gather_batched_index_values_cuda requires the cuda feature")
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::qsa_gather_batched_index_values_cuda;
    use hanzo_ml::{DType, Device, Tensor};

    #[test]
    fn qsa_gather_batched_index_values_matches_reference() -> hanzo_ml::Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (num_blocks, dim, block_size, batch, num_prior, table_stride) = (12, 64, 16, 4, 3, 4);
        let bt: Vec<u32> = vec![
            1, 4, 0, 0, // seq 0
            7, 2, 9, 0, // seq 1
            3, 5, 0, 0, // seq 2
            11, 6, 8, 10, // seq 3
        ];
        let pt: Vec<u32> = vec![
            0, 0, 0, // seq 0 (inactive)
            16, 17, 18, // seq 1 (block 2, offs 0,1,2)
            0, 0, 0, // seq 2 (inactive)
            44, 45, 46, // seq 3 (block 8, offs 12,13,14)
        ];
        let cm: Vec<f32> = vec![0.0, 1.0, 0.0, 1.0];
        let bt_t = Tensor::from_vec(bt.clone(), (batch * table_stride,), &dev)?;
        let pt_t = Tensor::from_vec(pt.clone(), (batch, num_prior), &dev)?;
        let cm_t = Tensor::from_vec(cm.clone(), (batch,), &dev)?;

        // 1. Standard Value layout [num_blocks, 1, dim, block_size] in BF16.
        let std_vals: Vec<f32> = (0..num_blocks * dim * block_size)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.05)
            .collect();
        let v_std = Tensor::from_vec(std_vals.clone(), (num_blocks, 1, dim, block_size), &dev)?
            .to_dtype(DType::BF16)?;
        let got_std = qsa_gather_batched_index_values_cuda(
            &v_std,
            None,
            &bt_t,
            &pt_t,
            &cm_t,
            dim,
            block_size,
            table_stride,
            false,
            DType::BF16,
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let std_bf16: Vec<f32> = std_vals
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        for b in 0..batch {
            for p in 0..num_prior {
                for d in 0..dim {
                    let want = if cm[b] == 0.0 {
                        0.0
                    } else {
                        let tok = pt[b * num_prior + p] as usize;
                        let blk = bt[b * table_stride + tok / block_size] as usize;
                        let off = tok % block_size;
                        std_bf16[(blk * dim + d) * block_size + off]
                    };
                    let got = got_std[(b * num_prior + p) * dim + d];
                    assert!((got - want).abs() < 1e-4, "std b={b} p={p} d={d}: got={got} want={want}");
                }
            }
        }

        // 2. FlashInfer HND layout [num_blocks, 1, block_size, dim] in BF16.
        let hnd_vals: Vec<f32> = (0..num_blocks * block_size * dim)
            .map(|i| ((i % 83) as f32 - 41.0) * 0.05)
            .collect();
        let v_hnd = Tensor::from_vec(hnd_vals.clone(), (num_blocks, 1, block_size, dim), &dev)?
            .to_dtype(DType::BF16)?;
        let got_hnd = qsa_gather_batched_index_values_cuda(
            &v_hnd,
            None,
            &bt_t,
            &pt_t,
            &cm_t,
            dim,
            block_size,
            table_stride,
            true,
            DType::BF16,
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let hnd_bf16: Vec<f32> = hnd_vals
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        for b in 0..batch {
            for p in 0..num_prior {
                for d in 0..dim {
                    let want = if cm[b] == 0.0 {
                        0.0
                    } else {
                        let tok = pt[b * num_prior + p] as usize;
                        let blk = bt[b * table_stride + tok / block_size] as usize;
                        let off = tok % block_size;
                        hnd_bf16[(blk * block_size + off) * dim + d]
                    };
                    let got = got_hnd[(b * num_prior + p) * dim + d];
                    assert!((got - want).abs() < 1e-4, "hnd b={b} p={p} d={d}: got={got} want={want}");
                }
            }
        }
        Ok(())
    }
}
