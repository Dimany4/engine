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

#[cfg(all(test, feature = "cuda"))]
std::thread_local! {
    static FORCE_DISABLE_BATCHED_DECODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Returns `true` unless `HANZO_QSA_CUDA_BATCHED_DECODE=0` disables the batched paged QSA sparse
/// decode CUDA kernel in eager `B > 1` forwards.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn qsa_cuda_batched_decode_enabled() -> bool {
    #[cfg(all(test, feature = "cuda"))]
    if FORCE_DISABLE_BATCHED_DECODE.with(std::cell::Cell::get) {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_QSA_CUDA_BATCHED_DECODE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Test-only scoped guard forcing eager `B > 1` QSA sparse decode onto the legacy serial per-seq
/// reference loop so parity and speedup tests can compare serial vs batched on identical state.
#[cfg(all(test, feature = "cuda"))]
pub fn with_qsa_cuda_batched_decode_disabled<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_DISABLE_BATCHED_DECODE.with(|c| c.set(self.0));
        }
    }
    let prev = FORCE_DISABLE_BATCHED_DECODE.with(|c| {
        let p = c.get();
        c.set(true);
        p
    });
    let _guard = Reset(prev);
    f()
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
        other => {
            hanzo_ml::bail!("qsa_gather_batched_index_values: unsupported cache dtype {other:?}")
        }
    };
    let out_dtype_code = match out_dtype {
        DType::F16 => 0i32,
        DType::BF16 => 1i32,
        DType::F32 => 2i32,
        other => {
            hanzo_ml::bail!("qsa_gather_batched_index_values: unsupported out dtype {other:?}")
        }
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

/// Fused single-launch batched paged QSA index scoring:
/// `scores[b, j] = (sum_h ReLU(dot(iq[b, h], kc[b, j]))) / sqrt(idx_dim)`
/// reading compressed keys directly from the 1-head paged index K cache without an intermediate
/// `kc` gather buffer.
///
/// - `iq`: `[B, idx_heads, idx_dim]` (`F16` / `BF16` / `F32`, CUDA)
/// - `k_cache`: paged 1-head index K cache (`Standard Key` or `Hnd`, `F16`/`BF16`/`F32`/`F8E4M3`)
/// - `block_tables`: `[B * table_stride]` (`U32`, CUDA)
/// - `ctx_lens`: `[B]` (`U32`, CUDA, `offset[b] + 1`)
/// - Returns `[B, cap_groups]` (`F32`, CUDA).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn qsa_batched_paged_index_score_cuda(
    iq: &Tensor,
    k_cache: &Tensor,
    k_scale: Option<&Tensor>,
    block_tables: &Tensor,
    ctx_lens: &Tensor,
    cap_groups: usize,
    ratio: usize,
    blocks: usize,
    block_size: usize,
    table_stride: usize,
    x_vec: usize,
    is_hnd: bool,
) -> Result<Tensor> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (batch_size, idx_heads, idx_dim) = iq.dims3()?;
    if batch_size == 0 || cap_groups == 0 || idx_heads == 0 || idx_dim == 0 {
        hanzo_ml::bail!(
            "qsa_batched_paged_index_score: empty dims batch={batch_size} cap={cap_groups} h={idx_heads} d={idx_dim}"
        );
    }
    let q_dtype = match iq.dtype() {
        DType::F16 => 0i32,
        DType::BF16 => 1i32,
        DType::F32 => 2i32,
        other => hanzo_ml::bail!("qsa_batched_paged_index_score: unsupported iq dtype {other:?}"),
    };
    let cache_dtype = match k_cache.dtype() {
        DType::F16 => 0i32,
        DType::BF16 => 1i32,
        DType::F32 => 2i32,
        DType::F8E4M3 => 3i32,
        other => {
            hanzo_ml::bail!("qsa_batched_paged_index_score: unsupported k_cache dtype {other:?}")
        }
    };
    if !is_hnd && (x_vec == 0 || !idx_dim.is_multiple_of(x_vec)) {
        hanzo_ml::bail!(
            "qsa_batched_paged_index_score: invalid x_vec={x_vec} for idx_dim={idx_dim}"
        );
    }

    let iq = iq.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let bt = block_tables.contiguous()?;
    let cl = ctx_lens.contiguous()?;
    let scale_f32 = match (cache_dtype == 3, k_scale) {
        (true, Some(sc)) => {
            let sc = if sc.device().same_device(k_cache.device()) {
                sc.clone()
            } else {
                sc.to_device(k_cache.device())?
            };
            let sc = if sc.dtype() == DType::F32 {
                sc
            } else {
                sc.to_dtype(DType::F32)?
            };
            Some(sc.contiguous()?)
        }
        _ => None,
    };

    let dev = iq.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;

    let iq_ptr = {
        let (s, l) = iq.storage_and_layout();
        let hanzo_ml::Storage::Cuda(c) = &*s else {
            hanzo_ml::bail!("qsa_batched_paged_index_score expects CUDA iq");
        };
        let off = l.start_offset();
        match iq.dtype() {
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
            _ => unreachable!(),
        }
    };
    let k_ptr = {
        let (s, l) = k_cache.storage_and_layout();
        let hanzo_ml::Storage::Cuda(c) = &*s else {
            hanzo_ml::bail!("qsa_batched_paged_index_score expects CUDA k_cache");
        };
        let off = l.start_offset();
        match k_cache.dtype() {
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
    let ks_ptr = if let Some(ref sc) = scale_f32 {
        let (s, l) = sc.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("k_scale must be CUDA f32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        ptr
    } else {
        core::ptr::null()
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
    let cl_ptr = {
        let (s, l) = cl.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("ctx_lens must be CUDA u32"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };

    let out_buf = unsafe { dev.alloc::<f32>(batch_size * cap_groups) }?;
    let out_ptr = out_buf.device_ptr(out_buf.stream()).0 as *mut f32;
    let cache_layout = i32::from(is_hnd);

    unsafe {
        super::ffi::qsa_batched_paged_index_score(
            iq_ptr,
            k_ptr,
            ks_ptr,
            bt_ptr,
            cl_ptr,
            out_ptr,
            batch_size as u32,
            cap_groups as u32,
            idx_heads as u32,
            idx_dim as u32,
            ratio as u32,
            blocks as u32,
            block_size as u32,
            table_stride as u32,
            x_vec.max(1) as u32,
            cache_layout,
            cache_dtype,
            q_dtype,
            stream,
        );
    }

    let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
    Ok(Tensor::from_storage(
        hanzo_ml::Storage::Cuda(storage),
        (batch_size, cap_groups),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(not(feature = "cuda"))]
#[allow(unused, clippy::too_many_arguments)]
pub fn qsa_batched_paged_index_score_cuda(
    _iq: &Tensor,
    _k_cache: &Tensor,
    _k_scale: Option<&Tensor>,
    _block_tables: &Tensor,
    _ctx_lens: &Tensor,
    _cap_groups: usize,
    _ratio: usize,
    _blocks: usize,
    _block_size: usize,
    _table_stride: usize,
    _x_vec: usize,
    _is_hnd: bool,
) -> Result<Tensor> {
    hanzo_ml::bail!("qsa_batched_paged_index_score_cuda requires the cuda feature")
}

/// Fused zero-sync batched paged QSA sparse+dense decode attention over a paged KV cache
/// (Standard BF16/F16, Standard `F8E4M3` with optional scalar/per-head scales, or FlashInfer HND).
///
/// Handles heterogeneous `ctx_lens[b]` including mixed dense (`visible_g[b] <= blocks`) and sparse
/// (`visible_g[b] > blocks`) sequences in ONE GPU launch (+ Split-KV reduction when `B * kv_heads`
/// is small), with ZERO host loops and ZERO GPU->CPU syncs.
///
/// - `q`: `[B, heads, 1, head_dim]` (BF16 or F16, CUDA)
/// - `k_cache`, `v_cache`: paged KV tensors matching `layout`
/// - `top_groups`: `[B, blocks]` (`U32`, CUDA, ascending valid group ids padded with `u32::MAX`)
/// - `block_tables`: `[B * table_stride]` (`U32`, CUDA)
/// - `ctx_lens`: `[B]` (`U32`, CUDA, `offset[b] + 1`)
/// - Returns `[B, 1, heads * head_dim]` in `q`'s dtype.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_qsa_sparse_decode_batched_cuda(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: &Tensor,
    block_tables: &Tensor,
    ctx_lens: &Tensor,
    layout: QsaCudaPagedLayout,
    block_size: usize,
    table_stride: usize,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    ratio: usize,
) -> Result<Option<Tensor>> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    if !q.device().is_cuda() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16)
        || top_groups.dtype() != DType::U32
        || block_tables.dtype() != DType::U32
        || ctx_lens.dtype() != DType::U32
        || block_size == 0
        || table_stride == 0
    {
        return Ok(None);
    }
    let (batch_size, heads, q_seq, head_dim) = q.dims4()?;
    let (tg_b, blocks) = top_groups.dims2()?;
    if q_seq != 1
        || batch_size == 0
        || tg_b != batch_size
        || ctx_lens.elem_count() != batch_size
        || block_tables.elem_count() < batch_size * table_stride
        || !matches!(head_dim, 64 | 128 | 256)
        || blocks == 0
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

    let prep_scale = |sc_opt: Option<&Tensor>| -> Result<Option<Tensor>> {
        if cache_layout != QSA_LAYOUT_PAGED_STD_FP8 {
            return Ok(None);
        }
        let Some(sc) = sc_opt else {
            return Ok(None);
        };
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
    let k_scale_f32 = prep_scale(k_scale)?;
    let v_scale_f32 = prep_scale(v_scale)?;

    let q = q.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let v_cache = v_cache.contiguous()?;
    let top_groups = top_groups.contiguous()?;
    let bt_dev = if block_tables.device().same_device(q.device()) {
        block_tables.contiguous()?
    } else {
        block_tables.to_device(q.device())?.contiguous()?
    };
    let cl_dev = if ctx_lens.device().same_device(q.device()) {
        ctx_lens.contiguous()?
    } else {
        ctx_lens.to_device(q.device())?.contiguous()?
    };

    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let num_splits: usize = if batch_size * kv_heads < 96 && blocks >= 16 {
        (96usize / (batch_size * kv_heads)).clamp(2, 8)
    } else {
        1
    };

    let tg_ptr = {
        let (s, l) = top_groups.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA top_groups"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };
    let bt_ptr = {
        let (s, l) = bt_dev.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA block_tables"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };
    let cl_ptr = {
        let (s, l) = cl_dev.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA ctx_lens"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const u32;
        ptr
    };
    let (ks_ptr, ks_len): (*const f32, u32) = if let Some(ref ks) = k_scale_f32 {
        let (s, l) = ks.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA k_scale"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        (ptr, ks.elem_count() as u32)
    } else {
        (core::ptr::null(), 0u32)
    };
    let (vs_ptr, vs_len): (*const f32, u32) = if let Some(ref vs) = v_scale_f32 {
        let (s, l) = vs.storage_and_layout();
        let sl = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA v_scale"),
        };
        let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32;
        (ptr, vs.elem_count() as u32)
    } else {
        (core::ptr::null(), 0u32)
    };

    let raw_kv_ptr = |t: &Tensor| -> Result<*const c_void> {
        let (s, l) = t.storage_and_layout();
        let hanzo_ml::Storage::Cuda(c) = &*s else {
            hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA KV cache");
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
            dt => hanzo_ml::bail!("qsa_sparse_decode_batched unsupported KV dtype {dt:?}"),
        };
        Ok(ptr)
    };
    let k_ptr = raw_kv_ptr(&k_cache)?;
    let v_ptr = raw_kv_ptr(&v_cache)?;

    let partial_o_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(batch_size * heads * num_splits * head_dim) }?)
    } else {
        None
    };
    let partial_m_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(batch_size * heads * num_splits) }?)
    } else {
        None
    };
    let partial_l_buf = if num_splits > 1 {
        Some(unsafe { dev.alloc::<f32>(batch_size * heads * num_splits) }?)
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

    let out_elems = batch_size * heads * head_dim;

    match dtype {
        DType::BF16 => {
            let (qs, ql) = q.storage_and_layout();
            let q_slice = match &*qs {
                hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<half::bf16>()?,
                _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA q"),
            };
            let q_ptr = q_slice
                .slice(ql.start_offset()..)
                .device_ptr(q_slice.stream())
                .0 as *const c_void;
            let out_buf = unsafe { dev.alloc::<half::bf16>(out_elems) }?;
            let out_ptr = out_buf.device_ptr(out_buf.stream()).0 as *mut c_void;
            unsafe {
                super::ffi::qsa_sparse_decode_batched_bf16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    cl_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    po_ptr,
                    pm_ptr,
                    pl_ptr,
                    cache_layout,
                    head_dim as u32,
                    batch_size as u32,
                    kv_heads as u32,
                    block_size as u32,
                    table_stride as u32,
                    x_vec as u32,
                    blocks as u32,
                    ratio as u32,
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
                (batch_size, 1, heads * head_dim),
                hanzo_ml::op::BackpropOp::none(),
                false,
            )))
        }
        DType::F16 => {
            let (qs, ql) = q.storage_and_layout();
            let q_slice = match &*qs {
                hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<half::f16>()?,
                _ => hanzo_ml::bail!("qsa_sparse_decode_batched expects CUDA q"),
            };
            let q_ptr = q_slice
                .slice(ql.start_offset()..)
                .device_ptr(q_slice.stream())
                .0 as *const c_void;
            let out_buf = unsafe { dev.alloc::<half::f16>(out_elems) }?;
            let out_ptr = out_buf.device_ptr(out_buf.stream()).0 as *mut c_void;
            unsafe {
                super::ffi::qsa_sparse_decode_batched_f16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    cl_ptr,
                    ks_ptr,
                    vs_ptr,
                    out_ptr,
                    po_ptr,
                    pm_ptr,
                    pl_ptr,
                    cache_layout,
                    head_dim as u32,
                    batch_size as u32,
                    kv_heads as u32,
                    block_size as u32,
                    table_stride as u32,
                    x_vec as u32,
                    blocks as u32,
                    ratio as u32,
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
                (batch_size, 1, heads * head_dim),
                hanzo_ml::op::BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused, clippy::too_many_arguments)]
pub fn try_qsa_sparse_decode_batched_cuda(
    _q: &Tensor,
    _k_cache: &Tensor,
    _v_cache: &Tensor,
    _top_groups: &Tensor,
    _block_tables: &Tensor,
    _ctx_lens: &Tensor,
    _layout: QsaCudaPagedLayout,
    _block_size: usize,
    _table_stride: usize,
    _k_scale: Option<&Tensor>,
    _v_scale: Option<&Tensor>,
    _ratio: usize,
) -> Result<Option<Tensor>> {
    Ok(None)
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
                    assert!(
                        (got - want).abs() < 1e-4,
                        "std b={b} p={p} d={d}: got={got} want={want}"
                    );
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
                    assert!(
                        (got - want).abs() < 1e-4,
                        "hnd b={b} p={p} d={d}: got={got} want={want}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qsa_batched_paged_score_and_sparse_decode_match_reference() -> hanzo_ml::Result<()> {
        use super::{
            qsa_batched_paged_index_score_cuda, try_qsa_sparse_decode_batched_cuda,
            QsaCudaPagedLayout,
        };

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        // Mix of very short (<ratio), dense (<=blocks), closing sparse, and non-closing sparse!
        let ratio = 4usize;
        let blocks = 16usize; // budget = 16 groups (width = 67) -> exercises split-KV (num_splits > 1)!
        let block_size = 16usize;
        let ctx_lens_host: Vec<u32> = vec![3, 45, 96, 131]; // visible_g = [0, 11, 24, 32]
        let batch = ctx_lens_host.len();
        let table_stride = 10usize; // 160 tokens per seq
        let cap_groups = (table_stride * block_size) / ratio; // 40
        let num_blocks = batch * table_stride;

        // Disjoint reversed physical block mapping per sequence so addressing bugs fail loudly.
        let mut bt_host = vec![0u32; batch * table_stride];
        for b in 0..batch {
            for lb in 0..table_stride {
                bt_host[b * table_stride + lb] =
                    ((batch - 1 - b) * table_stride + (table_stride - 1 - lb)) as u32;
            }
        }
        let bt_t = Tensor::from_vec(bt_host.clone(), (batch * table_stride,), &dev)?;
        let cl_t = Tensor::from_vec(ctx_lens_host.clone(), (batch,), &dev)?;

        // 1. Test `qsa_batched_paged_index_score_cuda` on Standard Key BF16 & HND BF16.
        let (idx_heads, idx_dim) = (4usize, 128usize);
        let x_idx = 8usize;
        let iq_vals: Vec<f32> = (0..batch * idx_heads * idx_dim)
            .map(|i| half::bf16::from_f32(((i * 37 % 113) as f32 - 56.0) * 0.02).to_f32())
            .collect();
        let iq_t = Tensor::from_vec(iq_vals.clone(), (batch, idx_heads, idx_dim), &dev)?
            .to_dtype(DType::BF16)?;

        let k_idx_hnd_vals: Vec<f32> = (0..num_blocks * block_size * idx_dim)
            .map(|i| half::bf16::from_f32(((i * 53 % 127) as f32 - 63.0) * 0.02).to_f32())
            .collect();
        let k_idx_hnd = Tensor::from_vec(
            k_idx_hnd_vals.clone(),
            (num_blocks, 1, block_size, idx_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        // Repack into Standard Key [num_blocks, 1, idx_dim/x, block_size, x].
        let mut k_idx_std_vals = vec![0.0f32; num_blocks * idx_dim * block_size];
        let chunks = idx_dim / x_idx;
        for pb in 0..num_blocks {
            for bo in 0..block_size {
                for d in 0..idx_dim {
                    let c = d / x_idx;
                    let r = d % x_idx;
                    let src = (pb * block_size + bo) * idx_dim + d;
                    let dst = ((pb * chunks + c) * block_size + bo) * x_idx + r;
                    k_idx_std_vals[dst] = k_idx_hnd_vals[src];
                }
            }
        }
        let k_idx_std = Tensor::from_vec(
            k_idx_std_vals,
            (num_blocks, 1, chunks, block_size, x_idx),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let scores_std = qsa_batched_paged_index_score_cuda(
            &iq_t,
            &k_idx_std,
            None,
            &bt_t,
            &cl_t,
            cap_groups,
            ratio,
            blocks,
            block_size,
            table_stride,
            x_idx,
            false,
        )?
        .to_vec2::<f32>()?;
        let scores_hnd = qsa_batched_paged_index_score_cuda(
            &iq_t,
            &k_idx_hnd,
            None,
            &bt_t,
            &cl_t,
            cap_groups,
            ratio,
            blocks,
            block_size,
            table_stride,
            1,
            true,
        )?
        .to_vec2::<f32>()?;

        // Reference scores + deterministic top-k group IDs.
        let mut top_groups_host = vec![u32::MAX; batch * blocks];
        for b in 0..batch {
            let visible_g = (ctx_lens_host[b] as usize) / ratio;
            if visible_g <= blocks {
                for j in 0..visible_g {
                    assert_eq!(scores_std[b][j], 0.0, "dense seq {b} j={j}");
                    assert_eq!(scores_hnd[b][j], 0.0, "dense hnd seq {b} j={j}");
                    top_groups_host[b * blocks + j] = j as u32;
                }
            } else {
                let mut ref_row = Vec::with_capacity(visible_g);
                for j in 0..visible_g {
                    let tok = (j + 1) * ratio - 1;
                    let pb = bt_host[b * table_stride + tok / block_size] as usize;
                    let bo = tok % block_size;
                    let mut sum = 0.0f64;
                    for h in 0..idx_heads {
                        let mut dot = 0.0f64;
                        for d in 0..idx_dim {
                            let qv = iq_vals[(b * idx_heads + h) * idx_dim + d] as f64;
                            let kv = k_idx_hnd_vals[(pb * block_size + bo) * idx_dim + d] as f64;
                            dot += qv * kv;
                        }
                        sum += dot.max(0.0);
                    }
                    let want = (sum / (idx_dim as f64).sqrt()) as f32;
                    ref_row.push(want);
                    assert!(
                        (scores_std[b][j] - want).abs() < 1e-4,
                        "score_std b={b} j={j}: got={} want={want}",
                        scores_std[b][j]
                    );
                    assert!(
                        (scores_hnd[b][j] - want).abs() < 1e-4,
                        "score_hnd b={b} j={j}: got={} want={want}",
                        scores_hnd[b][j]
                    );
                }
                let mut idxs: Vec<usize> = (0..visible_g).collect();
                idxs.sort_by(|&a, &c| ref_row[c].total_cmp(&ref_row[a]).then(a.cmp(&c)));
                idxs.truncate(blocks);
                idxs.sort_unstable();
                for (k, g) in idxs.into_iter().enumerate() {
                    top_groups_host[b * blocks + k] = g as u32;
                }
            }
        }
        let tg_t = Tensor::from_vec(top_groups_host.clone(), (batch, blocks), &dev)?;

        // 2. Test `try_qsa_sparse_decode_batched_cuda` on Standard BF16, Standard FP8 (scaled), and HND BF16.
        let (heads, kv_heads, head_dim) = (8usize, 2usize, 128usize);
        let fold = heads / kv_heads;
        let q_vals: Vec<f32> = (0..batch * heads * head_dim)
            .map(|i| half::bf16::from_f32(((i * 29 % 101) as f32 - 50.0) * 0.03).to_f32())
            .collect();
        let q_t = Tensor::from_vec(q_vals.clone(), (batch, heads, 1, head_dim), &dev)?
            .to_dtype(DType::BF16)?;

        let k_hnd_vals: Vec<f32> = (0..num_blocks * kv_heads * block_size * head_dim)
            .map(|i| half::bf16::from_f32(((i * 41 % 109) as f32 - 54.0) * 0.025).to_f32())
            .collect();
        let v_hnd_vals: Vec<f32> = (0..num_blocks * kv_heads * block_size * head_dim)
            .map(|i| half::bf16::from_f32(((i * 43 % 107) as f32 - 53.0) * 0.025).to_f32())
            .collect();
        let k_hnd = Tensor::from_vec(
            k_hnd_vals.clone(),
            (num_blocks, kv_heads, block_size, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_hnd = Tensor::from_vec(
            v_hnd_vals.clone(),
            (num_blocks, kv_heads, block_size, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let x_kv = 8usize;
        let kv_chunks = head_dim / x_kv;
        let mut k_std_vals = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
        let mut v_std_vals = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
        for pb in 0..num_blocks {
            for kh in 0..kv_heads {
                for bo in 0..block_size {
                    for d in 0..head_dim {
                        let src = ((pb * kv_heads + kh) * block_size + bo) * head_dim + d;
                        let c = d / x_kv;
                        let r = d % x_kv;
                        let k_dst =
                            (((pb * kv_heads + kh) * kv_chunks + c) * block_size + bo) * x_kv + r;
                        let v_dst = ((pb * kv_heads + kh) * head_dim + d) * block_size + bo;
                        k_std_vals[k_dst] = k_hnd_vals[src];
                        v_std_vals[v_dst] = v_hnd_vals[src];
                    }
                }
            }
        }
        let k_std = Tensor::from_vec(
            k_std_vals,
            (num_blocks, kv_heads, kv_chunks, block_size, x_kv),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_std = Tensor::from_vec(
            v_std_vals,
            (num_blocks, kv_heads, head_dim, block_size),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let y_std = try_qsa_sparse_decode_batched_cuda(
            &q_t,
            &k_std,
            &v_std,
            &tg_t,
            &bt_t,
            &cl_t,
            QsaCudaPagedLayout::Standard { x_vec: x_kv },
            block_size,
            table_stride,
            None,
            None,
            ratio,
        )?
        .expect("Standard BF16 batched sparse decode")
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let y_hnd = try_qsa_sparse_decode_batched_cuda(
            &q_t,
            &k_hnd,
            &v_hnd,
            &tg_t,
            &bt_t,
            &cl_t,
            QsaCudaPagedLayout::Hnd,
            block_size,
            table_stride,
            None,
            None,
            ratio,
        )?
        .expect("HND BF16 batched sparse decode")
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        // Reference FP64 sparse/dense attention per sequence.
        let scale = 1.0f64 / (head_dim as f64).sqrt();
        for b in 0..batch {
            let ctx = ctx_lens_host[b] as usize;
            let visible_g = ctx / ratio;
            let tail_start = visible_g * ratio;
            let mut toks = Vec::new();
            if visible_g <= blocks {
                for t in 0..ctx {
                    toks.push(t);
                }
            } else {
                for k in 0..blocks {
                    let g = top_groups_host[b * blocks + k] as usize;
                    for r in 0..ratio {
                        toks.push(g * ratio + r);
                    }
                }
                for t in tail_start..ctx {
                    toks.push(t);
                }
            }
            for h in 0..heads {
                let kh = h / fold;
                let q_off = (b * heads + h) * head_dim;
                let mut logits = Vec::with_capacity(toks.len());
                let mut max_l = f64::NEG_INFINITY;
                for &tok in &toks {
                    let pb = bt_host[b * table_stride + tok / block_size] as usize;
                    let bo = tok % block_size;
                    let k_off = ((pb * kv_heads + kh) * block_size + bo) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q_vals[q_off + d] as f64 * k_hnd_vals[k_off + d] as f64;
                    }
                    let l = dot * scale;
                    max_l = max_l.max(l);
                    logits.push(l);
                }
                let weights: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                let z: f64 = weights.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (&tok, &w) in toks.iter().zip(&weights) {
                        let pb = bt_host[b * table_stride + tok / block_size] as usize;
                        let bo = tok % block_size;
                        let v_off = ((pb * kv_heads + kh) * block_size + bo) * head_dim + d;
                        acc += (w / z) * v_hnd_vals[v_off] as f64;
                    }
                    let want = acc as f32;
                    let got_s = y_std[q_off + d];
                    let got_h = y_hnd[q_off + d];
                    assert!(
                        (got_s - want).abs() < 1e-2,
                        "std b={b} h={h} d={d}: got={got_s} want={want}"
                    );
                    assert!(
                        (got_h - want).abs() < 1e-2,
                        "hnd b={b} h={h} d={d}: got={got_h} want={want}"
                    );
                }
            }
        }

        // 3. Test Standard FP8 (F8E4M3) with per-head K/V scales on both index score and decode!
        let x_fp8 = 16usize;
        let k_idx_fp8_scale = 0.75f32;
        let k_idx_fp8_scale_t = Tensor::from_vec(vec![k_idx_fp8_scale], (1,), &dev)?;
        let idx_chunks_fp8 = idx_dim / x_fp8;
        let mut k_idx_fp8_vals = vec![float8::F8E4M3::ZERO; num_blocks * idx_dim * block_size];
        let mut k_idx_fp8_deq = vec![0.0f32; num_blocks * block_size * idx_dim];
        for pb in 0..num_blocks {
            for bo in 0..block_size {
                for d in 0..idx_dim {
                    let src = (pb * block_size + bo) * idx_dim + d;
                    let q8 = float8::F8E4M3::from_f32(k_idx_hnd_vals[src] / k_idx_fp8_scale);
                    k_idx_fp8_deq[src] = q8.to_f32() * k_idx_fp8_scale;
                    let c = d / x_fp8;
                    let r = d % x_fp8;
                    let dst = ((pb * idx_chunks_fp8 + c) * block_size + bo) * x_fp8 + r;
                    k_idx_fp8_vals[dst] = q8;
                }
            }
        }
        let k_idx_fp8 = Tensor::from_vec(
            k_idx_fp8_vals,
            (num_blocks, 1, idx_chunks_fp8, block_size, x_fp8),
            &dev,
        )?;
        let scores_fp8 = qsa_batched_paged_index_score_cuda(
            &iq_t,
            &k_idx_fp8,
            Some(&k_idx_fp8_scale_t),
            &bt_t,
            &cl_t,
            cap_groups,
            ratio,
            blocks,
            block_size,
            table_stride,
            x_fp8,
            false,
        )?
        .to_vec2::<f32>()?;
        for b in 0..batch {
            let visible_g = (ctx_lens_host[b] as usize) / ratio;
            if visible_g > blocks {
                for j in 0..visible_g {
                    let tok = (j + 1) * ratio - 1;
                    let pb = bt_host[b * table_stride + tok / block_size] as usize;
                    let bo = tok % block_size;
                    let mut sum = 0.0f64;
                    for h in 0..idx_heads {
                        let mut dot = 0.0f64;
                        for d in 0..idx_dim {
                            let qv = iq_vals[(b * idx_heads + h) * idx_dim + d] as f64;
                            let kv = k_idx_fp8_deq[(pb * block_size + bo) * idx_dim + d] as f64;
                            dot += qv * kv;
                        }
                        sum += dot.max(0.0);
                    }
                    let want = (sum / (idx_dim as f64).sqrt()) as f32;
                    assert!(
                        (scores_fp8[b][j] - want).abs() < 1e-4,
                        "score_fp8 b={b} j={j}: got={} want={want}",
                        scores_fp8[b][j]
                    );
                }
            }
        }

        let k_scales_host = vec![0.8f32, 1.2f32];
        let v_scales_host = vec![1.1f32, 0.7f32];
        let ks_t = Tensor::from_vec(k_scales_host.clone(), (kv_heads,), &dev)?;
        let vs_t = Tensor::from_vec(v_scales_host.clone(), (kv_heads,), &dev)?;
        let kv_chunks_fp8 = head_dim / x_fp8;
        let mut k_fp8_vals =
            vec![float8::F8E4M3::ZERO; num_blocks * kv_heads * head_dim * block_size];
        let mut v_fp8_vals =
            vec![float8::F8E4M3::ZERO; num_blocks * kv_heads * head_dim * block_size];
        let mut k_fp8_deq = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
        let mut v_fp8_deq = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
        for pb in 0..num_blocks {
            for kh in 0..kv_heads {
                for bo in 0..block_size {
                    for d in 0..head_dim {
                        let src = ((pb * kv_heads + kh) * block_size + bo) * head_dim + d;
                        let kq = float8::F8E4M3::from_f32(k_hnd_vals[src] / k_scales_host[kh]);
                        let vq = float8::F8E4M3::from_f32(v_hnd_vals[src] / v_scales_host[kh]);
                        k_fp8_deq[src] = kq.to_f32() * k_scales_host[kh];
                        v_fp8_deq[src] = vq.to_f32() * v_scales_host[kh];
                        let c = d / x_fp8;
                        let r = d % x_fp8;
                        let k_dst = (((pb * kv_heads + kh) * kv_chunks_fp8 + c) * block_size + bo)
                            * x_fp8
                            + r;
                        let v_dst = ((pb * kv_heads + kh) * head_dim + d) * block_size + bo;
                        k_fp8_vals[k_dst] = kq;
                        v_fp8_vals[v_dst] = vq;
                    }
                }
            }
        }
        let k_fp8 = Tensor::from_vec(
            k_fp8_vals,
            (num_blocks, kv_heads, kv_chunks_fp8, block_size, x_fp8),
            &dev,
        )?;
        let v_fp8 = Tensor::from_vec(
            v_fp8_vals,
            (num_blocks, kv_heads, head_dim, block_size),
            &dev,
        )?;
        let y_fp8 = try_qsa_sparse_decode_batched_cuda(
            &q_t,
            &k_fp8,
            &v_fp8,
            &tg_t,
            &bt_t,
            &cl_t,
            QsaCudaPagedLayout::StandardFp8 { x_vec: x_fp8 },
            block_size,
            table_stride,
            Some(&ks_t),
            Some(&vs_t),
            ratio,
        )?
        .expect("Standard FP8 batched sparse decode")
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        for b in 0..batch {
            let ctx = ctx_lens_host[b] as usize;
            let visible_g = ctx / ratio;
            let tail_start = visible_g * ratio;
            let mut toks = Vec::new();
            if visible_g <= blocks {
                for t in 0..ctx {
                    toks.push(t);
                }
            } else {
                for k in 0..blocks {
                    let g = top_groups_host[b * blocks + k] as usize;
                    for r in 0..ratio {
                        toks.push(g * ratio + r);
                    }
                }
                for t in tail_start..ctx {
                    toks.push(t);
                }
            }
            for h in 0..heads {
                let kh = h / fold;
                let q_off = (b * heads + h) * head_dim;
                let mut logits = Vec::with_capacity(toks.len());
                let mut max_l = f64::NEG_INFINITY;
                for &tok in &toks {
                    let pb = bt_host[b * table_stride + tok / block_size] as usize;
                    let bo = tok % block_size;
                    let k_off = ((pb * kv_heads + kh) * block_size + bo) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q_vals[q_off + d] as f64 * k_fp8_deq[k_off + d] as f64;
                    }
                    let l = dot * scale;
                    max_l = max_l.max(l);
                    logits.push(l);
                }
                let weights: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                let z: f64 = weights.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (&tok, &w) in toks.iter().zip(&weights) {
                        let pb = bt_host[b * table_stride + tok / block_size] as usize;
                        let bo = tok % block_size;
                        let v_off = ((pb * kv_heads + kh) * block_size + bo) * head_dim + d;
                        acc += (w / z) * v_fp8_deq[v_off] as f64;
                    }
                    let want = acc as f32;
                    let got = y_fp8[q_off + d];
                    assert!(
                        (got - want).abs() < 1e-2,
                        "fp8 b={b} h={h} d={d}: got={got} want={want}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_qsa_sparse_prefill_tc8_matches_reference_all_layouts() -> hanzo_ml::Result<()> {
        use super::{
            try_qsa_sparse_prefill_eager_cuda, try_qsa_sparse_prefill_paged_cuda,
            QsaCudaPagedLayout,
        };
        let Ok(dev) = hanzo_ml::Device::new_cuda(0) else {
            return Ok(());
        };
        // Zen 7 QSA geometry: heads=16, kv_heads=2 (fold=8 -> Tensor-Core m16n8k16 kernel),
        // head_dim=256, ratio=4, non-multiple-of-16 tail + multi-split coverage.
        let heads = 16usize;
        let kv_heads = 2usize;
        let fold = heads / kv_heads;
        let head_dim = 256usize;
        let ratio = 4usize;
        let block_size = 16usize;
        let num_blocks = 12usize;
        let kv_stride = num_blocks * block_size;
        let blocks = 11usize; // 44 tokens -> 2 full tiles + partial 12-tok tile + tail
        let sparse_n = 5usize;
        let pos_start = 93usize; // pos = 93..97 -> tail_len = 2, 3, 4, 1, 2

        let mut rng_state = 0x5eed_cafe_1234_5678u64;
        let mut next_f32 = |scale: f32| -> f32 {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((rng_state >> 32) as u32) as f32 / (u32::MAX as f32);
            (bits * 2.0 - 1.0) * scale
        };

        let q_f32: Vec<f32> = (0..heads * sparse_n * head_dim)
            .map(|_| next_f32(0.5))
            .collect();
        let k_f32: Vec<f32> = (0..kv_heads * kv_stride * head_dim)
            .map(|_| next_f32(0.5))
            .collect();
        let v_f32: Vec<f32> = (0..kv_heads * kv_stride * head_dim)
            .map(|_| next_f32(0.5))
            .collect();

        // Build per-query ascending distinct group IDs < visible(pos)
        let mut tg_host = vec![u32::MAX; sparse_n * blocks];
        for qi in 0..sparse_n {
            let pos = pos_start + qi;
            let vis = (pos + 1) / ratio;
            for bi in 0..blocks {
                tg_host[qi * blocks + bi] = ((bi * 2 + qi) % vis) as u32;
            }
            tg_host[qi * blocks..(qi + 1) * blocks].sort_unstable();
        }
        let top_groups = Tensor::from_vec(tg_host.clone(), (sparse_n, blocks), &dev)?;

        // Permuted block table mapping logical block -> physical block
        let bt_host: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let bt_gpu = Tensor::from_vec(bt_host.clone(), (num_blocks,), &dev)?;

        let eval_ref = |q_vals: &[f32], k_vals: &[f32], v_vals: &[f32]| -> Vec<f32> {
            let scale = 1.0f64 / (head_dim as f64).sqrt();
            let mut out = vec![0.0f32; heads * sparse_n * head_dim];
            for qi in 0..sparse_n {
                let pos = pos_start + qi;
                let tail_start = ((pos + 1) / ratio) * ratio;
                let mut toks = Vec::new();
                for bi in 0..blocks {
                    let g = tg_host[qi * blocks + bi] as usize;
                    for r in 0..ratio {
                        toks.push(g * ratio + r);
                    }
                }
                for t in tail_start..=pos {
                    toks.push(t);
                }
                for h in 0..heads {
                    let kh = h / fold;
                    let q_off = (h * sparse_n + qi) * head_dim;
                    let mut logits = Vec::with_capacity(toks.len());
                    let mut max_l = f64::NEG_INFINITY;
                    for &tok in &toks {
                        let k_off = (kh * kv_stride + tok) * head_dim;
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q_vals[q_off + d] as f64 * k_vals[k_off + d] as f64;
                        }
                        let l = dot * scale;
                        max_l = max_l.max(l);
                        logits.push(l);
                    }
                    let weights: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                    let z: f64 = weights.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for (&tok, &w) in toks.iter().zip(&weights) {
                            let v_off = (kh * kv_stride + tok) * head_dim + d;
                            acc += (w / z) * v_vals[v_off] as f64;
                        }
                        out[q_off + d] = acc as f32;
                    }
                }
            }
            out
        };

        for dtype in [DType::BF16, DType::F16] {
            let q = Tensor::from_vec(q_f32.clone(), (heads, sparse_n, head_dim), &dev)?
                .to_dtype(dtype)?;
            let k_eager =
                Tensor::from_vec(k_f32.clone(), (1, kv_heads, kv_stride, head_dim), &dev)?
                    .to_dtype(dtype)?;
            let v_eager =
                Tensor::from_vec(v_f32.clone(), (1, kv_heads, kv_stride, head_dim), &dev)?
                    .to_dtype(dtype)?;
            let q_round = q
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let k_round = k_eager
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let v_round = v_eager
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let want = eval_ref(&q_round, &k_round, &v_round);

            // 1. Eager layout
            let y_e = try_qsa_sparse_prefill_eager_cuda(
                &q,
                &k_eager,
                &v_eager,
                &top_groups,
                ratio,
                pos_start,
            )?
            .expect("TC8 eager QSA dispatch");
            let y_e_v = y_e
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_e = y_e_v
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_e < 1e-2, "TC8 eager {dtype:?} max_diff={max_e:.4e}");

            // 2. Paged HND layout
            let mut k_hnd = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
            let mut v_hnd = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
            for lb in 0..num_blocks {
                let pb = bt_host[lb] as usize;
                for kh in 0..kv_heads {
                    for bo in 0..block_size {
                        let tok = lb * block_size + bo;
                        let src = (kh * kv_stride + tok) * head_dim;
                        let dst = ((pb * kv_heads + kh) * block_size + bo) * head_dim;
                        k_hnd[dst..dst + head_dim].copy_from_slice(&k_round[src..src + head_dim]);
                        v_hnd[dst..dst + head_dim].copy_from_slice(&v_round[src..src + head_dim]);
                    }
                }
            }
            let k_hnd_t =
                Tensor::from_vec(k_hnd, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                    .to_dtype(dtype)?;
            let v_hnd_t =
                Tensor::from_vec(v_hnd, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                    .to_dtype(dtype)?;
            let y_h = try_qsa_sparse_prefill_paged_cuda(
                &q,
                &k_hnd_t,
                &v_hnd_t,
                &top_groups,
                &bt_gpu,
                QsaCudaPagedLayout::Hnd,
                block_size,
                None,
                None,
                ratio,
                pos_start,
            )?
            .expect("TC8 HND QSA dispatch");
            let y_h_v = y_h
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_h = y_h_v
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_h < 1e-2, "TC8 HND {dtype:?} max_diff={max_h:.4e}");

            // 3. Paged Standard layout (x_vec=8)
            let x_vec = 8usize;
            let chunks = head_dim / x_vec;
            let mut k_std = vec![0.0f32; num_blocks * kv_heads * chunks * block_size * x_vec];
            let mut v_std = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
            for lb in 0..num_blocks {
                let pb = bt_host[lb] as usize;
                for kh in 0..kv_heads {
                    for bo in 0..block_size {
                        let tok = lb * block_size + bo;
                        let src = (kh * kv_stride + tok) * head_dim;
                        for d in 0..head_dim {
                            let c = d / x_vec;
                            let r = d % x_vec;
                            let kd =
                                (((pb * kv_heads + kh) * chunks + c) * block_size + bo) * x_vec + r;
                            k_std[kd] = k_round[src + d];
                            let vd = ((pb * kv_heads + kh) * head_dim + d) * block_size + bo;
                            v_std[vd] = v_round[src + d];
                        }
                    }
                }
            }
            let k_std_t = Tensor::from_vec(
                k_std,
                (num_blocks, kv_heads, chunks, block_size, x_vec),
                &dev,
            )?
            .to_dtype(dtype)?;
            let v_std_t =
                Tensor::from_vec(v_std, (num_blocks, kv_heads, head_dim, block_size), &dev)?
                    .to_dtype(dtype)?;
            let y_s = try_qsa_sparse_prefill_paged_cuda(
                &q,
                &k_std_t,
                &v_std_t,
                &top_groups,
                &bt_gpu,
                QsaCudaPagedLayout::Standard { x_vec },
                block_size,
                None,
                None,
                ratio,
                pos_start,
            )?
            .expect("TC8 Standard QSA dispatch");
            let y_s_v = y_s
                .to_dtype(DType::F32)?
                .to_device(&hanzo_ml::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_s = y_s_v
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_s < 1e-2, "TC8 Standard {dtype:?} max_diff={max_s:.4e}");
        }
        Ok(())
    }
}
