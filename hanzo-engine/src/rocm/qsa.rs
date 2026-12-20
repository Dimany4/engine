//! Fused zero-sync ROCm/HIP QSA sparse prefill & DFlash verify attention wrapper.
//!
//! Dispatches `src/rocm/qsa.hip.cpp` directly against GPU-resident `top_groups` (`[sparse_n, blocks]`
//! u32, or `None` for causal dense prefix `0..=pos`) and either Eager or Paged KV caches on
//! `Device::Rocm` with zero GPU->CPU syncs and zero materialized K/V gather copies.

use std::ffi::c_void;

use half::{bf16, f16};
use hanzo_ml::rocm_backend::{RocmStorage, RocmStorageSlice};
use hanzo_ml::{DType, Device, Layout, Result, Storage, Tensor};

extern "C" {
    fn qsa_sparse_prefill_eager_bf16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        kv_stride: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_sparse_prefill_eager_f16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        kv_stride: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_sparse_prefill_paged_bf16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_table: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        block_size: u32,
        is_hnd: u32,
        k_x: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_sparse_prefill_paged_f16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_table: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        block_size: u32,
        is_hnd: u32,
        k_x: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_sparse_prefill_paged_fp8_bf16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        k_scale: *const f32,
        v_scale: *const f32,
        k_scale_per_head: u32,
        v_scale_per_head: u32,
        top_groups: *const u32,
        block_table: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        block_size: u32,
        k_x: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_sparse_prefill_paged_fp8_f16_hd256(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        k_scale: *const f32,
        v_scale: *const f32,
        k_scale_per_head: u32,
        v_scale_per_head: u32,
        top_groups: *const u32,
        block_table: *const u32,
        out: *mut c_void,
        sparse_n: u32,
        kv_heads: u32,
        block_size: u32,
        k_x: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        scale: f32,
        stream: i64,
    ) -> i32;

    fn qsa_gather_batched_index_values_rocm_hip(
        v_cache: *const c_void,
        v_scale: *const f32,
        block_tables: *const u32,
        prior_tokens: *const u32,
        close_mask: *const f32,
        out: *mut c_void,
        batch_size: u32,
        num_prior: u32,
        dim: u32,
        block_size: u32,
        table_stride: u32,
        cache_layout: i32,
        cache_dtype: i32,
        out_dtype: i32,
        stream: i64,
    ) -> i32;
}

fn rocm_ptr_at(storage: &Storage, layout: &Layout) -> Result<*const c_void> {
    let Storage::Rocm(rs) = storage else {
        hanzo_ml::bail!("QSA ROCm kernel expected ROCm tensor");
    };
    let off = layout.start_offset();
    let ptr = match &rs.slice {
        RocmStorageSlice::BF16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::F16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::F32(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::U8(m) | RocmStorageSlice::F8E4M3(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::U32(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::I32(m) => unsafe { m.offset_ptr(off) },
        other => hanzo_ml::bail!(
            "QSA ROCm kernel unsupported slice dtype {:?}",
            other.dtype()
        ),
    };
    Ok(ptr as *const c_void)
}

/// Fused zero-sync ROCm/HIP QSA sparse prefill/verify attention over eager KV cache.
///
/// - `q`: `[heads, sparse_n, 256]` (BF16 or F16)
/// - `k_cache`, `v_cache`: `[1, kv_heads, kv_stride, 256]` (same dtype as `q`)
/// - `top_groups`: `Some([sparse_n, blocks] U32)` for sparse selection, or `None` for causal
///   dense prefix (`0..=pos` directly over the KV cache).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_sparse_prefill_eager_rocm(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    top_groups: Option<&Tensor>,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    let Device::Rocm(dev) = q.device() else {
        return Ok(None);
    };
    let dtype = q.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16)
        || k_cache.dtype() != dtype
        || v_cache.dtype() != dtype
    {
        return Ok(None);
    }
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let (kb, kv_heads, kv_stride, k_hd) = k_cache.dims4()?;
    let (vb, v_heads, v_stride, v_hd) = v_cache.dims4()?;
    if head_dim != 256
        || k_hd != 256
        || v_hd != 256
        || kb != 1
        || vb != 1
        || kv_heads == 0
        || kv_heads != v_heads
        || kv_stride != v_stride
        || kv_stride < pos_start.saturating_add(sparse_n)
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

    let (tg_owned, blocks) = match top_groups {
        Some(tg) => {
            if tg.dtype() != DType::U32 {
                return Ok(None);
            }
            let (tg_rows, blocks) = tg.dims2()?;
            if tg_rows != sparse_n {
                return Ok(None);
            }
            (Some(tg.contiguous()?), blocks)
        }
        None => (None, 0usize),
    };

    let q = q.contiguous()?;
    let k_cache = k_cache.contiguous()?;
    let v_cache = v_cache.contiguous()?;

    let elems = heads * sparse_n * head_dim;
    let out_storage = match dtype {
        DType::BF16 => RocmStorage {
            slice: RocmStorageSlice::BF16(dev.alloc::<bf16>(elems)?),
            device: dev.clone(),
        },
        DType::F16 => RocmStorage {
            slice: RocmStorageSlice::F16(dev.alloc::<f16>(elems)?),
            device: dev.clone(),
        },
        _ => unreachable!(),
    };
    let out_ptr = match &out_storage.slice {
        RocmStorageSlice::BF16(m) => m.as_ptr(),
        RocmStorageSlice::F16(m) => m.as_ptr(),
        _ => unreachable!(),
    };

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_cache.storage_and_layout();
    let (vs, vl) = v_cache.storage_and_layout();
    let q_ptr = rocm_ptr_at(&qs, ql)?;
    let k_ptr = rocm_ptr_at(&ks, kl)?;
    let v_ptr = rocm_ptr_at(&vs, vl)?;

    let tg_guard = tg_owned.as_ref().map(|t| t.storage_and_layout());
    let tg_ptr = match &tg_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const u32,
        None => std::ptr::null(),
    };

    let stream = dev.stream().as_raw() as i64;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let status = unsafe {
        match dtype {
            DType::BF16 => qsa_sparse_prefill_eager_bf16_hd256(
                q_ptr,
                k_ptr,
                v_ptr,
                tg_ptr,
                out_ptr,
                sparse_n as u32,
                kv_heads as u32,
                kv_stride as u32,
                blocks as u32,
                ratio as u32,
                pos_start as u32,
                fold as u32,
                scale,
                stream,
            ),
            DType::F16 => qsa_sparse_prefill_eager_f16_hd256(
                q_ptr,
                k_ptr,
                v_ptr,
                tg_ptr,
                out_ptr,
                sparse_n as u32,
                kv_heads as u32,
                kv_stride as u32,
                blocks as u32,
                ratio as u32,
                pos_start as u32,
                fold as u32,
                scale,
                stream,
            ),
            _ => unreachable!(),
        }
    };
    drop(tg_guard);
    drop(qs);
    drop(ks);
    drop(vs);

    if status != 0 {
        hanzo_ml::bail!("qsa_sparse_prefill_eager_rocm HIP launch failed with status {status}");
    }

    let output = Tensor::from_storage(
        Storage::Rocm(out_storage),
        (heads, sparse_n, head_dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    );
    Ok(Some(output))
}

/// Fused zero-sync ROCm/HIP QSA sparse prefill/verify attention over paged KV cache.
///
/// Supports:
/// - Standard PagedAttention (`is_hnd == false`): BF16/F16 or `F8E4M3` with optional scales
///   `k_cache`: `[num_blocks, kv_heads, chunks, block_size, x]` (`chunks * x == 256`),
///   `v_cache`: `[num_blocks, kv_heads, 256, block_size]`.
/// - HND PagedAttention (`is_hnd == true`): BF16/F16
///   `k_cache`, `v_cache`: `[num_blocks, kv_heads, block_size, 256]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_sparse_prefill_paged_rocm(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table_gpu: &Tensor,
    block_size: usize,
    is_hnd: bool,
    top_groups: Option<&Tensor>,
    ratio: usize,
    pos_start: usize,
) -> Result<Option<Tensor>> {
    let Device::Rocm(dev) = q.device() else {
        return Ok(None);
    };
    let dtype = q.dtype();
    let is_fp8 = k_cache.dtype() == DType::F8E4M3 && v_cache.dtype() == DType::F8E4M3;
    if !matches!(dtype, DType::BF16 | DType::F16)
        || (!is_fp8 && (k_cache.dtype() != dtype || v_cache.dtype() != dtype))
        || (is_fp8 && is_hnd)
        || !matches!(block_table_gpu.dtype(), DType::U32 | DType::I32)
    {
        return Ok(None);
    }
    let (heads, sparse_n, head_dim) = q.dims3()?;
    let max_needed = pos_start.saturating_add(sparse_n);
    if head_dim != 256
        || sparse_n == 0
        || block_size == 0
        || ratio == 0
        || ratio > 16
        || block_table_gpu.elem_count().saturating_mul(block_size) < max_needed
    {
        return Ok(None);
    }

    let (kv_heads, k_x) = if is_hnd {
        let (kb, kh, kbs, khd) = k_cache.dims4()?;
        let (vb, vh, vbs, vhd) = v_cache.dims4()?;
        if kb != vb
            || kh != vh
            || kbs != block_size
            || vbs != block_size
            || khd != 256
            || vhd != 256
        {
            return Ok(None);
        }
        (kh, 0usize)
    } else {
        let (kb, kh, chunks, kbs, x) = k_cache.dims5()?;
        let (vb, vh, vhd, vbs) = v_cache.dims4()?;
        if kb != vb
            || kh != vh
            || kbs != block_size
            || vbs != block_size
            || x == 0
            || chunks * x != 256
            || vhd != 256
        {
            return Ok(None);
        }
        (kh, x)
    };

    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Ok(None);
    }
    let fold = heads / kv_heads;
    if fold == 0 || fold > 16 {
        return Ok(None);
    }

    let (tg_owned, blocks) = match top_groups {
        Some(tg) => {
            if tg.dtype() != DType::U32 {
                return Ok(None);
            }
            let (tg_rows, blocks) = tg.dims2()?;
            if tg_rows != sparse_n {
                return Ok(None);
            }
            (Some(tg.contiguous()?), blocks)
        }
        None => (None, 0usize),
    };

    // Paged caches are always allocated contiguous by CacheEngine; verify without copying GBs.
    if !k_cache.is_contiguous() || !v_cache.is_contiguous() {
        return Ok(None);
    }
    let q = q.contiguous()?;
    let bt = block_table_gpu.contiguous()?;

    let elems = heads * sparse_n * head_dim;
    let out_storage = match dtype {
        DType::BF16 => RocmStorage {
            slice: RocmStorageSlice::BF16(dev.alloc::<bf16>(elems)?),
            device: dev.clone(),
        },
        DType::F16 => RocmStorage {
            slice: RocmStorageSlice::F16(dev.alloc::<f16>(elems)?),
            device: dev.clone(),
        },
        _ => unreachable!(),
    };
    let out_ptr = match &out_storage.slice {
        RocmStorageSlice::BF16(m) => m.as_ptr(),
        RocmStorageSlice::F16(m) => m.as_ptr(),
        _ => unreachable!(),
    };

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_cache.storage_and_layout();
    let (vs, vl) = v_cache.storage_and_layout();
    let (bts, btl) = bt.storage_and_layout();
    let q_ptr = rocm_ptr_at(&qs, ql)?;
    let k_ptr = rocm_ptr_at(&ks, kl)?;
    let v_ptr = rocm_ptr_at(&vs, vl)?;
    let bt_ptr = rocm_ptr_at(&bts, btl)? as *const u32;

    let prep_scale = |sc_opt: Option<&Tensor>| -> Result<Option<(Tensor, u32)>> {
        if !is_fp8 {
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
            sc.contiguous()?
        } else {
            sc.to_dtype(DType::F32)?.contiguous()?
        };
        Ok(Some((sc, u32::from(elems == kv_heads && kv_heads > 1))))
    };
    let ks_owned = prep_scale(k_scale)?;
    let vs_owned = prep_scale(v_scale)?;

    let tg_guard = tg_owned.as_ref().map(|t| t.storage_and_layout());
    let tg_ptr = match &tg_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const u32,
        None => std::ptr::null(),
    };
    let ks_guard = ks_owned.as_ref().map(|(t, _)| t.storage_and_layout());
    let ks_ptr = match &ks_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const f32,
        None => std::ptr::null(),
    };
    let ks_per_head = ks_owned.as_ref().map_or(0u32, |(_, ph)| *ph);
    let vs_guard = vs_owned.as_ref().map(|(t, _)| t.storage_and_layout());
    let vs_ptr = match &vs_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const f32,
        None => std::ptr::null(),
    };
    let vs_per_head = vs_owned.as_ref().map_or(0u32, |(_, ph)| *ph);

    let stream = dev.stream().as_raw() as i64;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let status = unsafe {
        if is_fp8 {
            match dtype {
                DType::BF16 => qsa_sparse_prefill_paged_fp8_bf16_hd256(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    ks_per_head,
                    vs_per_head,
                    tg_ptr,
                    bt_ptr,
                    out_ptr,
                    sparse_n as u32,
                    kv_heads as u32,
                    block_size as u32,
                    k_x as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    scale,
                    stream,
                ),
                DType::F16 => qsa_sparse_prefill_paged_fp8_f16_hd256(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    ks_ptr,
                    vs_ptr,
                    ks_per_head,
                    vs_per_head,
                    tg_ptr,
                    bt_ptr,
                    out_ptr,
                    sparse_n as u32,
                    kv_heads as u32,
                    block_size as u32,
                    k_x as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    scale,
                    stream,
                ),
                _ => unreachable!(),
            }
        } else {
            match dtype {
                DType::BF16 => qsa_sparse_prefill_paged_bf16_hd256(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    out_ptr,
                    sparse_n as u32,
                    kv_heads as u32,
                    block_size as u32,
                    u32::from(is_hnd),
                    k_x as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    scale,
                    stream,
                ),
                DType::F16 => qsa_sparse_prefill_paged_f16_hd256(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    tg_ptr,
                    bt_ptr,
                    out_ptr,
                    sparse_n as u32,
                    kv_heads as u32,
                    block_size as u32,
                    u32::from(is_hnd),
                    k_x as u32,
                    blocks as u32,
                    ratio as u32,
                    pos_start as u32,
                    fold as u32,
                    scale,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    };
    drop(ks_guard);
    drop(vs_guard);
    drop(tg_guard);
    drop(qs);
    drop(ks);
    drop(vs);
    drop(bts);

    if status != 0 {
        hanzo_ml::bail!("qsa_sparse_prefill_paged_rocm HIP launch failed with status {status}");
    }

    let output = Tensor::from_storage(
        Storage::Rocm(out_storage),
        (heads, sparse_n, head_dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    );
    Ok(Some(output))
}

/// Single-launch batched gather of prior raw index keys `[B, num_prior, dim]` from a 1-head paged
/// index V cache (`Standard` or `Hnd`, `F16`/`BF16`/`F32`/`F8E4M3`) on ROCm. Rows with
/// `close_mask[b] == 0.0` write zeros without touching the cache, enabling single-graph batched
/// dense QSA decode on ROCm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_gather_batched_index_values_rocm(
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
    let Device::Rocm(dev) = v_cache.device() else {
        hanzo_ml::bail!("qsa_gather_batched_index_values_rocm expected ROCm tensor");
    };
    let (batch_size, num_prior) = prior_tokens.dims2()?;
    let cache_dtype_code = match v_cache.dtype() {
        DType::F16 => 0i32,
        DType::BF16 => 1,
        DType::F32 => 2,
        DType::F8E4M3 => 3,
        dt => {
            hanzo_ml::bail!("qsa_gather_batched_index_values_rocm unsupported cache dtype {dt:?}")
        }
    };
    let out_dtype_code = match out_dtype {
        DType::F16 => 0i32,
        DType::BF16 => 1,
        DType::F32 => 2,
        dt => hanzo_ml::bail!("qsa_gather_batched_index_values_rocm unsupported out dtype {dt:?}"),
    };
    let bt = block_tables.contiguous()?;
    let pt = prior_tokens.contiguous()?;
    let cm = close_mask.contiguous()?;
    let vs_owned = match v_scale {
        Some(sc) if cache_dtype_code == 3 => {
            let sc = if sc.device().same_device(v_cache.device()) {
                sc.clone()
            } else {
                sc.to_device(v_cache.device())?
            };
            Some(if sc.dtype() == DType::F32 {
                sc.contiguous()?
            } else {
                sc.to_dtype(DType::F32)?.contiguous()?
            })
        }
        _ => None,
    };

    let elems = batch_size * num_prior * dim;
    let out_storage = match out_dtype {
        DType::F16 => RocmStorage {
            slice: RocmStorageSlice::F16(dev.alloc::<f16>(elems)?),
            device: dev.clone(),
        },
        DType::BF16 => RocmStorage {
            slice: RocmStorageSlice::BF16(dev.alloc::<bf16>(elems)?),
            device: dev.clone(),
        },
        DType::F32 => RocmStorage {
            slice: RocmStorageSlice::F32(dev.alloc::<f32>(elems)?),
            device: dev.clone(),
        },
        _ => unreachable!(),
    };
    let out_ptr = match &out_storage.slice {
        RocmStorageSlice::F16(m) => m.as_ptr(),
        RocmStorageSlice::BF16(m) => m.as_ptr(),
        RocmStorageSlice::F32(m) => m.as_ptr(),
        _ => unreachable!(),
    };

    let (vc_s, vc_l) = v_cache.storage_and_layout();
    let (bt_s, bt_l) = bt.storage_and_layout();
    let (pt_s, pt_l) = pt.storage_and_layout();
    let (cm_s, cm_l) = cm.storage_and_layout();
    let vs_guard = vs_owned.as_ref().map(|t| t.storage_and_layout());
    let vs_ptr = match &vs_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const f32,
        None => std::ptr::null(),
    };

    let stream = dev.stream().as_raw() as i64;
    let status = unsafe {
        qsa_gather_batched_index_values_rocm_hip(
            rocm_ptr_at(&vc_s, vc_l)?,
            vs_ptr,
            rocm_ptr_at(&bt_s, bt_l)? as *const u32,
            rocm_ptr_at(&pt_s, pt_l)? as *const u32,
            rocm_ptr_at(&cm_s, cm_l)? as *const f32,
            out_ptr,
            batch_size as u32,
            num_prior as u32,
            dim as u32,
            block_size as u32,
            table_stride as u32,
            i32::from(is_hnd),
            cache_dtype_code,
            out_dtype_code,
            stream,
        )
    };
    drop(vs_guard);
    drop(vc_s);
    drop(bt_s);
    drop(pt_s);
    drop(cm_s);
    if status != 0 {
        hanzo_ml::bail!(
            "qsa_gather_batched_index_values_rocm HIP launch failed with status {status}"
        );
    }

    Ok(Tensor::from_storage(
        Storage::Rocm(out_storage),
        (batch_size, num_prior, dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rocm_dev() -> Option<Device> {
        Device::new_rocm(0).ok()
    }

    #[test]
    fn rocm_qsa_fp8_sparse_prefill_and_batched_index_gather_parity() -> Result<()> {
        let Some(dev) = rocm_dev() else {
            eprintln!("skipping: no ROCm GPU available");
            return Ok(());
        };
        let kv_heads = 2usize;
        let heads = 4usize; // fold = 2
        let head_dim = 256usize;
        let block_size = 16usize;
        let num_blocks = 6usize;
        let seq_len = 48usize; // 3 blocks
        let x = 16usize; // FP8 16B pack

        let k_raw: Vec<f32> = (0..seq_len * kv_heads * head_dim)
            .map(|i| (((i * 7 + 1) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let v_raw: Vec<f32> = (0..seq_len * kv_heads * head_dim)
            .map(|i| (((i * 11 + 3) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let k_t = Tensor::from_vec(k_raw.clone(), (seq_len, kv_heads, head_dim), &dev)?
            .to_dtype(DType::F16)?;
        let v_t = Tensor::from_vec(v_raw.clone(), (seq_len, kv_heads, head_dim), &dev)?
            .to_dtype(DType::F16)?;
        let mut k_cache = Tensor::zeros(
            (num_blocks, kv_heads, head_dim / x, block_size, x),
            DType::F8E4M3,
            &dev,
        )?;
        let mut v_cache = Tensor::zeros(
            (num_blocks, kv_heads, head_dim, block_size),
            DType::F8E4M3,
            &dev,
        )?;
        let k_scale = Tensor::from_vec(vec![0.02f32], (1,), &dev)?;
        let v_scale = Tensor::from_vec(vec![0.02f32], (1,), &dev)?;

        // Map logical blocks [0, 1, 2] -> physical blocks [4, 1, 5]
        let phys_blocks = [4u32, 1u32, 5u32];
        let mut slots = Vec::with_capacity(seq_len);
        for tok in 0..seq_len {
            slots.push(
                (phys_blocks[tok / block_size] as usize * block_size + tok % block_size) as i64,
            );
        }
        let slot_mapping = Tensor::from_vec(slots, (seq_len,), &dev)?;
        hanzo_paged_attn::reshape_and_cache(
            &k_t,
            &v_t,
            Some(&k_scale),
            Some(&v_scale),
            &mut k_cache,
            &mut v_cache,
            &slot_mapping,
        )?;

        // 1. Test try_qsa_sparse_prefill_paged_rocm with F8E4M3 + dense causal prefix (top_groups=None)
        let sparse_n = 4usize;
        let pos_start = seq_len - sparse_n;
        let q_raw: Vec<f32> = (0..heads * sparse_n * head_dim)
            .map(|i| (((i * 5 + 2) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let q_t = Tensor::from_vec(q_raw.clone(), (heads, sparse_n, head_dim), &dev)?
            .to_dtype(DType::F16)?;
        let bt = Tensor::from_vec(phys_blocks.to_vec(), (3,), &dev)?;
        let out = try_qsa_sparse_prefill_paged_rocm(
            &q_t,
            &k_cache,
            &v_cache,
            Some(&k_scale),
            Some(&v_scale),
            &bt,
            block_size,
            false,
            None,
            1,
            pos_start,
        )?
        .expect("FP8 paged QSA prefill should dispatch on ROCm");
        let out_got = out
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        // Reference causal attention in F32
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let fold = heads / kv_heads;
        let mut out_ref = vec![0.0f32; heads * sparse_n * head_dim];
        for h in 0..heads {
            let kvh = h / fold;
            for qi in 0..sparse_n {
                let q_pos = pos_start + qi;
                let mut scores = Vec::with_capacity(q_pos + 1);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=q_pos {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_raw[(h * sparse_n + qi) * head_dim + d]
                            * k_raw[(t * kv_heads + kvh) * head_dim + d];
                    }
                    let s = dot * attn_scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for t in 0..=q_pos {
                        acc += (scores[t] / sum_e) * v_raw[(t * kv_heads + kvh) * head_dim + d];
                    }
                    out_ref[(h * sparse_n + qi) * head_dim + d] = acc;
                }
            }
        }
        let max_qsa_err = out_got
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_qsa_err < 0.05,
            "rocm qsa fp8 paged prefill max_err={max_qsa_err}"
        );

        // 2. Test qsa_gather_batched_index_values_rocm on 1-head FP8 Standard index V cache
        let idx_dim = 64usize;
        let idx_seq = 32usize;
        let idx_k_raw: Vec<f32> = (0..idx_seq * idx_dim)
            .map(|i| (((i * 3 + 7) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let idx_v_raw: Vec<f32> = (0..idx_seq * idx_dim)
            .map(|i| (((i * 9 + 1) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let idx_kt =
            Tensor::from_vec(idx_k_raw, (idx_seq, 1, idx_dim), &dev)?.to_dtype(DType::F16)?;
        let idx_vt = Tensor::from_vec(idx_v_raw.clone(), (idx_seq, 1, idx_dim), &dev)?
            .to_dtype(DType::F16)?;
        let mut idx_kc = Tensor::zeros((4, 1, idx_dim / x, block_size, x), DType::F8E4M3, &dev)?;
        let mut idx_vc = Tensor::zeros((4, 1, idx_dim, block_size), DType::F8E4M3, &dev)?;
        let idx_phys = [2u32, 0u32];
        let idx_slots: Vec<i64> = (0..idx_seq)
            .map(|t| (idx_phys[t / block_size] as usize * block_size + t % block_size) as i64)
            .collect();
        let idx_slot_map = Tensor::from_vec(idx_slots, (idx_seq,), &dev)?;
        hanzo_paged_attn::reshape_and_cache(
            &idx_kt,
            &idx_vt,
            Some(&k_scale),
            Some(&v_scale),
            &mut idx_kc,
            &mut idx_vc,
            &idx_slot_map,
        )?;

        // Batch of 4 sequences: rows 0 & 2 active (close_mask=1.0), rows 1 & 3 masked (0.0)
        let batch_size = 4usize;
        let num_prior = 3usize;
        let table_stride = 2usize;
        let bt_batch = Tensor::from_vec(
            vec![2u32, 0, 2, 0, 2, 0, 2, 0],
            (batch_size, table_stride),
            &dev,
        )?;
        let prior_tokens = Tensor::from_vec(
            vec![0u32, 15, 16, 5, 6, 7, 17, 25, 31, 1, 2, 3],
            (batch_size, num_prior),
            &dev,
        )?;
        let close_mask = Tensor::from_vec(vec![1.0f32, 0.0, 1.0, 0.0], (batch_size,), &dev)?;
        let gathered = qsa_gather_batched_index_values_rocm(
            &idx_vc,
            Some(&v_scale),
            &bt_batch,
            &prior_tokens,
            &close_mask,
            idx_dim,
            block_size,
            table_stride,
            false,
            DType::F32,
        )?;
        let gathered_got = gathered
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut max_gather_err = 0.0f32;
        let pt_vals = [0usize, 15, 16, 5, 6, 7, 17, 25, 31, 1, 2, 3];
        let cm_vals = [1.0f32, 0.0, 1.0, 0.0];
        for b in 0..batch_size {
            for p in 0..num_prior {
                let tok = pt_vals[b * num_prior + p];
                for d in 0..idx_dim {
                    let expected = if cm_vals[b] == 0.0 {
                        0.0
                    } else {
                        idx_v_raw[tok * idx_dim + d]
                    };
                    let got = gathered_got[(b * num_prior + p) * idx_dim + d];
                    max_gather_err = max_gather_err.max((got - expected).abs());
                }
            }
        }
        eprintln!(
            "rocm qsa fp8 parity: sparse_prefill_err={max_qsa_err:.5} batched_gather_err={max_gather_err:.5}"
        );
        assert!(
            max_gather_err < 0.04,
            "rocm qsa batched fp8 index gather max_err={max_gather_err}"
        );
        Ok(())
    }
}
