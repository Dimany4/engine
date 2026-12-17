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
}

fn rocm_ptr_at(storage: &Storage, layout: &Layout) -> Result<*const c_void> {
    let Storage::Rocm(rs) = storage else {
        hanzo_ml::bail!("QSA ROCm kernel expected ROCm tensor");
    };
    let off = layout.start_offset();
    let ptr = match &rs.slice {
        RocmStorageSlice::BF16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::F16(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::U32(m) => unsafe { m.offset_ptr(off) },
        RocmStorageSlice::I32(m) => unsafe { m.offset_ptr(off) },
        other => hanzo_ml::bail!("QSA ROCm kernel unsupported slice dtype {:?}", other.dtype()),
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
/// Supports both:
/// - Standard PagedAttention (`is_hnd == false`):
///   `k_cache`: `[num_blocks, kv_heads, chunks, block_size, x]` (`chunks * x == 256`),
///   `v_cache`: `[num_blocks, kv_heads, 256, block_size]`.
/// - HND PagedAttention (`is_hnd == true`):
///   `k_cache`, `v_cache`: `[num_blocks, kv_heads, block_size, 256]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_sparse_prefill_paged_rocm(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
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
    if !matches!(dtype, DType::BF16 | DType::F16)
        || k_cache.dtype() != dtype
        || v_cache.dtype() != dtype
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
        if kb != vb || kh != vh || kbs != block_size || vbs != block_size || khd != 256 || vhd != 256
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

    let tg_guard = tg_owned.as_ref().map(|t| t.storage_and_layout());
    let tg_ptr = match &tg_guard {
        Some((s, l)) => rocm_ptr_at(s, l)? as *const u32,
        None => std::ptr::null(),
    };

    let stream = dev.stream().as_raw() as i64;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let status = unsafe {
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
    };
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
