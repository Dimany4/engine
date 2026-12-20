//! 2-stage Chunked WY GDN prefill wrapper for ROCm/HIP (`chunk=16`, `K=128`, `V=128`).
//!
//! Dispatches `src/rocm/gdn.hip.cpp` on `Device::Rocm`:
//! - `chunked_wy_gdn_recurrence_rocm`: head-major `[BH, S, 128]` (`q` pre-scaled)
//! - `chunked_wy_gdn_recurrence_native_rocm`: layout-native `[B, S, H, 128]` (`q` unscaled)
//! - `chunked_wy_gdn_mixer_prefill_rocm`: fused `QGatedDeltaNet` mixer prefill directly over
//!   `mixed_qkv` `[B, S, (2*hk + hv)*128]` + raw `a, b, z` (L2-norm + gating + WY scan + gated
//!   RMSNorm with zero intermediate tensors).
//!
//! Controlled by `HANZO_GDN_ROCM_WY=0` to revert to the sequential `gdn_mixer_rocm`/`gdn_scan_rocm`.

#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use half::{bf16, f16};
use hanzo_ml::backend::BackendDevice;
use hanzo_ml::rocm_backend::{RocmDevice, RocmStorage, RocmStorageSlice, SendSyncDeviceMemory};
use hanzo_ml::{DType, Device, DeviceLocation, Layout, Result, Storage, Tensor};

pub(crate) const WY_CHUNK: usize = 16;
const WY_DIM: usize = 128;
const WY_REC_FLOATS: usize = 580; // 256 (Tb) + 256 (D) + 36 (gates) + 16 (inv_q) + 16 (inv_k)

mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub(super) fn chunked_wy_gdn_recurrence_rocm(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            scratch: *mut f32,
            state: *mut f32,
            output: *mut f32,
            bh: i32,
            seq_len: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn chunked_wy_gdn_recurrence_native_rocm(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            scratch: *mut f32,
            state: *mut f32,
            output: *mut f32,
            batch: i32,
            num_heads: i32,
            seq_len: i32,
            qscale: f32,
            stream: i64,
        ) -> i32;

        pub(super) fn chunked_wy_gdn_mixer_prefill_rocm(
            qkv: *const f32,
            a: *const f32,
            bgate: *const f32,
            z: *const f32,
            a_coef: *const f32,
            dt_bias: *const f32,
            norm_w: *const f32,
            scratch: *mut f32,
            state: *mut f32,
            output: *mut f32,
            batch: i32,
            seq_len: i32,
            hk: i32,
            hv: i32,
            eps: f32,
            sigmoid_gate: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn causal_conv1d_update_indexed_rocm(
            x: *const c_void,
            weight: *const c_void,
            conv_state_pool: *mut c_void,
            slot_ids: *const u32,
            output: *mut c_void,
            batch_size: i32,
            pool_cap: i32,
            conv_dim: i32,
            kernel_size: i32,
            dtype: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn gdn_decode_mixer_128_indexed_rocm(
            mixed_qkv: *const f32,
            a_in: *const f32,
            b_in: *const f32,
            z_in: *const f32,
            neg_exp_a: *const f32,
            dt_bias: *const f32,
            norm_w: *const f32,
            state_pool: *mut f32,
            slot_ids: *const u32,
            out: *mut c_void,
            batch_size: i32,
            pool_cap: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            eps: f32,
            use_sigmoid: i32,
            out_dtype: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn scatter_rows_indexed_rocm(
            src: *const c_void,
            dst_pool: *mut c_void,
            slot_ids: *const u32,
            batch_size: i32,
            pool_cap: i32,
            row_elems: usize,
            elem_bytes: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Returns whether ROCm Chunked WY GDN prefill is enabled (default: `true`; set
/// `HANZO_GDN_ROCM_WY=0` to force the sequential fallback).
pub(crate) fn rocm_wy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_GDN_ROCM_WY")
            .map(|v| v != "0" && v != "false")
            .unwrap_or(true)
    })
}

/// Stream-keyed reusable scratch buffer for 2-stage ROCm Chunked WY GDN prefill.
///
/// Keyed by `(gpu_id, hip_stream)` so consecutive launches on the same HIP stream execute
/// strictly FIFO and reuse the buffer with zero per-layer `hipMalloc` overhead.
fn with_wy_scratch<F>(dev: &RocmDevice, stream: i64, needed_floats: usize, launch: F) -> Result<i32>
where
    F: FnOnce(*mut f32) -> i32,
{
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), SendSyncDeviceMemory<f32>>>> =
        OnceLock::new();
    let map_lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_lock
        .lock()
        .map_err(|e| hanzo_ml::Error::Msg(format!("rocm gdn wy scratch lock poisoned: {e}")))?;
    let gpu_id = match dev.location() {
        DeviceLocation::Rocm { gpu_id } => gpu_id,
        _ => 0,
    };
    let key = (gpu_id, stream as usize);
    let needs_alloc = match guard.get(&key) {
        Some(buf) => buf.count() < needed_floats,
        None => true,
    };
    if needs_alloc {
        // Synchronize before dropping an undersized buffer that may still be in use on this stream.
        if guard.contains_key(&key) {
            dev.synchronize()?;
        }
        let buf = dev.alloc::<f32>(needed_floats)?;
        guard.insert(key, buf);
    }
    let buf = guard.get(&key).expect("rocm wy scratch present");
    let ptr = buf.as_ptr() as *mut f32;
    Ok(launch(ptr))
}

fn rocm_f32_ptr_at(storage: &Storage, layout: &Layout, name: &str) -> Result<*mut f32> {
    let Storage::Rocm(rs) = storage else {
        hanzo_ml::bail!("rocm gdn wy: {name} must be a ROCm tensor");
    };
    let off = layout.start_offset();
    match &rs.slice {
        RocmStorageSlice::F32(m) => Ok(unsafe { m.offset_ptr(off) } as *mut f32),
        other => hanzo_ml::bail!(
            "rocm gdn wy: {name} expected F32 ROCm storage, got {:?}",
            other.dtype()
        ),
    }
}

/// Ensure a tensor is contiguous F32 with 16-byte-aligned start offset for `float4` loads.
fn ensure_f32_vec4(t: &Tensor) -> Result<Tensor> {
    let t = if t.dtype() == DType::F32 {
        t.clone()
    } else {
        t.to_dtype(DType::F32)?
    };
    if t.is_contiguous() && t.layout().start_offset() % 4 == 0 {
        Ok(t)
    } else {
        // Copying into a fresh allocation guarantees start_offset == 0 (16B aligned).
        t.contiguous()?.copy()
    }
}

/// Head-major 2-stage ROCm Chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`).
///
/// - `q, k, v`: `[BH, S, 128]` F32 (`q` pre-scaled by `1/sqrt(128)`)
/// - `g, beta`: `[BH, S]` F32
/// - `state`: `[BH, 128, 128]` F32 (mutated in place)
/// - Returns `[BH, S, 128]` F32.
#[allow(dead_code)]
pub(crate) fn chunked_wy_gdn_recurrence_head_major(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let Device::Rocm(dev) = q.device() else {
        hanzo_ml::bail!("chunked_wy_gdn_recurrence_head_major: expected ROCm device");
    };
    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;
    if k_dim != WY_DIM || v_dim != WY_DIM || seq_len == 0 || bh == 0 {
        hanzo_ml::bail!(
            "chunked_wy_gdn_recurrence_head_major: unsupported dims bh={bh} seq={seq_len} k={k_dim} v={v_dim}"
        );
    }

    let q = ensure_f32_vec4(q)?;
    let k = ensure_f32_vec4(k)?;
    let v = ensure_f32_vec4(v)?;
    let g = g.to_dtype(DType::F32)?.contiguous()?;
    let beta = beta.to_dtype(DType::F32)?.contiguous()?;

    let out_mem = dev.alloc::<f32>(bh * seq_len * WY_DIM)?;
    let out_ptr = out_mem.as_ptr() as *mut f32;

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (gs, gl) = g.storage_and_layout();
    let (bs, bl) = beta.storage_and_layout();
    let (ss, sl) = state.storage_and_layout();

    let q_ptr = rocm_f32_ptr_at(&qs, ql, "q")? as *const f32;
    let k_ptr = rocm_f32_ptr_at(&ks, kl, "k")? as *const f32;
    let v_ptr = rocm_f32_ptr_at(&vs, vl, "v")? as *const f32;
    let g_ptr = rocm_f32_ptr_at(&gs, gl, "g")? as *const f32;
    let b_ptr = rocm_f32_ptr_at(&bs, bl, "beta")? as *const f32;
    let s_ptr = rocm_f32_ptr_at(&ss, sl, "state")?;

    let stream = dev.stream().as_raw() as i64;
    let num_chunks = seq_len.div_ceil(WY_CHUNK);
    let needed_floats = bh * num_chunks * WY_REC_FLOATS;

    let status = with_wy_scratch(dev, stream, needed_floats, |scratch_ptr| unsafe {
        ffi::chunked_wy_gdn_recurrence_rocm(
            q_ptr,
            k_ptr,
            v_ptr,
            g_ptr,
            b_ptr,
            scratch_ptr,
            s_ptr,
            out_ptr,
            bh as i32,
            seq_len as i32,
            stream,
        )
    })?;
    drop(qs);
    drop(ks);
    drop(vs);
    drop(gs);
    drop(bs);
    drop(ss);

    if status != 0 {
        hanzo_ml::bail!("chunked_wy_gdn_recurrence_rocm HIP launch failed with status {status}");
    }

    Ok(Tensor::from_storage(
        Storage::Rocm(RocmStorage {
            slice: RocmStorageSlice::F32(out_mem),
            device: dev.clone(),
        }),
        (bh, seq_len, WY_DIM),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Layout-native 2-stage ROCm Chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`).
///
/// Reads `q, k, v` directly in `[B, S, H, 128]` and `g, beta` in `[B, S, H]` with zero transpose
/// copies, scaling `q` by `1/sqrt(128)` inside the kernel. Updates `state` `[B*H, 128, 128]` in
/// place and returns `[B, S, H, 128]` F32.
pub(crate) fn chunked_wy_gdn_recurrence_native(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let Device::Rocm(dev) = q.device() else {
        hanzo_ml::bail!("chunked_wy_gdn_recurrence_native: expected ROCm device");
    };
    let (batch, seq_len, num_heads, k_dim) = q.dims4()?;
    let v_dim = v.dim(3)?;
    if k_dim != WY_DIM || v_dim != WY_DIM || seq_len == 0 || batch == 0 || num_heads == 0 {
        hanzo_ml::bail!(
            "chunked_wy_gdn_recurrence_native: unsupported dims b={batch} s={seq_len} h={num_heads} k={k_dim} v={v_dim}"
        );
    }

    let q = ensure_f32_vec4(q)?;
    let k = ensure_f32_vec4(k)?;
    let v = ensure_f32_vec4(v)?;
    let g = g.to_dtype(DType::F32)?.contiguous()?;
    let beta = beta.to_dtype(DType::F32)?.contiguous()?;

    let bh = batch * num_heads;
    let out_mem = dev.alloc::<f32>(batch * seq_len * num_heads * WY_DIM)?;
    let out_ptr = out_mem.as_ptr() as *mut f32;

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (gs, gl) = g.storage_and_layout();
    let (bs, bl) = beta.storage_and_layout();
    let (ss, sl) = state.storage_and_layout();

    let q_ptr = rocm_f32_ptr_at(&qs, ql, "q")? as *const f32;
    let k_ptr = rocm_f32_ptr_at(&ks, kl, "k")? as *const f32;
    let v_ptr = rocm_f32_ptr_at(&vs, vl, "v")? as *const f32;
    let g_ptr = rocm_f32_ptr_at(&gs, gl, "g")? as *const f32;
    let b_ptr = rocm_f32_ptr_at(&bs, bl, "beta")? as *const f32;
    let s_ptr = rocm_f32_ptr_at(&ss, sl, "state")?;

    let stream = dev.stream().as_raw() as i64;
    let qscale = 1.0f32 / (WY_DIM as f32).sqrt();
    let num_chunks = seq_len.div_ceil(WY_CHUNK);
    let needed_floats = bh * num_chunks * WY_REC_FLOATS;

    let status = with_wy_scratch(dev, stream, needed_floats, |scratch_ptr| unsafe {
        ffi::chunked_wy_gdn_recurrence_native_rocm(
            q_ptr,
            k_ptr,
            v_ptr,
            g_ptr,
            b_ptr,
            scratch_ptr,
            s_ptr,
            out_ptr,
            batch as i32,
            num_heads as i32,
            seq_len as i32,
            qscale,
            stream,
        )
    })?;
    drop(qs);
    drop(ks);
    drop(vs);
    drop(gs);
    drop(bs);
    drop(ss);

    if status != 0 {
        hanzo_ml::bail!(
            "chunked_wy_gdn_recurrence_native_rocm HIP launch failed with status {status}"
        );
    }

    Ok(Tensor::from_storage(
        Storage::Rocm(RocmStorage {
            slice: RocmStorageSlice::F32(out_mem),
            device: dev.clone(),
        }),
        (batch, seq_len, num_heads, WY_DIM),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Fused ROCm Chunked WY GDN mixer prefill (`seq_len >= 16`, `K=128`, `V=128`), matching the exact
/// contract of `hanzo_ml::rocm_backend::gdn_mixer_rocm`:
/// - `qkv`: `[batch, seq, (2*hk + hv)*128]` F32 (`q | k | v`, tiled K-heads `kh = h % hk`)
/// - `a`, `bgate`: `[batch, seq, hv]` F32
/// - `z`: `[batch, seq, hv*128]` F32
/// - `a_coef`, `dt_bias`: `[hv]` F32 (`a_coef = -exp(A_log)`)
/// - `norm_w`: `[128]` F32
/// - `state`: `[batch, hv, 128, 128]` F32 (mutated in place)
/// - Returns `[batch, seq, hv*128]` F32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_chunked_wy_gdn_mixer_prefill_rocm(
    qkv: &Tensor,
    a: &Tensor,
    bgate: &Tensor,
    z: &Tensor,
    a_coef: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state: &Tensor,
    hk: usize,
    eps: f32,
    sigmoid_gate: bool,
) -> Result<Option<Tensor>> {
    if !rocm_wy_enabled() {
        return Ok(None);
    }
    let Device::Rocm(dev) = qkv.device() else {
        return Ok(None);
    };
    let (batch, seq_len, width) = qkv.dims3()?;
    let hv = a.dim(2)?;
    if seq_len < WY_CHUNK
        || batch == 0
        || hk == 0
        || hv == 0
        || width != (2 * hk + hv) * WY_DIM
        || state.dims() != [batch, hv, WY_DIM, WY_DIM]
        || state.dtype() != DType::F32
        || !state.is_contiguous()
        || bgate.dims() != a.dims()
        || z.dims() != [batch, seq_len, hv * WY_DIM]
        || a_coef.dims() != [hv]
        || dt_bias.dims() != [hv]
        || norm_w.dims() != [WY_DIM]
    {
        return Ok(None);
    }

    let qkv = ensure_f32_vec4(qkv)?;
    let a = a.to_dtype(DType::F32)?.contiguous()?;
    let bgate = bgate.to_dtype(DType::F32)?.contiguous()?;
    let z = ensure_f32_vec4(z)?;
    let a_coef = a_coef.to_dtype(DType::F32)?.contiguous()?;
    let dt_bias = dt_bias.to_dtype(DType::F32)?.contiguous()?;
    let norm_w = ensure_f32_vec4(norm_w)?;

    let bh = batch * hv;
    let out_mem = dev.alloc::<f32>(batch * seq_len * hv * WY_DIM)?;
    let out_ptr = out_mem.as_ptr() as *mut f32;

    let (qkv_s, qkv_l) = qkv.storage_and_layout();
    let (a_s, a_l) = a.storage_and_layout();
    let (b_s, b_l) = bgate.storage_and_layout();
    let (z_s, z_l) = z.storage_and_layout();
    let (ac_s, ac_l) = a_coef.storage_and_layout();
    let (dt_s, dt_l) = dt_bias.storage_and_layout();
    let (nw_s, nw_l) = norm_w.storage_and_layout();
    let (st_s, st_l) = state.storage_and_layout();

    let qkv_ptr = rocm_f32_ptr_at(&qkv_s, qkv_l, "qkv")? as *const f32;
    let a_ptr = rocm_f32_ptr_at(&a_s, a_l, "a")? as *const f32;
    let b_ptr = rocm_f32_ptr_at(&b_s, b_l, "bgate")? as *const f32;
    let z_ptr = rocm_f32_ptr_at(&z_s, z_l, "z")? as *const f32;
    let ac_ptr = rocm_f32_ptr_at(&ac_s, ac_l, "a_coef")? as *const f32;
    let dt_ptr = rocm_f32_ptr_at(&dt_s, dt_l, "dt_bias")? as *const f32;
    let nw_ptr = rocm_f32_ptr_at(&nw_s, nw_l, "norm_w")? as *const f32;
    let st_ptr = rocm_f32_ptr_at(&st_s, st_l, "state")?;

    let stream = dev.stream().as_raw() as i64;
    let num_chunks = seq_len.div_ceil(WY_CHUNK);
    let needed_floats = bh * num_chunks * WY_REC_FLOATS;

    let status = with_wy_scratch(dev, stream, needed_floats, |scratch_ptr| unsafe {
        ffi::chunked_wy_gdn_mixer_prefill_rocm(
            qkv_ptr,
            a_ptr,
            b_ptr,
            z_ptr,
            ac_ptr,
            dt_ptr,
            nw_ptr,
            scratch_ptr,
            st_ptr,
            out_ptr,
            batch as i32,
            seq_len as i32,
            hk as i32,
            hv as i32,
            eps,
            i32::from(sigmoid_gate),
            stream,
        )
    })?;
    drop(qkv_s);
    drop(a_s);
    drop(b_s);
    drop(z_s);
    drop(ac_s);
    drop(dt_s);
    drop(nw_s);
    drop(st_s);

    if status != 0 {
        hanzo_ml::bail!("chunked_wy_gdn_mixer_prefill_rocm HIP launch failed with status {status}");
    }

    Ok(Some(Tensor::from_storage(
        Storage::Rocm(RocmStorage {
            slice: RocmStorageSlice::F32(out_mem),
            device: dev.clone(),
        }),
        (batch, seq_len, hv * WY_DIM),
        hanzo_ml::op::BackpropOp::none(),
        false,
    )))
}

fn rocm_any_ptr_at(storage: &Storage, layout: &Layout, name: &str) -> Result<*mut c_void> {
    let Storage::Rocm(rs) = storage else {
        hanzo_ml::bail!("rocm gdn indexed: {name} must be a ROCm tensor");
    };
    let off = layout.start_offset();
    match &rs.slice {
        RocmStorageSlice::F16(m) => Ok(unsafe { m.offset_ptr(off) } as *mut c_void),
        RocmStorageSlice::BF16(m) => Ok(unsafe { m.offset_ptr(off) } as *mut c_void),
        RocmStorageSlice::F32(m) => Ok(unsafe { m.offset_ptr(off) } as *mut c_void),
        RocmStorageSlice::U32(m) => Ok(unsafe { m.offset_ptr(off) } as *mut c_void),
        RocmStorageSlice::I32(m) => Ok(unsafe { m.offset_ptr(off) } as *mut c_void),
        other => hanzo_ml::bail!(
            "rocm gdn indexed: {name} unsupported dtype {:?}",
            other.dtype()
        ),
    }
}

/// In-place pool-indexed causal conv1d decode update on ROCm (`seq_len == 1`).
pub(crate) fn causal_conv1d_update_indexed_rocm(
    x: &Tensor,
    weight: &Tensor,
    conv_state_pool: &Tensor,
    slot_ids: &Tensor,
    kernel_size: usize,
) -> Result<Tensor> {
    let Device::Rocm(dev) = x.device() else {
        hanzo_ml::bail!("causal_conv1d_update_indexed_rocm: expected ROCm device");
    };
    let (batch_size, seq_len, conv_dim) = x.dims3()?;
    if seq_len != 1 {
        hanzo_ml::bail!("causal_conv1d_update_indexed_rocm expects seq_len=1, got {seq_len}");
    }
    let pool_cap = conv_state_pool.dim(0)?;
    let dtype = conv_state_pool.dtype();
    let dtype_code = match dtype {
        DType::F16 => 0i32,
        DType::BF16 => 1,
        DType::F32 => 2,
        dt => hanzo_ml::bail!("causal_conv1d_update_indexed_rocm unsupported dtype {dt:?}"),
    };
    let x = if x.dtype() == dtype {
        x.contiguous()?
    } else {
        x.to_dtype(dtype)?.contiguous()?
    };
    let weight = if weight.dtype() == dtype {
        weight.contiguous()?
    } else {
        weight.to_dtype(dtype)?.contiguous()?
    };
    let slot_ids = if slot_ids.dtype() == DType::U32 {
        slot_ids.contiguous()?
    } else {
        slot_ids.to_dtype(DType::U32)?.contiguous()?
    };

    let elems = batch_size * conv_dim;
    let out_storage = match dtype {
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

    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (cs, cl) = conv_state_pool.storage_and_layout();
    let (ss, sl) = slot_ids.storage_and_layout();
    let stream = dev.stream().as_raw() as i64;
    let status = unsafe {
        ffi::causal_conv1d_update_indexed_rocm(
            rocm_any_ptr_at(&xs, xl, "x")? as *const c_void,
            rocm_any_ptr_at(&ws, wl, "weight")? as *const c_void,
            rocm_any_ptr_at(&cs, cl, "conv_state_pool")?,
            rocm_any_ptr_at(&ss, sl, "slot_ids")? as *const u32,
            out_ptr,
            batch_size as i32,
            pool_cap as i32,
            conv_dim as i32,
            kernel_size as i32,
            dtype_code,
            stream,
        )
    };
    drop(xs);
    drop(ws);
    drop(cs);
    drop(ss);
    if status != 0 {
        hanzo_ml::bail!("causal_conv1d_update_indexed_rocm HIP launch failed with status {status}");
    }
    Ok(Tensor::from_storage(
        Storage::Rocm(out_storage),
        (batch_size, 1, conv_dim),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Fused in-place pool-indexed GDN single-token decode mixer (`K=128, V=128`) on ROCm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_decode_mixer_128_indexed_rocm(
    mixed_qkv: &Tensor,
    a_in: &Tensor,
    b_in: &Tensor,
    z_in: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state_pool: &mut Tensor,
    slot_ids: &Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    eps: f32,
    use_sigmoid: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    let Device::Rocm(dev) = mixed_qkv.device() else {
        hanzo_ml::bail!("gdn_decode_mixer_128_indexed_rocm: expected ROCm device");
    };
    let batch_size = mixed_qkv.dim(0)?;
    let pool_cap = state_pool.dim(0)?;
    let out_dtype_code = match out_dtype {
        DType::F16 => 0i32,
        DType::BF16 => 1,
        DType::F32 => 2,
        dt => hanzo_ml::bail!("gdn_decode_mixer_128_indexed_rocm unsupported out_dtype {dt:?}"),
    };
    let to_f32 = |t: &Tensor| -> Result<Tensor> {
        if t.dtype() == DType::F32 {
            t.contiguous()
        } else {
            t.to_dtype(DType::F32)?.contiguous()
        }
    };
    let qkv = to_f32(mixed_qkv)?;
    let a = to_f32(a_in)?;
    let b = to_f32(b_in)?;
    let z = to_f32(z_in)?;
    let neg_a = to_f32(neg_exp_a)?;
    let dtb = to_f32(dt_bias)?;
    let nw = to_f32(norm_w)?;
    let slots = if slot_ids.dtype() == DType::U32 {
        slot_ids.contiguous()?
    } else {
        slot_ids.to_dtype(DType::U32)?.contiguous()?
    };

    let elems = batch_size * num_v_heads * WY_DIM;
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

    let (qkv_s, qkv_l) = qkv.storage_and_layout();
    let (a_s, a_l) = a.storage_and_layout();
    let (b_s, b_l) = b.storage_and_layout();
    let (z_s, z_l) = z.storage_and_layout();
    let (na_s, na_l) = neg_a.storage_and_layout();
    let (dt_s, dt_l) = dtb.storage_and_layout();
    let (nw_s, nw_l) = nw.storage_and_layout();
    let (st_s, st_l) = state_pool.storage_and_layout();
    let (sl_s, sl_l) = slots.storage_and_layout();

    let stream = dev.stream().as_raw() as i64;
    let status = unsafe {
        ffi::gdn_decode_mixer_128_indexed_rocm(
            rocm_f32_ptr_at(&qkv_s, qkv_l, "mixed_qkv")? as *const f32,
            rocm_f32_ptr_at(&a_s, a_l, "a")? as *const f32,
            rocm_f32_ptr_at(&b_s, b_l, "b")? as *const f32,
            rocm_f32_ptr_at(&z_s, z_l, "z")? as *const f32,
            rocm_f32_ptr_at(&na_s, na_l, "neg_exp_a")? as *const f32,
            rocm_f32_ptr_at(&dt_s, dt_l, "dt_bias")? as *const f32,
            rocm_f32_ptr_at(&nw_s, nw_l, "norm_w")? as *const f32,
            rocm_f32_ptr_at(&st_s, st_l, "state_pool")?,
            rocm_any_ptr_at(&sl_s, sl_l, "slot_ids")? as *const u32,
            out_ptr,
            batch_size as i32,
            pool_cap as i32,
            num_k_heads as i32,
            num_v_heads as i32,
            eps,
            i32::from(use_sigmoid),
            out_dtype_code,
            stream,
        )
    };
    drop(qkv_s);
    drop(a_s);
    drop(b_s);
    drop(z_s);
    drop(na_s);
    drop(dt_s);
    drop(nw_s);
    drop(st_s);
    drop(sl_s);
    if status != 0 {
        hanzo_ml::bail!("gdn_decode_mixer_128_indexed_rocm HIP launch failed with status {status}");
    }
    Ok(Tensor::from_storage(
        Storage::Rocm(out_storage),
        (batch_size, 1, num_v_heads * WY_DIM),
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

/// Single-launch GPU-indexed dim-0 row scatter (`dst_pool[slot_ids[b]] = src[b]`) on ROCm.
pub(crate) fn scatter_rows_indexed_rocm(
    dst_pool: &mut Tensor,
    slot_ids: &Tensor,
    src: &Tensor,
) -> Result<()> {
    let Device::Rocm(dev) = dst_pool.device() else {
        hanzo_ml::bail!("scatter_rows_indexed_rocm: expected ROCm device");
    };
    let dtype = dst_pool.dtype();
    let pool_cap = dst_pool.dim(0)?;
    let batch_size = src.dim(0)?;
    if batch_size == 0 {
        return Ok(());
    }
    let row_elems = src.elem_count() / batch_size;
    if pool_cap == 0 || dst_pool.elem_count() / pool_cap != row_elems {
        hanzo_ml::bail!(
            "scatter_rows_indexed_rocm: row mismatch dst={:?} src={:?}",
            dst_pool.shape(),
            src.shape()
        );
    }
    let src = if src.dtype() == dtype {
        src.contiguous()?
    } else {
        src.to_dtype(dtype)?.contiguous()?
    };
    let slots = if slot_ids.dtype() == DType::U32 {
        slot_ids.contiguous()?
    } else {
        slot_ids.to_dtype(DType::U32)?.contiguous()?
    };
    let (src_s, src_l) = src.storage_and_layout();
    let (dst_s, dst_l) = dst_pool.storage_and_layout();
    let (sl_s, sl_l) = slots.storage_and_layout();
    let stream = dev.stream().as_raw() as i64;
    let status = unsafe {
        ffi::scatter_rows_indexed_rocm(
            rocm_any_ptr_at(&src_s, src_l, "src")? as *const c_void,
            rocm_any_ptr_at(&dst_s, dst_l, "dst_pool")?,
            rocm_any_ptr_at(&sl_s, sl_l, "slot_ids")? as *const u32,
            batch_size as i32,
            pool_cap as i32,
            row_elems,
            dtype.size_in_bytes() as i32,
            stream,
        )
    };
    drop(src_s);
    drop(dst_s);
    drop(sl_s);
    if status != 0 {
        hanzo_ml::bail!("scatter_rows_indexed_rocm HIP launch failed with status {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rocm_dev() -> Option<Device> {
        Device::new_rocm(0).ok()
    }

    #[test]
    fn rocm_indexed_conv1d_gdn_mixer_and_scatter_parity() -> Result<()> {
        let Some(dev) = rocm_dev() else {
            eprintln!("skipping: no ROCm GPU available");
            return Ok(());
        };
        let pool_cap = 10usize;
        let batch = 4usize;
        let slots: Vec<u32> = vec![7, 2, 9, 0];
        let slot_ids = Tensor::from_vec(slots.clone(), (batch,), &dev)?;

        // 1. Test scatter_rows_indexed_rocm (F32, non-contiguous slots inside pool_cap=10).
        let row_elems = 64usize;
        let mut pool_init = vec![-3.25f32; pool_cap * row_elems];
        let mut dst_pool = Tensor::from_vec(pool_init.clone(), (pool_cap, row_elems), &dev)?;
        let src_data: Vec<f32> = (0..batch * row_elems)
            .map(|i| (i as f32) * 0.125 - 1.5)
            .collect();
        let src = Tensor::from_vec(src_data.clone(), (batch, row_elems), &dev)?;
        scatter_rows_indexed_rocm(&mut dst_pool, &slot_ids, &src)?;
        let got_pool = dst_pool
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (b, &s) in slots.iter().enumerate() {
            pool_init[s as usize * row_elems..(s as usize + 1) * row_elems]
                .copy_from_slice(&src_data[b * row_elems..(b + 1) * row_elems]);
        }
        let max_scatter_err = got_pool
            .iter()
            .zip(&pool_init)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_scatter_err < 1e-6, "scatter max_err={max_scatter_err}");

        // 2. Test causal_conv1d_update_indexed_rocm (F32, kernel_size=4).
        let conv_dim = 32usize;
        let ks = 4usize;
        let mut conv_pool_host: Vec<f32> = (0..pool_cap * conv_dim * ks)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x_host: Vec<f32> = (0..batch * conv_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let w_host: Vec<f32> = (0..conv_dim * ks)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.08)
            .collect();
        let conv_pool = Tensor::from_vec(conv_pool_host.clone(), (pool_cap, conv_dim, ks), &dev)?;
        let x_t = Tensor::from_vec(x_host.clone(), (batch, 1, conv_dim), &dev)?;
        let w_t = Tensor::from_vec(w_host.clone(), (conv_dim, ks), &dev)?;
        let conv_out = causal_conv1d_update_indexed_rocm(&x_t, &w_t, &conv_pool, &slot_ids, ks)?;
        let conv_out_got = conv_out
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let conv_pool_got = conv_pool
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut conv_out_ref = vec![0.0f32; batch * conv_dim];
        for (b, &s) in slots.iter().enumerate() {
            for ch in 0..conv_dim {
                let base = (s as usize * conv_dim + ch) * ks;
                for k in 0..ks - 1 {
                    conv_pool_host[base + k] = conv_pool_host[base + k + 1];
                }
                conv_pool_host[base + ks - 1] = x_host[b * conv_dim + ch];
                let mut acc = 0.0f32;
                for k in 0..ks {
                    acc += conv_pool_host[base + k] * w_host[ch * ks + k];
                }
                conv_out_ref[b * conv_dim + ch] = acc / (1.0 + (-acc).exp());
            }
        }
        let max_conv_err = conv_out_got
            .iter()
            .zip(&conv_out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_conv_state_err = conv_pool_got
            .iter()
            .zip(&conv_pool_host)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_conv_err < 1e-5, "conv1d out max_err={max_conv_err}");
        assert!(
            max_conv_state_err < 1e-6,
            "conv1d state max_err={max_conv_state_err}"
        );

        // 3. Test gdn_decode_mixer_128_indexed_rocm (K=128, V=128, hk=2, hv=4, pool_cap=10).
        let hk = 2usize;
        let hv = 4usize;
        let key_dim = hk * 128;
        let val_dim = hv * 128;
        let qkv_w = 2 * key_dim + val_dim;
        let qkv_host: Vec<f32> = (0..batch * qkv_w)
            .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let a_host: Vec<f32> = (0..batch * hv)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.15)
            .collect();
        let b_host: Vec<f32> = (0..batch * hv)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.2)
            .collect();
        let z_host: Vec<f32> = (0..batch * val_dim)
            .map(|i| (((i * 5 + 1) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let neg_exp_a_host: Vec<f32> = (0..hv).map(|h| -0.15 - 0.05 * h as f32).collect();
        let dt_bias_host: Vec<f32> = (0..hv).map(|h| -0.5 + 0.1 * h as f32).collect();
        let norm_w_host: Vec<f32> = (0..128).map(|d| 0.8 + 0.002 * d as f32).collect();
        let mut st_pool_host: Vec<f32> = (0..pool_cap * hv * 128 * 128)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.01)
            .collect();

        let qkv_t = Tensor::from_vec(qkv_host.clone(), (batch, 1, qkv_w), &dev)?;
        let a_t = Tensor::from_vec(a_host.clone(), (batch, 1, hv), &dev)?;
        let b_t = Tensor::from_vec(b_host.clone(), (batch, 1, hv), &dev)?;
        let z_t = Tensor::from_vec(z_host.clone(), (batch, 1, val_dim), &dev)?;
        let neg_a_t = Tensor::from_vec(neg_exp_a_host.clone(), (hv,), &dev)?;
        let dt_t = Tensor::from_vec(dt_bias_host.clone(), (hv,), &dev)?;
        let nw_t = Tensor::from_vec(norm_w_host.clone(), (128,), &dev)?;
        let mut st_pool_t = Tensor::from_vec(st_pool_host.clone(), (pool_cap, hv, 128, 128), &dev)?;

        let eps = 1e-6f32;
        let out_t = gdn_decode_mixer_128_indexed_rocm(
            &qkv_t,
            &a_t,
            &b_t,
            &z_t,
            &neg_a_t,
            &dt_t,
            &nw_t,
            &mut st_pool_t,
            &slot_ids,
            hk,
            hv,
            eps,
            false,
            DType::F32,
        )?;
        let out_got = out_t
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let st_got = st_pool_t
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut out_ref = vec![0.0f32; batch * val_dim];
        for (b, &slot) in slots.iter().enumerate() {
            for vh in 0..hv {
                let kh = vh % hk;
                let qkv_base = b * qkv_w;
                let q_slice = &qkv_host[qkv_base + kh * 128..qkv_base + (kh + 1) * 128];
                let k_slice =
                    &qkv_host[qkv_base + key_dim + kh * 128..qkv_base + key_dim + (kh + 1) * 128];
                let v_slice = &qkv_host
                    [qkv_base + 2 * key_dim + vh * 128..qkv_base + 2 * key_dim + (vh + 1) * 128];
                let q_sq: f32 = q_slice.iter().map(|x| x * x).sum();
                let k_sq: f32 = k_slice.iter().map(|x| x * x).sum();
                let q_scale = 1.0 / (q_sq + 1e-6f32).sqrt() / (128.0f32).sqrt();
                let k_scale = 1.0 / (k_sq + 1e-6f32).sqrt();
                let qn: Vec<f32> = q_slice.iter().map(|x| x * q_scale).collect();
                let kn: Vec<f32> = k_slice.iter().map(|x| x * k_scale).collect();

                let gvh = b * hv + vh;
                let a_val = a_host[gvh] + dt_bias_host[vh];
                let sp = if a_val > 20.0 {
                    a_val
                } else {
                    a_val.exp().ln_1p()
                };
                let decay = (neg_exp_a_host[vh] * sp).exp();
                let beta = 1.0 / (1.0 + (-b_host[gvh]).exp());

                let st_base = (slot as usize * hv + vh) * 128 * 128;
                let mut y = [0.0f32; 128];
                for v_idx in 0..128 {
                    let mut kv_mem = 0.0f32;
                    for j in 0..128 {
                        let idx = st_base + j * 128 + v_idx;
                        st_pool_host[idx] *= decay;
                        kv_mem += st_pool_host[idx] * kn[j];
                    }
                    let delta = (v_slice[v_idx] - kv_mem) * beta;
                    let mut yv = 0.0f32;
                    for j in 0..128 {
                        let idx = st_base + j * 128 + v_idx;
                        st_pool_host[idx] += kn[j] * delta;
                        yv += st_pool_host[idx] * qn[j];
                    }
                    y[v_idx] = yv;
                }
                let y_sq: f32 = y.iter().map(|x| x * x).sum();
                let inv_rms = 1.0 / (y_sq / 128.0 + eps).sqrt();
                for v_idx in 0..128 {
                    let zv = z_host[gvh * 128 + v_idx];
                    let gate = zv / (1.0 + (-zv).exp());
                    out_ref[gvh * 128 + v_idx] = y[v_idx] * inv_rms * norm_w_host[v_idx] * gate;
                }
            }
        }
        let max_gdn_err = out_got
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_st_err = st_got
            .iter()
            .zip(&st_pool_host)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "rocm indexed gdn parity: scatter={max_scatter_err:.2e} conv={max_conv_err:.2e} gdn_out={max_gdn_err:.2e} gdn_state={max_st_err:.2e}"
        );
        assert!(max_gdn_err < 1e-4, "gdn out max_err={max_gdn_err}");
        assert!(max_st_err < 1e-4, "gdn state max_err={max_st_err}");
        Ok(())
    }
}
