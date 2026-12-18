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
use std::sync::{Mutex, OnceLock};

use hanzo_ml::backend::BackendDevice;
use hanzo_ml::rocm_backend::{RocmDevice, RocmStorage, RocmStorageSlice, SendSyncDeviceMemory};
use hanzo_ml::{DType, Device, DeviceLocation, Layout, Result, Storage, Tensor};

pub(crate) const WY_CHUNK: usize = 16;
const WY_DIM: usize = 128;
const WY_REC_FLOATS: usize = 580; // 256 (Tb) + 256 (D) + 36 (gates) + 16 (inv_q) + 16 (inv_k)

extern "C" {
    fn chunked_wy_gdn_recurrence_rocm(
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

    fn chunked_wy_gdn_recurrence_native_rocm(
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

    fn chunked_wy_gdn_mixer_prefill_rocm(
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
        chunked_wy_gdn_recurrence_rocm(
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
        chunked_wy_gdn_recurrence_native_rocm(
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
        chunked_wy_gdn_mixer_prefill_rocm(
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
