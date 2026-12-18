//! Fused CUDA Hyper-Connection decode mixer for unquantized BF16/F16/F32 weights.
//!
//! Cuts 6–8 unfused CUDA launches per branch (`combine_gated` + `hyper_rms_norm` +
//! `down_inject` GEMV + `split_silu_inj` + `up` GEMV + `hyper_mean`) down to 2 fused
//! launches (`hc_ndn_unquant` + `hc_u2_unquant`), matching Metal's `apply_deferred`
//! and sharing a persistent fixed-address per-(device, stream) scratch buffer for
//! `(xn_buf, parts_buf)` so CUDA decode graph capture emits zero intermediate alloc nodes.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "cuda")]
use half::{bf16, f16};
#[cfg(feature = "cuda")]
use hanzo_ml::cuda::cudarc::driver::sys::CUstreamCaptureStatus;
#[cfg(feature = "cuda")]
use hanzo_ml::cuda::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
#[cfg(feature = "cuda")]
use hanzo_ml::{CudaDevice, CudaStorage, DType, Result, Shape, Storage, Tensor};

#[cfg(feature = "cuda")]
use crate::utils::{get_cuda_device, slice_ptr};

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_hc_fused_decode_bf16(
        x: *const c_void,
        norm_w: *const f32,
        w_down: *const c_void,
        w_up: *const c_void,
        prev_y: *const c_void,
        prev_gate: *const c_void,
        x_out: *mut c_void,
        xn_buf: *mut c_void,
        parts_buf: *mut f32,
        u_out: *mut c_void,
        inj_gate_out: *mut c_void,
        num_tokens: i32,
        n_streams: i32,
        hidden: i32,
        rank: i32,
        has_inj: i32,
        eps: f32,
        stream: *mut c_void,
    );

    fn launch_hc_fused_decode_f16(
        x: *const c_void,
        norm_w: *const f32,
        w_down: *const c_void,
        w_up: *const c_void,
        prev_y: *const c_void,
        prev_gate: *const c_void,
        x_out: *mut c_void,
        xn_buf: *mut c_void,
        parts_buf: *mut f32,
        u_out: *mut c_void,
        inj_gate_out: *mut c_void,
        num_tokens: i32,
        n_streams: i32,
        hidden: i32,
        rank: i32,
        has_inj: i32,
        eps: f32,
        stream: *mut c_void,
    );

    fn launch_hc_fused_decode_f32(
        x: *const c_void,
        norm_w: *const f32,
        w_down: *const c_void,
        w_up: *const c_void,
        prev_y: *const c_void,
        prev_gate: *const c_void,
        x_out: *mut c_void,
        xn_buf: *mut c_void,
        parts_buf: *mut f32,
        u_out: *mut c_void,
        inj_gate_out: *mut c_void,
        num_tokens: i32,
        n_streams: i32,
        hidden: i32,
        rank: i32,
        has_inj: i32,
        eps: f32,
        stream: *mut c_void,
    );
}

/// Default persistent scratch capacity per `(ordinal, stream)`: 1 MiB covers up to
/// `B=8, N=4, H=4096, rank=512` in F32 with zero graph-capture allocations.
#[cfg(feature = "cuda")]
const HC_SCRATCH_DEFAULT_BYTES: usize = 1024 * 1024;

#[cfg(feature = "cuda")]
#[derive(Default)]
struct HcStreamScratch {
    buf: Option<CudaSlice<u8>>,
    pinned: bool,
    retired_pinned: Vec<CudaSlice<u8>>,
}

#[cfg(feature = "cuda")]
fn hc_scratch_cache() -> &'static Mutex<HashMap<(usize, usize), HcStreamScratch>> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), HcStreamScratch>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(feature = "cuda")]
fn with_hc_scratch<R>(
    dev: &CudaDevice,
    need_bytes: usize,
    capturing: bool,
    f: impl FnOnce(u64) -> Result<R>,
) -> Result<R> {
    let key = (
        dev.cuda_stream().context().ordinal(),
        dev.cuda_stream().cu_stream() as usize,
    );
    let stream = dev.cuda_stream();
    let mut cache = hc_scratch_cache()
        .lock()
        .expect("cuda hc fused scratch cache poisoned");
    let entry = cache.entry(key).or_default();
    if entry.buf.as_ref().is_some_and(|b| b.len() >= need_bytes) {
        if capturing {
            entry.pinned = true;
        }
        let buf = entry.buf.as_ref().expect("scratch present");
        let (ptr, _guard) = buf.device_ptr(&stream);
        return f(ptr);
    }
    if capturing {
        drop(cache);
        let tmp = unsafe { dev.alloc::<u8>(need_bytes)? };
        let (ptr, _guard) = tmp.device_ptr(&stream);
        return f(ptr);
    }
    let alloc_bytes = need_bytes.max(HC_SCRATCH_DEFAULT_BYTES);
    let new_buf = unsafe { dev.alloc::<u8>(alloc_bytes)? };
    if let Some(old) = entry.buf.replace(new_buf) {
        if entry.pinned {
            entry.retired_pinned.push(old);
        }
    }
    entry.pinned = false;
    let buf = entry.buf.as_ref().expect("scratch just inserted");
    let (ptr, _guard) = buf.device_ptr(&stream);
    f(ptr)
}

#[cfg(feature = "cuda")]
fn hc_cuda_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_HC_CUDA_FUSED")
            .map(|v| !matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"))
            .unwrap_or(true)
    })
}

/// Fused CUDA Hyper-Connection decode mixer (`hc_ndn_unquant` + `hc_u2_unquant`).
///
/// Supports unquantized `BF16`, `F16`, and `F32` weights (`w_down`: `[rank + (has_inj ? n : 0), n * h]`,
/// `w_up`: `[n * h, rank]`) for small decode batches (`b * s <= 8`).
///
/// Returns `Ok(Some((mixed_u, inj_gate_opt, updated_x_opt)))`, or `Ok(None)` when outside the
/// fast contract (allowing the caller to fall back cleanly).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn cuda_hc_fused_decode_unquant(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    w_down: &Tensor,
    w_up: &Tensor,
    has_inj: bool,
    pending: Option<(&Tensor, &Tensor)>,
) -> Result<Option<(Tensor, Option<Tensor>, Option<Tensor>)>> {
    if !hc_cuda_fused_enabled() || !x.device().is_cuda() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32)
        || w_down.dtype() != dtype
        || w_up.dtype() != dtype
        || !w_down.device().same_device(x.device())
        || !w_up.device().same_device(x.device())
        || !norm_weight.device().same_device(x.device())
    {
        return Ok(None);
    }
    let (b, s, n, h) = x.dims4()?;
    let num_tokens = b * s;
    let align = if dtype == DType::F32 { 4 } else { 8 };
    // Dynamic SMEM is `h * sizeof(T)` bytes; cap at 48 KiB default SMEM limit.
    if num_tokens == 0
        || num_tokens > 8
        || n == 0
        || n > 8
        || h == 0
        || !h.is_multiple_of(align)
        || h * dtype.size_in_bytes() > 48 * 1024
    {
        return Ok(None);
    }
    let (down_rows, down_cols) = w_down.dims2()?;
    let (up_rows, rank) = w_up.dims2()?;
    let expected_down_rows = rank + if has_inj { n } else { 0 };
    if down_cols != n * h
        || up_rows != n * h
        || down_rows != expected_down_rows
        || rank == 0
        || !rank.is_multiple_of(align)
        || rank * dtype.size_in_bytes() > 48 * 1024
    {
        return Ok(None);
    }
    if norm_weight.dims() != [n, h] {
        return Ok(None);
    }

    let dev = get_cuda_device(x)?;
    if dtype == DType::BF16 && crate::dispatch::gpu_caps(dev).major < 8 {
        return Ok(None);
    }

    let x_c = x.contiguous()?;
    let w_norm_f32 = if norm_weight.dtype() == DType::F32 {
        norm_weight.contiguous()?
    } else {
        norm_weight.to_dtype(DType::F32)?.contiguous()?
    };
    let wd_c = w_down.contiguous()?;
    let wu_c = w_up.contiguous()?;
    let pend_c = if let Some((py, pg)) = pending {
        if py.dims3()? != (b, s, h) || pg.dims3()? != (b, s, n) {
            return Ok(None);
        }
        let py_c = if py.dtype() == dtype {
            py.contiguous()?
        } else {
            py.to_dtype(dtype)?.contiguous()?
        };
        let pg_c = if pg.dtype() == dtype {
            pg.contiguous()?
        } else {
            pg.to_dtype(dtype)?.contiguous()?
        };
        Some((py_c, pg_c))
    } else {
        None
    };

    let xn_bytes = num_tokens * n * h * dtype.size_in_bytes();
    let xn_aligned = (xn_bytes + 255) & !255;
    let parts_bytes = num_tokens * n * down_rows * std::mem::size_of::<f32>();
    let scratch_bytes = xn_aligned + parts_bytes;

    let capturing = matches!(
        dev.cuda_stream().capture_status(),
        Ok(status) if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    );

    let (nw_s, nw_l) = w_norm_f32.storage_and_layout();
    let Storage::Cuda(nw_s) = &*nw_s else {
        return Ok(None);
    };
    let (nw_ptr, _nw_g) = slice_ptr(nw_s.as_cuda_slice::<f32>()?, nw_l.start_offset());

    let stream = dev.cuda_stream();
    let raw_stream = stream.cu_stream() as *mut c_void;

    macro_rules! dispatch_typed {
        ($ty:ty, $launcher:ident) => {{
            let (x_s, x_l) = x_c.storage_and_layout();
            let (wd_s, wd_l) = wd_c.storage_and_layout();
            let (wu_s, wu_l) = wu_c.storage_and_layout();
            let (Storage::Cuda(x_s), Storage::Cuda(wd_s), Storage::Cuda(wu_s)) =
                (&*x_s, &*wd_s, &*wu_s)
            else {
                return Ok(None);
            };
            let (x_ptr, _xg) = slice_ptr(x_s.as_cuda_slice::<$ty>()?, x_l.start_offset());
            let (wd_ptr, _wdg) = slice_ptr(wd_s.as_cuda_slice::<$ty>()?, wd_l.start_offset());
            let (wu_ptr, _wug) = slice_ptr(wu_s.as_cuda_slice::<$ty>()?, wu_l.start_offset());

            let py_sl = pend_c.as_ref().map(|(py, _)| py.storage_and_layout());
            let pg_sl = pend_c.as_ref().map(|(_, pg)| pg.storage_and_layout());
            let (py_ptr, _pyg) = if let Some((ref st, lo)) = py_sl {
                let Storage::Cuda(cs) = &**st else {
                    return Ok(None);
                };
                let (p, g) = slice_ptr(cs.as_cuda_slice::<$ty>()?, lo.start_offset());
                (p as *const c_void, Some(g))
            } else {
                (std::ptr::null(), None)
            };
            let (pg_ptr, _pgg) = if let Some((ref st, lo)) = pg_sl {
                let Storage::Cuda(cs) = &**st else {
                    return Ok(None);
                };
                let (p, g) = slice_ptr(cs.as_cuda_slice::<$ty>()?, lo.start_offset());
                (p as *const c_void, Some(g))
            } else {
                (std::ptr::null(), None)
            };

            let mut u_buf = unsafe { dev.alloc::<$ty>(num_tokens * h)? };
            let mut x_out_buf = if pend_c.is_some() {
                Some(unsafe { dev.alloc::<$ty>(num_tokens * n * h)? })
            } else {
                None
            };
            let mut inj_buf = if has_inj {
                Some(unsafe { dev.alloc::<$ty>(num_tokens * n)? })
            } else {
                None
            };

            with_hc_scratch(dev, scratch_bytes, capturing, |scratch_base| {
                let xn_ptr = scratch_base as *mut c_void;
                let parts_ptr = (scratch_base + xn_aligned as u64) as *mut f32;
                let (u_ptr, _ug) = u_buf.device_ptr_mut(&stream);
                let (x_out_ptr, _xog) = match x_out_buf.as_mut() {
                    Some(buf) => {
                        let (p, g) = buf.device_ptr_mut(&stream);
                        (p as *mut c_void, Some(g))
                    }
                    None => (std::ptr::null_mut(), None),
                };
                let (inj_ptr, _ig) = match inj_buf.as_mut() {
                    Some(buf) => {
                        let (p, g) = buf.device_ptr_mut(&stream);
                        (p as *mut c_void, Some(g))
                    }
                    None => (std::ptr::null_mut(), None),
                };
                unsafe {
                    $launcher(
                        x_ptr as *const c_void,
                        nw_ptr as *const f32,
                        wd_ptr as *const c_void,
                        wu_ptr as *const c_void,
                        py_ptr,
                        pg_ptr,
                        x_out_ptr,
                        xn_ptr,
                        parts_ptr,
                        u_ptr as *mut c_void,
                        inj_ptr,
                        num_tokens as i32,
                        n as i32,
                        h as i32,
                        rank as i32,
                        i32::from(has_inj),
                        eps,
                        raw_stream,
                    );
                }
                Ok(())
            })?;

            let u_tensor = Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(u_buf, dev.clone())),
                Shape::from((b, s, h)),
            ));
            let inj_tensor = inj_buf.map(|buf| {
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
                    Shape::from((b, s, n)),
                ))
            });
            let x_out_tensor = x_out_buf.map(|buf| {
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
                    Shape::from((b, s, n, h)),
                ))
            });
            Ok(Some((u_tensor, inj_tensor, x_out_tensor)))
        }};
    }

    match dtype {
        DType::BF16 => dispatch_typed!(bf16, launch_hc_fused_decode_bf16),
        DType::F16 => dispatch_typed!(f16, launch_hc_fused_decode_f16),
        DType::F32 => dispatch_typed!(f32, launch_hc_fused_decode_f32),
        _ => Ok(None),
    }
}
