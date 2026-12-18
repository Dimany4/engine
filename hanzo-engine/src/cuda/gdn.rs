#![allow(clippy::cast_possible_truncation)]

use hanzo_ml::{Result, Tensor};

#[cfg(feature = "cuda")]
use hanzo_ml::DType;

/// Stream-keyed reusable scratch buffer for 2-stage CUDA Chunked WY GDN prefill.
///
/// Keyed by `(device_ordinal, cu_stream)` so consecutive launches on the same CUDA stream
/// execute strictly FIFO and reuse the buffer with zero per-layer `cudaMalloc` overhead.
#[cfg(feature = "cuda")]
fn with_wy_scratch<F>(
    dev: &hanzo_ml::CudaDevice,
    stream: i64,
    needed_bytes: usize,
    launch: F,
) -> Result<()>
where
    F: FnOnce(*mut u8),
{
    use hanzo_ml::backend::BackendDevice;
    use hanzo_ml::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), CudaSlice<u8>>>> = OnceLock::new();
    let map_lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_lock
        .lock()
        .map_err(|e| hanzo_ml::Error::Msg(format!("gdn wy scratch lock poisoned: {e}")))?;
    let gpu_id = match dev.location() {
        hanzo_ml::DeviceLocation::Cuda { gpu_id } => gpu_id,
        _ => 0,
    };
    let key = (gpu_id, stream as usize);
    let needs_alloc = match guard.get(&key) {
        Some(buf) => buf.len() < needed_bytes,
        None => true,
    };
    if needs_alloc {
        // Synchronize before dropping an undersized buffer that may still be in use on this stream.
        if guard.contains_key(&key) {
            dev.synchronize()?;
        }
        let buf = unsafe { dev.alloc::<u8>(needed_bytes) }?;
        guard.insert(key, buf);
    }
    let buf = guard.get(&key).expect("scratch present");
    let ptr = buf.device_ptr(buf.stream()).0 as *mut u8;
    launch(ptr);
    Ok(())
}


/// CUDA-accelerated gated delta rule recurrence.
///
/// Inputs (all contiguous, f32):
///   q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
///   state: [BH, K, V] (mutated in place)
///
/// Returns: output [BH, S, V]
#[cfg(feature = "cuda")]
fn run_gated_delta_rule_recurrence_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    save_trail: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let dev = q.device().as_cuda_device()?;

    let (q_s, q_l) = q.storage_and_layout();
    let q_s = match &*q_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("q must be a cuda tensor"),
    };
    let q_offset = q_l.start_offset();

    let (k_s, k_l) = k.storage_and_layout();
    let k_s = match &*k_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("k must be a cuda tensor"),
    };
    let k_offset = k_l.start_offset();

    let (v_s, v_l) = v.storage_and_layout();
    let v_s = match &*v_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("v must be a cuda tensor"),
    };
    let v_offset = v_l.start_offset();

    let (g_s, g_l) = g.storage_and_layout();
    let g_s = match &*g_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("g must be a cuda tensor"),
    };
    let g_offset = g_l.start_offset();

    let (beta_s, beta_l) = beta.storage_and_layout();
    let beta_s = match &*beta_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("beta must be a cuda tensor"),
    };
    let beta_offset = beta_l.start_offset();

    let (state_s, state_l) = state.storage_and_layout();
    let state_s = match &*state_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("state must be a cuda tensor"),
    };
    let state_offset = state_l.start_offset();

    let output_buf = unsafe { dev.alloc::<f32>(bh * seq_len * v_dim) }?;
    let trail_buf = if save_trail {
        Some(unsafe { dev.alloc::<f32>(seq_len * bh * k_dim * v_dim) }?)
    } else {
        None
    };

    let stream = dev.cuda_stream().cu_stream() as i64;

    if let Some(ref t_buf) = trail_buf {
        unsafe {
            crate::cuda::ffi::gated_delta_rule_recurrence_with_trail(
                q_s.slice(q_offset..).device_ptr(q_s.stream()).0 as *const f32,
                k_s.slice(k_offset..).device_ptr(k_s.stream()).0 as *const f32,
                v_s.slice(v_offset..).device_ptr(v_s.stream()).0 as *const f32,
                g_s.slice(g_offset..).device_ptr(g_s.stream()).0 as *const f32,
                beta_s.slice(beta_offset..).device_ptr(beta_s.stream()).0 as *const f32,
                state_s.slice(state_offset..).device_ptr(state_s.stream()).0 as *mut f32,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                t_buf.device_ptr(t_buf.stream()).0 as *mut f32,
                bh as i32,
                seq_len as i32,
                k_dim as i32,
                v_dim as i32,
                stream,
            );
        }
    } else {
        unsafe {
            crate::cuda::ffi::gated_delta_rule_recurrence(
                q_s.slice(q_offset..).device_ptr(q_s.stream()).0 as *const f32,
                k_s.slice(k_offset..).device_ptr(k_s.stream()).0 as *const f32,
                v_s.slice(v_offset..).device_ptr(v_s.stream()).0 as *const f32,
                g_s.slice(g_offset..).device_ptr(g_s.stream()).0 as *const f32,
                beta_s.slice(beta_offset..).device_ptr(beta_s.stream()).0 as *const f32,
                state_s.slice(state_offset..).device_ptr(state_s.stream()).0 as *mut f32,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                bh as i32,
                seq_len as i32,
                k_dim as i32,
                v_dim as i32,
                stream,
            );
        }
    }

    let output_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
    let output_tensor = Tensor::from((
        hanzo_ml::Storage::Cuda(output_storage),
        (bh, seq_len, v_dim),
    ));
    let trail_tensor = trail_buf.map(|t_buf| {
        let trail_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(t_buf, dev.clone());
        Tensor::from((
            hanzo_ml::Storage::Cuda(trail_storage),
            (seq_len, bh, k_dim, v_dim),
        ))
    });
    Ok((output_tensor, trail_tensor))
}

#[cfg(feature = "cuda")]
pub fn gated_delta_rule_recurrence_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    Ok(run_gated_delta_rule_recurrence_cuda(q, k, v, g, beta, state, false)?.0)
}

#[cfg(feature = "cuda")]
pub fn gated_delta_rule_recurrence_with_trail_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<(Tensor, Tensor)> {
    let (out, trail) = run_gated_delta_rule_recurrence_cuda(q, k, v, g, beta, state, true)?;
    let trail = trail.ok_or_else(|| hanzo_ml::Error::msg("missing GDN trail tensor"))?;
    Ok((out, trail))
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn gated_delta_rule_recurrence_cuda(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
) -> Result<Tensor> {
    hanzo_ml::bail!("gated_delta_rule_recurrence_cuda requires the cuda feature")
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn gated_delta_rule_recurrence_with_trail_cuda(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
) -> Result<(Tensor, Tensor)> {
    hanzo_ml::bail!("gated_delta_rule_recurrence_with_trail_cuda requires the cuda feature")
}

/// CUDA-accelerated chunked gated delta rule recurrence (prefill optimization).
///
/// Processes prefill tokens in 64-token chunks instead of one at a time.
/// Same interface as `gated_delta_rule_recurrence_cuda`.
///
/// Inputs (all contiguous, f32):
///   q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
///   state: [BH, K, V] (mutated in place)
///
/// Returns: output [BH, S, V]
#[cfg(feature = "cuda")]
pub fn chunked_gated_delta_rule_recurrence_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let dev = q.device().as_cuda_device()?;

    let (q_s, q_l) = q.storage_and_layout();
    let q_s = match &*q_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("q must be a cuda tensor"),
    };
    let q_offset = q_l.start_offset();

    let (k_s, k_l) = k.storage_and_layout();
    let k_s = match &*k_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("k must be a cuda tensor"),
    };
    let k_offset = k_l.start_offset();

    let (v_s, v_l) = v.storage_and_layout();
    let v_s = match &*v_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("v must be a cuda tensor"),
    };
    let v_offset = v_l.start_offset();

    let (g_s, g_l) = g.storage_and_layout();
    let g_s = match &*g_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("g must be a cuda tensor"),
    };
    let g_offset = g_l.start_offset();

    let (beta_s, beta_l) = beta.storage_and_layout();
    let beta_s = match &*beta_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("beta must be a cuda tensor"),
    };
    let beta_offset = beta_l.start_offset();

    let (state_s, state_l) = state.storage_and_layout();
    let state_s = match &*state_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("state must be a cuda tensor"),
    };
    let state_offset = state_l.start_offset();

    let output_buf = unsafe { dev.alloc::<f32>(bh * seq_len * v_dim) }?;

    let stream = dev.cuda_stream().cu_stream() as i64;
    let use_wy = std::env::var("HANZO_GDN_CUDA_WY")
        .map(|val| val != "0")
        .unwrap_or(true);

    if use_wy && k_dim == 128 && v_dim == 128 && seq_len >= 16 {
        const WY_CHUNK: usize = 16;
        const WY_RECORD_BYTES: usize = 18_576;
        let num_chunks = seq_len.div_ceil(WY_CHUNK);
        let needed = bh * num_chunks * WY_RECORD_BYTES;
        with_wy_scratch(dev, stream, needed, |scratch_ptr| unsafe {
            crate::cuda::ffi::chunked_wy_gated_delta_rule_recurrence(
                q_s.slice(q_offset..).device_ptr(q_s.stream()).0 as *const f32,
                k_s.slice(k_offset..).device_ptr(k_s.stream()).0 as *const f32,
                v_s.slice(v_offset..).device_ptr(v_s.stream()).0 as *const f32,
                g_s.slice(g_offset..).device_ptr(g_s.stream()).0 as *const f32,
                beta_s.slice(beta_offset..).device_ptr(beta_s.stream()).0 as *const f32,
                scratch_ptr,
                state_s.slice(state_offset..).device_ptr(state_s.stream()).0 as *mut f32,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                bh as i32,
                seq_len as i32,
                stream,
            );
        })?;
    } else {
        unsafe {
            crate::cuda::ffi::chunked_gated_delta_rule_recurrence(
                q_s.slice(q_offset..).device_ptr(q_s.stream()).0 as *const f32,
                k_s.slice(k_offset..).device_ptr(k_s.stream()).0 as *const f32,
                v_s.slice(v_offset..).device_ptr(v_s.stream()).0 as *const f32,
                g_s.slice(g_offset..).device_ptr(g_s.stream()).0 as *const f32,
                beta_s.slice(beta_offset..).device_ptr(beta_s.stream()).0 as *const f32,
                state_s.slice(state_offset..).device_ptr(state_s.stream()).0 as *mut f32,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                bh as i32,
                seq_len as i32,
                k_dim as i32,
                v_dim as i32,
                stream,
            );
        }
    }

    let output_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
    Ok(Tensor::from((
        hanzo_ml::Storage::Cuda(output_storage),
        (bh, seq_len, v_dim),
    )))
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn chunked_gated_delta_rule_recurrence_cuda(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
) -> Result<Tensor> {
    hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_cuda requires the cuda feature")
}

/// Layout-native prefill recurrence. q,k: [B, S, H, K]; v: [B, S, H, V];
/// g,beta: [B, S, H]; all f32 contiguous. state: [B*H, K, V] f32 (in place).
/// Returns output [B, S, H, V]. q is scaled by 1/sqrt(K) inside the kernel, so
/// the host passes q UNSCALED -- this skips the transpose+contiguous reshuffle
/// (and the separate scale copy) the flattened path needs. Only K in {64,128}
/// has a native kernel; callers gate on that.
#[cfg(feature = "cuda")]
pub fn chunked_gated_delta_rule_recurrence_native_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (batch, seq_len, num_heads, k_dim) = q.dims4()?;
    let v_dim = v.dim(3)?;
    let qscale = 1.0f32 / (k_dim as f32).sqrt();

    let dev = q.device().as_cuda_device()?;

    // All operands must be contiguous f32 in native [B,S,H,D] layout.
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    macro_rules! dptr {
        ($t:expr) => {{
            let (s, l) = $t.storage_and_layout();
            let ptr = match &*s {
                hanzo_ml::Storage::Cuda(c) => {
                    let sl = c.as_cuda_slice::<f32>()?;
                    sl.slice(l.start_offset()..).device_ptr(sl.stream()).0 as *const f32
                }
                _ => hanzo_ml::bail!("gdn native: operand must be a cuda f32 tensor"),
            };
            ptr
        }};
    }

    let q_p = dptr!(q);
    let k_p = dptr!(k);
    let v_p = dptr!(v);
    let g_p = dptr!(g);
    let beta_p = dptr!(beta);

    let (state_s, state_l) = state.storage_and_layout();
    let state_p = match &*state_s {
        hanzo_ml::Storage::Cuda(c) => {
            let sl = c.as_cuda_slice::<f32>()?;
            sl.slice(state_l.start_offset()..).device_ptr(sl.stream()).0 as *mut f32
        }
        _ => hanzo_ml::bail!("gdn native: state must be a cuda f32 tensor"),
    };

    let output_buf = unsafe { dev.alloc::<f32>(batch * seq_len * num_heads * v_dim) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let use_wy = std::env::var("HANZO_GDN_CUDA_WY")
        .map(|val| val != "0")
        .unwrap_or(true);

    if use_wy && k_dim == 128 && v_dim == 128 && seq_len >= 16 {
        const WY_CHUNK: usize = 16;
        const WY_RECORD_BYTES: usize = 18_576;
        let num_chunks = seq_len.div_ceil(WY_CHUNK);
        let needed = batch * num_heads * num_chunks * WY_RECORD_BYTES;
        with_wy_scratch(dev, stream, needed, |scratch_ptr| unsafe {
            crate::cuda::ffi::chunked_wy_gated_delta_rule_recurrence_native(
                q_p,
                k_p,
                v_p,
                g_p,
                beta_p,
                scratch_ptr,
                state_p,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                batch as i32,
                num_heads as i32,
                seq_len as i32,
                qscale,
                stream,
            );
        })?;
    } else {
        unsafe {
            crate::cuda::ffi::chunked_gated_delta_rule_recurrence_native(
                q_p,
                k_p,
                v_p,
                g_p,
                beta_p,
                state_p,
                output_buf.device_ptr(output_buf.stream()).0 as *mut f32,
                batch as i32,
                num_heads as i32,
                seq_len as i32,
                k_dim as i32,
                v_dim as i32,
                qscale,
                stream,
            );
        }
    }

    let output_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
    Ok(Tensor::from((
        hanzo_ml::Storage::Cuda(output_storage),
        (batch, seq_len, num_heads, v_dim),
    )))
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn chunked_gated_delta_rule_recurrence_native_cuda(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
) -> Result<Tensor> {
    hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_native_cuda requires the cuda feature")
}

/// CUDA-accelerated causal conv1d (both update and full paths).
///
/// For update (is_update=true):
///   x: [B, conv_dim, 1]  weight: [conv_dim, kernel_size]
///   conv_state: [B, conv_dim, kernel_size] (mutated in place for update)
///   Returns: (output [B, conv_dim, 1], updated conv_state)
///
/// For full (is_update=false):
///   x: [B, conv_dim, S]  weight: [conv_dim, kernel_size]
///   Returns: (output [B, conv_dim, S], new conv_state [B, conv_dim, kernel_size])
#[cfg(feature = "cuda")]
pub fn causal_conv1d_cuda(
    x: &Tensor,
    weight: &Tensor,
    conv_state: &Tensor,
    kernel_size: usize,
    is_update: bool,
) -> Result<(Tensor, Tensor)> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;
    fn cuda_fwd<
        T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        x: &Tensor,
        weight: &Tensor,
        conv_state: &Tensor,
        kernel_size: usize,
        is_update: bool,
        dtype_code: i32,
    ) -> Result<(Tensor, Tensor)> {
        let dev = x.device().as_cuda_device()?;
        let (batch_size, conv_dim, seq_len) = x.dims3()?;

        let (x_s, x_l) = x.storage_and_layout();
        let x_s = match &*x_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("x must be a cuda tensor"),
        };
        let x_offset = x_l.start_offset();

        let (w_s, w_l) = weight.storage_and_layout();
        let w_s = match &*w_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("weight must be a cuda tensor"),
        };
        let w_offset = w_l.start_offset();

        let stream = dev.cuda_stream().cu_stream() as i64;

        if is_update {
            // Clone conv_state so the kernel can mutate it in place
            let conv_state_new = conv_state.clone();

            let output_buf = unsafe { dev.alloc::<T>(batch_size * conv_dim) }?;

            // Scope the borrow of conv_state_new so we can move it later
            {
                let (cs_s, cs_l) = conv_state_new.storage_and_layout();
                let cs_s = match &*cs_s {
                    hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
                    _ => hanzo_ml::bail!("conv_state must be a cuda tensor"),
                };
                let cs_offset = cs_l.start_offset();

                unsafe {
                    crate::cuda::ffi::causal_conv1d_update(
                        x_s.slice(x_offset..).device_ptr(x_s.stream()).0 as *const c_void,
                        w_s.slice(w_offset..).device_ptr(w_s.stream()).0 as *const c_void,
                        cs_s.slice(cs_offset..).device_ptr(cs_s.stream()).0 as *mut c_void,
                        output_buf.device_ptr(output_buf.stream()).0 as *mut c_void,
                        batch_size as i32,
                        conv_dim as i32,
                        kernel_size as i32,
                        dtype_code,
                        stream,
                    );
                }
            }

            let output_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
            let output = Tensor::from((
                hanzo_ml::Storage::Cuda(output_storage),
                (batch_size, conv_dim, 1usize),
            ));

            Ok((output, conv_state_new))
        } else {
            // Full path: allocate new conv_state and output
            let output_buf = unsafe { dev.alloc::<T>(batch_size * conv_dim * seq_len) }?;
            let cs_buf = unsafe { dev.alloc::<T>(batch_size * conv_dim * kernel_size) }?;

            unsafe {
                crate::cuda::ffi::causal_conv1d_full(
                    x_s.slice(x_offset..).device_ptr(x_s.stream()).0 as *const c_void,
                    w_s.slice(w_offset..).device_ptr(w_s.stream()).0 as *const c_void,
                    cs_buf.device_ptr(cs_buf.stream()).0 as *mut c_void,
                    output_buf.device_ptr(output_buf.stream()).0 as *mut c_void,
                    batch_size as i32,
                    conv_dim as i32,
                    seq_len as i32,
                    kernel_size as i32,
                    dtype_code,
                    stream,
                );
            }

            let output_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
            let output = Tensor::from((
                hanzo_ml::Storage::Cuda(output_storage),
                (batch_size, conv_dim, seq_len),
            ));

            let cs_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(cs_buf, dev.clone());
            let new_conv_state = Tensor::from((
                hanzo_ml::Storage::Cuda(cs_storage),
                (batch_size, conv_dim, kernel_size),
            ));

            Ok((output, new_conv_state))
        }
    }

    match x.dtype() {
        DType::F16 => cuda_fwd::<half::f16>(x, weight, conv_state, kernel_size, is_update, 0),
        DType::BF16 => cuda_fwd::<half::bf16>(x, weight, conv_state, kernel_size, is_update, 1),
        DType::F32 => cuda_fwd::<f32>(x, weight, conv_state, kernel_size, is_update, 2),
        other => hanzo_ml::bail!(
            "causal_conv1d_cuda only supports f16/bf16/f32, got {:?}",
            other
        ),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn causal_conv1d_cuda(
    _x: &Tensor,
    _weight: &Tensor,
    _conv_state: &Tensor,
    _kernel_size: usize,
    _is_update: bool,
) -> Result<(Tensor, Tensor)> {
    hanzo_ml::bail!("causal_conv1d_cuda requires the cuda feature")
}

/// CUDA-accelerated fused GDN gating computation.
///
/// Computes: beta = sigmoid(b), g = -exp(a_log) * softplus(a + dt_bias)
///
/// b, a: [total_elements] in f16/bf16
/// a_log, dt_bias: [num_heads] in f32
///
/// Returns: (beta, g) in original dtype
#[cfg(feature = "cuda")]
pub fn fused_gdn_gating_cuda(
    b: &Tensor,
    a: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    fn cuda_fwd<
        T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        b: &Tensor,
        a: &Tensor,
        neg_exp_a: &Tensor,
        dt_bias: &Tensor,
        dtype_code: i32,
    ) -> Result<(Tensor, Tensor)> {
        let total_elements = b.elem_count();
        let num_heads = neg_exp_a.elem_count();
        let shape = b.shape().clone();
        let dev = b.device().as_cuda_device()?;

        let (b_s, b_l) = b.storage_and_layout();
        let b_s = match &*b_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("b must be a cuda tensor"),
        };
        let b_offset = b_l.start_offset();

        let (a_s, a_l) = a.storage_and_layout();
        let a_s = match &*a_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("a must be a cuda tensor"),
        };
        let a_offset = a_l.start_offset();

        let (nea_s, nea_l) = neg_exp_a.storage_and_layout();
        let nea_s = match &*nea_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("neg_exp_a must be a cuda tensor"),
        };
        let nea_offset = nea_l.start_offset();

        let (dtb_s, dtb_l) = dt_bias.storage_and_layout();
        let dtb_s = match &*dtb_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("dt_bias must be a cuda tensor"),
        };
        let dtb_offset = dtb_l.start_offset();

        let beta_buf = unsafe { dev.alloc::<T>(total_elements) }?;
        let g_buf = unsafe { dev.alloc::<T>(total_elements) }?;

        let stream = dev.cuda_stream().cu_stream() as i64;

        unsafe {
            crate::cuda::ffi::fused_gdn_gating(
                b_s.slice(b_offset..).device_ptr(b_s.stream()).0 as *const c_void,
                a_s.slice(a_offset..).device_ptr(a_s.stream()).0 as *const c_void,
                nea_s.slice(nea_offset..).device_ptr(nea_s.stream()).0 as *const f32,
                dtb_s.slice(dtb_offset..).device_ptr(dtb_s.stream()).0 as *const f32,
                beta_buf.device_ptr(beta_buf.stream()).0 as *mut c_void,
                g_buf.device_ptr(g_buf.stream()).0 as *mut c_void,
                total_elements as i32,
                num_heads as i32,
                dtype_code,
                stream,
            );
        }

        let beta_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(beta_buf, dev.clone());
        let beta = Tensor::from((hanzo_ml::Storage::Cuda(beta_storage), shape.clone()));

        let g_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(g_buf, dev.clone());
        let g = Tensor::from((hanzo_ml::Storage::Cuda(g_storage), shape));

        Ok((beta, g))
    }

    match b.dtype() {
        DType::F16 => cuda_fwd::<half::f16>(b, a, neg_exp_a, dt_bias, 0),
        DType::BF16 => cuda_fwd::<half::bf16>(b, a, neg_exp_a, dt_bias, 1),
        DType::F32 => cuda_fwd::<f32>(b, a, neg_exp_a, dt_bias, 2),
        other => hanzo_ml::bail!(
            "fused_gdn_gating_cuda only supports f16/bf16/f32, got {:?}",
            other
        ),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn fused_gdn_gating_cuda(
    _b: &Tensor,
    _a: &Tensor,
    _a_log: &Tensor,
    _dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    hanzo_ml::bail!("fused_gdn_gating_cuda requires the cuda feature")
}

/// In-place pool-indexed CUDA causal conv1d decode update (`seq_len == 1`).
///
/// Updates `conv_state_pool[slot_indices[b], :, :]` directly in place (zero gather/scatter)
/// and returns `[B, 1, conv_dim]` in `conv_state_pool.dtype()`.
#[cfg(feature = "cuda")]
pub fn causal_conv1d_update_indexed_cuda(
    x: &Tensor,
    weight: &Tensor,
    conv_state_pool: &Tensor,
    slot_indices: &Tensor,
    kernel_size: usize,
) -> Result<Tensor> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    fn launch<
        T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        x: &Tensor,
        weight: &Tensor,
        conv_state_pool: &Tensor,
        slot_indices: &Tensor,
        kernel_size: usize,
        dtype_code: i32,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, conv_dim) = x.dims3()?;
        if seq_len != 1 {
            hanzo_ml::bail!(
                "causal_conv1d_update_indexed_cuda expects seq_len=1, got {seq_len}"
            );
        }
        let (pool_cap, pool_cd, pool_ks) = conv_state_pool.dims3()?;
        if pool_cd != conv_dim || pool_ks != kernel_size {
            hanzo_ml::bail!(
                "causal_conv1d_update_indexed_cuda pool shape {:?} mismatches conv_dim={conv_dim} ks={kernel_size}",
                conv_state_pool.dims()
            );
        }
        let x = x.contiguous()?;
        let weight = weight.contiguous()?;
        let slot_indices = if slot_indices.dtype() == DType::U32 {
            slot_indices.contiguous()?
        } else {
            slot_indices.to_dtype(DType::U32)?.contiguous()?
        };
        if !conv_state_pool.is_contiguous() {
            hanzo_ml::bail!("causal_conv1d_update_indexed_cuda requires contiguous conv_state_pool");
        }
        let dev = x.device().as_cuda_device()?;
        let (x_s, x_l) = x.storage_and_layout();
        let x_s = match &*x_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("x must be a cuda tensor"),
        };
        let (w_s, w_l) = weight.storage_and_layout();
        let w_s = match &*w_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("weight must be a cuda tensor"),
        };
        let (cs_s, cs_l) = conv_state_pool.storage_and_layout();
        let cs_s = match &*cs_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("conv_state_pool must be a cuda tensor"),
        };
        let (sl_s, sl_l) = slot_indices.storage_and_layout();
        let sl_s = match &*sl_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => hanzo_ml::bail!("slot_indices must be a cuda tensor"),
        };

        let out_buf = unsafe { dev.alloc::<T>(batch_size * conv_dim) }?;
        let stream = dev.cuda_stream().cu_stream() as i64;
        unsafe {
            crate::cuda::ffi::causal_conv1d_update_indexed(
                x_s.slice(x_l.start_offset()..).device_ptr(x_s.stream()).0 as *const c_void,
                w_s.slice(w_l.start_offset()..).device_ptr(w_s.stream()).0 as *const c_void,
                cs_s.slice(cs_l.start_offset()..).device_ptr(cs_s.stream()).0 as *mut c_void,
                sl_s.slice(sl_l.start_offset()..).device_ptr(sl_s.stream()).0 as *const u32,
                out_buf.device_ptr(out_buf.stream()).0 as *mut c_void,
                batch_size as i32,
                pool_cap as i32,
                conv_dim as i32,
                kernel_size as i32,
                dtype_code,
                stream,
            );
        }
        let out_storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
        Ok(Tensor::from((
            hanzo_ml::Storage::Cuda(out_storage),
            (batch_size, 1usize, conv_dim),
        )))
    }

    match conv_state_pool.dtype() {
        DType::F16 => launch::<half::f16>(x, weight, conv_state_pool, slot_indices, kernel_size, 0),
        DType::BF16 => {
            launch::<half::bf16>(x, weight, conv_state_pool, slot_indices, kernel_size, 1)
        }
        DType::F32 => launch::<f32>(x, weight, conv_state_pool, slot_indices, kernel_size, 2),
        other => hanzo_ml::bail!(
            "causal_conv1d_update_indexed_cuda only supports f16/bf16/f32, got {other:?}"
        ),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn causal_conv1d_update_indexed_cuda(
    _x: &Tensor,
    _weight: &Tensor,
    _conv_state_pool: &Tensor,
    _slot_indices: &Tensor,
    _kernel_size: usize,
) -> Result<Tensor> {
    hanzo_ml::bail!("causal_conv1d_update_indexed_cuda requires the cuda feature")
}

/// In-place pool-indexed fused GDN decode mixer for `K = V = 128` (`seq_len == 1`).
///
/// Updates `state_pool[slot_indices[b], :, :, :]` directly in place (zero gather/scatter)
/// and returns `[B, 1, num_v_heads * 128]` in `out_dtype`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_mixer_128_indexed_cuda(
    mixed_qkv: &Tensor,
    a_in: &Tensor,
    b_in: &Tensor,
    z_in: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state_pool: &mut Tensor,
    slot_indices: &Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    eps: f32,
    use_sigmoid: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let (batch_size, seq_len, _qkv_dim) = mixed_qkv.dims3()?;
    if seq_len != 1 {
        hanzo_ml::bail!("gdn_decode_mixer_128_indexed_cuda expects seq_len=1, got {seq_len}");
    }
    let (pool_cap, st_nh, st_k, st_v) = state_pool.dims4()?;
    if st_nh != num_v_heads || st_k != 128 || st_v != 128 || state_pool.dtype() != DType::F32 {
        hanzo_ml::bail!(
            "gdn_decode_mixer_128_indexed_cuda unexpected state_pool {:?} {:?}",
            state_pool.dims(),
            state_pool.dtype()
        );
    }
    if !state_pool.is_contiguous() {
        hanzo_ml::bail!("gdn_decode_mixer_128_indexed_cuda requires contiguous state_pool");
    }

    let f32c = |t: &Tensor| -> Result<Tensor> {
        if t.dtype() == DType::F32 {
            t.contiguous()
        } else {
            t.to_dtype(DType::F32)?.contiguous()
        }
    };
    let qkv = f32c(mixed_qkv)?;
    let a = f32c(a_in)?;
    let b = f32c(b_in)?;
    let z = f32c(z_in)?;
    let nea = f32c(neg_exp_a)?;
    let dtb = f32c(dt_bias)?;
    let nw = f32c(norm_w)?;
    let slots = if slot_indices.dtype() == DType::U32 {
        slot_indices.contiguous()?
    } else {
        slot_indices.to_dtype(DType::U32)?.contiguous()?
    };

    let dev = qkv.device().as_cuda_device()?;
    let ptr_f32 = |t: &Tensor, name: &str| -> Result<*const f32> {
        let (s, l) = t.storage_and_layout();
        let slice = match &*s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("{name} must be a cuda f32 tensor"),
        };
        let ptr = slice.slice(l.start_offset()..).device_ptr(slice.stream()).0 as *const f32;
        Ok(ptr)
    };
    let qkv_p = ptr_f32(&qkv, "mixed_qkv")?;
    let a_p = ptr_f32(&a, "a_in")?;
    let b_p = ptr_f32(&b, "b_in")?;
    let z_p = ptr_f32(&z, "z_in")?;
    let nea_p = ptr_f32(&nea, "neg_exp_a")?;
    let dtb_p = ptr_f32(&dtb, "dt_bias")?;
    let nw_p = ptr_f32(&nw, "norm_w")?;

    let (st_s, st_l) = state_pool.storage_and_layout();
    let st_slice = match &*st_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => hanzo_ml::bail!("state_pool must be a cuda f32 tensor"),
    };
    let st_p = st_slice
        .slice(st_l.start_offset()..)
        .device_ptr(st_slice.stream())
        .0 as *mut f32;

    let (sl_s, sl_l) = slots.storage_and_layout();
    let sl_slice = match &*sl_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => hanzo_ml::bail!("slot_indices must be a cuda u32 tensor"),
    };
    let sl_p = sl_slice
        .slice(sl_l.start_offset()..)
        .device_ptr(sl_slice.stream())
        .0 as *const u32;

    let out_elems = batch_size * num_v_heads * 128;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let use_sig = i32::from(use_sigmoid);

    match out_dtype {
        DType::F16 => {
            let out_buf = unsafe { dev.alloc::<half::f16>(out_elems) }?;
            unsafe {
                crate::cuda::ffi::gdn_decode_mixer_128_indexed(
                    qkv_p,
                    a_p,
                    b_p,
                    z_p,
                    nea_p,
                    dtb_p,
                    nw_p,
                    st_p,
                    sl_p,
                    out_buf.device_ptr(out_buf.stream()).0 as *mut c_void,
                    batch_size as i32,
                    pool_cap as i32,
                    num_k_heads as i32,
                    num_v_heads as i32,
                    eps,
                    use_sig,
                    0,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Tensor::from((
                hanzo_ml::Storage::Cuda(storage),
                (batch_size, 1usize, num_v_heads * 128),
            )))
        }
        DType::BF16 => {
            let out_buf = unsafe { dev.alloc::<half::bf16>(out_elems) }?;
            unsafe {
                crate::cuda::ffi::gdn_decode_mixer_128_indexed(
                    qkv_p,
                    a_p,
                    b_p,
                    z_p,
                    nea_p,
                    dtb_p,
                    nw_p,
                    st_p,
                    sl_p,
                    out_buf.device_ptr(out_buf.stream()).0 as *mut c_void,
                    batch_size as i32,
                    pool_cap as i32,
                    num_k_heads as i32,
                    num_v_heads as i32,
                    eps,
                    use_sig,
                    1,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Tensor::from((
                hanzo_ml::Storage::Cuda(storage),
                (batch_size, 1usize, num_v_heads * 128),
            )))
        }
        DType::F32 => {
            let out_buf = unsafe { dev.alloc::<f32>(out_elems) }?;
            unsafe {
                crate::cuda::ffi::gdn_decode_mixer_128_indexed(
                    qkv_p,
                    a_p,
                    b_p,
                    z_p,
                    nea_p,
                    dtb_p,
                    nw_p,
                    st_p,
                    sl_p,
                    out_buf.device_ptr(out_buf.stream()).0 as *mut c_void,
                    batch_size as i32,
                    pool_cap as i32,
                    num_k_heads as i32,
                    num_v_heads as i32,
                    eps,
                    use_sig,
                    2,
                    stream,
                );
            }
            let storage = hanzo_ml::CudaStorage::wrap_cuda_slice(out_buf, dev.clone());
            Ok(Tensor::from((
                hanzo_ml::Storage::Cuda(storage),
                (batch_size, 1usize, num_v_heads * 128),
            )))
        }
        other => hanzo_ml::bail!(
            "gdn_decode_mixer_128_indexed_cuda only supports f16/bf16/f32 output, got {other:?}"
        ),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused, clippy::too_many_arguments)]
pub fn gdn_decode_mixer_128_indexed_cuda(
    _mixed_qkv: &Tensor,
    _a_in: &Tensor,
    _b_in: &Tensor,
    _z_in: &Tensor,
    _neg_exp_a: &Tensor,
    _dt_bias: &Tensor,
    _norm_w: &Tensor,
    _state_pool: &mut Tensor,
    _slot_indices: &Tensor,
    _num_k_heads: usize,
    _num_v_heads: usize,
    _eps: f32,
    _use_sigmoid: bool,
    _out_dtype: hanzo_ml::DType,
) -> Result<Tensor> {
    hanzo_ml::bail!("gdn_decode_mixer_128_indexed_cuda requires the cuda feature")
}

/// Single-launch GPU-indexed dim-0 scatter: `dst_pool[slot_indices[b], ..] = values[b, ..]`.
///
/// Replaces `B` separate host-indexed `slice_set` launches with 1 launch and keeps `PoolSlots::Many`
/// scatter 100% CUDA-graph-safe across arbitrary slot permutations.
#[cfg(feature = "cuda")]
pub fn scatter_rows_indexed_cuda(
    dst_pool: &mut Tensor,
    slot_indices: &Tensor,
    values: &Tensor,
) -> Result<()> {
    use core::ffi::c_void;
    use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;

    let dt = dst_pool.dtype();
    if !dst_pool.is_contiguous() {
        hanzo_ml::bail!("scatter_rows_indexed_cuda requires contiguous dst_pool");
    }
    let pool_cap = dst_pool.dim(0)?;
    let batch_size = values.dim(0)?;
    if batch_size == 0 || pool_cap == 0 {
        return Ok(());
    }
    let row_elems = values.elem_count() / batch_size;
    if dst_pool.elem_count() / pool_cap != row_elems {
        hanzo_ml::bail!(
            "scatter_rows_indexed_cuda row mismatch: dst {:?} vs values {:?}",
            dst_pool.dims(),
            values.dims()
        );
    }
    let values = if values.dtype() == dt {
        values.contiguous()?
    } else {
        values.to_dtype(dt)?.contiguous()?
    };
    let slots = if slot_indices.dtype() == DType::U32 {
        slot_indices.contiguous()?
    } else {
        slot_indices.to_dtype(DType::U32)?.contiguous()?
    };
    let dev = dst_pool.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (sl_s, sl_l) = slots.storage_and_layout();
    let sl_slice = match &*sl_s {
        hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => hanzo_ml::bail!("slot_indices must be a cuda u32 tensor"),
    };
    let sl_ptr = sl_slice
        .slice(sl_l.start_offset()..)
        .device_ptr(sl_slice.stream())
        .0 as *const u32;

    fn launch_typed<
        T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        values: &Tensor,
        dst_pool: &Tensor,
        sl_ptr: *const u32,
        batch_size: usize,
        pool_cap: usize,
        row_elems: usize,
        elem_bytes: i32,
        stream: i64,
    ) -> Result<()> {
        let (v_s, v_l) = values.storage_and_layout();
        let v_slice = match &*v_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("values must be a cuda tensor"),
        };
        let (d_s, d_l) = dst_pool.storage_and_layout();
        let d_slice = match &*d_s {
            hanzo_ml::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => hanzo_ml::bail!("dst_pool must be a cuda tensor"),
        };
        unsafe {
            crate::cuda::ffi::scatter_rows_indexed(
                v_slice
                    .slice(v_l.start_offset()..)
                    .device_ptr(v_slice.stream())
                    .0 as *const c_void,
                d_slice
                    .slice(d_l.start_offset()..)
                    .device_ptr(d_slice.stream())
                    .0 as *mut c_void,
                sl_ptr,
                batch_size as i32,
                pool_cap as i32,
                row_elems,
                elem_bytes,
                stream,
            );
        }
        Ok(())
    }

    match dt {
        DType::F16 => launch_typed::<half::f16>(
            &values, dst_pool, sl_ptr, batch_size, pool_cap, row_elems, 2, stream,
        ),
        DType::BF16 => launch_typed::<half::bf16>(
            &values, dst_pool, sl_ptr, batch_size, pool_cap, row_elems, 2, stream,
        ),
        DType::F32 => launch_typed::<f32>(
            &values, dst_pool, sl_ptr, batch_size, pool_cap, row_elems, 4, stream,
        ),
        other => hanzo_ml::bail!(
            "scatter_rows_indexed_cuda only supports f16/bf16/f32, got {other:?}"
        ),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn scatter_rows_indexed_cuda(
    _dst_pool: &mut Tensor,
    _slot_indices: &Tensor,
    _values: &Tensor,
) -> Result<()> {
    hanzo_ml::bail!("scatter_rows_indexed_cuda requires the cuda feature")
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::{
        chunked_gated_delta_rule_recurrence_cuda, chunked_gated_delta_rule_recurrence_native_cuda,
    };
    use hanzo_ml::{Device, Tensor};
    use std::time::Instant;

    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u32 << 24) as f32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_head_major(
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

    fn inputs_head_major(
        rng: &mut Lcg,
        (bh, s, kd, vd): (usize, usize, usize, usize),
    ) -> [Vec<f32>; 6] {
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
    fn chunked_wy_cuda_matches_sequential_reference() {
        let dev = Device::new_cuda(0).unwrap();
        let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);
        let err = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        for s in [33usize, 64, 96, 515, 2048] {
            let dims = (6usize, s, 128usize, 128usize);
            let [q, k, v, g, beta, st] = inputs_head_major(&mut rng, dims);
            let (want_out, want_st) = reference_head_major(&q, &k, &v, &g, &beta, &st, dims);
            let (bh, s, kd, vd) = dims;
            let t =
                |x: &Vec<f32>, shape: &[usize]| Tensor::from_vec(x.clone(), shape, &dev).unwrap();

            // 1) Head-major [BH, S, D] path
            let mut st_hm = t(&st, &[bh, kd, vd]);
            let out_hm = chunked_gated_delta_rule_recurrence_cuda(
                &t(&q, &[bh, s, kd]),
                &t(&k, &[bh, s, kd]),
                &t(&v, &[bh, s, vd]),
                &t(&g, &[bh, s]),
                &t(&beta, &[bh, s]),
                &mut st_hm,
            )
            .unwrap();
            let eo_hm = err(&out_hm.flatten_all().unwrap().to_vec1::<f32>().unwrap(), &want_out);
            let es_hm = err(&st_hm.flatten_all().unwrap().to_vec1::<f32>().unwrap(), &want_st);

            // 2) Layout-native [B=2, S, H=3, D] path (q passed UNSCALED; kernel multiplies by 1/sqrt(K))
            let (b, h) = (2usize, 3usize);
            let scale_inv = (kd as f32).sqrt();
            let q_unscaled: Vec<f32> = q.iter().map(|&x| x * scale_inv).collect();
            let to_native_4d = |src: &[f32], d: usize| -> Tensor {
                Tensor::from_vec(src.to_vec(), (b, h, s, d), &dev)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let to_native_3d = |src: &[f32]| -> Tensor {
                Tensor::from_vec(src.to_vec(), (b, h, s), &dev)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let mut st_nat = t(&st, &[bh, kd, vd]);
            let out_nat = chunked_gated_delta_rule_recurrence_native_cuda(
                &to_native_4d(&q_unscaled, kd),
                &to_native_4d(&k, kd),
                &to_native_4d(&v, vd),
                &to_native_3d(&g),
                &to_native_3d(&beta),
                &mut st_nat,
            )
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
            let eo_nat = err(&out_nat.flatten_all().unwrap().to_vec1::<f32>().unwrap(), &want_out);
            let es_nat = err(&st_nat.flatten_all().unwrap().to_vec1::<f32>().unwrap(), &want_st);

            println!(
                "CUDA WY PARITY seq={s:4} | head_major: out={eo_hm:.2e} st={es_hm:.2e} | native: out={eo_nat:.2e} st={es_nat:.2e}"
            );
            assert!(eo_hm < 1e-3 && es_hm < 1e-3, "head_major seq={s}: out={eo_hm} st={es_hm}");
            assert!(eo_nat < 1e-3 && es_nat < 1e-3, "native seq={s}: out={eo_nat} st={es_nat}");
        }
    }

    #[test]
    #[ignore]
    fn chunked_wy_cuda_prefill_timing() {
        let dev = Device::new_cuda(0).unwrap();
        let mut rng = Lcg(7);
        let (b, h, kd, vd, layers) = (1usize, 32usize, 128usize, 128usize, 30usize);
        let bh = b * h;
        for &s in &[512usize, 2048, 4096] {
            let dims = (bh, s, kd, vd);
            let [q, k, v, g, beta, st] = inputs_head_major(&mut rng, dims);
            let to_native_4d = |src: &[f32], d: usize| -> Tensor {
                Tensor::from_vec(src.to_vec(), (b, h, s, d), &dev)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let to_native_3d = |src: &[f32]| -> Tensor {
                Tensor::from_vec(src.to_vec(), (b, h, s), &dev)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let (qt, kt, vt, gt, bt) = (
                to_native_4d(&q, kd),
                to_native_4d(&k, kd),
                to_native_4d(&v, vd),
                to_native_3d(&g),
                to_native_3d(&beta),
            );
            let mut state = Tensor::from_vec(st, (bh, kd, vd), &dev).unwrap();
            for _ in 0..3 {
                let _ = chunked_gated_delta_rule_recurrence_native_cuda(
                    &qt, &kt, &vt, &gt, &bt, &mut state,
                )
                .unwrap();
            }
            dev.synchronize().unwrap();
            let n = 20usize;
            let t0 = Instant::now();
            for _ in 0..n {
                let _ = chunked_gated_delta_rule_recurrence_native_cuda(
                    &qt, &kt, &vt, &gt, &bt, &mut state,
                )
                .unwrap();
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
            println!(
                "TIMING CUDA native GDN prefill bh={bh:2} seq={s:4}: {ms:.3} ms/layer  ({:.2} ms across {layers} layers)",
                ms * layers as f64
            );
        }
    }

    #[test]
    fn indexed_conv_and_mixer_128_match_gather_scatter_and_benchmark() {
        use super::{
            causal_conv1d_cuda, causal_conv1d_update_indexed_cuda,
            gdn_decode_mixer_128_indexed_cuda, scatter_rows_indexed_cuda,
        };
        use hanzo_ml::DType;

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let mut rng = Lcg(0x6d07_b008);
        let batch = 8usize;
        let pool_cap = 16usize;
        let num_k_heads = 16usize;
        let num_v_heads = 32usize;
        let k_dim = 128usize;
        let v_dim = 128usize;
        let key_dim = num_k_heads * k_dim;
        let val_dim = num_v_heads * v_dim;
        let conv_dim = 2 * key_dim + val_dim;
        let ks = 4usize;
        let eps = 1e-6f32;

        // Deliberately non-contiguous, permuted slots inside pool_cap=16.
        let host_slots: Vec<u32> = vec![7, 2, 11, 0, 5, 14, 3, 9];
        let slot_ids = Tensor::from_slice(&host_slots, batch, &dev).unwrap();

        let rand_vec = |rng: &mut Lcg, n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect()
        };

        let x_vec = rand_vec(&mut rng, batch * conv_dim, 0.5);
        let w_vec = rand_vec(&mut rng, conv_dim * ks, 0.3);
        let conv_pool_init = rand_vec(&mut rng, pool_cap * conv_dim * ks, 0.4);
        let rec_pool_init = rand_vec(&mut rng, pool_cap * num_v_heads * k_dim * v_dim, 0.15);
        let a_vec = rand_vec(&mut rng, batch * num_v_heads, 0.8);
        let b_vec = rand_vec(&mut rng, batch * num_v_heads, 0.8);
        let z_vec = rand_vec(&mut rng, batch * num_v_heads * v_dim, 0.6);
        let neg_exp_a_vec: Vec<f32> = (0..num_v_heads)
            .map(|_| -(0.05 + 0.5 * rng.unit()))
            .collect();
        let dt_bias_vec = rand_vec(&mut rng, num_v_heads, 0.5);
        let norm_w_vec: Vec<f32> = (0..v_dim).map(|_| 0.8 + 0.4 * rng.unit()).collect();

        let x_bf16 = Tensor::from_vec(x_vec, (batch, 1, conv_dim), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let w_bf16 = Tensor::from_vec(w_vec, (conv_dim, ks), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let a_t = Tensor::from_vec(a_vec, (batch, 1, num_v_heads), &dev).unwrap();
        let b_t = Tensor::from_vec(b_vec, (batch, 1, num_v_heads), &dev).unwrap();
        let z_t = Tensor::from_vec(z_vec, (batch, 1, num_v_heads, v_dim), &dev).unwrap();
        let neg_exp_a_t = Tensor::from_vec(neg_exp_a_vec, num_v_heads, &dev).unwrap();
        let dt_bias_t = Tensor::from_vec(dt_bias_vec, num_v_heads, &dev).unwrap();
        let norm_w_t = Tensor::from_vec(norm_w_vec, v_dim, &dev).unwrap();

        let conv_ref = Tensor::from_vec(conv_pool_init.clone(), (pool_cap, conv_dim, ks), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let rec_ref = Tensor::from_vec(
            rec_pool_init.clone(),
            (pool_cap, num_v_heads, k_dim, v_dim),
            &dev,
        )
        .unwrap();

        let conv_idx = Tensor::from_vec(conv_pool_init, (pool_cap, conv_dim, ks), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mut rec_idx =
            Tensor::from_vec(rec_pool_init, (pool_cap, num_v_heads, k_dim, v_dim), &dev).unwrap();

        // Reference path: gather -> causal_conv1d -> try_gdn_decode_mixer_128 -> B x slice_set.
        let cs_g = conv_ref.index_select(&slot_ids, 0).unwrap();
        let mut rs_g = rec_ref.index_select(&slot_ids, 0).unwrap();
        let x_t = x_bf16.transpose(1, 2).unwrap().contiguous().unwrap();
        let (conv_out_ref, new_cs) =
            causal_conv1d_cuda(&x_t, &w_bf16, &cs_g, ks, true).unwrap();
        let conv_out_ref = conv_out_ref
            .transpose(1, 2)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let y_ref = hanzo_ml::zen6::try_gdn_decode_mixer_128(
            &conv_out_ref,
            &a_t,
            &b_t,
            &z_t,
            &neg_exp_a_t,
            &dt_bias_t,
            &norm_w_t,
            &mut rs_g,
            num_k_heads,
            num_v_heads,
            eps,
            false,
            DType::BF16,
        )
        .unwrap()
        .expect("DSL mixer available on CUDA");
        for (bi, &sl) in host_slots.iter().enumerate() {
            let row_c = new_cs.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            conv_ref.slice_set(&row_c, 0, sl as usize).unwrap();
            let row_r = rs_g.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            rec_ref.slice_set(&row_r, 0, sl as usize).unwrap();
        }

        // New in-place pool-indexed path (ZERO gather, ZERO scatter!).
        let conv_out_idx =
            causal_conv1d_update_indexed_cuda(&x_bf16, &w_bf16, &conv_idx, &slot_ids, ks)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
        let y_idx = gdn_decode_mixer_128_indexed_cuda(
            &conv_out_idx,
            &a_t,
            &b_t,
            &z_t,
            &neg_exp_a_t,
            &dt_bias_t,
            &norm_w_t,
            &mut rec_idx,
            &slot_ids,
            num_k_heads,
            num_v_heads,
            eps,
            false,
            DType::BF16,
        )
        .unwrap();
        dev.synchronize().unwrap();

        let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        let d_conv_out = max_diff(&conv_out_ref, &conv_out_idx);
        let d_y = max_diff(&y_ref, &y_idx);
        let d_conv_pool = max_diff(&conv_ref, &conv_idx);
        let d_rec_pool = max_diff(&rec_ref, &rec_idx);
        println!(
            "GDN INDEXED PARITY (B={batch}, cap={pool_cap}, H={num_v_heads}): conv_out={d_conv_out:.2e} y={d_y:.2e} conv_pool={d_conv_pool:.2e} rec_pool={d_rec_pool:.2e}"
        );
        assert!(d_conv_out < 1e-4, "conv_out diff {d_conv_out}");
        assert!(d_y < 1e-2, "y bf16 diff {d_y}");
        assert!(d_conv_pool < 1e-4, "conv_pool diff {d_conv_pool}");
        assert!(d_rec_pool < 1e-4, "rec_pool diff {d_rec_pool}");

        // Also verify scatter_rows_indexed_cuda matches host slice_set on BF16 and F32.
        let mut scatter_dst = Tensor::zeros((pool_cap, conv_dim, ks), DType::BF16, &dev).unwrap();
        let scatter_ref = Tensor::zeros((pool_cap, conv_dim, ks), DType::BF16, &dev).unwrap();
        scatter_rows_indexed_cuda(&mut scatter_dst, &slot_ids, &new_cs).unwrap();
        for (bi, &sl) in host_slots.iter().enumerate() {
            let row = new_cs.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            scatter_ref.slice_set(&row, 0, sl as usize).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(max_diff(&scatter_dst, &scatter_ref), 0.0);

        // Microbenchmark: 30 GDN layers at B=8 (old gather+scatter vs new in-place indexed).
        let iters = 30usize;
        dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            let cs_g = conv_ref.index_select(&slot_ids, 0).unwrap();
            let mut rs_g = rec_ref.index_select(&slot_ids, 0).unwrap();
            let x_t = x_bf16.transpose(1, 2).unwrap().contiguous().unwrap();
            let (co, ncs) = causal_conv1d_cuda(&x_t, &w_bf16, &cs_g, ks, true).unwrap();
            let co_f32 = co.transpose(1, 2).unwrap().to_dtype(DType::F32).unwrap();
            let _ = hanzo_ml::zen6::try_gdn_decode_mixer_128(
                &co_f32,
                &a_t,
                &b_t,
                &z_t,
                &neg_exp_a_t,
                &dt_bias_t,
                &norm_w_t,
                &mut rs_g,
                num_k_heads,
                num_v_heads,
                eps,
                false,
                DType::BF16,
            )
            .unwrap();
            for (bi, &sl) in host_slots.iter().enumerate() {
                let row_c = ncs.narrow(0, bi, 1).unwrap().contiguous().unwrap();
                conv_ref.slice_set(&row_c, 0, sl as usize).unwrap();
                let row_r = rs_g.narrow(0, bi, 1).unwrap().contiguous().unwrap();
                rec_ref.slice_set(&row_r, 0, sl as usize).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let old_30l_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        for _ in 0..iters {
            let co = causal_conv1d_update_indexed_cuda(&x_bf16, &w_bf16, &conv_idx, &slot_ids, ks)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            let _ = gdn_decode_mixer_128_indexed_cuda(
                &co,
                &a_t,
                &b_t,
                &z_t,
                &neg_exp_a_t,
                &dt_bias_t,
                &norm_w_t,
                &mut rec_idx,
                &slot_ids,
                num_k_heads,
                num_v_heads,
                eps,
                false,
                DType::BF16,
            )
            .unwrap();
        }
        dev.synchronize().unwrap();
        let new_30l_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "GDN B={batch} 30-LAYER DECODE MICROBENCH: old_gather_scatter={old_30l_ms:.2} ms -> new_indexed_inplace={new_30l_ms:.2} ms ({:.2}x faster)",
            old_30l_ms / new_30l_ms
        );
    }
}
