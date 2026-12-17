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
}
