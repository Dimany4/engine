//! Custom GEMV (General Matrix-Vector multiplication) for decode-phase inference.
//!
//! This module provides an optimized GEMV kernel that replaces cuBLAS for
//! small batch sizes (1-8) where cuBLAS GEMM overhead is significant.
//!
//! Key optimizations:
//! - Vectorized loads (half2, nv_bfloat162, float2)
//! - __ldg() for read-only cache path (L2 cache handles x reuse)
//! - Warp-level reduction using XOR shuffle
//! - Static shared memory for block-level reduction
//! - Supports batch sizes 1-8 efficiently

#[cfg(feature = "cuda")]
mod ffi;
#[cfg(feature = "cuda")]
pub mod hyper;
#[cfg(feature = "cuda")]
pub use hyper::cuda_hc_fused_decode_unquant;

#[cfg(feature = "cuda")]
use hanzo_ml::{
    cuda::cudarc::driver::DevicePtrMut, CudaDevice, CudaStorage, DType, Result, Shape, Storage,
    Tensor,
};

#[cfg(feature = "cuda")]
use crate::utils::{get_cuda_device, slice_ptr};

#[cfg(feature = "cuda")]
use half::{bf16, f16};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

/// Maximum batch size supported by the GEMV kernel
pub const MAX_GEMV_BATCH_SIZE: usize = 8;

#[cfg(feature = "cuda")]
fn runtime_max_gemv_batch() -> usize {
    static MAX_BATCH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_BATCH.get_or_init(|| {
        std::env::var("HANZO_GEMV_MAX_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.min(MAX_GEMV_BATCH_SIZE))
            .unwrap_or(MAX_GEMV_BATCH_SIZE)
    })
}

/// Controller for enabling/disabling custom GEMV kernel.
pub struct GemvController {
    enabled: AtomicBool,
}

impl GemvController {
    /// Enable or disable the custom GEMV kernel.
    pub fn set_enabled(&self, value: bool) {
        self.enabled.store(value, Ordering::SeqCst);
    }

    /// Check if the custom GEMV kernel is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }
}

/// Global controller for the custom GEMV kernel.
pub static GEMV_CONTROLLER: LazyLock<GemvController> = LazyLock::new(|| GemvController {
    enabled: AtomicBool::new(true),
});

/// Check if custom GEMV should be used instead of cuBLAS.
///
/// Returns true if:
/// - GEMV is enabled via controller
/// - Tensors are on CUDA device
/// - Batch size is 1-8
/// - Data type is supported (BF16, F16, F32)
/// - K dimension is even (required for vectorized loads)
#[cfg(feature = "cuda")]
pub fn should_use_gemv(x: &Tensor, w: &Tensor) -> bool {
    // Check if enabled
    if !GEMV_CONTROLLER.is_enabled() {
        return false;
    }

    let hanzo_ml::Device::Cuda(_) = x.device() else {
        return false;
    };

    // Check batch size (1..=runtime_max_gemv_batch() supported)
    let x_dims = x.dims();
    let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
        .iter()
        .product::<usize>()
        .max(1);
    if batch_size > runtime_max_gemv_batch() {
        return false;
    }

    // Must be supported dtype
    let supported = matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32);
    if !supported {
        return false;
    }

    // Must match dtypes
    if x.dtype() != w.dtype() {
        return false;
    }

    // K must be even for vectorized loads
    let k = x.dim(x.rank() - 1).unwrap_or(0);
    if !k.is_multiple_of(2) {
        return false;
    }

    // Check that K dimensions match and small-M multi-row GEMMs defer to cuBLAS Tensor Cores
    // (on GB10 sm_121a, M=260 K=8192 at B=7..8 is >2x faster on cuBLAS due to low block count).
    let (w_m, w_k) = match w.dims() {
        [m, wk] => (*m, *wk),
        _ => return false,
    };
    if k != w_k {
        return false;
    }
    if batch_size > 2 && w_m < 1024 {
        return false;
    }

    true
}

/// Fallback for non-CUDA builds
#[cfg(not(feature = "cuda"))]
pub fn should_use_gemv(_x: &hanzo_ml::Tensor, _w: &hanzo_ml::Tensor) -> bool {
    false
}

/// Execute custom GEMV: Y = X @ W^T + bias
///
/// # Arguments
/// * `x` - Input tensor [B, K] where B is batch size (1-8)
/// * `w` - Weight matrix tensor [M, K]
/// * `bias` - Optional bias tensor [M]
///
/// # Returns
/// * Output tensor [B, M]
#[cfg(feature = "cuda")]
pub fn gemv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dev = get_cuda_device(x)?;

    // Get dimensions
    let (m, k) = w.dims2()?;

    // Calculate batch size from input shape
    let x_dims = x.dims();
    let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
        .iter()
        .product::<usize>()
        .max(1);

    if batch_size > MAX_GEMV_BATCH_SIZE {
        hanzo_ml::bail!(
            "GEMV batch size {} exceeds maximum {}",
            batch_size,
            MAX_GEMV_BATCH_SIZE
        );
    }

    // Check K dimension
    let x_k = x.dim(x.rank() - 1)?;
    if x_k != k {
        hanzo_ml::bail!("GEMV dimension mismatch: x has K={} but W has K={}", x_k, k);
    }

    // Validate bias if present
    if let Some(b) = bias {
        let b_len = b.elem_count();
        if b_len != m {
            hanzo_ml::bail!(
                "GEMV bias dimension mismatch: bias has {} elements but M={}",
                b_len,
                m
            );
        }
    }

    // Output shape matches input batch dims with last dim = M
    let output_shape = {
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = m;
        shape
    };

    // Dispatch based on dtype
    match x.dtype() {
        DType::BF16 => gemv_bf16(dev, x, w, bias, batch_size, m, k, &output_shape),
        DType::F16 => gemv_f16(dev, x, w, bias, batch_size, m, k, &output_shape),
        DType::F32 => gemv_f32(dev, x, w, bias, batch_size, m, k, &output_shape),
        dt => hanzo_ml::bail!("GEMV unsupported dtype: {:?}", dt),
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gemv_bf16(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    // Allocate output: [B, M]
    let mut y_buf = unsafe { dev.alloc::<bf16>(batch_size * m)? };

    // Get weight pointer
    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        hanzo_ml::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<bf16>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        hanzo_ml::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<bf16>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    // Get bias storage
    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            hanzo_ml::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<bf16>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        ffi::launch_gemv_bf16(
            w_ptr as *const bf16,
            x_ptr as *const bf16,
            bias_ptr as *const bf16,
            y_ptr as *mut bf16,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gemv_f16(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let mut y_buf = unsafe { dev.alloc::<f16>(batch_size * m)? };

    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        hanzo_ml::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<f16>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        hanzo_ml::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<f16>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            hanzo_ml::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<f16>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        ffi::launch_gemv_f16(
            w_ptr as *const f16,
            x_ptr as *const f16,
            bias_ptr as *const f16,
            y_ptr as *mut f16,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gemv_f32(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let mut y_buf = unsafe { dev.alloc::<f32>(batch_size * m)? };

    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        hanzo_ml::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<f32>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        hanzo_ml::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<f32>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            hanzo_ml::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<f32>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        ffi::launch_gemv_f32(
            w_ptr as *const f32,
            x_ptr as *const f32,
            bias_ptr as *const f32,
            y_ptr as *mut f32,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

/// Fallback for non-CUDA builds
#[cfg(not(feature = "cuda"))]
pub fn gemv(
    _x: &hanzo_ml::Tensor,
    _w: &hanzo_ml::Tensor,
    _bias: Option<&hanzo_ml::Tensor>,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("GEMV requires CUDA feature");
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device, Tensor};

    #[test]
    fn gemv_u4_bf16_f16_f32_matches_matmul_and_bench() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let shapes = [
            (4usize, 8192usize),
            (64, 2048),
            (260, 8192),
            (1024, 2048),
            (12288, 2048),
        ];
        for &(m, k) in &shapes {
            for &b in &[1usize, 4, 7, 8] {
                for &dt in &[DType::BF16, DType::F16, DType::F32] {
                    let x = Tensor::randn(0f32, 0.5, (b, k), &dev)?.to_dtype(dt)?;
                    let w = Tensor::randn(0f32, 0.25, (m, k), &dev)?.to_dtype(dt)?;
                    let bias = Tensor::randn(0f32, 0.1, (m,), &dev)?.to_dtype(dt)?;

                    let got = gemv(&x, &w, Some(&bias))?.to_dtype(DType::F32)?;
                    let ref_y = x
                        .to_dtype(DType::F32)?
                        .matmul(&w.to_dtype(DType::F32)?.t()?)?
                        .broadcast_add(&bias.to_dtype(DType::F32)?)?;
                    let diff = (got - ref_y)?
                        .abs()?
                        .flatten_all()?
                        .max(0)?
                        .to_scalar::<f32>()?;
                    let tol = match dt {
                        DType::BF16 => 0.35,
                        DType::F16 => 0.08,
                        DType::F32 => 1e-3,
                        _ => 0.1,
                    };
                    assert!(
                        diff < tol,
                        "gemv mismatch dt={dt:?} b={b} m={m} k={k}: max_abs_diff={diff} >= {tol}"
                    );
                }
            }
        }
        // Quick GB10 bandwidth comparison: gemv_u4 vs cuBLAS matmul on Zen 7 shapes
        for &(m, k) in &[(12288usize, 2048usize), (248320, 2048), (260, 8192)] {
            let w = Tensor::randn(0f32, 0.1, (m, k), &dev)?.to_dtype(DType::BF16)?;
            let wt = w.t()?;
            for &b in &[1usize, 4, 7, 8] {
                let x = Tensor::randn(0f32, 0.1, (b, k), &dev)?.to_dtype(DType::BF16)?;
                let _ = gemv(&x, &w, None)?;
                let _ = x.matmul(&wt)?;
                dev.synchronize()?;

                let iters = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = gemv(&x, &w, None)?;
                }
                dev.synchronize()?;
                let gemv_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = x.matmul(&wt)?;
                }
                dev.synchronize()?;
                let cublas_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let bytes = (m * k * 2) as f64;
                eprintln!(
                    "[GEMV_BENCH BF16 M={m:6} K={k:4} B={b}] gemv_u4={gemv_us:7.1}us ({:5.1} GB/s) vs cublas={cublas_us:7.1}us ({:5.1} GB/s)",
                    bytes / gemv_us / 1e3,
                    bytes / cublas_us / 1e3,
                );
            }
        }
        Ok(())
    }
}
