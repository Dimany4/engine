//! CUDA fast path for GGUF matmul with BF16/F32 activations.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

use hanzo_ml::cuda::cudarc;
use hanzo_ml::cuda::cudarc::driver::{CudaSlice, CudaStream};
use hanzo_ml::{
    quantized::{GgmlDType, QTensor},
    CudaDevice, CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};

use super::ffi;
use crate::{
    utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream},
    GluActivationType,
};

const Q8_1_BLOCK_SIZE: usize = 32;
const Q8_1_TYPE_SIZE: usize = 40; // half2 ds (4) + float d_f32 (4) + QK8_1 int8 (32) = 40
const MATRIX_ROW_PADDING: usize = 512;

#[inline]
fn pad(p: usize, q: usize) -> usize {
    p.div_ceil(q) * q
}

fn output_shape(xs: &Tensor, nrows: usize) -> Shape {
    let mut out_dims = xs.dims().to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = nrows;
    Shape::from(out_dims)
}

/// Quant types supported by `mmvq_gguf.cu`.
pub fn supports(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

/// Maximum flattened batch handled by the CUDA launcher table.
pub const MMVQ_MAX_BATCH: usize = 8;

/// Effective MMVQ batch threshold (defaults to [`MMVQ_MAX_BATCH`]; `HANZO_GGUF_MMVQ_MAX_BATCH=0`
/// routes all `M >= 1` through `fast_mmq` for strict cross-`M=8` invariance).
pub fn mmvq_max_batch() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("HANZO_GGUF_MMVQ_MAX_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.min(MMVQ_MAX_BATCH))
            .unwrap_or(MMVQ_MAX_BATCH)
    })
}

struct WorkspaceSlot {
    slice: CudaSlice<u8>,
    cap: usize,
}

struct WorkspaceGuard<'a> {
    slot: MutexGuard<'a, WorkspaceSlot>,
    stream: &'a CudaStream,
}

impl WorkspaceGuard<'_> {
    fn ptr_mut(&mut self) -> (u64, cudarc::driver::SyncOnDrop<'_>) {
        slice_ptr_mut_on_stream(&mut self.slot.slice, 0, self.stream)
    }
}

type WsMap = Mutex<HashMap<hanzo_ml::cuda::DeviceId, &'static Mutex<WorkspaceSlot>>>;

static WORKSPACE: OnceLock<WsMap> = OnceLock::new();

fn workspace_ensure<'a>(
    dev: &CudaDevice,
    bytes: usize,
    stream: &'a CudaStream,
) -> Result<WorkspaceGuard<'a>> {
    let map = WORKSPACE.get_or_init(|| Mutex::new(HashMap::new()));
    let device_key = dev.id();
    let device_mtx: &'static Mutex<WorkspaceSlot> = {
        let mut guard = map.lock().unwrap();
        match guard.get(&device_key).copied() {
            Some(mtx) => mtx,
            None => {
                let slice = unsafe { dev.alloc::<u8>(bytes.max(1))? };
                let leaked = Box::leak(Box::new(Mutex::new(WorkspaceSlot {
                    slice,
                    cap: bytes.max(1),
                })));
                guard.insert(device_key, leaked);
                leaked
            }
        }
    };
    let mut slot = device_mtx.lock().unwrap();
    if slot.cap < bytes {
        slot.slice = unsafe { dev.alloc::<u8>(bytes)? };
        slot.cap = bytes;
    }
    Ok(WorkspaceGuard { slot, stream })
}

// Launcher dispatch by weight and output dtype.

type PlainLauncher = unsafe extern "C" fn(
    vx: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_x: i32,
    stride_col_y: i32,
    stride_col_dst: i32,
    b_size: i32,
    stream: *mut std::ffi::c_void,
);

type FusedGluLauncher = unsafe extern "C" fn(
    vx_gate: *const std::ffi::c_void,
    vx_up: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_x: i32,
    stride_col_y: i32,
    stride_col_dst: i32,
    b_size: i32,
    activation: i32,
    stream: *mut std::ffi::c_void,
);

type FusedQkvLauncher = unsafe extern "C" fn(
    vx_q: *const std::ffi::c_void,
    vx_k: *const std::ffi::c_void,
    vx_v: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    q_dst: *mut std::ffi::c_void,
    k_dst: *mut std::ffi::c_void,
    v_dst: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_q: i32,
    nrows_k: i32,
    nrows_v: i32,
    stride_col_y: i32,
    b_size: i32,
    stream: *mut std::ffi::c_void,
);

fn plain_launcher_bf16(dtype: GgmlDType) -> Option<PlainLauncher> {
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_bf16_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_bf16_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_bf16_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_bf16_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_bf16_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_bf16_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_bf16_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_bf16_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_bf16_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_bf16_plain,
        _ => return None,
    };
    Some(f)
}

fn plain_launcher_f16(dtype: GgmlDType) -> Option<PlainLauncher> {
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_f16_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_f16_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_f16_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_f16_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_f16_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_f16_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_f16_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_f16_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_f16_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_f16_plain,
        _ => return None,
    };
    Some(f)
}

fn plain_launcher_f32(dtype: GgmlDType) -> Option<PlainLauncher> {
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_f32_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_f32_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_f32_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_f32_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_f32_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_f32_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_f32_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_f32_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_f32_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_f32_plain,
        _ => return None,
    };
    Some(f)
}

fn fused_glu_launcher(input_ty: DType, dtype: GgmlDType) -> Option<FusedGluLauncher> {
    match (input_ty, dtype) {
        (DType::BF16, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_bf16_fused_glu),
        (DType::BF16, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_bf16_fused_glu),

        (DType::F16, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_f16_fused_glu),
        (DType::F16, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_f16_fused_glu),
        (DType::F16, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_f16_fused_glu),
        (DType::F16, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_f16_fused_glu),
        (DType::F16, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_f16_fused_glu),
        (DType::F16, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_f16_fused_glu),
        (DType::F16, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_f16_fused_glu),
        (DType::F16, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_f16_fused_glu),
        (DType::F16, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_f16_fused_glu),
        (DType::F16, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_f16_fused_glu),

        (DType::F32, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_f32_fused_glu),
        (DType::F32, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_f32_fused_glu),
        (DType::F32, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_f32_fused_glu),
        (DType::F32, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_f32_fused_glu),
        (DType::F32, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_f32_fused_glu),
        (DType::F32, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_f32_fused_glu),
        (DType::F32, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_f32_fused_glu),
        (DType::F32, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_f32_fused_glu),
        (DType::F32, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_f32_fused_glu),
        (DType::F32, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_f32_fused_glu),
        _ => None,
    }
}

fn fused_qkv_launcher(input_ty: DType, dtype: GgmlDType) -> Option<FusedQkvLauncher> {
    match (input_ty, dtype) {
        (DType::BF16, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_bf16_fused_qkv),
        (DType::BF16, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_bf16_fused_qkv),

        (DType::F16, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_f16_fused_qkv),
        (DType::F16, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_f16_fused_qkv),
        (DType::F16, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_f16_fused_qkv),
        (DType::F16, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_f16_fused_qkv),
        (DType::F16, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_f16_fused_qkv),
        (DType::F16, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_f16_fused_qkv),
        (DType::F16, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_f16_fused_qkv),
        (DType::F16, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_f16_fused_qkv),
        (DType::F16, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_f16_fused_qkv),
        (DType::F16, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_f16_fused_qkv),

        (DType::F32, GgmlDType::Q4_0) => Some(ffi::launch_mmvq_gguf_q4_0_f32_fused_qkv),
        (DType::F32, GgmlDType::Q4_1) => Some(ffi::launch_mmvq_gguf_q4_1_f32_fused_qkv),
        (DType::F32, GgmlDType::Q5_0) => Some(ffi::launch_mmvq_gguf_q5_0_f32_fused_qkv),
        (DType::F32, GgmlDType::Q5_1) => Some(ffi::launch_mmvq_gguf_q5_1_f32_fused_qkv),
        (DType::F32, GgmlDType::Q8_0) => Some(ffi::launch_mmvq_gguf_q8_0_f32_fused_qkv),
        (DType::F32, GgmlDType::Q2K) => Some(ffi::launch_mmvq_gguf_q2_k_f32_fused_qkv),
        (DType::F32, GgmlDType::Q3K) => Some(ffi::launch_mmvq_gguf_q3_k_f32_fused_qkv),
        (DType::F32, GgmlDType::Q4K) => Some(ffi::launch_mmvq_gguf_q4_k_f32_fused_qkv),
        (DType::F32, GgmlDType::Q5K) => Some(ffi::launch_mmvq_gguf_q5_k_f32_fused_qkv),
        (DType::F32, GgmlDType::Q6K) => Some(ffi::launch_mmvq_gguf_q6_k_f32_fused_qkv),
        _ => None,
    }
}

/// Compute `w @ xs^T` where `w` is a Q8_1-quantizable GGUF weight tensor and
/// `xs` is a contiguous BF16 / F16 / F32 activation on the same CUDA device.
///
/// Supported input shapes:
/// * `[b, k]`     with b in `1..=8`
/// * `[b, m, k]`  with `b * m` in `1..=8`
///
/// Output has the same leading dimensions as `xs` with the last axis replaced
/// by `w.shape().dims2()?.0` (nrows of the weight).
///
/// The output dtype matches the input dtype (BF16 → BF16, F16 → F16, F32 → F32).
pub fn plain(w: &QTensor, xs: &Tensor) -> Result<Tensor> {
    let dtype = w.dtype();
    if !supports(dtype) {
        hanzo_ml::bail!("fast_mmvq: unsupported quant dtype {dtype:?}");
    }
    let Device::Cuda(dev) = w.device() else {
        hanzo_ml::bail!("fast_mmvq: weight must live on CUDA");
    };
    let (nrows, ncols) = w.shape().dims2()?;

    let (b_size, k) = match xs.dims() {
        [b, k] => (*b, *k),
        [b, m, k] => (*b * *m, *k),
        other => hanzo_ml::bail!("fast_mmvq: unexpected input rank {other:?}"),
    };
    if k != ncols {
        hanzo_ml::bail!("fast_mmvq: shape mismatch — weight [{nrows}, {ncols}] vs input tail {k}");
    }
    if b_size == 0 || b_size > MMVQ_MAX_BATCH {
        hanzo_ml::bail!(
            "fast_mmvq: batch size {b_size} out of supported range 1..={MMVQ_MAX_BATCH}"
        );
    }
    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        hanzo_ml::bail!("fast_mmvq: input dtype must be BF16, F16, or F32, got {input_ty:?}");
    }

    let stream = dev.cuda_stream();
    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        hanzo_ml::bail!("fast_mmvq: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();

    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks_per_row = k_padded / Q8_1_BLOCK_SIZE;
    let dst_row_bytes = num_blocks_per_row * Q8_1_TYPE_SIZE;
    let scratch_bytes = b_size * dst_row_bytes;

    let mut workspace = workspace_ensure(&dev, scratch_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;
    let stride_col_y = (k_padded / Q8_1_BLOCK_SIZE) as i32;
    let stride_col_dst = nrows as i32;
    let (weight_ptr, _weight_guard) = w.device_ptr_with_guard(&stream)?;
    let weight_ptr = weight_ptr as *const std::ffi::c_void;

    match input_ty {
        DType::BF16 => {
            let slice = xs_cuda.as_cuda_slice::<half::bf16>()?;
            let mut out = unsafe { dev.alloc::<half::bf16>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_bf16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    let launcher = plain_launcher_bf16(dtype).expect("supports() checked");
                    launcher(
                        weight_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        DType::F16 => {
            let slice = xs_cuda.as_cuda_slice::<half::f16>()?;
            let mut out = unsafe { dev.alloc::<half::f16>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    let launcher = plain_launcher_f16(dtype).expect("supports() checked");
                    launcher(
                        weight_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        DType::F32 => {
            let slice = xs_cuda.as_cuda_slice::<f32>()?;
            let mut out = unsafe { dev.alloc::<f32>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f32(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    let launcher = plain_launcher_f32(dtype).expect("supports() checked");
                    launcher(
                        weight_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        _ => unreachable!(),
    }
}

/// Decode-only fused gate/up path for Q8_0 GGUF weights.
///
/// This computes `activation(gate @ xs) * (up @ xs)` with a single input
/// quantization pass and a single MMVQ kernel. The result dtype and rounding
/// match the unfused path: each matvec result is rounded to the input dtype
/// before applying the GLU activation and multiply.
pub fn fused_glu(
    gate_w: &QTensor,
    up_w: &QTensor,
    xs: &Tensor,
    activation: GluActivationType,
) -> Result<Tensor> {
    let dtype = gate_w.dtype();
    if dtype != up_w.dtype() {
        hanzo_ml::bail!(
            "fast_mmvq fused_glu: gate/up dtype mismatch {:?} vs {:?}",
            dtype,
            up_w.dtype()
        );
    }
    let Some(launcher) = fused_glu_launcher(xs.dtype(), dtype) else {
        hanzo_ml::bail!("fast_mmvq fused_glu: unsupported dtype combination");
    };

    let Device::Cuda(dev) = gate_w.device() else {
        hanzo_ml::bail!("fast_mmvq fused_glu: gate weight must live on CUDA");
    };
    let Device::Cuda(up_dev) = up_w.device() else {
        hanzo_ml::bail!("fast_mmvq fused_glu: up weight must live on CUDA");
    };
    if dev.id() != up_dev.id() {
        hanzo_ml::bail!("fast_mmvq fused_glu: gate/up weights are on different CUDA devices");
    }

    let (nrows, ncols) = gate_w.shape().dims2()?;
    let (up_nrows, up_ncols) = up_w.shape().dims2()?;
    if (nrows, ncols) != (up_nrows, up_ncols) {
        hanzo_ml::bail!(
            "fast_mmvq fused_glu: gate/up shape mismatch [{nrows}, {ncols}] vs [{up_nrows}, {up_ncols}]"
        );
    }

    let (b_size, k) = match xs.dims() {
        [b, k] => (*b, *k),
        [b, m, k] => (*b * *m, *k),
        other => hanzo_ml::bail!("fast_mmvq fused_glu: unexpected input rank {other:?}"),
    };
    if k != ncols {
        hanzo_ml::bail!(
            "fast_mmvq fused_glu: shape mismatch — weight [{nrows}, {ncols}] vs input tail {k}"
        );
    }
    if b_size == 0 || b_size > MMVQ_MAX_BATCH {
        hanzo_ml::bail!(
            "fast_mmvq fused_glu: batch size {b_size} out of supported range 1..={MMVQ_MAX_BATCH}"
        );
    }
    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        hanzo_ml::bail!(
            "fast_mmvq fused_glu: input dtype must be BF16, F16, or F32, got {input_ty:?}"
        );
    }

    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        hanzo_ml::bail!("fast_mmvq fused_glu: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();

    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks_per_row = k_padded / Q8_1_BLOCK_SIZE;
    let dst_row_bytes = num_blocks_per_row * Q8_1_TYPE_SIZE;
    let scratch_bytes = b_size * dst_row_bytes;

    let mut workspace = workspace_ensure(&dev, scratch_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;
    let stride_col_y = (k_padded / Q8_1_BLOCK_SIZE) as i32;
    let stride_col_dst = nrows as i32;
    let (gate_ptr, _gate_guard) = gate_w.device_ptr_with_guard(&stream)?;
    let (up_ptr, _up_guard) = up_w.device_ptr_with_guard(&stream)?;
    let gate_ptr = gate_ptr as *const std::ffi::c_void;
    let up_ptr = up_ptr as *const std::ffi::c_void;
    let activation = activation as i32;

    match input_ty {
        DType::BF16 => {
            let slice = xs_cuda.as_cuda_slice::<half::bf16>()?;
            let mut out = unsafe { dev.alloc::<half::bf16>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_bf16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        gate_ptr,
                        up_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        activation,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        DType::F16 => {
            let slice = xs_cuda.as_cuda_slice::<half::f16>()?;
            let mut out = unsafe { dev.alloc::<half::f16>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        gate_ptr,
                        up_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        activation,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        DType::F32 => {
            let slice = xs_cuda.as_cuda_slice::<f32>()?;
            let mut out = unsafe { dev.alloc::<f32>(nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f32(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        gate_ptr,
                        up_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        nrows as i32,
                        stride_col_y,
                        stride_col_dst,
                        b_size as i32,
                        activation,
                        stream_ptr,
                    );
                }
            }

            let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
            Ok(Tensor::from((
                Storage::Cuda(out_storage),
                output_shape(&xs, nrows),
            )))
        }
        _ => unreachable!(),
    }
}

/// Compute Q, K, and V matvecs with one input quantization pass and one MMVQ
/// kernel. The result tensors match the unfused `plain` outputs for each
/// projection and preserve the input dtype.
pub fn fused_qkv(
    q_w: &QTensor,
    k_w: &QTensor,
    v_w: &QTensor,
    xs: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dtype = q_w.dtype();
    if dtype != k_w.dtype() || dtype != v_w.dtype() {
        hanzo_ml::bail!(
            "fast_mmvq fused_qkv: q/k/v dtype mismatch {:?}, {:?}, {:?}",
            dtype,
            k_w.dtype(),
            v_w.dtype()
        );
    }
    let Some(launcher) = fused_qkv_launcher(xs.dtype(), dtype) else {
        hanzo_ml::bail!("fast_mmvq fused_qkv: unsupported dtype combination");
    };

    let Device::Cuda(dev) = q_w.device() else {
        hanzo_ml::bail!("fast_mmvq fused_qkv: q weight must live on CUDA");
    };
    let Device::Cuda(k_dev) = k_w.device() else {
        hanzo_ml::bail!("fast_mmvq fused_qkv: k weight must live on CUDA");
    };
    let Device::Cuda(v_dev) = v_w.device() else {
        hanzo_ml::bail!("fast_mmvq fused_qkv: v weight must live on CUDA");
    };
    if dev.id() != k_dev.id() || dev.id() != v_dev.id() {
        hanzo_ml::bail!("fast_mmvq fused_qkv: q/k/v weights are on different CUDA devices");
    }

    let (q_nrows, ncols) = q_w.shape().dims2()?;
    let (k_nrows, k_ncols) = k_w.shape().dims2()?;
    let (v_nrows, v_ncols) = v_w.shape().dims2()?;
    if ncols != k_ncols || ncols != v_ncols {
        hanzo_ml::bail!("fast_mmvq fused_qkv: q/k/v ncols mismatch {ncols}, {k_ncols}, {v_ncols}");
    }

    let (b_size, k) = match xs.dims() {
        [b, k] => (*b, *k),
        [b, m, k] => (*b * *m, *k),
        other => hanzo_ml::bail!("fast_mmvq fused_qkv: unexpected input rank {other:?}"),
    };
    if k != ncols {
        hanzo_ml::bail!(
            "fast_mmvq fused_qkv: shape mismatch — weight ncols {ncols} vs input tail {k}"
        );
    }
    if b_size == 0 || b_size > MMVQ_MAX_BATCH {
        hanzo_ml::bail!(
            "fast_mmvq fused_qkv: batch size {b_size} out of supported range 1..={MMVQ_MAX_BATCH}"
        );
    }
    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        hanzo_ml::bail!(
            "fast_mmvq fused_qkv: input dtype must be BF16, F16, or F32, got {input_ty:?}"
        );
    }

    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        hanzo_ml::bail!("fast_mmvq fused_qkv: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();

    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks_per_row = k_padded / Q8_1_BLOCK_SIZE;
    let dst_row_bytes = num_blocks_per_row * Q8_1_TYPE_SIZE;
    let scratch_bytes = b_size * dst_row_bytes;

    let mut workspace = workspace_ensure(&dev, scratch_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;
    let stride_col_y = (k_padded / Q8_1_BLOCK_SIZE) as i32;
    let (q_ptr, _q_guard) = q_w.device_ptr_with_guard(&stream)?;
    let (k_ptr, _k_guard) = k_w.device_ptr_with_guard(&stream)?;
    let (v_ptr, _v_guard) = v_w.device_ptr_with_guard(&stream)?;
    let q_ptr = q_ptr as *const std::ffi::c_void;
    let k_ptr = k_ptr as *const std::ffi::c_void;
    let v_ptr = v_ptr as *const std::ffi::c_void;

    match input_ty {
        DType::BF16 => {
            let slice = xs_cuda.as_cuda_slice::<half::bf16>()?;
            let mut q_out = unsafe { dev.alloc::<half::bf16>(q_nrows * b_size)? };
            let mut k_out = unsafe { dev.alloc::<half::bf16>(k_nrows * b_size)? };
            let mut v_out = unsafe { dev.alloc::<half::bf16>(v_nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (q_out_ptr, _q_out_guard) = slice_ptr_mut_on_stream(&mut q_out, 0, &stream);
                let (k_out_ptr, _k_out_guard) = slice_ptr_mut_on_stream(&mut k_out, 0, &stream);
                let (v_out_ptr, _v_out_guard) = slice_ptr_mut_on_stream(&mut v_out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_bf16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        q_out_ptr as *mut std::ffi::c_void,
                        k_out_ptr as *mut std::ffi::c_void,
                        v_out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        q_nrows as i32,
                        k_nrows as i32,
                        v_nrows as i32,
                        stride_col_y,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            Ok((
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(q_out, dev.clone())),
                    output_shape(&xs, q_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(k_out, dev.clone())),
                    output_shape(&xs, k_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(v_out, dev.clone())),
                    output_shape(&xs, v_nrows),
                )),
            ))
        }
        DType::F16 => {
            let slice = xs_cuda.as_cuda_slice::<half::f16>()?;
            let mut q_out = unsafe { dev.alloc::<half::f16>(q_nrows * b_size)? };
            let mut k_out = unsafe { dev.alloc::<half::f16>(k_nrows * b_size)? };
            let mut v_out = unsafe { dev.alloc::<half::f16>(v_nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (q_out_ptr, _q_out_guard) = slice_ptr_mut_on_stream(&mut q_out, 0, &stream);
                let (k_out_ptr, _k_out_guard) = slice_ptr_mut_on_stream(&mut k_out, 0, &stream);
                let (v_out_ptr, _v_out_guard) = slice_ptr_mut_on_stream(&mut v_out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f16(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        q_out_ptr as *mut std::ffi::c_void,
                        k_out_ptr as *mut std::ffi::c_void,
                        v_out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        q_nrows as i32,
                        k_nrows as i32,
                        v_nrows as i32,
                        stride_col_y,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            Ok((
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(q_out, dev.clone())),
                    output_shape(&xs, q_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(k_out, dev.clone())),
                    output_shape(&xs, k_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(v_out, dev.clone())),
                    output_shape(&xs, v_nrows),
                )),
            ))
        }
        DType::F32 => {
            let slice = xs_cuda.as_cuda_slice::<f32>()?;
            let mut q_out = unsafe { dev.alloc::<f32>(q_nrows * b_size)? };
            let mut k_out = unsafe { dev.alloc::<f32>(k_nrows * b_size)? };
            let mut v_out = unsafe { dev.alloc::<f32>(v_nrows * b_size)? };

            {
                let (xs_ptr, _xs_guard) = slice_ptr_on_stream(slice, xs_offset, &stream);
                let (q_out_ptr, _q_out_guard) = slice_ptr_mut_on_stream(&mut q_out, 0, &stream);
                let (k_out_ptr, _k_out_guard) = slice_ptr_mut_on_stream(&mut k_out, 0, &stream);
                let (v_out_ptr, _v_out_guard) = slice_ptr_mut_on_stream(&mut v_out, 0, &stream);

                unsafe {
                    ffi::launch_mmvq_gguf_quantize_q8_1_f32(
                        xs_ptr as *const std::ffi::c_void,
                        scratch_ptr,
                        k as i32,
                        k_padded as i32,
                        b_size as i32,
                        stream_ptr,
                    );
                    launcher(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        scratch_ptr as *const std::ffi::c_void,
                        q_out_ptr as *mut std::ffi::c_void,
                        k_out_ptr as *mut std::ffi::c_void,
                        v_out_ptr as *mut std::ffi::c_void,
                        k as i32,
                        q_nrows as i32,
                        k_nrows as i32,
                        v_nrows as i32,
                        stride_col_y,
                        b_size as i32,
                        stream_ptr,
                    );
                }
            }

            Ok((
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(q_out, dev.clone())),
                    output_shape(&xs, q_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(k_out, dev.clone())),
                    output_shape(&xs, k_nrows),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(v_out, dev.clone())),
                    output_shape(&xs, v_nrows),
                )),
            ))
        }
        _ => unreachable!(),
    }
}

#[cfg(all(test, feature = "cuda"))]
mod fused_glu_oracle {
    //! Correctness gate for the K-quant fused GLU matvec. The fused kernel computes
    //! `silu(gate·x) * (up·x)` in one dispatch; the oracle recomputes the same value by
    //! dequantizing the SAME quantized gate/up weights to f32 and running a plain f32
    //! matmul, so weight-quantization error is excluded and only the kernel's own
    //! arithmetic (plus the q8_1 activation quantization it applies to `x`, and the
    //! f16/bf16 rounding of its output) is under test.
    //!
    //! The bound is scale-relative (`max|Δ| / max|ref|`), not per-element relative: the
    //! SwiGLU output crosses zero, where a per-element relative bound explodes on
    //! near-zero cancellation and reports false failures. A correct kernel lands near the
    //! q8_1 activation-quantization floor; a wrong block constant (QK/QI/VDR/vec_dot)
    //! produces order-one error.
    use super::*;
    use hanzo_ml::quantized::{GgmlDType, QTensor};
    use hanzo_ml::{Device, Tensor};

    fn deterministic(phase: f32, n: usize, dev: &Device) -> Result<Tensor> {
        // Signed, reproducible fill in [-1, 1]; distinct phase per operand.
        let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017 + phase).sin()).collect();
        Tensor::from_vec(v, n, dev)
    }

    fn scale_rel_err(dtype: GgmlDType, input_ty: DType, dev: &Device) -> Result<f32> {
        let cpu = Device::Cpu;
        // Decode-batch shape: K a multiple of the K-quant super-block (256).
        let (n, k, b) = (128usize, 512usize, 4usize);
        let wg = deterministic(0.3, n * k, &cpu)?.reshape((n, k))?;
        let wu = deterministic(1.7, n * k, &cpu)?.reshape((n, k))?;
        let gate_q = QTensor::quantize_onto(&wg, dtype, dev)?;
        let up_q = QTensor::quantize_onto(&wu, dtype, dev)?;
        let x = deterministic(2.9, b * k, dev)?
            .reshape((b, k))?
            .to_dtype(input_ty)?;

        let fused = fused_glu(&gate_q, &up_q, &x, GluActivationType::Silu)?.to_dtype(DType::F32)?;

        let wg_dq = gate_q.dequantize(dev)?;
        let wu_dq = up_q.dequantize(dev)?;
        let xf = x.to_dtype(DType::F32)?;
        let gate = xf.matmul(&wg_dq.t()?)?;
        let up = xf.matmul(&wu_dq.t()?)?;
        let reference = (gate.silu()? * up)?;

        let max_abs_diff = (&fused - &reference)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let max_abs_ref = reference.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(max_abs_diff / max_abs_ref.max(1e-6))
    }

    #[test]
    fn fused_glu_matches_dequant_oracle() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let dtypes = [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ];
        let inputs = [DType::F32, DType::F16, DType::BF16];
        let mut worst = 0f32;
        for &dt in &dtypes {
            for &it in &inputs {
                let err = scale_rel_err(dt, it, &dev)?;
                println!("fused_glu {dt:?} x {it:?}: scale-rel err = {err:.4e}");
                assert!(
                    err < 0.06,
                    "{dt:?}/{it:?} scale-rel err {err:.4e} exceeds 0.06 gate"
                );
                worst = worst.max(err);
            }
        }
        println!(
            "fused_glu oracle: WORST scale-rel err = {worst:.4e} over 30 (dtype x input) cases"
        );
        Ok(())
    }

    #[test]
    fn mmvq_vs_mmq_batch_parity() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (n, k) = (256usize, 512usize);
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| (((i * 2654435761 % 997) as f32) / 997.0 - 0.5) * 0.2)
            .collect();
        let w_gpu = Tensor::from_vec(w_data, (n, k), &dev)?;
        let m_sweep: &[usize] = &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 64,
        ];
        let x_all_data: Vec<f32> = (0..64 * k)
            .map(|i| (((i * 1103515245 + 12345) % 997) as f32 / 997.0 - 0.5) * 2.0)
            .collect();
        let x_all = Tensor::from_vec(x_all_data, (64, k), &dev)?;

        for &dt in &[
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
        ] {
            let qt = QTensor::quantize(&w_gpu, dt)?;
            let w_deq_f32 = qt.dequantize(&dev)?;
            let y_ref_all = x_all.matmul(&w_deq_f32.t()?)?;
            let y_mmq_m1 = super::super::fast_mmq::plain(&qt, &x_all.narrow(0, 0, 1)?)?;
            let y_mmvq_m1 = plain(&qt, &x_all.narrow(0, 0, 1)?)?;

            let mut worst_mmvq_vs_mmq = 0f32;
            let mut worst_mmq_row0 = 0f32;
            let mut worst_mmvq_row0 = 0f32;
            let mut worst_ref_rel = 0f32;

            for &m in m_sweep {
                let xm = x_all.narrow(0, 0, m)?;
                let y_ref = y_ref_all.narrow(0, 0, m)?;
                let ref_scale = y_ref.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-6);

                // Forced MMQ across every M in 1..=64.
                let y_mmq = super::super::fast_mmq::plain(&qt, &xm)?;
                let mmq_row0 = (&y_mmq.narrow(0, 0, 1)? - &y_mmq_m1)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let mmq_ref_rel =
                    (&y_mmq - &y_ref)?.abs()?.max_all()?.to_scalar::<f32>()? / ref_scale;
                worst_mmq_row0 = worst_mmq_row0.max(mmq_row0);
                worst_ref_rel = worst_ref_rel.max(mmq_ref_rel);
                assert!(
                    mmq_row0 < 1e-5,
                    "{dt:?} M={m}: forced MMQ row0 drift vs M=1 = {mmq_row0:.4e}"
                );
                assert!(
                    mmq_ref_rel < 0.02,
                    "{dt:?} M={m}: forced MMQ rel err vs FP32 dequant ref = {mmq_ref_rel:.4e}"
                );

                // Forced MMVQ across M=1..=8: compare against forced MMQ(M), MMVQ(1), and FP32 ref.
                if m <= MMVQ_MAX_BATCH {
                    let y_mmvq = plain(&qt, &xm)?;
                    let mmvq_vs_mmq = (&y_mmvq - &y_mmq)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    let mmvq_row0 = (&y_mmvq.narrow(0, 0, 1)? - &y_mmvq_m1)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    let mmvq_ref_rel =
                        (&y_mmvq - &y_ref)?.abs()?.max_all()?.to_scalar::<f32>()? / ref_scale;
                    worst_mmvq_vs_mmq = worst_mmvq_vs_mmq.max(mmvq_vs_mmq);
                    worst_mmvq_row0 = worst_mmvq_row0.max(mmvq_row0);
                    worst_ref_rel = worst_ref_rel.max(mmvq_ref_rel);
                    assert!(
                        mmvq_vs_mmq < 1e-5,
                        "{dt:?} M={m}: forced MMVQ vs MMQ max_diff={mmvq_vs_mmq:.4e} >= 1e-5"
                    );
                    assert!(
                        mmvq_row0 < 1e-5,
                        "{dt:?} M={m}: forced MMVQ row0 drift vs M=1 = {mmvq_row0:.4e}"
                    );
                    assert!(
                        mmvq_ref_rel < 0.02,
                        "{dt:?} M={m}: forced MMVQ rel err vs FP32 dequant ref = {mmvq_ref_rel:.4e}"
                    );
                }
            }
            println!(
                "{dt:?} M=1..64 sweep: worst mmvq_vs_mmq={worst_mmvq_vs_mmq:.2e} \
                 mmq_row0={worst_mmq_row0:.2e} mmvq_row0={worst_mmvq_row0:.2e} \
                 vs_fp32_ref_rel={worst_ref_rel:.4e}"
            );
        }
        Ok(())
    }

    #[test]
    fn mmvq_and_mmq_zero_block_finite() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (n, k) = (256usize, 512usize);
        let w_gpu = Tensor::ones((n, k), DType::F32, &dev)?;
        let qt = QTensor::quantize(&w_gpu, GgmlDType::Q4K)?;
        // All-zero activation block exercises the amax == 0 guard in both quantize kernels.
        let z1 = Tensor::zeros((1, 4, k), DType::BF16, &dev)?;
        let z2 = Tensor::zeros((2, 9, k), DType::BF16, &dev)?;
        let y_mmvq = plain(&qt, &z1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_mmq = super::super::fast_mmq::plain(&qt, &z2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(y_mmvq.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(y_mmq.iter().all(|v| v.is_finite() && *v == 0.0));
        Ok(())
    }

    #[test]
    fn mmvq_vs_mmq_bf16_and_fused_parity() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (n, k) = (256usize, 2048usize);
        let mk_w = |seed: usize| -> Result<Tensor> {
            let data: Vec<f32> = (0..n * k)
                .map(|i| ((((i + seed) * 2654435761 % 997) as f32) / 997.0 - 0.5) * 0.2)
                .collect();
            Tensor::from_vec(data, (n, k), &dev)
        };
        let x_bf16 = Tensor::from_vec(
            (0..16 * k)
                .map(|i| (((i * 1103515245 + 12345) % 997) as f32 / 997.0 - 0.5) * 2.0)
                .collect::<Vec<f32>>(),
            (16, k),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        for &dt in &[GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let q1 = QTensor::quantize(&mk_w(0)?, dt)?;
            let q2 = QTensor::quantize(&mk_w(1337)?, dt)?;
            let q3 = QTensor::quantize(&mk_w(7919)?, dt)?;

            let mut worst_plain_bf16 = 0f32;
            let mut worst_glu_bf16 = 0f32;
            let mut worst_qkv_bf16 = 0f32;
            for m in [1usize, 4, 8] {
                let xm = x_bf16.narrow(0, 0, m)?;
                let p_mmvq = plain(&q1, &xm)?.to_dtype(DType::F32)?;
                let p_mmq = super::super::fast_mmq::plain(&q1, &xm)?.to_dtype(DType::F32)?;
                let dp = (&p_mmvq - &p_mmq)?.abs()?.max_all()?.to_scalar::<f32>()?;
                worst_plain_bf16 = worst_plain_bf16.max(dp);

                let g_mmvq =
                    fused_glu(&q1, &q2, &xm, GluActivationType::Silu)?.to_dtype(DType::F32)?;
                let g_gate = super::super::fast_mmq::plain(&q1, &xm)?;
                let g_up = super::super::fast_mmq::plain(&q2, &xm)?;
                let g_mmq = (g_gate.silu()? * g_up)?.to_dtype(DType::F32)?;
                let dg = (&g_mmvq - &g_mmq)?.abs()?.max_all()?.to_scalar::<f32>()?;
                worst_glu_bf16 = worst_glu_bf16.max(dg);

                let (fq, fk, fv) = fused_qkv(&q1, &q2, &q3, &xm)?;
                let mq = super::super::fast_mmq::plain(&q1, &xm)?;
                let mk = super::super::fast_mmq::plain(&q2, &xm)?;
                let mv = super::super::fast_mmq::plain(&q3, &xm)?;
                let dq = (&fq.to_dtype(DType::F32)? - &mq.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let dk = (&fk.to_dtype(DType::F32)? - &mk.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let dv = (&fv.to_dtype(DType::F32)? - &mv.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                worst_qkv_bf16 = worst_qkv_bf16.max(dq.max(dk).max(dv));
            }
            println!(
                "{dt:?} BF16 K={k}: plain={worst_plain_bf16:.4e} fused_glu={worst_glu_bf16:.4e} fused_qkv={worst_qkv_bf16:.4e}"
            );
        }

        // Also check K=4096 (16 superblocks — e.g. Zen7 attn_output/ssm_out) for M=1 vs M=2..8
        // nwarps (8 vs 4) row0 drift and compare MMVQ vs MMQ latency on this GPU.
        let (n4, k4) = (2048usize, 4096usize);
        let w4_data: Vec<f32> = (0..n4 * k4)
            .map(|i| (((i * 2654435761 % 997) as f32) / 997.0 - 0.5) * 0.2)
            .collect();
        let q4k = QTensor::quantize(&Tensor::from_vec(w4_data, (n4, k4), &dev)?, GgmlDType::Q4K)?;
        let x4_f32 = Tensor::from_vec(
            (0..16 * k4)
                .map(|i| (((i * 1103515245 + 12345) % 997) as f32 / 997.0 - 0.5) * 2.0)
                .collect::<Vec<f32>>(),
            (16, k4),
            &dev,
        )?;
        let x4_bf16 = x4_f32.to_dtype(DType::BF16)?;

        let r0_mmvq_m1_f32 = plain(&q4k, &x4_f32.narrow(0, 0, 1)?)?;
        let r0_mmvq_m2_f32 = plain(&q4k, &x4_f32.narrow(0, 0, 2)?)?.narrow(0, 0, 1)?;
        let r0_mmvq_m1_bf16 = plain(&q4k, &x4_bf16.narrow(0, 0, 1)?)?.to_dtype(DType::F32)?;
        let r0_mmvq_m2_bf16 = plain(&q4k, &x4_bf16.narrow(0, 0, 2)?)?
            .narrow(0, 0, 1)?
            .to_dtype(DType::F32)?;
        let r0_mmq_m1_bf16 =
            super::super::fast_mmq::plain(&q4k, &x4_bf16.narrow(0, 0, 1)?)?.to_dtype(DType::F32)?;
        let r0_mmq_m16_bf16 = super::super::fast_mmq::plain(&q4k, &x4_bf16.narrow(0, 0, 16)?)?
            .narrow(0, 0, 1)?
            .to_dtype(DType::F32)?;
        let d_m1_m2_f32 = (&r0_mmvq_m1_f32 - &r0_mmvq_m2_f32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let d_m1_m2_bf16 = (&r0_mmvq_m1_bf16 - &r0_mmvq_m2_bf16)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let d_mmq_m1_m16_bf16 = (&r0_mmq_m1_bf16 - &r0_mmq_m16_bf16)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        println!(
            "Q4K K=4096 N=2048: mmvq(m1 vs m2) f32={d_m1_m2_f32:.4e} bf16={d_m1_m2_bf16:.4e} | mmq(m1 vs m16) bf16={d_mmq_m1_m16_bf16:.4e}"
        );

        let iters = 30usize;
        for m in [1usize, 2, 4, 8] {
            let xm = x4_bf16.narrow(0, 0, m)?;
            let _ = plain(&q4k, &xm)?;
            let _ = super::super::fast_mmq::plain(&q4k, &xm)?;
            dev.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = plain(&q4k, &xm)?;
            }
            dev.synchronize()?;
            let us_mmvq = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = super::super::fast_mmq::plain(&q4k, &xm)?;
            }
            dev.synchronize()?;
            let us_mmq = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("Q4K K=4096 N=2048 M={m}: mmvq={us_mmvq:.1}us mmq={us_mmq:.1}us");
        }
        Ok(())
    }
}
