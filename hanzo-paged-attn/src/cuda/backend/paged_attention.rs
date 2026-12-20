use crate::cuda::backend::slice_ptr;
use crate::cuda::ffi;
use crate::cuda::ffi::{
    paged_attention_v1_bf16, paged_attention_v1_f16, paged_attention_v1_f32,
    paged_attention_v2_bf16, paged_attention_v2_f16, paged_attention_v2_f32,
};
use crate::kv_quant::PackedKvFormat;
use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::cuda::cudarc::driver::DeviceSlice;
use hanzo_ml::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use hanzo_ml::{CpuStorage, CudaStorage, DType, Layout, Result, Shape, Storage, Tensor};
use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::{Mutex, OnceLock};

struct WorkspaceSlot {
    slice: CudaSlice<u8>,
    cap: usize,
}

type WsMap = Mutex<HashMap<hanzo_ml::cuda_backend::DeviceId, &'static Mutex<WorkspaceSlot>>>;

static PAGED_ATTN_V2_WORKSPACE: OnceLock<WsMap> = OnceLock::new();

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

fn workspace_ensure(
    dev: &hanzo_ml::cuda_backend::CudaDevice,
    bytes: usize,
) -> Result<(u64, std::sync::MutexGuard<'static, WorkspaceSlot>)> {
    let map = PAGED_ATTN_V2_WORKSPACE.get_or_init(|| Mutex::new(HashMap::new()));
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
    let ptr = slot.slice.device_ptr(slot.slice.stream()).0;
    Ok((ptr, slot))
}

struct PagedAttention {
    softmax_scale: f32,
    softcapping: f32,

    key_cache: Tensor,
    value_cache: Tensor,
    block_tables: Tensor,
    context_lens: Tensor,
    alibi_slopes: Option<Tensor>,
    max_context_len: usize,
    k_scale: Option<Tensor>,
    v_scale: Option<Tensor>,
    sinks: Option<Tensor>,
}

impl PagedAttention {
    fn cuda_fwd_t<
        T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        &self,
        q: &CudaStorage,
        q_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dtype = q.dtype();

        if self.key_cache.dtype() == DType::U32 {
            let dtype_code: u32 = match dtype {
                DType::F16 => 0,
                DType::BF16 => 1,
                DType::F32 => 2,
                other => hanzo_ml::bail!("dtype {other:?} is not supported"),
            };
            let dev = q.device();
            let out_shape = q_l.shape().clone();
            let (num_seqs, num_heads, head_size) = q_l.shape().dims3()?;

            let (kc, kc_l) = self.key_cache.storage_and_layout();
            let kc = match &*kc {
                Storage::Cuda(kc) => kc,
                _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
            };
            let (vc, vc_l) = self.value_cache.storage_and_layout();
            let vc = match &*vc {
                Storage::Cuda(vc) => vc,
                _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
            };
            let (bt, bt_l) = self.block_tables.storage_and_layout();
            let bt = match &*bt {
                Storage::Cuda(bt) => bt,
                _ => hanzo_ml::bail!("block_tables must be a cuda tensor"),
            };
            let (cl, cl_l) = self.context_lens.storage_and_layout();
            let cl = match &*cl {
                Storage::Cuda(cl) => cl,
                _ => hanzo_ml::bail!("context_lens must be a cuda tensor"),
            };

            let k_dims5 = kc_l.shape().dims5()?;
            let v_dims4 = vc_l.shape().dims4()?;
            let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
                hanzo_ml::Error::Msg(format!(
                    "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
                ))
            })?;
            let is_q3: u32 = match fmt {
                PackedKvFormat::Q4 { .. } => 0,
                PackedKvFormat::Q3 { .. } => 1,
                PackedKvFormat::Int8 { .. } => {
                    hanzo_ml::bail!(
                        "Int8 U32 KV cache is not supported on CUDA; use Q4, Q3, or F8E4M3"
                    )
                }
            };
            if head_size != fmt.head_size() {
                hanzo_ml::bail!(
                    "packed paged-attention head_size mismatch: q={head_size}, cache={}",
                    fmt.head_size()
                );
            }
            let (_num_blocks, num_kv_heads, block_size, _, _) = k_dims5;
            let (num_seqs_bt, max_num_blocks_per_seq) = bt_l.shape().dims2()?;
            if num_seqs_bt != num_seqs || num_seqs != cl_l.shape().dims1()? {
                hanzo_ml::bail!("packed paged-attention batch dimension mismatch");
            }

            let q_slice = q.as_cuda_slice::<T>()?.slice(q_l.start_offset()..);
            let (kc_ptr, _kc_guard) = slice_ptr(kc.as_cuda_slice::<u32>()?, kc_l.start_offset());
            let (vc_ptr, _vc_guard) = slice_ptr(vc.as_cuda_slice::<u32>()?, vc_l.start_offset());
            let bt_slice = bt.as_cuda_slice::<u32>()?.slice(bt_l.start_offset()..);
            let cl_slice = cl.as_cuda_slice::<u32>()?.slice(cl_l.start_offset()..);

            let _alibi_storage = self.alibi_slopes.as_ref().map(|a| a.storage_and_layout());
            let (alibi_ptr, _alibi_guard) = if let Some((ref s, l)) = _alibi_storage {
                let s = match &**s {
                    Storage::Cuda(s) => s,
                    _ => hanzo_ml::bail!("alibi_slopes must be a cuda tensor"),
                };
                let (p, g) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
                (p as *const f32, Some(g))
            } else {
                (std::ptr::null(), None)
            };

            let _sinks_storage = self.sinks.as_ref().map(|s| s.storage_and_layout());
            let (sinks_ptr, _sinks_guard) = if let Some((ref s, l)) = _sinks_storage {
                let s = match &**s {
                    Storage::Cuda(s) => s,
                    _ => hanzo_ml::bail!("sinks must be a cuda tensor"),
                };
                let (p, g) = slice_ptr(s.as_cuda_slice::<f32>()?, l.start_offset());
                (p as *const f32, Some(g))
            } else {
                (std::ptr::null(), None)
            };

            let partition_size = 512usize;
            let effective_max_ctx = (max_num_blocks_per_seq * block_size)
                .min(self.max_context_len)
                .max(1);
            let max_num_partitions = if num_seqs * num_heads > 512 {
                1
            } else {
                effective_max_ctx.div_ceil(partition_size)
            };

            let elem_count = out_shape.elem_count();
            let out = unsafe { dev.alloc::<T>(elem_count) }?;
            let (out_ptr, out_guard) = out.device_ptr(out.stream());
            let (q_ptr, _q_guard) = q_slice.device_ptr(q_slice.stream());
            let (bt_ptr, _bt_guard) = bt_slice.device_ptr(bt_slice.stream());
            let (cl_ptr, _cl_guard) = cl_slice.device_ptr(cl_slice.stream());

            let (exp_sums_ptr, max_logits_ptr, tmp_out_ptr, _ws_guard) = if max_num_partitions > 1 {
                let stat_elems = num_seqs * num_heads * max_num_partitions;
                let tmp_out_bytes = stat_elems * head_size * std::mem::size_of::<f32>();
                let stat_bytes = stat_elems * std::mem::size_of::<f32>();
                let tmp_off = 0;
                let exp_off = align_up(tmp_off + tmp_out_bytes, 16);
                let max_off = align_up(exp_off + stat_bytes, 16);
                let (ws_ptr, ws_guard) = workspace_ensure(dev, max_off + stat_bytes)?;
                (
                    (ws_ptr + exp_off as u64) as *mut f32,
                    (ws_ptr + max_off as u64) as *mut f32,
                    (ws_ptr + tmp_off as u64) as *mut f32,
                    Some(ws_guard),
                )
            } else {
                (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    None,
                )
            };

            unsafe {
                ffi::paged_attention_packed(
                    out_ptr as *const std::ffi::c_void,
                    exp_sums_ptr,
                    max_logits_ptr,
                    tmp_out_ptr,
                    q_ptr as *const std::ffi::c_void,
                    kc_ptr as *const std::ffi::c_void,
                    vc_ptr as *const std::ffi::c_void,
                    alibi_ptr,
                    sinks_ptr,
                    num_kv_heads as c_int,
                    self.softmax_scale,
                    self.softcapping,
                    bt_ptr as *const i32,
                    cl_ptr as *const i32,
                    block_size as c_int,
                    head_size as c_int,
                    num_seqs as c_int,
                    num_heads as c_int,
                    max_num_blocks_per_seq as c_int,
                    q_l.stride()[0] as c_int,
                    fmt.key_words_per_token() as c_int,
                    fmt.value_words_per_token() as c_int,
                    partition_size as c_int,
                    max_num_partitions as c_int,
                    is_q3,
                    dtype_code,
                    dev.cuda_stream().cu_stream(),
                );
            }
            drop(out_guard);
            return Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), out_shape));
        }

        let cache_dtype = match self.key_cache.dtype() {
            DType::F16 => 0,
            DType::BF16 => 1,
            DType::F32 => 2,
            DType::F8E4M3 => 3,
            dtype => hanzo_ml::bail!("cache dtype {dtype:?} is not supported"),
        };

        let dev = q.device();
        let out_shape = q_l.shape().clone();

        let (kc, kc_l) = self.key_cache.storage_and_layout();
        let kc = match &*kc {
            Storage::Cuda(kc) => kc,
            _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
        };

        let (vc, vc_l) = self.value_cache.storage_and_layout();
        let vc = match &*vc {
            Storage::Cuda(vc) => vc,
            _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
        };

        let (bt, bt_l) = self.block_tables.storage_and_layout();
        let bt = match &*bt {
            Storage::Cuda(bt) => bt,
            _ => hanzo_ml::bail!("block_tables must be a cuda tensor"),
        };

        let (cl, cl_l) = self.context_lens.storage_and_layout();
        let cl = match &*cl {
            Storage::Cuda(cl) => cl,
            _ => hanzo_ml::bail!("context_lens must be a cuda tensor"),
        };

        let q_rank = q_l.stride().len();
        let kc_rank = kc_l.stride().len();
        let vc_rank = vc_l.stride().len();

        if q_rank != 3 {
            hanzo_ml::bail!(
                "paged-attention expects `q` tensor to be of rank 3 \
                (q: {q_l:?})"
            )
        }

        if kc_rank != 5 {
            hanzo_ml::bail!(
                "paged-attention expects `key_cache` tensor to be of rank 5 \
                (key_cache: {kc_l:?})"
            )
        }

        if vc_rank != 4 {
            hanzo_ml::bail!(
                "paged-attention expects `value_cache` tensor to be of rank 4 \
                (value_cache: {vc_l:?})"
            )
        }

        // Get cuda slices for all tensors
        let q = q.as_cuda_slice::<T>()?;
        let (kc_ptr, _kc_guard) = if cache_dtype == 3 {
            slice_ptr(kc.as_cuda_slice::<F8E4M3>()?, kc_l.start_offset())
        } else {
            slice_ptr(kc.as_cuda_slice::<T>()?, kc_l.start_offset())
        };
        let (vc_ptr, _vc_guard) = if cache_dtype == 3 {
            slice_ptr(vc.as_cuda_slice::<F8E4M3>()?, vc_l.start_offset())
        } else {
            slice_ptr(vc.as_cuda_slice::<T>()?, vc_l.start_offset())
        };
        let cl = cl.as_cuda_slice::<u32>()?; // Should be i32!
        let bt = bt.as_cuda_slice::<u32>()?; // Should be i32!

        // Get cuda views for all tensors
        let q = q.slice(q_l.start_offset()..);
        let cl = cl.slice(cl_l.start_offset()..);
        let bt = bt.slice(bt_l.start_offset()..);

        let alibi_s_ptr = if let Some(alibi_slopes) = self.alibi_slopes.as_ref() {
            let (alibi_s, alibi_s_l) = alibi_slopes.storage_and_layout();
            let alibi_s = match &*alibi_s {
                Storage::Cuda(alibi_s) => alibi_s,
                _ => hanzo_ml::bail!("context_lens must be a cuda tensor"),
            };
            let alibi_s = alibi_s.as_cuda_slice::<f32>()?;
            let (alibi_s_ptr, _alibi_s_guard) = slice_ptr(alibi_s, alibi_s_l.start_offset());
            alibi_s_ptr as *const std::ffi::c_void
        } else {
            std::ptr::null()
        };

        let (k_scale_ptr, v_scale_ptr) =
            if let (Some(k_scale), Some(v_scale)) = (&self.k_scale, &self.v_scale) {
                if !crate::cuda::USE_FP8 {
                    hanzo_ml::bail!("FP8 is not supported on this system.");
                }

                let (ks, ks_l) = k_scale.storage_and_layout();
                let ks = match &*ks {
                    Storage::Cuda(ks) => ks,
                    _ => hanzo_ml::bail!("k_scale must be a cuda tensor"),
                };
                let ks = ks.as_cuda_slice::<f32>()?;
                let (ks, _ks_guard) = slice_ptr(ks, ks_l.start_offset());

                let (vs, vs_l) = v_scale.storage_and_layout();
                let vs = match &*vs {
                    Storage::Cuda(vs) => vs,
                    _ => hanzo_ml::bail!("v_scale must be a cuda tensor"),
                };
                let vs = vs.as_cuda_slice::<f32>()?;
                let (vs, _vs_guard) = slice_ptr(vs, vs_l.start_offset());

                (ks as *const f32, vs as *const f32)
            } else {
                (std::ptr::null(), std::ptr::null())
            };

        let sinks_ptr = if let Some(sinks) = self.sinks.as_ref() {
            let (s, s_l) = sinks.storage_and_layout();
            let s = match &*s {
                Storage::Cuda(s) => s,
                _ => hanzo_ml::bail!("sinks must be a cuda tensor"),
            };
            let s = s.as_cuda_slice::<f32>()?;
            let (s_ptr, _s_guard) = slice_ptr(s, s_l.start_offset());
            s_ptr as *const f32
        } else {
            std::ptr::null()
        };

        let (num_seqs, num_heads, head_size) = q_l.shape().dims3()?;
        if !(head_size == 64
            || head_size == 80
            || head_size == 96
            || head_size == 112
            || head_size == 128
            || head_size == 192
            || head_size == 256
            || head_size == 512)
        {
            hanzo_ml::bail!("`head_size` must be one of 64, 80, 96, 112, 128, 192, 256 or 512");
        }

        let (num_seqs_bt, max_num_blocks_per_seq) = bt_l.shape().dims2()?;

        if num_seqs_bt != num_seqs {
            hanzo_ml::bail!(
                "shape mismatch block_tables {:?}, expected {:?}",
                bt_l.shape(),
                (num_seqs, max_num_blocks_per_seq)
            )
        }

        let (num_blocks, num_kv_heads, head_size_kc, block_size, x) = kc_l.shape().dims5()?;
        if head_size_kc != head_size / x {
            hanzo_ml::bail!(
                "shape mismatch value_cache {:?}, expected {:?}",
                vc_l.shape(),
                (num_blocks, num_kv_heads, head_size / x, block_size, x)
            )
        }

        if (num_blocks, num_kv_heads, head_size, block_size) != vc_l.shape().dims4()? {
            hanzo_ml::bail!(
                "shape mismatch key_cache {:?} and value_cache {:?}",
                kc_l.shape(),
                vc_l.shape()
            )
        }

        if (num_seqs) != cl_l.shape().dims1()? {
            hanzo_ml::bail!(
                "shape mismatch context_lens {:?}, expected {:?}",
                cl_l.shape(),
                (num_seqs)
            )
        }

        let q_stride = q_l.stride()[0];
        let kv_block_stride = kc_l.stride()[0];
        let kv_head_stride = kc_l.stride()[1];

        let partition_size = 512;
        let effective_max_context_len =
            (max_num_blocks_per_seq * block_size).min(self.max_context_len);
        let max_num_partitions = effective_max_context_len.div_ceil(partition_size);
        let use_v1 = (max_num_partitions == 1 || num_seqs * num_heads > 512)
            && partition_size % block_size == 0;

        let elem_count = out_shape.elem_count();
        let out = unsafe { dev.alloc::<T>(elem_count) }?;

        let (out_ptr, out_guard) = out.device_ptr(out.stream());
        let (q_ptr, _q_guard) = q.device_ptr(q.stream());
        let (bt_ptr, _bt_guard) = bt.device_ptr(bt.stream());
        let (cl_ptr, _cl_guard) = cl.device_ptr(cl.stream());

        if use_v1 {
            let paged_attention_v1_func = match dtype {
                DType::F16 => paged_attention_v1_f16,
                DType::BF16 => paged_attention_v1_bf16,
                DType::F32 => paged_attention_v1_f32,
                dtype => hanzo_ml::bail!("dtype {dtype:?} is not supported"),
            };
            unsafe {
                paged_attention_v1_func(
                    out_ptr as *const std::ffi::c_void,
                    q_ptr as *const std::ffi::c_void,
                    kc_ptr as *const std::ffi::c_void,
                    vc_ptr as *const std::ffi::c_void,
                    alibi_s_ptr,
                    num_kv_heads as c_int,
                    self.softmax_scale,
                    self.softcapping,
                    bt_ptr as *const i32,
                    cl_ptr as *const i32,
                    block_size as c_int,
                    effective_max_context_len as c_int,
                    num_seqs as c_int,
                    num_heads as c_int,
                    head_size as c_int,
                    max_num_blocks_per_seq as c_int,
                    q_stride as c_int,
                    kv_block_stride as c_int,
                    kv_head_stride as c_int,
                    dev.cuda_stream().cu_stream(),
                    cache_dtype,
                    k_scale_ptr,
                    v_scale_ptr,
                    sinks_ptr,
                )
            }
        } else {
            let tmp_out_shape = Shape::from((num_seqs, num_heads, max_num_partitions, head_size));
            let exp_sums_shape = Shape::from((num_seqs, num_heads, max_num_partitions));
            let tmp_out_bytes = tmp_out_shape.elem_count() * std::mem::size_of::<T>();
            let exp_sums_bytes = exp_sums_shape.elem_count() * std::mem::size_of::<f32>();
            let tmp_out_offset = 0;
            let exp_sums_offset = align_up(tmp_out_offset + tmp_out_bytes, 16);
            let max_logits_offset = align_up(exp_sums_offset + exp_sums_bytes, 16);
            let workspace_bytes = max_logits_offset + exp_sums_bytes;
            let (workspace_ptr, _workspace_guard) = workspace_ensure(dev, workspace_bytes)?;

            let tmp_out_ptr = (workspace_ptr + tmp_out_offset as u64) as *mut std::ffi::c_void;
            let exp_sums_ptr = (workspace_ptr + exp_sums_offset as u64) as *mut f32;
            let max_logits_ptr = (workspace_ptr + max_logits_offset as u64) as *mut f32;

            let paged_attention_v2_func = match dtype {
                DType::F16 => paged_attention_v2_f16,
                DType::BF16 => paged_attention_v2_bf16,
                DType::F32 => paged_attention_v2_f32,
                dtype => hanzo_ml::bail!("dtype {dtype:?} is not supported"),
            };
            unsafe {
                paged_attention_v2_func(
                    out_ptr as *const std::ffi::c_void,
                    exp_sums_ptr as *const f32,
                    max_logits_ptr as *const f32,
                    tmp_out_ptr as *const std::ffi::c_void,
                    q_ptr as *const std::ffi::c_void,
                    kc_ptr as *const std::ffi::c_void,
                    vc_ptr as *const std::ffi::c_void,
                    alibi_s_ptr,
                    num_kv_heads as c_int,
                    self.softmax_scale,
                    self.softcapping,
                    bt_ptr as *const i32,
                    cl_ptr as *const i32,
                    block_size as c_int,
                    effective_max_context_len as c_int,
                    num_seqs as c_int,
                    num_heads as c_int,
                    head_size as c_int,
                    max_num_blocks_per_seq as c_int,
                    q_stride as c_int,
                    kv_block_stride as c_int,
                    kv_head_stride as c_int,
                    dev.cuda_stream().cu_stream(),
                    cache_dtype,
                    k_scale_ptr,
                    v_scale_ptr,
                    sinks_ptr,
                )
            }
        }

        drop(out_guard);

        let out = CudaStorage::wrap_cuda_slice(out, dev.clone());
        Ok((out, out_shape))
    }
}

impl hanzo_ml::CustomOp1 for PagedAttention {
    fn name(&self) -> &'static str {
        "paged-attention"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for paged-attention")
    }

    fn cuda_fwd(&self, q: &CudaStorage, q_l: &Layout) -> Result<(CudaStorage, Shape)> {
        match q.dtype() {
            DType::F32 => self.cuda_fwd_t::<f32>(q, q_l),
            DType::F16 => self.cuda_fwd_t::<f16>(q, q_l),
            DType::BF16 => self.cuda_fwd_t::<bf16>(q, q_l),
            dt => hanzo_ml::bail!("paged-attention is only supported for f32/f16/bf16 ({dt:?})"),
        }
    }
}

/// PagedAttention layer.
///
/// This implements scaled dot-product attention, `softmax(Q @ K^T . softmax_scale) @ V`.
/// Multi-query and grouped-query attention are supported by using tensors key_cache and value_cache
/// with fewer heads than q, the number of heads in k and v has to be divisible by the number of heads in q.
///
/// # Arguments
///
/// * `q` - Query tensor with shape `(num_sequences, num_heads_q, head_size)`.
/// * `key_cache` - Key cache paged tensor of shape `(num_blocks, num_heads_kv, head_size / x, block_size, x)`
///   with `x` being the size of an element in bytes.
/// * `value_cache` - Value cache paged tensor of shape `(num_blocks, num_heads_kv, head_size, block_size)`.
/// * `block_tables` - Padded table associating blocks to each sequence of shape `(num_sequences, max_context_len // block_size)`
/// * `context_lens` - Tensor associating lengths to each sequence of shape `(num_sequences)`
/// * `max_context_len` - Max of `context_len`
/// * `softmax_scale` - scaling factor
/// * `softcapping`- Softcapping value as in Gemma 2. Using 1.0 means do nothing.
/// * `alibi_slopes`- Optional alibi slopes, `(num_heads_q)`.
///
/// The resulting tensor has dimensions `(num_sequences, num_heads_q, head_size)`.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention(
    q: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    alibi_slopes: Option<&Tensor>,
    max_context_len: usize,
    softmax_scale: f32,
    softcapping: f32,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let op = PagedAttention {
        softmax_scale,
        key_cache: key_cache.clone(),
        value_cache: value_cache.clone(),
        block_tables: block_tables.clone(),
        context_lens: context_lens.clone(),
        max_context_len,
        softcapping,
        alibi_slopes: alibi_slopes.cloned(),
        k_scale: k_scale.cloned(),
        v_scale: v_scale.cloned(),
        sinks: sinks
            .map(|s| s.to_dtype(hanzo_ml::DType::F32))
            .transpose()?,
    };
    q.apply_op1(op)
}

fn update_cache<
    T: hanzo_ml::cuda_backend::CudaDType + hanzo_ml::cuda_backend::cudarc::driver::DeviceRepr,
>(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    let dtype = key.dtype();

    let internal_type = match dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        dtype => hanzo_ml::bail!("dtype {dtype:?} is not supported"),
    };

    if key_cache.dtype() == DType::U32 {
        let (k, k_l) = key.storage_and_layout();
        let k = match &*k {
            Storage::Cuda(k) => k,
            _ => hanzo_ml::bail!("key must be a cuda tensor"),
        };
        let (v, v_l) = value.storage_and_layout();
        let v = match &*v {
            Storage::Cuda(v) => v,
            _ => hanzo_ml::bail!("value must be a cuda tensor"),
        };
        let (kc, kc_l) = key_cache.storage_and_layout();
        let kc = match &*kc {
            Storage::Cuda(kc) => kc,
            _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
        };
        let (vc, vc_l) = value_cache.storage_and_layout();
        let vc = match &*vc {
            Storage::Cuda(vc) => vc,
            _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
        };
        let (s, s_l) = slot_mapping.storage_and_layout();
        let s = match &*s {
            Storage::Cuda(s) => s,
            _ => hanzo_ml::bail!("slot_mapping must be a cuda tensor"),
        };

        let (num_tokens, num_heads, head_size) = k_l.shape().dims3()?;
        if (num_tokens, num_heads, head_size) != v_l.shape().dims3()? {
            hanzo_ml::bail!("shape mismatch k {:?} and v {:?}", k_l.shape(), v_l.shape());
        }
        let k_dims5 = kc_l.shape().dims5()?;
        let v_dims4 = vc_l.shape().dims4()?;
        let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
            ))
        })?;
        let is_q3: u32 = match fmt {
            PackedKvFormat::Q4 { .. } => 0,
            PackedKvFormat::Q3 { .. } => 1,
            PackedKvFormat::Int8 { .. } => {
                hanzo_ml::bail!("Int8 U32 KV cache is not supported on CUDA; use Q4, Q3, or F8E4M3")
            }
        };
        if head_size != fmt.head_size() || num_heads != k_dims5.1 {
            hanzo_ml::bail!("packed reshape_and_cache shape mismatch");
        }
        let dev = k.device();
        let k_s = k.as_cuda_slice::<T>()?.slice(k_l.start_offset()..);
        let v_s = v.as_cuda_slice::<T>()?.slice(v_l.start_offset()..);
        let s_s = s.as_cuda_slice::<i64>()?.slice(s_l.start_offset()..);
        let (kc_ptr, _kc_guard) = slice_ptr(kc.as_cuda_slice::<u32>()?, kc_l.start_offset());
        let (vc_ptr, _vc_guard) = slice_ptr(vc.as_cuda_slice::<u32>()?, vc_l.start_offset());
        let (k_ptr, _k_guard) = k_s.device_ptr(k_s.stream());
        let (v_ptr, _v_guard) = v_s.device_ptr(v_s.stream());
        let (s_ptr, _s_guard) = s_s.device_ptr(s_s.stream());

        unsafe {
            ffi::reshape_and_cache_packed(
                k_ptr as *const core::ffi::c_void,
                v_ptr as *const core::ffi::c_void,
                kc_ptr as *const core::ffi::c_void,
                vc_ptr as *const core::ffi::c_void,
                s_ptr as *const core::ffi::c_long,
                num_tokens as c_int,
                num_heads as c_int,
                head_size as c_int,
                k_dims5.2 as c_int,
                k_l.stride()[0] as c_int,
                v_l.stride()[0] as c_int,
                fmt.key_words_per_token() as c_int,
                fmt.value_words_per_token() as c_int,
                is_q3,
                internal_type,
                dev.cuda_stream().cu_stream(),
            );
        }
        return Ok(());
    }

    let cache_dtype = match key_cache.dtype() {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        DType::F8E4M3 => 3,
        dtype => hanzo_ml::bail!("cache dtype {dtype:?} is not supported"),
    };

    let (k, k_l) = key.storage_and_layout();
    let k = match &*k {
        Storage::Cuda(k) => k,
        _ => hanzo_ml::bail!("key must be a cuda tensor"),
    };

    let (v, v_l) = value.storage_and_layout();
    let v = match &*v {
        Storage::Cuda(v) => v,
        _ => hanzo_ml::bail!("value must be a cuda tensor"),
    };

    let (kc, kc_l) = key_cache.storage_and_layout();
    let kc = match &*kc {
        Storage::Cuda(kc) => kc,
        _ => hanzo_ml::bail!("key_cache must be a cuda tensor"),
    };

    let (vc, vc_l) = value_cache.storage_and_layout();
    let vc = match &*vc {
        Storage::Cuda(vc) => vc,
        _ => hanzo_ml::bail!("value_cache must be a cuda tensor"),
    };

    let (s, s_l) = slot_mapping.storage_and_layout();
    let s = match &*s {
        Storage::Cuda(s) => s,
        _ => hanzo_ml::bail!("slot_mapping must be a cuda tensor"),
    };

    let k_rank = k_l.stride().len();
    let v_rank = v_l.stride().len();
    let kc_rank = kc_l.stride().len();
    let vc_rank = vc_l.stride().len();

    if k_rank != 3 || v_rank != 3 {
        hanzo_ml::bail!("paged-attention expects input tensors of rank 3 (k: {k_l:?}, v: {v_l:?})")
    }

    if kc_rank != 5 {
        hanzo_ml::bail!(
            "paged-attention expects `key_cache` tensor to be of rank 5 \
                (key_cache: {kc_l:?})"
        )
    }

    if vc_rank != 4 {
        hanzo_ml::bail!(
            "paged-attention expects `value_cache` tensor to be of rank 4 \
                (value_cache: {vc_l:?})"
        )
    }

    let dev = k.device();

    // Get cuda slices for all tensors
    let k = k.as_cuda_slice::<T>()?;
    let v = v.as_cuda_slice::<T>()?;
    let s = s.as_cuda_slice::<i64>()?;

    // For FP8 cache, we need to get as u8 slices instead
    let ((kc_ptr, _kc_guard), (vc_ptr, _vc_guard)) = if cache_dtype == 3 {
        if !crate::cuda::USE_FP8 {
            hanzo_ml::bail!("FP8 is not supported on this system.");
        }

        let kc = kc.as_cuda_slice::<F8E4M3>()?;
        let vc = vc.as_cuda_slice::<F8E4M3>()?;
        (
            slice_ptr(kc, kc_l.start_offset()),
            slice_ptr(vc, vc_l.start_offset()),
        )
    } else {
        let kc = kc.as_cuda_slice::<T>()?;
        let vc = vc.as_cuda_slice::<T>()?;
        (
            slice_ptr(kc, kc_l.start_offset()),
            slice_ptr(vc, vc_l.start_offset()),
        )
    };

    // Get cuda views for all tensors
    let k = k.slice(k_l.start_offset()..);
    let v = v.slice(v_l.start_offset()..);
    let s = s.slice(s_l.start_offset()..);

    let (k_scale_ptr, v_scale_ptr) = if let (Some(k_scale), Some(v_scale)) = (k_scale, v_scale) {
        if !crate::cuda::USE_FP8 {
            hanzo_ml::bail!("FP8 is not supported on this system.");
        }

        let (ks, ks_l) = k_scale.storage_and_layout();
        let ks = match &*ks {
            Storage::Cuda(ks) => ks,
            _ => hanzo_ml::bail!("k_scale must be a cuda tensor"),
        };
        let ks = ks.as_cuda_slice::<f32>()?;
        let (ks, _ks_guard) = slice_ptr(ks, ks_l.start_offset());

        let (vs, vs_l) = v_scale.storage_and_layout();
        let vs = match &*vs {
            Storage::Cuda(vs) => vs,
            _ => hanzo_ml::bail!("v_scale must be a cuda tensor"),
        };
        let vs = vs.as_cuda_slice::<f32>()?;
        let (vs, _vs_guard) = slice_ptr(vs, vs_l.start_offset());

        (ks as *const f32, vs as *const f32)
    } else {
        (std::ptr::null(), std::ptr::null())
    };

    let (num_tokens, num_heads, head_size) = k_l.shape().dims3()?;
    if (num_tokens, num_heads, head_size) != v_l.shape().dims3()? {
        hanzo_ml::bail!("shape mismatch k {:?} and v {:?}", k_l.shape(), v_l.shape())
    }

    let (num_blocks, num_heads_kc, head_size_kc, block_size, x) = kc_l.shape().dims5()?;
    if num_heads_kc != num_heads || head_size_kc != head_size / x {
        hanzo_ml::bail!(
            "shape mismatch value_cache {:?}, expected {:?}",
            vc_l.shape(),
            (num_blocks, num_heads, head_size / x, block_size, x)
        )
    }

    if (num_blocks, num_heads, head_size, block_size) != vc_l.shape().dims4()? {
        hanzo_ml::bail!(
            "shape mismatch key_cache {:?} and value_cache {:?}",
            kc_l.shape(),
            vc_l.shape()
        )
    }

    if (num_tokens) != s_l.shape().dims1()? {
        hanzo_ml::bail!(
            "shape mismatch slot_mapping {:?}, expected {:?}",
            s_l.shape(),
            (num_tokens)
        )
    }

    let key_stride = k_l.stride()[0] as c_int;
    let value_stride = v_l.stride()[0] as c_int;

    let (k_ptr, _k_guard) = k.device_ptr(k.stream());
    let (v_ptr, _v_guard) = v.device_ptr(v.stream());
    let (s_ptr, _s_guard) = s.device_ptr(s.stream());

    unsafe {
        ffi::reshape_and_cache(
            k_ptr as *const core::ffi::c_void,
            v_ptr as *const core::ffi::c_void,
            kc_ptr as *const core::ffi::c_void,
            vc_ptr as *const core::ffi::c_void,
            s_ptr as *const core::ffi::c_long,
            num_tokens as c_int,
            num_heads as c_int,
            head_size as c_int,
            block_size as c_int,
            x as c_int,
            key_stride,
            value_stride,
            dev.cuda_stream().cu_stream(),
            internal_type,
            cache_dtype,
            k_scale_ptr,
            v_scale_ptr,
        )
    }
    Ok(())
}

/// Insert key and values at the provided slot mapping inside the key value paged cache
///
/// # Arguments
///
/// * `key` - Key tensor of shape `(num_tokens, num_heads, head_size)`.
/// * `value` - Value tensor of shape `(num_tokens, num_heads, head_size)`.
/// * `key_cache` - Key cache paged tensor of shape `(num_blocks, num_heads, head_size / x, block_size, x)`
///   with `x` being the size of an element in bytes.
/// * `value_cache` - Value cache paged tensor of shape `(num_blocks, num_heads, head_size, block_size)`.
/// * `slot_mapping` - Mapping associating a slot to each token of shape `(num_tokens)`.
pub fn reshape_and_cache(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    match key.dtype() {
        DType::F16 => update_cache::<f16>(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
        DType::BF16 => update_cache::<bf16>(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
        DType::F32 => update_cache::<f32>(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
        dt => {
            hanzo_ml::bail!("reshape_and_cache is only supported for f32, f16 and bf16 ({dt:?})")
        }
    }
}
