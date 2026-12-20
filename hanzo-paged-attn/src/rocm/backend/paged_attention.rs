// ROCm/HIP backend for PagedAttention decode (v1, and the partitioned v2 long
// contexts need) + reshape_and_cache.
//
// This mirrors src/cuda/backend/paged_attention.rs, retargeted onto hanzo-ml's
// RocmStorage / RocmDevice. The kernels live in ../../rocm/*.hip.cpp and are
// reached through the extern "C" bindings in ../ffi.rs.
//
// KEYSTONE: `context_lens` is passed as a DEVICE pointer; the kernel reads the
// per-sequence length from device memory. The launch parameters depend only on
// the static shapes (num_seqs, num_heads, head_size), never on a host-side
// seqlen, which is what enables decode hipGraph capture later.

use crate::kv_quant::PackedKvFormat;
use crate::rocm::ffi;
use crate::scratch_pool::{PartitionScratchLayout, ScratchPool};
use half::{bf16, f16};
use hanzo_ml::backend::{BackendDevice, BackendStorage};
use hanzo_ml::rocm_backend::{RocmDevice, RocmStorage, RocmStorageSlice, SendSyncDeviceMemory};
use hanzo_ml::{CpuStorage, DType, DeviceLocation, Layout, Result, Shape, Storage, Tensor};
use std::ffi::c_int;
use std::sync::OnceLock;

/// Per-`(gpu_id, stream_raw)` grow-only `f32` scratch pool holding packed
/// `(tmp_out, exp_sums, max_logits)` for partitioned ROCm PagedAttention
/// (`rocm_paged_attention_packed` Q4/Q3 when `max_num_partitions > 1` and
/// `paged_attention_v2_*`). Eliminates 3× per-layer `hipMalloc`/`hipFree`
/// calls and synchronous HIP pool barriers above `seq_len > 2048`.
static ROCM_PARTITION_SCRATCH: OnceLock<ScratchPool<(usize, usize), SendSyncDeviceMemory<f32>>> =
    OnceLock::new();

fn with_rocm_partition_scratch<F, R>(
    dev: &RocmDevice,
    stream_raw: i64,
    layout: PartitionScratchLayout,
    f: F,
) -> Result<R>
where
    F: FnOnce(*mut f32, *mut f32, *mut f32) -> Result<R>,
{
    let pool = ROCM_PARTITION_SCRATCH.get_or_init(ScratchPool::new);
    let gpu_id = match dev.location() {
        DeviceLocation::Rocm { gpu_id } => gpu_id,
        _ => 0,
    };
    let key = (gpu_id, stream_raw as usize);
    pool.with_buffer(
        key,
        layout.total_floats,
        SendSyncDeviceMemory::count,
        || dev.synchronize(),
        |cap| dev.alloc::<f32>(cap),
        |buf| {
            let base = buf.as_ptr() as *mut f32;
            let (tmp_ptr, exp_ptr, max_ptr) = unsafe {
                (
                    base.add(layout.tmp_out_off),
                    base.add(layout.exp_sums_off),
                    base.add(layout.max_logits_off),
                )
            };
            f(exp_ptr, max_ptr, tmp_ptr)
        },
    )
}

/// Element pointer (byte address) into a ROCm storage slice at `offset`
/// elements. `RocmStorageSlice::offset_ptr` is private, so match the variant and
/// use the public `SendSyncDeviceMemory::offset_ptr` on the inner buffer (the
/// same idiom the in-tree rocm ops use).
fn slice_ptr_at(slice: &RocmStorageSlice, offset: usize) -> *const std::ffi::c_void {
    use RocmStorageSlice::*;
    unsafe {
        match slice {
            U8(m) | F8E4M3(m) => m.offset_ptr(offset),
            U32(m) => m.offset_ptr(offset),
            I16(m) => m.offset_ptr(offset),
            I32(m) => m.offset_ptr(offset),
            I64(m) => m.offset_ptr(offset),
            BF16(m) => m.offset_ptr(offset),
            F16(m) => m.offset_ptr(offset),
            F32(m) => m.offset_ptr(offset),
            F64(m) => m.offset_ptr(offset),
        }
    }
    .cast_const()
}

/// Tokens per v2 partition. Must equal `PARTITION_SIZE` in paged_attention.hip.cpp:
/// the scratch sized here is indexed there.
const V2_PARTITION_SIZE: usize = 512;

/// Reads a launcher's HIP status, naming the kernel, so a refused launch is reported
/// where it happened rather than by the next kernel to touch the device.
fn launched(status: c_int, kernel: &str, max_context_len: usize) -> Result<()> {
    if status != 0 {
        hanzo_ml::bail!(
            "{kernel} launch failed: HIP error {status} (max_context_len {max_context_len})"
        );
    }
    Ok(())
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

fn scale_ptr_rocm(scale: Option<&Tensor>) -> Result<*const f32> {
    let Some(t) = scale else {
        return Ok(std::ptr::null());
    };
    if t.dtype() != DType::F32 {
        hanzo_ml::bail!("ROCm FP8 KV scale must be F32, got {:?}", t.dtype());
    }
    let (s, l) = t.storage_and_layout();
    let Storage::Rocm(rs) = &*s else {
        hanzo_ml::bail!("ROCm FP8 KV scale must be a ROCm tensor");
    };
    Ok(slice_ptr_at(&rs.slice, l.start_offset()) as *const f32)
}

impl PagedAttention {
    fn rocm_fwd_inner(&self, q: &RocmStorage, q_l: &Layout) -> Result<(RocmStorage, Shape)> {
        let dtype = q.dtype();

        if self.key_cache.dtype() == DType::U32 {
            let dtype_code: u32 = match dtype {
                DType::F16 => 0,
                DType::BF16 => 1,
                DType::F32 => 2,
                dt => {
                    hanzo_ml::bail!("packed paged-attention on rocm supports f16/bf16/f32 ({dt:?})")
                }
            };
            let dev = q.device().clone();
            let out_shape = q_l.shape().clone();
            let (num_seqs, num_heads, head_size) = q_l.shape().dims3()?;

            let (kc, kc_l) = self.key_cache.storage_and_layout();
            let kc = match &*kc {
                Storage::Rocm(kc) => kc,
                _ => hanzo_ml::bail!("key_cache must be a rocm tensor"),
            };
            let (vc, vc_l) = self.value_cache.storage_and_layout();
            let vc = match &*vc {
                Storage::Rocm(vc) => vc,
                _ => hanzo_ml::bail!("value_cache must be a rocm tensor"),
            };
            let (bt, bt_l) = self.block_tables.storage_and_layout();
            let bt = match &*bt {
                Storage::Rocm(bt) => bt,
                _ => hanzo_ml::bail!("block_tables must be a rocm tensor"),
            };
            let (cl, cl_l) = self.context_lens.storage_and_layout();
            let cl = match &*cl {
                Storage::Rocm(cl) => cl,
                _ => hanzo_ml::bail!("context_lens must be a rocm tensor"),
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
                    hanzo_ml::bail!("Int8 U32 KV cache is not supported on ROCm; use Q4 or Q3")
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

            let kc_ptr = slice_ptr_at(&kc.slice, kc_l.start_offset());
            let vc_ptr = slice_ptr_at(&vc.slice, vc_l.start_offset());
            let bt_ptr = slice_ptr_at(&bt.slice, bt_l.start_offset()) as *const c_int;
            let cl_ptr = slice_ptr_at(&cl.slice, cl_l.start_offset()) as *const c_int;
            let alibi_ptr = if let Some(alibi_slopes) = self.alibi_slopes.as_ref() {
                let (a, a_l) = alibi_slopes.storage_and_layout();
                let a = match &*a {
                    Storage::Rocm(a) => a,
                    _ => hanzo_ml::bail!("alibi_slopes must be a rocm tensor"),
                };
                slice_ptr_at(&a.slice, a_l.start_offset()) as *const f32
            } else {
                std::ptr::null()
            };
            let sinks_ptr = if let Some(sinks) = self.sinks.as_ref() {
                let (s, s_l) = sinks.storage_and_layout();
                let s = match &*s {
                    Storage::Rocm(s) => s,
                    _ => hanzo_ml::bail!("sinks must be a rocm tensor"),
                };
                slice_ptr_at(&s.slice, s_l.start_offset()) as *const f32
            } else {
                std::ptr::null()
            };

            let partition_size = V2_PARTITION_SIZE;
            let effective_max_ctx = (max_num_blocks_per_seq * block_size)
                .min(self.max_context_len)
                .max(1);
            let max_num_partitions = if num_seqs * num_heads > 512 {
                1
            } else {
                effective_max_ctx.div_ceil(partition_size)
            };

            let elem_count = out_shape.elem_count();
            let stream_raw = dev.stream().as_raw() as i64;
            let q_ptr = slice_ptr_at(&q.slice, q_l.start_offset());

            let run_packed =
                |exp_ptr: *mut f32, max_ptr: *mut f32, tmp_ptr: *mut f32| -> Result<RocmStorage> {
                    macro_rules! launch_packed {
                        ($variant:ident, $ty:ty) => {{
                            let out = dev.alloc::<$ty>(elem_count)?;
                            let status = unsafe {
                                ffi::rocm_paged_attention_packed(
                                    out.as_ptr() as *const std::ffi::c_void,
                                    exp_ptr,
                                    max_ptr,
                                    tmp_ptr,
                                    q_ptr,
                                    kc_ptr,
                                    vc_ptr,
                                    alibi_ptr,
                                    sinks_ptr,
                                    num_kv_heads as c_int,
                                    self.softmax_scale,
                                    self.softcapping,
                                    bt_ptr,
                                    cl_ptr,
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
                                    stream_raw,
                                )
                            };
                            launched(status, "rocm_paged_attention_packed", effective_max_ctx)?;
                            RocmStorage {
                                slice: RocmStorageSlice::$variant(out),
                                device: dev.clone(),
                            }
                        }};
                    }

                    let out = match dtype {
                        DType::F16 => launch_packed!(F16, f16),
                        DType::BF16 => launch_packed!(BF16, bf16),
                        DType::F32 => launch_packed!(F32, f32),
                        _ => unreachable!(),
                    };
                    Ok(out)
                };

            let out = if max_num_partitions > 1 {
                let layout =
                    PartitionScratchLayout::new(num_seqs, num_heads, head_size, max_num_partitions);
                with_rocm_partition_scratch(&dev, stream_raw, layout, run_packed)?
            } else {
                run_packed(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )?
            };
            return Ok((out, out_shape));
        }

        let cache_dtype = match self.key_cache.dtype() {
            DType::F16 => 0u32,
            DType::BF16 => 1,
            DType::F32 => 2,
            DType::F8E4M3 => 3,
            dtype => hanzo_ml::bail!("cache dtype {dtype:?} is not supported on rocm"),
        };

        let dev = q.device().clone();
        let out_shape = q_l.shape().clone();

        let (kc, kc_l) = self.key_cache.storage_and_layout();
        let kc = match &*kc {
            Storage::Rocm(kc) => kc,
            _ => hanzo_ml::bail!("key_cache must be a rocm tensor"),
        };

        let (vc, vc_l) = self.value_cache.storage_and_layout();
        let vc = match &*vc {
            Storage::Rocm(vc) => vc,
            _ => hanzo_ml::bail!("value_cache must be a rocm tensor"),
        };

        let (bt, bt_l) = self.block_tables.storage_and_layout();
        let bt = match &*bt {
            Storage::Rocm(bt) => bt,
            _ => hanzo_ml::bail!("block_tables must be a rocm tensor"),
        };

        let (cl, cl_l) = self.context_lens.storage_and_layout();
        let cl = match &*cl {
            Storage::Rocm(cl) => cl,
            _ => hanzo_ml::bail!("context_lens must be a rocm tensor"),
        };

        let q_rank = q_l.stride().len();
        let kc_rank = kc_l.stride().len();
        let vc_rank = vc_l.stride().len();
        if q_rank != 3 {
            hanzo_ml::bail!("paged-attention expects `q` of rank 3 (q: {q_l:?})")
        }
        if kc_rank != 5 {
            hanzo_ml::bail!("paged-attention expects `key_cache` of rank 5 (key_cache: {kc_l:?})")
        }
        if vc_rank != 4 {
            hanzo_ml::bail!(
                "paged-attention expects `value_cache` of rank 4 (value_cache: {vc_l:?})"
            )
        }

        // Pointers into the paged cache + tables (DEVICE memory).
        let kc_ptr = slice_ptr_at(&kc.slice, kc_l.start_offset());
        let vc_ptr = slice_ptr_at(&vc.slice, vc_l.start_offset());
        // block_tables / context_lens may be stored as i32 or u32 — the kernel
        // only reads the 32-bit pattern. Pass the raw pointer either way.
        let bt_ptr = slice_ptr_at(&bt.slice, bt_l.start_offset()) as *const c_int;
        let cl_ptr = slice_ptr_at(&cl.slice, cl_l.start_offset()) as *const c_int;

        let alibi_s_ptr = if let Some(alibi_slopes) = self.alibi_slopes.as_ref() {
            let (alibi_s, alibi_s_l) = alibi_slopes.storage_and_layout();
            let alibi_s = match &*alibi_s {
                Storage::Rocm(a) => a,
                _ => hanzo_ml::bail!("alibi_slopes must be a rocm tensor"),
            };
            slice_ptr_at(&alibi_s.slice, alibi_s_l.start_offset())
        } else {
            std::ptr::null()
        };

        let k_scale_ptr = if cache_dtype == 3 {
            scale_ptr_rocm(self.k_scale.as_ref())?
        } else {
            std::ptr::null()
        };
        let v_scale_ptr = if cache_dtype == 3 {
            scale_ptr_rocm(self.v_scale.as_ref())?
        } else {
            std::ptr::null()
        };

        let sinks_ptr = if let Some(sinks) = self.sinks.as_ref() {
            let (s, s_l) = sinks.storage_and_layout();
            let s = match &*s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("sinks must be a rocm tensor"),
            };
            slice_ptr_at(&s.slice, s_l.start_offset()) as *const f32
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
                "shape mismatch block_tables {:?}, expected ({num_seqs}, {max_num_blocks_per_seq})",
                bt_l.shape()
            )
        }

        let (num_blocks, num_kv_heads, head_size_kc, block_size, x) = kc_l.shape().dims5()?;
        if head_size_kc != head_size / x {
            hanzo_ml::bail!("shape mismatch key_cache {:?}", kc_l.shape())
        }
        if (num_blocks, num_kv_heads, head_size, block_size) != vc_l.shape().dims4()? {
            hanzo_ml::bail!(
                "shape mismatch key_cache {:?} and value_cache {:?}",
                kc_l.shape(),
                vc_l.shape()
            )
        }
        if num_seqs != cl_l.shape().dims1()? {
            hanzo_ml::bail!(
                "shape mismatch context_lens {:?}, expected ({num_seqs})",
                cl_l.shape()
            )
        }

        let q_stride = q_l.stride()[0];
        let kv_block_stride = kc_l.stride()[0];
        let kv_head_stride = kc_l.stride()[1];
        let effective_max_context_len =
            (max_num_blocks_per_seq * block_size).min(self.max_context_len);

        // Allocate output (device), then launch.
        let elem_count = out_shape.elem_count();
        let stream_raw = dev.stream().as_raw() as i64;

        macro_rules! launch {
            ($variant:ident, $ty:ty, $func:ident) => {{
                let q_mem = match &q.slice {
                    RocmStorageSlice::$variant(m) => m,
                    _ => unreachable!(),
                };
                let q_ptr =
                    unsafe { q_mem.offset_ptr(q_l.start_offset()) as *const std::ffi::c_void };
                let out = dev.alloc::<$ty>(elem_count)?;
                let out_ptr = out.as_ptr() as *const std::ffi::c_void;
                let status = unsafe {
                    ffi::$func(
                        out_ptr,
                        q_ptr,
                        kc_ptr,
                        vc_ptr,
                        alibi_s_ptr,
                        num_kv_heads as c_int,
                        self.softmax_scale,
                        self.softcapping,
                        bt_ptr,
                        cl_ptr,
                        block_size as c_int,
                        effective_max_context_len as c_int,
                        num_seqs as c_int,
                        num_heads as c_int,
                        head_size as c_int,
                        max_num_blocks_per_seq as c_int,
                        q_stride as c_int,
                        kv_block_stride as c_int,
                        kv_head_stride as c_int,
                        stream_raw,
                        cache_dtype,
                        k_scale_ptr,
                        v_scale_ptr,
                        sinks_ptr,
                    )
                };
                launched(status, stringify!($func), effective_max_context_len)?;
                // No per-call dev.synchronize() here: the kernel is enqueued on
                // `stream_raw` and all downstream consumers run on the same
                // stream, so stream ordering already guarantees correctness.
                // Synchronizing per call would break decode hipGraph capture
                // (stage 3); the CUDA backend likewise does not synchronize.
                RocmStorage {
                    slice: RocmStorageSlice::$variant(out),
                    device: dev.clone(),
                }
            }};
        }

        // v1 holds a float of logits per context token in shared memory, so past what
        // one workgroup can hold (a little under 16K tokens on gfx1151) it cannot launch
        // at all. v2 bounds that at a partition. v1 keeps every shape it serves today.
        // Both inputs are fixed per captured decode graph (the bucketed context), so a
        // graph and its replay always take the same kernel.
        let v1_fits = unsafe {
            ffi::paged_attention_v1_fits(effective_max_context_len as c_int, block_size as c_int)
        } != 0;
        if !v1_fits {
            return self.rocm_v2(
                &dev,
                dtype,
                q,
                q_l,
                out_shape,
                V2 {
                    kc_ptr,
                    vc_ptr,
                    bt_ptr,
                    cl_ptr,
                    alibi_s_ptr,
                    k_scale_ptr,
                    v_scale_ptr,
                    sinks_ptr,
                    num_kv_heads,
                    block_size,
                    effective_max_context_len,
                    num_seqs,
                    num_heads,
                    head_size,
                    max_num_blocks_per_seq,
                    q_stride,
                    kv_block_stride,
                    kv_head_stride,
                    stream_raw,
                    cache_dtype,
                },
            );
        }

        let out = match dtype {
            DType::F16 => launch!(F16, f16, paged_attention_v1_f16),
            DType::BF16 => launch!(BF16, bf16, paged_attention_v1_bf16),
            dt => hanzo_ml::bail!("paged-attention on rocm supports f16/bf16 only ({dt:?})"),
        };

        Ok((out, out_shape))
    }

    /// The partitioned decode: per-partition statistics into f32 scratch, then one
    /// reduce into `out`. The scratch lives until this returns; both kernels are
    /// enqueued on the one stream everything else in the forward uses, so anything
    /// that reuses its memory is ordered after them.
    fn rocm_v2(
        &self,
        dev: &hanzo_ml::RocmDevice,
        dtype: DType,
        q: &RocmStorage,
        q_l: &Layout,
        out_shape: Shape,
        a: V2,
    ) -> Result<(RocmStorage, Shape)> {
        let max_num_partitions = a.effective_max_context_len.div_ceil(V2_PARTITION_SIZE);
        let layout =
            PartitionScratchLayout::new(a.num_seqs, a.num_heads, a.head_size, max_num_partitions);
        let elem_count = out_shape.elem_count();

        let out =
            with_rocm_partition_scratch(dev, a.stream_raw, layout, |exp_ptr, max_ptr, tmp_ptr| {
                macro_rules! launch_v2 {
                    ($variant:ident, $ty:ty, $func:ident) => {{
                        let q_mem = match &q.slice {
                            RocmStorageSlice::$variant(m) => m,
                            _ => unreachable!(),
                        };
                        let q_ptr = unsafe {
                            q_mem.offset_ptr(q_l.start_offset()) as *const std::ffi::c_void
                        };
                        let out = dev.alloc::<$ty>(elem_count)?;
                        let status = unsafe {
                            ffi::$func(
                                out.as_ptr() as *const std::ffi::c_void,
                                exp_ptr as *const std::ffi::c_void,
                                max_ptr as *const std::ffi::c_void,
                                tmp_ptr as *const std::ffi::c_void,
                                q_ptr,
                                a.kc_ptr,
                                a.vc_ptr,
                                a.alibi_s_ptr,
                                a.num_kv_heads as c_int,
                                self.softmax_scale,
                                self.softcapping,
                                a.bt_ptr,
                                a.cl_ptr,
                                a.block_size as c_int,
                                a.effective_max_context_len as c_int,
                                a.num_seqs as c_int,
                                a.num_heads as c_int,
                                a.head_size as c_int,
                                a.max_num_blocks_per_seq as c_int,
                                a.q_stride as c_int,
                                a.kv_block_stride as c_int,
                                a.kv_head_stride as c_int,
                                a.stream_raw,
                                a.cache_dtype,
                                a.k_scale_ptr,
                                a.v_scale_ptr,
                                a.sinks_ptr,
                            )
                        };
                        launched(status, stringify!($func), a.effective_max_context_len)?;
                        RocmStorage {
                            slice: RocmStorageSlice::$variant(out),
                            device: dev.clone(),
                        }
                    }};
                }

                let out = match dtype {
                    DType::F16 => launch_v2!(F16, f16, paged_attention_v2_f16),
                    DType::BF16 => launch_v2!(BF16, bf16, paged_attention_v2_bf16),
                    dt => {
                        hanzo_ml::bail!("paged-attention on rocm supports f16/bf16 only ({dt:?})")
                    }
                };
                Ok(out)
            })?;
        Ok((out, out_shape))
    }
}

/// What the v2 launch needs from the v1 setup it shares.
struct V2 {
    kc_ptr: *const std::ffi::c_void,
    vc_ptr: *const std::ffi::c_void,
    bt_ptr: *const c_int,
    cl_ptr: *const c_int,
    alibi_s_ptr: *const std::ffi::c_void,
    k_scale_ptr: *const f32,
    v_scale_ptr: *const f32,
    sinks_ptr: *const f32,
    num_kv_heads: usize,
    block_size: usize,
    effective_max_context_len: usize,
    num_seqs: usize,
    num_heads: usize,
    head_size: usize,
    max_num_blocks_per_seq: usize,
    q_stride: usize,
    kv_block_stride: usize,
    kv_head_stride: usize,
    stream_raw: i64,
    cache_dtype: u32,
}

impl hanzo_ml::CustomOp1 for PagedAttention {
    fn name(&self) -> &'static str {
        "paged-attention"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for paged-attention")
    }

    fn rocm_fwd(&self, q: &RocmStorage, q_l: &Layout) -> Result<(RocmStorage, Shape)> {
        self.rocm_fwd_inner(q, q_l)
    }
}

/// PagedAttention v1 decode: `softmax(Q @ K^T . softmax_scale) @ V` over the
/// paged KV cache. See src/cuda/backend/paged_attention.rs for the full doc on
/// tensor shapes; this is the ROCm mirror.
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
        sinks: sinks.map(|s| s.to_dtype(DType::F32)).transpose()?,
    };
    q.apply_op1(op)
}

fn update_cache(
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
        DType::F16 => 0u32,
        DType::BF16 => 1,
        DType::F32 => 2,
        dtype => hanzo_ml::bail!("dtype {dtype:?} is not supported on rocm"),
    };

    if key_cache.dtype() == DType::U32 {
        let (k, k_l) = key.storage_and_layout();
        let k = match &*k {
            Storage::Rocm(k) => k,
            _ => hanzo_ml::bail!("key must be a rocm tensor"),
        };
        let (v, v_l) = value.storage_and_layout();
        let v = match &*v {
            Storage::Rocm(v) => v,
            _ => hanzo_ml::bail!("value must be a rocm tensor"),
        };
        let (kc, kc_l) = key_cache.storage_and_layout();
        let kc = match &*kc {
            Storage::Rocm(kc) => kc,
            _ => hanzo_ml::bail!("key_cache must be a rocm tensor"),
        };
        let (vc, vc_l) = value_cache.storage_and_layout();
        let vc = match &*vc {
            Storage::Rocm(vc) => vc,
            _ => hanzo_ml::bail!("value_cache must be a rocm tensor"),
        };
        let (s, s_l) = slot_mapping.storage_and_layout();
        let s = match &*s {
            Storage::Rocm(s) => s,
            _ => hanzo_ml::bail!("slot_mapping must be a rocm tensor"),
        };

        let (num_tokens, num_heads, head_size) = k_l.shape().dims3()?;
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
                hanzo_ml::bail!("Int8 U32 KV cache is not supported on ROCm; use Q4 or Q3")
            }
        };
        if head_size != fmt.head_size() || num_heads != k_dims5.1 {
            hanzo_ml::bail!("packed reshape_and_cache shape mismatch on rocm");
        }
        let s_ptr = match &s.slice {
            RocmStorageSlice::I64(m) => unsafe {
                m.offset_ptr(s_l.start_offset()) as *const core::ffi::c_long
            },
            _ => hanzo_ml::bail!("slot_mapping must be an i64 rocm tensor"),
        };
        let stream_raw = k.device().stream().as_raw() as i64;
        let status = unsafe {
            ffi::rocm_reshape_and_cache_packed(
                slice_ptr_at(&k.slice, k_l.start_offset()),
                slice_ptr_at(&v.slice, v_l.start_offset()),
                slice_ptr_at(&kc.slice, kc_l.start_offset()),
                slice_ptr_at(&vc.slice, vc_l.start_offset()),
                s_ptr,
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
                stream_raw,
            )
        };
        launched(status, "rocm_reshape_and_cache_packed", num_tokens)?;
        return Ok(());
    }

    let cache_dtype = match key_cache.dtype() {
        DType::F16 => 0u32,
        DType::BF16 => 1,
        DType::F32 => 2,
        DType::F8E4M3 => 3,
        dtype => hanzo_ml::bail!("cache dtype {dtype:?} is not supported on rocm"),
    };

    let (k, k_l) = key.storage_and_layout();
    let k = match &*k {
        Storage::Rocm(k) => k,
        _ => hanzo_ml::bail!("key must be a rocm tensor"),
    };
    let (v, v_l) = value.storage_and_layout();
    let v = match &*v {
        Storage::Rocm(v) => v,
        _ => hanzo_ml::bail!("value must be a rocm tensor"),
    };
    let (kc, kc_l) = key_cache.storage_and_layout();
    let kc = match &*kc {
        Storage::Rocm(kc) => kc,
        _ => hanzo_ml::bail!("key_cache must be a rocm tensor"),
    };
    let (vc, vc_l) = value_cache.storage_and_layout();
    let vc = match &*vc {
        Storage::Rocm(vc) => vc,
        _ => hanzo_ml::bail!("value_cache must be a rocm tensor"),
    };
    let (s, s_l) = slot_mapping.storage_and_layout();
    let s = match &*s {
        Storage::Rocm(s) => s,
        _ => hanzo_ml::bail!("slot_mapping must be a rocm tensor"),
    };

    if k_l.stride().len() != 3 || v_l.stride().len() != 3 {
        hanzo_ml::bail!("reshape_and_cache expects k/v of rank 3 (k: {k_l:?}, v: {v_l:?})")
    }
    if kc_l.stride().len() != 5 {
        hanzo_ml::bail!("reshape_and_cache expects key_cache of rank 5 (key_cache: {kc_l:?})")
    }
    if vc_l.stride().len() != 4 {
        hanzo_ml::bail!("reshape_and_cache expects value_cache of rank 4 (value_cache: {vc_l:?})")
    }

    let dev = k.device().clone();

    let kc_ptr = slice_ptr_at(&kc.slice, kc_l.start_offset());
    let vc_ptr = slice_ptr_at(&vc.slice, vc_l.start_offset());
    let k_ptr = slice_ptr_at(&k.slice, k_l.start_offset());
    let v_ptr = slice_ptr_at(&v.slice, v_l.start_offset());
    // slot_mapping is i64.
    let s_ptr = match &s.slice {
        RocmStorageSlice::I64(m) => unsafe {
            m.offset_ptr(s_l.start_offset()) as *const core::ffi::c_long
        },
        _ => hanzo_ml::bail!("slot_mapping must be an i64 rocm tensor"),
    };

    let (num_tokens, num_heads, head_size) = k_l.shape().dims3()?;
    if (num_tokens, num_heads, head_size) != v_l.shape().dims3()? {
        hanzo_ml::bail!("shape mismatch k {:?} and v {:?}", k_l.shape(), v_l.shape())
    }
    let (num_blocks, num_heads_kc, head_size_kc, block_size, x) = kc_l.shape().dims5()?;
    if num_heads_kc != num_heads || head_size_kc != head_size / x {
        hanzo_ml::bail!("shape mismatch key_cache {:?}", kc_l.shape())
    }
    if (num_blocks, num_heads, head_size, block_size) != vc_l.shape().dims4()? {
        hanzo_ml::bail!(
            "shape mismatch key_cache {:?} and value_cache {:?}",
            kc_l.shape(),
            vc_l.shape()
        )
    }
    if num_tokens != s_l.shape().dims1()? {
        hanzo_ml::bail!(
            "shape mismatch slot_mapping {:?}, expected ({num_tokens})",
            s_l.shape()
        )
    }

    let key_stride = k_l.stride()[0] as c_int;
    let value_stride = v_l.stride()[0] as c_int;
    let stream_raw = dev.stream().as_raw() as i64;
    let k_scale_ptr = if cache_dtype == 3 {
        scale_ptr_rocm(k_scale)?
    } else {
        std::ptr::null()
    };
    let v_scale_ptr = if cache_dtype == 3 {
        scale_ptr_rocm(v_scale)?
    } else {
        std::ptr::null()
    };

    unsafe {
        ffi::reshape_and_cache(
            k_ptr,
            v_ptr,
            kc_ptr,
            vc_ptr,
            s_ptr,
            num_tokens as c_int,
            num_heads as c_int,
            head_size as c_int,
            block_size as c_int,
            x as c_int,
            key_stride,
            value_stride,
            stream_raw,
            internal_type,
            cache_dtype,
            k_scale_ptr,
            v_scale_ptr,
        )
    }
    // No per-call dev.synchronize(): reshape_and_cache is enqueued on the
    // device stream and the subsequent paged_attention read of the same cache
    // runs on the same stream, so stream ordering is sufficient. A per-call
    // sync would prevent decode hipGraph capture (stage 3) and the CUDA mirror
    // does not synchronize either.
    Ok(())
}

/// Zero-sync FP8 KV-scale update on ROCm (`k_scale = max(k_scale, amax(key) / 240.0)`).
pub fn kv_scale_update(
    key: &Tensor,
    value: &Tensor,
    k_scales: &Tensor,
    v_scales: &Tensor,
) -> Result<()> {
    let dtype_code = match key.dtype() {
        DType::F16 => 0u32,
        DType::BF16 => 1,
        DType::F32 => 2,
        dt => hanzo_ml::bail!("kv_scale_update on rocm supports f16/bf16/f32, got {dt:?}"),
    };
    if value.dtype() != key.dtype() {
        hanzo_ml::bail!(
            "kv_scale_update on rocm expects matching key/value dtypes, got {:?} and {:?}",
            key.dtype(),
            value.dtype()
        );
    }
    let key = key.contiguous()?;
    let value = value.contiguous()?;
    let (k_s, k_l) = key.storage_and_layout();
    let (v_s, v_l) = value.storage_and_layout();
    let (ks_s, ks_l) = k_scales.storage_and_layout();
    let (vs_s, vs_l) = v_scales.storage_and_layout();
    let (Storage::Rocm(kr), Storage::Rocm(vr), Storage::Rocm(ksr), Storage::Rocm(vsr)) =
        (&*k_s, &*v_s, &*ks_s, &*vs_s)
    else {
        hanzo_ml::bail!("kv_scale_update requires ROCm tensors");
    };
    let num_elements = key.elem_count().min(value.elem_count()) as i64;
    let stream_raw = kr.device().stream().as_raw() as i64;
    unsafe {
        ffi::kv_scale_update_rocm(
            slice_ptr_at(&kr.slice, k_l.start_offset()),
            slice_ptr_at(&vr.slice, v_l.start_offset()),
            slice_ptr_at(&ksr.slice, ks_l.start_offset()) as *mut f32,
            slice_ptr_at(&vsr.slice, vs_l.start_offset()) as *mut f32,
            num_elements,
            dtype_code,
            stream_raw,
        );
    }
    Ok(())
}

/// Insert key/values at `slot_mapping` into the paged KV cache. ROCm mirror of
/// src/cuda/backend/paged_attention.rs::reshape_and_cache.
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
        DType::F16 | DType::BF16 | DType::F32 => update_cache(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
        dt => hanzo_ml::bail!("reshape_and_cache on rocm supports f32/f16/bf16 ({dt:?})"),
    }
}
