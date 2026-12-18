// ROCm port of cuda/backend/gather_kv.rs: un-page the paged KV cache into
// contiguous `[total_tokens, kv_heads, head_size]` K/V. Expressed with hanzo-ml
// tensor ops (one index_select per cache over a source-index map) rather than a
// HIP kernel: the per-token source offsets are tiny and the gather runs once per
// prefill, not per decode token, so the host read of block_table / cu_seq_lens is
// off the hot path. The index math is identical to the CUDA/Metal gather kernels.

use crate::kv_quant::PackedKvFormat;
use crate::rocm::ffi;
use hanzo_ml::rocm_backend::RocmStorageSlice;
use hanzo_ml::{DType, Device, IndexOp, Result, Storage, Tensor};

fn read_index_vec(t: &Tensor) -> Result<Vec<i64>> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    Ok(match t.dtype() {
        DType::I32 => t.to_vec1::<i32>()?.into_iter().map(|v| v as i64).collect(),
        DType::U32 => t.to_vec1::<u32>()?.into_iter().map(|v| v as i64).collect(),
        dt => hanzo_ml::bail!("gather_kv_cache cu_seq_lens must be i32/u32 (got {dt:?})"),
    })
}

fn read_index_rows(t: &Tensor) -> Result<Vec<Vec<i64>>> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    let rows = match t.dtype() {
        DType::I32 => t
            .to_vec2::<i32>()?
            .into_iter()
            .map(|r| r.into_iter().map(|v| v as i64).collect())
            .collect(),
        DType::U32 => t
            .to_vec2::<u32>()?
            .into_iter()
            .map(|r| r.into_iter().map(|v| v as i64).collect())
            .collect(),
        dt => hanzo_ml::bail!("gather_kv_cache block_table must be i32/u32 (got {dt:?})"),
    };
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
pub fn gather_kv_cache(
    key_cache: &Tensor,   // [num_blocks, kv_heads, head_size/x, block_size, x]
    value_cache: &Tensor, // [num_blocks, kv_heads, head_size, block_size]
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_table: &Tensor, // [batch, max_blocks]
    cu_seq_lens: &Tensor, // [batch + 1]
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let cache_dtype = key_cache.dtype();
    if value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "gather_kv_cache expects matching cache dtypes, got {:?} and {:?}",
            cache_dtype,
            value_cache.dtype()
        );
    }
    let is_fp8 = matches!(cache_dtype, DType::F8E4M3);

    if cache_dtype == DType::U32 {
        let device = key_cache.device();
        let k_dims5 = key_cache.dims5()?;
        let v_dims4 = value_cache.dims4()?;
        let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
            ))
        })?;
        let is_q3: u32 = match fmt {
            PackedKvFormat::Q4 { .. } => 0,
            PackedKvFormat::Q3 { .. } => 1,
            PackedKvFormat::Int8 { .. } => {
                hanzo_ml::bail!("Int8 U32 KV cache gather is not supported on ROCm; use Q4 or Q3")
            }
        };
        let num_kv_heads = k_dims5.1;
        let block_size = k_dims5.2;
        let head_size = fmt.head_size();
        let block_table = block_table.contiguous()?;
        let cu_seq_lens = cu_seq_lens.contiguous()?;
        let cu_len = cu_seq_lens.dims1()?;
        let num_seqs = cu_len - 1;
        let num_tokens = if cu_seq_lens.dtype() == DType::I32 {
            cu_seq_lens.i(cu_len - 1)?.to_scalar::<i32>()? as usize
        } else {
            cu_seq_lens.i(cu_len - 1)?.to_scalar::<u32>()? as usize
        };
        if num_tokens == 0 {
            return Ok((
                Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?,
                Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?,
            ));
        }
        let out_dtype_code: u32 = match out_dtype {
            DType::F16 => 0,
            DType::BF16 => 1,
            DType::F32 => 2,
            other => hanzo_ml::bail!("gather_kv_cache unsupported out_dtype {other:?}"),
        };
        let k_out = Tensor::zeros((num_tokens, num_kv_heads, head_size), out_dtype, device)?;
        let v_out = Tensor::zeros((num_tokens, num_kv_heads, head_size), out_dtype, device)?;
        let ptr_of = |slice: &RocmStorageSlice, off: usize| -> *const std::ffi::c_void {
            use RocmStorageSlice::*;
            unsafe {
                match slice {
                    U8(m) | F8E4M3(m) => m.offset_ptr(off),
                    U32(m) => m.offset_ptr(off),
                    I16(m) => m.offset_ptr(off),
                    I32(m) => m.offset_ptr(off),
                    I64(m) => m.offset_ptr(off),
                    BF16(m) => m.offset_ptr(off),
                    F16(m) => m.offset_ptr(off),
                    F32(m) => m.offset_ptr(off),
                    F64(m) => m.offset_ptr(off),
                }
            }
            .cast_const()
        };
        {
            let (kc_s, kc_l) = key_cache.storage_and_layout();
            let kc_s = match &*kc_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("key_cache must be a rocm tensor"),
            };
            let (vc_s, vc_l) = value_cache.storage_and_layout();
            let vc_s = match &*vc_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("value_cache must be a rocm tensor"),
            };
            let (ko_s, ko_l) = k_out.storage_and_layout();
            let ko_s = match &*ko_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("k_out must be a rocm tensor"),
            };
            let (vo_s, vo_l) = v_out.storage_and_layout();
            let vo_s = match &*vo_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("v_out must be a rocm tensor"),
            };
            let (bt_s, bt_l) = block_table.storage_and_layout();
            let bt_s = match &*bt_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("block_table must be a rocm tensor"),
            };
            let (cu_s, cu_l) = cu_seq_lens.storage_and_layout();
            let cu_s = match &*cu_s {
                Storage::Rocm(s) => s,
                _ => hanzo_ml::bail!("cu_seq_lens must be a rocm tensor"),
            };
            let (_, bt_stride) = bt_l.shape().dims2()?;
            let stream_raw = kc_s.device.stream().as_raw() as i64;
            let status = unsafe {
                ffi::rocm_gather_kv_cache_packed(
                    ptr_of(&kc_s.slice, kc_l.start_offset()),
                    ptr_of(&vc_s.slice, vc_l.start_offset()),
                    ptr_of(&ko_s.slice, ko_l.start_offset()),
                    ptr_of(&vo_s.slice, vo_l.start_offset()),
                    ptr_of(&bt_s.slice, bt_l.start_offset()) as *const core::ffi::c_int,
                    ptr_of(&cu_s.slice, cu_l.start_offset()) as *const core::ffi::c_int,
                    num_tokens as core::ffi::c_int,
                    num_seqs as core::ffi::c_int,
                    block_size as core::ffi::c_int,
                    bt_stride as core::ffi::c_int,
                    num_kv_heads as core::ffi::c_int,
                    head_size as core::ffi::c_int,
                    fmt.key_words_per_token() as core::ffi::c_int,
                    fmt.value_words_per_token() as core::ffi::c_int,
                    is_q3,
                    out_dtype_code,
                    stream_raw,
                )
            };
            if status != 0 {
                hanzo_ml::bail!("rocm_gather_kv_cache_packed failed: HIP error {status}");
            }
        }
        return Ok((k_out, v_out));
    }

    if !matches!(block_table.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "gather_kv_cache expects i32/u32 block_table (got {:?})",
            block_table.dtype()
        );
    }
    if !matches!(cu_seq_lens.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "gather_kv_cache expects i32/u32 cu_seq_lens (got {:?})",
            cu_seq_lens.dtype()
        );
    }

    let device = key_cache.device();
    let (num_blocks, num_kv_heads, head_size_over_x, block_size, x) = key_cache.dims5()?;
    let head_size = head_size_over_x * x;
    if value_cache.dims4()? != (num_blocks, num_kv_heads, head_size, block_size) {
        hanzo_ml::bail!(
            "gather_kv_cache shape mismatch key_cache {:?} value_cache {:?}",
            key_cache.shape(),
            value_cache.shape()
        );
    }

    let cu = read_index_vec(cu_seq_lens)?;
    let num_seqs = cu.len() - 1;
    let num_tokens = cu[num_seqs] as usize;

    if num_tokens == 0 {
        let k_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        let v_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        return Ok((k_out, v_out));
    }

    if is_fp8 {
        // ROCm `index_select` does not implement `F8E4M3` and ROCm has no `cast_i32_u32` kernel;
        // normalize `block_table` to U32 and dispatch the fused GPU DSL
        // `qsa_gather_paged_kv_fp8_dsl` per sequence (zero CPU KV copies, fused E4M3 dequant+scale).
        let bt_u32 = if block_table.dtype() == DType::U32 {
            block_table.clone()
        } else {
            let rows = read_index_rows(block_table)?;
            let cols = rows.first().map_or(0, Vec::len);
            let flat: Vec<u32> = rows
                .into_iter()
                .flat_map(|r| r.into_iter().map(|v| v as u32))
                .collect();
            Tensor::from_vec(flat, (num_seqs, cols), device)?
        };
        let mut ks = Vec::with_capacity(num_seqs);
        let mut vs = Vec::with_capacity(num_seqs);
        for batch_id in 0..num_seqs {
            let seq_len = (cu[batch_id + 1] - cu[batch_id]) as usize;
            if seq_len == 0 {
                continue;
            }
            let bt_row = bt_u32.narrow(0, batch_id, 1)?.squeeze(0)?;
            let toks = Tensor::arange(0u32, seq_len as u32, device)?;
            let k_seq = hanzo_ml::dflash2_qsa::try_qsa_gather_paged_kv(
                key_cache,
                &bt_row,
                &toks,
                0,
                num_kv_heads,
                head_size,
                block_size,
                x,
                k_scale,
                Some(out_dtype),
            )?;
            let v_seq = hanzo_ml::dflash2_qsa::try_qsa_gather_paged_kv(
                value_cache,
                &bt_row,
                &toks,
                1,
                num_kv_heads,
                head_size,
                block_size,
                1,
                v_scale,
                Some(out_dtype),
            )?;
            match (k_seq, v_seq) {
                (Some(k), Some(v)) => {
                    ks.push(k.transpose(0, 1)?.contiguous()?);
                    vs.push(v.transpose(0, 1)?.contiguous()?);
                }
                _ => {
                    hanzo_ml::bail!(
                        "ROCm FP8 gather_kv_cache requires qsa_gather_paged_kv_fp8_dsl (check HANZO_ZEN6_DSL)"
                    );
                }
            }
        }
        let k_out = if ks.len() == 1 {
            ks.pop().unwrap()
        } else {
            Tensor::cat(&ks, 0)?
        }
        .to_dtype(out_dtype)?;
        let v_out = if vs.len() == 1 {
            vs.pop().unwrap()
        } else {
            Tensor::cat(&vs, 0)?
        }
        .to_dtype(out_dtype)?;
        return Ok((k_out, v_out));
    }

    let block_table_rows = read_index_rows(block_table)?;

    // Contiguous element strides of the paged caches; K folds head_size into
    // (head_size/x, .., x), so a head dim d maps to (d/x, .., d%x).
    let k_block_stride = (num_kv_heads * head_size_over_x * block_size * x) as i64;
    let k_head_stride = (head_size_over_x * block_size * x) as i64;
    let v_block_stride = (num_kv_heads * head_size * block_size) as i64;
    let v_head_stride = (head_size * block_size) as i64;
    let x = x as i64;
    let block_size_i = block_size as i64;

    // Per-(head, d) source offsets, identical for every token.
    let n = num_kv_heads * head_size;
    let mut hd_k = Vec::with_capacity(n);
    let mut hd_v = Vec::with_capacity(n);
    for head_idx in 0..num_kv_heads as i64 {
        for d in 0..head_size as i64 {
            hd_k.push(head_idx * k_head_stride + (d / x) * block_size_i * x + (d % x));
            hd_v.push(head_idx * v_head_stride + d * block_size_i);
        }
    }

    // Per-token source base: physical block + slot within block.
    let mut tb_k = vec![0i64; num_tokens];
    let mut tb_v = vec![0i64; num_tokens];
    for batch_id in 0..num_seqs {
        let seq_start = cu[batch_id] as usize;
        let seq_len = cu[batch_id + 1] as usize - seq_start;
        let row = &block_table_rows[batch_id];
        for offset in 0..seq_len {
            let token_id = seq_start + offset;
            let block_id = row[offset / block_size];
            let slot = (offset % block_size) as i64;
            tb_k[token_id] = block_id * k_block_stride + slot * x;
            tb_v[token_id] = block_id * v_block_stride + slot;
        }
    }

    let k_idx = Tensor::from_vec(tb_k, (num_tokens, 1), device)?
        .broadcast_add(&Tensor::from_vec(hd_k, (1, n), device)?)?
        .flatten_all()?;
    let v_idx = Tensor::from_vec(tb_v, (num_tokens, 1), device)?
        .broadcast_add(&Tensor::from_vec(hd_v, (1, n), device)?)?
        .flatten_all()?;

    let k_out = key_cache
        .flatten_all()?
        .index_select(&k_idx, 0)?
        .reshape((num_tokens, num_kv_heads, head_size))?
        .to_dtype(out_dtype)?;
    let v_out = value_cache
        .flatten_all()?
        .index_select(&v_idx, 0)?
        .reshape((num_tokens, num_kv_heads, head_size))?
        .to_dtype(out_dtype)?;

    Ok((k_out, v_out))
}
