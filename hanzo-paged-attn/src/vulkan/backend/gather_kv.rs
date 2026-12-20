// Vulkan gather_kv_cache: un-pages the paged KV cache into contiguous
// `[total_tokens, kv_heads, head_size]` tensors for prefix-cache hits and chunked prefill.
//
// Supports BOTH:
// 1. Standard F32 paged layout (`[num_blocks, kv_heads, head_size/x, block_size, x]` K and
//    `[num_blocks, kv_heads, head_size, block_size]` V): uses the canonical Wave32/Wave64 GPU DSL
//    kernel (`hanzo_ml::dflash2_qsa::try_qsa_gather_paged_kv`) per sequence with zero CPU KV copies,
//    falling back to `index_select` when DSL is explicitly disabled.
// 2. Int8-packed U32 paged layout (`[num_blocks, kv_heads, block_size, wpt, 1]` K and
//    `[num_blocks, kv_heads, block_size, wpt]` V, where `wpt = head_size / 4 + 1`): gathers only
//    the referenced packed token rows on GPU and dequantizes via `crate::quant::dequantize_token`.

use hanzo_ml::{DType, Device, Result, Tensor};

fn read_index_vec(t: &Tensor) -> Result<Vec<usize>> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    Ok(match t.dtype() {
        DType::U32 => t
            .to_vec1::<u32>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        DType::I32 => t
            .to_vec1::<i32>()?
            .into_iter()
            .map(|v| usize::try_from(v).unwrap_or(0))
            .collect(),
        dt => hanzo_ml::bail!("vulkan gather_kv_cache cu_seq_lens must be u32/i32 (got {dt:?})"),
    })
}

fn read_index_rows(t: &Tensor) -> Result<Vec<Vec<u32>>> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    Ok(match t.dtype() {
        DType::U32 => t.to_vec2::<u32>()?,
        DType::I32 => t
            .to_vec2::<i32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|v| v as u32).collect())
            .collect(),
        dt => hanzo_ml::bail!("vulkan gather_kv_cache block_table must be u32/i32 (got {dt:?})"),
    })
}

fn gather_int8_cache(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table_rows: &[Vec<u32>],
    cu: &[usize],
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let device = key_cache.device();
    let (num_blocks, num_kv_heads, block_size, wpt, one) = key_cache.dims5()?;
    if one != 1 || wpt <= 1 {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache invalid int8 key_cache shape {:?}",
            key_cache.shape()
        );
    }
    let head_size = (wpt - 1) * 4;
    if value_cache.dims4()? != (num_blocks, num_kv_heads, block_size, wpt) {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache int8 shape mismatch key_cache {:?} value_cache {:?}",
            key_cache.shape(),
            value_cache.shape()
        );
    }
    let num_seqs = cu.len() - 1;
    let num_tokens = cu[num_seqs];
    if num_tokens == 0 {
        let k_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        let v_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        return Ok((k_out, v_out));
    }

    // Flatten `(block, head, token)` into a single row index `[total_rows, wpt]` so only the
    // referenced token vectors are gathered on GPU before dequantizing.
    let total_rows = num_blocks * num_kv_heads * block_size;
    let mut row_indices = Vec::with_capacity(num_tokens * num_kv_heads);
    for batch_id in 0..num_seqs {
        let seq_start = cu[batch_id];
        let seq_len = cu[batch_id + 1] - seq_start;
        let row = &block_table_rows[batch_id];
        for offset in 0..seq_len {
            let block_id = row[offset / block_size] as usize;
            let slot = offset % block_size;
            for h in 0..num_kv_heads {
                let flat_row = (block_id * num_kv_heads + h) * block_size + slot;
                row_indices.push(u32::try_from(flat_row).map_err(hanzo_ml::Error::wrap)?);
            }
        }
    }
    let idx_gpu = Tensor::from_vec(row_indices, (num_tokens * num_kv_heads,), device)?;
    // Vulkan's `index_select` shader copies raw 32-bit storage words into an `F32`-tagged buffer;
    // recover exact `u32` words via `f32::to_bits()` when `DType::F32` is returned.
    let read_u32_rows = |t: Tensor| -> Result<Vec<Vec<u32>>> {
        let host = t.to_device(&Device::Cpu)?;
        match host.dtype() {
            DType::U32 => host.to_vec2::<u32>(),
            DType::F32 => Ok(host
                .to_vec2::<f32>()?
                .into_iter()
                .map(|r| r.into_iter().map(f32::to_bits).collect())
                .collect()),
            dt => hanzo_ml::bail!("vulkan gather_kv_cache unexpected packed dtype {dt:?}"),
        }
    };
    let k_packed = read_u32_rows(
        key_cache
            .reshape((total_rows, wpt))?
            .index_select(&idx_gpu, 0)?,
    )?;
    let v_packed = read_u32_rows(
        value_cache
            .reshape((total_rows, wpt))?
            .index_select(&idx_gpu, 0)?,
    )?;

    let total_elems = num_tokens * num_kv_heads * head_size;
    let mut k_f32 = vec![0.0f32; total_elems];
    let mut v_f32 = vec![0.0f32; total_elems];
    for (row_idx, (kp, vp)) in k_packed.iter().zip(&v_packed).enumerate() {
        let dst = row_idx * head_size;
        crate::quant::dequantize_token(kp, head_size, &mut k_f32[dst..dst + head_size]);
        crate::quant::dequantize_token(vp, head_size, &mut v_f32[dst..dst + head_size]);
    }

    let k_out = Tensor::from_vec(k_f32, (num_tokens, num_kv_heads, head_size), device)?
        .to_dtype(out_dtype)?;
    let v_out = Tensor::from_vec(v_f32, (num_tokens, num_kv_heads, head_size), device)?
        .to_dtype(out_dtype)?;
    Ok((k_out, v_out))
}

#[allow(clippy::too_many_arguments)]
pub fn gather_kv_cache(
    key_cache: &Tensor,
    value_cache: &Tensor,
    _k_scale: Option<&Tensor>,
    _v_scale: Option<&Tensor>,
    block_table: &Tensor,
    cu_seq_lens: &Tensor,
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let cache_dtype = key_cache.dtype();
    if value_cache.dtype() != cache_dtype {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache expects matching cache dtypes, got {:?} and {:?}",
            cache_dtype,
            value_cache.dtype()
        );
    }
    if cache_dtype == DType::F8E4M3 {
        hanzo_ml::bail!("vulkan gather_kv_cache: fp8 KV cache not yet supported");
    }

    if cache_dtype == DType::U32 {
        if let (Ok(k5), Ok(v4)) = (key_cache.dims5(), value_cache.dims4()) {
            if matches!(
                crate::kv_quant::PackedKvFormat::from_cache_shapes(k5, v4),
                Some(crate::kv_quant::PackedKvFormat::Q4 { .. })
                    | Some(crate::kv_quant::PackedKvFormat::Q3 { .. })
            ) {
                return crate::kv_quant::gather_kv_cache_packed_cpu(
                    key_cache,
                    value_cache,
                    block_table,
                    cu_seq_lens,
                    out_dtype,
                );
            }
        }
        let cu = read_index_vec(cu_seq_lens)?;
        let block_table_rows = read_index_rows(block_table)?;
        return gather_int8_cache(key_cache, value_cache, &block_table_rows, &cu, out_dtype);
    }

    let cu = read_index_vec(cu_seq_lens)?;
    let block_table_rows = read_index_rows(block_table)?;
    let num_seqs = cu.len().saturating_sub(1);

    let device = key_cache.device();
    let (num_blocks, num_kv_heads, head_size_over_x, block_size, x) = key_cache.dims5()?;
    let head_size = head_size_over_x * x;
    if value_cache.dims4()? != (num_blocks, num_kv_heads, head_size, block_size) {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache shape mismatch key_cache {:?} value_cache {:?}",
            key_cache.shape(),
            value_cache.shape()
        );
    }
    let num_tokens = cu[num_seqs];
    if num_tokens == 0 {
        let k_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        let v_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?;
        return Ok((k_out, v_out));
    }

    // Fast GPU-resident Wave32/Wave64 DSL gather per sequence (zero CPU KV copies).
    let bt_u32_gpu: Option<Tensor> =
        if block_table.device().same_device(device) && block_table.dtype() == DType::U32 {
            Some(block_table.contiguous()?)
        } else if !block_table_rows.is_empty() && !block_table_rows[0].is_empty() {
            let max_blocks = block_table_rows[0].len();
            let flat: Vec<u32> = block_table_rows
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect();
            Some(Tensor::from_vec(
                flat,
                (block_table_rows.len(), max_blocks),
                device,
            )?)
        } else {
            None
        };
    if let Some(bt_u32) = bt_u32_gpu.as_ref() {
        let mut ks = Vec::with_capacity(num_seqs);
        let mut vs = Vec::with_capacity(num_seqs);
        let mut all_dsl = true;
        for batch_id in 0..num_seqs {
            let seq_len = cu[batch_id + 1] - cu[batch_id];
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
                None,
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
                None,
                Some(out_dtype),
            )?;
            match (k_seq, v_seq) {
                (Some(k), Some(v)) => {
                    // DSL returns `[kv_heads, seq_len, head_size]` -> transpose to `[seq_len, kv_heads, head_size]`.
                    ks.push(k.transpose(0, 1)?.contiguous()?);
                    vs.push(v.transpose(0, 1)?.contiguous()?);
                }
                _ => {
                    all_dsl = false;
                    break;
                }
            }
        }
        if all_dsl && !ks.is_empty() {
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
    }

    // Portable GPU index_select fallback when DSL is disabled.
    let k_block_stride = num_kv_heads * head_size_over_x * block_size * x;
    let k_head_stride = head_size_over_x * block_size * x;
    let v_block_stride = num_kv_heads * head_size * block_size;
    let v_head_stride = head_size * block_size;
    let n = num_kv_heads * head_size;
    let mut hd_k = Vec::with_capacity(n);
    let mut hd_v = Vec::with_capacity(n);
    for head_idx in 0..num_kv_heads {
        for d in 0..head_size {
            hd_k.push((head_idx * k_head_stride + (d / x) * block_size * x + (d % x)) as u32);
            hd_v.push((head_idx * v_head_stride + d * block_size) as u32);
        }
    }
    let mut tb_k = vec![0u32; num_tokens];
    let mut tb_v = vec![0u32; num_tokens];
    for batch_id in 0..num_seqs {
        let seq_start = cu[batch_id];
        let seq_len = cu[batch_id + 1] - seq_start;
        let row = &block_table_rows[batch_id];
        for offset in 0..seq_len {
            let token_id = seq_start + offset;
            let block_id = row[offset / block_size] as usize;
            let slot = offset % block_size;
            tb_k[token_id] = (block_id * k_block_stride + slot * x) as u32;
            tb_v[token_id] = (block_id * v_block_stride + slot) as u32;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_quant::{
        q3_key_words_per_token, q3_quantize_key_token, q3_quantize_value_token,
        q3_value_words_per_token, q4_quantize_token, q4_words_per_token,
    };

    #[test]
    fn vulkan_gather_kv_routes_q4_and_q3_packed_u32_caches() -> Result<()> {
        let dev = Device::Cpu;
        let (nb, nkv, bs, dim) = (2usize, 1usize, 4usize, 128usize);
        let mut src = vec![0.0f32; nb * nkv * bs * dim];
        for (i, x) in src.iter_mut().enumerate() {
            *x = ((i as f32) * 0.23).sin();
        }
        let bt = Tensor::from_vec(vec![1u32, 0u32], (1, 2), &dev)?;
        let cu = Tensor::from_vec(vec![0u32, 5u32], (2,), &dev)?;

        // Q4
        let q4_wpt = q4_words_per_token(dim);
        let mut q4_k = vec![0u32; nb * nkv * bs * q4_wpt];
        let mut q4_v = vec![0u32; nb * nkv * bs * q4_wpt];
        for r in 0..(nb * nkv * bs) {
            q4_quantize_token(
                &src[r * dim..(r + 1) * dim],
                true,
                &mut q4_k[r * q4_wpt..(r + 1) * q4_wpt],
            );
            q4_quantize_token(
                &src[r * dim..(r + 1) * dim],
                false,
                &mut q4_v[r * q4_wpt..(r + 1) * q4_wpt],
            );
        }
        let kc4 = Tensor::from_vec(q4_k, (nb, nkv, bs, q4_wpt / 2, 2), &dev)?;
        let vc4 = Tensor::from_vec(q4_v, (nb, nkv, bs, q4_wpt), &dev)?;
        let (gk4, gv4) = gather_kv_cache(&kc4, &vc4, None, None, &bt, &cu, DType::F32)?;
        assert_eq!(gk4.dims(), &[5, nkv, dim]);
        assert_eq!(gv4.dims(), &[5, nkv, dim]);

        // Q3
        let q3_kw = q3_key_words_per_token(dim);
        let q3_vw = q3_value_words_per_token(dim);
        let mut q3_k = vec![0u32; nb * nkv * bs * q3_kw];
        let mut q3_v = vec![0u32; nb * nkv * bs * q3_vw];
        for r in 0..(nb * nkv * bs) {
            q3_quantize_key_token(
                &src[r * dim..(r + 1) * dim],
                &mut q3_k[r * q3_kw..(r + 1) * q3_kw],
            );
            q3_quantize_value_token(
                &src[r * dim..(r + 1) * dim],
                &mut q3_v[r * q3_vw..(r + 1) * q3_vw],
            );
        }
        let kc3 = Tensor::from_vec(q3_k, (nb, nkv, bs, q3_kw, 1), &dev)?;
        let vc3 = Tensor::from_vec(q3_v, (nb, nkv, bs, q3_vw), &dev)?;
        let (gk3, gv3) = gather_kv_cache(&kc3, &vc3, None, None, &bt, &cu, DType::F32)?;
        assert_eq!(gk3.dims(), &[5, nkv, dim]);
        assert_eq!(gv3.dims(), &[5, nkv, dim]);
        Ok(())
    }
}
