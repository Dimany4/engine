//! Vulkan `gather_kv_cache`: gathers cached K/V tokens for each sequence out of paged physical
//! blocks into contiguous `[num_tokens, kv_heads, head_size]` tensors using native on-device
//! Vulkan tensor ops (`index_select`, `permute`, `reshape`, `narrow`, `cat`).
//!
//! Unblocks prefix-cache / donor-gather prompt paths on discrete Intel Arc Battlemage
//! (B580 / Arc Pro B50 / Arc Pro B60), Core Ultra Xe2/Xe3, AMD, and NVIDIA Vulkan GPUs.

use hanzo_ml::{DType, IndexOp, Result, Tensor};

/// Gather cached K/V out of paged KV blocks into packed `[num_tokens, kv_heads, head_size]` tensors.
///
/// Expected cache shapes (Standard paged layout):
/// - `key_cache`:   `[num_blocks, kv_heads, head_size / x, block_size, x]`
/// - `value_cache`: `[num_blocks, kv_heads, head_size, block_size]`
/// - `block_table`: `[batch, max_blocks]` (`I32` or `U32`)
/// - `cu_seq_lens`: `[batch + 1]` (`I32` or `U32`, monotonic cumulative sequence lengths)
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
        hanzo_ml::bail!("vulkan gather_kv_cache: int8-packed (Q8) KV cache gather not yet supported");
    }
    if !matches!(cache_dtype, DType::F32 | DType::F16 | DType::BF16) {
        hanzo_ml::bail!("vulkan gather_kv_cache: unsupported cache dtype {cache_dtype:?}");
    }
    if !matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16) {
        hanzo_ml::bail!("vulkan gather_kv_cache: unsupported output dtype {out_dtype:?}");
    }
    if !matches!(block_table.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache expects i32/u32 block_table, got {:?}",
            block_table.dtype()
        );
    }
    if !matches!(cu_seq_lens.dtype(), DType::I32 | DType::U32) {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache expects i32/u32 cu_seq_lens, got {:?}",
            cu_seq_lens.dtype()
        );
    }

    let (_num_blocks, num_kv_heads, head_size_over_x, block_size, x) = key_cache.dims5()?;
    let head_size = head_size_over_x * x;
    let (_v_blocks, v_kv_heads, v_head_size, v_block_size) = value_cache.dims4()?;
    if v_kv_heads != num_kv_heads || v_head_size != head_size || v_block_size != block_size {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache: key/value cache shape mismatch ({num_kv_heads}, {head_size}, {block_size}) vs ({v_kv_heads}, {v_head_size}, {v_block_size})"
        );
    }

    let cu_lens: Vec<u32> = cu_seq_lens
        .contiguous()?
        .to_dtype(DType::U32)?
        .to_vec1::<u32>()?;
    if cu_lens.len() < 2 {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache: cu_seq_lens must have length >= 2, got {}",
            cu_lens.len()
        );
    }
    let num_seqs = cu_lens.len() - 1;
    let total_tokens = *cu_lens.last().unwrap_or(&0) as usize;
    if total_tokens == 0 {
        let k_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, key_cache.device())?;
        let v_out = Tensor::zeros((0, num_kv_heads, head_size), out_dtype, value_cache.device())?;
        return Ok((k_out, v_out));
    }

    let block_table_u32 = block_table.contiguous()?.to_dtype(DType::U32)?;
    let (bt_seqs, max_blocks_per_seq) = block_table_u32.dims2()?;
    if bt_seqs < num_seqs {
        hanzo_ml::bail!(
            "vulkan gather_kv_cache: block_table has {bt_seqs} rows for {num_seqs} sequences"
        );
    }

    let mut k_seqs = Vec::with_capacity(num_seqs);
    let mut v_seqs = Vec::with_capacity(num_seqs);
    for seq_idx in 0..num_seqs {
        let start = cu_lens[seq_idx] as usize;
        let end = cu_lens[seq_idx + 1] as usize;
        if end < start {
            hanzo_ml::bail!(
                "vulkan gather_kv_cache: non-monotonic cu_seq_lens at seq {seq_idx}: {start} -> {end}"
            );
        }
        let seq_len = end - start;
        if seq_len == 0 {
            continue;
        }
        let n_blocks = seq_len.div_ceil(block_size);
        if n_blocks > max_blocks_per_seq {
            hanzo_ml::bail!(
                "vulkan gather_kv_cache: seq {seq_idx} needs {n_blocks} blocks but block_table only has {max_blocks_per_seq}"
            );
        }
        let blk_ids = block_table_u32.i((seq_idx, ..n_blocks))?.contiguous()?;

        // key_cache: [num_blocks, kv_heads, head_size/x, block_size, x]
        // -> index_select(0) -> [n_blocks, kv_heads, head_size/x, block_size, x]
        // -> permute(0, 3, 1, 2, 4) -> [n_blocks, block_size, kv_heads, head_size/x, x]
        // -> reshape -> [n_blocks * block_size, kv_heads, head_size] -> narrow(0, 0, seq_len)
        let k_seq = key_cache
            .index_select(&blk_ids, 0)?
            .permute((0, 3, 1, 2, 4))?
            .contiguous()?
            .reshape((n_blocks * block_size, num_kv_heads, head_size))?
            .narrow(0, 0, seq_len)?;

        // value_cache: [num_blocks, kv_heads, head_size, block_size]
        // -> index_select(0) -> [n_blocks, kv_heads, head_size, block_size]
        // -> permute(0, 3, 1, 2) -> [n_blocks, block_size, kv_heads, head_size]
        // -> reshape -> [n_blocks * block_size, kv_heads, head_size] -> narrow(0, 0, seq_len)
        let v_seq = value_cache
            .index_select(&blk_ids, 0)?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .reshape((n_blocks * block_size, num_kv_heads, head_size))?
            .narrow(0, 0, seq_len)?;

        k_seqs.push(k_seq);
        v_seqs.push(v_seq);
    }

    let k_cat = if k_seqs.len() == 1 {
        k_seqs.pop().unwrap()
    } else {
        Tensor::cat(&k_seqs, 0)?
    };
    let v_cat = if v_seqs.len() == 1 {
        v_seqs.pop().unwrap()
    } else {
        Tensor::cat(&v_seqs, 0)?
    };

    let k_out = if k_cat.dtype() == out_dtype {
        k_cat
    } else {
        k_cat.to_dtype(out_dtype)?
    };
    let v_out = if v_cat.dtype() == out_dtype {
        v_cat
    } else {
        v_cat.to_dtype(out_dtype)?
    };

    Ok((k_out, v_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn gather_kv_cache_unpacks_rank5_key_and_rank4_value_across_multi_seq_blocks() -> Result<()> {
        // Test the exact rank-5 key / rank-4 value gather math on CPU (backend-portable ops;
        // exercises identical tensor transforms as Vulkan).
        let dev = Device::Cpu;
        let num_blocks = 4usize;
        let kv_heads = 2usize;
        let head_size = 8usize;
        let x = 4usize;
        let block_size = 2usize;

        let mut k_data = vec![0f32; num_blocks * kv_heads * (head_size / x) * block_size * x];
        let mut v_data = vec![0f32; num_blocks * kv_heads * head_size * block_size];

        // Fill each physical (block, head, slot, dim) with a unique value.
        for b in 0..num_blocks {
            for h in 0..kv_heads {
                for slot in 0..block_size {
                    for d in 0..head_size {
                        let val = (b * 1000 + h * 100 + slot * 10 + d) as f32;
                        let gx = d / x;
                        let lx = d % x;
                        let k_idx = (((b * kv_heads + h) * (head_size / x) + gx) * block_size
                            + slot)
                            * x
                            + lx;
                        k_data[k_idx] = val;
                        let v_idx = ((b * kv_heads + h) * head_size + d) * block_size + slot;
                        v_data[v_idx] = -val;
                    }
                }
            }
        }

        let key_cache = Tensor::from_vec(
            k_data,
            (num_blocks, kv_heads, head_size / x, block_size, x),
            &dev,
        )?;
        let value_cache = Tensor::from_vec(
            v_data,
            (num_blocks, kv_heads, head_size, block_size),
            &dev,
        )?;

        // Seq 0: len 3 -> physical blocks [2, 0] (tokens: b2.s0, b2.s1, b0.s0)
        // Seq 1: len 2 -> physical blocks [3, 1] (tokens: b3.s0, b3.s1)
        let block_table = Tensor::from_vec(vec![2u32, 0, 3, 1], (2, 2), &dev)?;
        let cu_seq_lens = Tensor::from_vec(vec![0u32, 3, 5], 3, &dev)?;

        let (k_out, v_out) = gather_kv_cache(
            &key_cache,
            &value_cache,
            None,
            None,
            &block_table,
            &cu_seq_lens,
            DType::F32,
        )?;
        assert_eq!(k_out.dims(), &[5, kv_heads, head_size]);
        assert_eq!(v_out.dims(), &[5, kv_heads, head_size]);

        let k_vals = k_out.flatten_all()?.to_vec1::<f32>()?;
        let v_vals = v_out.flatten_all()?.to_vec1::<f32>()?;

        let expected_slots = [(2usize, 0usize), (2, 1), (0, 0), (3, 0), (3, 1)];
        for (tok, &(b, slot)) in expected_slots.iter().enumerate() {
            for h in 0..kv_heads {
                for d in 0..head_size {
                    let expected = (b * 1000 + h * 100 + slot * 10 + d) as f32;
                    let idx = (tok * kv_heads + h) * head_size + d;
                    assert_eq!(k_vals[idx], expected);
                    assert_eq!(v_vals[idx], -expected);
                }
            }
        }
        Ok(())
    }
}
