#![cfg(feature = "vulkan")]

use std::collections::HashMap;

use hanzo_ml::{DType, Device, Result, Tensor};

fn vulkan_dev() -> Option<Device> {
    Device::new_vulkan(0).ok()
}

#[test]
fn vulkan_gather_kv_standard_f32_and_copy_blocks_parity() -> Result<()> {
    let Some(dev) = vulkan_dev() else {
        eprintln!("skipping: no Vulkan GPU available");
        return Ok(());
    };
    let num_blocks = 6usize;
    let kv_heads = 2usize;
    let head_size = 64usize;
    let block_size = 16usize;
    let x = 4usize; // 16 / sizeof(f32)
    let seq_lens = [20usize, 18usize];
    let total_tokens: usize = seq_lens.iter().sum();

    let k_data: Vec<f32> = (0..total_tokens * kv_heads * head_size)
        .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let v_data: Vec<f32> = (0..total_tokens * kv_heads * head_size)
        .map(|i| (((i * 11 + 5) % 37) as f32 - 18.0) * 0.05)
        .collect();

    let k_t = Tensor::from_vec(k_data.clone(), (total_tokens, kv_heads, head_size), &dev)?;
    let v_t = Tensor::from_vec(v_data.clone(), (total_tokens, kv_heads, head_size), &dev)?;
    let mut k_cache = Tensor::zeros(
        (num_blocks, kv_heads, head_size / x, block_size, x),
        DType::F32,
        &dev,
    )?;
    let mut v_cache = Tensor::zeros(
        (num_blocks, kv_heads, head_size, block_size),
        DType::F32,
        &dev,
    )?;

    // Seq 0 -> blocks [2, 0]; Seq 1 -> blocks [4, 1]
    let bt_rows = [vec![2i32, 0], vec![4, 1]];
    let mut slots = Vec::with_capacity(total_tokens);
    for (s, &len) in seq_lens.iter().enumerate() {
        for off in 0..len {
            let blk = bt_rows[s][off / block_size] as i64;
            slots.push(blk * block_size as i64 + (off % block_size) as i64);
        }
    }
    let slot_mapping = Tensor::from_vec(slots, (total_tokens,), &dev)?;
    hanzo_paged_attn::reshape_and_cache(
        &k_t,
        &v_t,
        None,
        None,
        &mut k_cache,
        &mut v_cache,
        &slot_mapping,
    )?;

    // Test gather_kv_cache with I32 block_table (verifies DSL path + I32 conversion)
    let bt_i32 = Tensor::from_vec(vec![2i32, 0, 4, 1], (2, 2), &dev)?;
    let cu = Tensor::from_vec(
        vec![0u32, seq_lens[0] as u32, total_tokens as u32],
        (3,),
        &dev,
    )?;
    let (gk, gv) = hanzo_paged_attn::gather_kv_cache(
        &k_cache,
        &v_cache,
        None,
        None,
        &bt_i32,
        &cu,
        DType::F32,
    )?;
    let gk_host = gk
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let gv_host = gv
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_k_err = gk_host
        .iter()
        .zip(&k_data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_v_err = gv_host
        .iter()
        .zip(&v_data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_k_err < 1e-5, "vulkan f32 gather K max_err={max_k_err}");
    assert!(max_v_err < 1e-5, "vulkan f32 gather V max_err={max_v_err}");

    // Test copy_blocks: copy block 2 -> block 5 and verify seq 0 gathered via [5, 0] matches exactly.
    let mut mapping = HashMap::new();
    mapping.insert(2usize, vec![5usize]);
    hanzo_paged_attn::copy_blocks(vec![&mut k_cache], vec![&mut v_cache], &mapping)?;
    let bt_copied = Tensor::from_vec(vec![5u32, 0], (1, 2), &dev)?;
    let cu_one = Tensor::from_vec(vec![0u32, seq_lens[0] as u32], (2,), &dev)?;
    let (ck, cv) = hanzo_paged_attn::gather_kv_cache(
        &k_cache,
        &v_cache,
        None,
        None,
        &bt_copied,
        &cu_one,
        DType::F32,
    )?;
    let seq0_elems = seq_lens[0] * kv_heads * head_size;
    let ck_err = ck
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .zip(&k_data[..seq0_elems])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cv_err = cv
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .zip(&v_data[..seq0_elems])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "vulkan f32 paged parity: gather_k={max_k_err:.2e} gather_v={max_v_err:.2e} copy_k={ck_err:.2e} copy_v={cv_err:.2e}"
    );
    assert!(ck_err < 1e-5, "vulkan copy_blocks K err={ck_err}");
    assert!(cv_err < 1e-5, "vulkan copy_blocks V err={cv_err}");
    Ok(())
}

#[test]
fn vulkan_gather_kv_int8_u32_parity() -> Result<()> {
    let Some(dev) = vulkan_dev() else {
        eprintln!("skipping: no Vulkan GPU available");
        return Ok(());
    };
    let num_blocks = 4usize;
    let kv_heads = 2usize;
    let head_size = 64usize;
    let block_size = 16usize;
    let wpt = head_size / 4 + 1; // 17 u32 words per token
    let seq_len = 22usize;

    let k_data: Vec<f32> = (0..seq_len * kv_heads * head_size)
        .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let v_data: Vec<f32> = (0..seq_len * kv_heads * head_size)
        .map(|i| (((i * 17 + 2) % 47) as f32 - 23.0) * 0.04)
        .collect();

    let k_t = Tensor::from_vec(k_data.clone(), (seq_len, kv_heads, head_size), &dev)?;
    let v_t = Tensor::from_vec(v_data.clone(), (seq_len, kv_heads, head_size), &dev)?;
    let mut k_cache = Tensor::zeros((num_blocks, kv_heads, block_size, wpt, 1), DType::U32, &dev)?;
    let mut v_cache = Tensor::zeros((num_blocks, kv_heads, block_size, wpt), DType::U32, &dev)?;

    let phys = [3u32, 1u32];
    let slots: Vec<i64> = (0..seq_len)
        .map(|off| (phys[off / block_size] as usize * block_size + off % block_size) as i64)
        .collect();
    let slot_mapping = Tensor::from_vec(slots, (seq_len,), &dev)?;
    hanzo_paged_attn::reshape_and_cache(
        &k_t,
        &v_t,
        None,
        None,
        &mut k_cache,
        &mut v_cache,
        &slot_mapping,
    )?;

    let bt = Tensor::from_vec(phys.to_vec(), (1, 2), &dev)?;
    let cu = Tensor::from_vec(vec![0u32, seq_len as u32], (2,), &dev)?;
    let (gk, gv) =
        hanzo_paged_attn::gather_kv_cache(&k_cache, &v_cache, None, None, &bt, &cu, DType::F32)?;
    let gk_host = gk
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let gv_host = gv
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_k_err = gk_host
        .iter()
        .zip(&k_data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_v_err = gv_host
        .iter()
        .zip(&v_data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "vulkan int8 gather_kv_cache parity: max_k_err={max_k_err:.5} max_v_err={max_v_err:.5}"
    );
    assert!(max_k_err < 0.02, "vulkan int8 gather K max_err={max_k_err}");
    assert!(max_v_err < 0.02, "vulkan int8 gather V max_err={max_v_err}");
    Ok(())
}
