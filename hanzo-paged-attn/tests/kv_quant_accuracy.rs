//! End-to-end numerical accuracy, Zen 7 memory reduction, and native Metal GPU kernel
//! verification tests for 4-bit (`Q4` RHT + group-64 Lloyd-Max) and 3-bit Polar/TurboQuant
//! (`Q3` Polar-16 K / Polar-128 V) paged KV cache.

use hanzo_ml::{DType, Device, Tensor};
use hanzo_paged_attn::kv_quant::{
    gather_kv_cache_packed_cpu, paged_attention_packed_cpu, q3_key_words_per_token,
    q3_value_words_per_token, q4_words_per_token, reshape_and_cache_packed_in_place,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn uniform(&mut self) -> f32 {
        (self.next_u32() as f32 + 0.5) / (u32::MAX as f32 + 1.0)
    }

    fn gauss(&mut self) -> f32 {
        // Box-Muller transform
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    (dot / ((na * nb).sqrt() + 1e-12)) as f32
}

/// Build a realistic long-context needle-in-a-haystack GQA attention benchmark with
/// Zen 7 head dimensions (`num_heads = 16`, `num_kv_heads = 2`, `head_dim = 256`),
/// persistent key channel outliers, and planted needle tokens.
fn build_needle_fixture(
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let outlier_channels: Vec<usize> = [3usize, 17, 42, 65, 111, 148, 199, 240]
        .into_iter()
        .filter(|&c| c < head_dim)
        .take((head_dim / 32).max(1))
        .collect();

    let mut k = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    let mut v = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let base = (t * num_kv_heads + h) * head_dim;
            for d in 0..head_dim {
                k[base + d] = rng.gauss() * 0.5;
                v[base + d] = rng.gauss() * 0.5;
            }
            for &c in &outlier_channels {
                if c < head_dim {
                    let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
                    k[base + c] += sign * 4.0;
                }
            }
        }
    }

    // Plant needles across early, middle, and late context positions.
    let needle_positions = [seq_len / 10, seq_len / 2 + 13, (seq_len * 7) / 8];
    for &pos in &needle_positions {
        for h in 0..num_kv_heads {
            let base = (pos * num_kv_heads + h) * head_dim;
            for d in 0..head_dim {
                k[base + d] = rng.gauss() * 1.0;
                v[base + d] = rng.gauss() * 1.0;
            }
            for &c in &outlier_channels {
                if c < head_dim {
                    let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
                    k[base + c] += sign * 4.0;
                }
            }
        }
    }

    // Build queries across all `num_heads` targeting different needle combinations.
    let q_per_kv = num_heads / num_kv_heads;
    let mut q = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kv_h = h / q_per_kv;
        let primary = needle_positions[h % needle_positions.len()];
        let secondary = needle_positions[(h + 1) % needle_positions.len()];
        let p_base = (primary * num_kv_heads + kv_h) * head_dim;
        let s_base = (secondary * num_kv_heads + kv_h) * head_dim;
        let q_base = h * head_dim;
        let (wp, ws) = if h % 2 == 0 {
            (0.65, 0.0)
        } else {
            (0.50, 0.30)
        };
        for d in 0..head_dim {
            q[q_base + d] = wp * k[p_base + d] + ws * k[s_base + d] + rng.gauss() * 0.12;
        }
        for &c in &outlier_channels {
            if c < head_dim {
                q[q_base + c] *= 0.1;
            }
        }
    }

    // Exact BF16-rounded reference attention (matches BF16 KV cache ground truth).
    let to_bf16 = |x: f32| half::bf16::from_f32(x).to_f32();
    let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut ref_out = vec![0.0f32; num_heads * head_dim];
    let mut logits = vec![0.0f32; seq_len];
    for h in 0..num_heads {
        let kv_h = h / q_per_kv;
        let q_base = h * head_dim;
        let mut max_l = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let k_base = (t * num_kv_heads + kv_h) * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += to_bf16(q[q_base + d]) * to_bf16(k[k_base + d]);
            }
            let l = dot * softmax_scale;
            logits[t] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_e += *l;
        }
        let inv_sum = 1.0f32 / sum_e;
        for t in 0..seq_len {
            let wt = logits[t] * inv_sum;
            let v_base = (t * num_kv_heads + kv_h) * head_dim;
            for d in 0..head_dim {
                ref_out[q_base + d] += wt * to_bf16(v[v_base + d]);
            }
        }
    }

    (q, k, v, ref_out)
}

#[test]
fn zen7_1m_memory_reduction_q4_and_q3() {
    // Zen 7 full-attention KV dimensions: 10 full_attn layers x 2 kv_heads x 256 head_dim.
    let layers = 10usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let tokens_1m = 1_048_576usize;
    let gib = (1u64 << 30) as f64;

    let bf16_bytes = layers * 2 * kv_heads * head_dim * 2 * tokens_1m;
    let fp8_bytes = layers * 2 * kv_heads * head_dim * tokens_1m;
    let q4_bytes = layers * kv_heads * (2 * q4_words_per_token(head_dim)) * 4 * tokens_1m;
    let q3_bytes = layers
        * kv_heads
        * (q3_key_words_per_token(head_dim) + q3_value_words_per_token(head_dim))
        * 4
        * tokens_1m;

    let bf16_gib = bf16_bytes as f64 / gib;
    let fp8_gib = fp8_bytes as f64 / gib;
    let q4_gib = q4_bytes as f64 / gib;
    let q3_gib = q3_bytes as f64 / gib;

    let q4_vs_fp8 = fp8_bytes as f64 / q4_bytes as f64;
    let q4_vs_bf16 = bf16_bytes as f64 / q4_bytes as f64;
    let q3_vs_fp8 = fp8_bytes as f64 / q3_bytes as f64;
    let q3_vs_bf16 = bf16_bytes as f64 / q3_bytes as f64;

    eprintln!(
        "Zen 7 1M-ctx KV footprint: BF16={bf16_gib:.2} GiB | FP8={fp8_gib:.2} GiB | \
         Q4={q4_gib:.3} GiB ({q4_vs_fp8:.2}x FP8, {q4_vs_bf16:.2}x BF16) | \
         Q3={q3_gib:.3} GiB ({q3_vs_fp8:.2}x FP8, {q3_vs_bf16:.2}x BF16)"
    );

    assert!((bf16_gib - 20.0).abs() < 1e-6);
    assert!((fp8_gib - 10.0).abs() < 1e-6);
    assert!(q4_vs_fp8 >= 1.85, "Q4 vs FP8 {q4_vs_fp8:.3}x < 1.85x");
    assert!(q4_vs_bf16 >= 3.70, "Q4 vs BF16 {q4_vs_bf16:.3}x < 3.70x");
    assert!(q3_vs_fp8 >= 2.70, "Q3 vs FP8 {q3_vs_fp8:.3}x < 2.70x");
    assert!(q3_vs_bf16 >= 5.50, "Q3 vs BF16 {q3_vs_bf16:.3}x < 5.50x");
}

#[test]
fn long_context_needle_retrieval_cpu_oracle_q4_and_q3() -> hanzo_ml::Result<()> {
    let seq_len = 2048usize;
    let num_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 32usize;
    let num_blocks = seq_len.div_ceil(block_size) + 4; // extra unused blocks to test non-contiguous mapping
    let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();

    let (q_vec, k_vec, v_vec, ref_out) =
        build_needle_fixture(seq_len, num_heads, num_kv_heads, head_dim, 2026);

    // Non-contiguous reversed block mapping to verify paged indirection thoroughly.
    let logical_blocks = seq_len.div_ceil(block_size);
    let block_table_vec: Vec<u32> = (0..logical_blocks)
        .map(|b| (num_blocks - 1 - b) as u32)
        .collect();
    let slot_mapping_vec: Vec<i64> = (0..seq_len)
        .map(|t| {
            let blk = block_table_vec[t / block_size] as i64;
            blk * (block_size as i64) + (t % block_size) as i64
        })
        .collect();

    let dev = Device::Cpu;
    let q_t = Tensor::from_vec(q_vec, (1, num_heads, head_dim), &dev)?;
    let k_t = Tensor::from_vec(k_vec, (seq_len, num_kv_heads, head_dim), &dev)?;
    let v_t = Tensor::from_vec(v_vec, (seq_len, num_kv_heads, head_dim), &dev)?;
    let slot_t = Tensor::from_vec(slot_mapping_vec, (seq_len,), &dev)?;
    let bt_t = Tensor::from_vec(block_table_vec, (1, logical_blocks), &dev)?;
    let cl_t = Tensor::from_vec(vec![seq_len as u32], (1,), &dev)?;

    // --- Q4 ---
    let q4_wpt = q4_words_per_token(head_dim);
    let kc_q4 = Tensor::zeros(
        (num_blocks, num_kv_heads, block_size, q4_wpt / 2, 2),
        DType::U32,
        &dev,
    )?;
    let vc_q4 = Tensor::zeros(
        (num_blocks, num_kv_heads, block_size, q4_wpt),
        DType::U32,
        &dev,
    )?;
    reshape_and_cache_packed_in_place(&k_t, &v_t, &kc_q4, &vc_q4, &slot_t)?;
    let out_q4 = paged_attention_packed_cpu(
        &q_t,
        &kc_q4,
        &vc_q4,
        &bt_t,
        &cl_t,
        None,
        softmax_scale,
        1.0,
        None,
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let cos_q4 = cosine_sim(&ref_out, &out_q4);

    // --- Q3 Polar/TurboQuant ---
    let q3_kw = q3_key_words_per_token(head_dim);
    let q3_vw = q3_value_words_per_token(head_dim);
    let kc_q3 = Tensor::zeros(
        (num_blocks, num_kv_heads, block_size, q3_kw, 1),
        DType::U32,
        &dev,
    )?;
    let vc_q3 = Tensor::zeros(
        (num_blocks, num_kv_heads, block_size, q3_vw),
        DType::U32,
        &dev,
    )?;
    reshape_and_cache_packed_in_place(&k_t, &v_t, &kc_q3, &vc_q3, &slot_t)?;
    let out_q3 = paged_attention_packed_cpu(
        &q_t,
        &kc_q3,
        &vc_q3,
        &bt_t,
        &cl_t,
        None,
        softmax_scale,
        1.0,
        None,
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let cos_q3 = cosine_sim(&ref_out, &out_q3);

    eprintln!(
        "CPU Oracle 2048-tok Zen7 needle retrieval (16Q/2KV, d=256): Q4 cos={cos_q4:.5}, Q3 cos={cos_q3:.5}"
    );
    assert!(
        cos_q4 >= 0.995,
        "Q4 attention cosine similarity {cos_q4:.5} < 0.995"
    );
    assert!(
        cos_q3 >= 0.990,
        "Q3 Polar/TurboQuant attention cosine similarity {cos_q3:.5} < 0.990"
    );

    // Verify gather_kv_cache round-trip reconstructs keys & values cleanly.
    let cu = Tensor::from_vec(vec![0u32, seq_len as u32], (2,), &dev)?;
    let (kg4, vg4) = gather_kv_cache_packed_cpu(&kc_q4, &vc_q4, &bt_t, &cu, DType::F32)?;
    assert_eq!(kg4.dims3()?, (seq_len, num_kv_heads, head_dim));
    assert_eq!(vg4.dims3()?, (seq_len, num_kv_heads, head_dim));
    let k_orig = k_t.flatten_all()?.to_vec1::<f32>()?;
    let v_orig = v_t.flatten_all()?.to_vec1::<f32>()?;
    let k_g4_cos = cosine_sim(&k_orig, &kg4.flatten_all()?.to_vec1::<f32>()?);
    let v_g4_cos = cosine_sim(&v_orig, &vg4.flatten_all()?.to_vec1::<f32>()?);
    assert!(k_g4_cos >= 0.995, "Q4 gathered K cos {k_g4_cos:.5} < 0.995");
    assert!(v_g4_cos >= 0.994, "Q4 gathered V cos {v_g4_cos:.5} < 0.994");

    let (kg3, vg3) = gather_kv_cache_packed_cpu(&kc_q3, &vc_q3, &bt_t, &cu, DType::F32)?;
    let v_g3_cos = cosine_sim(&v_orig, &vg3.flatten_all()?.to_vec1::<f32>()?);
    assert!(v_g3_cos >= 0.990, "Q3 gathered V cos {v_g3_cos:.5} < 0.990");
    let _ = kg3;

    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn metal_q4_and_q3_kernels_match_cpu_and_pass_needle_retrieval() -> hanzo_ml::Result<()> {
    use hanzo_paged_attn::{gather_kv_cache, paged_attention, reshape_and_cache};
    use std::time::Instant;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Skipping Metal GPU test (no Metal device): {e}");
            return Ok(());
        }
    };

    // 1) Test v1 (short ctx=192) AND v2 partitioned (long ctx=2048, 4 partitions) across
    //    F32, F16, and BF16 on Zen 7 head dims (16Q/2KV, d=256) + d=128.
    for &(seq_len, num_heads, num_kv_heads, head_dim, dtype) in &[
        (192usize, 8usize, 2usize, 128usize, DType::F32),
        (256, 16, 2, 256, DType::F16),
        (2048, 16, 2, 256, DType::BF16),
        (2048, 16, 2, 256, DType::F32),
    ] {
        let block_size = 32usize;
        let logical_blocks = seq_len.div_ceil(block_size);
        let num_blocks = logical_blocks + 4;
        let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();

        let (q_vec, k_vec, v_vec, ref_out) =
            build_needle_fixture(seq_len, num_heads, num_kv_heads, head_dim, 2026);

        let bt_vec: Vec<u32> = (0..logical_blocks)
            .map(|b| (num_blocks - 1 - b) as u32)
            .collect();
        let slot_vec: Vec<i64> = (0..seq_len)
            .map(|t| {
                let blk = bt_vec[t / block_size] as i64;
                blk * (block_size as i64) + (t % block_size) as i64
            })
            .collect();

        let q_cpu = Tensor::from_vec(q_vec.clone(), (1, num_heads, head_dim), &Device::Cpu)?;
        let k_cpu = Tensor::from_vec(
            k_vec.clone(),
            (seq_len, num_kv_heads, head_dim),
            &Device::Cpu,
        )?;
        let v_cpu = Tensor::from_vec(
            v_vec.clone(),
            (seq_len, num_kv_heads, head_dim),
            &Device::Cpu,
        )?;
        let slot_cpu = Tensor::from_vec(slot_vec.clone(), (seq_len,), &Device::Cpu)?;
        let bt_cpu = Tensor::from_vec(bt_vec.clone(), (1, logical_blocks), &Device::Cpu)?;
        let cl_cpu = Tensor::from_vec(vec![seq_len as u32], (1,), &Device::Cpu)?;
        let cu_cpu = Tensor::from_vec(vec![0u32, seq_len as u32], (2,), &Device::Cpu)?;

        let q_m = q_cpu.to_dtype(dtype)?.to_device(&metal)?;
        let k_m = k_cpu.to_dtype(dtype)?.to_device(&metal)?;
        let v_m = v_cpu.to_dtype(dtype)?.to_device(&metal)?;
        let slot_m = slot_cpu.to_device(&metal)?;
        let bt_m = bt_cpu.to_device(&metal)?;
        let cl_m = cl_cpu.to_device(&metal)?;
        let cu_m = cu_cpu.to_device(&metal)?;

        // --- Q4 Metal vs CPU Oracle + BF16 Reference ---
        let q4_wpt = q4_words_per_token(head_dim);
        let kc_q4_m = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q4_wpt / 2, 2),
            DType::U32,
            &metal,
        )?;
        let vc_q4_m = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q4_wpt),
            DType::U32,
            &metal,
        )?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_q4_m, &vc_q4_m, &slot_m)?;
        let out_q4_m = paged_attention(
            &q_m,
            None,
            None,
            &kc_q4_m,
            &vc_q4_m,
            &bt_m,
            &cl_m,
            None,
            seq_len,
            softmax_scale,
            1.0,
            None,
        )?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        // Compare Metal Q4 against CPU Q4 oracle
        let kc_q4_c = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q4_wpt / 2, 2),
            DType::U32,
            &Device::Cpu,
        )?;
        let vc_q4_c = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q4_wpt),
            DType::U32,
            &Device::Cpu,
        )?;
        reshape_and_cache_packed_in_place(&k_cpu, &v_cpu, &kc_q4_c, &vc_q4_c, &slot_cpu)?;
        let out_q4_c = paged_attention_packed_cpu(
            &q_cpu,
            &kc_q4_c,
            &vc_q4_c,
            &bt_cpu,
            &cl_cpu,
            None,
            softmax_scale,
            1.0,
            None,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let cos_q4_vs_cpu = cosine_sim(&out_q4_m, &out_q4_c);
        let cos_q4_vs_ref = cosine_sim(&out_q4_m, &ref_out);
        let q4_min_cos = if head_dim >= 256 { 0.995 } else { 0.994 };
        assert!(
            cos_q4_vs_cpu >= 0.9995,
            "Metal Q4 vs CPU oracle mismatch ({dtype:?}, len={seq_len}, d={head_dim}): cos={cos_q4_vs_cpu:.6}"
        );
        assert!(
            cos_q4_vs_ref >= q4_min_cos,
            "Metal Q4 vs BF16 ref ({dtype:?}, len={seq_len}, d={head_dim}): cos={cos_q4_vs_ref:.5} < {q4_min_cos}"
        );

        // Verify Metal Q4 gather_kv_cache matches CPU oracle
        let (kg4_m, vg4_m) = gather_kv_cache(&kc_q4_m, &vc_q4_m, None, None, &bt_m, &cu_m, dtype)?;
        let (kg4_c, vg4_c) =
            gather_kv_cache_packed_cpu(&kc_q4_c, &vc_q4_c, &bt_cpu, &cu_cpu, DType::F32)?;
        let kg4_cos = cosine_sim(
            &kg4_m
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &kg4_c.flatten_all()?.to_vec1::<f32>()?,
        );
        let vg4_cos = cosine_sim(
            &vg4_m
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &vg4_c.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(kg4_cos >= 0.999, "Metal Q4 gather K vs CPU: {kg4_cos:.6}");
        assert!(vg4_cos >= 0.999, "Metal Q4 gather V vs CPU: {vg4_cos:.6}");

        // --- Q3 Polar/TurboQuant Metal vs CPU Oracle + BF16 Reference ---
        let q3_kw = q3_key_words_per_token(head_dim);
        let q3_vw = q3_value_words_per_token(head_dim);
        let kc_q3_m = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q3_kw, 1),
            DType::U32,
            &metal,
        )?;
        let vc_q3_m = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q3_vw),
            DType::U32,
            &metal,
        )?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_q3_m, &vc_q3_m, &slot_m)?;
        let out_q3_m = paged_attention(
            &q_m,
            None,
            None,
            &kc_q3_m,
            &vc_q3_m,
            &bt_m,
            &cl_m,
            None,
            seq_len,
            softmax_scale,
            1.0,
            None,
        )?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let kc_q3_c = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q3_kw, 1),
            DType::U32,
            &Device::Cpu,
        )?;
        let vc_q3_c = Tensor::zeros(
            (num_blocks, num_kv_heads, block_size, q3_vw),
            DType::U32,
            &Device::Cpu,
        )?;
        reshape_and_cache_packed_in_place(&k_cpu, &v_cpu, &kc_q3_c, &vc_q3_c, &slot_cpu)?;
        let out_q3_c = paged_attention_packed_cpu(
            &q_cpu,
            &kc_q3_c,
            &vc_q3_c,
            &bt_cpu,
            &cl_cpu,
            None,
            softmax_scale,
            1.0,
            None,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let cos_q3_vs_cpu = cosine_sim(&out_q3_m, &out_q3_c);
        let cos_q3_vs_ref = cosine_sim(&out_q3_m, &ref_out);
        assert!(
            cos_q3_vs_cpu >= 0.999,
            "Metal Q3 vs CPU oracle mismatch ({dtype:?}, len={seq_len}, d={head_dim}): cos={cos_q3_vs_cpu:.6}"
        );
        assert!(
            cos_q3_vs_ref >= 0.990,
            "Metal Q3 vs BF16 ref ({dtype:?}, len={seq_len}, d={head_dim}): cos={cos_q3_vs_ref:.5} < 0.990"
        );

        let (kg3_m, vg3_m) = gather_kv_cache(&kc_q3_m, &vc_q3_m, None, None, &bt_m, &cu_m, dtype)?;
        let (kg3_c, vg3_c) =
            gather_kv_cache_packed_cpu(&kc_q3_c, &vc_q3_c, &bt_cpu, &cu_cpu, DType::F32)?;
        let kg3_cos = cosine_sim(
            &kg3_m
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &kg3_c.flatten_all()?.to_vec1::<f32>()?,
        );
        let vg3_cos = cosine_sim(
            &vg3_m
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &vg3_c.flatten_all()?.to_vec1::<f32>()?,
        );
        assert!(kg3_cos >= 0.998, "Metal Q3 gather K vs CPU: {kg3_cos:.6}");
        assert!(vg3_cos >= 0.998, "Metal Q3 gather V vs CPU: {vg3_cos:.6}");

        eprintln!(
            "Metal GPU PASS ({dtype:?}, len={seq_len}, {num_heads}Q/{num_kv_heads}KV, d={head_dim}): \
             Q4 cos={cos_q4_vs_ref:.5} (vs_cpu={cos_q4_vs_cpu:.5}) | \
             Q3 cos={cos_q3_vs_ref:.5} (vs_cpu={cos_q3_vs_cpu:.5})"
        );

        // Quick Metal decode latency comparison at 2048-tok BF16 Zen 7 shape
        if seq_len == 2048 && dtype == DType::BF16 {
            let x = 8usize; // 16 / 2 bytes for BF16
            let kc_bf16 = Tensor::zeros(
                (num_blocks, num_kv_heads, head_dim / x, block_size, x),
                DType::BF16,
                &metal,
            )?;
            let vc_bf16 = Tensor::zeros(
                (num_blocks, num_kv_heads, head_dim, block_size),
                DType::BF16,
                &metal,
            )?;
            reshape_and_cache(&k_m, &v_m, None, None, &kc_bf16, &vc_bf16, &slot_m)?;
            let iters = 30usize;

            let bench = |kc: &Tensor, vc: &Tensor| -> hanzo_ml::Result<f64> {
                // Warmup
                let _ = paged_attention(
                    &q_m,
                    None,
                    None,
                    kc,
                    vc,
                    &bt_m,
                    &cl_m,
                    None,
                    seq_len,
                    softmax_scale,
                    1.0,
                    None,
                )?
                .to_device(&Device::Cpu)?;
                let t0 = Instant::now();
                let mut last = None;
                for _ in 0..iters {
                    last = Some(paged_attention(
                        &q_m,
                        None,
                        None,
                        kc,
                        vc,
                        &bt_m,
                        &cl_m,
                        None,
                        seq_len,
                        softmax_scale,
                        1.0,
                        None,
                    )?);
                }
                let _ = last.unwrap().to_device(&Device::Cpu)?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
            };

            let us_bf16 = bench(&kc_bf16, &vc_bf16)?;
            let us_q4 = bench(&kc_q4_m, &vc_q4_m)?;
            let us_q3 = bench(&kc_q3_m, &vc_q3_m)?;
            eprintln!(
                "Metal M4 Max decode (2048 tok, 16Q/2KV, d=256, BF16): BF16={us_bf16:.1} us | Q4={us_q4:.1} us | Q3={us_q3:.1} us"
            );
        }
    }

    // 2) Benchmark long-context Metal decode (16384 tokens, Zen 7 16Q/2KV, d=256, BF16)
    //    where KV cache bandwidth dominates and 4-bit/3-bit memory compression shines!
    {
        let seq_len = 16_384usize;
        let num_heads = 16usize;
        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let block_size = 32usize;
        let logical_blocks = seq_len / block_size;
        let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();

        let q_m =
            Tensor::randn(0.0f32, 1.0, (1, num_heads, head_dim), &metal)?.to_dtype(DType::BF16)?;
        let k_m = Tensor::randn(0.0f32, 1.0, (seq_len, num_kv_heads, head_dim), &metal)?
            .to_dtype(DType::BF16)?;
        let v_m = Tensor::randn(0.0f32, 1.0, (seq_len, num_kv_heads, head_dim), &metal)?
            .to_dtype(DType::BF16)?;
        let slot_m = Tensor::from_vec((0..seq_len as i64).collect::<Vec<_>>(), (seq_len,), &metal)?;
        let bt_m = Tensor::from_vec(
            (0..logical_blocks as u32).collect::<Vec<_>>(),
            (1, logical_blocks),
            &metal,
        )?;
        let cl_m = Tensor::from_vec(vec![seq_len as u32], (1,), &metal)?;

        let x = 8usize;
        let kc_bf16 = Tensor::zeros(
            (logical_blocks, num_kv_heads, head_dim / x, block_size, x),
            DType::BF16,
            &metal,
        )?;
        let vc_bf16 = Tensor::zeros(
            (logical_blocks, num_kv_heads, head_dim, block_size),
            DType::BF16,
            &metal,
        )?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_bf16, &vc_bf16, &slot_m)?;

        let q4_wpt = q4_words_per_token(head_dim);
        let kc_q4 = Tensor::zeros(
            (logical_blocks, num_kv_heads, block_size, q4_wpt / 2, 2),
            DType::U32,
            &metal,
        )?;
        let vc_q4 = Tensor::zeros(
            (logical_blocks, num_kv_heads, block_size, q4_wpt),
            DType::U32,
            &metal,
        )?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_q4, &vc_q4, &slot_m)?;

        let q3_kw = q3_key_words_per_token(head_dim);
        let q3_vw = q3_value_words_per_token(head_dim);
        let kc_q3 = Tensor::zeros(
            (logical_blocks, num_kv_heads, block_size, q3_kw, 1),
            DType::U32,
            &metal,
        )?;
        let vc_q3 = Tensor::zeros(
            (logical_blocks, num_kv_heads, block_size, q3_vw),
            DType::U32,
            &metal,
        )?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_q3, &vc_q3, &slot_m)?;

        let iters = 30usize;
        let bench = |kc: &Tensor, vc: &Tensor| -> hanzo_ml::Result<f64> {
            let _ = paged_attention(
                &q_m,
                None,
                None,
                kc,
                vc,
                &bt_m,
                &cl_m,
                None,
                seq_len,
                softmax_scale,
                1.0,
                None,
            )?
            .to_device(&Device::Cpu)?;
            let t0 = Instant::now();
            let mut last = None;
            for _ in 0..iters {
                last = Some(paged_attention(
                    &q_m,
                    None,
                    None,
                    kc,
                    vc,
                    &bt_m,
                    &cl_m,
                    None,
                    seq_len,
                    softmax_scale,
                    1.0,
                    None,
                )?);
            }
            let _ = last.unwrap().to_device(&Device::Cpu)?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
        };
        let us_bf16 = bench(&kc_bf16, &vc_bf16)?;
        let us_q4 = bench(&kc_q4, &vc_q4)?;
        let us_q3 = bench(&kc_q3, &vc_q3)?;
        eprintln!(
            "Metal M4 Max decode (16384 tok, 16Q/2KV, d=256, BF16): BF16={us_bf16:.1} us | Q4={us_q4:.1} us ({:.2}x) | Q3={us_q3:.1} us ({:.2}x)",
            us_bf16 / us_q4,
            us_bf16 / us_q3
        );
    }

    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn metal_q4_and_q3_ragged_batch_alibi_softcap_sinks() -> hanzo_ml::Result<()> {
    use hanzo_paged_attn::{paged_attention, reshape_and_cache};

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return Ok(()),
    };

    let lens = [150usize, 700usize];
    let total_tokens: usize = lens.iter().sum();
    let max_len = *lens.iter().max().unwrap();
    let num_seqs = lens.len();
    let num_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let block_size = 32usize;
    let max_blocks = max_len.div_ceil(block_size);
    let total_blocks: usize = lens.iter().map(|l| l.div_ceil(block_size)).sum();
    let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();
    let softcapping = 30.0f32;

    let mut rng = Rng::new(777);
    let q_vec: Vec<f32> = (0..num_seqs * num_heads * head_dim)
        .map(|_| rng.gauss() * 0.5)
        .collect();
    let k_vec: Vec<f32> = (0..total_tokens * num_kv_heads * head_dim)
        .map(|_| rng.gauss() * 0.5)
        .collect();
    let v_vec: Vec<f32> = (0..total_tokens * num_kv_heads * head_dim)
        .map(|_| rng.gauss() * 0.5)
        .collect();
    let alibi_vec: Vec<f32> = (0..num_heads).map(|h| 0.01 * (h as f32 + 1.0)).collect();
    let sinks_vec: Vec<f32> = (0..num_heads).map(|h| -0.5 + 0.25 * h as f32).collect();

    let mut bt_vec = vec![0u32; num_seqs * max_blocks];
    let mut slot_vec = Vec::with_capacity(total_tokens);
    let mut next_blk = 0u32;
    for (s, &len) in lens.iter().enumerate() {
        let nb = len.div_ceil(block_size);
        for b in 0..nb {
            bt_vec[s * max_blocks + b] = next_blk;
            next_blk += 1;
        }
        for t in 0..len {
            let blk = bt_vec[s * max_blocks + t / block_size] as i64;
            slot_vec.push(blk * block_size as i64 + (t % block_size) as i64);
        }
    }

    let q_c = Tensor::from_vec(q_vec, (num_seqs, num_heads, head_dim), &Device::Cpu)?;
    let k_c = Tensor::from_vec(k_vec, (total_tokens, num_kv_heads, head_dim), &Device::Cpu)?;
    let v_c = Tensor::from_vec(v_vec, (total_tokens, num_kv_heads, head_dim), &Device::Cpu)?;
    let slot_c = Tensor::from_vec(slot_vec, (total_tokens,), &Device::Cpu)?;
    let bt_c = Tensor::from_vec(bt_vec, (num_seqs, max_blocks), &Device::Cpu)?;
    let cl_c = Tensor::from_vec(
        lens.iter().map(|&l| l as u32).collect::<Vec<_>>(),
        (num_seqs,),
        &Device::Cpu,
    )?;
    let alibi_c = Tensor::from_vec(alibi_vec, (num_heads,), &Device::Cpu)?;
    let sinks_c = Tensor::from_vec(sinks_vec, (num_heads,), &Device::Cpu)?;

    let q_m = q_c.to_device(&metal)?;
    let k_m = k_c.to_device(&metal)?;
    let v_m = v_c.to_device(&metal)?;
    let slot_m = slot_c.to_device(&metal)?;
    let bt_m = bt_c.to_device(&metal)?;
    let cl_m = cl_c.to_device(&metal)?;
    let alibi_m = alibi_c.to_device(&metal)?;
    let sinks_m = sinks_c.to_device(&metal)?;

    for is_q3 in [false, true] {
        let (k_shape, v_shape) = if is_q3 {
            (
                (
                    total_blocks,
                    num_kv_heads,
                    block_size,
                    q3_key_words_per_token(head_dim),
                    1,
                ),
                (
                    total_blocks,
                    num_kv_heads,
                    block_size,
                    q3_value_words_per_token(head_dim),
                ),
            )
        } else {
            let wpt = q4_words_per_token(head_dim);
            (
                (total_blocks, num_kv_heads, block_size, wpt / 2, 2),
                (total_blocks, num_kv_heads, block_size, wpt),
            )
        };

        let kc_m = Tensor::zeros(k_shape, DType::U32, &metal)?;
        let vc_m = Tensor::zeros(v_shape, DType::U32, &metal)?;
        reshape_and_cache(&k_m, &v_m, None, None, &kc_m, &vc_m, &slot_m)?;
        let out_m = paged_attention(
            &q_m,
            None,
            None,
            &kc_m,
            &vc_m,
            &bt_m,
            &cl_m,
            Some(&alibi_m),
            max_len,
            softmax_scale,
            softcapping,
            Some(&sinks_m),
        )?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let kc_c = Tensor::zeros(k_shape, DType::U32, &Device::Cpu)?;
        let vc_c = Tensor::zeros(v_shape, DType::U32, &Device::Cpu)?;
        reshape_and_cache_packed_in_place(&k_c, &v_c, &kc_c, &vc_c, &slot_c)?;
        let out_c = paged_attention_packed_cpu(
            &q_c,
            &kc_c,
            &vc_c,
            &bt_c,
            &cl_c,
            Some(&alibi_c),
            softmax_scale,
            softcapping,
            Some(&sinks_c),
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let cos = cosine_sim(&out_m, &out_c);
        assert!(
            cos >= 0.9999,
            "Ragged batch+ALiBi+softcap+sinks mismatch (is_q3={is_q3}): cos={cos:.6}"
        );
    }

    Ok(())
}
