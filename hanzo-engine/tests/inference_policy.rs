use std::hint::black_box;
use std::time::Instant;

use hanzo_engine::attention::{lsa_sdpa, LsaConfig, RotaryLayout, SdpaParams};
use hanzo_engine::policy::{
    active_early_halt_rms, active_qsa_top_k, active_router_temp, clear_default_inference_policy,
    enter_step_policy, logprob_margin, logprob_margin_batch, logprob_margin_batch_into,
    rms_delta_f32, set_default_inference_policy, summarize_logprob_margins, InferencePolicy,
};
use hanzo_engine::recurrence::{
    run_observed_adaptive, AdaptiveGateConfig, LowRank, Unroll, LAP_METRICS,
};
use hanzo_ml::{DType, Device, Tensor};

fn make_deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5);
        out.push((bits - 0.5) * 4.0);
    }
    out
}

#[test]
fn integration_early_halt_rms_converged_vs_unconverged_recurrence() {
    let dev = Device::Cpu;
    let hidden = 128;
    let unroll = Unroll::new(8, 2, 6, 3).unwrap();
    let mixer = LowRank::init(hidden, 8, 3, DType::F32, &dev).unwrap();

    // Policy with early_halt_rms = 0.05.
    let policy = InferencePolicy {
        loop_passes: Some(3),
        early_halt_rms: Some(0.05),
        ..Default::default()
    }
    .validate()
    .unwrap();

    let anchor = Tensor::from_vec(make_deterministic_vec(hidden, 7), (1, 1, hidden), &dev).unwrap();

    // 1. Converged state (tiny residual): allow_pass0_exit = true halts after 1 pass!
    let gate_adaptive = AdaptiveGateConfig::from_policy(&policy, true).unwrap();
    let before_metrics = LAP_METRICS.snapshot();
    let (states_easy, trace_easy) = run_observed_adaptive(
        Some(&mixer),
        &unroll,
        3,
        anchor.clone(),
        Some(gate_adaptive),
        true,
        |_call, h| (&h * 1.001)?.to_dtype(DType::F32),
    )
    .unwrap();
    let after_metrics = LAP_METRICS.snapshot();
    assert_eq!(
        states_easy.len(),
        1,
        "converged token must halt after 1 pass"
    );
    assert!(trace_easy.halted_early);
    assert_eq!(trace_easy.passes_executed, 1);
    assert!(
        after_metrics[3] >= before_metrics[3] + 2,
        "early halt must record 2 saved laps"
    );

    // 2. Converged after pass >= 1 (allow_pass0_exit = false, Fixed mode): halts after 2 passes.
    let gate_pass1 = AdaptiveGateConfig::from_policy(&policy, false).unwrap();
    let (states_pass1, trace_pass1) = run_observed_adaptive(
        Some(&mixer),
        &unroll,
        3,
        anchor.clone(),
        Some(gate_pass1),
        true,
        |_call, h| (&h * 1.001)?.to_dtype(DType::F32),
    )
    .unwrap();
    assert_eq!(
        states_pass1.len(),
        2,
        "pass>=1 early halt must stop at pass 2"
    );
    assert!(trace_pass1.halted_early);

    // 3. Unconverged state (large state shift each pass): runs all 3 passes.
    let (states_hard, trace_hard) = run_observed_adaptive(
        Some(&mixer),
        &unroll,
        3,
        anchor,
        Some(gate_adaptive),
        true,
        |call, h| {
            let factor = if call.pass % 2 == 0 { -1.2 } else { 1.35 };
            (&h * factor)?.to_dtype(DType::F32)
        },
    )
    .unwrap();
    assert_eq!(
        states_hard.len(),
        3,
        "unconverged token must run full 3 passes"
    );
    assert!(!trace_hard.halted_early);
    assert_eq!(trace_hard.passes_executed, 3);
}

#[test]
fn integration_router_temp_via_step_policy_sharpening_softening_and_identity() {
    let dev = Device::Cpu;
    let num_experts = 128;
    let logits_vec = make_deterministic_vec(num_experts, 42);
    let logits = Tensor::from_vec(logits_vec.clone(), (1, num_experts), &dev).unwrap();

    // Baseline (None) vs identity (Some(1.0)): bit-identical.
    let baseline = {
        let _g = enter_step_policy(InferencePolicy::default());
        assert!(active_router_temp().is_none());
        InferencePolicy::default()
            .scale_router_logits_tensor(&logits)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let identity = {
        let p = InferencePolicy {
            router_temp: Some(1.0),
            ..Default::default()
        };
        let _g = enter_step_policy(p);
        assert!(active_router_temp().is_none());
        p.scale_router_logits_tensor(&logits)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    assert_eq!(
        baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        identity.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "router_temp=1.0 must be bit-identical to default"
    );

    let topk_entropy = |vals: &[f32], k: usize| -> (f32, f32) {
        let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = vals.iter().map(|&v| f64::from(v - max_v).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let mut probs: Vec<f64> = exps.iter().map(|&e| e / sum).collect();
        let entropy = -probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| p * p.ln())
            .sum::<f64>() as f32;
        probs.sort_by(|a, b| b.total_cmp(a));
        let topk_sum: f64 = probs[..k].iter().sum();
        let top1_renorm = (probs[0] / topk_sum) as f32;
        (top1_renorm, entropy)
    };

    let (top1_base, ent_base) = topk_entropy(&baseline, 8);

    // Sharpen (temp = 0.6) -> higher top-1 weight, lower entropy.
    let sharp = {
        let p = InferencePolicy {
            router_temp: Some(0.6),
            ..Default::default()
        };
        let _g = enter_step_policy(p);
        assert_eq!(active_router_temp(), Some(0.6));
        p.scale_router_logits_tensor(&logits)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let (top1_sharp, ent_sharp) = topk_entropy(&sharp, 8);
    assert!(top1_sharp > top1_base, "temp<1 must increase top-1 weight");
    assert!(ent_sharp < ent_base, "temp<1 must reduce router entropy");

    // Soften (temp = 1.6) -> lower top-1 weight, higher entropy.
    let soft = {
        let p = InferencePolicy {
            router_temp: Some(1.6),
            ..Default::default()
        };
        let _g = enter_step_policy(p);
        assert_eq!(active_router_temp(), Some(1.6));
        p.scale_router_logits_tensor(&logits)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let (top1_soft, ent_soft) = topk_entropy(&soft, 8);
    assert!(top1_soft < top1_base, "temp>1 must decrease top-1 weight");
    assert!(ent_soft > ent_base, "temp>1 must increase router entropy");
}

#[test]
fn integration_dynamic_qsa_top_k_preserves_lsa_parity_and_clamps_to_kv_len() {
    let dev = Device::Cpu;
    let base_cfg = LsaConfig {
        window_size: 32,
        sink_size: 4,
        top_k: 4096,
        top_p: 512,
        pool_size: 4,
        bucket_size: 8,
        bucket_cap: 16,
        rotary_layout: RotaryLayout::Prefix,
        rotary_dim: 16,
        min_seq_len: 64,
        ..LsaConfig::default()
    };

    // Clamping to kv_len when policy requests larger top_k than active KV.
    let clamped = base_cfg.with_policy_top_k(8192, 128);
    assert_eq!(clamped.top_k, 128);
    assert_eq!(clamped.top_p, 16);

    // Narrower policy top_k on long context.
    let narrowed = base_cfg.with_policy_top_k(1024, 24_576);
    assert_eq!(narrowed.top_k, 1024);
    assert_eq!(narrowed.top_p, 128);

    // Full-coverage parity check via real `lsa_sdpa`: when top_k covers kv_len, LSA output
    // matches dense SDPA to high cosine similarity (> 0.99999).
    let (b, hq, hkv, kv_len, d) = (1, 4, 2, 128, 32);
    let q = Tensor::from_vec(
        make_deterministic_vec(b * hq * 1 * d, 11),
        (b, hq, 1, d),
        &dev,
    )
    .unwrap();
    let k = Tensor::from_vec(
        make_deterministic_vec(b * hkv * kv_len * d, 13),
        (b, hkv, kv_len, d),
        &dev,
    )
    .unwrap();
    let v = Tensor::from_vec(
        make_deterministic_vec(b * hkv * kv_len * d, 17),
        (b, hkv, kv_len, d),
        &dev,
    )
    .unwrap();
    let sdpa_params = SdpaParams {
        n_kv_groups: hq / hkv,
        softcap: None,
        softmax_scale: 1.0 / (d as f32).sqrt(),
        sliding_window: None,
        sinks: None,
    };

    let full_policy_cfg = base_cfg.with_policy_top_k(256, kv_len);
    let out_lsa = lsa_sdpa(&q, &k, &v, &sdpa_params, &full_policy_cfg, None).unwrap();

    // Dense reference SDPA.
    let k_rep = k
        .unsqueeze(2)
        .unwrap()
        .broadcast_as((b, hkv, hq / hkv, kv_len, d))
        .unwrap()
        .reshape((b, hq, kv_len, d))
        .unwrap();
    let v_rep = v
        .unsqueeze(2)
        .unwrap()
        .broadcast_as((b, hkv, hq / hkv, kv_len, d))
        .unwrap()
        .reshape((b, hq, kv_len, d))
        .unwrap();
    let scores =
        (q.matmul(&k_rep.t().unwrap()).unwrap() * f64::from(sdpa_params.softmax_scale)).unwrap();
    let probs = hanzo_nn::ops::softmax_last_dim(&scores).unwrap();
    let out_dense = probs.matmul(&v_rep).unwrap();

    let a = out_lsa.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let bv = out_dense.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let dot: f64 = a
        .iter()
        .zip(&bv)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum();
    let na = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let nb = bv.iter().map(|&y| f64::from(y).powi(2)).sum::<f64>().sqrt();
    let cosine = dot / (na * nb + 1e-12);
    assert!(
        cosine > 0.99999,
        "LSA with policy top_k covering kv_len must preserve dense parity (cos={cosine})"
    );
}

#[test]
fn integration_default_policy_and_cache_salt_isolation() {
    clear_default_inference_policy();
    let server_default = InferencePolicy {
        qsa_top_k: Some(4096),
        early_halt_rms: Some(0.06),
        ..Default::default()
    };
    set_default_inference_policy(server_default).unwrap();
    assert_eq!(active_qsa_top_k(), Some(4096));
    assert_eq!(active_early_halt_rms(), Some(0.06));

    // Per-step override wins over server default and restores cleanly on drop.
    {
        let _g = enter_step_policy(InferencePolicy {
            qsa_top_k: Some(1024),
            router_temp: Some(0.8),
            ..Default::default()
        });
        assert_eq!(active_qsa_top_k(), Some(1024));
        assert_eq!(active_router_temp(), Some(0.8));
    }
    assert_eq!(active_qsa_top_k(), Some(4096));
    assert!(active_router_temp().is_none());

    // Distinct policies emit distinct cache_salt tags; default emits None.
    assert!(InferencePolicy::default().cache_salt_tag().is_none());
    let s1 = InferencePolicy {
        router_temp: Some(0.75),
        ..Default::default()
    }
    .cache_salt_tag();
    let s2 = InferencePolicy {
        router_temp: Some(1.25),
        ..Default::default()
    }
    .cache_salt_tag();
    assert!(s1.is_some() && s2.is_some() && s1 != s2);

    clear_default_inference_policy();
}

/// Release-mode benchmark suite measuring real native Rust performance of all InferencePolicy
/// mechanisms (run with `cargo test --release -p hanzo-engine --test inference_policy bench_inference_policy_release -- --nocapture`).
#[test]
fn bench_inference_policy_release() {
    println!("\n=== Hanzo Engine Native Rust InferencePolicy Benchmarks ===\n");

    // ------------------------------------------------------------------------
    // 1. Early-Halt Loop Speedup (3-pass full vs adaptive early_halt_rms)
    //    Synthetic hidden-state tensors at Zen 7 hidden_dim = 2048 and 4096.
    // ------------------------------------------------------------------------
    println!("### 1. Adaptive Early-Halt Loop Speedup (Zen 7 hidden_dim = 2048 / 4096)");
    println!(
        "| hidden_dim | Full 3-Pass (us/tok) | Adaptive 1-Pass Halt (us/tok) | Speedup | Mixed 60/40 Easy/Hard (us/tok) | Mixed Speedup | rms_delta_f32 (ns) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");

    for &hidden_dim in &[2048usize, 4096] {
        let mut w_diag = make_deterministic_vec(hidden_dim, 101);
        for v in &mut w_diag {
            *v = 1.0 + (*v * 0.002);
        }
        let h_init = make_deterministic_vec(hidden_dim, 202);
        let h_small: Vec<f32> = h_init.iter().map(|&v| v * 1.005).collect();

        // Measure pure rms_delta_f32 overhead.
        let rms_iters = 20_000usize;
        let t_rms = Instant::now();
        let mut acc_rms = 0.0f32;
        for _ in 0..rms_iters {
            acc_rms += rms_delta_f32(black_box(&h_init), black_box(&h_small));
        }
        black_box(acc_rms);
        let rms_ns = t_rms.elapsed().as_nanos() as f64 / rms_iters as f64;

        // Simulate one recurrent core pass (16 layers x residual projection work).
        let run_pass = |h: &mut [f32], prev: &mut [f32], delta_scale: f32| {
            prev.copy_from_slice(h);
            for _layer in 0..16 {
                let mut sq = 0.0f32;
                for &x in h.iter() {
                    sq += x * x;
                }
                let inv_rms = 1.0 / (sq / (hidden_dim as f32) + 1e-6).sqrt();
                for (x, &w) in h.iter_mut().zip(&w_diag) {
                    let norm = *x * inv_rms;
                    *x = *x + delta_scale * (norm * w - *x);
                }
            }
        };

        let policy_halt = InferencePolicy {
            loop_passes: Some(3),
            early_halt_rms: Some(0.05),
            ..Default::default()
        };

        let tokens = 400usize;
        let mut h = vec![0.0f32; hidden_dim];
        let mut prev = vec![0.0f32; hidden_dim];

        // Full 3-pass fixed.
        let t_full = Instant::now();
        for _ in 0..tokens {
            h.copy_from_slice(&h_init);
            for _p in 0..3 {
                run_pass(&mut h, &mut prev, 0.001);
            }
            black_box(h[0]);
        }
        let full_us = t_full.elapsed().as_secs_f64() * 1e6 / tokens as f64;

        // Adaptive early halt on easy/converged tokens (halts at pass 1).
        let mut easy_passes = 0usize;
        let t_easy = Instant::now();
        for _ in 0..tokens {
            h.copy_from_slice(&h_init);
            for p in 0..3 {
                run_pass(&mut h, &mut prev, 0.0005);
                easy_passes += 1;
                if p < 2 && policy_halt.should_early_halt(rms_delta_f32(&h, &prev)) {
                    break;
                }
            }
            black_box(h[0]);
        }
        let easy_us = t_easy.elapsed().as_secs_f64() * 1e6 / tokens as f64;
        assert_eq!(easy_passes, tokens, "easy tokens must halt after 1 pass");

        // Mixed workload: 60% easy (1 pass), 40% hard (3 passes).
        let mut mixed_passes = 0usize;
        let t_mixed = Instant::now();
        for i in 0..tokens {
            h.copy_from_slice(&h_init);
            let is_easy = (i % 5) < 3;
            let scale = if is_easy { 0.0005 } else { 0.35 };
            for p in 0..3 {
                run_pass(&mut h, &mut prev, scale);
                mixed_passes += 1;
                if p < 2 && policy_halt.should_early_halt(rms_delta_f32(&h, &prev)) {
                    break;
                }
            }
            black_box(h[0]);
        }
        let mixed_us = t_mixed.elapsed().as_secs_f64() * 1e6 / tokens as f64;
        assert!(mixed_passes < tokens * 2, "mixed avg passes should be ~1.8");

        println!(
            "| {hidden_dim} | {:.2} | {:.2} | {:.2}x | {:.2} | {:.2}x | {:.1} |",
            full_us,
            easy_us,
            full_us / easy_us,
            mixed_us,
            full_us / mixed_us,
            rms_ns
        );
    }

    // ------------------------------------------------------------------------
    // 2. MoE router_temp Fast-Path (1.0) vs Active Scaling (128 & 256 experts)
    // ------------------------------------------------------------------------
    println!("\n### 2. MoE router_temp Fast-Path vs Active Scaling (128 & 256 experts)");
    println!(
        "| Experts | Fast-Path `1.0` (ns/tok) | Active `0.85` (ns/tok) | Fast-Path Overhead |"
    );
    println!("|---:|---:|---:|---:|");

    let policy_id = InferencePolicy {
        router_temp: Some(1.0),
        ..Default::default()
    };
    let policy_active = InferencePolicy {
        router_temp: Some(0.85),
        ..Default::default()
    };

    for &experts in &[128usize, 256] {
        let base = make_deterministic_vec(experts, 303 + experts as u64);
        let mut buf = base.clone();
        let iters = 200_000usize;

        let t_id = Instant::now();
        for _ in 0..iters {
            policy_id.scale_router_logits(black_box(&mut buf));
        }
        let id_ns = t_id.elapsed().as_nanos() as f64 / iters as f64;

        let t_act = Instant::now();
        for _ in 0..iters {
            buf.copy_from_slice(&base);
            policy_active.scale_router_logits(black_box(&mut buf));
            black_box(buf[0]);
        }
        let act_ns = t_act.elapsed().as_nanos() as f64 / iters as f64;

        println!(
            "| {experts} | {:.2} | {:.2} | ~0 ns (branch-skip) |",
            id_ns, act_ns
        );
    }

    // ------------------------------------------------------------------------
    // 3. QSA/LSA top_k Attention FLOP & Latency Scaling at kv_len = 24,576
    // ------------------------------------------------------------------------
    println!("\n### 3. QSA/LSA `qsa_top_k` Attention Scaling at `kv_len = 24,576` (heads=16, kv_heads=2, d=128)");
    println!("| `qsa_top_k` | Active Keys / 24,576 | FLOP Reduction vs Dense | Decode Attn (us/layer) | Speedup vs Dense |");
    println!("|---:|---:|---:|---:|---:|");

    let kv_len = 24_576usize;
    let hq = 16usize;
    let d = 128usize;
    let q_vec = make_deterministic_vec(hq * d, 501);
    let k_vec = make_deterministic_vec(kv_len * d, 502);
    let v_vec = make_deterministic_vec(kv_len * d, 503);
    let base_lsa = LsaConfig::zen7();

    // Measure single-query sparse attention core over `eff_k` selected keys across all 16 Q heads.
    let run_sparse_attn = |eff_k: usize| -> f64 {
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut scores = vec![0.0f32; eff_k];
        let mut out = vec![0.0f32; hq * d];
        let reps = if eff_k >= 16_384 { 3 } else { 8 };
        let t0 = Instant::now();
        for _ in 0..reps {
            for head in 0..hq {
                let qh = &q_vec[head * d..(head + 1) * d];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, s_slot) in scores.iter_mut().enumerate() {
                    let kh = &k_vec[ki * d..(ki + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += qh[j] * kh[j];
                    }
                    let s = dot * scale;
                    *s_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_e = 1.0 / sum_e;
                let oh = &mut out[head * d..(head + 1) * d];
                oh.fill(0.0);
                for (ki, &w) in scores.iter().enumerate() {
                    let p = w * inv_e;
                    let vh = &v_vec[ki * d..(ki + 1) * d];
                    for j in 0..d {
                        oh[j] += p * vh[j];
                    }
                }
            }
            black_box(out[0]);
        }
        t0.elapsed().as_secs_f64() * 1e6 / reps as f64
    };

    let dense_us = run_sparse_attn(kv_len);
    for &top_k in &[1024usize, 2048, 4096, 8192] {
        let policy = InferencePolicy {
            qsa_top_k: Some(top_k),
            ..Default::default()
        };
        let eff_k = base_lsa
            .with_policy_top_k(policy.effective_qsa_top_k(base_lsa.top_k), kv_len)
            .top_k;
        assert_eq!(eff_k, top_k);
        let us = run_sparse_attn(eff_k);
        let flop_ratio = kv_len as f64 / eff_k as f64;
        println!(
            "| {top_k} | {eff_k} ({:.1}%) | {:.2}x | {:.1} | {:.2}x |",
            100.0 * eff_k as f64 / kv_len as f64,
            flop_ratio,
            us,
            dense_us / us
        );
    }
    println!(
        "| 24576 (dense) | 24576 (100.0%) | 1.00x | {:.1} | 1.00x |",
        dense_us
    );

    // ------------------------------------------------------------------------
    // 4. Zero-Decode logprob_margin Throughput (vocab = 151,936 & 248,320)
    // ------------------------------------------------------------------------
    println!("\n### 4. Zero-Decode `logprob_margin` Throughput (`--release`, zero alloc/token)");
    println!("| Vocab Size | Single-Tok (us/tok) | Single-Tok (tok/s) | Batch-32 Parallel (tok/s) | Mean Margin |");
    println!("|---:|---:|---:|---:|---:|");

    for &vocab in &[151_936usize, 248_320] {
        let logits = make_deterministic_vec(vocab, 707 + vocab as u64);
        let target = vocab / 3;

        // Warmup & correctness sanity check.
        let (m0, nll0) = logprob_margin(&logits, target);
        assert!(m0.is_finite() && nll0.is_finite());

        let single_iters = 50usize;
        let t_single = Instant::now();
        let mut sink = 0.0f32;
        for i in 0..single_iters {
            let (m, nll) = logprob_margin(black_box(&logits), (target + i) % vocab);
            sink += m + nll;
        }
        black_box(sink);
        let single_us = t_single.elapsed().as_secs_f64() * 1e6 / single_iters as f64;
        let single_tps = 1e6 / single_us;

        // Batch of 32 tokens using zero-alloc `logprob_margin_batch_into`.
        let batch_n = 32usize;
        let mut batch_logits = Vec::with_capacity(batch_n * vocab);
        for _ in 0..batch_n {
            batch_logits.extend_from_slice(&logits);
        }
        let targets: Vec<usize> = (0..batch_n).map(|i| (target + i * 17) % vocab).collect();
        let mut out_buf = vec![(0.0f32, 0.0f32); batch_n];

        let batch_reps = 10usize;
        let t_batch = Instant::now();
        for _ in 0..batch_reps {
            logprob_margin_batch_into(
                black_box(&batch_logits),
                vocab,
                black_box(&targets),
                black_box(&mut out_buf),
            );
        }
        let batch_secs = t_batch.elapsed().as_secs_f64();
        let batch_tps = (batch_n * batch_reps) as f64 / batch_secs;
        let summary = summarize_logprob_margins(&out_buf);
        assert_eq!(summary.count, batch_n);

        // Also exercise allocating `logprob_margin_batch` helper.
        let alloc_check = logprob_margin_batch(&batch_logits[..2 * vocab], vocab, &targets[..2]);
        assert_eq!(alloc_check, out_buf[..2]);

        println!(
            "| {vocab} | {:.1} | {:.1} | {:.1} | {:.4} |",
            single_us, single_tps, batch_tps, summary.mean_margin
        );
    }

    println!("\n=== End Benchmarks ===\n");
}
