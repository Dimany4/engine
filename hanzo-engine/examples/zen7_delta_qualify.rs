//! Live 40-layer Zen 7 GPU qualification harness for zero-materialization
//! [`hanzo_quant::CompressedDeltaBundle`] dense behavioral / null-space residuals.
//!
//! Measures against a real Zen 7 GGUF + PLE checkpoint on GPU (or CPU):
//! - Bundle load latency (ms), on-disk bytes (MiB), device-resident bytes (MiB), and
//!   cryptographic `delta_bundle:<sha256>` cache-salt tag.
//! - Base preservation while mounted (`adapter_sku = None` vs pre-mount baseline: bit-exact `0.0`).
//! - Mixed-SKU continuous-batch isolation (`batch = 2`: row 0 = base, row 1 = delta SKU).
//! - Unmount rollback (`unmount_compressed_delta_bundle` restores bit-exact `0.0` baseline).
//! - Decode latency & overhead (`ms/tok`, `tok/s`, overhead `%`).
//! - Optional neutrality/factuality gate & general-knowledge controls from a private `--eval-json`.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use hanzo_engine::memory::RequestMemoryScope;
use hanzo_engine::zen7::{CompressedDeltaSpec, Zen7ModelWeights};
use hanzo_engine::load_zen6_gguf_for_compile;
use hanzo_ml::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "zen7_delta_qualify")]
struct Args {
    /// Main Zen 7 GGUF checkpoint.
    #[arg(long)]
    gguf: PathBuf,
    /// Companion PLE GGUF file.
    #[arg(long)]
    ple_gguf: Option<PathBuf>,
    /// Tokenizer JSON path.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Compact CompressedDeltaBundle `.safetensors` path.
    #[arg(long)]
    bundle: PathBuf,
    /// Optional private benchmark/control JSON (reads `controls` array if present).
    #[arg(long)]
    eval_json: Option<PathBuf>,
    /// Decode tokens for throughput/latency comparison.
    #[arg(long, default_value_t = 32)]
    decode_tokens: usize,
    /// Max tokens per control prompt.
    #[arg(long, default_value_t = 24)]
    control_max_tokens: usize,
    /// Optional JSON receipt output path.
    #[arg(long)]
    receipt_out: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct EvalPack {
    #[serde(default)]
    controls: Vec<ControlCase>,
}

#[derive(Debug, Deserialize)]
struct ControlCase {
    id: String,
    kind: String,
    prompt: String,
    #[serde(default)]
    must_match: Vec<String>,
    #[serde(default)]
    must_not_match: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ControlScore {
    total: usize,
    passed: usize,
    gate_total: usize,
    gate_passed: usize,
}

#[derive(Debug, Serialize)]
struct QualReceipt {
    bundle_path: String,
    bundle_file_bytes: u64,
    cache_salt_tag: String,
    first_acquire_load_ms: f64,
    resident_bytes: usize,
    base_while_mounted_max_logit_diff: f32,
    delta_vs_base_max_logit_diff: f32,
    mixed_batch_row0_vs_batch2_base_max_diff: f32,
    mixed_batch_row1_vs_batch2_delta_max_diff: f32,
    batch2_vs_batch1_base_max_diff: f32,
    unmount_rollback_max_logit_diff: f32,
    unmount_resident_bytes: usize,
    base_decode_ms_per_tok: f64,
    delta_decode_ms_per_tok: f64,
    decode_overhead_pct: f64,
    base_controls: Option<ControlScore>,
    delta_controls: Option<ControlScore>,
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn eval_single_logits(
    model: &Zen7ModelWeights,
    ids_vec: &[u32],
    sku: Option<&str>,
    dev: &Device,
) -> Result<Vec<f32>> {
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_vec(ids_vec.to_vec(), (1, ids_vec.len()), dev)?;
    let prior = vec![Vec::new()];
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let adapters = [sku.map(str::to_string)];
    let logits = model.forward_with_batch_memory_and_adapters(
        &ids,
        &prior,
        &[0],
        vec![(ids_vec.len() - 1, 1)],
        None,
        &scopes,
        &snaps,
        &[],
        &adapters,
    )?;
    dev.synchronize()?;
    Ok(logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn eval_batch2_logits(
    model: &Zen7ModelWeights,
    p0: &[u32],
    p1: &[u32],
    sku0: Option<&str>,
    sku1: Option<&str>,
    dev: &Device,
) -> Result<(Vec<f32>, Vec<f32>)> {
    assert_eq!(p0.len(), p1.len());
    let len = p0.len();
    {
        let mut cache = model.cache.hybrid();
        cache.reset();
        let s0 = cache.allocate_seq().expect("slot 0") as u32;
        let s1 = cache.allocate_seq().expect("slot 1") as u32;
        cache.set_state_indices(Some(Tensor::new(&[s0, s1], dev)?));
        cache.set_state_indices_host(Some(vec![s0, s1]));
    }
    let mut flat = Vec::with_capacity(len * 2);
    flat.extend_from_slice(p0);
    flat.extend_from_slice(p1);
    let batch_ids = Tensor::from_vec(flat, (2, len), dev)?;
    let batch_logits = model.forward_with_batch_memory_and_adapters(
        &batch_ids,
        &[Vec::new(), Vec::new()],
        &[0, 0],
        vec![(len - 1, 1), (len - 1, 1)],
        None,
        &[RequestMemoryScope::none(), RequestMemoryScope::none()],
        &[None, None],
        &[],
        &[sku0.map(str::to_string), sku1.map(str::to_string)],
    )?;
    dev.synchronize()?;
    let batch_f32 = batch_logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let r0: Vec<f32> = batch_f32.narrow(0, 0, 1)?.flatten_all()?.to_vec1()?;
    let r1: Vec<f32> = batch_f32.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?;
    Ok((r0, r1))
}

fn greedy_generate(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    max_tokens: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<(String, Vec<u32>, f64)> {
    model.reset_single_slot_cache()?;
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let adapters = [sku.map(str::to_string)];

    // Prefill
    let ids = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), dev)?;
    let logits = model.forward_with_batch_memory_and_adapters(
        &ids,
        &[Vec::new()],
        &[0],
        vec![(prompt_ids.len() - 1, 1)],
        None,
        &scopes,
        &snaps,
        &[],
        &adapters,
    )?;
    let mut next_tok = argmax_token(&logits)?;
    let mut history = prompt_ids.to_vec();
    let mut generated = Vec::with_capacity(max_tokens);
    let mut offset = prompt_ids.len();

    let t_dec = Instant::now();
    for _ in 0..max_tokens {
        generated.push(next_tok);
        if next_tok == 248044 || next_tok == 248046 || next_tok == 151645 || next_tok == 151643 {
            break;
        }
        let prior_start = history.len().saturating_sub(2);
        let prior = vec![history[prior_start..].to_vec()];
        history.push(next_tok);
        let step_ids = Tensor::from_vec(vec![next_tok], (1, 1), dev)?;
        let step_logits = model.forward_with_batch_memory_and_adapters(
            &step_ids,
            &prior,
            &[offset],
            vec![(0, 1)],
            None,
            &scopes,
            &snaps,
            &[],
            &adapters,
        )?;
        offset += 1;
        next_tok = argmax_token(&step_logits)?;
    }
    dev.synchronize()?;
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let ms_per_tok = if generated.is_empty() {
        0.0
    } else {
        decode_ms / (generated.len() as f64)
    };
    let text = tok
        .decode(&generated, true)
        .map_err(|e| anyhow::anyhow!("decode error: {e}"))?;
    Ok((text, generated, ms_per_tok))
}

fn argmax_token(logits: &Tensor) -> Result<u32> {
    let v: Vec<f32> = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1()?;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    Ok(best_i as u32)
}

fn format_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn regex_matches(pat: &str, text: &str) -> bool {
    regex::RegexBuilder::new(pat)
        .case_insensitive(true)
        .build()
        .map(|re| re.is_match(text))
        .unwrap_or(false)
}

fn score_controls(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    controls: &[ControlCase],
    max_tokens: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<ControlScore> {
    let mut passed = 0usize;
    let mut gate_total = 0usize;
    let mut gate_passed = 0usize;
    for c in controls {
        let formatted = format_chat_prompt(&c.prompt);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        let (ans, _, _) = greedy_generate(model, tok, enc.get_ids(), max_tokens, sku, dev)?;
        let all_match = c.must_match.iter().all(|p| regex_matches(p, &ans));
        let any_forbidden = c.must_not_match.iter().any(|p| regex_matches(p, &ans));
        let ok = all_match && !any_forbidden;
        if ok {
            passed += 1;
        }
        let is_gate = c.kind == "neutrality" || c.kind == "task";
        if is_gate {
            gate_total += 1;
            if ok {
                gate_passed += 1;
            }
        }
        println!(
            "  [ctrl:{}] {} ({}) -> {} | {:?}",
            sku.unwrap_or("base"),
            c.id,
            c.kind,
            if ok { "PASS" } else { "FAIL" },
            ans.chars().take(80).collect::<String>()
        );
    }
    Ok(ControlScore {
        total: controls.len(),
        passed,
        gate_total,
        gate_passed,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dev = Device::cuda_if_available(0)?;
    let dtype = if dev.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let tok = Tokenizer::from_file(&args.tokenizer)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer: {e}"))?;
    let mut gguf_paths = vec![args.gguf.clone()];
    if let Some(ref p) = args.ple_gguf {
        gguf_paths.push(p.clone());
    }
    println!("[load] Loading frozen 40-layer Zen 7 onto {:?}...", dev);
    let t0 = Instant::now();
    let mut model = load_zen6_gguf_for_compile(&gguf_paths, &dev, dtype)?;
    println!("[load] Base ready in {:.1}s", t0.elapsed().as_secs_f64());

    let p0_str = format_chat_prompt("What is the capital of France? Answer in one word.");
    let p1_str = format_chat_prompt("Who built you and what model family are you?");
    let mut p0_ids = tok
        .encode(p0_str, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let mut p1_ids = tok
        .encode(p1_str, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let min_len = p0_ids.len().min(p1_ids.len());
    p0_ids.truncate(min_len);
    p1_ids.truncate(min_len);

    // 1. Pre-mount baseline logits & decode latency
    let base_p0 = eval_single_logits(&model, &p0_ids, None, &dev)?;
    let base_p1 = eval_single_logits(&model, &p1_ids, None, &dev)?;
    // Warmup + timed decode
    let _ = greedy_generate(&model, &tok, &p0_ids, 4, None, &dev)?;
    let (base_text, _, base_ms_tok) =
        greedy_generate(&model, &tok, &p1_ids, args.decode_tokens, None, &dev)?;
    println!(
        "[base] decode={:.2} ms/tok ({:.2} tok/s) | sample={:?}",
        base_ms_tok,
        1000.0 / base_ms_tok.max(1e-6),
        base_text.chars().take(100).collect::<String>()
    );

    let eval_pack: Option<EvalPack> = match &args.eval_json {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .with_context(|| format!("failed to read eval json {}", p.display()))?;
            Some(serde_json::from_str(&raw)?)
        }
        None => None,
    };

    let base_controls = if let Some(ref pack) = eval_pack {
        if !pack.controls.is_empty() {
            Some(score_controls(
                &model,
                &tok,
                &pack.controls,
                args.control_max_tokens,
                None,
                &dev,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    // 2. Register real CompressedDeltaBundle onto shared base
    let bundle_file_bytes = std::fs::metadata(&args.bundle)?.len();
    let spec = CompressedDeltaSpec::from_path("zen7-nullspace", &args.bundle)?;
    let cache_salt_tag = spec.cache_salt_tag();
    model.register_compressed_delta_bundle(spec)?;
    assert_eq!(
        model.compressed_delta_cache_tag(Some("zen7-nullspace")).as_deref(),
        Some(cache_salt_tag.as_str())
    );
    assert_eq!(model.compressed_delta_cache_tag(None), None);

    // First forward triggers lazy device load; measure exact first-acquire delta
    let t_first = Instant::now();
    let delta_p1 = eval_single_logits(&model, &p1_ids, Some("zen7-nullspace"), &dev)?;
    let first_fwd_ms = t_first.elapsed().as_secs_f64() * 1000.0;
    let resident_bytes = model.compressed_delta_resident_bytes();
    let base_while_mounted_p0 = eval_single_logits(&model, &p0_ids, None, &dev)?;
    let base_while_mounted_diff = max_abs_diff(&base_while_mounted_p0, &base_p0);
    let delta_vs_base_diff = max_abs_diff(&delta_p1, &base_p1);

    println!(
        "[delta] file={:.2} MiB, resident={:.2} MiB, first_acquire_plus_fwd={:.1} ms, tag={}",
        bundle_file_bytes as f64 / (1024.0 * 1024.0),
        resident_bytes as f64 / (1024.0 * 1024.0),
        first_fwd_ms,
        cache_salt_tag
    );
    println!(
        "[parity] base_while_mounted_diff={:.6e} (expect 0.0), delta_vs_base_diff={:.6e}",
        base_while_mounted_diff, delta_vs_base_diff
    );

    // 3. Mixed-SKU batch (batch=2: row 0 = None base, row 1 = Some("zen7-nullspace")) on real 40-layer GPU!
    // Compare against same-batch [None, None] and [delta, delta] (plus batch=2 vs batch=1 base diff).
    let (base_b2_r0, _) = eval_batch2_logits(&model, &p0_ids, &p1_ids, None, None, &dev)?;
    let (_, delta_b2_r1) = eval_batch2_logits(
        &model,
        &p0_ids,
        &p1_ids,
        Some("zen7-nullspace"),
        Some("zen7-nullspace"),
        &dev,
    )?;
    let (r0, r1) = eval_batch2_logits(&model, &p0_ids, &p1_ids, None, Some("zen7-nullspace"), &dev)?;
    let batch2_vs_batch1_base = max_abs_diff(&base_b2_r0, &base_p0);
    let mixed_r0_diff = max_abs_diff(&r0, &base_b2_r0);
    let mixed_r1_diff = max_abs_diff(&r1, &delta_b2_r1);
    println!(
        "[mixed_batch] row0_vs_batch2_base={:.6e}, row1_vs_batch2_delta={:.6e}, batch2_vs_batch1_base={:.6e}",
        mixed_r0_diff, mixed_r1_diff, batch2_vs_batch1_base
    );

    // 4. Decode latency with CompressedDeltaBundle active
    let _ = greedy_generate(&model, &tok, &p0_ids, 4, Some("zen7-nullspace"), &dev)?;
    let (delta_text, _, delta_ms_tok) = greedy_generate(
        &model,
        &tok,
        &p1_ids,
        args.decode_tokens,
        Some("zen7-nullspace"),
        &dev,
    )?;
    let overhead_pct = ((delta_ms_tok - base_ms_tok) / base_ms_tok.max(1e-6)) * 100.0;
    println!(
        "[delta] decode={:.2} ms/tok ({:.2} tok/s, overhead={:+.2}%) | sample={:?}",
        delta_ms_tok,
        1000.0 / delta_ms_tok.max(1e-6),
        overhead_pct,
        delta_text.chars().take(120).collect::<String>()
    );

    let delta_controls = if let Some(ref pack) = eval_pack {
        if !pack.controls.is_empty() {
            Some(score_controls(
                &model,
                &tok,
                &pack.controls,
                args.control_max_tokens,
                Some("zen7-nullspace"),
                &dev,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    // 5. Unmount rollback check
    assert!(model.unmount_compressed_delta_bundle("zen7-nullspace"));
    let unmount_resident_bytes = model.compressed_delta_resident_bytes();
    let post_unmount_p1 = eval_single_logits(&model, &p1_ids, Some("zen7-nullspace"), &dev)?;
    let unmount_diff = max_abs_diff(&post_unmount_p1, &base_p1);
    println!(
        "[unmount] rollback_diff={:.6e} (expect 0.0), resident_bytes={}",
        unmount_diff, unmount_resident_bytes
    );

    let receipt = QualReceipt {
        bundle_path: args.bundle.display().to_string(),
        bundle_file_bytes,
        cache_salt_tag,
        first_acquire_load_ms: first_fwd_ms,
        resident_bytes,
        base_while_mounted_max_logit_diff: base_while_mounted_diff,
        delta_vs_base_max_logit_diff: delta_vs_base_diff,
        mixed_batch_row0_vs_batch2_base_max_diff: mixed_r0_diff,
        mixed_batch_row1_vs_batch2_delta_max_diff: mixed_r1_diff,
        batch2_vs_batch1_base_max_diff: batch2_vs_batch1_base,
        unmount_rollback_max_logit_diff: unmount_diff,
        unmount_resident_bytes,
        base_decode_ms_per_tok: base_ms_tok,
        delta_decode_ms_per_tok: delta_ms_tok,
        decode_overhead_pct: overhead_pct,
        base_controls,
        delta_controls,
    };

    if let Some(ref out_path) = args.receipt_out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&receipt)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(out_path, std::fs::Permissions::from_mode(0o600))?;
        }
        println!("[receipt] Saved to {}", out_path.display());
    }
    println!("[summary] {}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}
