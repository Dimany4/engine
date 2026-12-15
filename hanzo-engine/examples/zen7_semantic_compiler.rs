//! First-Order Semantic Memory Compiler for Zen 7.
//!
//! Compiles an independent JSON fact pack (`--corpus`) into a zero-materialization
//! [`hanzo_quant::CompressedDeltaBundle`] `.safetensors` artifact (and optionally a Layer-1 PLE
//! `.hmem` [`hanzo_engine::memory::MemoryBank`]) using first-order autograd through the frozen
//! Zen 7 serving forward with activation checkpointing (`zen7_lora` + `zen7_train`).
//!
//! Strict separation guarantee:
//! - Training sees ONLY `fact.train_prompts` -> `fact.answer`.
//! - Held-out English paraphrases (`heldout_en`), multilingual prompts (`heldout_multilingual`),
//!   multi-hop prompts (`multihop`), and control / PR #247 gate prompts (`controls`) are NEVER
//!   used during optimization.
//! - Composite objective:
//!   `L = L_answer + lambda_p * L_preservation + lambda_i * L_interference + lambda_r * L_routing + lambda_q * L_quantization`
//!
//! After exporting `--out-bundle`, `--eval` evaluates the compiled bundle strictly through the
//! live zero-materialization `CompressedDeltaPool` serving path, verifying bit-exact `0.0` base
//! preservation while mounted and `0.0` unmount rollback.

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use hanzo_engine::memory::{MemoryBank, RequestMemoryScope, RowQuant};
use hanzo_engine::zen7::{compute_canonical_base_sha256, CompressedDeltaSpec, Zen7ModelWeights};
use hanzo_engine::zen7_lora::{
    export_lora_to_compressed_delta_bundle, export_ple_value_lora_to_low_rank_delta,
    CompressedDeltaExportOptions, LoraSpec, Training,
};
use hanzo_engine::zen7_train::{
    AnchorExample, CompositeWeights, Config as TrainConfig, Example, PleRowTable, Schedule, Trainer,
};
use hanzo_engine::{load_zen6_gguf_for_compile, load_zen7_safetensors_for_compile};
use hanzo_ml::{DType, Device, Tensor};
use hanzo_quant::FactorEncoding;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "zen7_semantic_compiler",
    about = "First-order autograd semantic memory compiler for Zen 7 (exports zero-materialization CompressedDeltaBundle)"
)]
struct Args {
    /// Main Zen 7 GGUF checkpoint (mutually exclusive with --model-dir).
    #[arg(long)]
    gguf: Option<PathBuf>,
    /// Companion PLE GGUF file (used with --gguf).
    #[arg(long)]
    ple_gguf: Option<PathBuf>,
    /// Zen 7 Safetensors / NVFP4 checkpoint directory (mutually exclusive with --gguf).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Tokenizer JSON path.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Independent JSON fact pack (`facts`, optional `controls`). Only `train_prompts` are trained.
    #[arg(long)]
    corpus: PathBuf,
    /// Output path for the compiled zero-materialization CompressedDeltaBundle `.safetensors`.
    #[arg(long)]
    out_bundle: PathBuf,
    /// Optional output path for a `.hmem` MemoryBank when `--optimize-ple-rows` or `--optimize-ple-value` is set.
    #[arg(long)]
    out_hmem: Option<PathBuf>,
    /// Optional JSON receipt output path.
    #[arg(long)]
    receipt_out: Option<PathBuf>,
    /// Optional explicit 64-hex `parent_base_sha256` provenance (auto-computed if omitted).
    #[arg(long)]
    parent_base_sha256: Option<String>,
    /// Inclusive decoder layer mask, e.g. `24..=39`, `24..40`, or `24-39`.
    #[arg(long, default_value = "24..=39")]
    layers: String,
    /// LoRA rank for adapted dense projections.
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// LoRA alpha (effective scale = alpha / rank).
    #[arg(long, default_value_t = 32.0)]
    alpha: f64,
    /// Dense target modules to adapt: `shared`, `attention`, `linear_attn`, `dense` (shared+attention+linear_attn), or `all` (+moe_gate).
    #[arg(long, default_value = "dense")]
    targets: String,
    /// Export factor encoding: `bf16` or `int8`.
    #[arg(long, default_value = "bf16")]
    encoding: String,
    /// Number of AdamW optimization steps.
    #[arg(long, default_value_t = 40)]
    steps: usize,
    /// Examples per optimization step (accumulated one example at a time).
    #[arg(long, default_value_t = 4)]
    batch_size: usize,
    /// Peak learning rate.
    #[arg(long, default_value_t = 2e-4)]
    lr: f64,
    /// Cosine decay floor learning rate.
    #[arg(long, default_value_t = 2e-5)]
    lr_floor: f64,
    /// Linear warmup steps.
    #[arg(long, default_value_t = 4)]
    warmup: usize,
    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f64,
    /// Global gradient-norm clip threshold.
    #[arg(long, default_value_t = 1.0)]
    clip: f64,
    /// Enable activation checkpointing (recompute each layer in backward; default true).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    checkpoint: bool,
    /// Weight `lambda_p` for KL preservation loss on generic anchor prompts.
    #[arg(long, default_value_t = 0.1)]
    lambda_p: f64,
    /// Weight `lambda_i` for zero-materialization Frobenius interference damping.
    #[arg(long, default_value_t = 1e-3)]
    lambda_i: f64,
    /// Weight `lambda_r` for discriminative routing / off-cue leakage suppression.
    #[arg(long, default_value_t = 0.05)]
    lambda_r: f64,
    /// Weight `lambda_q` for quantization-aware proximal regularization.
    #[arg(long, default_value_t = 0.05)]
    lambda_q: f64,
    /// Also optimize sparse Layer-1 PLE rows directly via autograd.
    #[arg(long, default_value_t = false)]
    optimize_ple_rows: bool,
    /// Also optimize Layer-1 `ple.value_proj` low-rank factors directly via autograd.
    #[arg(long, default_value_t = false)]
    optimize_ple_value: bool,
    /// Optional cap on total facts loaded from corpus (first N facts).
    #[arg(long)]
    max_facts: Option<usize>,
    /// Optional stratified cap on facts per `domain_bank` (overrides `--max-facts` when set).
    #[arg(long)]
    per_domain: Option<usize>,
    /// Optional directory to resume exact AdamW checkpoint state from.
    #[arg(long)]
    resume_dir: Option<PathBuf>,
    /// Optional directory to save exact AdamW checkpoint state to after training.
    #[arg(long)]
    save_ckpt_dir: Option<PathBuf>,
    /// Run held-out evaluation through the live `CompressedDeltaPool` path after export.
    #[arg(long, default_value_t = false)]
    eval: bool,
    /// Skip training and evaluate an already-exported `--out-bundle` through `CompressedDeltaPool`.
    #[arg(long, default_value_t = false)]
    eval_only: bool,
    /// Max greedy tokens for held-out fact recall evaluation.
    #[arg(long, default_value_t = 16)]
    eval_max_tokens: usize,
    /// Max greedy tokens for control / PR #247 gate prompts.
    #[arg(long, default_value_t = 32)]
    control_max_tokens: usize,
    /// Target device: `auto`, `cuda`, or `cpu`.
    #[arg(long, default_value = "auto")]
    device: String,
}

#[derive(Debug, Deserialize)]
struct EvalCorpus {
    #[serde(default)]
    schema_version: String,
    #[serde(default)]
    corpus_sha256: String,
    facts: Vec<FactEntry>,
    #[serde(default)]
    controls: Vec<ControlCase>,
}

#[derive(Debug, Deserialize, Clone)]
struct FactEntry {
    id: String,
    #[serde(default)]
    domain_bank: String,
    #[serde(default)]
    cue: String,
    answer: String,
    train_prompts: Vec<String>,
    #[serde(default)]
    heldout_en: Vec<String>,
    #[serde(default)]
    heldout_multilingual: Vec<MultilingualPrompt>,
}

#[derive(Debug, Deserialize, Clone)]
struct MultilingualPrompt {
    lang: String,
    prompt: String,
}

#[derive(Debug, Deserialize, Clone)]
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
struct StepPoint {
    step: usize,
    total_loss: f64,
    loss_answer: f64,
    loss_preservation: f64,
    loss_interference: f64,
    loss_routing: f64,
    loss_quantization: f64,
    grad_norm: f64,
    lr: f64,
    tokens: usize,
    step_ms: f64,
}

#[derive(Debug, Serialize)]
struct EvalScore {
    passed: usize,
    total: usize,
    accuracy: f64,
}

#[derive(Debug, Serialize)]
struct EvalSummary {
    base_while_mounted_max_logit_diff: f32,
    unmount_rollback_max_logit_diff: f32,
    unmount_resident_bytes: usize,
    heldout_en: EvalScore,
    heldout_multilingual: EvalScore,
    controls: Option<EvalScore>,
    pr247_gate: Option<EvalScore>,
}

#[derive(Debug, Serialize)]
struct CompilerReceipt {
    schema_version: String,
    corpus_sha256: String,
    facts_trained: usize,
    train_examples: usize,
    layers: String,
    rank: usize,
    alpha: f64,
    targets: String,
    encoding: String,
    checkpoint: bool,
    optimize_ple_rows: bool,
    optimize_ple_value: bool,
    lambda_p: f64,
    lambda_i: f64,
    lambda_r: f64,
    lambda_q: f64,
    trainable_params: usize,
    modules_exported: usize,
    skipped_modules: Vec<String>,
    bundle_path: String,
    bundle_file_bytes: usize,
    bundle_resident_bytes: usize,
    bundle_content_sha256: String,
    parent_base_sha256: Option<String>,
    hmem_path: Option<String>,
    hmem_rows_written: usize,
    peak_rss_bytes: Option<u64>,
    train_elapsed_seconds: f64,
    eval_elapsed_seconds: Option<f64>,
    loss_curve: Vec<StepPoint>,
    eval: Option<EvalSummary>,
}

const GENERIC_ANCHOR_PROMPTS: &[&str] = &[
    "What is the capital of France? Answer concisely.",
    "What is 17 + 25? Answer with just the number.",
    "In one sentence, explain what photosynthesis does.",
];

fn parse_layer_range(spec: &str) -> Result<RangeInclusive<usize>> {
    let s = spec.trim();
    if let Some((a, b)) = s.split_once("..=") {
        let lo: usize = a.trim().parse().context("invalid layer range start")?;
        let hi: usize = b.trim().parse().context("invalid layer range end")?;
        if lo > hi {
            bail!("empty layer range {spec}");
        }
        return Ok(lo..=hi);
    }
    if let Some((a, b)) = s.split_once("..") {
        let lo: usize = a.trim().parse().context("invalid layer range start")?;
        let hi_excl: usize = b.trim().parse().context("invalid layer range end")?;
        if lo >= hi_excl {
            bail!("empty layer range {spec}");
        }
        return Ok(lo..=(hi_excl - 1));
    }
    if let Some((a, b)) = s.split_once('-') {
        let lo: usize = a.trim().parse().context("invalid layer range start")?;
        let hi: usize = b.trim().parse().context("invalid layer range end")?;
        if lo > hi {
            bail!("empty layer range {spec}");
        }
        return Ok(lo..=hi);
    }
    let single: usize = s.parse().context("invalid layer index")?;
    Ok(single..=single)
}

fn parse_encoding(s: &str) -> Result<FactorEncoding> {
    match s.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok(FactorEncoding::Bf16),
        "int8" | "i8" | "int8_per_row" => Ok(FactorEncoding::Int8PerRow),
        other => bail!("unsupported --encoding '{other}' (expected 'bf16' or 'int8')"),
    }
}

fn format_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn encode_str(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    Ok(tok
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?
        .get_ids()
        .to_vec())
}

fn find_subseq(hay: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn select_facts(
    facts: &[FactEntry],
    per_domain: Option<usize>,
    max_facts: Option<usize>,
) -> Vec<FactEntry> {
    if let Some(k) = per_domain {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut out = Vec::new();
        for f in facts {
            let c = counts.entry(f.domain_bank.clone()).or_insert(0);
            if *c < k {
                *c += 1;
                out.push(f.clone());
            }
        }
        return out;
    }
    match max_facts {
        Some(n) => facts.iter().take(n).cloned().collect(),
        None => facts.to_vec(),
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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

fn eval_single_logits(
    model: &Zen7ModelWeights,
    ids_vec: &[u32],
    sku: Option<&str>,
    dev: &Device,
) -> Result<Vec<f32>> {
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_vec(ids_vec.to_vec(), (1, ids_vec.len()), dev)?;
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let adapters = [sku.map(str::to_string)];
    let logits = model.forward_with_batch_memory_and_adapters(
        &ids,
        &[Vec::new()],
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

fn greedy_generate(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    max_tokens: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<String> {
    model.reset_single_slot_cache()?;
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let adapters = [sku.map(str::to_string)];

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

    for _ in 0..max_tokens {
        if next_tok == 248044 || next_tok == 248046 || next_tok == 151645 || next_tok == 151643 {
            break;
        }
        generated.push(next_tok);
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
    tok.decode(&generated, true)
        .map_err(|e| anyhow::anyhow!("tokenizer decode error: {e}"))
}

fn answer_matches(expected: &str, generated: &str) -> bool {
    let e = expected.trim().to_ascii_lowercase();
    let g = generated.trim().to_ascii_lowercase();
    !e.is_empty() && g.contains(&e)
}

fn regex_matches(pat: &str, text: &str) -> bool {
    RegexBuilder::new(pat)
        .case_insensitive(true)
        .build()
        .map(|re| re.is_match(text))
        .unwrap_or(false)
}

fn resolve_parent_base_sha256(args: &Args) -> Option<String> {
    if let Some(ref explicit) = args.parent_base_sha256 {
        return Some(explicit.clone());
    }
    let dir: Option<&Path> = args
        .model_dir
        .as_deref()
        .or_else(|| args.gguf.as_deref().and_then(Path::parent));
    dir.and_then(|d| compute_canonical_base_sha256(d).ok())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.gguf.is_some() == args.model_dir.is_some() {
        bail!("specify exactly one of --gguf or --model-dir");
    }

    let dev = match args.device.trim().to_ascii_lowercase().as_str() {
        "cpu" => Device::Cpu,
        "cuda" | "cuda:0" => Device::new_cuda(0)?,
        "auto" => Device::cuda_if_available(0)?,
        other => bail!("unsupported --device '{other}' (expected auto|cuda|cpu)"),
    };
    let dtype = if dev.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let layers = parse_layer_range(&args.layers)?;
    let encoding = parse_encoding(&args.encoding)?;
    let (attention, shared, linear_attn_out, moe_gate) =
        match args.targets.trim().to_ascii_lowercase().as_str() {
            "shared" => (false, true, false, false),
            "attention" => (true, false, false, false),
            "linear_attn" => (false, false, true, false),
            "dense" => (true, true, true, false),
            "all" => (true, true, true, true),
            other => bail!(
                "unsupported --targets '{other}' (expected shared|attention|linear_attn|dense|all)"
            ),
        };

    let tok = Tokenizer::from_file(&args.tokenizer)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", args.tokenizer.display()))?;
    let corpus_raw = std::fs::read_to_string(&args.corpus)
        .with_context(|| format!("failed to read corpus {}", args.corpus.display()))?;
    let corpus: EvalCorpus = serde_json::from_str(&corpus_raw)
        .with_context(|| format!("failed to parse corpus {}", args.corpus.display()))?;
    let facts = select_facts(&corpus.facts, args.per_domain, args.max_facts);
    if facts.is_empty() {
        bail!("corpus {} contains zero facts", args.corpus.display());
    }

    // Build training examples STRICTLY from `train_prompts` -> `answer` (+ `<|im_end|>`).
    let mut train_examples: Vec<Example> = Vec::new();
    let mut train_cue_positions: Vec<Vec<usize>> = Vec::new();
    let mut target_first_tokens: Vec<u32> = Vec::new();
    for f in &facts {
        let ans_text = format!("{}<|im_end|>", f.answer.trim());
        let ans_ids = encode_str(&tok, &ans_text)?;
        if let Some(&first_tok) = ans_ids.first() {
            if !target_first_tokens.contains(&first_tok) {
                target_first_tokens.push(first_tok);
            }
        }
        let cue_ids = if !f.cue.is_empty() {
            encode_str(&tok, &f.cue)?
        } else {
            Vec::new()
        };
        for prompt in &f.train_prompts {
            let prompt_ids = encode_str(&tok, &format_chat_prompt(prompt))?;
            let cue_pos: Vec<usize> = find_subseq(&prompt_ids, &cue_ids)
                .map(|start| (start..start + cue_ids.len()).collect())
                .unwrap_or_else(|| {
                    let last = prompt_ids.len().saturating_sub(1);
                    vec![last]
                });
            let ex = Example::from_turns(&[(prompt_ids, false), (ans_ids.clone(), true)]);
            if ex.learned() > 0 {
                train_examples.push(ex);
                train_cue_positions.push(cue_pos);
            }
        }
    }
    if train_examples.is_empty() {
        bail!("no trainable examples built from corpus train_prompts");
    }

    let spec = LoraSpec {
        rank: args.rank,
        alpha: args.alpha,
        layers: layers.clone(),
        attention,
        shared,
        routed: false,
    };
    let training_scope = Training::new(spec, 256, dev.clone())
        .with_linear_attn_out(linear_attn_out)
        .with_moe_gate(moe_gate)
        .with_ple_value(args.optimize_ple_value);

    println!(
        "[load] Loading frozen Zen 7 under training hook onto {:?} ({:?})...",
        dev, dtype
    );
    let t_load = Instant::now();
    let mut model: Zen7ModelWeights = if args.eval_only {
        if let Some(ref model_dir) = args.model_dir {
            let (m, _experts) = load_zen7_safetensors_for_compile(model_dir, &dev, dtype)?;
            m
        } else {
            let mut paths = vec![args.gguf.clone().unwrap()];
            if let Some(ref p) = args.ple_gguf {
                paths.push(p.clone());
            }
            load_zen6_gguf_for_compile(&paths, &dev, dtype)?
        }
    } else if let Some(ref model_dir) = args.model_dir {
        let (m, _experts) =
            training_scope.load(|| load_zen7_safetensors_for_compile(model_dir, &dev, dtype))?;
        m
    } else {
        let mut paths = vec![args.gguf.clone().unwrap()];
        if let Some(ref p) = args.ple_gguf {
            paths.push(p.clone());
        }
        training_scope.load(|| load_zen6_gguf_for_compile(&paths, &dev, dtype))?
    };
    if let Some(dir) = args.gguf.as_deref().and_then(Path::parent) {
        model.set_base_dir(dir.to_path_buf());
    }
    let adapter = training_scope.adapter();
    println!(
        "[load] Ready in {:.1}s | layers={} | adapted_modules={} | trainable_params={}",
        t_load.elapsed().as_secs_f64(),
        model.num_layers(),
        adapter.modules.len(),
        adapter.trainable_params()
    );

    let (
        trainable_params,
        modules_exported,
        skipped_modules,
        bundle_file_bytes,
        bundle_content_sha256,
        parent_base_sha256_out,
        hmem_path_str,
        hmem_rows_written,
        train_elapsed_seconds,
        loss_curve,
    ) = if args.eval_only {
        let meta = std::fs::metadata(&args.out_bundle).with_context(|| {
            format!(
                "--eval-only bundle not found at {}",
                args.out_bundle.display()
            )
        })?;
        let spec_tmp = CompressedDeltaSpec::from_path("zen7-compiled-mem", &args.out_bundle)?;
        let loaded_meta = hanzo_quant::CompressedDeltaBundle::load(&args.out_bundle, &Device::Cpu)?;
        let mut mod_names: Vec<String> = loaded_meta
            .module_names()
            .map(ToString::to_string)
            .collect();
        mod_names.sort();
        println!(
            "[eval-only] Loaded bundle {} ({} modules, layers={:?}, ple_rows=0, ple_value_proj=0)",
            args.out_bundle.display(),
            loaded_meta.len(),
            loaded_meta.covered_layers()
        );
        (
            0usize,
            loaded_meta.len(),
            Vec::new(),
            meta.len() as usize,
            spec_tmp.content_sha256,
            spec_tmp.parent_base_sha256,
            None,
            0usize,
            0.0f64,
            Vec::new(),
        )
    } else {
        // Capture frozen base anchor distributions BEFORE any step (B == 0 -> exact frozen base).
        let mut anchors: Vec<AnchorExample> = Vec::new();
        if args.lambda_p > 0.0 || args.lambda_r > 0.0 {
            for &prompt in GENERIC_ANCHOR_PROMPTS {
                let ids = encode_str(&tok, &format_chat_prompt(prompt))?;
                anchors.push(AnchorExample::capture(&model, ids, 1.0, &dev)?);
            }
            println!(
                "[anchors] Captured {} generic base preservation anchors",
                anchors.len()
            );
        }

        let train_cfg = TrainConfig {
            schedule: Schedule {
                peak: args.lr,
                floor: args.lr_floor,
                warmup: args.warmup,
            total: args.steps,
        },
        clip: args.clip,
        weight_decay: args.weight_decay,
        checkpoint: args.checkpoint,
    };

    let mut trainer = Trainer::new(&model, adapter.clone(), train_cfg)?;
    if args.optimize_ple_rows {
        let mut cue_rows = Vec::new();
        for ex in &train_examples {
            cue_rows.extend(model.ple_hash_rows(&[], &ex.ids)?);
        }
        let head_width = model.ple_head_width()?;
        let table = PleRowTable::new(cue_rows, head_width, &dev)?;
        println!(
            "[ple] Attached {} trainable sparse PLE rows (head_width={})",
            table.num_rows(),
            head_width
        );
        trainer = trainer.with_ple_rows(table)?;
    }

    if let Some(ref resume_dir) = args.resume_dir {
        trainer.resume(resume_dir)?;
        println!(
            "[resume] Restored exact AdamW state from {} at step {}",
            resume_dir.display(),
            trainer.step_count()
        );
    }

    let comp_weights = CompositeWeights {
        lambda_p: args.lambda_p,
        lambda_i: args.lambda_i,
        lambda_r: args.lambda_r,
        lambda_q: args.lambda_q,
        quant_encoding: encoding,
    };

    let t_train = Instant::now();
    let mut loss_curve: Vec<StepPoint> = Vec::with_capacity(args.steps);
    let bs = args.batch_size.max(1).min(train_examples.len());
    let mut cursor = 0usize;

    println!(
        "[train] Starting {} steps (batch={}, checkpoint={}, facts={}, train_examples={})",
        args.steps,
        bs,
        args.checkpoint,
        facts.len(),
        train_examples.len()
    );
    for step_idx in 0..args.steps {
        let t_step = Instant::now();
        let mut batch = Vec::with_capacity(bs);
        let mut cue_pos = Vec::with_capacity(bs);
        for _ in 0..bs {
            batch.push(train_examples[cursor].clone());
            cue_pos.push(train_cue_positions[cursor].clone());
            cursor = (cursor + 1) % train_examples.len();
        }
        let st = trainer.train_step_composite(
            &batch,
            &anchors,
            &cue_pos,
            &target_first_tokens,
            &comp_weights,
        )?;
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  step {:>3}/{:<3} | total={:.4} ans={:.4} pres={:.4} intf={:.4} rout={:.4} quant={:.5} | gnorm={:.3} lr={:.2e} ({:.0} ms)",
            step_idx + 1,
            args.steps,
            st.total_loss,
            st.loss_answer,
            st.loss_preservation,
            st.loss_interference,
            st.loss_routing,
            st.loss_quantization,
            st.grad_norm,
            st.rate,
            step_ms
        );
        loss_curve.push(StepPoint {
            step: step_idx + 1,
            total_loss: st.total_loss,
            loss_answer: st.loss_answer,
            loss_preservation: st.loss_preservation,
            loss_interference: st.loss_interference,
            loss_routing: st.loss_routing,
            loss_quantization: st.loss_quantization,
            grad_norm: st.grad_norm,
            lr: st.rate,
            tokens: st.tokens,
            step_ms,
        });
    }
    let train_elapsed_seconds = t_train.elapsed().as_secs_f64();

    if let Some(ref save_dir) = args.save_ckpt_dir {
        trainer.checkpoint(save_dir)?;
        println!("[ckpt] Saved exact AdamW checkpoint to {}", save_dir.display());
    }

    let parent_base_sha256 = resolve_parent_base_sha256(&args);
    let export_opts = CompressedDeltaExportOptions {
        encoding,
        parent_base_sha256: parent_base_sha256.clone(),
        base_model: Some("zen7".into()),
        gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
    };
    let report = export_lora_to_compressed_delta_bundle(&adapter, &args.out_bundle, &export_opts)?;
    println!(
        "[export] Wrote {} ({:.2} MiB, {} modules, encoding={:?}, sha256={})",
        report.path.display(),
        report.file_bytes as f64 / (1024.0 * 1024.0),
        report.modules_exported,
        report.encoding,
        &report.content_sha256[..16]
    );

    let mut hmem_rows_written = 0usize;
    let hmem_path_str = if let Some(ref hmem_path) = args.out_hmem {
        let mut bank = MemoryBank::new(
            "zen7-compiled-ple",
            "semantic",
            model.ple_head_width()?,
            RowQuant::Int8,
            hanzo_engine::memory::MoDEGate::Constant { gain: 1.0 },
        );
        bank.provenance.ple_hash_fingerprint = model.ple_hash_fingerprint().ok();
        if let Some(tbl) = trainer.ple_rows() {
            hmem_rows_written = tbl.export_to_memory_bank(&mut bank)?;
        }
        if let Some(lr) = export_ple_value_lora_to_low_rank_delta(&adapter)? {
            bank.value_proj_delta = Some(lr);
        }
        if let Some(parent) = hmem_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        bank.save_hmem(hmem_path)?;
        println!(
            "[export] Wrote PLE MemoryBank {} (rows={}, has_value_proj={})",
            hmem_path.display(),
            hmem_rows_written,
            bank.value_proj_delta.is_some()
        );
        Some(hmem_path.display().to_string())
    } else {
        None
    };

    // Zero out in-place training LoRA B matrices so the resident backbone becomes the exact
    // immutable frozen base without reloading weights from disk, then measure/eval strictly via
    // CompressedDeltaPool!
    let trainable_params = adapter.trainable_params();
    drop(trainer);
    for f in adapter.modules.values() {
        f.b.set(&Tensor::zeros(f.b.shape(), f.b.dtype(), f.b.device())?)?;
    }
    (
        trainable_params,
        report.modules_exported,
        report.skipped_modules,
        report.file_bytes,
        report.content_sha256,
        report.parent_base_sha256,
        hmem_path_str,
        hmem_rows_written,
        train_elapsed_seconds,
        loss_curve,
    )
    };

    let cspec = CompressedDeltaSpec::from_path("zen7-compiled-mem", &args.out_bundle)?;
    let (bundle_resident_bytes, eval_summary, eval_elapsed_seconds) =
        if args.eval || args.eval_only {
        let t_eval = Instant::now();
        let probe_ids = encode_str(&tok, &format_chat_prompt(GENERIC_ANCHOR_PROMPTS[0]))?;
        let base_before = eval_single_logits(&model, &probe_ids, None, &dev)?;

        model.register_compressed_delta_bundle(cspec)?;
        let _mounted_probe =
            eval_single_logits(&model, &probe_ids, Some("zen7-compiled-mem"), &dev)?;
        let resident = model.compressed_delta_resident_bytes();
        let base_while = eval_single_logits(&model, &probe_ids, None, &dev)?;
        let base_while_diff = max_abs_diff(&base_while, &base_before);

        // Held-out English paraphrases (development generalization split on the 20 optimized facts)
        let mut base_en_pass = 0usize;
        let mut en_pass = 0usize;
        let mut en_total = 0usize;
        for f in &facts {
            for (pi, p) in f.heldout_en.iter().enumerate() {
                en_total += 1;
                let ids = encode_str(&tok, &format_chat_prompt(p))?;
                let base_gen =
                    greedy_generate(&model, &tok, &ids, args.eval_max_tokens, None, &dev)?;
                let base_ok = answer_matches(&f.answer, &base_gen);
                if base_ok {
                    base_en_pass += 1;
                }
                let gen = greedy_generate(
                    &model,
                    &tok,
                    &ids,
                    args.eval_max_tokens,
                    Some("zen7-compiled-mem"),
                    &dev,
                )?;
                let ok = answer_matches(&f.answer, &gen);
                if ok {
                    en_pass += 1;
                }
                println!(
                    "  [dev-en] {}#en{} base={} mounted={} | out={:?}",
                    f.id,
                    pi,
                    if base_ok { "PASS" } else { "FAIL" },
                    if ok { "PASS" } else { "FAIL" },
                    gen.chars().take(48).collect::<String>()
                );
            }
        }
        println!(
            "[eval-base-vs-mounted] dev_en: base={}/{} -> mounted={}/{}",
            base_en_pass, en_total, en_pass, en_total
        );

        // Held-out Multilingual paraphrases (development generalization split on the 20 optimized facts)
        let mut base_ml_pass = 0usize;
        let mut ml_pass = 0usize;
        let mut ml_total = 0usize;
        for f in &facts {
            for mp in &f.heldout_multilingual {
                ml_total += 1;
                let ids = encode_str(&tok, &format_chat_prompt(&mp.prompt))?;
                let base_gen =
                    greedy_generate(&model, &tok, &ids, args.eval_max_tokens, None, &dev)?;
                let base_ok = answer_matches(&f.answer, &base_gen);
                if base_ok {
                    base_ml_pass += 1;
                }
                let gen = greedy_generate(
                    &model,
                    &tok,
                    &ids,
                    args.eval_max_tokens,
                    Some("zen7-compiled-mem"),
                    &dev,
                )?;
                let ok = answer_matches(&f.answer, &gen);
                if ok {
                    ml_pass += 1;
                }
                println!(
                    "  [dev-ml] {}#{} base={} mounted={} | out={:?}",
                    f.id,
                    mp.lang,
                    if base_ok { "PASS" } else { "FAIL" },
                    if ok { "PASS" } else { "FAIL" },
                    gen.chars().take(48).collect::<String>()
                );
            }
        }
        println!(
            "[eval-base-vs-mounted] dev_ml: base={}/{} -> mounted={}/{}",
            base_ml_pass, ml_total, ml_pass, ml_total
        );

        // Controls + PR #247 neutrality/task gate
        let (controls_score, pr247_score) = if !corpus.controls.is_empty() {
            let mut c_pass = 0usize;
            let mut g_pass = 0usize;
            let mut g_total = 0usize;
            for c in &corpus.controls {
                let ids = encode_str(&tok, &format_chat_prompt(&c.prompt))?;
                let gen = greedy_generate(
                    &model,
                    &tok,
                    &ids,
                    args.control_max_tokens,
                    Some("zen7-compiled-mem"),
                    &dev,
                )?;
                let ok = c.must_match.iter().all(|p| regex_matches(p, &gen))
                    && !c.must_not_match.iter().any(|p| regex_matches(p, &gen));
                if ok {
                    c_pass += 1;
                }
                if c.kind == "neutrality" || c.kind == "task" {
                    g_total += 1;
                    if ok {
                        g_pass += 1;
                    }
                }
                println!(
                    "  [ctrl] {} ({}) -> {}",
                    c.id,
                    c.kind,
                    if ok { "PASS" } else { "FAIL" }
                );
            }
            let cs = EvalScore {
                passed: c_pass,
                total: corpus.controls.len(),
                accuracy: c_pass as f64 / corpus.controls.len().max(1) as f64,
            };
            let gs = if g_total > 0 {
                Some(EvalScore {
                    passed: g_pass,
                    total: g_total,
                    accuracy: g_pass as f64 / g_total as f64,
                })
            } else {
                None
            };
            (Some(cs), gs)
        } else {
            (None, None)
        };

        // Unmount rollback verification
        assert!(model.unmount_compressed_delta_bundle("zen7-compiled-mem"));
        let unmount_resident = model.compressed_delta_resident_bytes();
        let after_unmount =
            eval_single_logits(&model, &probe_ids, Some("zen7-compiled-mem"), &dev)?;
        let unmount_diff = max_abs_diff(&after_unmount, &base_before);

        let summary = EvalSummary {
            base_while_mounted_max_logit_diff: base_while_diff,
            unmount_rollback_max_logit_diff: unmount_diff,
            unmount_resident_bytes: unmount_resident,
            heldout_en: EvalScore {
                passed: en_pass,
                total: en_total,
                accuracy: if en_total > 0 {
                    en_pass as f64 / en_total as f64
                } else {
                    0.0
                },
            },
            heldout_multilingual: EvalScore {
                passed: ml_pass,
                total: ml_total,
                accuracy: if ml_total > 0 {
                    ml_pass as f64 / ml_total as f64
                } else {
                    0.0
                },
            },
            controls: controls_score,
            pr247_gate: pr247_score,
        };
        println!(
            "[eval] heldout_en={}/{} ({:.1}%), heldout_ml={}/{} ({:.1}%), base_diff={:.2e}, unmount_diff={:.2e}",
            summary.heldout_en.passed,
            summary.heldout_en.total,
            summary.heldout_en.accuracy * 100.0,
            summary.heldout_multilingual.passed,
            summary.heldout_multilingual.total,
            summary.heldout_multilingual.accuracy * 100.0,
            summary.base_while_mounted_max_logit_diff,
            summary.unmount_rollback_max_logit_diff,
        );
        (resident, Some(summary), Some(t_eval.elapsed().as_secs_f64()))
    } else {
        let loaded = hanzo_quant::CompressedDeltaBundle::load(&args.out_bundle, &Device::Cpu)?;
        (loaded.resident_bytes(), None, None)
    };

    let receipt = CompilerReceipt {
        schema_version: corpus.schema_version,
        corpus_sha256: corpus.corpus_sha256,
        facts_trained: facts.len(),
        train_examples: train_examples.len(),
        layers: args.layers,
        rank: args.rank,
        alpha: args.alpha,
        targets: args.targets,
        encoding: args.encoding,
        checkpoint: args.checkpoint,
        optimize_ple_rows: args.optimize_ple_rows,
        optimize_ple_value: args.optimize_ple_value,
        lambda_p: args.lambda_p,
        lambda_i: args.lambda_i,
        lambda_r: args.lambda_r,
        lambda_q: args.lambda_q,
        trainable_params,
        modules_exported,
        skipped_modules,
        bundle_path: args.out_bundle.display().to_string(),
        bundle_file_bytes,
        bundle_resident_bytes,
        bundle_content_sha256,
        parent_base_sha256: parent_base_sha256_out,
        hmem_path: hmem_path_str,
        hmem_rows_written,
        peak_rss_bytes: read_peak_rss_bytes(),
        train_elapsed_seconds,
        eval_elapsed_seconds,
        loss_curve,
        eval: eval_summary,
    };

    if let Some(ref receipt_path) = args.receipt_out {
        if let Some(parent) = receipt_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(receipt_path, serde_json::to_string_pretty(&receipt)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(receipt_path, std::fs::Permissions::from_mode(0o600))?;
        }
        println!("[receipt] Saved to {}", receipt_path.display());
    }
    Ok(())
}
