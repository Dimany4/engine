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
use hanzo_engine::memory::tier_policy::{
    MemoryCompilationTier, TierAcceptanceCriteria, TierProbeOutcome,
};
use hanzo_engine::memory::{MemoryBank, RequestMemoryScope, RowQuant};
use hanzo_engine::zen7::{compute_canonical_base_sha256, CompressedDeltaSpec, Zen7ModelWeights};
use hanzo_engine::zen7_lora::{
    export_lora_to_compressed_delta_bundle, export_ple_value_lora_to_low_rank_delta,
    CompressedDeltaExportOptions, LoraSpec, Training,
};
use hanzo_engine::zen7_tier2::{
    augment_neural_edit_prompt_views, solve_multilayer_alphaedit_compressed_delta,
    solve_tier2_alphaedit_compressed_delta, solve_tier2_woodbury_incremental, Tier2AlphaEditConfig,
    EXPANDED_ANCHOR_PROMPTS,
};
use hanzo_engine::zen7_train::{
    AnchorExample, CompositeWeights, Config as TrainConfig, Example, PleRowTable, Schedule, Trainer,
};
use hanzo_engine::{load_zen6_gguf_for_compile, load_zen7_safetensors_for_compile};
use hanzo_ml::{DType, Device, Tensor};
use hanzo_quant::FactorEncoding;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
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
    /// Compilation mode: `tier3` (first-order autograd, default for corpus), `tier2` (closed-form AlphaEdit, 0 backbone backprop), or `adaptive` (Tier 2 first, escalate to Tier 3 only if nonlinear probes fail).
    #[arg(long, default_value = "tier3")]
    mode: String,
    /// Deterministically expand each training prompt into 4 structural paraphrase views (train_prompts only; never touches heldout splits).
    #[arg(long, default_value_t = false)]
    augment_paraphrases: bool,
    /// Optional Tier 3 early-stop answer cross-entropy threshold (0.0 disables early stopping).
    #[arg(long, default_value_t = 0.0)]
    early_stop_loss: f64,
    /// Optional persistent Woodbury RLS state `.safetensors` path for `< 1 ms` incremental Tier 2 updates.
    #[arg(long)]
    woodbury_state: Option<PathBuf>,
    /// Number of upper decoder layers for Tier 2 `engine:neural_edit` (1 = single-layer; 4..=8 = multi-layer MEMIT-AlphaEdit).
    #[arg(long, default_value_t = 1)]
    num_layers: usize,
    /// Ridge regularization `μ` for Tier 2 `engine:neural_edit` (default `0.25`).
    #[arg(long, default_value_t = 0.25)]
    ridge_mu: f64,
    /// Full-covariance Tikhonov anchor weight `λ_0` for Tier 2 `engine:neural_edit` (default `10.0`; `0.0` = hard null-space).
    #[arg(long, default_value_t = 10.0)]
    anchor_lambda: f64,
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
    compiler_mode: String,
    tier_used: String,
    escalated_from_tier2: bool,
    augmented_paraphrases: bool,
    tier2_elapsed_ms: Option<f64>,
    tier2_preservation_drift: Option<f64>,
    tier2_edit_relative_error: Option<f64>,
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

fn augment_prompt_views(prompt: &str, enable: bool) -> Vec<String> {
    augment_neural_edit_prompt_views(prompt, enable)
}

fn verify_tier2_bundle_nonlinear(
    model: &mut Zen7ModelWeights,
    tok: &Tokenizer,
    bundle_path: &Path,
    probes: &[(Vec<u32>, String)],
    anchor_seqs: &[Vec<u32>],
    max_tokens: usize,
    dev: &Device,
) -> Result<(TierProbeOutcome, f32, f32)> {
    const SKU: &str = "zen7-tier2-verify";
    let check_ids = anchor_seqs
        .first()
        .or_else(|| probes.first().map(|(ids, _)| ids))
        .ok_or_else(|| {
            anyhow::anyhow!("verify_tier2_bundle_nonlinear requires at least one probe")
        })?
        .clone();

    let base_before = eval_single_logits(model, &check_ids, None, dev)?;
    let mut base_anchor_top1: Vec<u32> = Vec::with_capacity(anchor_seqs.len());
    for a_ids in anchor_seqs {
        let logits = eval_single_logits(model, a_ids, None, dev)?;
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        base_anchor_top1.push(top1);
    }

    let cspec = CompressedDeltaSpec::from_path(SKU, bundle_path)?;
    model.register_compressed_delta_bundle(cspec)?;

    let base_while = eval_single_logits(model, &check_ids, None, dev)?;
    let base_diff = max_abs_diff(&base_while, &base_before);

    let mut hits = 0usize;
    for (p_ids, expected) in probes {
        let gen = greedy_generate(model, tok, p_ids, max_tokens.max(8), Some(SKU), dev)?;
        if answer_matches(expected, &gen) {
            hits += 1;
        }
    }
    let recall = if probes.is_empty() {
        0.0
    } else {
        hits as f64 / probes.len() as f64
    };

    let mut anchor_kept = 0usize;
    for (a_ids, &base_tok) in anchor_seqs.iter().zip(&base_anchor_top1) {
        let logits = eval_single_logits(model, a_ids, Some(SKU), dev)?;
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        if top1 == base_tok {
            anchor_kept += 1;
        }
    }
    let retention = if anchor_seqs.is_empty() {
        1.0
    } else {
        anchor_kept as f64 / anchor_seqs.len() as f64
    };

    let unmounted = model.unmount_compressed_delta_bundle(SKU);
    let resident_after = model.compressed_delta_resident_bytes();
    let after_unmount = eval_single_logits(model, &check_ids, Some(SKU), dev)?;
    let unmount_diff = max_abs_diff(&after_unmount, &base_before);

    let outcome = TierProbeOutcome {
        generated_answer_recall: recall,
        control_retention: retention,
        structural_ok: true,
        isolation_ok: base_diff == 0.0,
        rollback_ok: unmounted && resident_after == 0 && unmount_diff == 0.0,
    };
    Ok((outcome, base_diff, unmount_diff))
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
    if std::env::args_os().nth(1).is_some_and(|a| a == "compile") {
        return run_gen_compile_pack();
    }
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

    let tok = Tokenizer::from_file(&args.tokenizer).map_err(|e| {
        anyhow::anyhow!("failed to load tokenizer {}: {e}", args.tokenizer.display())
    })?;
    let corpus_raw = std::fs::read_to_string(&args.corpus)
        .with_context(|| format!("failed to read corpus {}", args.corpus.display()))?;
    let corpus: EvalCorpus = serde_json::from_str(&corpus_raw)
        .with_context(|| format!("failed to parse corpus {}", args.corpus.display()))?;
    let facts = select_facts(&corpus.facts, args.per_domain, args.max_facts);
    if facts.is_empty() {
        bail!("corpus {} contains zero facts", args.corpus.display());
    }

    // Build training examples STRICTLY from `train_prompts` -> `answer` (+ `<|im_end|>`).
    let has_chat_tokens_corpus =
        tok.token_to_id("<|im_start|>").is_some() && tok.token_to_id("<|im_end|>").is_some();
    let mut train_examples: Vec<Example> = Vec::new();
    let mut train_cue_positions: Vec<Vec<usize>> = Vec::new();
    let mut train_probes: Vec<(Vec<u32>, String)> = Vec::new();
    let mut target_first_tokens: Vec<u32> = Vec::new();
    for f in &facts {
        let ans_text = if has_chat_tokens_corpus {
            format!("{}<|im_end|>", f.answer.trim())
        } else {
            f.answer.clone()
        };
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
            for (vi, view) in augment_prompt_views(prompt, args.augment_paraphrases)
                .into_iter()
                .enumerate()
            {
                let rendered = if has_chat_tokens_corpus {
                    format_chat_prompt(&view)
                } else {
                    view
                };
                let prompt_ids = encode_str(&tok, &rendered)?;
                let cue_pos: Vec<usize> = find_subseq(&prompt_ids, &cue_ids)
                    .map(|start| (start..start + cue_ids.len()).collect())
                    .unwrap_or_else(|| {
                        let last = prompt_ids.len().saturating_sub(1);
                        vec![last]
                    });
                if vi == 0 {
                    let expected_decoded = tok
                        .decode(&ans_ids, true)
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| f.answer.trim().to_string());
                    train_probes.push((prompt_ids.clone(), expected_decoded));
                }
                let ex = Example::from_turns(&[(prompt_ids, false), (ans_ids.clone(), true)]);
                if ex.learned() > 0 {
                    train_examples.push(ex);
                    train_cue_positions.push(cue_pos);
                }
            }
        }
    }
    if train_examples.is_empty() {
        bail!("no trainable examples built from corpus train_prompts");
    }

    let compiler_mode = args.mode.trim().to_ascii_lowercase();
    if !matches!(compiler_mode.as_str(), "tier2" | "tier3" | "adaptive") {
        bail!(
            "unsupported --mode '{}' (expected tier2|tier3|adaptive)",
            args.mode
        );
    }

    let load_bare = || -> Result<Zen7ModelWeights> {
        let mut m: Zen7ModelWeights = if let Some(ref model_dir) = args.model_dir {
            let (m, _experts) = load_zen7_safetensors_for_compile(model_dir, &dev, dtype)?;
            m
        } else {
            let mut paths = vec![args.gguf.clone().unwrap()];
            if let Some(ref p) = args.ple_gguf {
                paths.push(p.clone());
            }
            load_zen6_gguf_for_compile(&paths, &dev, dtype)?
        };
        if let Some(dir) = args
            .model_dir
            .as_deref()
            .or_else(|| args.gguf.as_deref().and_then(Path::parent))
        {
            m.set_base_dir(dir.to_path_buf());
        }
        Ok(m)
    };

    let load_for_tier3 = || -> Result<(Zen7ModelWeights, hanzo_engine::zen7_lora::Adapter)> {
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
        let mut m: Zen7ModelWeights = if let Some(ref model_dir) = args.model_dir {
            let (m, _experts) = training_scope
                .load(|| load_zen7_safetensors_for_compile(model_dir, &dev, dtype))?;
            m
        } else {
            let mut paths = vec![args.gguf.clone().unwrap()];
            if let Some(ref p) = args.ple_gguf {
                paths.push(p.clone());
            }
            training_scope.load(|| load_zen6_gguf_for_compile(&paths, &dev, dtype))?
        };
        if let Some(dir) = args
            .model_dir
            .as_deref()
            .or_else(|| args.gguf.as_deref().and_then(Path::parent))
        {
            m.set_base_dir(dir.to_path_buf());
        }
        let adapter = training_scope.adapter();
        Ok((m, adapter))
    };

    let unk_id_corpus = tok.token_to_id("<unk>");
    let mut anchor_seqs_corpus: Vec<Vec<u32>> = Vec::new();
    for &prompt in EXPANDED_ANCHOR_PROMPTS {
        let rendered = if has_chat_tokens_corpus {
            format_chat_prompt(prompt)
        } else {
            prompt.to_string()
        };
        if let Ok(ids) = encode_str(&tok, &rendered) {
            let non_unk = ids
                .iter()
                .filter(|&&id| unk_id_corpus.is_none_or(|u| id != u))
                .count();
            if ids.len() >= 2 && non_unk * 2 >= ids.len() {
                anchor_seqs_corpus.push(ids);
            }
        }
    }

    let parent_base_sha256_resolved = resolve_parent_base_sha256(&args);
    let mut tier_used = MemoryCompilationTier::Tier3BoundedAutograd
        .as_str()
        .to_string();
    let mut escalated_from_tier2 = false;
    let mut tier2_elapsed_ms: Option<f64> = None;
    let mut tier2_preservation_drift: Option<f64> = None;
    let mut tier2_edit_relative_error: Option<f64> = None;

    println!(
        "[load] Loading frozen Zen 7 (mode={}) onto {:?} ({:?})...",
        compiler_mode, dev, dtype
    );
    let t_load = Instant::now();
    let mut bare_model_opt: Option<Zen7ModelWeights> =
        if args.eval_only || matches!(compiler_mode.as_str(), "tier2" | "adaptive") {
            let m = load_bare()?;
            println!(
                "[load] Bare frozen model ready in {:.1}s | layers={}",
                t_load.elapsed().as_secs_f64(),
                m.num_layers(),
            );
            Some(m)
        } else {
            None
        };

    let mut tier2_accepted: Option<(
        usize,
        usize,
        Vec<String>,
        usize,
        String,
        Option<String>,
        f64,
    )> = None;
    if !args.eval_only && matches!(compiler_mode.as_str(), "tier2" | "adaptive") {
        let model_ref = bare_model_opt
            .as_mut()
            .expect("bare model loaded for tier2/adaptive");
        let export_opts = CompressedDeltaExportOptions {
            encoding,
            parent_base_sha256: parent_base_sha256_resolved.clone(),
            base_model: Some("zen7".into()),
            gdn_tiled_v_heads: model_ref.gdn_tiled_v_heads(),
        };
        let t2_cfg = Tier2AlphaEditConfig {
            max_rank: args.rank,
            ridge_mu: args.ridge_mu,
            num_layers: args.num_layers.max(1),
            anchor_lambda: args.anchor_lambda,
            ..Tier2AlphaEditConfig::default()
        };
        let t2_rep = if let Some(ref wb_path) = args.woodbury_state {
            let (rep, wb_stats) = solve_tier2_woodbury_incremental(
                model_ref,
                &train_examples,
                &anchor_seqs_corpus,
                wb_path,
                &args.out_bundle,
                &export_opts,
                &t2_cfg,
            )?;
            println!(
                "[tier2-woodbury] Incremental rank-{} update ({} new pos, {} total pos) algebra={:.3} ms state={}",
                rep.effective_rank,
                wb_stats.batch_positions,
                wb_stats.total_positions,
                wb_stats.algebra_ms,
                wb_path.display()
            );
            rep
        } else if t2_cfg.num_layers > 1 {
            solve_multilayer_alphaedit_compressed_delta(
                model_ref,
                &train_examples,
                &anchor_seqs_corpus,
                &args.out_bundle,
                &export_opts,
                &t2_cfg,
            )?
        } else {
            solve_tier2_alphaedit_compressed_delta(
                model_ref,
                &train_examples,
                &anchor_seqs_corpus,
                &args.out_bundle,
                &export_opts,
                &t2_cfg,
            )?
        };
        tier2_elapsed_ms = Some(t2_rep.elapsed_ms);
        tier2_preservation_drift = Some(t2_rep.preservation_drift);
        tier2_edit_relative_error = Some(t2_rep.edit_relative_error);
        let (outcome, _bdiff, _udiff) = verify_tier2_bundle_nonlinear(
            model_ref,
            &tok,
            &args.out_bundle,
            &train_probes,
            &anchor_seqs_corpus,
            args.eval_max_tokens,
            &dev,
        )?;
        let verdict = TierAcceptanceCriteria::default().evaluate(&outcome);
        println!(
            "[tier2] Closed-form AlphaEdit solved {} pos (rank={}, protected={}) in {:.1} ms | rel_err={:.3e} pres_drift={:.3e} | nonlinear recall={:.1}% retention={:.1}% passed={}",
            t2_rep.num_edit_positions,
            t2_rep.effective_rank,
            t2_rep.kept_protected_dims,
            t2_rep.elapsed_ms,
            t2_rep.edit_relative_error,
            t2_rep.preservation_drift,
            outcome.generated_answer_recall * 100.0,
            outcome.control_retention * 100.0,
            verdict.passed,
        );
        if compiler_mode == "tier2" || verdict.passed {
            tier_used = MemoryCompilationTier::Tier2ConstrainedLocalFit
                .as_str()
                .to_string();
            tier2_accepted = Some((
                0usize, // 0 gradient-trained LoRA params
                t2_rep.export.modules_exported,
                t2_rep.export.skipped_modules,
                t2_rep.export.file_bytes,
                t2_rep.export.content_sha256,
                t2_rep.export.parent_base_sha256,
                t2_rep.elapsed_ms / 1000.0,
            ));
        } else {
            escalated_from_tier2 = true;
            println!(
                "[tier-policy] Escalating Tier 2 -> Tier 3 bounded autograd (reasons: {:?})",
                verdict.failure_reasons
            );
            // Drop bare model before loading under Training hook so VRAM isn't doubled.
            bare_model_opt = None;
        }
    }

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
    ) = if let Some((tp, me, sm, fb, sha, psha, elapsed)) = tier2_accepted {
        (tp, me, sm, fb, sha, psha, None, 0usize, elapsed, Vec::new())
    } else if args.eval_only {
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
        let (model, adapter) = load_for_tier3()?;
        println!(
            "[load] Training model ready | layers={} | adapted_modules={} | trainable_params={}",
            model.num_layers(),
            adapter.modules.len(),
            adapter.trainable_params()
        );
        // Capture frozen base anchor distributions BEFORE any step (B == 0 -> exact frozen base).
        let mut anchors: Vec<AnchorExample> = Vec::new();
        if args.lambda_p > 0.0 || args.lambda_r > 0.0 {
            for ids in &anchor_seqs_corpus {
                anchors.push(AnchorExample::capture(&model, ids.clone(), 1.0, &dev)?);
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
            let es_thresh = if args.early_stop_loss > 0.0 {
                args.early_stop_loss
            } else if compiler_mode == "adaptive" {
                0.05
            } else {
                0.0
            };
            if es_thresh > 0.0 && step_idx + 1 >= args.warmup.max(4) && st.loss_answer <= es_thresh
            {
                println!(
                    "  [early-stop] Halting Tier 3 at step {}/{} (ans_loss={:.4} <= {:.4})",
                    step_idx + 1,
                    args.steps,
                    st.loss_answer,
                    es_thresh
                );
                break;
            }
        }
        let train_elapsed_seconds = t_train.elapsed().as_secs_f64();

        if let Some(ref save_dir) = args.save_ckpt_dir {
            trainer.checkpoint(save_dir)?;
            println!(
                "[ckpt] Saved exact AdamW checkpoint to {}",
                save_dir.display()
            );
        }

        let parent_base_sha256 = resolve_parent_base_sha256(&args);
        let export_opts = CompressedDeltaExportOptions {
            encoding,
            parent_base_sha256: parent_base_sha256.clone(),
            base_model: Some("zen7".into()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let report =
            export_lora_to_compressed_delta_bundle(&adapter, &args.out_bundle, &export_opts)?;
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

        // Drop training-hooked model + trainer cleanly so eval runs on a fresh unhooked serving model.
        let trainable_params = adapter.trainable_params();
        drop(trainer);
        drop(model);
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
    let (bundle_resident_bytes, eval_summary, eval_elapsed_seconds) = if args.eval || args.eval_only
    {
        let mut model = match bare_model_opt.take() {
            Some(m) => m,
            None => load_bare()?,
        };
        let t_eval = Instant::now();
        let probe_ids = anchor_seqs_corpus
            .first()
            .cloned()
            .unwrap_or_else(|| train_probes[0].0.clone());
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
                let rendered_p = if has_chat_tokens_corpus {
                    format_chat_prompt(p)
                } else {
                    p.clone()
                };
                let ids = encode_str(&tok, &rendered_p)?;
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
                let rendered_mp = if has_chat_tokens_corpus {
                    format_chat_prompt(&mp.prompt)
                } else {
                    mp.prompt.clone()
                };
                let ids = encode_str(&tok, &rendered_mp)?;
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
        (
            resident,
            Some(summary),
            Some(t_eval.elapsed().as_secs_f64()),
        )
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
        compiler_mode,
        tier_used,
        escalated_from_tier2,
        augmented_paraphrases: args.augment_paraphrases,
        tier2_elapsed_ms,
        tier2_preservation_drift,
        tier2_edit_relative_error,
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

// ============================================================================
// Hanzo Gen / CLI `compile --pack ... --out-dir ...` subcommand contract
// ============================================================================

#[derive(Parser, Debug)]
#[command(
    name = "zen7_semantic_compiler compile",
    about = "Compile a Hanzo Gen CompilationPack JSON into a real Zen 7 CompressedDeltaBundle"
)]
struct GenCompileArgs {
    /// Path to Hanzo Gen `compilation_pack.json`.
    #[arg(long)]
    pack: PathBuf,
    /// Output directory where `delta.safetensors` and `compiler_receipt.json` are written.
    #[arg(long)]
    out_dir: PathBuf,
    /// Model name declared in the project policy (e.g. `zen7`).
    #[arg(long)]
    model: String,
    /// Project identifier from `.hanzo/weights/manifest.toml`.
    #[arg(long)]
    project_id: String,
    /// Canonical namespace (`org/<org>/project/<project>` or `project/<project>`).
    #[arg(long)]
    namespace: String,
    /// Target revision identifier (e.g. `rev-0001-...`).
    #[arg(long)]
    revision: String,
    /// Optional explicit Zen 7 Safetensors / NVFP4 checkpoint directory (fallback: HANZO_BASE_MODEL_DIR / ENGINE_MODEL_DIR).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Optional explicit Zen 7 GGUF checkpoint path (fallback: HANZO_BASE_MODEL_GGUF).
    #[arg(long)]
    gguf: Option<PathBuf>,
    /// Optional companion PLE GGUF path (fallback: HANZO_BASE_PLE_GGUF).
    #[arg(long)]
    ple_gguf: Option<PathBuf>,
    /// Optional tokenizer JSON path (fallback: HANZO_TOKENIZER_PATH / ENGINE_TOKENIZER_PATH / <model_dir>/tokenizer.json).
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Optional layer range override (fallback: HANZO_COMPILER_LAYERS or auto-selected from checkpoint config).
    #[arg(long)]
    layers: Option<String>,
    /// Optional LoRA rank override (fallback: HANZO_COMPILER_RANK or auto-selected from hidden_size).
    #[arg(long)]
    rank: Option<usize>,
    /// Optional dense targets override (fallback: HANZO_COMPILER_TARGETS or `dense`).
    #[arg(long)]
    targets: Option<String>,
    /// Optional factor encoding override (`int8` or `bf16`; fallback: HANZO_COMPILER_ENCODING or `int8`).
    #[arg(long)]
    encoding: Option<String>,
    /// Optional optimization steps (fallback: HANZO_COMPILER_STEPS or `12`).
    #[arg(long)]
    steps: Option<usize>,
    /// Optional peak learning rate (fallback: HANZO_COMPILER_LR or `2e-4`).
    #[arg(long)]
    lr: Option<f64>,
    /// Optional target device (`auto`, `cuda`, `cpu`; fallback: HANZO_COMPILER_DEVICE or `auto`).
    #[arg(long)]
    device: Option<String>,
    /// Compilation mode (`adaptive`, `tier2`, `tier3`; fallback: HANZO_COMPILER_MODE or `adaptive`).
    #[arg(long)]
    mode: Option<String>,
    /// Expand each fact into 4 deterministic paraphrase views (fallback: HANZO_COMPILER_AUGMENT).
    #[arg(long, default_value_t = false)]
    augment_paraphrases: bool,
    /// Optional persistent Woodbury RLS state `.safetensors` path (fallback: HANZO_WOODBURY_STATE).
    #[arg(long)]
    woodbury_state: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct GenCompilationPack {
    #[serde(default)]
    project_id: String,
    #[serde(default)]
    namespace: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    revision: String,
    #[serde(default)]
    facts: Vec<GenPackFact>,
    #[serde(default)]
    experiences: Vec<GenPackExperience>,
}

#[derive(Debug, Deserialize)]
struct GenPackFact {
    #[serde(default)]
    id: String,
    text: String,
    #[serde(default = "default_true")]
    verified: bool,
}

#[derive(Debug, Deserialize)]
struct GenPackExperience {
    #[serde(default)]
    id: String,
    summary: String,
    #[serde(default = "default_true")]
    verified: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct GenCompilerReceipt {
    compiler_id: String,
    model: String,
    artifact_kind: String,
    base_model_sha256: String,
    tokenizer_sha256: String,
    content_sha256: String,
    encoding: String,
    trainable_variable_manifest: Vec<String>,
    compressed_delta_path: String,
    namespace: String,
    project_id: String,
    revision: String,
    facts_compiled: usize,
    experiences_compiled: usize,
    train_examples: usize,
    steps: usize,
    trainable_params: usize,
    bundle_file_bytes: usize,
    train_elapsed_seconds: f64,
    compiler_mode: String,
    tier_used: String,
    escalated_from_tier2: bool,
    tier2_elapsed_ms: Option<f64>,
    tier2_preservation_drift: Option<f64>,
    tier2_edit_relative_error: Option<f64>,
}

fn env_non_empty(keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn sha256_file_streaming(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("opening {} for streaming sha256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn inspect_checkpoint_dims(model_dir: &Path) -> (Option<usize>, Option<usize>) {
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return (None, None);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return (None, None);
    };
    let text = val.get("text_config").unwrap_or(&val);
    let num_layers = text
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let hidden_size = text
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    (num_layers, hidden_size)
}

fn build_pack_prompt_answer(project_id: &str, text: &str) -> Option<(String, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    for sep in [" => ", " -> ", " : "] {
        if let Some((lhs, rhs)) = trimmed.split_once(sep) {
            let q = lhs.trim();
            let a = rhs.trim();
            if !q.is_empty() && !a.is_empty() {
                return Some((q.to_string(), a.to_string()));
            }
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 4 {
        let split = (words.len() / 2).max(2);
        let prefix = words[..split].join(" ");
        let suffix = words[split..].join(" ");
        Some((
            format!("Project {project_id}: {prefix}"),
            format!(" {suffix}"),
        ))
    } else {
        Some((
            format!("Project {project_id} convention:"),
            format!(" {trimmed}"),
        ))
    }
}

fn run_gen_compile_pack() -> Result<()> {
    // Strip the leading `compile` subcommand token while keeping argv[0].
    let mut raw_args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if raw_args.len() >= 2 && raw_args[1] == "compile" {
        raw_args.remove(1);
    }
    let cmd = GenCompileArgs::parse_from(raw_args);

    let pack_raw = std::fs::read_to_string(&cmd.pack)
        .with_context(|| format!("reading compilation pack {}", cmd.pack.display()))?;
    let pack: GenCompilationPack = serde_json::from_str(&pack_raw)
        .with_context(|| format!("parsing compilation pack {}", cmd.pack.display()))?;

    let model_dir = cmd.model_dir.or_else(|| {
        env_non_empty(&["HANZO_BASE_MODEL_DIR", "ENGINE_MODEL_DIR"]).map(PathBuf::from)
    });
    let gguf = cmd
        .gguf
        .or_else(|| env_non_empty(&["HANZO_BASE_MODEL_GGUF"]).map(PathBuf::from));
    let ple_gguf = cmd
        .ple_gguf
        .or_else(|| env_non_empty(&["HANZO_BASE_PLE_GGUF"]).map(PathBuf::from));
    if model_dir.is_none() && gguf.is_none() {
        bail!(
            "zen7_semantic_compiler compile requires a real base Zen 7 checkpoint via --model-dir / HANZO_BASE_MODEL_DIR / ENGINE_MODEL_DIR or --gguf / HANZO_BASE_MODEL_GGUF (refusing to fabricate weights)"
        );
    }
    let base_dir: PathBuf = if let Some(ref d) = model_dir {
        d.clone()
    } else {
        gguf.as_deref()
            .and_then(Path::parent)
            .ok_or_else(|| anyhow::anyhow!("cannot determine parent directory of --gguf"))?
            .to_path_buf()
    };
    let tokenizer_path = cmd
        .tokenizer
        .or_else(|| {
            env_non_empty(&["HANZO_TOKENIZER_PATH", "ENGINE_TOKENIZER_PATH"]).map(PathBuf::from)
        })
        .unwrap_or_else(|| base_dir.join("tokenizer.json"));
    if !tokenizer_path.is_file() {
        bail!(
            "tokenizer.json not found at {} (set HANZO_TOKENIZER_PATH or place tokenizer.json in base checkpoint dir)",
            tokenizer_path.display()
        );
    }

    let base_model_sha256 = compute_canonical_base_sha256(&base_dir).map_err(|e| {
        anyhow::anyhow!(
            "computing canonical base_model_sha256 for {}: {e}",
            base_dir.display()
        )
    })?;
    let tokenizer_sha256 = sha256_file_streaming(&tokenizer_path)?;

    let device_str = cmd
        .device
        .or_else(|| env_non_empty(&["HANZO_COMPILER_DEVICE"]))
        .unwrap_or_else(|| "auto".to_string());
    let dev = match device_str.trim().to_ascii_lowercase().as_str() {
        "cpu" => Device::Cpu,
        "cuda" | "cuda:0" => Device::new_cuda(0)?,
        "auto" => Device::cuda_if_available(0)?,
        other => bail!("unsupported compiler device '{other}' (expected auto|cuda|cpu)"),
    };
    let dtype = if dev.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let (cfg_layers, cfg_hidden) = inspect_checkpoint_dims(&base_dir);
    let layers_spec = cmd
        .layers
        .or_else(|| env_non_empty(&["HANZO_COMPILER_LAYERS"]))
        .unwrap_or_else(|| match cfg_layers {
            Some(n) if n >= 40 => "24..=39".to_string(),
            Some(n) if n > 0 => format!("{}..={}", n - 1, n - 1),
            _ => "24..=39".to_string(),
        });
    let layers = parse_layer_range(&layers_spec)?;

    let rank = cmd
        .rank
        .or_else(|| env_non_empty(&["HANZO_COMPILER_RANK"]).and_then(|s| s.parse::<usize>().ok()))
        .unwrap_or_else(|| {
            if cfg_hidden.is_some_and(|h| h <= 256) {
                4
            } else {
                16
            }
        });
    let alpha = (rank as f64) * 2.0;

    let targets_str = cmd
        .targets
        .or_else(|| env_non_empty(&["HANZO_COMPILER_TARGETS"]))
        .unwrap_or_else(|| "dense".to_string());
    let (attention, shared, linear_attn_out, moe_gate) =
        match targets_str.trim().to_ascii_lowercase().as_str() {
            "shared" => (false, true, false, false),
            "attention" => (true, false, false, false),
            "linear_attn" => (false, false, true, false),
            "dense" => (true, true, true, false),
            "all" => (true, true, true, true),
            other => bail!("unsupported compiler targets '{other}'"),
        };

    let encoding_str = cmd
        .encoding
        .or_else(|| env_non_empty(&["HANZO_COMPILER_ENCODING"]))
        .unwrap_or_else(|| "int8".to_string());
    let encoding = parse_encoding(&encoding_str)?;
    let steps = cmd
        .steps
        .or_else(|| env_non_empty(&["HANZO_COMPILER_STEPS"]).and_then(|s| s.parse::<usize>().ok()))
        .unwrap_or(12)
        .max(1);
    let lr = cmd
        .lr
        .or_else(|| env_non_empty(&["HANZO_COMPILER_LR"]).and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(2e-4);

    let tok = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
        anyhow::anyhow!("failed to load tokenizer {}: {e}", tokenizer_path.display())
    })?;
    let has_chat_tokens =
        tok.token_to_id("<|im_start|>").is_some() && tok.token_to_id("<|im_end|>").is_some();

    let project_id = if !cmd.project_id.trim().is_empty() {
        cmd.project_id.trim().to_string()
    } else {
        pack.project_id.clone()
    };
    let namespace = if !cmd.namespace.trim().is_empty() {
        cmd.namespace.trim().to_string()
    } else {
        pack.namespace.clone()
    };
    let revision = if !cmd.revision.trim().is_empty() {
        cmd.revision.trim().to_string()
    } else {
        pack.revision.clone()
    };
    let model_name = if !cmd.model.trim().is_empty() {
        cmd.model.trim().to_string()
    } else {
        pack.model.clone()
    };

    let compiler_mode = cmd
        .mode
        .or_else(|| env_non_empty(&["HANZO_COMPILER_MODE"]))
        .unwrap_or_else(|| "adaptive".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(compiler_mode.as_str(), "adaptive" | "tier2" | "tier3") {
        bail!("unsupported compiler mode '{compiler_mode}' (expected adaptive|tier2|tier3)");
    }
    let augment_paraphrases = cmd.augment_paraphrases
        || env_non_empty(&["HANZO_COMPILER_AUGMENT"])
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"));

    let mut train_examples: Vec<Example> = Vec::new();
    let mut train_cue_positions: Vec<Vec<usize>> = Vec::new();
    let mut train_probes: Vec<(Vec<u32>, String)> = Vec::new();
    let mut target_first_tokens: Vec<u32> = Vec::new();
    let mut facts_compiled = 0usize;
    let mut experiences_compiled = 0usize;

    let mut ingest_text = |text: &str| -> Result<bool> {
        let Some((prompt, answer)) = build_pack_prompt_answer(&project_id, text) else {
            return Ok(false);
        };
        let answer_rendered = if has_chat_tokens {
            format!("{}<|im_end|>", answer.trim())
        } else {
            answer.clone()
        };
        let ans_ids = encode_str(&tok, &answer_rendered)?;
        if ans_ids.is_empty() {
            return Ok(false);
        }
        if let Some(&first_tok) = ans_ids.first() {
            if !target_first_tokens.contains(&first_tok) {
                target_first_tokens.push(first_tok);
            }
        }
        let mut added = false;
        for (vi, view) in augment_prompt_views(&prompt, augment_paraphrases)
            .into_iter()
            .enumerate()
        {
            let prompt_rendered = if has_chat_tokens {
                format_chat_prompt(&view)
            } else {
                view
            };
            let prompt_ids = encode_str(&tok, &prompt_rendered)?;
            if prompt_ids.is_empty() {
                continue;
            }
            let cue_pos = vec![prompt_ids.len().saturating_sub(1)];
            if vi == 0 {
                let expected_decoded = tok
                    .decode(&ans_ids, true)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| answer.trim().to_string());
                train_probes.push((prompt_ids.clone(), expected_decoded));
            }
            let ex = Example::from_turns(&[(prompt_ids, false), (ans_ids.clone(), true)]);
            if ex.learned() > 0 {
                train_examples.push(ex);
                train_cue_positions.push(cue_pos);
                added = true;
            }
        }
        Ok(added)
    };

    for f in pack.facts.iter().filter(|f| f.verified) {
        if ingest_text(&f.text)? {
            facts_compiled += 1;
        }
    }
    for e in pack.experiences.iter().filter(|e| e.verified) {
        if ingest_text(&e.summary)? {
            experiences_compiled += 1;
        }
    }
    if train_examples.is_empty() {
        bail!(
            "compilation pack {} produced zero trainable examples",
            cmd.pack.display()
        );
    }

    let load_pack_bare = || -> Result<Zen7ModelWeights> {
        let mut m: Zen7ModelWeights = if let Some(ref dir) = model_dir {
            let (m, _experts) = load_zen7_safetensors_for_compile(dir, &dev, dtype)?;
            m
        } else {
            let mut paths = vec![gguf.clone().unwrap()];
            if let Some(ref p) = ple_gguf {
                paths.push(p.clone());
            }
            load_zen6_gguf_for_compile(&paths, &dev, dtype)?
        };
        m.set_base_dir(base_dir.clone());
        Ok(m)
    };

    let load_pack_tier3 = || -> Result<(Zen7ModelWeights, hanzo_engine::zen7_lora::Adapter)> {
        let spec = LoraSpec {
            rank,
            alpha,
            layers: layers.clone(),
            attention,
            shared,
            routed: false,
        };
        let training_scope = Training::new(spec, 256, dev.clone())
            .with_linear_attn_out(linear_attn_out)
            .with_moe_gate(moe_gate);
        let mut m: Zen7ModelWeights = if let Some(ref dir) = model_dir {
            let (m, _experts) =
                training_scope.load(|| load_zen7_safetensors_for_compile(dir, &dev, dtype))?;
            m
        } else {
            let mut paths = vec![gguf.clone().unwrap()];
            if let Some(ref p) = ple_gguf {
                paths.push(p.clone());
            }
            training_scope.load(|| load_zen6_gguf_for_compile(&paths, &dev, dtype))?
        };
        m.set_base_dir(base_dir.clone());
        let adapter = training_scope.adapter();
        Ok((m, adapter))
    };

    let unk_id = tok.token_to_id("<unk>");
    let mut anchor_seqs: Vec<Vec<u32>> = Vec::new();
    for prompt in GENERIC_ANCHOR_PROMPTS {
        let rendered = if has_chat_tokens {
            format_chat_prompt(prompt)
        } else {
            prompt.to_string()
        };
        if let Ok(ids) = encode_str(&tok, &rendered) {
            let non_unk = ids
                .iter()
                .filter(|&&id| unk_id.is_none_or(|u| id != u))
                .count();
            if ids.len() >= 2 && non_unk * 2 >= ids.len() {
                anchor_seqs.push(ids);
            }
        }
    }

    std::fs::create_dir_all(&cmd.out_dir)
        .with_context(|| format!("creating compiler output dir {}", cmd.out_dir.display()))?;
    let out_bundle = cmd.out_dir.join("delta.safetensors");

    let mut tier_used = MemoryCompilationTier::Tier3BoundedAutograd
        .as_str()
        .to_string();
    let mut escalated_from_tier2 = false;
    let mut tier2_elapsed_ms: Option<f64> = None;
    let mut tier2_preservation_drift: Option<f64> = None;
    let mut tier2_edit_relative_error: Option<f64> = None;

    let mut tier2_done: Option<(String, Vec<String>, usize, f64)> = None;
    if matches!(compiler_mode.as_str(), "adaptive" | "tier2") {
        let mut bare_model = load_pack_bare()?;
        let export_opts = CompressedDeltaExportOptions {
            encoding,
            parent_base_sha256: Some(base_model_sha256.clone()),
            base_model: Some(model_name.clone()),
            gdn_tiled_v_heads: bare_model.gdn_tiled_v_heads(),
        };
        let t2_cfg = Tier2AlphaEditConfig {
            max_rank: rank,
            ..Tier2AlphaEditConfig::default()
        };
        let woodbury_state = cmd
            .woodbury_state
            .clone()
            .or_else(|| env_non_empty(&["HANZO_WOODBURY_STATE"]).map(PathBuf::from));
        let t2_rep = if let Some(ref wb_path) = woodbury_state {
            let (rep, wb_stats) = solve_tier2_woodbury_incremental(
                &bare_model,
                &train_examples,
                &anchor_seqs,
                wb_path,
                &out_bundle,
                &export_opts,
                &t2_cfg,
            )?;
            eprintln!(
                "[zen7_semantic_compiler compile][woodbury] incremental {} new pos ({} total) algebra={:.3}ms state={}",
                wb_stats.batch_positions,
                wb_stats.total_positions,
                wb_stats.algebra_ms,
                wb_path.display()
            );
            rep
        } else {
            solve_tier2_alphaedit_compressed_delta(
                &bare_model,
                &train_examples,
                &anchor_seqs,
                &out_bundle,
                &export_opts,
                &t2_cfg,
            )?
        };
        tier2_elapsed_ms = Some(t2_rep.elapsed_ms);
        tier2_preservation_drift = Some(t2_rep.preservation_drift);
        tier2_edit_relative_error = Some(t2_rep.edit_relative_error);
        let (outcome, _bdiff, _udiff) = verify_tier2_bundle_nonlinear(
            &mut bare_model,
            &tok,
            &out_bundle,
            &train_probes,
            &anchor_seqs,
            16,
            &dev,
        )?;
        let verdict = TierAcceptanceCriteria::default().evaluate(&outcome);
        eprintln!(
            "[zen7_semantic_compiler compile][tier2] solved {} pos (rank={}, protected={}) in {:.1}ms | rel_err={:.3e} pres_drift={:.3e} | nonlinear recall={:.1}% retention={:.1}% passed={}",
            t2_rep.num_edit_positions,
            t2_rep.effective_rank,
            t2_rep.kept_protected_dims,
            t2_rep.elapsed_ms,
            t2_rep.edit_relative_error,
            t2_rep.preservation_drift,
            outcome.generated_answer_recall * 100.0,
            outcome.control_retention * 100.0,
            verdict.passed,
        );
        if compiler_mode == "tier2" || verdict.passed {
            tier_used = MemoryCompilationTier::Tier2ConstrainedLocalFit
                .as_str()
                .to_string();
            tier2_done = Some((
                t2_rep.export.content_sha256,
                vec![format!("model.{}", t2_rep.module_key)],
                t2_rep.export.file_bytes,
                t2_rep.elapsed_ms / 1000.0,
            ));
        } else {
            escalated_from_tier2 = true;
            eprintln!(
                "[zen7_semantic_compiler compile][tier-policy] Escalating Tier 2 -> Tier 3 (reasons: {:?})",
                verdict.failure_reasons
            );
        }
        drop(bare_model);
    }

    let (
        content_sha256,
        trainable_variable_manifest,
        steps_executed,
        trainable_params,
        bundle_file_bytes,
        train_elapsed_seconds,
    ) = if let Some((sha, manifest, file_bytes, elapsed_s)) = tier2_done {
        (sha, manifest, 0usize, 0usize, file_bytes, elapsed_s)
    } else {
        let (model, adapter) = load_pack_tier3()?;
        let export_opts = CompressedDeltaExportOptions {
            encoding,
            parent_base_sha256: Some(base_model_sha256.clone()),
            base_model: Some(model_name.clone()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let mut anchors: Vec<AnchorExample> = Vec::new();
        for ids in &anchor_seqs {
            if let Ok(anchor) = AnchorExample::capture(&model, ids.clone(), 1.0, &dev) {
                anchors.push(anchor);
            }
        }
        let train_cfg = TrainConfig {
            schedule: Schedule {
                peak: lr,
                floor: lr * 0.1,
                warmup: (steps / 4).max(1).min(steps),
                total: steps,
            },
            clip: 1.0,
            weight_decay: 0.01,
            checkpoint: true,
        };
        let mut trainer = Trainer::new(&model, adapter.clone(), train_cfg)?;
        let comp_weights = CompositeWeights {
            lambda_p: if anchors.is_empty() { 0.0 } else { 0.1 },
            lambda_i: 1e-3,
            lambda_r: if anchors.is_empty() { 0.0 } else { 0.05 },
            lambda_q: 0.05,
            quant_encoding: encoding,
        };

        let t_train = Instant::now();
        let bs = 4usize.min(train_examples.len()).max(1);
        let mut cursor = 0usize;
        let mut actual_steps = 0usize;
        for step_idx in 0..steps {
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
            actual_steps = step_idx + 1;
            if step_idx == 0 || step_idx + 1 == steps {
                eprintln!(
                    "[zen7_semantic_compiler compile] step {}/{}: total={:.4} ans={:.4} pres={:.4} quant={:.5} gnorm={:.3}",
                    step_idx + 1,
                    steps,
                    st.total_loss,
                    st.loss_answer,
                    st.loss_preservation,
                    st.loss_quantization,
                    st.grad_norm
                );
            }
            if compiler_mode == "adaptive" && actual_steps >= 4 && st.loss_answer <= 0.05 {
                eprintln!(
                    "[zen7_semantic_compiler compile][early-stop] Halting Tier 3 at step {}/{} (ans={:.4})",
                    actual_steps, steps, st.loss_answer
                );
                break;
            }
        }
        let train_elapsed_seconds = t_train.elapsed().as_secs_f64();
        let report = export_lora_to_compressed_delta_bundle(&adapter, &out_bundle, &export_opts)?;

        let mut trainable_variable_manifest: Vec<String> = adapter
            .modules
            .keys()
            .filter(|k| !report.skipped_modules.iter().any(|s| s == *k))
            .map(|k| format!("model.{k}"))
            .collect();
        trainable_variable_manifest.sort();
        (
            report.content_sha256,
            trainable_variable_manifest,
            actual_steps,
            adapter.trainable_params(),
            report.file_bytes,
            train_elapsed_seconds,
        )
    };

    let encoding_label = match encoding {
        FactorEncoding::Int8PerRow => "int8_per_row",
        FactorEncoding::Bf16 => "bf16",
        FactorEncoding::Fp8E4M3PerRow => "fp8_e4m3_per_row",
    };

    let receipt = GenCompilerReceipt {
        compiler_id: "zen7_semantic_compiler".to_string(),
        model: model_name,
        artifact_kind: "compressed_delta_bundle".to_string(),
        base_model_sha256,
        tokenizer_sha256,
        content_sha256,
        encoding: encoding_label.to_string(),
        trainable_variable_manifest,
        compressed_delta_path: "delta.safetensors".to_string(),
        namespace,
        project_id,
        revision,
        facts_compiled,
        experiences_compiled,
        train_examples: train_examples.len(),
        steps: steps_executed,
        trainable_params,
        bundle_file_bytes,
        train_elapsed_seconds,
        compiler_mode,
        tier_used,
        escalated_from_tier2,
        tier2_elapsed_ms,
        tier2_preservation_drift,
        tier2_edit_relative_error,
    };

    let receipt_path = cmd.out_dir.join("compiler_receipt.json");
    std::fs::write(&receipt_path, serde_json::to_string_pretty(&receipt)?)
        .with_context(|| format!("writing {}", receipt_path.display()))?;
    Ok(())
}
