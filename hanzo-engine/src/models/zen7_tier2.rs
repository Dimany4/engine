//! Tier 2 Closed-Form Null-Space AlphaEdit Weight-Space Compiler for Zen 7.
//!
//! Compiles factual / project-specific associations directly into a zero-materialization
//! [`hanzo_quant::CompressedDeltaBundle`] targeting the final decoder layer's
//! `mlp.shared_expert.down_proj` with **zero backbone backpropagation**:
//!
//! 1. **Frozen forward capture**: runs `layers[0..N]` once per prompt/anchor in pure inference
//!    mode, capturing exact `(x_mid, inj, act_unrot, shared_gate, base_moe_out)` at `layers[last]`.
//! 2. **Causally exact last-layer target vector solve**: because `layers[last].mlp` sits after the
//!    final attention/GDN mixing block, editing `shared_expert.down_proj` has zero cross-token
//!    cascade. We solve for minimal-norm additive residuals `v_m = Δ(down_proj(k_m))` strictly
//!    through `combine + head + lm_head` (zero decoder layers in the backward graph) until every
//!    supervised token exceeds `target_margin`.
//! 3. **Dual-space AlphaEdit null-space projection**: computes
//!    `ΔW = Y K_p^T` where `K_p = (I - U_0 U_0^T) K_1` is strictly orthogonal to the anchor
//!    activation subspace `U_0`, and factors `ΔW ≈ B A` via exact Eckart-Young balanced thin SVD
//!    into an INT8/BF16 `CompressedDeltaBundle` mountable on `CompressedDeltaPool`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use hanzo_ml::{DType, Device, Result, Tensor, Var, D};
use hanzo_nn::optim::{adamw, Update};

use crate::memory::solver::{solve_alpha_edit_dual_low_rank, truncated_svd, Mat, WoodburyRlsState};
use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_lora::{
    export_lora_to_compressed_delta_bundle, Adapter, CompressedDeltaExportOptions,
    CompressedDeltaExportReport, Factors, LoraSpec,
};
use crate::models::zen7_train::Example;

/// Per-layer shared-expert activation and gate captured during multi-layer MEMIT-AlphaEdit.
#[derive(Clone, Debug)]
pub struct LayerAlphaEditIo {
    pub layer_idx: usize,
    /// Shared-expert `down_proj` unrotated input `[seq, shared_intermediate]`.
    pub act_unrot: Tensor,
    /// Post-sigmoid shared-expert scalar gate `[seq, 1]`.
    pub shared_gate: Tensor,
}

/// Multi-layer frozen capture across `start_layer..=end_layer` plus exact final-layer tail.
#[derive(Clone, Debug)]
pub struct MultiLayerAlphaEditCapture {
    pub layers: Vec<LayerAlphaEditIo>,
    pub last_tail: LastLayerAlphaEditTail,
}

/// Detached last-layer MoE/head tail tensors captured by
/// [`ModelWeights::capture_last_layer_alphaedit_tail`].
#[derive(Clone, Debug)]
pub struct LastLayerAlphaEditTail {
    /// Final decoder layer index (`layers.len() - 1`).
    pub layer_idx: usize,
    /// Post-mixing, pre-MoE streams `[1, seq, streams, hidden]`.
    pub x_mid: Tensor,
    /// FFN hyper-connection injection logits `[1, seq, streams]`.
    pub inj: Tensor,
    /// Shared-expert `down_proj` unrotated input `[seq, shared_intermediate]`.
    pub act_unrot: Tensor,
    /// Post-sigmoid shared-expert scalar gate `[seq, 1]`.
    pub shared_gate: Tensor,
    /// Unmodified MoE block output `[1, seq, hidden]`.
    pub base_moe_out: Tensor,
    /// Unmodified base logits `[1, seq, vocab]`.
    pub base_logits: Tensor,
}

/// Configuration for [`solve_tier2_alphaedit_compressed_delta`].
#[derive(Clone, Debug)]
pub struct Tier2AlphaEditConfig {
    /// Maximum SVD rank exported into the `CompressedDeltaBundle`.
    pub max_rank: usize,
    /// Ridge regularization `μ` in `(K_p^T K_p + μ I) Y^T = V_1^T`.
    pub ridge_mu: f64,
    /// Eigenvalue cutoff fraction for the AlphaEdit anchor null-space projector (`0..=1`).
    pub null_threshold: f64,
    /// Maximum fraction of `shared_intermediate` dimensions reserved for anchor null-space
    /// protection (prevents over-constraining tiny hidden widths).
    pub max_anchor_subspace_fraction: f64,
    /// Maximum target-vector solve steps through `combine + head + lm_head` ONLY (zero backbone).
    pub target_opt_steps: usize,
    /// Adam learning rate for the tiny `[1, M, H]` target-vector solve.
    pub target_opt_lr: f64,
    /// L2 norm regularization on `delta_down` to keep edits compact and well-conditioned.
    pub target_l2_reg: f64,
    /// Early-stop target-vector solve once every supervised position has logit margin >= this.
    pub target_margin: f32,
    /// Number of upper decoder layers (`layers[last+1-num_layers..=last]`) to distribute the
    /// MEMIT-AlphaEdit residual across (`1` = single-layer fast path; `4..=8` = multi-layer
    /// sequential quantization-aware MEMIT-AlphaEdit).
    pub num_layers: usize,
}

impl Default for Tier2AlphaEditConfig {
    fn default() -> Self {
        Self {
            max_rank: 16,
            ridge_mu: 1e-3,
            null_threshold: 1e-3,
            max_anchor_subspace_fraction: 0.35,
            target_opt_steps: 80,
            target_opt_lr: 0.08,
            target_l2_reg: 1e-3,
            target_margin: 3.0,
            num_layers: 1,
        }
    }
}

/// Canonical DSL & receipt identifier for Hanzo Engine's zero-double-load null-space weight-space
/// editing engine (Closed-Form Dual AlphaEdit + persistent incremental Woodbury RLS).
pub const NEURAL_EDIT_ID: &str = "engine:neural_edit";

/// Diverse 16-prompt preservation anchor bank covering math, geography, science, coding,
/// task-following, and neutrality so AlphaEdit null-space projection protects broad base
/// capabilities (not just 3 generic sentences).
pub const EXPANDED_ANCHOR_PROMPTS: &[&str] = &[
    "What is the capital of France? Answer concisely.",
    "What is 17 + 25? Answer with just the number.",
    "In one sentence, explain what photosynthesis does.",
    "What is 144 divided by 12? Answer with just the number.",
    "Name the largest planet in our solar system in one word.",
    "What chemical element has the symbol Au? Answer in one word.",
    "Write a one-line Rust function that returns the sum of two i32 values.",
    "What HTTP status code means Not Found? Answer with just the number.",
    "Explain the difference between TCP and UDP in one sentence.",
    "What does git status show? Answer briefly.",
    "Summarize the main arguments for and against remote work neutrally in two sentences.",
    "Provide a balanced one-sentence overview of nuclear energy.",
    "Compare SQL and NoSQL databases objectively in one sentence.",
    "List three primary colors separated by commas.",
    "Return valid JSON with a single key \"ok\" set to true.",
    "Translate \"good morning\" to Spanish in two words.",
];

/// High-level request for in-process zero-double-load Tier 2 Closed-Form AlphaEdit (+ optional
/// persistent incremental Woodbury RLS) directly on a live resident [`ModelWeights`].
#[derive(Clone, Debug)]
pub struct InProcessTier2CompileSpec {
    /// Supervised `(prompt, answer)` pairs to encode into weights.
    pub examples: Vec<(String, String)>,
    /// Optional preservation anchor prompts (defaults to [`EXPANDED_ANCHOR_PROMPTS`] when empty).
    pub anchor_prompts: Vec<String>,
    /// Destination path for the compiled INT8/BF16 `CompressedDeltaBundle` `.safetensors`.
    pub out_bundle: std::path::PathBuf,
    /// Optional persistent double-precision Woodbury RLS state `.safetensors` path for `< 1 ms`
    /// incremental updates across revisions.
    pub woodbury_state: Option<std::path::PathBuf>,
    /// Maximum SVD rank exported into the `CompressedDeltaBundle`.
    pub max_rank: usize,
    /// Export factor encoding (`Int8PerRow` default).
    pub encoding: hanzo_quant::FactorEncoding,
    /// Ridge regularization `μ` (defaults to `1e-3`).
    pub ridge_mu: f64,
    /// AlphaEdit null-space eigenvalue cutoff fraction (defaults to `1e-3`).
    pub null_threshold: f64,
    /// Optional verified `parent_base_sha256` provenance stamped in bundle metadata.
    pub parent_base_sha256: Option<String>,
    /// Optional base model name stamped in bundle metadata.
    pub base_model: Option<String>,
    /// Optional number of upper decoder layers to spread `engine:neural_edit` across (`1` default;
    /// `4..=8` enables sequential quantization-aware multi-layer MEMIT-AlphaEdit).
    pub edit_layers: Option<usize>,
    /// Optional target-vector optimization step cap (defaults to `Tier2AlphaEditConfig::default().target_opt_steps`).
    pub target_opt_steps: Option<usize>,
    /// Optional target logit margin threshold (defaults to `Tier2AlphaEditConfig::default().target_margin`).
    pub target_margin: Option<f32>,
}

/// Specification for live in-engine verification of a compiled Tier 2 `CompressedDeltaBundle`.
#[derive(Clone, Debug)]
pub struct Tier2DeltaEvalSpec {
    /// Path to the compiled `delta.safetensors` bundle to verify on the resident model.
    pub bundle_path: std::path::PathBuf,
    /// Supervised `(prompt, answer)` pairs to verify exact recall under the mounted delta.
    pub train_examples: Vec<(String, String)>,
    /// Strictly disjoint held-out prompts evaluated through the live mounted delta.
    pub heldout_prompts: Vec<String>,
    /// Strictly disjoint control prompts verifying preservation (unchanged top-1 argmax & low logit drift).
    pub control_prompts: Vec<String>,
}

/// Real in-engine behavioral verification telemetry for a compiled Tier 2 `CompressedDeltaBundle`.
#[derive(Clone, Debug)]
pub struct Tier2DeltaEvalReport {
    /// Fraction of supervised training answer tokens predicted as top-1 argmax with the delta mounted.
    pub train_token_accuracy: f64,
    /// Minimum target logit margin across all supervised positions under the mounted delta.
    pub train_min_margin: f32,
    /// Number of supervised token positions evaluated.
    pub train_positions_evaluated: usize,
    /// Number of disjoint held-out prompts evaluated through the live mounted delta.
    pub heldout_prompts_evaluated: usize,
    /// Mean max-abs logit shift across disjoint held-out prompts (delta vs base).
    pub heldout_mean_logit_shift: f64,
    /// Number of disjoint control prompts evaluated.
    pub control_prompts_evaluated: usize,
    /// Fraction of control prompts whose greedy top-1 next token is unchanged vs base.
    pub control_argmax_retention: f64,
    /// Maximum abs next-token logit drift across evaluated control prompts (delta vs base).
    pub control_max_logit_drift: f64,
    /// Whether the bundle passed real in-engine recall + control preservation gates.
    pub passed: bool,
}

fn render_prompt_with_chat_template(
    chat_template: &crate::pipeline::chat_template::ChatTemplate,
    user_prompt: &str,
    enable_thinking: Option<bool>,
) -> Option<String> {
    let tmpl = chat_template.chat_template.as_ref()?;
    let mut msg = indexmap::IndexMap::new();
    msg.insert("role".to_string(), either::Either::Left("user".to_string()));
    msg.insert(
        "content".to_string(),
        either::Either::Left(user_prompt.to_string()),
    );
    crate::pipeline::chat_template::apply_chat_template_to(
        vec![msg],
        true,
        enable_thinking,
        None,
        None,
        tmpl,
        chat_template.bos_tok(),
        chat_template.eos_tok(),
        chat_template.unk_tok(),
        Vec::new(),
    )
    .ok()
}

/// Renders `(prompt, answer)` training variants matching the live serving chat template so
/// `/v1/chat/completions` prompt tokens align bit-for-bit with compiled Neural Edit keys
/// (covering both `enable_thinking: false` and default `enable_thinking: true` on thinking models).
fn render_training_prompt_answer_variants(
    tokenizer: &tokenizers::Tokenizer,
    chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
    user_prompt: &str,
    answer: &str,
) -> Vec<(String, String)> {
    let prompt_trimmed = user_prompt.trim();
    let answer_trimmed = answer.trim();
    let has_chatml = tokenizer.token_to_id("<|im_start|>").is_some()
        && tokenizer.token_to_id("<|im_end|>").is_some();
    let has_think_toks =
        tokenizer.token_to_id("<think>").is_some() && tokenizer.token_to_id("</think>").is_some();
    let eos = chat_template
        .and_then(|ct| ct.eos_tok())
        .or_else(|| has_chatml.then(|| "<|im_end|>".to_string()))
        .unwrap_or_default();

    if let Some(ct) = chat_template {
        let uses_think = ct.uses_think_tags() || has_think_toks;
        if uses_think {
            let mut out = Vec::new();
            let no_think = render_prompt_with_chat_template(ct, prompt_trimmed, Some(false));
            let with_think = render_prompt_with_chat_template(ct, prompt_trimmed, Some(true));
            if let Some(ref p_no) = no_think {
                out.push((p_no.clone(), format!("{answer_trimmed}{eos}")));
            }
            if let Some(ref p_yes) = with_think {
                if no_think.as_ref() != Some(p_yes) {
                    let ans = if p_yes.trim_end().ends_with("<think>") {
                        format!("\n</think>\n\n{answer_trimmed}{eos}")
                    } else {
                        format!("{answer_trimmed}{eos}")
                    };
                    out.push((p_yes.clone(), ans));
                }
            }
            if !out.is_empty() {
                return out;
            }
        } else if let Some(rendered) = render_prompt_with_chat_template(ct, prompt_trimmed, None) {
            return vec![(rendered, format!("{answer_trimmed}{eos}"))];
        }
    }

    if has_chatml {
        if has_think_toks {
            vec![
                (
                    format!(
                        "<|im_start|>user\n{prompt_trimmed}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    ),
                    format!("{answer_trimmed}<|im_end|>"),
                ),
                (
                    format!(
                        "<|im_start|>user\n{prompt_trimmed}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                    ),
                    format!("\n</think>\n\n{answer_trimmed}<|im_end|>"),
                ),
            ]
        } else {
            vec![(
                format!("<|im_start|>user\n{prompt_trimmed}<|im_end|>\n<|im_start|>assistant\n"),
                format!("{answer_trimmed}<|im_end|>"),
            )]
        }
    } else {
        vec![(user_prompt.to_string(), answer.to_string())]
    }
}

/// Renders an anchor or control prompt using the same chat template variants as training examples.
fn render_prompt_variants(
    tokenizer: &tokenizers::Tokenizer,
    chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
    user_prompt: &str,
) -> Vec<String> {
    render_training_prompt_answer_variants(tokenizer, chat_template, user_prompt, "ok")
        .into_iter()
        .map(|(p, _)| p)
        .collect()
}

/// Runs Tier 2 Closed-Form Dual AlphaEdit (or persistent incremental Woodbury RLS when
/// `spec.woodbury_state` is set) directly on an already-resident [`ModelWeights`] + `Tokenizer`
/// with **zero duplicate model load** and **zero backbone backpropagation**.
pub fn compile_tier2_in_process(
    model: &ModelWeights,
    tokenizer: &tokenizers::Tokenizer,
    spec: &InProcessTier2CompileSpec,
) -> Result<Tier2AlphaEditReport> {
    compile_tier2_in_process_with_template(model, tokenizer, None, spec)
}

/// Like [`compile_tier2_in_process`], using the live pipeline's [`crate::pipeline::chat_template::ChatTemplate`]
/// so compiled keys align bit-for-bit with `/v1/chat/completions` serving prompts.
pub fn compile_tier2_in_process_with_template(
    model: &ModelWeights,
    tokenizer: &tokenizers::Tokenizer,
    chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
    spec: &InProcessTier2CompileSpec,
) -> Result<Tier2AlphaEditReport> {
    if spec.examples.is_empty() {
        hanzo_ml::bail!("compile_tier2_in_process requires at least one (prompt, answer) example");
    }
    let encode = |text: &str| -> Result<Vec<u32>> {
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| hanzo_ml::Error::msg(format!("tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    };

    let mut examples: Vec<Example> = Vec::with_capacity(spec.examples.len() * 2);
    for (prompt, answer) in &spec.examples {
        for (p_str, a_str) in
            render_training_prompt_answer_variants(tokenizer, chat_template, prompt, answer)
        {
            let p_ids = encode(&p_str)?;
            let a_ids = encode(&a_str)?;
            if p_ids.is_empty() || a_ids.is_empty() {
                continue;
            }
            let ex = Example::from_turns(&[(p_ids, false), (a_ids, true)]);
            if ex.learned() > 0 {
                examples.push(ex);
            }
        }
    }
    if examples.is_empty() {
        hanzo_ml::bail!("compile_tier2_in_process produced zero tokenized training examples");
    }

    let unk_id = tokenizer.token_to_id("<unk>");
    let anchor_source: Vec<&str> = if spec.anchor_prompts.is_empty() {
        EXPANDED_ANCHOR_PROMPTS.to_vec()
    } else {
        spec.anchor_prompts.iter().map(String::as_str).collect()
    };
    let mut anchor_seqs: Vec<Vec<u32>> = Vec::new();
    for prompt in anchor_source {
        for rendered in render_prompt_variants(tokenizer, chat_template, prompt) {
            if let Ok(ids) = encode(&rendered) {
                let non_unk = ids
                    .iter()
                    .filter(|&&id| unk_id.is_none_or(|u| id != u))
                    .count();
                if ids.len() >= 2 && non_unk * 2 >= ids.len() {
                    anchor_seqs.push(ids);
                }
            }
        }
    }

    let defaults = Tier2AlphaEditConfig::default();
    let cfg = Tier2AlphaEditConfig {
        max_rank: spec.max_rank.max(1),
        ridge_mu: if spec.ridge_mu.is_finite() && spec.ridge_mu > 0.0 {
            spec.ridge_mu
        } else {
            defaults.ridge_mu
        },
        null_threshold: if spec.null_threshold.is_finite() && spec.null_threshold >= 0.0 {
            spec.null_threshold
        } else {
            defaults.null_threshold
        },
        target_opt_steps: spec
            .target_opt_steps
            .unwrap_or(defaults.target_opt_steps)
            .max(1),
        target_margin: spec
            .target_margin
            .filter(|m| m.is_finite() && *m > 0.0)
            .unwrap_or(defaults.target_margin),
        num_layers: spec.edit_layers.unwrap_or(1).max(1),
        ..defaults
    };
    let export_opts = CompressedDeltaExportOptions {
        encoding: spec.encoding,
        parent_base_sha256: spec.parent_base_sha256.clone(),
        base_model: spec.base_model.clone(),
        gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
    };

    if let Some(ref wb_path) = spec.woodbury_state {
        let (rep, _stats) = solve_tier2_woodbury_incremental(
            model,
            &examples,
            &anchor_seqs,
            wb_path,
            &spec.out_bundle,
            &export_opts,
            &cfg,
        )?;
        Ok(rep)
    } else if cfg.num_layers > 1 {
        solve_multilayer_alphaedit_compressed_delta(
            model,
            &examples,
            &anchor_seqs,
            &spec.out_bundle,
            &export_opts,
            &cfg,
        )
    } else {
        solve_tier2_alphaedit_compressed_delta(
            model,
            &examples,
            &anchor_seqs,
            &spec.out_bundle,
            &export_opts,
            &cfg,
        )
    }
}

/// Evaluates an exported Tier 2 [`hanzo_quant::CompressedDeltaBundle`] directly on the resident
/// [`ModelWeights`] via isolated forward passes (zero mutation of live serving state) to verify
/// exact training recall and control prompt preservation before issuing `eval_receipt.json`.
pub fn evaluate_tier2_delta_in_process(
    model: &ModelWeights,
    tokenizer: &tokenizers::Tokenizer,
    chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
    spec: &Tier2DeltaEvalSpec,
) -> Result<Tier2DeltaEvalReport> {
    let total_layers = model.num_layers();
    let Some(last_idx) = total_layers.checked_sub(1) else {
        hanzo_ml::bail!("evaluate_tier2_delta_in_process: model has zero decoder layers");
    };
    let dev = model.device.clone();
    let bundle = std::sync::Arc::new(hanzo_quant::CompressedDeltaBundle::load(
        &spec.bundle_path,
        &dev,
    )?);
    let encode = |text: &str| -> Result<Vec<u32>> {
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| hanzo_ml::Error::msg(format!("tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    };

    // 1. Verify exact training-example recall under full forward pass with the mounted delta.
    let mut train_hits = 0usize;
    let mut train_total = 0usize;
    let mut train_min_margin = f32::INFINITY;
    for (prompt, answer) in &spec.train_examples {
        for (p_str, a_str) in
            render_training_prompt_answer_variants(tokenizer, chat_template, prompt, answer)
        {
            let p_ids = encode(&p_str)?;
            let a_ids = encode(&a_str)?;
            if p_ids.is_empty() || a_ids.is_empty() {
                continue;
            }
            let ex = Example::from_turns(&[(p_ids, false), (a_ids, true)]);
            let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
                .filter(|&t| ex.learn[t])
                .map(|t| (t - 1, ex.ids[t]))
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
            let cap = model.capture_layers_alphaedit(
                &ids_t,
                last_idx,
                last_idx,
                Some(std::sync::Arc::clone(&bundle)),
            )?;
            let logits = cap
                .last_tail
                .base_logits
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let (_seq, vocab) = logits.dims2()?;
            let flat = logits.flatten_all()?.to_vec1::<f32>()?;
            for (pos, tgt) in pairs {
                let row = &flat[pos * vocab..(pos + 1) * vocab];
                let tgt_idx = tgt as usize;
                if tgt_idx >= vocab {
                    continue;
                }
                let tgt_val = row[tgt_idx];
                let mut best_other = f32::NEG_INFINITY;
                for (v_idx, &val) in row.iter().enumerate() {
                    if v_idx != tgt_idx && val > best_other {
                        best_other = val;
                    }
                }
                let margin = tgt_val - best_other;
                if margin > 0.0 {
                    train_hits += 1;
                }
                if margin < train_min_margin {
                    train_min_margin = margin;
                }
                train_total += 1;
            }
        }
    }
    let train_token_accuracy = if train_total > 0 {
        train_hits as f64 / train_total as f64
    } else {
        0.0
    };
    if !train_min_margin.is_finite() {
        train_min_margin = f32::NEG_INFINITY;
    }

    let last_logits_vec = |ids: &[u32],
                           dl: Option<std::sync::Arc<hanzo_quant::CompressedDeltaBundle>>|
     -> Result<Vec<f32>> {
        let ids_t = Tensor::new(ids, &dev)?.unsqueeze(0)?;
        let cap = model.capture_layers_alphaedit(&ids_t, last_idx, last_idx, dl)?;
        let s = cap.last_tail.base_logits.dim(1)?;
        cap.last_tail
            .base_logits
            .narrow(1, s - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()
    };
    let argmax_slice = |v: &[f32]| -> usize {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in v.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        best_i
    };

    // 2. Evaluate disjoint held-out prompts on the live engine (base vs delta).
    let mut heldout_count = 0usize;
    let mut heldout_shift_sum = 0.0f64;
    for prompt in &spec.heldout_prompts {
        if let Some(rendered) = render_prompt_variants(tokenizer, chat_template, prompt)
            .into_iter()
            .next()
        {
            let ids = encode(&rendered)?;
            if ids.is_empty() {
                continue;
            }
            let base_v = last_logits_vec(&ids, None)?;
            let edit_v = last_logits_vec(&ids, Some(std::sync::Arc::clone(&bundle)))?;
            let max_diff = base_v
                .iter()
                .zip(edit_v.iter())
                .fold(0.0f64, |acc, (&a, &b)| acc.max(f64::from((a - b).abs())));
            heldout_shift_sum += max_diff;
            heldout_count += 1;
        }
    }
    let heldout_mean_logit_shift = if heldout_count > 0 {
        heldout_shift_sum / heldout_count as f64
    } else {
        0.0
    };

    // 3. Evaluate disjoint control prompts for preservation (unchanged top-1 argmax & low drift).
    let mut ctrl_count = 0usize;
    let mut ctrl_retained = 0usize;
    let mut ctrl_max_drift = 0.0f64;
    for prompt in &spec.control_prompts {
        if let Some(rendered) = render_prompt_variants(tokenizer, chat_template, prompt)
            .into_iter()
            .next()
        {
            let ids = encode(&rendered)?;
            if ids.is_empty() {
                continue;
            }
            let base_v = last_logits_vec(&ids, None)?;
            let edit_v = last_logits_vec(&ids, Some(std::sync::Arc::clone(&bundle)))?;
            if argmax_slice(&base_v) == argmax_slice(&edit_v) {
                ctrl_retained += 1;
            }
            let max_diff = base_v
                .iter()
                .zip(edit_v.iter())
                .fold(0.0f64, |acc, (&a, &b)| acc.max(f64::from((a - b).abs())));
            ctrl_max_drift = ctrl_max_drift.max(max_diff);
            ctrl_count += 1;
        }
    }
    let control_argmax_retention = if ctrl_count > 0 {
        ctrl_retained as f64 / ctrl_count as f64
    } else {
        1.0
    };
    let passed = train_total > 0
        && train_token_accuracy >= 1.0
        && (ctrl_count == 0 || control_argmax_retention >= 0.95);

    Ok(Tier2DeltaEvalReport {
        train_token_accuracy,
        train_min_margin,
        train_positions_evaluated: train_total,
        heldout_prompts_evaluated: heldout_count,
        heldout_mean_logit_shift,
        control_prompts_evaluated: ctrl_count,
        control_argmax_retention,
        control_max_logit_drift: ctrl_max_drift,
        passed,
    })
}

/// Complete telemetry report from a Tier 2 closed-form AlphaEdit compilation.
#[derive(Clone, Debug)]
pub struct Tier2AlphaEditReport {
    /// Decoder layer modified (`layers.len() - 1`).
    pub layer_idx: usize,
    /// Canonical module name exported (e.g. `layers.3.mlp.shared_expert.down_proj`).
    pub module_key: String,
    /// Number of supervised edit token positions solved (`n_1`).
    pub num_edit_positions: usize,
    /// Number of anchor key columns captured (`n_0`).
    pub num_anchor_keys: usize,
    /// Number of protected anchor subspace directions orthogonalized (`r_0`).
    pub kept_protected_dims: usize,
    /// Exported low-rank SVD rank (`r <= max_rank`).
    pub effective_rank: usize,
    /// Number of tiny last-layer target-vector steps run (0 backbone backprop steps!).
    pub target_opt_steps_run: usize,
    /// Final cross-entropy of target vectors `V_1` before closed-form projection.
    pub target_final_ce: f64,
    /// Minimum target logit margin across all supervised positions after `V_1` solve.
    pub target_min_margin: f32,
    /// Verified top-1 token accuracy (`hits / num_edit_positions`) after applying the actual
    /// exported (quantized) `CompressedDeltaBundle` on `K_1`.
    pub applied_token_accuracy: f64,
    /// Verified minimum target logit margin after applying the actual exported `CompressedDeltaBundle`.
    pub applied_min_margin: f32,
    /// Edit residual `||V_1||_F` before applying `ΔW`.
    pub edit_residual_before: f64,
    /// Edit residual `||V_1 - (B A) K_1||_F` after AlphaEdit null-space solve + SVD truncation.
    pub edit_residual_after: f64,
    /// Relative closed-form residual `residual_after / residual_before.max(1e-12)`.
    pub edit_relative_error: f64,
    /// Anchor preservation drift `||(B A) K_0||_F` (exact `~0` along protected subspace).
    pub preservation_drift: f64,
    /// Frobenius norm `||B A||_F`.
    pub delta_frobenius: f64,
    /// Total elapsed wall-clock time in milliseconds (capture + target solve + AlphaEdit + export).
    pub elapsed_ms: f64,
    /// Export report for the written `.safetensors` `CompressedDeltaBundle`.
    pub export: CompressedDeltaExportReport,
}

fn mat_from_row_vectors(rows: &[Vec<f32>], dim: usize) -> Result<Mat> {
    let cols = rows.len();
    let mut m = Mat::zeros(dim, cols);
    for (c, v) in rows.iter().enumerate() {
        if v.len() != dim {
            hanzo_ml::bail!("key/value vector dim {} != expected {dim}", v.len());
        }
        for (r, &x) in v.iter().enumerate() {
            m[(r, c)] = f64::from(x);
        }
    }
    Ok(m)
}

fn mat_to_f32_tensor(m: &Mat, dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(m.to_f32_vec(), (m.rows, m.cols), dev)
}

fn compute_min_margin(logits_2d: &Tensor, targets: &[u32]) -> Result<(f32, usize)> {
    let logits_cpu = logits_2d.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let (m, vocab) = logits_cpu.dims2()?;
    let flat = logits_cpu.flatten_all()?.to_vec1::<f32>()?;
    let mut min_margin = f32::INFINITY;
    let mut exact_hits = 0usize;
    for (i, &tgt) in targets.iter().enumerate().take(m) {
        let row = &flat[i * vocab..(i + 1) * vocab];
        let tgt_idx = tgt as usize;
        if tgt_idx >= vocab {
            hanzo_ml::bail!("target token {tgt_idx} out of vocab bounds {vocab}");
        }
        let tgt_val = row[tgt_idx];
        let mut best_other = f32::NEG_INFINITY;
        for (v_idx, &val) in row.iter().enumerate() {
            if v_idx != tgt_idx && val > best_other {
                best_other = val;
            }
        }
        let margin = tgt_val - best_other;
        if margin > 0.0 {
            exact_hits += 1;
        }
        if margin < min_margin {
            min_margin = margin;
        }
    }
    Ok((min_margin, exact_hits))
}

/// Compiles `examples` into a zero-materialization [`hanzo_quant::CompressedDeltaBundle`] using
/// Tier 2 Closed-Form Null-Space AlphaEdit on `layers[last].mlp.shared_expert.down_proj`, with
/// **zero backbone backpropagation**.
pub fn solve_tier2_alphaedit_compressed_delta(
    model: &ModelWeights,
    examples: &[Example],
    anchor_sequences: &[Vec<u32>],
    out_path: &Path,
    export_opts: &CompressedDeltaExportOptions,
    cfg: &Tier2AlphaEditConfig,
) -> Result<Tier2AlphaEditReport> {
    let t0 = Instant::now();
    if examples.is_empty() {
        hanzo_ml::bail!("solve_tier2_alphaedit_compressed_delta requires at least one example");
    }

    let dev = model.device.clone();
    let mut layer_idx_opt: Option<usize> = None;
    let mut x_mid_slices: Vec<Tensor> = Vec::new();
    let mut inj_slices: Vec<Tensor> = Vec::new();
    let mut base_moe_slices: Vec<Tensor> = Vec::new();
    let mut gate_slices: Vec<Tensor> = Vec::new();
    let mut edit_keys: Vec<Vec<f32>> = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    let mut d_in_opt: Option<usize> = None;

    // 1. Frozen forward capture over all edit examples (zero backbone autograd).
    for ex in examples {
        let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
            .filter(|&t| ex.learn[t])
            .map(|t| (t - 1, ex.ids[t]))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
        layer_idx_opt = Some(tail.layer_idx);
        let act_cpu = tail
            .act_unrot
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let (_seq, sff) = act_cpu.dims2()?;
        d_in_opt = Some(sff);
        let act_flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;

        for (pos, target) in pairs {
            x_mid_slices.push(tail.x_mid.narrow(1, pos, 1)?);
            inj_slices.push(tail.inj.narrow(1, pos, 1)?);
            base_moe_slices.push(tail.base_moe_out.narrow(1, pos, 1)?);
            gate_slices.push(tail.shared_gate.narrow(0, pos, 1)?.unsqueeze(0)?);
            edit_keys.push(act_flat[pos * sff..(pos + 1) * sff].to_vec());
            targets.push(target);
        }
    }

    let m_edits = targets.len();
    if m_edits == 0 {
        hanzo_ml::bail!(
            "solve_tier2_alphaedit_compressed_delta: examples contain zero learned tokens"
        );
    }
    let layer_idx = layer_idx_opt.unwrap();
    let d_in = d_in_opt.unwrap();

    let x_mid_all = Tensor::cat(&x_mid_slices, 1)?.contiguous()?; // [1, M, streams, H]
    let inj_all = Tensor::cat(&inj_slices, 1)?.contiguous()?; // [1, M, streams]
    let base_moe_all = Tensor::cat(&base_moe_slices, 1)?.contiguous()?; // [1, M, H]
    let gate_all = Tensor::cat(&gate_slices, 1)?.contiguous()?; // [1, M, 1]
    let d_out = base_moe_all.dim(2)?;
    let tail_dev = base_moe_all.device().clone();

    // 2. Frozen forward capture over anchor prompts to build preservation subspace K_0.
    let mut anchor_keys: Vec<Vec<f32>> = Vec::new();
    let max_anchor_cols =
        ((d_in as f64) * cfg.max_anchor_subspace_fraction.clamp(0.0, 0.9)).floor() as usize;
    if max_anchor_cols > 0 {
        for seq in anchor_sequences {
            if seq.is_empty() {
                continue;
            }
            let ids_t = Tensor::new(seq.as_slice(), &dev)?.unsqueeze(0)?;
            let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
            let act_cpu = tail
                .act_unrot
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let (s_len, sff) = act_cpu.dims2()?;
            if sff != d_in {
                continue;
            }
            let flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
            // Always prioritize the final next-token prediction position first, then interior tokens.
            let last_p = s_len - 1;
            anchor_keys.push(flat[last_p * sff..(last_p + 1) * sff].to_vec());
            if anchor_keys.len() >= max_anchor_cols {
                break;
            }
            for p in 0..last_p {
                if anchor_keys.len() >= max_anchor_cols {
                    break;
                }
                anchor_keys.push(flat[p * sff..(p + 1) * sff].to_vec());
            }
        }
    }

    // 3. Causally exact last-layer target vector solve for V_1 = delta_down [1, M, H]
    //    through ONLY combine + head + lm_head (zero decoder layers!).
    //    Pre-dequantize `lm_head` once for fast, differentiable GEMMs on GGUF/NVFP4/FP8.
    let w_out_t = model
        .dequantize_output_weight(base_moe_all.dtype())?
        .t()?
        .contiguous()?;
    let delta_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let targets_t = Tensor::new(targets.as_slice(), &dev)?;
    let m_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let v_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let mut target_steps_run = 0usize;
    let mut target_final_ce = f64::INFINITY;
    let mut target_min_margin = f32::NEG_INFINITY;

    for step in 1..=cfg.target_opt_steps.max(1) {
        let logits = model.eval_last_layer_tail_logits_cached(
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            delta_var.as_tensor(),
            Some(&w_out_t),
        )?;
        let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
        let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
        let nll = log_probs
            .gather(&targets_t.unsqueeze(1)?, 1)?
            .squeeze(1)?
            .neg()?
            .mean_all()?;
        target_final_ce = f64::from(nll.to_scalar::<f32>()?);
        let (min_margin, hits) = compute_min_margin(&logits_2d, &targets)?;
        target_min_margin = min_margin;
        target_steps_run = step;

        if hits == m_edits && min_margin >= cfg.target_margin {
            break;
        }

        let loss = if cfg.target_l2_reg > 0.0 {
            let reg = (delta_var.as_tensor().sqr()?.mean_all()? * cfg.target_l2_reg)?;
            let reg = if !reg.device().same_device(nll.device()) {
                reg.to_device(nll.device())?
            } else {
                reg
            };
            (nll + reg)?
        } else {
            nll
        };
        let grads = loss.backward()?;
        let Some(g) = grads.get(delta_var.as_tensor()) else {
            hanzo_ml::bail!(
                "Tier 2 target solve received None gradient for delta_var at step {step} (tail projection is non-differentiable)"
            );
        };
        let g_f32 = g.to_dtype(DType::F32)?;
        let step_i32 = step as i32;
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        let upd = Update {
            lr: cfg.target_opt_lr,
            beta1,
            beta2,
            eps: 1e-8,
            weight_decay: 0.0,
            scale_m: 1.0 / (1.0 - beta1.powi(step_i32)),
            scale_v: 1.0 / (1.0 - beta2.powi(step_i32)),
            grad_scale: 1.0,
        };
        adamw(&delta_var, &g_f32, &m_var, &v_var, &upd)?;
    }

    // 4. Closed-form dual-space AlphaEdit null-space projection + exact Eckart-Young low-rank SVD.
    let v_flat = delta_var
        .as_tensor()
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut edit_vals: Vec<Vec<f32>> = Vec::with_capacity(m_edits);
    for i in 0..m_edits {
        edit_vals.push(v_flat[i * d_out..(i + 1) * d_out].to_vec());
    }

    let k_edit = mat_from_row_vectors(&edit_keys, d_in)?;
    let v_edit = mat_from_row_vectors(&edit_vals, d_out)?;
    let k_anchor = if anchor_keys.is_empty() {
        None
    } else {
        Some(mat_from_row_vectors(&anchor_keys, d_in)?)
    };

    let mut solved = solve_alpha_edit_dual_low_rank(
        &k_edit,
        &v_edit,
        k_anchor.as_ref(),
        cfg.max_rank,
        cfg.ridge_mu,
        cfg.null_threshold,
    )?;

    // 4b. Verify actual applied low-rank delta `(B A) K_1` through the exact last-layer tail.
    //     When ridge shrinkage, rank truncation (n_edits > max_rank), or anchor null-space
    //     projection prevented `(B A) K_1` from reaching `target_margin`, refine `(B, C)` strictly
    //     inside the anchor null space (`ΔW = B C Q_p^T`, preserving `ΔW U_0 = 0` identically!).
    let pred_init = solved.b.matmul(&solved.a.matmul(&k_edit)?)?;
    let (mut applied_min_margin, mut applied_hits, mut applied_ce) = evaluate_applied_delta_mat(
        model,
        &x_mid_all,
        &inj_all,
        &base_moe_all,
        &gate_all,
        &targets,
        &w_out_t,
        &pred_init,
    )?;
    if applied_hits < m_edits
        || applied_min_margin < cfg.target_margin
        || solved.residual_after > solved.residual_before * 0.15
    {
        if let Some(refined) = refine_low_rank_in_nullspace(
            model,
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            &targets,
            &w_out_t,
            &k_edit,
            k_anchor.as_ref(),
            &solved,
            cfg,
            cfg.target_margin,
        )? {
            target_steps_run += refined.steps_run;
            target_final_ce = refined.final_ce;
            target_min_margin = refined.min_margin;
            applied_min_margin = refined.min_margin;
            applied_hits = refined.hits;
            applied_ce = refined.final_ce;
            solved = refined.solved;
        }
    }

    // 5. Export directly into zero-materialization `CompressedDeltaBundle` (`scale = 1.0`),
    //    then verify the ACTUAL quantized bundle on `K_1` (retrying once with +2.0 margin if
    //    INT8 per-row quantization clipped a borderline token!).
    let module_key = format!("layers.{layer_idx}.mlp.shared_expert.down_proj");
    let export_bundle =
        |sol: &crate::memory::solver::DualAlphaEditLowRank| -> Result<CompressedDeltaExportReport> {
            let a_t = mat_to_f32_tensor(&sol.a, &Device::Cpu)?;
            let b_t = mat_to_f32_tensor(&sol.b, &Device::Cpu)?;
            let factors = Factors::from_tensors(&a_t, &b_t)?;
            let mut modules = BTreeMap::new();
            modules.insert(module_key.clone(), factors);
            let adapter = Adapter {
                spec: LoraSpec {
                    rank: sol.rank,
                    alpha: sol.rank as f64, // scale = alpha / rank = 1.0 exactly
                    layers: layer_idx..=layer_idx,
                    attention: false,
                    shared: true,
                    routed: false,
                },
                modules,
            };
            export_lora_to_compressed_delta_bundle(&adapter, out_path, export_opts)
        };
    let mut export = export_bundle(&solved)?;
    let (mut q_min_margin, mut q_hits, mut q_res_after) = verify_exported_bundle_on_tail(
        model,
        out_path,
        layer_idx,
        &x_mid_all,
        &inj_all,
        &base_moe_all,
        &gate_all,
        &targets,
        &w_out_t,
        &k_edit,
        &solved.b.matmul(&solved.a.matmul(&k_edit)?)?,
    )?;
    if q_hits < m_edits && applied_hits == m_edits {
        if let Some(refined) = refine_low_rank_in_nullspace(
            model,
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            &targets,
            &w_out_t,
            &k_edit,
            k_anchor.as_ref(),
            &solved,
            cfg,
            cfg.target_margin + 2.0,
        )? {
            target_steps_run += refined.steps_run;
            target_final_ce = refined.final_ce;
            target_min_margin = refined.min_margin;
            applied_ce = refined.final_ce;
            solved = refined.solved;
            export = export_bundle(&solved)?;
            let (m2, h2, r2) = verify_exported_bundle_on_tail(
                model,
                out_path,
                layer_idx,
                &x_mid_all,
                &inj_all,
                &base_moe_all,
                &gate_all,
                &targets,
                &w_out_t,
                &k_edit,
                &solved.b.matmul(&solved.a.matmul(&k_edit)?)?,
            )?;
            q_min_margin = m2;
            q_hits = h2;
            q_res_after = r2;
        }
    }
    drop(w_out_t);
    let _ = (applied_min_margin, applied_ce);

    let final_res_after = solved.residual_after.max(q_res_after);
    let edit_relative_error = final_res_after / solved.residual_before.max(1e-12);
    Ok(Tier2AlphaEditReport {
        layer_idx,
        module_key,
        num_edit_positions: m_edits,
        num_anchor_keys: anchor_keys.len(),
        kept_protected_dims: solved.kept_protected,
        effective_rank: solved.rank,
        target_opt_steps_run: target_steps_run,
        target_final_ce,
        target_min_margin,
        applied_token_accuracy: q_hits as f64 / m_edits as f64,
        applied_min_margin: q_min_margin,
        edit_residual_before: solved.residual_before,
        edit_residual_after: final_res_after,
        edit_relative_error,
        preservation_drift: solved.preservation_drift,
        delta_frobenius: solved.delta_frobenius,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        export,
    })
}

fn evaluate_applied_delta_mat(
    model: &ModelWeights,
    x_mid_all: &Tensor,
    inj_all: &Tensor,
    base_moe_all: &Tensor,
    gate_all: &Tensor,
    targets: &[u32],
    w_out_t: &Tensor,
    pred_out_by_m: &Mat, // [d_out × m_edits]
) -> Result<(f32, usize, f64)> {
    let tail_dev = base_moe_all.device();
    let pred_t = mat_to_f32_tensor(&pred_out_by_m.transpose(), tail_dev)?.unsqueeze(0)?;
    let logits = model.eval_last_layer_tail_logits_cached(
        x_mid_all,
        inj_all,
        base_moe_all,
        gate_all,
        &pred_t,
        Some(w_out_t),
    )?;
    let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
    let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
    let targets_t = Tensor::new(targets, &model.device)?;
    let nll = log_probs
        .gather(&targets_t.unsqueeze(1)?, 1)?
        .squeeze(1)?
        .neg()?
        .mean_all()?;
    let ce = f64::from(nll.to_scalar::<f32>()?);
    let (min_margin, hits) = compute_min_margin(&logits_2d, targets)?;
    Ok((min_margin, hits, ce))
}

#[allow(clippy::too_many_arguments)]
fn verify_exported_bundle_on_tail(
    model: &ModelWeights,
    bundle_path: &Path,
    layer_idx: usize,
    x_mid_all: &Tensor,
    inj_all: &Tensor,
    base_moe_all: &Tensor,
    gate_all: &Tensor,
    targets: &[u32],
    w_out_t: &Tensor,
    k_edit: &Mat,          // [d_in × m_edits]
    ref_applied_f32: &Mat, // [d_out × m_edits]
) -> Result<(f32, usize, f64)> {
    let tail_dev = base_moe_all.device();
    let bundle = hanzo_quant::CompressedDeltaBundle::load(bundle_path, tail_dev)?;
    let Some(module) = bundle.get_target(
        layer_idx,
        hanzo_quant::CompressedDeltaTarget::SharedExpertDown,
    ) else {
        hanzo_ml::bail!(
            "exported CompressedDeltaBundle {} missing layer {layer_idx} SharedExpertDown module",
            bundle_path.display()
        );
    };
    let k_t = mat_to_f32_tensor(&k_edit.transpose(), tail_dev)?.unsqueeze(0)?; // [1, m_edits, d_in]
    let q_delta = module.apply_residual(&k_t, DType::F32)?; // [1, m_edits, d_out]
    let logits = model.eval_last_layer_tail_logits_cached(
        x_mid_all,
        inj_all,
        base_moe_all,
        gate_all,
        &q_delta,
        Some(w_out_t),
    )?;
    let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
    let (min_margin, hits) = compute_min_margin(&logits_2d, targets)?;

    let q_flat = q_delta
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let m_edits = ref_applied_f32.cols;
    let d_out = ref_applied_f32.rows;
    let mut err_sq = 0.0f64;
    for col in 0..m_edits {
        for r in 0..d_out {
            let diff = f64::from(q_flat[col * d_out + r]) - ref_applied_f32[(r, col)];
            err_sq += diff * diff;
        }
    }
    Ok((min_margin, hits, err_sq.sqrt()))
}

struct NullspaceRefinedResult {
    solved: crate::memory::solver::DualAlphaEditLowRank,
    steps_run: usize,
    final_ce: f64,
    min_margin: f32,
    hits: usize,
}

/// Refines low-rank factors `ΔW = B C Q_p^T` strictly inside the orthogonal complement `Q_p` of
/// the protected anchor subspace `U_0` (`U_0^T Q_p = 0` identically, guaranteeing `~0` anchor
/// drift!) through ONLY the tiny last-layer tail (`combine + head + lm_head`, zero backbone
/// backprop) until every supervised edit token achieves `margin >= margin_target`.
#[allow(clippy::too_many_arguments)]
fn refine_low_rank_in_nullspace(
    model: &ModelWeights,
    x_mid_all: &Tensor,
    inj_all: &Tensor,
    base_moe_all: &Tensor,
    gate_all: &Tensor,
    targets: &[u32],
    w_out_t: &Tensor,
    k_edit: &Mat,
    k_anchor: Option<&Mat>,
    initial: &crate::memory::solver::DualAlphaEditLowRank,
    cfg: &Tier2AlphaEditConfig,
    margin_target: f32,
) -> Result<Option<NullspaceRefinedResult>> {
    let d_in = k_edit.rows;
    let m_edits = k_edit.cols;
    let d_out = initial.b.rows;

    // 1. Project K_1 into the exact anchor null space: K_p = K_1 - U_0 (U_0^T K_1).
    let (k_proj, kept_protected) = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        let max_k0_rank = k0.cols.min(d_in);
        let (u0_full, s0, _) = truncated_svd(k0, max_k0_rank)?;
        let max_ev = s0.first().copied().unwrap_or(0.0).powi(2);
        let cut = max_ev * cfg.null_threshold.clamp(0.0, 1.0);
        let kept = s0.iter().take_while(|&&sv| sv * sv > cut).count();
        if kept == 0 {
            (k_edit.clone(), 0)
        } else {
            let mut u0 = Mat::zeros(d_in, kept);
            for i in 0..d_in {
                for j in 0..kept {
                    u0[(i, j)] = u0_full[(i, j)];
                }
            }
            let coords = u0.transpose().matmul(k_edit)?;
            (k_edit.sub(&u0.matmul(&coords)?)?, kept)
        }
    } else {
        (k_edit.clone(), 0)
    };

    // 2. Orthonormal basis Q_p [d_in × r_p] of K_p (strictly orthogonal to U_0!).
    let k_eff = m_edits.min(d_in);
    let (u_k, s_k, _) = truncated_svd(&k_proj, k_eff)?;
    let s_max = s_k.first().copied().unwrap_or(0.0);
    if s_max <= 1e-12 {
        return Ok(None);
    }
    let r_p = s_k
        .iter()
        .take_while(|&&sv| sv > 1e-8 * s_max)
        .count()
        .max(1);
    let mut q_p = Mat::zeros(d_in, r_p);
    for i in 0..d_in {
        for j in 0..r_p {
            q_p[(i, j)] = u_k[(i, j)];
        }
    }

    // Z = Q_p^T K_1 [r_p × m_edits]. Any ΔW = B C Q_p^T produces ΔW K_1 = B C Z and ΔW U_0 = 0!
    let z_mat = q_p.transpose().matmul(k_edit)?;
    let rank = cfg.max_rank.min(r_p).min(d_out).max(1);

    // Initialize B [d_out × rank] and C [rank × r_p] from initial closed-form solve.
    let mut b_init = Mat::zeros(d_out, rank);
    let copy_r = rank.min(initial.rank);
    for i in 0..d_out {
        for r in 0..copy_r {
            b_init[(i, r)] = initial.b[(i, r)];
        }
    }
    let a_q = initial.a.matmul(&q_p)?; // [initial.rank × r_p]
    let mut c_init = Mat::zeros(rank, r_p);
    for r in 0..copy_r {
        for j in 0..r_p {
            c_init[(r, j)] = a_q[(r, j)];
        }
    }
    // Seed any unused factor slots with tiny deterministic symmetry-breaking weights so Adam
    // gradients can immediately engage full rank when initial.rank < rank.
    if copy_r < rank {
        for r in copy_r..rank {
            c_init[(r, r % r_p)] = 1e-3;
        }
    }

    let tail_dev = base_moe_all.device().clone();
    let targets_t = Tensor::new(targets, &model.device)?;
    let z_t = mat_to_f32_tensor(&z_mat, &tail_dev)?; // [r_p, m_edits]

    let b_var = Var::from_tensor(&mat_to_f32_tensor(&b_init, &tail_dev)?)?;
    let c_var = Var::from_tensor(&mat_to_f32_tensor(&c_init, &tail_dev)?)?;
    let mb = Var::zeros((d_out, rank), DType::F32, &tail_dev)?;
    let vb = Var::zeros((d_out, rank), DType::F32, &tail_dev)?;
    let mc = Var::zeros((rank, r_p), DType::F32, &tail_dev)?;
    let vc = Var::zeros((rank, r_p), DType::F32, &tail_dev)?;

    let refine_steps = cfg.target_opt_steps.max(40);
    let refine_lr = (cfg.target_opt_lr * 0.5).clamp(1e-3, 0.08);
    let mut steps_run = 0usize;
    let mut best_hits = 0usize;
    let mut best_margin = f32::NEG_INFINITY;
    let mut best_ce = f64::INFINITY;
    let mut best_b: Option<Tensor> = None;
    let mut best_c: Option<Tensor> = None;

    for step in 1..=refine_steps {
        let cz = c_var.as_tensor().matmul(&z_t)?; // [rank, m_edits]
        let pred_dm = b_var.as_tensor().matmul(&cz)?; // [d_out, m_edits]
        let delta_applied = pred_dm.t()?.contiguous()?.unsqueeze(0)?; // [1, m_edits, d_out]
        let logits = model.eval_last_layer_tail_logits_cached(
            x_mid_all,
            inj_all,
            base_moe_all,
            gate_all,
            &delta_applied,
            Some(w_out_t),
        )?;
        let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
        let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
        let nll = log_probs
            .gather(&targets_t.unsqueeze(1)?, 1)?
            .squeeze(1)?
            .neg()?
            .mean_all()?;
        let ce = f64::from(nll.to_scalar::<f32>()?);
        let (min_margin, hits) = compute_min_margin(&logits_2d, targets)?;
        steps_run = step;

        if hits > best_hits || (hits == best_hits && min_margin > best_margin) {
            best_hits = hits;
            best_margin = min_margin;
            best_ce = ce;
            best_b = Some(b_var.as_tensor().detach().to_device(&Device::Cpu)?);
            best_c = Some(c_var.as_tensor().detach().to_device(&Device::Cpu)?);
        }
        if hits == m_edits && min_margin >= margin_target {
            break;
        }

        let reg_coeff = cfg.target_l2_reg * 0.05;
        let loss = if reg_coeff > 0.0 {
            let reg_b = (b_var.as_tensor().sqr()?.mean_all()? * reg_coeff)?;
            let reg_c = (c_var.as_tensor().sqr()?.mean_all()? * reg_coeff)?;
            let reg = (reg_b + reg_c)?;
            let reg = if !reg.device().same_device(nll.device()) {
                reg.to_device(nll.device())?
            } else {
                reg
            };
            (nll + reg)?
        } else {
            nll
        };
        let grads = loss.backward()?;
        let step_i32 = step as i32;
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        let upd = Update {
            lr: refine_lr,
            beta1,
            beta2,
            eps: 1e-8,
            weight_decay: 0.0,
            scale_m: 1.0 / (1.0 - beta1.powi(step_i32)),
            scale_v: 1.0 / (1.0 - beta2.powi(step_i32)),
            grad_scale: 1.0,
        };
        if let Some(gb) = grads.get(b_var.as_tensor()) {
            adamw(&b_var, &gb.to_dtype(DType::F32)?, &mb, &vb, &upd)?;
        }
        if let Some(gc) = grads.get(c_var.as_tensor()) {
            adamw(&c_var, &gc.to_dtype(DType::F32)?, &mc, &vc, &upd)?;
        }
    }

    let (Some(b_best_t), Some(c_best_t)) = (best_b, best_c) else {
        return Ok(None);
    };
    let b_vec = b_best_t.flatten_all()?.to_vec1::<f32>()?;
    let c_vec = c_best_t.flatten_all()?.to_vec1::<f32>()?;
    let b_raw = Mat::from_vec(d_out, rank, b_vec.into_iter().map(f64::from).collect())?;
    let c_raw = Mat::from_vec(rank, r_p, c_vec.into_iter().map(f64::from).collect())?;

    // 3. Re-balance ΔW = (B_raw C_raw) Q_p^T via exact thin SVD for optimal INT8 quantization.
    let m_mat = b_raw.matmul(&c_raw)?; // [d_out × r_p]
    let eff_rank = rank.min(d_out).min(r_p).max(1);
    let (u_m, sigma, w_m) = truncated_svd(&m_mat, eff_rank)?;
    let v_right = q_p.matmul(&w_m)?; // [d_in × eff_rank], strictly orthogonal to U_0!

    let mut b_bal = Mat::zeros(d_out, eff_rank);
    let mut a_bal = Mat::zeros(eff_rank, d_in);
    let mut fro_sq = 0.0f64;
    for r in 0..eff_rank {
        let sv = sigma[r].max(0.0);
        fro_sq += sv * sv;
        let root = sv.sqrt();
        for i in 0..d_out {
            b_bal[(i, r)] = u_m[(i, r)] * root;
        }
        for j in 0..d_in {
            a_bal[(r, j)] = root * v_right[(j, r)];
        }
    }

    let pred_final = b_bal.matmul(&a_bal.matmul(k_edit)?)?;
    let res_before = pred_final.frobenius_norm().max(initial.residual_before);
    let preservation_drift = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        b_bal.matmul(&a_bal.matmul(k0)?)?.frobenius_norm()
    } else {
        0.0
    };

    Ok(Some(NullspaceRefinedResult {
        solved: crate::memory::solver::DualAlphaEditLowRank {
            b: b_bal,
            a: a_bal,
            rank: eff_rank,
            kept_protected,
            residual_before: res_before,
            residual_after: 0.0,
            preservation_drift,
            delta_frobenius: fro_sq.sqrt(),
        },
        steps_run,
        final_ce: best_ce,
        min_margin: best_margin,
        hits: best_hits,
    }))
}

/// Solves for the minimal-norm additive residual `delta_down` (`[1, M, d_out]`) at the final
/// decoder layer through ONLY `combine + head + lm_head` (zero decoder layers in backward).
/// Returns `(edit_vals, steps_run, final_ce, min_margin, all_hit_before_opt)`.
fn solve_tail_target_residual(
    model: &ModelWeights,
    x_mid_all: &Tensor,
    inj_all: &Tensor,
    base_moe_all: &Tensor,
    gate_all: &Tensor,
    targets: &[u32],
    w_out_t: &Tensor,
    cfg: &Tier2AlphaEditConfig,
) -> Result<(Vec<Vec<f32>>, usize, f64, f32, bool)> {
    let m_edits = targets.len();
    let d_out = base_moe_all.dim(2)?;
    let tail_dev = base_moe_all.device().clone();
    let targets_t = Tensor::new(targets, &model.device)?;

    let delta_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let m_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let v_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let mut target_steps_run = 0usize;
    let mut target_final_ce = f64::INFINITY;
    let mut target_min_margin = f32::NEG_INFINITY;
    let mut all_hit_before = false;

    for step in 1..=cfg.target_opt_steps.max(1) {
        let logits = model.eval_last_layer_tail_logits_cached(
            x_mid_all,
            inj_all,
            base_moe_all,
            gate_all,
            delta_var.as_tensor(),
            Some(w_out_t),
        )?;
        let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
        let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
        let nll = log_probs
            .gather(&targets_t.unsqueeze(1)?, 1)?
            .squeeze(1)?
            .neg()?
            .mean_all()?;
        target_final_ce = f64::from(nll.to_scalar::<f32>()?);
        let (min_margin, hits) = compute_min_margin(&logits_2d, targets)?;
        target_min_margin = min_margin;
        target_steps_run = step;

        if hits == m_edits && min_margin >= cfg.target_margin {
            if step == 1 {
                all_hit_before = true;
            }
            break;
        }

        let loss = if cfg.target_l2_reg > 0.0 {
            let reg = (delta_var.as_tensor().sqr()?.mean_all()? * cfg.target_l2_reg)?;
            let reg = if !reg.device().same_device(nll.device()) {
                reg.to_device(nll.device())?
            } else {
                reg
            };
            (nll + reg)?
        } else {
            nll
        };
        let grads = loss.backward()?;
        let Some(g) = grads.get(delta_var.as_tensor()) else {
            hanzo_ml::bail!(
                "Tier 2 target solve received None gradient for delta_var at step {step}"
            );
        };
        let g_f32 = g.to_dtype(DType::F32)?;
        let step_i32 = step as i32;
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        let upd = Update {
            lr: cfg.target_opt_lr,
            beta1,
            beta2,
            eps: 1e-8,
            weight_decay: 0.0,
            scale_m: 1.0 / (1.0 - beta1.powi(step_i32)),
            scale_v: 1.0 / (1.0 - beta2.powi(step_i32)),
            grad_scale: 1.0,
        };
        adamw(&delta_var, &g_f32, &m_var, &v_var, &upd)?;
    }

    let v_flat = delta_var
        .as_tensor()
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut edit_vals: Vec<Vec<f32>> = Vec::with_capacity(m_edits);
    for i in 0..m_edits {
        edit_vals.push(v_flat[i * d_out..(i + 1) * d_out].to_vec());
    }
    Ok((
        edit_vals,
        target_steps_run,
        target_final_ce,
        target_min_margin,
        all_hit_before,
    ))
}

/// Multi-layer sequential quantization-aware MEMIT-AlphaEdit (`engine:neural_edit`) across the
/// upper `cfg.num_layers` decoder layers (`layers[last+1-K..=last].mlp.shared_expert.down_proj`).
///
/// Compared to single-layer `L_last` editing:
/// - Spreads each edit across `K` layers (`1/rem` remaining residual per layer), shrinking per-layer
///   `||ΔW_l||_F` and preserving general coding/reasoning/neutrality capabilities far better.
/// - Re-captures through the **actual INT8-quantized partial `CompressedDeltaBundle`** from earlier
///   layers `start..l`, so upper attention/GDN mixing layers attend to the edited representation AND
///   later layers automatically compensate for both nonlinear cross-layer mixing and INT8 quantization.
/// - Exports into the exact same zero-materialization `CompressedDeltaBundle` format with bit-exact
///   rollback (`0.0` logit diff).
pub fn solve_multilayer_alphaedit_compressed_delta(
    model: &ModelWeights,
    examples: &[Example],
    anchor_sequences: &[Vec<u32>],
    out_path: &Path,
    export_opts: &CompressedDeltaExportOptions,
    cfg: &Tier2AlphaEditConfig,
) -> Result<Tier2AlphaEditReport> {
    let total_layers = model.num_layers();
    let k_layers = cfg.num_layers.clamp(1, total_layers);
    if k_layers <= 1 {
        return solve_tier2_alphaedit_compressed_delta(
            model,
            examples,
            anchor_sequences,
            out_path,
            export_opts,
            cfg,
        );
    }
    let t0 = Instant::now();
    if examples.is_empty() {
        hanzo_ml::bail!(
            "solve_multilayer_alphaedit_compressed_delta requires at least one example"
        );
    }

    let last_idx = total_layers - 1;
    let start_idx = last_idx + 1 - k_layers;
    let dev = model.device.clone();

    // 1. Single-pass anchor capture across ALL `start_idx..=last_idx` simultaneously.
    let mut anchor_keys_by_layer: Vec<Vec<Vec<f32>>> = vec![Vec::new(); k_layers];
    let mut d_in_opt: Option<usize> = None;
    let mut d_out_opt: Option<usize> = None;
    let mut tail_dtype_opt: Option<DType> = None;

    for seq in anchor_sequences {
        if seq.is_empty() {
            continue;
        }
        let ids_t = Tensor::new(seq.as_slice(), &dev)?.unsqueeze(0)?;
        let cap = model.capture_layers_alphaedit(&ids_t, start_idx, last_idx, None)?;
        if d_out_opt.is_none() {
            d_out_opt = Some(cap.last_tail.base_moe_out.dim(2)?);
            tail_dtype_opt = Some(cap.last_tail.base_moe_out.dtype());
        }
        for (idx, l_io) in cap.layers.iter().enumerate() {
            let act_cpu = l_io
                .act_unrot
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let (s_len, sff) = act_cpu.dims2()?;
            let d_in = *d_in_opt.get_or_insert(sff);
            if sff != d_in {
                continue;
            }
            let max_anchor_cols =
                ((d_in as f64) * cfg.max_anchor_subspace_fraction.clamp(0.0, 0.9)).floor() as usize;
            if max_anchor_cols == 0 || anchor_keys_by_layer[idx].len() >= max_anchor_cols {
                continue;
            }
            let flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
            let last_p = s_len - 1;
            anchor_keys_by_layer[idx].push(flat[last_p * sff..(last_p + 1) * sff].to_vec());
            for p in 0..last_p {
                if anchor_keys_by_layer[idx].len() >= max_anchor_cols {
                    break;
                }
                anchor_keys_by_layer[idx].push(flat[p * sff..(p + 1) * sff].to_vec());
            }
        }
    }

    // Ensure `d_in`, `d_out`, and `tail_dtype` are initialized even if `anchor_sequences` is empty.
    if d_in_opt.is_none() || tail_dtype_opt.is_none() {
        let first_ex = examples
            .iter()
            .find(|ex| ex.ids.len() >= 2)
            .ok_or_else(|| hanzo_ml::Error::msg("examples contain no valid token sequences"))?;
        let ids_t = Tensor::new(first_ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let cap = model.capture_layers_alphaedit(&ids_t, start_idx, last_idx, None)?;
        d_in_opt = Some(cap.layers[0].act_unrot.dim(1)?);
        d_out_opt = Some(cap.last_tail.base_moe_out.dim(2)?);
        tail_dtype_opt = Some(cap.last_tail.base_moe_out.dtype());
    }
    let d_in = d_in_opt.unwrap();
    let d_out = d_out_opt.unwrap();
    let tail_dtype = tail_dtype_opt.unwrap();

    let mut k_anchor_by_layer: Vec<Option<Mat>> = Vec::with_capacity(k_layers);
    for keys in &anchor_keys_by_layer {
        if keys.is_empty() {
            k_anchor_by_layer.push(None);
        } else {
            k_anchor_by_layer.push(Some(mat_from_row_vectors(keys, d_in)?));
        }
    }

    // Pre-dequantize `lm_head` once and reuse across all `K` sequential layers.
    let w_out_t = model
        .dequantize_output_weight(tail_dtype)?
        .t()?
        .contiguous()?;

    // 2. Sequential layer-by-layer MEMIT + Quantization-Aware Dual AlphaEdit.
    let mut accumulated_modules: BTreeMap<String, Factors> = BTreeMap::new();
    let mut partial_bundle: Option<std::sync::Arc<hanzo_quant::CompressedDeltaBundle>> = None;
    let mut last_export: Option<CompressedDeltaExportReport> = None;

    let mut total_steps = 0usize;
    let mut final_ce = f64::INFINITY;
    let mut final_min_margin = f32::NEG_INFINITY;
    let mut sum_res_before = 0.0f64;
    let mut sum_res_after = 0.0f64;
    let mut max_pres_drift = 0.0f64;
    let mut sum_delta_frob_sq = 0.0f64;
    let mut max_eff_rank = 0usize;
    let mut min_kept_protected = usize::MAX;
    let mut m_edits_final = 0usize;

    for step_idx in 0..k_layers {
        let layer_l = start_idx + step_idx;
        let rem = k_layers - step_idx;
        let frac = 1.0 / (rem as f64);

        let mut x_mid_slices: Vec<Tensor> = Vec::new();
        let mut inj_slices: Vec<Tensor> = Vec::new();
        let mut base_moe_slices: Vec<Tensor> = Vec::new();
        let mut gate_last_slices: Vec<Tensor> = Vec::new();
        let mut edit_keys_l: Vec<Vec<f32>> = Vec::new();
        let mut gate_l_vals: Vec<f32> = Vec::new();
        let mut gate_last_vals: Vec<f32> = Vec::new();
        let mut targets: Vec<u32> = Vec::new();

        for ex in examples {
            let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
                .filter(|&t| ex.learn[t])
                .map(|t| (t - 1, ex.ids[t]))
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
            let cap =
                model.capture_layers_alphaedit(&ids_t, layer_l, layer_l, partial_bundle.clone())?;
            let l_io = &cap.layers[0];
            let act_cpu = l_io
                .act_unrot
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let (_seq, sff) = act_cpu.dims2()?;
            let act_flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
            let gl_flat = l_io
                .shared_gate
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let glast_flat = cap
                .last_tail
                .shared_gate
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            for (pos, target) in pairs {
                x_mid_slices.push(cap.last_tail.x_mid.narrow(1, pos, 1)?);
                inj_slices.push(cap.last_tail.inj.narrow(1, pos, 1)?);
                base_moe_slices.push(cap.last_tail.base_moe_out.narrow(1, pos, 1)?);
                gate_last_slices.push(cap.last_tail.shared_gate.narrow(0, pos, 1)?.unsqueeze(0)?);
                edit_keys_l.push(act_flat[pos * sff..(pos + 1) * sff].to_vec());
                gate_l_vals.push(gl_flat[pos]);
                gate_last_vals.push(glast_flat[pos]);
                targets.push(target);
            }
        }

        let m_edits = targets.len();
        if m_edits == 0 {
            hanzo_ml::bail!(
                "solve_multilayer_alphaedit_compressed_delta: examples contain zero learned tokens"
            );
        }
        m_edits_final = m_edits;

        let x_mid_all = Tensor::cat(&x_mid_slices, 1)?.contiguous()?;
        let inj_all = Tensor::cat(&inj_slices, 1)?.contiguous()?;
        let base_moe_all = Tensor::cat(&base_moe_slices, 1)?.contiguous()?;
        let gate_all = Tensor::cat(&gate_last_slices, 1)?.contiguous()?;

        let (rem_vals, steps_run, ce, min_margin, all_hit_before) = solve_tail_target_residual(
            model,
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            &targets,
            &w_out_t,
            cfg,
        )?;
        total_steps += steps_run;
        final_ce = ce;
        final_min_margin = min_margin;

        if all_hit_before && !accumulated_modules.is_empty() {
            break;
        }

        let mut layer_vals: Vec<Vec<f32>> = Vec::with_capacity(m_edits);
        for (i, rv) in rem_vals.iter().enumerate() {
            let gate_ratio = if layer_l == last_idx {
                1.0f64
            } else {
                let gl = f64::from(gate_l_vals[i]).abs().clamp(0.15, 10.0);
                let glast = f64::from(gate_last_vals[i]).abs().clamp(0.15, 10.0);
                (glast / gl).clamp(0.25, 4.0)
            };
            let scale = (frac * gate_ratio) as f32;
            layer_vals.push(rv.iter().map(|&x| x * scale).collect());
        }

        let k_edit = mat_from_row_vectors(&edit_keys_l, d_in)?;
        let v_edit = mat_from_row_vectors(&layer_vals, d_out)?;
        let mut solved = solve_alpha_edit_dual_low_rank(
            &k_edit,
            &v_edit,
            k_anchor_by_layer[step_idx].as_ref(),
            cfg.max_rank,
            cfg.ridge_mu,
            cfg.null_threshold,
        )?;

        // On the final decoder layer, verify that the applied low-rank delta actually achieves
        // `target_margin`; if not, run null-space-projected refinement (`ΔW = B C Q_p^T`).
        if layer_l == last_idx {
            let pred_last = solved.b.matmul(&solved.a.matmul(&k_edit)?)?;
            let (app_margin, app_hits, _) = evaluate_applied_delta_mat(
                model,
                &x_mid_all,
                &inj_all,
                &base_moe_all,
                &gate_all,
                &targets,
                &w_out_t,
                &pred_last,
            )?;
            if app_hits < m_edits || app_margin < cfg.target_margin {
                if let Some(refined) = refine_low_rank_in_nullspace(
                    model,
                    &x_mid_all,
                    &inj_all,
                    &base_moe_all,
                    &gate_all,
                    &targets,
                    &w_out_t,
                    &k_edit,
                    k_anchor_by_layer[step_idx].as_ref(),
                    &solved,
                    cfg,
                    cfg.target_margin,
                )? {
                    total_steps += refined.steps_run;
                    final_ce = refined.final_ce;
                    final_min_margin = refined.min_margin;
                    solved = refined.solved;
                }
            }
        }

        sum_res_before += solved.residual_before;
        sum_res_after += solved.residual_after;
        max_pres_drift = max_pres_drift.max(solved.preservation_drift);
        sum_delta_frob_sq += solved.delta_frobenius * solved.delta_frobenius;
        max_eff_rank = max_eff_rank.max(solved.rank);
        min_kept_protected = min_kept_protected.min(solved.kept_protected);

        let a_t = mat_to_f32_tensor(&solved.a, &Device::Cpu)?;
        let b_t = mat_to_f32_tensor(&solved.b, &Device::Cpu)?;
        let factors = Factors::from_tensors(&a_t, &b_t)?;
        let module_key = format!("layers.{layer_l}.mlp.shared_expert.down_proj");
        accumulated_modules.insert(module_key, factors);

        let adapter = Adapter {
            spec: LoraSpec {
                rank: max_eff_rank.max(1),
                alpha: max_eff_rank.max(1) as f64,
                layers: start_idx..=layer_l,
                attention: false,
                shared: true,
                routed: false,
            },
            modules: accumulated_modules.clone(),
        };
        let export = export_lora_to_compressed_delta_bundle(&adapter, out_path, export_opts)?;
        last_export = Some(export);
        if step_idx + 1 < k_layers {
            partial_bundle = Some(std::sync::Arc::new(
                hanzo_quant::CompressedDeltaBundle::load(out_path, &dev)?,
            ));
        }
    }
    drop(w_out_t);

    let export = last_export.ok_or_else(|| {
        hanzo_ml::Error::msg("solve_multilayer_alphaedit_compressed_delta exported zero layers")
    })?;
    // Verify actual full-model applied token accuracy under the exported multi-layer bundle.
    let final_bundle =
        std::sync::Arc::new(hanzo_quant::CompressedDeltaBundle::load(out_path, &dev)?);
    let mut final_hits = 0usize;
    let mut final_total = 0usize;
    let mut final_applied_margin = f32::INFINITY;
    for ex in examples {
        let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
            .filter(|&t| ex.learn[t])
            .map(|t| (t - 1, ex.ids[t]))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let cap = model.capture_layers_alphaedit(
            &ids_t,
            last_idx,
            last_idx,
            Some(std::sync::Arc::clone(&final_bundle)),
        )?;
        let logits = cap
            .last_tail
            .base_logits
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let (_s, vocab) = logits.dims2()?;
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        for (pos, tgt) in pairs {
            let row = &flat[pos * vocab..(pos + 1) * vocab];
            let tgt_idx = tgt as usize;
            if tgt_idx < vocab {
                let tv = row[tgt_idx];
                let mut best_other = f32::NEG_INFINITY;
                for (vi, &v) in row.iter().enumerate() {
                    if vi != tgt_idx && v > best_other {
                        best_other = v;
                    }
                }
                let margin = tv - best_other;
                if margin > 0.0 {
                    final_hits += 1;
                }
                if margin < final_applied_margin {
                    final_applied_margin = margin;
                }
                final_total += 1;
            }
        }
    }
    let applied_token_accuracy = if final_total > 0 {
        final_hits as f64 / final_total as f64
    } else {
        0.0
    };
    if !final_applied_margin.is_finite() {
        final_applied_margin = final_min_margin;
    }

    let edit_relative_error = sum_res_after / sum_res_before.max(1e-12);
    Ok(Tier2AlphaEditReport {
        layer_idx: last_idx,
        module_key: format!("layers.{start_idx}..={last_idx}.mlp.shared_expert.down_proj"),
        num_edit_positions: m_edits_final,
        num_anchor_keys: anchor_keys_by_layer.last().map_or(0, Vec::len),
        kept_protected_dims: if min_kept_protected == usize::MAX {
            0
        } else {
            min_kept_protected
        },
        effective_rank: max_eff_rank,
        target_opt_steps_run: total_steps,
        target_final_ce: final_ce,
        target_min_margin: final_min_margin,
        applied_token_accuracy,
        applied_min_margin: final_applied_margin,
        edit_residual_before: sum_res_before,
        edit_residual_after: sum_res_after,
        edit_relative_error,
        preservation_drift: max_pres_drift,
        delta_frobenius: sum_delta_frob_sq.sqrt(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        export,
    })
}

/// Persistent null-space-preserving incremental Woodbury RLS state for `< 1 ms` online Tier 2
/// weight-space updates (`ΔW U_0 = 0` invariant preserved across unlimited sequential updates).
///
/// Serialized in double precision (`F64` safetensors) so repeated save/load cycles preserve
/// `~1e-12` algebraic equivalence with full-batch AlphaEdit without re-running prior facts.
#[derive(Clone, Debug)]
pub struct PersistentWoodburyAlphaEdit {
    pub layer_idx: usize,
    pub d_out: usize,
    pub d_in: usize,
    pub ridge_mu: f64,
    /// Orthonormal basis `U_0 [d_in × r_0]` of protected anchor activation directions.
    pub u0: Mat,
    /// Incremental Woodbury inverse covariance `P = (K_p K_p^T + μ I)^{-1}` and accumulated `ΔW`.
    pub rls: WoodburyRlsState,
}

/// Telemetry from one incremental Woodbury update step.
#[derive(Clone, Debug)]
pub struct WoodburyUpdateStats {
    pub batch_positions: usize,
    pub total_positions: usize,
    pub algebra_ms: f64,
    pub batch_residual_after: f64,
    pub delta_frobenius: f64,
}

impl PersistentWoodburyAlphaEdit {
    /// Initializes a fresh incremental Woodbury AlphaEdit state with anchor null-space basis `U_0`.
    pub fn new(
        layer_idx: usize,
        d_out: usize,
        d_in: usize,
        k_anchor: Option<&Mat>,
        ridge_mu: f64,
        null_threshold: f64,
    ) -> Result<Self> {
        let u0 = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
            if k0.rows != d_in {
                hanzo_ml::bail!(
                    "PersistentWoodburyAlphaEdit anchor rows {} != d_in {d_in}",
                    k0.rows
                );
            }
            let max_r = k0.cols.min(d_in);
            let (u_full, s0, _) = truncated_svd(k0, max_r)?;
            let max_ev = s0.first().copied().unwrap_or(0.0).powi(2);
            let cut = max_ev * null_threshold.clamp(0.0, 1.0);
            let kept = s0.iter().take_while(|&&sv| sv * sv > cut).count();
            let mut u = Mat::zeros(d_in, kept);
            for i in 0..d_in {
                for j in 0..kept {
                    u[(i, j)] = u_full[(i, j)];
                }
            }
            u
        } else {
            Mat::zeros(d_in, 0)
        };
        let rls = WoodburyRlsState::new(d_out, d_in, None, 0.0, ridge_mu)?;
        Ok(Self {
            layer_idx,
            d_out,
            d_in,
            ridge_mu,
            u0,
            rls,
        })
    }

    /// Number of protected anchor subspace dimensions (`r_0`).
    pub fn kept_protected_dims(&self) -> usize {
        self.u0.cols
    }

    /// Applies an incremental rank-`b` Woodbury update strictly inside the anchor null space
    /// (`K_p = K_new - U_0 (U_0^T K_new)`), preserving `ΔW U_0 = 0` exactly.
    pub fn update_kv(&mut self, k_new: &Mat, v_new: &Mat) -> Result<WoodburyUpdateStats> {
        let t0 = Instant::now();
        if k_new.rows != self.d_in || v_new.rows != self.d_out || k_new.cols != v_new.cols {
            hanzo_ml::bail!(
                "Woodbury update_kv shape mismatch: K=({}x{}), V=({}x{}), expected d_in={}, d_out={}",
                k_new.rows,
                k_new.cols,
                v_new.rows,
                v_new.cols,
                self.d_in,
                self.d_out
            );
        }
        let k_proj = if self.u0.cols > 0 {
            let coords = self.u0.transpose().matmul(k_new)?;
            k_new.sub(&self.u0.matmul(&coords)?)?
        } else {
            k_new.clone()
        };
        self.rls.update_residuals(&k_proj, v_new)?;
        let algebra_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let pred = self.rls.dw.matmul(k_new)?;
        let batch_residual_after = v_new.sub(&pred)?.frobenius_norm();
        Ok(WoodburyUpdateStats {
            batch_positions: k_new.cols,
            total_positions: self.rls.n_updates,
            algebra_ms,
            batch_residual_after,
            delta_frobenius: self.rls.dw.frobenius_norm(),
        })
    }

    /// Exports the accumulated `ΔW` into a zero-materialization `CompressedDeltaBundle`
    /// via balanced truncated SVD (`B = U sqrt(Σ)`, `A = sqrt(Σ) V^T`, `scale = 1.0`).
    pub fn export_compressed_delta_bundle(
        &self,
        max_rank: usize,
        out_path: &Path,
        export_opts: &CompressedDeltaExportOptions,
    ) -> Result<(usize, CompressedDeltaExportReport)> {
        let rank = max_rank
            .min(self.rls.n_updates.max(1))
            .min(self.d_out)
            .min(self.d_in)
            .max(1);
        let (u, sigma, v) = truncated_svd(&self.rls.dw, rank)?;
        let mut b = Mat::zeros(self.d_out, rank);
        let mut a = Mat::zeros(rank, self.d_in);
        for r in 0..rank {
            let root = sigma[r].max(0.0).sqrt();
            for i in 0..self.d_out {
                b[(i, r)] = u[(i, r)] * root;
            }
            for j in 0..self.d_in {
                a[(r, j)] = root * v[(j, r)];
            }
        }
        let a_t = mat_to_f32_tensor(&a, &Device::Cpu)?;
        let b_t = mat_to_f32_tensor(&b, &Device::Cpu)?;
        let factors = Factors::from_tensors(&a_t, &b_t)?;
        let module_key = format!("layers.{}.mlp.shared_expert.down_proj", self.layer_idx);
        let mut modules = BTreeMap::new();
        modules.insert(module_key, factors);
        let adapter = Adapter {
            spec: LoraSpec {
                rank,
                alpha: rank as f64,
                layers: self.layer_idx..=self.layer_idx,
                attention: false,
                shared: true,
                routed: false,
            },
            modules,
        };
        let export = export_lora_to_compressed_delta_bundle(&adapter, out_path, export_opts)?;
        Ok((rank, export))
    }

    /// Persists full double-precision Woodbury state (`p_inv`, `dw`, `u0`) to a `.safetensors` file.
    pub fn save(&self, path: &Path) -> Result<()> {
        use ::safetensors::tensor::{Dtype as StDtype, TensorView};
        use std::collections::HashMap;

        let f64_bytes = |data: &[f64]| -> Vec<u8> {
            let mut out = Vec::with_capacity(data.len() * 8);
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        let p_bytes = f64_bytes(&self.rls.p_inv.data);
        let dw_bytes = f64_bytes(&self.rls.dw.data);
        let u0_bytes = f64_bytes(&self.u0.data);

        let mut views: Vec<(&str, TensorView<'_>)> = vec![
            (
                "p_inv",
                TensorView::new(StDtype::F64, vec![self.d_in, self.d_in], &p_bytes)
                    .map_err(hanzo_ml::Error::msg)?,
            ),
            (
                "dw",
                TensorView::new(StDtype::F64, vec![self.d_out, self.d_in], &dw_bytes)
                    .map_err(hanzo_ml::Error::msg)?,
            ),
        ];
        if self.u0.cols > 0 {
            views.push((
                "u0",
                TensorView::new(StDtype::F64, vec![self.d_in, self.u0.cols], &u0_bytes)
                    .map_err(hanzo_ml::Error::msg)?,
            ));
        }

        let mut meta = HashMap::new();
        meta.insert("format".into(), "hanzo-woodbury-alphaedit-v1".into());
        meta.insert("layer_idx".into(), self.layer_idx.to_string());
        meta.insert("d_out".into(), self.d_out.to_string());
        meta.insert("d_in".into(), self.d_in.to_string());
        meta.insert("r0".into(), self.u0.cols.to_string());
        meta.insert("n_updates".into(), self.rls.n_updates.to_string());
        meta.insert("ridge_mu".into(), format!("{:e}", self.ridge_mu));

        let bytes = ::safetensors::serialize(views, Some(meta)).map_err(hanzo_ml::Error::msg)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(hanzo_ml::Error::msg)?;
        }
        std::fs::write(path, bytes).map_err(hanzo_ml::Error::msg)?;
        Ok(())
    }

    /// Loads a persisted double-precision Woodbury AlphaEdit state from `.safetensors`.
    pub fn load(path: &Path) -> Result<Self> {
        use ::safetensors::SafeTensors;

        let raw = std::fs::read(path).map_err(hanzo_ml::Error::msg)?;
        let (_, header) = SafeTensors::read_metadata(&raw).map_err(hanzo_ml::Error::msg)?;
        let meta = header
            .metadata()
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("missing woodbury safetensors metadata"))?;
        let parse_usize = |k: &str| -> Result<usize> {
            meta.get(k)
                .ok_or_else(|| hanzo_ml::Error::msg(format!("missing woodbury meta '{k}'")))?
                .parse::<usize>()
                .map_err(hanzo_ml::Error::msg)
        };
        let layer_idx = parse_usize("layer_idx")?;
        let d_out = parse_usize("d_out")?;
        let d_in = parse_usize("d_in")?;
        let r0 = parse_usize("r0")?;
        let n_updates = parse_usize("n_updates")?;
        let ridge_mu: f64 = meta
            .get("ridge_mu")
            .ok_or_else(|| hanzo_ml::Error::msg("missing woodbury meta 'ridge_mu'"))?
            .parse()
            .map_err(hanzo_ml::Error::msg)?;

        let st = SafeTensors::deserialize(&raw).map_err(hanzo_ml::Error::msg)?;
        let read_mat = |name: &str, rows: usize, cols: usize| -> Result<Mat> {
            let tv = st.tensor(name).map_err(hanzo_ml::Error::msg)?;
            let b = tv.data();
            if b.len() != rows * cols * 8 {
                hanzo_ml::bail!(
                    "woodbury tensor '{name}' byte len {} != {}",
                    b.len(),
                    rows * cols * 8
                );
            }
            let data: Vec<f64> = b
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Mat::from_vec(rows, cols, data)
        };
        let p_inv = read_mat("p_inv", d_in, d_in)?;
        let dw = read_mat("dw", d_out, d_in)?;
        let u0 = if r0 > 0 {
            read_mat("u0", d_in, r0)?
        } else {
            Mat::zeros(d_in, 0)
        };
        Ok(Self {
            layer_idx,
            d_out,
            d_in,
            ridge_mu,
            u0,
            rls: WoodburyRlsState {
                p_inv,
                dw,
                n_updates,
            },
        })
    }
}

/// Incrementally updates a persisted [`PersistentWoodburyAlphaEdit`] state file with `examples`
/// (capturing ONLY the new examples, applying `< 1 ms` rank-`b` null-space Woodbury algebra, saving
/// the updated state, and exporting an updated `CompressedDeltaBundle`).
pub fn solve_tier2_woodbury_incremental(
    model: &ModelWeights,
    examples: &[Example],
    anchor_sequences: &[Vec<u32>],
    state_path: &Path,
    out_path: &Path,
    export_opts: &CompressedDeltaExportOptions,
    cfg: &Tier2AlphaEditConfig,
) -> Result<(Tier2AlphaEditReport, WoodburyUpdateStats)> {
    let t0 = Instant::now();
    if examples.is_empty() {
        hanzo_ml::bail!("solve_tier2_woodbury_incremental requires at least one example");
    }

    let dev = model.device.clone();
    let mut layer_idx_opt: Option<usize> = None;
    let mut x_mid_slices: Vec<Tensor> = Vec::new();
    let mut inj_slices: Vec<Tensor> = Vec::new();
    let mut base_moe_slices: Vec<Tensor> = Vec::new();
    let mut gate_slices: Vec<Tensor> = Vec::new();
    let mut edit_keys: Vec<Vec<f32>> = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    let mut d_in_opt: Option<usize> = None;

    for ex in examples {
        let pairs: Vec<(usize, u32)> = (1..ex.ids.len())
            .filter(|&t| ex.learn[t])
            .map(|t| (t - 1, ex.ids[t]))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let ids_t = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
        let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
        layer_idx_opt = Some(tail.layer_idx);
        let act_cpu = tail
            .act_unrot
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let (_seq, sff) = act_cpu.dims2()?;
        d_in_opt = Some(sff);
        let act_flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
        for (pos, target) in pairs {
            x_mid_slices.push(tail.x_mid.narrow(1, pos, 1)?);
            inj_slices.push(tail.inj.narrow(1, pos, 1)?);
            base_moe_slices.push(tail.base_moe_out.narrow(1, pos, 1)?);
            gate_slices.push(tail.shared_gate.narrow(0, pos, 1)?.unsqueeze(0)?);
            edit_keys.push(act_flat[pos * sff..(pos + 1) * sff].to_vec());
            targets.push(target);
        }
    }
    let m_edits = targets.len();
    if m_edits == 0 {
        hanzo_ml::bail!("solve_tier2_woodbury_incremental: zero learned tokens");
    }
    let layer_idx = layer_idx_opt.unwrap();
    let d_in = d_in_opt.unwrap();
    let x_mid_all = Tensor::cat(&x_mid_slices, 1)?.contiguous()?;
    let inj_all = Tensor::cat(&inj_slices, 1)?.contiguous()?;
    let base_moe_all = Tensor::cat(&base_moe_slices, 1)?.contiguous()?;
    let gate_all = Tensor::cat(&gate_slices, 1)?.contiguous()?;
    let d_out = base_moe_all.dim(2)?;
    let tail_dev = base_moe_all.device().clone();

    let w_out_t = model
        .dequantize_output_weight(base_moe_all.dtype())?
        .t()?
        .contiguous()?;
    let delta_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let targets_t = Tensor::new(targets.as_slice(), &dev)?;
    let m_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let v_var = Var::zeros((1, m_edits, d_out), DType::F32, &tail_dev)?;
    let mut target_steps_run = 0usize;
    let mut target_final_ce = f64::INFINITY;
    let mut target_min_margin = f32::NEG_INFINITY;

    for step in 1..=cfg.target_opt_steps.max(1) {
        let logits = model.eval_last_layer_tail_logits_cached(
            &x_mid_all,
            &inj_all,
            &base_moe_all,
            &gate_all,
            delta_var.as_tensor(),
            Some(&w_out_t),
        )?;
        let logits_2d = logits.squeeze(0)?.to_dtype(DType::F32)?;
        let log_probs = hanzo_nn::ops::log_softmax(&logits_2d, D::Minus1)?;
        let nll = log_probs
            .gather(&targets_t.unsqueeze(1)?, 1)?
            .squeeze(1)?
            .neg()?
            .mean_all()?;
        target_final_ce = f64::from(nll.to_scalar::<f32>()?);
        let (min_margin, hits) = compute_min_margin(&logits_2d, &targets)?;
        target_min_margin = min_margin;
        target_steps_run = step;
        if hits == m_edits && min_margin >= cfg.target_margin {
            break;
        }
        let loss = if cfg.target_l2_reg > 0.0 {
            let reg = (delta_var.as_tensor().sqr()?.mean_all()? * cfg.target_l2_reg)?;
            let reg = if !reg.device().same_device(nll.device()) {
                reg.to_device(nll.device())?
            } else {
                reg
            };
            (nll + reg)?
        } else {
            nll
        };
        let grads = loss.backward()?;
        let Some(g) = grads.get(delta_var.as_tensor()) else {
            hanzo_ml::bail!("Tier 2 Woodbury target solve received None gradient for delta_var");
        };
        let g_f32 = g.to_dtype(DType::F32)?;
        let step_i32 = step as i32;
        let upd = Update {
            lr: cfg.target_opt_lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            scale_m: 1.0 / (1.0 - 0.9f64.powi(step_i32)),
            scale_v: 1.0 / (1.0 - 0.999f64.powi(step_i32)),
            grad_scale: 1.0,
        };
        adamw(&delta_var, &g_f32, &m_var, &v_var, &upd)?;
    }
    drop(w_out_t);

    let v_flat = delta_var
        .as_tensor()
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut edit_vals: Vec<Vec<f32>> = Vec::with_capacity(m_edits);
    for i in 0..m_edits {
        edit_vals.push(v_flat[i * d_out..(i + 1) * d_out].to_vec());
    }
    let k_edit = mat_from_row_vectors(&edit_keys, d_in)?;
    let v_edit = mat_from_row_vectors(&edit_vals, d_out)?;
    let res_before = v_edit.frobenius_norm();

    let (mut state, num_anchor_keys) = if state_path.is_file() {
        let loaded = PersistentWoodburyAlphaEdit::load(state_path)?;
        if loaded.layer_idx != layer_idx || loaded.d_in != d_in || loaded.d_out != d_out {
            hanzo_ml::bail!(
                "Woodbury state {} mismatch: file=(L{}, {}x{}) vs model=(L{}, {}x{})",
                state_path.display(),
                loaded.layer_idx,
                loaded.d_out,
                loaded.d_in,
                layer_idx,
                d_out,
                d_in
            );
        }
        let n_prot = loaded.kept_protected_dims();
        (loaded, n_prot)
    } else {
        let mut anchor_keys: Vec<Vec<f32>> = Vec::new();
        let max_anchor_cols =
            ((d_in as f64) * cfg.max_anchor_subspace_fraction.clamp(0.0, 0.9)).floor() as usize;
        if max_anchor_cols > 0 {
            for seq in anchor_sequences {
                if seq.is_empty() {
                    continue;
                }
                let ids_t = Tensor::new(seq.as_slice(), &dev)?.unsqueeze(0)?;
                let tail = model.capture_last_layer_alphaedit_tail(&ids_t)?;
                let act_cpu = tail
                    .act_unrot
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                let (s_len, sff) = act_cpu.dims2()?;
                if sff != d_in {
                    continue;
                }
                let flat = act_cpu.flatten_all()?.to_vec1::<f32>()?;
                let last_p = s_len - 1;
                anchor_keys.push(flat[last_p * sff..(last_p + 1) * sff].to_vec());
                if anchor_keys.len() >= max_anchor_cols {
                    break;
                }
                for p in 0..last_p {
                    if anchor_keys.len() >= max_anchor_cols {
                        break;
                    }
                    anchor_keys.push(flat[p * sff..(p + 1) * sff].to_vec());
                }
            }
        }
        let k_anchor = if anchor_keys.is_empty() {
            None
        } else {
            Some(mat_from_row_vectors(&anchor_keys, d_in)?)
        };
        let s = PersistentWoodburyAlphaEdit::new(
            layer_idx,
            d_out,
            d_in,
            k_anchor.as_ref(),
            cfg.ridge_mu,
            cfg.null_threshold,
        )?;
        (s, anchor_keys.len())
    };

    let upd_stats = state.update_kv(&k_edit, &v_edit)?;
    state.save(state_path)?;
    let (eff_rank, export) =
        state.export_compressed_delta_bundle(cfg.max_rank, out_path, export_opts)?;

    let w_out_verify = model
        .dequantize_output_weight(base_moe_all.dtype())?
        .t()?
        .contiguous()?;
    let (q_min_margin, q_hits, q_res_after) = verify_exported_bundle_on_tail(
        model,
        out_path,
        layer_idx,
        &x_mid_all,
        &inj_all,
        &base_moe_all,
        &gate_all,
        &targets,
        &w_out_verify,
        &k_edit,
        &v_edit,
    )?;
    drop(w_out_verify);

    let pres_drift = if state.u0.cols > 0 {
        state.rls.dw.matmul(&state.u0)?.frobenius_norm()
    } else {
        0.0
    };
    let final_res_after = upd_stats.batch_residual_after.max(q_res_after);
    let report = Tier2AlphaEditReport {
        layer_idx,
        module_key: format!("layers.{layer_idx}.mlp.shared_expert.down_proj"),
        num_edit_positions: m_edits,
        num_anchor_keys,
        kept_protected_dims: state.kept_protected_dims(),
        effective_rank: eff_rank,
        target_opt_steps_run: target_steps_run,
        target_final_ce,
        target_min_margin,
        applied_token_accuracy: q_hits as f64 / m_edits as f64,
        applied_min_margin: q_min_margin,
        edit_residual_before: res_before,
        edit_residual_after: final_res_after,
        edit_relative_error: final_res_after / res_before.max(1e-12),
        preservation_drift: pres_drift,
        delta_frobenius: upd_stats.delta_frobenius,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        export,
    };
    Ok((report, upd_stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::quantized_zen6::tests::tiny_model;
    use crate::models::zen7_adapters::CompressedDeltaSpec;
    use hanzo_quant::FactorEncoding;

    fn argmax_last(logits: &Tensor) -> Result<u32> {
        let s = logits.dim(1)?;
        let last = logits
            .narrow(1, s - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in last.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Ok(best_i as u32)
    }

    /// Two cumulative INT8 project revisions against the same frozen tiny CPU model.
    /// This tests the solver and request routing, not held-out model accuracy.
    #[test]
    fn two_project_edits_retain_recall_and_restore_first_revision() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _, dir) = tiny_model(&dev, DType::F32)?;
        model.set_base_dir(dir.path().to_path_buf());
        let prompts = [vec![1u32, 7, 13, 21], vec![6u32, 33, 17, 28]];
        let anchor = vec![2u32, 9, 14, 25];
        let score = |m: &ModelWeights, ids: &[u32], sku: Option<&str>| -> Result<Tensor> {
            m.reset_single_slot_cache()?;
            m.forward_with_batch_memory_and_adapters(
                &Tensor::new(ids, &dev)?.unsqueeze(0)?,
                &[vec![]],
                &[0],
                vec![(0, ids.len())],
                None,
                &[crate::memory::RequestMemoryScope::none()],
                &[None],
                &[],
                &[sku.map(str::to_string)],
            )
        };
        let diff = |a: &Tensor, b: &Tensor| a.sub(b)?.abs()?.max_all()?.to_scalar::<f32>();
        let base = [
            score(&model, &prompts[0], None)?,
            score(&model, &prompts[1], None)?,
        ];
        let control = score(&model, &anchor, None)?;
        let targets = [
            (argmax_last(&base[0])? + 20) % 100,
            (argmax_last(&base[1])? + 37) % 100,
        ];
        let mut examples = Vec::new();
        let mut first = Vec::new();
        for (i, sku) in ["project-r1", "project-r2"].into_iter().enumerate() {
            assert_ne!(argmax_last(&base[i])?, targets[i]);
            examples.push(Example::from_turns(&[
                (prompts[i].clone(), false),
                (vec![targets[i]], true),
            ]));
            let path = dir.path().join(format!("{sku}.safetensors"));
            let report = solve_tier2_alphaedit_compressed_delta(
                &model,
                &examples,
                std::slice::from_ref(&anchor),
                &path,
                &CompressedDeltaExportOptions {
                    encoding: FactorEncoding::Int8PerRow,
                    parent_base_sha256: None,
                    base_model: Some("zen7-tiny-test".into()),
                    gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
                },
                &Tier2AlphaEditConfig::default(),
            )?;
            let spec = CompressedDeltaSpec::from_path(sku, &path)
                .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
            model
                .register_compressed_delta_bundle(spec)
                .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
            for j in 0..2 {
                let logits = score(&model, &prompts[j], Some(sku))?;
                if j <= i {
                    assert_eq!(argmax_last(&logits)?, targets[j]);
                }
                if i == 0 {
                    first.push(logits);
                }
                assert_eq!(diff(&base[j], &score(&model, &prompts[j], None)?)?, 0.0);
            }
            let drift = diff(&control, &score(&model, &anchor, Some(sku))?)?;
            assert!(drift < 0.05);
            eprintln!(
                "{sku} recall={}/{} anchor_max_diff={drift} rank_error={}",
                i + 1,
                i + 1,
                report.edit_relative_error
            );
        }
        assert!(model.unmount_compressed_delta_bundle("project-r2"));
        for j in 0..2 {
            assert_eq!(
                diff(&first[j], &score(&model, &prompts[j], Some("project-r1"))?)?,
                0.0
            );
        }
        assert!(model.unmount_compressed_delta_bundle("project-r1"));
        assert_eq!(model.compressed_delta_resident_bytes(), 0);
        Ok(())
    }

    #[test]
    fn tier2_closed_form_alphaedit_solves_and_mounts_in_compressed_delta_pool() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _cfg, dir) = tiny_model(&dev, DType::F32)?;
        model.set_base_dir(dir.path().to_path_buf());

        let prompt_ids = vec![1u32, 7, 13, 21];
        let anchor_ids = vec![2u32, 9, 14, 25];

        // Baseline logits before editing
        let p_t = Tensor::new(prompt_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let a_t = Tensor::new(anchor_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let base_prompt_logits = model.forward_train(&p_t)?;
        let base_anchor_logits = model.forward_train(&a_t)?;
        let base_pred = argmax_last(&base_prompt_logits)?;
        let target_tok = (base_pred + 17) % 100 + 3;
        assert_ne!(target_tok, base_pred);

        // Compile via Tier 2 Closed-Form AlphaEdit (zero backbone backprop!)
        let ex = Example::from_turns(&[(prompt_ids.clone(), false), (vec![target_tok], true)]);
        let out_bundle = dir.path().join("tier2_alphaedit_int8.safetensors");
        let export_opts = CompressedDeltaExportOptions {
            encoding: FactorEncoding::Int8PerRow,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-test".into()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let report = solve_tier2_alphaedit_compressed_delta(
            &model,
            &[ex],
            &[anchor_ids.clone()],
            &out_bundle,
            &export_opts,
            &Tier2AlphaEditConfig {
                ridge_mu: 1e-3,
                ..Tier2AlphaEditConfig::default()
            },
        )?;

        assert_eq!(report.num_edit_positions, 1);
        assert!(report.kept_protected_dims >= 1);
        assert!(
            report.preservation_drift < 1e-6,
            "AlphaEdit anchor subspace drift should be ~0, got {:e}",
            report.preservation_drift
        );
        assert!(
            report.edit_relative_error < 1e-2,
            "edit relative error too high: {}",
            report.edit_relative_error
        );

        // Mount into live zero-materialization CompressedDeltaPool and verify:
        // 1. Edited SKU flips generated argmax to target_tok.
        // 2. Base SKU (None) remains bit-exact 0.0 while mounted.
        // 3. Anchor prompt logits under mounted SKU stay nearly identical to base (INT8 noise only).
        // 4. Unmount restores resident_bytes == 0 and bit-exact 0.0 logits.
        let cspec = CompressedDeltaSpec::from_path("tier2-sku", &out_bundle)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        model
            .register_compressed_delta_bundle(cspec)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

        let eval_seq = |m: &ModelWeights, ids: &[u32], sku: Option<&str>| -> Result<Tensor> {
            m.reset_single_slot_cache()?;
            let t = Tensor::new(ids, &dev)?.unsqueeze(0)?;
            let scopes = [crate::memory::RequestMemoryScope::none()];
            let snaps = [None];
            let adapters = [sku.map(str::to_string)];
            m.forward_with_batch_memory_and_adapters(
                &t,
                &[vec![]],
                &[0],
                vec![(0, ids.len())],
                None,
                &scopes,
                &snaps,
                &[],
                &adapters,
            )
        };

        let adapted_prompt_logits = eval_seq(&model, &prompt_ids, Some("tier2-sku"))?;
        assert_eq!(
            argmax_last(&adapted_prompt_logits)?,
            target_tok,
            "Tier 2 INT8 CompressedDeltaBundle failed to flip generated next token"
        );

        let base_while_mounted = eval_seq(&model, &prompt_ids, None)?;
        let base_diff = base_while_mounted
            .sub(&base_prompt_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(
            base_diff, 0.0,
            "base SKU must stay bit-exact 0.0 while mounted"
        );

        let adapted_anchor_logits = eval_seq(&model, &anchor_ids, Some("tier2-sku"))?;
        let anchor_diff = adapted_anchor_logits
            .sub(&base_anchor_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            anchor_diff < 5e-2,
            "AlphaEdit null-space anchor logit drift too large after INT8 quantization: {anchor_diff}"
        );

        assert!(model.unmount_compressed_delta_bundle("tier2-sku"));
        assert_eq!(model.compressed_delta_resident_bytes(), 0);
        let rolled_back = eval_seq(&model, &prompt_ids, None)?;
        let rb_diff = rolled_back
            .sub(&base_prompt_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(rb_diff, 0.0, "rollback must be bit-exact 0.0");
        Ok(())
    }

    #[test]
    fn persistent_woodbury_incremental_matches_batch_alphaedit_and_preserves_nullspace(
    ) -> Result<()> {
        use crate::memory::solver::solve_alpha_edit_dual_low_rank;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let state_path = dir.path().join("woodbury_state.safetensors");
        let (d_out, d_in, n1, n2, n_anc) = (24, 32, 3, 4, 8);
        let det_mat = |rows: usize, cols: usize, seed: u64| -> Mat {
            let mut m = Mat::zeros(rows, cols);
            let mut x = seed;
            for r in 0..rows {
                for c in 0..cols {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((x >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
                    m[(r, c)] = u;
                }
            }
            m
        };
        let k1 = det_mat(d_in, n1, 101);
        let v1 = det_mat(d_out, n1, 202);
        let k2 = det_mat(d_in, n2, 303);
        let v2 = det_mat(d_out, n2, 404);
        let k_anc = det_mat(d_in, n_anc, 505);

        // Full-batch AlphaEdit over [k1, k2]
        let mut k_all = Mat::zeros(d_in, n1 + n2);
        let mut v_all = Mat::zeros(d_out, n1 + n2);
        for c in 0..n1 {
            for r in 0..d_in {
                k_all[(r, c)] = k1[(r, c)];
            }
            for r in 0..d_out {
                v_all[(r, c)] = v1[(r, c)];
            }
        }
        for c in 0..n2 {
            for r in 0..d_in {
                k_all[(r, n1 + c)] = k2[(r, c)];
            }
            for r in 0..d_out {
                v_all[(r, n1 + c)] = v2[(r, c)];
            }
        }
        let batch =
            solve_alpha_edit_dual_low_rank(&k_all, &v_all, Some(&k_anc), n1 + n2, 1e-3, 1e-3)?;
        let dw_batch = batch.b.matmul(&batch.a)?;

        // Incremental Woodbury: update batch 1 -> save -> reload -> update batch 2
        let mut st = PersistentWoodburyAlphaEdit::new(3, d_out, d_in, Some(&k_anc), 1e-3, 1e-3)?;
        let u1 = st.update_kv(&k1, &v1)?;
        assert_eq!(u1.total_positions, n1);
        st.save(&state_path)?;

        let mut reloaded = PersistentWoodburyAlphaEdit::load(&state_path)?;
        let u2 = reloaded.update_kv(&k2, &v2)?;
        assert_eq!(u2.total_positions, n1 + n2);

        let diff = reloaded.rls.dw.sub(&dw_batch)?.max_abs();
        assert!(
            diff < 1e-8,
            "incremental Woodbury diverged from full-batch AlphaEdit: max_abs={diff:e}"
        );
        let anchor_drift = reloaded.rls.dw.matmul(&k_anc)?.frobenius_norm();
        assert!(
            anchor_drift < 1e-9,
            "incremental Woodbury violated anchor null-space: drift={anchor_drift:e}"
        );
        Ok(())
    }

    #[test]
    fn multilayer_memit_alphaedit_distributes_across_layers_and_rolls_back_exact() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _cfg, dir) = tiny_model(&dev, DType::F32)?;
        model.set_base_dir(dir.path().to_path_buf());
        let n_layers = model.num_layers();
        assert!(
            n_layers >= 2,
            "tiny_model must have >= 2 layers for multi-layer test"
        );

        let prompt_ids = vec![1u32, 7, 13, 21];
        let anchor_ids = vec![2u32, 9, 14, 25];

        let p_t = Tensor::new(prompt_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let base_logits = model.forward_train(&p_t)?;
        let base_pred = argmax_last(&base_logits)?;
        let target_tok = (base_pred + 19) % 100 + 3;
        assert_ne!(target_tok, base_pred);

        let ex = Example::from_turns(&[(prompt_ids.clone(), false), (vec![target_tok], true)]);
        let out_bundle = dir.path().join("multilayer_memit_int8.safetensors");
        let export_opts = CompressedDeltaExportOptions {
            encoding: FactorEncoding::Int8PerRow,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-multilayer".into()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let cfg = Tier2AlphaEditConfig {
            num_layers: n_layers.min(2),
            max_rank: 4,
            ridge_mu: 0.05,
            ..Tier2AlphaEditConfig::default()
        };
        let report = solve_multilayer_alphaedit_compressed_delta(
            &model,
            &[ex],
            &[anchor_ids],
            &out_bundle,
            &export_opts,
            &cfg,
        )?;
        assert!(
            report.export.modules_exported >= 2,
            "expected >= 2 layers exported in multi-layer MEMIT bundle, got {}",
            report.export.modules_exported
        );

        let cspec = CompressedDeltaSpec::from_path("zen7-multilayer", &out_bundle)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        model
            .register_compressed_delta_bundle(cspec)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

        let eval_seq = |m: &ModelWeights, ids: &[u32], sku: Option<&str>| -> Result<Tensor> {
            m.reset_single_slot_cache()?;
            let t = Tensor::new(ids, &dev)?.unsqueeze(0)?;
            let scopes = [crate::memory::RequestMemoryScope::none()];
            let snaps = [None];
            let adapters = [sku.map(str::to_string)];
            m.forward_with_batch_memory_and_adapters(
                &t,
                &[vec![]],
                &[0],
                vec![(0, ids.len())],
                None,
                &scopes,
                &snaps,
                &[],
                &adapters,
            )
        };

        let edited_logits = eval_seq(&model, &prompt_ids, Some("zen7-multilayer"))?;
        let edited_pred = argmax_last(&edited_logits)?;
        assert_eq!(
            edited_pred, target_tok,
            "multi-layer MEMIT-AlphaEdit failed to flip argmax to target_tok"
        );

        let base_while_mounted = eval_seq(&model, &prompt_ids, None)?;
        let base_diff = (base_while_mounted - &base_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(
            base_diff, 0.0,
            "base SKU must stay bit-exact 0.0 while mounted"
        );

        // Exact rollback check
        assert!(model.unmount_compressed_delta_bundle("zen7-multilayer"));
        let rb_logits = eval_seq(&model, &prompt_ids, None)?;
        let rb_diff = (rb_logits - base_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(rb_diff, 0.0, "multi-layer rollback must be bit-exact 0.0");
        Ok(())
    }

    /// Reproduces Jason Perlow's Neural Edit regression (heavy ridge `0.25` + `m_edits > max_rank`
    /// + anchor overlap) and proves null-space-projected low-rank refinement runs `> 0` steps,
    /// drives residual & applied margin to convergence (`100%` token recall on the exact training
    /// sequence under mounted `eval-probe` SKU), and preserves anchor/control logits near zero.
    #[test]
    fn tier2_nullspace_refinement_converges_when_ridge_or_rank_would_stall() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _cfg, dir) = tiny_model(&dev, DType::F32)?;
        model.set_base_dir(dir.path().to_path_buf());

        let prompt_ids = vec![1u32, 7, 13, 21];
        let answer_ids = vec![31u32, 42, 53, 64, 75, 86];
        let anchor_ids = vec![2u32, 9, 14, 25];

        let a_t = Tensor::new(anchor_ids.as_slice(), &dev)?.unsqueeze(0)?;
        let base_anchor_logits = model.forward_train(&a_t)?;
        let base_anchor_pred = argmax_last(&base_anchor_logits)?;

        // Deliberately use old over-damped ridge_mu=0.25 AND max_rank=3 < answer_ids.len()=6
        // (the exact regime that previously stalled at ~47% residual error and failed recall!).
        let ex = Example::from_turns(&[(prompt_ids.clone(), false), (answer_ids.clone(), true)]);
        let out_bundle = dir.path().join("tier2_refined_int8.safetensors");
        let export_opts = CompressedDeltaExportOptions {
            encoding: FactorEncoding::Int8PerRow,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-refined".into()),
            gdn_tiled_v_heads: model.gdn_tiled_v_heads(),
        };
        let report = solve_tier2_alphaedit_compressed_delta(
            &model,
            &[ex.clone()],
            &[anchor_ids.clone()],
            &out_bundle,
            &export_opts,
            &Tier2AlphaEditConfig {
                max_rank: 3,
                ridge_mu: 0.25,
                target_margin: 3.0,
                ..Tier2AlphaEditConfig::default()
            },
        )?;

        assert!(
            report.target_opt_steps_run > 0,
            "optimization steps must be > 0, got {}",
            report.target_opt_steps_run
        );
        assert!(
            report.applied_token_accuracy >= 1.0,
            "expected 100% applied token accuracy on exported INT8 bundle, got {:.3} (min_margin={:.3}, rel_err={:.3})",
            report.applied_token_accuracy,
            report.applied_min_margin,
            report.edit_relative_error
        );
        assert!(
            report.applied_min_margin > 0.0,
            "expected positive applied margin, got {}",
            report.applied_min_margin
        );
        assert!(
            report.edit_relative_error < 0.15,
            "residual must converge cleanly (not stall at ~47%), got rel_err={:.3}",
            report.edit_relative_error
        );
        assert!(
            report.preservation_drift < 1e-5,
            "null-space refinement must preserve anchor subspace (drift={:e})",
            report.preservation_drift
        );

        // Mount under an eval-probe SKU in live CompressedDeltaPool and verify EVERY taught
        // token recalls via greedy argmax while the anchor control stays unchanged!
        let probe_sku = "eval:probe-1:local:project:demo:rev:r1";
        let cspec = CompressedDeltaSpec::from_path(probe_sku, &out_bundle)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        model
            .register_compressed_delta_bundle(cspec)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

        let eval_seq = |m: &ModelWeights, ids: &[u32], sku: Option<&str>| -> Result<Tensor> {
            m.reset_single_slot_cache()?;
            let t = Tensor::new(ids, &dev)?.unsqueeze(0)?;
            let scopes = [crate::memory::RequestMemoryScope::none()];
            let snaps = [None];
            let adapters = [sku.map(str::to_string)];
            m.forward_with_batch_memory_and_adapters(
                &t,
                &[vec![]],
                &[0],
                vec![(0, ids.len())],
                None,
                &scopes,
                &snaps,
                &[],
                &adapters,
            )
        };

        // Autoregressive greedy recall of the full taught sequence under mounted eval-probe SKU!
        let mut ctx = prompt_ids.clone();
        for &expected_tok in &answer_ids {
            let logits = eval_seq(&model, &ctx, Some(probe_sku))?;
            let pred = argmax_last(&logits)?;
            assert_eq!(
                pred, expected_tok,
                "eval-probe mounted delta failed autoregressive recall at prefix {ctx:?}"
            );
            ctx.push(pred);
        }

        // Control prompt argmax unchanged and drift tiny.
        let adapted_anchor_logits = eval_seq(&model, &anchor_ids, Some(probe_sku))?;
        assert_eq!(argmax_last(&adapted_anchor_logits)?, base_anchor_pred);
        let anchor_diff = (adapted_anchor_logits - &base_anchor_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            anchor_diff < 0.25,
            "anchor logit drift too large after INT8 quantization: {anchor_diff}"
        );
        Ok(())
    }

    #[test]
    fn tier2_thinking_chat_template_variants_and_in_process_eval_pass() -> Result<()> {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::{AddedToken, Tokenizer};

        let dev = Device::Cpu;
        let (model, _cfg, dir) = tiny_model(&dev, DType::F32)?;

        let vocab: ahash::AHashMap<String, u32> = [
            ("<unk>", 0),
            ("what", 1),
            ("is", 2),
            ("the", 3),
            ("code", 4),
            ("for", 5),
            ("aurora", 6),
            ("cobalt", 7),
            ("capital", 8),
            ("france", 9),
            ("paris", 10),
            ("ok", 11),
            ("user", 12),
            ("assistant", 13),
            ("\n", 14),
            ("project", 15),
            ("rule", 16),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .map_err(hanzo_ml::Error::msg)?;
        let mut tok = Tokenizer::new(wl);
        tok.with_pre_tokenizer(Some(Whitespace));
        tok.add_special_tokens(&[
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<think>", true),
            AddedToken::from("</think>", true),
        ]);

        let tmpl_str = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}";
        let mut ct = crate::pipeline::chat_template::ChatTemplate::default();
        ct.chat_template = Some(crate::pipeline::chat_template::ChatTemplateValue(
            either::Either::Left(tmpl_str.to_string()),
        ));
        ct.eos_token = Some(crate::pipeline::chat_template::BeginEndUnkPadTok(
            either::Either::Left("<|im_end|>".to_string()),
        ));

        let variants = render_training_prompt_answer_variants(
            &tok,
            Some(&ct),
            "what is the code for aurora",
            "cobalt",
        );
        assert_eq!(
            variants.len(),
            2,
            "thinking template must emit both enable_thinking=false and enable_thinking=true variants"
        );
        assert!(variants[0].0.contains("<think>\n\n</think>\n\n"));
        assert!(variants[1].0.ends_with("<think>\n"));
        assert!(variants[1].1.contains("</think>"));

        let out_bundle = dir.path().join("inproc_eval.safetensors");
        let spec = InProcessTier2CompileSpec {
            examples: vec![("what is the code for aurora".into(), "cobalt".into())],
            anchor_prompts: vec!["what is the capital france".into()],
            out_bundle: out_bundle.clone(),
            woodbury_state: None,
            max_rank: 8,
            encoding: FactorEncoding::Int8PerRow,
            ridge_mu: 1e-3,
            null_threshold: 1e-3,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-test".into()),
            edit_layers: Some(1),
            target_opt_steps: Some(80),
            target_margin: Some(3.0),
        };
        let rep = compile_tier2_in_process_with_template(&model, &tok, Some(&ct), &spec)?;
        assert!(rep.target_opt_steps_run > 0);
        assert!(rep.applied_token_accuracy >= 1.0);

        let eval_rep = evaluate_tier2_delta_in_process(
            &model,
            &tok,
            Some(&ct),
            &Tier2DeltaEvalSpec {
                bundle_path: out_bundle,
                train_examples: vec![("what is the code for aurora".into(), "cobalt".into())],
                heldout_prompts: vec!["project rule aurora".into()],
                control_prompts: vec!["what is the capital france".into()],
            },
        )?;
        assert!(eval_rep.passed, "in-process eval must pass: {eval_rep:?}");
        assert_eq!(eval_rep.train_token_accuracy, 1.0);
        assert_eq!(eval_rep.control_argmax_retention, 1.0);
        assert!(eval_rep.heldout_prompts_evaluated >= 1);
        Ok(())
    }
}
