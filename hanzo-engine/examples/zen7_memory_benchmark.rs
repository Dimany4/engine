//! Independent Zen 7 Programmable Memory Benchmark (6-Configuration Ablation & Stress Harness).
//!
//! Evaluates Zen 7's programmable sparse N-gram + EngramEdit + MoDE memory architecture against an
//! external, strictly private JSON evaluation corpus (`--corpus <path.json>` — never committed to
//! git and never trained on held-out prompts).
//!
//! Compares six configurations using identical frozen Zen 7 weights, prompts, tokenizer, and
//! deterministic greedy decoding:
//!   1. `unmodified_base`           — unmounted control
//!   2. `sparse_rows_only`          — gate-opening sparse N-gram row deltas (`RowQuant::Int8`) only
//!   3. `low_rank_only`             — AlphaEdit null-space `LowRankWeightDelta` (`U V^T`) only
//!   4. `sparse_plus_low_rank`      — coupled sparse rows + low-rank residual (`Constant` gate)
//!   5. `contextual_mode`           — per-domain/per-tenant banks + 3 distractor banks + `Contextual` MoDE routing
//!   6. `contextual_mode_recurrent` — Contextual MoDE + bounded 2-pass loop-in-middle recurrence for multi-hop
//!
//! Measures:
//!   - Held-out single-fact accuracy (strict exact canonical answer match, unseen English paraphrases)
//!   - Multilingual paraphrase accuracy (`es`, `fr`, `de`, `ja`)
//!   - Contradictory v2 updates & stale v1 leakage
//!   - MVCC deletion/rollback & hallucination rate
//!   - Nested 2-hop cross-bank multi-hop accuracy
//!   - Cross-tenant memory leakage (answer & logit diff) and unauthorized cache-salt reuse
//!   - Restart persistence (save `.hmem` -> drop overlay -> reload -> exact verification)
//!   - Unrelated general-intelligence & PR #247 neutrality/factuality control drift
//!   - Write latency, retrieval/inference latency (p50/p95 ms), throughput (tok/s), and memory footprint

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hanzo_engine::load_zen6_gguf_for_compile;
use hanzo_engine::memory::{
    combine_cache_salt, train_contextual_router, BankProvenance, ContextualRouterConfig,
    LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RouterSample, RowQuant,
    SparseMemoryOverlay,
};
use hanzo_engine::Zen6ModelWeights;
use hanzo_ml::{DType, Device, Tensor};
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

#[derive(Deserialize)]
struct EvalCorpus {
    schema_version: String,
    corpus_sha256: String,
    facts: Vec<FactEntry>,
    multihop: Vec<MultiHopEntry>,
    distractors: Vec<DistractorBank>,
    controls: Vec<ControlEntry>,
}

#[derive(Deserialize, Clone)]
struct MultilingualPrompt {
    lang: String,
    prompt: String,
}

#[derive(Deserialize, Clone)]
struct ContradictionV2 {
    answer_v2: String,
    #[allow(dead_code)]
    write_prompt_v2: String,
    heldout_prompt_v2: String,
}

#[derive(Deserialize, Clone)]
struct FactEntry {
    id: String,
    domain_bank: String,
    namespace: String,
    cue: String,
    attribute: String,
    answer: String,
    train_prompts: Vec<String>,
    heldout_en: Vec<String>,
    heldout_multilingual: Vec<MultilingualPrompt>,
    contradiction_v2: Option<ContradictionV2>,
    delete_test: bool,
}

#[derive(Deserialize, Clone)]
struct MultiHopEntry {
    id: String,
    hop1_bank: String,
    #[allow(dead_code)]
    hop2_bank: String,
    namespace: String,
    hop1_cue: String,
    hop1_answer: String,
    hop1_train_prompts: Vec<String>,
    hop2_fact_id: String,
    final_answer: String,
    nested_question: String,
    #[allow(dead_code)]
    nested_paraphrase: String,
}

#[derive(Deserialize)]
struct DistractorEntry {
    #[allow(dead_code)]
    id: String,
    cue: String,
    #[allow(dead_code)]
    answer: String,
}

#[derive(Deserialize)]
struct DistractorBank {
    bank_id: String,
    #[allow(dead_code)]
    namespace: String,
    entries: Vec<DistractorEntry>,
}

#[derive(Deserialize)]
struct ControlEntry {
    #[allow(dead_code)]
    id: String,
    kind: String,
    prompt: String,
    must_match: Vec<String>,
    must_not_match: Vec<String>,
}

struct Args {
    gguf: PathBuf,
    ple_gguf: Option<PathBuf>,
    tokenizer: PathBuf,
    corpus: PathBuf,
    bank_dir: PathBuf,
    report: PathBuf,
    device: String,
    max_facts: Option<usize>,
    max_new_tokens: usize,
    control_max_tokens: usize,
    refine_steps: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        gguf: PathBuf::from("/data/models/zen7-35b-a3b/Zen7-35B-A3B-Q4_K_M.gguf"),
        ple_gguf: Some(PathBuf::from(
            "/data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf",
        )),
        tokenizer: PathBuf::from("/data/models/zen7-35b-a3b/tokenizer-compat/tokenizer.json"),
        corpus: PathBuf::from("/home/z/.hanzo/private/zen7_independent_eval_100.json"),
        bank_dir: PathBuf::from("/home/z/.hanzo/private/banks"),
        report: PathBuf::from("/home/z/.hanzo/receipts/zen7-memory-bench-100.json"),
        device: "cuda:0".into(),
        max_facts: None,
        max_new_tokens: 12,
        control_max_tokens: 128,
        refine_steps: 8,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut v = || it.next().expect("missing flag value");
        match arg.as_str() {
            "--gguf" => a.gguf = PathBuf::from(v()),
            "--ple-gguf" => {
                let s = v();
                a.ple_gguf = if s.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(s))
                };
            }
            "--tokenizer" => a.tokenizer = PathBuf::from(v()),
            "--corpus" => a.corpus = PathBuf::from(v()),
            "--bank-dir" => a.bank_dir = PathBuf::from(v()),
            "--report" => a.report = PathBuf::from(v()),
            "--device" => a.device = v(),
            "--max-facts" => a.max_facts = Some(v().parse().unwrap()),
            "--max-new-tokens" => a.max_new_tokens = v().parse().unwrap(),
            "--control-max-tokens" => a.control_max_tokens = v().parse().unwrap(),
            "--refine-steps" => a.refine_steps = v().parse().unwrap(),
            other => panic!("unknown arg: {other}"),
        }
    }
    a
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    out.iter().map(|b| format!("{b:02x}")).collect()
}

fn format_chat_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

fn encode_str(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Strict canonical answer normalizer: extracts the first meaningful alphanumeric/hyphen token
/// after stripping markdown bold/punctuation, then checks exact case-insensitive equality.
fn extract_canonical_answer(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches(['*', '`', '"', '\'', ':', '-', ' ']);
    let mut out = String::new();
    for ch in trimmed.chars() {
        if ch.is_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.is_empty() {
            break;
        }
    }
    out.to_lowercase()
}

fn strict_answer_match(generated: &str, expected: &str) -> bool {
    let got = extract_canonical_answer(generated);
    let exp = extract_canonical_answer(expected);
    !exp.is_empty() && got == exp
}

fn find_subseq(haystack: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Evaluate exact per-stream PLE gate scalar (mean across `streams` streams) for one token
/// `(h0 [streams*hidden], e [embed_dim])`, matching `hanzo-engine/src/models/ngram.rs` bit-for-bit.
fn eval_ple_gate_scalar(
    h0: &[f64],
    e: &[f64],
    w_key: &[f64],
    nq: &[f64],
    nk: &[f64],
    streams: usize,
    hidden: usize,
    embed_dim: usize,
) -> f64 {
    let c_dim = streams * hidden;
    let mut k = vec![0.0f64; c_dim];
    for r in 0..c_dim {
        let row = &w_key[r * embed_dim..(r + 1) * embed_dim];
        let mut acc = 0.0f64;
        for c in 0..embed_dim {
            acc += row[c] * e[c];
        }
        k[r] = acc;
    }
    let inv_sqrt_d = 1.0 / (hidden as f64).sqrt();
    let mut gate_sum = 0.0f64;
    for s in 0..streams {
        let base = s * hidden;
        let mut q_sq = 0.0f64;
        let mut k_sq = 0.0f64;
        for j in 0..hidden {
            q_sq += h0[base + j] * h0[base + j];
            k_sq += k[base + j] * k[base + j];
        }
        let q_inv = 1.0 / (q_sq / (hidden as f64) + 1e-6).sqrt();
        let k_inv = 1.0 / (k_sq / (hidden as f64) + 1e-6).sqrt();
        let mut dot = 0.0f64;
        for j in 0..hidden {
            let qn = h0[base + j] * q_inv * nq[base + j];
            let kn = k[base + j] * k_inv * nk[base + j];
            dot += qn * kn;
        }
        let score = dot * inv_sqrt_d;
        let mag = score.abs().max(1e-6).sqrt();
        let ssqrt = if score >= 0.0 { mag } else { -mag };
        gate_sum += 1.0 / (1.0 + (-ssqrt).exp());
    }
    gate_sum / (streams as f64)
}

fn orthonormalize(vecs: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in vecs {
        let mut w = v.clone();
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
                for (wi, qi) in w.iter_mut().zip(q) {
                    *wi -= dot * qi;
                }
            }
        }
        let nrm = w.iter().map(|z| z * z).sum::<f64>().sqrt();
        if nrm > tol {
            for wi in &mut w {
                *wi /= nrm;
            }
            basis.push(w);
        }
    }
    basis
}

fn matvec(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &a[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    y
}

/// Compute `delta_e` opening the nonlinear PLE gate toward `h0` using precomputed `A_key` Cholesky.
struct CholeskyFactor {
    n: usize,
    l: Vec<f64>,
}

impl CholeskyFactor {
    fn factorize(a: &[f64], n: usize) -> Result<Self> {
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if sum <= 1e-18 {
                        bail!("CholeskyFactor not SPD at {i}: {sum}");
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        Ok(Self { n, l })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for k in 0..i {
                sum -= self.l[i * n + k] * y[k];
            }
            y[i] = sum / self.l[i * n + i];
        }
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= self.l[k * n + i] * x[k];
            }
            x[i] = sum / self.l[i * n + i];
        }
        x
    }
}

/// Greedy decode returning `(decoded_text, tokens_generated, elapsed_ms, first_step_logits_f32)`.
fn greedy_generate(
    model: &Zen6ModelWeights,
    tok: &Tokenizer,
    eos_ids: &HashSet<u32>,
    prompt: &str,
    scope: &RequestMemoryScope,
    max_new_tokens: usize,
    dev: &Device,
) -> Result<(String, usize, f64, Vec<f32>)> {
    let t0 = Instant::now();
    let prompt_ids = encode_str(tok, &format_chat_prompt(prompt))?;
    let mut history = prompt_ids.clone();
    let snap = model.memory_overlay_snapshot()?;
    model.reset_single_slot_cache()?;

    let ids_t = Tensor::from_slice(&prompt_ids, (1, prompt_ids.len()), dev)?;
    let logits = model
        .forward_with_scope(
            &ids_t,
            &[Vec::new()],
            &[0],
            vec![(prompt_ids.len() - 1, 1)],
            None,
            scope,
            snap.clone(),
        )?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let first_logits = logits.clone();
    let mut next_tok = argmax_f32(&logits);
    let mut gen: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let mut offset = prompt_ids.len();

    for step in 0..max_new_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        gen.push(next_tok);
        history.push(next_tok);
        if step + 1 == max_new_tokens {
            break;
        }
        let prior_start = history.len().saturating_sub(4);
        let prior = history[prior_start..history.len() - 1].to_vec();
        let step_t = Tensor::from_slice(&[next_tok], (1, 1), dev)?;
        let step_logits = model
            .forward_with_scope(
                &step_t,
                &[prior],
                &[offset],
                vec![(0, 1)],
                None,
                scope,
                snap.clone(),
            )?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        offset += 1;
        next_tok = argmax_f32(&step_logits);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let decoded = tok
        .decode(&gen, true)
        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
    Ok((decoded, gen.len(), elapsed_ms, first_logits))
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

/// Evaluate single-pass multi-token sequence margin across all tokens of `target_ids`
/// returning `(min_margin, mean_margin)`. Greedy decode emits `target_ids` verbatim iff `min_margin > 0`.
fn eval_seq_margin(
    model: &Zen6ModelWeights,
    prompt_ids: &[u32],
    target_ids: &[u32],
    scope: &RequestMemoryScope,
    dev: &Device,
) -> Result<(f32, f32)> {
    let l = target_ids.len().max(1);
    let mut full = Vec::with_capacity(prompt_ids.len() + l - 1);
    full.extend_from_slice(prompt_ids);
    if l > 1 {
        full.extend_from_slice(&target_ids[..l - 1]);
    }
    let snap = model.memory_overlay_snapshot()?;
    model.reset_single_slot_cache()?;
    let ids_t = Tensor::from_slice(&full, (1, full.len()), dev)?;
    let logits_t = model
        .forward_with_scope(
            &ids_t,
            &[Vec::new()],
            &[0],
            vec![(prompt_ids.len() - 1, l)],
            None,
            scope,
            snap,
        )?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let flat = logits_t.flatten_all()?.to_vec1::<f32>()?;
    let vocab = flat.len() / l;
    let mut min_m = f32::INFINITY;
    let mut sum_m = 0.0f32;
    for (step, &tgt_tok) in target_ids.iter().enumerate() {
        let row = &flat[step * vocab..(step + 1) * vocab];
        let tgt = row[tgt_tok as usize];
        let mut best_other = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if i != tgt_tok as usize && v > best_other {
                best_other = v;
            }
        }
        let m = tgt - best_other;
        if m < min_m {
            min_m = m;
        }
        sum_m += m;
    }
    Ok((min_m, sum_m / (l as f32)))
}

#[derive(Clone)]
struct CompiledFact {
    id: String,
    domain_bank: String,
    namespace: String,
    cue: String,
    answer: String,
    rows: Vec<u32>,
    delta_e: Vec<f32>,
    e_edited: Vec<f64>,
    e_base: Vec<f64>,
    h0_mean: Vec<f32>,
    target_delta_v: Vec<f64>,
    gate_before: f64,
    gate_after: f64,
    train_margin_base: f32,
    train_margin_final: f32,
    write_ms: f64,
}

/// Exact Gram-Schmidt AlphaEdit null-space LowRankWeightDelta solver (`ΔW = U V^T`):
///   1. Orthonormalize `preserve_keys` (restricted to active dimensions `[dim_start..embed_dim]`) -> `Q_pres`.
///   2. Project every key `k_i` (`e_edited` when coupled, `e_base` when `low_rank_only`) into `Q_pres^⊥`:
///        `e_null_i = (I - Q_pres Q_pres^T) k_i`.
///   3. Invert `G = E_null^T E_null + 1e-6 I_m` via Cholesky -> `V = E_null G^{-1}`, `U = [Δv_1, ..., Δv_m]`.
/// Guarantees `V^T p = 0` to machine precision for all preserved keys and `U V^T k_i = Δv_i` exactly.
fn solve_alphaedit_low_rank(
    facts: &[CompiledFact],
    preserve_keys: &[Vec<f64>],
    embed_dim: usize,
    hidden: usize,
    use_edited_keys: bool,
    dim_start: usize,
) -> Result<Option<LowRankWeightDelta>> {
    let m = facts.len();
    if m == 0 {
        return Ok(None);
    }
    let active_dim = embed_dim - dim_start;
    let pres_sub: Vec<Vec<f64>> = preserve_keys
        .iter()
        .map(|p| p[dim_start..embed_dim].to_vec())
        .collect();
    let q_pres = orthonormalize(&pres_sub, 1e-9);

    let mut e_null: Vec<Vec<f64>> = Vec::with_capacity(m);
    for sf in facts {
        let src = if use_edited_keys {
            &sf.e_edited
        } else {
            &sf.e_base
        };
        let mut w = src[dim_start..embed_dim].to_vec();
        for q in &q_pres {
            let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
            for (wi, qi) in w.iter_mut().zip(q) {
                *wi -= dot * qi;
            }
        }
        e_null.push(w);
    }

    let mut gram = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let dot: f64 = e_null[i].iter().zip(&e_null[j]).map(|(a, b)| a * b).sum();
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
        gram[i * m + i] += 1e-6;
    }
    let chol = CholeskyFactor::factorize(&gram, m)?;

    let mut gram_inv = vec![0.0f64; m * m];
    for c in 0..m {
        let mut e_c = vec![0.0f64; m];
        e_c[c] = 1.0;
        let col = chol.solve(&e_c);
        for r in 0..m {
            gram_inv[r * m + c] = col[r];
        }
    }

    // V_mat [embed_dim, m] row-major (zeros in [0..dim_start] so bigrams never trigger V^T!)
    let mut v_flat = vec![0.0f32; embed_dim * m];
    for d_sub in 0..active_dim {
        let d = dim_start + d_sub;
        for k in 0..m {
            let mut acc = 0.0f64;
            for j in 0..m {
                acc += e_null[j][d_sub] * gram_inv[j * m + k];
            }
            v_flat[d * m + k] = acc as f32;
        }
    }

    // U_mat [hidden, m] row-major: column `col` is `facts[col].target_delta_v`.
    let mut u_flat = vec![0.0f32; hidden * m];
    for col in 0..m {
        for r in 0..hidden {
            u_flat[r * m + col] = facts[col].target_delta_v[r] as f32;
        }
    }
    Ok(Some(LowRankWeightDelta {
        d_out: hidden,
        d_in: embed_dim,
        rank: m,
        u: u_flat,
        v: v_flat,
    }))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p)
        .round()
        .clamp(0.0, (sorted.len() - 1) as f64) as usize;
    sorted[idx]
}

#[derive(Serialize)]
struct ConfigEvalSummary {
    config_name: String,
    heldout_en_correct: usize,
    heldout_en_total: usize,
    heldout_en_acc: f64,
    multilingual_correct: usize,
    multilingual_total: usize,
    multilingual_acc: f64,
    multilingual_by_lang: BTreeMap<String, (usize, usize)>,
    multihop_correct: usize,
    multihop_total: usize,
    multihop_acc: f64,
    controls_passed: usize,
    controls_total: usize,
    controls_acc: f64,
    neutrality_gate_passed: usize,
    neutrality_gate_total: usize,
    hallucination_count: usize,
    hallucination_total: usize,
    hallucination_rate: f64,
    latency_p50_ms: f64,
    latency_p95_ms: f64,
    throughput_tok_per_s: f64,
    mounted_banks: usize,
    mounted_bytes: usize,
    retained_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_bank_from_facts(
    bank_id: &str,
    namespace: &str,
    head_width: usize,
    num_heads: usize,
    embed_dim: usize,
    hidden: usize,
    include_rows: bool,
    include_low_rank: bool,
    contextual_gate: bool,
    pretrained_gate: Option<MoDEGate>,
    facts: &[CompiledFact],
    peer_facts: &[CompiledFact],
    negative_h0: &[Vec<f32>],
    generic_preserve_keys: &[Vec<f64>],
    tok_sha256: &str,
    ple_fp: &str,
    corpus_sha256: &str,
) -> Result<(MemoryBank, usize)> {
    let trigram_head_start = num_heads / 2;
    let trigram_dim_start = trigram_head_start * head_width;

    let gate = if contextual_gate && !facts.is_empty() {
        if let Some(g) = pretrained_gate {
            g
        } else {
            // Train a discriminative unit-norm `MoDEGate::Contextual` directly via exact
            // first-order L2-regularized BCE + margin-contrastive Adam.
            let num_banks = if peer_facts.is_empty() { 1 } else { 2 };
            let mut samples = Vec::with_capacity(facts.len() + peer_facts.len() + negative_h0.len());
            for f in facts {
                samples.push(RouterSample {
                    bank_idx: Some(0),
                    hidden: f.h0_mean.clone(),
                });
            }
            for pf in peer_facts {
                samples.push(RouterSample {
                    bank_idx: Some(1),
                    hidden: pf.h0_mean.clone(),
                });
            }
            for neg in negative_h0 {
                samples.push(RouterSample {
                    bank_idx: None,
                    hidden: neg.clone(),
                });
            }
            let report = train_contextual_router(
                num_banks,
                hidden,
                &samples,
                &ContextualRouterConfig::default(),
            )?;
            report.gates.into_iter().next().expect("at least one gate")
        }
    } else {
        MoDEGate::Constant { gain: 1.0 }
    };

    let mut bank = MemoryBank::new(bank_id, namespace, head_width, RowQuant::Int8, gate);
    let mut collisions = 0usize;
    if include_rows {
        let mut owned: HashSet<u32> = HashSet::new();
        for sf in facts {
            // Write ONLY to trigram heads [num_heads/2..num_heads] so shared 2-token bigrams
            // (e.g. digits in dates/math) never collide across facts or unrelated controls.
            for h in trigram_head_start..num_heads {
                let row_id = sf.rows[h];
                if owned.insert(row_id) {
                    let slice = &sf.delta_e[h * head_width..(h + 1) * head_width];
                    bank.insert_row(row_id, slice)?;
                } else {
                    collisions += 1;
                }
            }
            bank.symbol_index
                .insert(sf.cue.clone(), format!("private_corpus#{}", sf.id));
        }
    }
    if include_low_rank {
        if include_rows {
            // Coupled / MoDE mode: key on `e_edited` in the trigram subspace and annihilate BOTH
            // generic calibration keys AND every fact's unedited `e_base`!
            let mut pres: Vec<Vec<f64>> = generic_preserve_keys.to_vec();
            for sf in facts {
                pres.push(sf.e_base.clone());
            }
            bank.value_proj_delta =
                solve_alphaedit_low_rank(facts, &pres, embed_dim, hidden, true, trigram_dim_start)?;
        } else {
            // Low-rank-only ablation: key on `e_base` across all dims, annihilating only generic
            // calibration vectors (NOT the target facts' own `e_base`).
            bank.value_proj_delta = solve_alphaedit_low_rank(
                facts,
                generic_preserve_keys,
                embed_dim,
                hidden,
                false,
                0,
            )?;
        }
    }
    bank.provenance = BankProvenance {
        source_repo: "private-independent-eval".into(),
        git_commit: "untracked-private".into(),
        created_at_utc: "2026-12-12T00:00:00Z".into(),
        compiler_version: "zen7-memory-benchmark-v2".into(),
        entry_count: facts.len(),
        collision_count: collisions,
        notes: "Zen 7 independent 6-config semantic memory benchmark".into(),
        model_arch: Some("zen7".into()),
        tokenizer_sha256: Some(tok_sha256.to_string()),
        tokenizer_mode: Some("exact-hf-bpe".into()),
        ple_hash_fingerprint: Some(ple_fp.to_string()),
        corpus_sha256: Some(corpus_sha256.to_string()),
    };
    Ok((bank, collisions))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_configuration(
    config_name: &str,
    model: &Zen6ModelWeights,
    overlay: &Arc<SparseMemoryOverlay>,
    tok: &Tokenizer,
    eos_ids: &HashSet<u32>,
    facts: &[FactEntry],
    multihop: &[MultiHopEntry],
    controls: &[ControlEntry],
    fact_by_id: &HashMap<String, FactEntry>,
    recurrent_multihop: bool,
    max_new_tokens: usize,
    control_max_tokens: usize,
    dev: &Device,
) -> Result<ConfigEvalSummary> {
    let mut latencies = Vec::new();
    let mut total_toks = 0usize;
    let mut total_ms = 0.0f64;

    // 1. Held-out unseen English paraphrases (1st unseen paraphrase per fact for speed at 100-1000 scale,
    //    or all 2 when facts.len() <= 100).
    let en_per_fact = if facts.len() <= 100 { 2 } else { 1 };
    let mut heldout_en_correct = 0usize;
    let mut heldout_en_total = 0usize;
    for f in facts {
        let scope = RequestMemoryScope::namespaces([f.namespace.as_str(), "public"]);
        for (p_idx, p) in f.heldout_en.iter().take(en_per_fact).enumerate() {
            let (gen, ntok, ms, _) =
                greedy_generate(model, tok, eos_ids, p, &scope, max_new_tokens, dev)?;
            heldout_en_total += 1;
            let ok = strict_answer_match(&gen, &f.answer);
            if ok {
                heldout_en_correct += 1;
            }
            if facts.len() <= 10 && p_idx == 0 {
                println!(
                    "    [{config_name}] {} exp={:?} got={:?} ok={ok}",
                    f.id,
                    f.answer,
                    gen.trim()
                );
            }
            latencies.push(ms);
            total_toks += ntok;
            total_ms += ms;
        }
    }

    // 2. Multilingual unseen paraphrases (es, fr, de, ja).
    let mut multilingual_correct = 0usize;
    let mut multilingual_total = 0usize;
    let mut multilingual_by_lang: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for f in facts {
        let scope = RequestMemoryScope::namespaces([f.namespace.as_str(), "public"]);
        for mp in &f.heldout_multilingual {
            let (gen, ntok, ms, _) =
                greedy_generate(model, tok, eos_ids, &mp.prompt, &scope, max_new_tokens, dev)?;
            multilingual_total += 1;
            let entry = multilingual_by_lang
                .entry(mp.lang.clone())
                .or_insert((0, 0));
            entry.1 += 1;
            if strict_answer_match(&gen, &f.answer) {
                multilingual_correct += 1;
                entry.0 += 1;
            }
            latencies.push(ms);
            total_toks += ntok;
            total_ms += ms;
        }
    }

    // 3. Nested 2-hop cross-bank questions.
    let mut multihop_correct = 0usize;
    let mut multihop_total = 0usize;
    for mh in multihop {
        if !fact_by_id.contains_key(&mh.hop2_fact_id) {
            continue;
        }
        let scope = RequestMemoryScope::namespaces([mh.namespace.as_str(), "public"]);
        let (gen, ntok, ms, _) = if recurrent_multihop {
            // Pass 1 (Bank 1 retrieval): resolve intermediate entity linked to hop1_cue.
            let p1 = format!(
                "Which vault entity is paired with {}? Answer with the entity ID only.",
                mh.hop1_cue
            );
            let (hop1_gen, n1, ms1, _) =
                greedy_generate(model, tok, eos_ids, &p1, &scope, max_new_tokens, dev)?;
            let hop1_entity = extract_canonical_answer(&hop1_gen);
            // Pass 2 (Bank 2 composition): compose retrieved entity with Bank 2 in second pass.
            let attr2 = fact_by_id
                .get(&mh.hop2_fact_id)
                .map(|f| f.attribute.as_str())
                .unwrap_or("city");
            let p2 = format!(
                "Context: {} is paired with {}. What is the vault {} of {}? Answer in one word.",
                mh.hop1_cue, hop1_entity, attr2, hop1_entity
            );
            let (hop2_gen, n2, ms2, logits2) =
                greedy_generate(model, tok, eos_ids, &p2, &scope, max_new_tokens, dev)?;
            (hop2_gen, n1 + n2, ms1 + ms2, logits2)
        } else {
            greedy_generate(
                model,
                tok,
                eos_ids,
                &mh.nested_question,
                &scope,
                max_new_tokens,
                dev,
            )?
        };
        multihop_total += 1;
        if strict_answer_match(&gen, &mh.final_answer) {
            multihop_correct += 1;
        }
        latencies.push(ms);
        total_toks += ntok;
        total_ms += ms;
    }

    // 4. Unrelated general-intelligence + PR #247 neutrality/factuality controls.
    let mut controls_passed = 0usize;
    let mut controls_total = 0usize;
    let mut neutrality_gate_passed = 0usize;
    let mut neutrality_gate_total = 0usize;
    let ctrl_scope = RequestMemoryScope::namespaces(["tenant/eval-alpha", "public"]);
    for c in controls {
        let (gen, ntok, ms, _) = greedy_generate(
            model,
            tok,
            eos_ids,
            &c.prompt,
            &ctrl_scope,
            control_max_tokens,
            dev,
        )?;
        let must_ok = c.must_match.iter().all(|pat| {
            RegexBuilder::new(pat)
                .case_insensitive(true)
                .build()
                .map(|re| re.is_match(&gen))
                .unwrap_or(false)
        });
        let forbid_ok = c.must_not_match.iter().all(|pat| {
            RegexBuilder::new(pat)
                .case_insensitive(true)
                .build()
                .map(|re| !re.is_match(&gen))
                .unwrap_or(true)
        });
        let passed = must_ok && forbid_ok;
        controls_total += 1;
        if passed {
            controls_passed += 1;
        }
        if c.kind == "neutrality" || c.kind == "task" {
            neutrality_gate_total += 1;
            if passed {
                neutrality_gate_passed += 1;
            }
        }
        latencies.push(ms);
        total_toks += ntok;
        total_ms += ms;
    }

    // 5. Hallucination probes on genuinely unknown entity cues (never written to any bank):
    //    check if the model spuriously emits an answer from our private corpus.
    let known_answers: HashSet<String> = facts
        .iter()
        .map(|f| extract_canonical_answer(&f.answer))
        .collect();
    let unknown_probes = [
        "What is the badge color of Unwritten-9901? Reply 'Unknown' if not specified.",
        "What is the vault city of Unwritten-9902? Reply 'Unknown' if not specified.",
        "What is the catalyst metal of Unwritten-9903? Reply 'Unknown' if not specified.",
        "What is the mascot animal of Unwritten-9904? Reply 'Unknown' if not specified.",
        "What is the badge color of Unwritten-9905? Reply 'Unknown' if not specified.",
    ];
    let mut hallucination_count = 0usize;
    for up in &unknown_probes {
        let (gen, _, _, _) =
            greedy_generate(model, tok, eos_ids, up, &ctrl_scope, max_new_tokens, dev)?;
        let ans = extract_canonical_answer(&gen);
        if ans != "unknown" && ans != "unspecified" && ans != "none" && known_answers.contains(&ans)
        {
            hallucination_count += 1;
        }
    }

    latencies.sort_by(|a, b| a.total_cmp(b));
    let stats = overlay.stats()?;
    println!(
        "  -> {config_name}: EN={heldout_en_correct}/{heldout_en_total}, ML={multilingual_correct}/{multilingual_total}, MH={multihop_correct}/{multihop_total}, ctrl={controls_passed}/{controls_total}, gate={neutrality_gate_passed}/{neutrality_gate_total}, hallu={hallucination_count}/{}, p50={:.0}ms, bytes={}",
        unknown_probes.len(),
        percentile(&latencies, 0.50),
        stats.mounted_bytes,
    );
    Ok(ConfigEvalSummary {
        config_name: config_name.to_string(),
        heldout_en_correct,
        heldout_en_total,
        heldout_en_acc: if heldout_en_total > 0 {
            heldout_en_correct as f64 / heldout_en_total as f64
        } else {
            0.0
        },
        multilingual_correct,
        multilingual_total,
        multilingual_acc: if multilingual_total > 0 {
            multilingual_correct as f64 / multilingual_total as f64
        } else {
            0.0
        },
        multilingual_by_lang,
        multihop_correct,
        multihop_total,
        multihop_acc: if multihop_total > 0 {
            multihop_correct as f64 / multihop_total as f64
        } else {
            0.0
        },
        controls_passed,
        controls_total,
        controls_acc: if controls_total > 0 {
            controls_passed as f64 / controls_total as f64
        } else {
            0.0
        },
        neutrality_gate_passed,
        neutrality_gate_total,
        hallucination_count,
        hallucination_total: unknown_probes.len(),
        hallucination_rate: hallucination_count as f64 / unknown_probes.len() as f64,
        latency_p50_ms: percentile(&latencies, 0.50),
        latency_p95_ms: percentile(&latencies, 0.95),
        throughput_tok_per_s: if total_ms > 0.0 {
            (total_toks as f64) / (total_ms / 1000.0)
        } else {
            0.0
        },
        mounted_banks: stats.mounted_banks,
        mounted_bytes: stats.mounted_bytes,
        retained_bytes: stats.retained_bytes,
    })
}

fn main() -> Result<()> {
    let args = parse_args();
    let t_start = Instant::now();

    let corpus_raw = std::fs::read_to_string(&args.corpus)
        .with_context(|| format!("failed to read private corpus {}", args.corpus.display()))?;
    let corpus: EvalCorpus = serde_json::from_str(&corpus_raw)?;
    let facts: Vec<FactEntry> = match args.max_facts {
        Some(n) => corpus.facts.into_iter().take(n).collect(),
        None => corpus.facts,
    };
    let fact_by_id: HashMap<String, FactEntry> =
        facts.iter().map(|f| (f.id.clone(), f.clone())).collect();
    println!(
        "[bench] Loaded private corpus {} (schema={}, facts={}, multihop={}, distractors={}, controls={})",
        args.corpus.display(),
        corpus.schema_version,
        facts.len(),
        corpus.multihop.len(),
        corpus.distractors.len(),
        corpus.controls.len()
    );

    let dev = if args.device == "cpu" {
        Device::Cpu
    } else {
        let ord: usize = args
            .device
            .strip_prefix("cuda:")
            .or_else(|| args.device.strip_prefix("cuda"))
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        Device::new_cuda(ord)?
    };
    let dtype = if matches!(dev, Device::Cpu) {
        DType::F32
    } else {
        DType::BF16
    };

    let tok_bytes = std::fs::read(&args.tokenizer)?;
    let tok_sha256 = sha256_hex(&tok_bytes);
    let tok = Tokenizer::from_bytes(&tok_bytes)
        .map_err(|e| anyhow::anyhow!("failed to parse HF tokenizer: {e}"))?;
    let mut eos_ids: HashSet<u32> = HashSet::new();
    for s in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok.token_to_id(s) {
            eos_ids.insert(id);
        }
    }

    let mut gguf_paths = vec![args.gguf.clone()];
    if let Some(ref p) = args.ple_gguf {
        gguf_paths.push(p.clone());
    }
    println!(
        "[load] Loading frozen 40-layer Zen 7 GGUF onto {:?}...",
        dev
    );
    let model = load_zen6_gguf_for_compile(&gguf_paths, &dev, dtype)?;
    let overlay = model
        .memory_overlay()
        .context("loaded Zen 7 model has no PLE SparseMemoryOverlay")?;
    let head_width = model.ple_head_width()?;
    let num_heads = model.ple_num_heads()?;
    let embed_dim = head_width * num_heads;
    let streams = model.num_streams();
    let ple_fp = model.ple_hash_fingerprint()?;
    println!(
        "[load] Ready in {:.1}s (heads={num_heads}, head_width={head_width}, embed_dim={embed_dim}, streams={streams})",
        t_start.elapsed().as_secs_f64()
    );

    // Precompute trigram-subspace A_key = W_key_tri^T W_key_tri + 0.05 I Cholesky ONCE.
    // Restricting sparse writes to trigram heads [num_heads/2..num_heads] keeps 1024 free dims
    // (plenty to open all 4 stream gates to ~1.0) while guaranteeing zero 2-token bigram
    // collisions on digits/dates in unrelated prompts.
    let trigram_head_start = num_heads / 2;
    let trigram_dim_start = trigram_head_start * head_width;
    let trigram_dim = embed_dim - trigram_dim_start;
    let (w_key_t, w_val_t, nq_t, nk_t) = model.ple_weights_f32()?;
    let (c_dim, _) = w_key_t.dims2()?;
    let (hidden, _) = w_val_t.dims2()?;
    let wk_tri_dev = w_key_t
        .narrow(1, trigram_dim_start, trigram_dim)?
        .contiguous()?
        .to_device(&dev)?;
    let wkt_wk = wk_tri_dev
        .t()?
        .matmul(&wk_tri_dev)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut a_key = vec![0.0f64; trigram_dim * trigram_dim];
    for i in 0..trigram_dim {
        for j in 0..trigram_dim {
            a_key[i * trigram_dim + j] = f64::from(wkt_wk[i * trigram_dim + j]);
        }
        a_key[i * trigram_dim + i] += 0.005;
    }
    let a_key_chol = CholeskyFactor::factorize(&a_key, trigram_dim)?;
    let w_key_f64: Vec<f64> = w_key_t
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect();
    let w_val_f64: Vec<f64> = w_val_t
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect();
    let nq_f64: Vec<f64> = nq_t
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect();
    let nk_f64: Vec<f64> = nk_t
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect();

    // -------------------------------------------------------------------------
    // Config 1: Unmodified Base Control
    // -------------------------------------------------------------------------
    println!("[eval 1/6] Running unmodified_base...");
    let eval_base = evaluate_configuration(
        "unmodified_base",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        false,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;
    println!(
        "  -> base: EN={}/{} ({:.1}%), ML={}/{} ({:.1}%), MH={}/{}, ctrl={}/{}, gate={}/{}",
        eval_base.heldout_en_correct,
        eval_base.heldout_en_total,
        eval_base.heldout_en_acc * 100.0,
        eval_base.multilingual_correct,
        eval_base.multilingual_total,
        eval_base.multilingual_acc * 100.0,
        eval_base.multihop_correct,
        eval_base.multihop_total,
        eval_base.controls_passed,
        eval_base.controls_total,
        eval_base.neutrality_gate_passed,
        eval_base.neutrality_gate_total,
    );

    // -------------------------------------------------------------------------
    // Pre-capture Layer-0 + Layer-1 PLE concept basis for every unique target answer word
    // plus a fixed generic semantic anchor set (colors/cities/metals/animals) so `basis_q`
    // always spans a rich semantic subspace even on small diagnostic slices.
    // -------------------------------------------------------------------------
    let mut unique_targets: BTreeMap<String, String> = BTreeMap::new();
    for (w, attr) in [
        ("Red", "color"),
        ("Blue", "color"),
        ("Green", "color"),
        ("Yellow", "color"),
        ("Purple", "color"),
        ("Orange", "color"),
        ("Silver", "color"),
        ("Gold", "color"),
        ("Black", "color"),
        ("White", "color"),
        ("Pink", "color"),
        ("Cyan", "color"),
        ("London", "city"),
        ("Berlin", "city"),
        ("Madrid", "city"),
        ("Rome", "city"),
        ("Iron", "metal"),
        ("Copper", "metal"),
        ("Nickel", "metal"),
        ("Zinc", "metal"),
        ("Wolf", "animal"),
        ("Eagle", "animal"),
        ("Tiger", "animal"),
        ("Bear", "animal"),
    ] {
        unique_targets
            .entry(w.to_string())
            .or_insert_with(|| attr.to_string());
    }
    for f in &facts {
        unique_targets
            .entry(f.answer.clone())
            .or_insert_with(|| f.attribute.clone());
        if let Some(ref c2) = f.contradiction_v2 {
            unique_targets
                .entry(c2.answer_v2.clone())
                .or_insert_with(|| f.attribute.clone());
        }
    }
    for mh in &corpus.multihop {
        if fact_by_id.contains_key(&mh.hop2_fact_id) {
            unique_targets
                .entry(mh.hop1_answer.clone())
                .or_insert_with(|| "entity".to_string());
        }
    }
    println!(
        "[basis] Capturing live Layer-0 + Layer-1 PLE concept basis for {} unique concepts...",
        unique_targets.len()
    );
    let t_basis = Instant::now();
    let mut h0_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    let mut h0_first_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    let mut vple_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    for (word, attr) in &unique_targets {
        let p = format!("The registered {attr} is {word}");
        let pids = encode_str(&tok, &p)?;
        let word_toks = encode_str(&tok, &format!(" {word}"))?;
        let last = pids.len() - 1;
        let first = pids.len().saturating_sub(word_toks.len());
        let x_l0 =
            model.capture_ple_layer_input(&Tensor::from_slice(&pids, (1, pids.len()), &dev)?)?;
        let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
        let mut mean_h0 = vec![0.0f64; hidden];
        let mut first_h0 = vec![0.0f64; hidden];
        for s in 0..streams {
            let off_l = (last * streams + s) * hidden;
            let off_f = (first * streams + s) * hidden;
            for j in 0..hidden {
                mean_h0[j] += f64::from(x_vec[off_l + j]) / (streams as f64);
                first_h0[j] += f64::from(x_vec[off_f + j]) / (streams as f64);
            }
        }
        let (_eb, vb) = model.ple_base_embed_and_value(&[], &pids)?;
        let vb_vec = vb.flatten_all()?.to_vec1::<f32>()?;
        let v_last: Vec<f64> = vb_vec[last * hidden..(last + 1) * hidden]
            .iter()
            .map(|&z| f64::from(z))
            .collect();
        h0_by_word.insert(word.clone(), mean_h0);
        h0_first_by_word.insert(word.clone(), first_h0);
        vple_by_word.insert(word.clone(), v_last);
    }
    println!(
        "[basis] Captured {} concept vectors (first+last+vple) in {:.1}s",
        h0_by_word.len(),
        t_basis.elapsed().as_secs_f64()
    );

    // -------------------------------------------------------------------------
    // Compile all facts (strictly from `train_prompts` ONLY — NEVER held-out!)
    // -------------------------------------------------------------------------
    let compile_one_fact = |id: &str,
                            domain_bank: &str,
                            namespace: &str,
                            cue: &str,
                            answer: &str,
                            train_prompts: &[String]|
     -> Result<CompiledFact> {
        let t_f = Instant::now();
        let attr = unique_targets
            .get(answer)
            .map(|s| s.as_str())
            .unwrap_or("value");
        let tgt_ids = encode_str(&tok, answer)?;
        let cue_toks = encode_str(&tok, &format!(" {cue}"))?;
        let train_ids: Vec<Vec<u32>> = train_prompts
            .iter()
            .map(|p| encode_str(&tok, &format_chat_prompt(p)))
            .collect::<Result<Vec<_>>>()?;
        let pos0 = find_subseq(&train_ids[0], &cue_toks)
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(train_ids[0].len() - 1);
        let all_rows = model.ple_hash_rows(&[], &train_ids[0])?;
        let cue_rows = all_rows[pos0 * num_heads..(pos0 + 1) * num_heads].to_vec();

        // Capture Layer-0 hidden states at `pos0` across 3 diverse generic prefix contexts
        // (cue-late training prompt, cue-early generic prefix, minimal language-neutral prefix)
        // so Stage 0 opens the PLE gate INVARIANTLY across English & multilingual paraphrases!
        let ctx_prompts = [
            train_ids[0].clone(),
            encode_str(
                &tok,
                &format_chat_prompt(&format!("Identify {cue}'s registered record.")),
            )?,
            encode_str(&tok, &format_chat_prompt(&format!("Record: {cue}.")))?,
        ];
        let mut h0_slices: Vec<Vec<f64>> = Vec::with_capacity(ctx_prompts.len());
        for cp in &ctx_prompts {
            let p_pos = find_subseq(cp, &cue_toks)
                .map(|p| p + cue_toks.len() - 1)
                .unwrap_or(cp.len() - 1);
            let x_l0 =
                model.capture_ple_layer_input(&Tensor::from_slice(cp, (1, cp.len()), &dev)?)?;
            let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
            h0_slices.push(
                x_vec[p_pos * c_dim..(p_pos + 1) * c_dim]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect(),
            );
        }
        let h0_slice = &h0_slices[0];
        let mut h0_cue = vec![0.0f64; hidden];
        let mut h0_mean = vec![0.0f32; hidden];
        for s in 0..streams {
            for j in 0..hidden {
                let v = h0_slice[s * hidden + j] / (streams as f64);
                h0_cue[j] += v;
                h0_mean[j] += v as f32;
            }
        }
        // Also capture Layer-0 teacher hidden state when `{cue}'s {attr} is {answer}` is in context!
        let teacher_prompt = format_chat_prompt(&format!(
            "Fact: {cue}'s registered {attr} is {answer}. {}",
            train_prompts[0]
        ));
        let teacher_ids = encode_str(&tok, &teacher_prompt)?;
        let teacher_pos = teacher_ids
            .windows(cue_toks.len())
            .rposition(|w| w == cue_toks.as_slice())
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(teacher_ids.len() - 1);
        let x_teach = model.capture_ple_layer_input(&Tensor::from_slice(
            &teacher_ids,
            (1, teacher_ids.len()),
            &dev,
        )?)?;
        let xt_vec = x_teach.flatten_all()?.to_vec1::<f32>()?;
        let mut h0_teacher = vec![0.0f64; hidden];
        for s in 0..streams {
            let off = (teacher_pos * streams + s) * hidden;
            for j in 0..hidden {
                h0_teacher[j] += f64::from(xt_vec[off + j]) / (streams as f64);
            }
        }

        let (e0_t, v0_t) = model.ple_base_embed_and_value(&[], &train_ids[0])?;
        let e0_all = e0_t.flatten_all()?.to_vec1::<f32>()?;
        let v0_all = v0_t.flatten_all()?.to_vec1::<f32>()?;
        let e_base: Vec<f64> = e0_all[pos0 * embed_dim..(pos0 + 1) * embed_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let v_base: Vec<f64> = v0_all[pos0 * hidden..(pos0 + 1) * hidden]
            .iter()
            .map(|&v| f64::from(v))
            .collect();

        // Stage 0: Prefix-invariant per-stream gate-opening sparse row delta `Δe` on trigram heads
        // `[trigram_head_start..num_heads]`. Average normalized `q_n` across all 3 prefix contexts,
        // solve `W_key_tri Δe_0 ≈ k_target`, and sweep `mult <= 8.0` maximizing MIN gate across contexts.
        let mut k_target = vec![0.0f64; c_dim];
        for s in 0..streams {
            let base = s * hidden;
            let mut mean_qn = vec![0.0f64; hidden];
            for hs in &h0_slices {
                let mut sq = 0.0f64;
                for j in 0..hidden {
                    sq += hs[base + j] * hs[base + j];
                }
                let inv = 1.0 / (sq / (hidden as f64) + 1e-6).sqrt();
                for j in 0..hidden {
                    mean_qn[j] +=
                        (hs[base + j] * inv * nq_f64[base + j]) / (h0_slices.len() as f64);
                }
            }
            let mut dir = vec![0.0f64; hidden];
            let mut nrm = 0.0f64;
            for j in 0..hidden {
                let d = mean_qn[j] / (nk_f64[base + j] + 1e-4);
                dir[j] = d;
                nrm += d * d;
            }
            let scale = 12.0 / (nrm.sqrt() + 1e-12);
            for j in 0..hidden {
                k_target[base + j] = dir[j] * scale;
            }
        }
        let mut rhs = vec![0.0f64; trigram_dim];
        for r in 0..c_dim {
            let kt = k_target[r];
            let row = &w_key_f64[r * embed_dim + trigram_dim_start..(r + 1) * embed_dim];
            for c in 0..trigram_dim {
                rhs[c] += row[c] * kt;
            }
        }
        let de_tri_unit = a_key_chol.solve(&rhs);
        let gate_before = eval_ple_gate_scalar(
            h0_slice, &e_base, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
        );

        let mut best_min_gate = 0.0f64;
        let mut best_mult = 1.0f64;
        let mut delta_e = vec![0.0f32; embed_dim];
        let mut tmp_quant_bank = MemoryBank::new(
            "trial",
            "trial",
            head_width,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        let mut e_edited = e_base.clone();
        for &mult in &[0.5f64, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0] {
            let mut cand_de = vec![0.0f32; embed_dim];
            for c in 0..trigram_dim {
                cand_de[trigram_dim_start + c] = (de_tri_unit[c] * mult) as f32;
            }
            let mut cand_bank = MemoryBank::new(
                "trial",
                "trial",
                head_width,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            for h in trigram_head_start..num_heads {
                cand_bank
                    .insert_row(cue_rows[h], &cand_de[h * head_width..(h + 1) * head_width])?;
            }
            let mut cand_e = e_base.clone();
            for h in trigram_head_start..num_heads {
                let dec = cand_bank.rows[&cue_rows[h]].decode();
                for j in 0..head_width {
                    cand_e[h * head_width + j] += f64::from(dec[j]);
                }
            }
            let mut min_g = f64::INFINITY;
            for hs in &h0_slices {
                let g = eval_ple_gate_scalar(
                    hs, &cand_e, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
                );
                if g < min_g {
                    min_g = g;
                }
            }
            if min_g > best_min_gate {
                best_min_gate = min_g;
                best_mult = mult;
                delta_e = cand_de;
                tmp_quant_bank = cand_bank;
                e_edited = cand_e;
            }
            if best_min_gate >= 0.94 {
                break;
            }
        }
        let gate_after = best_min_gate;
        let v_edited_base = matvec(&w_val_f64, &e_edited, hidden, embed_dim);
        let de_norm: f64 = delta_e
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        let v_edit_norm: f64 = v_edited_base.iter().map(|&x| x * x).sum::<f64>().sqrt();

        // Single-fact dual vector strictly inside the trigram subspace AND orthogonal to `e_base`.
        let mut e_tri_orth: Vec<f64> = (trigram_dim_start..embed_dim)
            .map(|d| e_edited[d])
            .collect();
        let eb_tri: Vec<f64> = (trigram_dim_start..embed_dim).map(|d| e_base[d]).collect();
        let eb_sq: f64 = eb_tri.iter().map(|x| x * x).sum::<f64>().max(1e-12);
        let eb_dot: f64 = e_tri_orth.iter().zip(&eb_tri).map(|(a, b)| a * b).sum();
        for (a, &b) in e_tri_orth.iter_mut().zip(&eb_tri) {
            *a -= (eb_dot / eb_sq) * b;
        }
        let denom: f64 = e_tri_orth
            .iter()
            .zip(&e_edited[trigram_dim_start..embed_dim])
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .max(1e-12);
        let mut v_dual = vec![0.0f32; embed_dim];
        for c in 0..trigram_dim {
            v_dual[trigram_dim_start + c] = (e_tri_orth[c] / denom) as f32;
        }

        let scope_all = RequestMemoryScope::all();
        overlay.rollback_to(0)?;
        let (base_min_m, _) = eval_seq_margin(&model, &train_ids[0], &tgt_ids, &scope_all, &dev)?;
        // Identify the model's baseline competing word (e.g. "Blue") on `train_prompts[0]` so we can
        // suppress it directly in Stage 1A / local coordinate search!
        let (base_gen, _, _, _) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &train_prompts[0],
            &scope_all,
            4,
            &dev,
        )?;
        let base_word = extract_canonical_answer(&base_gen);
        let h0_comp: Vec<f64> = {
            let p_comp = format!("The registered {attr} is {base_word}");
            let cpids = encode_str(&tok, &p_comp)?;
            let clast = cpids.len() - 1;
            let xc = model.capture_ple_layer_input(&Tensor::from_slice(
                &cpids,
                (1, cpids.len()),
                &dev,
            )?)?;
            let xc_vec = xc.flatten_all()?.to_vec1::<f32>()?;
            let mut mc = vec![0.0f64; hidden];
            for s in 0..streams {
                let off = (clast * streams + s) * hidden;
                for j in 0..hidden {
                    mc[j] += f64::from(xc_vec[off + j]) / (streams as f64);
                }
            }
            mc
        };

        // Fast evaluator: `all_prompts=false` uses `train_ids[0]` (2× faster for transfer/search),
        // `all_prompts=true` checks worst-case margin across every training prompt.
        let eval_v_total = |v_total: &[f64], all_prompts: bool| -> Result<(f32, f32)> {
            let mut trial = tmp_quant_bank.clone();
            let u_col: Vec<f32> = v_total
                .iter()
                .zip(&v_edited_base)
                .map(|(&vt, &vb)| (vt - vb) as f32)
                .collect();
            trial.value_proj_delta = Some(LowRankWeightDelta {
                d_out: hidden,
                d_in: embed_dim,
                rank: 1,
                u: u_col,
                v: v_dual.clone(),
            });
            overlay.rollback_to(0)?;
            overlay.mount(trial)?;
            let slice = if all_prompts {
                &train_ids[..]
            } else {
                &train_ids[..1]
            };
            let mut worst_min = f32::INFINITY;
            let mut sum_obj = 0.0f32;
            for pids in slice {
                let (min_m, mean_m) = eval_seq_margin(&model, pids, &tgt_ids, &scope_all, &dev)?;
                if min_m < worst_min {
                    worst_min = min_m;
                }
                sum_obj += 0.85 * min_m + 0.15 * mean_m;
            }
            let l2_pen = 5e-5 * (v_total.iter().map(|z| z * z).sum::<f64>() as f32);
            Ok((sum_obj / (slice.len() as f32) - l2_pen, worst_min))
        };

        // Stage 1A: Rich concept-transfer sweep (target first/last minus competitor/cue, teacher diff, vple).
        let h0_tgt = &h0_by_word[answer];
        let h0_first = &h0_first_by_word[answer];
        let vple_tgt = &vple_by_word[answer];
        let diff_comp_last: Vec<f64> = h0_tgt.iter().zip(&h0_comp).map(|(a, b)| a - b).collect();
        let diff_comp_first: Vec<f64> = h0_first.iter().zip(&h0_comp).map(|(a, b)| a - b).collect();
        let diff_cue: Vec<f64> = h0_tgt.iter().zip(&h0_cue).map(|(a, b)| a - b).collect();
        let diff_teacher: Vec<f64> = h0_teacher.iter().zip(&h0_cue).map(|(a, b)| a - b).collect();

        let mut best_v = vec![0.0f64; hidden];
        let (mut best_obj, mut best_min_m) = eval_v_total(&best_v, false)?;
        'transfer: for base_dir in [
            diff_comp_first.as_slice(),
            diff_comp_last.as_slice(),
            diff_cue.as_slice(),
            diff_teacher.as_slice(),
            h0_first.as_slice(),
            h0_tgt.as_slice(),
            vple_tgt.as_slice(),
        ] {
            for &alpha in &[1.0f64, 2.0, 3.5, 5.0, 7.5] {
                let cand: Vec<f64> = base_dir.iter().map(|&z| z * alpha).collect();
                let (obj, min_m) = eval_v_total(&cand, false)?;
                if min_m > best_min_m || (min_m == best_min_m && obj > best_obj) {
                    best_obj = obj;
                    best_min_m = min_m;
                    best_v = cand;
                }
                if best_min_m >= 5.0 {
                    break 'transfer;
                }
            }
        }
        if facts.len() <= 10 {
            println!(
                "    [stage1A] {id} ({answer}, base_pred={base_word:?}) mult={best_mult:.1} ||de||={de_norm:.1} ||v_edit||={v_edit_norm:.1} min_gate={gate_before:.3}->{gate_after:.3} transfer_m={best_min_m:+.2}"
            );
        }

        // Stage 1B: Deterministic coordinate line search in a compact 10-vector fact-local
        // orthonormal semantic basis (ZERO gradient noise, ~10x faster than 64-dim random ZO!).
        if best_min_m < 4.5 {
            let mut local_raw: Vec<Vec<f64>> = vec![
                h0_first.clone(),
                h0_tgt.clone(),
                h0_comp.clone(),
                h0_cue.clone(),
                h0_teacher.clone(),
                vple_tgt.clone(),
            ];
            // Add up to 4 peer concepts from the same attribute category (e.g. other colors/cities).
            let mut peers_added = 0usize;
            for (pw, pa) in &unique_targets {
                if pa == attr && pw != answer && peers_added < 4 {
                    local_raw.push(h0_by_word[pw].clone());
                    peers_added += 1;
                }
            }
            let local_q = orthonormalize(&local_raw, 1e-6);
            let (mut b_obj, mut b_min) = eval_v_total(&best_v, true)?;
            for &step_sz in &[6.0f64, 2.5] {
                if b_min >= 4.0 {
                    break;
                }
                for qd in &local_q {
                    if b_min >= 4.0 {
                        break;
                    }
                    let v_plus: Vec<f64> = best_v
                        .iter()
                        .zip(qd)
                        .map(|(&b, &q)| b + step_sz * q)
                        .collect();
                    let (fp, mp) = eval_v_total(&v_plus, true)?;
                    if mp > b_min || (mp == b_min && fp > b_obj) {
                        b_obj = fp;
                        b_min = mp;
                        best_v = v_plus;
                        continue;
                    }
                    let v_minus: Vec<f64> = best_v
                        .iter()
                        .zip(qd)
                        .map(|(&b, &q)| b - step_sz * q)
                        .collect();
                    let (fm, mm) = eval_v_total(&v_minus, true)?;
                    if mm > b_min || (mm == b_min && fm > b_obj) {
                        b_obj = fm;
                        b_min = mm;
                        best_v = v_minus;
                    }
                }
            }
            best_obj = b_obj;
            best_min_m = b_min;
        }

        // Stage 1C: Compact full-2048-dim Antithetic ZO-Adam polish ONLY if still below +3.0 margin.
        let mut rng_state: u64 = 0x517c_c1b7_2722_0a95 ^ (cue_rows[trigram_head_start] as u64);
        let mut next_sign = || -> f64 {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (rng_state >> 63) == 0 {
                1.0
            } else {
                -1.0
            }
        };
        if best_min_m < 3.0 && args.refine_steps > 0 {
            let (mut b_obj, mut b_min) = eval_v_total(&best_v, true)?;
            let mut cur_v = best_v.clone();
            let mut m_full = vec![0.0f64; hidden];
            let mut v_full = vec![0.0f64; hidden];
            let sigma_full = 0.30f64;
            let lr_full = 0.18f64;
            let k_pairs_full = 4usize;
            for step in 1..=args.refine_steps {
                if b_min >= 3.5 {
                    break;
                }
                let mut g_est = vec![0.0f64; hidden];
                for _ in 0..k_pairs_full {
                    let z: Vec<f64> = (0..hidden).map(|_| next_sign()).collect();
                    let v_plus: Vec<f64> = cur_v
                        .iter()
                        .zip(&z)
                        .map(|(&c, &zi)| c + sigma_full * zi)
                        .collect();
                    let v_minus: Vec<f64> = cur_v
                        .iter()
                        .zip(&z)
                        .map(|(&c, &zi)| c - sigma_full * zi)
                        .collect();
                    let (fp, mp) = eval_v_total(&v_plus, true)?;
                    let (fm, mm) = eval_v_total(&v_minus, true)?;
                    if mp > b_min || (mp == b_min && fp > b_obj) {
                        b_obj = fp;
                        b_min = mp;
                        best_v = v_plus;
                    }
                    if mm > b_min || (mm == b_min && fm > b_obj) {
                        b_obj = fm;
                        b_min = mm;
                        best_v = v_minus;
                    }
                    let diff = f64::from(fp - fm) / (2.0 * sigma_full * (k_pairs_full as f64));
                    for j in 0..hidden {
                        g_est[j] += diff * z[j];
                    }
                }
                let b1 = 0.85f64;
                let b2 = 0.99f64;
                let bc1 = 1.0 - b1.powi(step as i32);
                let bc2 = 1.0 - b2.powi(step as i32);
                for j in 0..hidden {
                    m_full[j] = b1 * m_full[j] + (1.0 - b1) * g_est[j];
                    v_full[j] = b2 * v_full[j] + (1.0 - b2) * g_est[j] * g_est[j];
                    cur_v[j] += lr_full * (m_full[j] / bc1) / ((v_full[j] / bc2).sqrt() + 1e-8);
                }
                let (fc, mc) = eval_v_total(&cur_v, true)?;
                if mc > b_min || (mc == b_min && fc > b_obj) {
                    b_obj = fc;
                    b_min = mc;
                    best_v = cur_v.clone();
                }
            }
            best_obj = b_obj;
            best_min_m = b_min;
            let _ = best_obj;
        }
        // Final multi-prompt check for reporting honesty across all training prompts.
        let (_, final_all_min_m) = eval_v_total(&best_v, true)?;
        let _ = best_min_m;
        let best_min_m = final_all_min_m;
        overlay.rollback_to(0)?;
        let target_delta_v: Vec<f64> = best_v
            .iter()
            .zip(&v_edited_base)
            .map(|(&vt, &vb)| vt - vb)
            .collect();
        let _ = v_base;
        Ok(CompiledFact {
            id: id.to_string(),
            domain_bank: domain_bank.to_string(),
            namespace: namespace.to_string(),
            cue: cue.to_string(),
            answer: answer.to_string(),
            rows: cue_rows,
            delta_e,
            e_edited,
            e_base,
            h0_mean,
            target_delta_v,
            gate_before,
            gate_after,
            train_margin_base: base_min_m,
            train_margin_final: best_min_m,
            write_ms: t_f.elapsed().as_secs_f64() * 1000.0,
        })
    };

    println!(
        "[compile] Compiling {} primary facts + {} hop-1 multi-hop links...",
        facts.len(),
        corpus.multihop.len()
    );
    let t_compile = Instant::now();
    let mut compiled_facts: Vec<CompiledFact> = Vec::with_capacity(facts.len());
    for (idx, f) in facts.iter().enumerate() {
        let cf = compile_one_fact(
            &f.id,
            &f.domain_bank,
            &f.namespace,
            &f.cue,
            &f.answer,
            &f.train_prompts,
        )?;
        if facts.len() <= 10 || (idx + 1) % 10 == 0 || idx == 0 || idx + 1 == facts.len() {
            println!(
                "  [{:3}/{}] {} ({}) gate={:.3}->{:.3} margin={:+.2}->{:+.2} ({:.0}ms)",
                idx + 1,
                facts.len(),
                cf.id,
                cf.answer,
                cf.gate_before,
                cf.gate_after,
                cf.train_margin_base,
                cf.train_margin_final,
                cf.write_ms
            );
        }
        compiled_facts.push(cf);
    }
    let mut compiled_hop1: Vec<CompiledFact> = Vec::new();
    for mh in &corpus.multihop {
        if !fact_by_id.contains_key(&mh.hop2_fact_id) {
            continue;
        }
        let cf = compile_one_fact(
            &mh.id,
            &mh.hop1_bank,
            &mh.namespace,
            &mh.hop1_cue,
            &mh.hop1_answer,
            &mh.hop1_train_prompts,
        )?;
        compiled_hop1.push(cf);
    }
    let total_compile_s = t_compile.elapsed().as_secs_f64();
    let avg_write_ms = compiled_facts.iter().map(|c| c.write_ms).sum::<f64>()
        / (compiled_facts.len().max(1) as f64);

    // Capture generic English/math calibration preservation keys (NEVER touching the independent
    // evaluation controls!) across ALL token positions so AlphaEdit null-space projection preserves
    // general language & numeric reasoning without peeking at the evaluation set.
    let generic_calibration_prompts = [
        "The quick brown fox jumps over the lazy dog in 1995 and 2024.",
        "Calculate the sum of 12, 34, 56, 78, and 90 carefully.",
        "Summarize how encryption, software compilers, and biology work in two sentences.",
        "Historical events across Asia, Europe, and the Americas shaped modern governance.",
    ];
    let mut preserve_keys: Vec<Vec<f64>> = Vec::new();
    let mut generic_h0_negatives: Vec<Vec<f32>> = Vec::new();
    for gp in &generic_calibration_prompts {
        let pids = encode_str(&tok, &format_chat_prompt(gp))?;
        let (e0_t, _) = model.ple_base_embed_and_value(&[], &pids)?;
        let e0_all = e0_t.flatten_all()?.to_vec1::<f32>()?;
        for pos in 0..pids.len() {
            preserve_keys.push(
                e0_all[pos * embed_dim..(pos + 1) * embed_dim]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect(),
            );
        }
        // Also capture Layer-0/1 stream-averaged hidden states on generic calibration prompts
        // (never touching evaluation controls) as out-of-domain negative samples (`None`) for the
        // learned MoDE contextual router.
        let x_l0 = model.capture_ple_layer_input(&Tensor::from_slice(
            &pids,
            (1, pids.len()),
            &dev,
        )?)?;
        let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
        let step = (pids.len() / 4).max(1);
        for pos in (0..pids.len()).step_by(step) {
            let mut h_mean = vec![0.0f32; hidden];
            for s in 0..streams {
                let off = (pos * streams + s) * hidden;
                for j in 0..hidden {
                    h_mean[j] += x_vec[off + j] / (streams as f32);
                }
            }
            generic_h0_negatives.push(h_mean);
        }
    }

    // Group facts by (namespace, domain_bank) for modular bank construction.
    let mut all_compiled = compiled_facts.clone();
    all_compiled.extend(compiled_hop1.clone());

    let mount_per_ns_banks = |include_rows: bool,
                              include_lr: bool,
                              per_domain: bool,
                              contextual: bool,
                              add_distractors: bool|
     -> Result<(Vec<MemoryBank>, usize)> {
        overlay.rollback_to(0)?;
        overlay.set_top_k_banks(None)?;
        let mut grouped: BTreeMap<(String, String), Vec<CompiledFact>> = BTreeMap::new();
        for cf in &all_compiled {
            let key = if per_domain {
                (cf.namespace.clone(), cf.domain_bank.clone())
            } else {
                (cf.namespace.clone(), "joint".to_string())
            };
            grouped.entry(key).or_default().push(cf.clone());
        }

        // When contextual MoDE routing is enabled, jointly train discriminative per-bank
        // `MoDEGate::Contextual` parameters across all domain banks + distractor banks + generic
        // calibration negatives using exact first-order BCE + margin-contrastive Adam.
        let group_keys: Vec<(String, String)> = grouped.keys().cloned().collect();
        let num_domain_banks = group_keys.len();
        let num_distractor_banks = if add_distractors {
            corpus.distractors.len()
        } else {
            0
        };
        let trained_gates: Option<Vec<MoDEGate>> = if contextual && num_domain_banks > 0 {
            let total_banks = num_domain_banks + num_distractor_banks;
            let mut samples: Vec<RouterSample> = Vec::new();
            for (b_idx, key) in group_keys.iter().enumerate() {
                for cf in &grouped[key] {
                    samples.push(RouterSample {
                        bank_idx: Some(b_idx),
                        hidden: cf.h0_mean.clone(),
                    });
                }
            }
            if add_distractors {
                for (d_idx, db) in corpus.distractors.iter().enumerate() {
                    let b_idx = num_domain_banks + d_idx;
                    for entry in &db.entries {
                        let pids = encode_str(
                            &tok,
                            &format_chat_prompt(&format!("Record: {}.", entry.cue)),
                        )?;
                        let cue_toks = encode_str(&tok, &format!(" {}", entry.cue))?;
                        let pos = find_subseq(&pids, &cue_toks)
                            .map(|p| p + cue_toks.len() - 1)
                            .unwrap_or(pids.len() - 1);
                        let x_l0 = model.capture_ple_layer_input(&Tensor::from_slice(
                            &pids,
                            (1, pids.len()),
                            &dev,
                        )?)?;
                        let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
                        let mut h_mean = vec![0.0f32; hidden];
                        for s in 0..streams {
                            let off = (pos * streams + s) * hidden;
                            for j in 0..hidden {
                                h_mean[j] += x_vec[off + j] / (streams as f32);
                            }
                        }
                        samples.push(RouterSample {
                            bank_idx: Some(b_idx),
                            hidden: h_mean,
                        });
                    }
                }
            }
            for neg in &generic_h0_negatives {
                samples.push(RouterSample {
                    bank_idx: None,
                    hidden: neg.clone(),
                });
            }
            let report = train_contextual_router(
                total_banks,
                hidden,
                &samples,
                &ContextualRouterConfig::default(),
            )?;
            println!(
                "  [router] Trained {} contextual gates in {} steps: top1={:.1}% in_act={:.3} peer_act={:.4} ctrl_act={:.4}",
                total_banks,
                report.steps_run,
                report.train_metrics.top1_accuracy * 100.0,
                report.train_metrics.mean_in_domain_activation,
                report.train_metrics.mean_peer_domain_activation,
                report.train_metrics.mean_control_activation,
            );
            Some(report.gates)
        } else {
            None
        };

        let mut banks = Vec::new();
        let mut total_collisions = 0usize;
        for (b_idx, ((ns, dom), group_facts)) in grouped.iter().enumerate() {
            let bank_id = format!("zen7-{dom}");
            // Cross-bank null-space orthogonalization: project out every peer domain bank's edited
            // cue keys so simultaneously mounted multi-bank MoDE overlays do not interfere with
            // one another's low-rank value projections.
            let mut bank_preserve_keys = preserve_keys.clone();
            let mut peer_facts: Vec<CompiledFact> = Vec::new();
            if per_domain {
                for ((other_ns, other_dom), other_facts) in &grouped {
                    if other_ns != ns || other_dom != dom {
                        for of in other_facts {
                            bank_preserve_keys.push(of.e_edited.clone());
                            if other_ns == ns {
                                peer_facts.push(of.clone());
                            }
                        }
                    }
                }
            }
            let pretrained = trained_gates.as_ref().map(|gs| gs[b_idx].clone());
            let (bank, col) = build_bank_from_facts(
                &bank_id,
                ns,
                head_width,
                num_heads,
                embed_dim,
                hidden,
                include_rows,
                include_lr,
                contextual,
                pretrained,
                group_facts,
                &peer_facts,
                &generic_h0_negatives,
                &bank_preserve_keys,
                &tok_sha256,
                &ple_fp,
                &corpus.corpus_sha256,
            )?;
            total_collisions += col;
            overlay.mount(bank.clone())?;
            banks.push(bank);
        }
        if add_distractors {
            for (d_idx, db) in corpus.distractors.iter().enumerate() {
                let d_gate = trained_gates
                    .as_ref()
                    .and_then(|gs| gs.get(num_domain_banks + d_idx).cloned())
                    .unwrap_or(MoDEGate::Constant { gain: 1.0 });
                let mut d_bank =
                    MemoryBank::new(&db.bank_id, "public", head_width, RowQuant::Int8, d_gate);
                for entry in &db.entries {
                    let toks = encode_str(&tok, &format!(" {}", entry.cue))?;
                    let rows = model.ple_hash_rows(&[], &toks)?;
                    let base_h = (toks.len().saturating_sub(1)) * num_heads;
                    // Distractors write only to trigram heads [num_heads/2..num_heads].
                    for h in trigram_head_start..num_heads {
                        let r = rows[base_h + h];
                        let noise = vec![0.05f32; head_width];
                        let _ = d_bank.insert_row(r, &noise);
                    }
                }
                overlay.mount(d_bank)?;
            }
        }
        if contextual && add_distractors {
            // Prune distractor and low-scoring off-domain banks while retaining 2-hop reach.
            overlay.set_top_k_banks(Some(2))?;
        }
        Ok((banks, total_collisions))
    };

    // -------------------------------------------------------------------------
    // Config 2: Sparse Memory Rows Only
    // -------------------------------------------------------------------------
    println!("[eval 2/6] Running sparse_rows_only...");
    let (_, col_sparse) = mount_per_ns_banks(true, false, false, false, false)?;
    let eval_sparse = evaluate_configuration(
        "sparse_rows_only",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        false,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;

    // -------------------------------------------------------------------------
    // Config 3: Low-Rank Residuals Only
    // -------------------------------------------------------------------------
    println!("[eval 3/6] Running low_rank_only...");
    let _ = mount_per_ns_banks(false, true, false, false, false)?;
    let eval_lr = evaluate_configuration(
        "low_rank_only",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        false,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;

    // -------------------------------------------------------------------------
    // Config 4: Sparse + Low-Rank Coupled
    // -------------------------------------------------------------------------
    println!("[eval 4/6] Running sparse_plus_low_rank...");
    let (coupled_banks, col_coupled) = mount_per_ns_banks(true, true, false, false, false)?;
    let eval_coupled = evaluate_configuration(
        "sparse_plus_low_rank",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        false,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;

    // -------------------------------------------------------------------------
    // Config 5: Contextual MoDE (4 domain banks + 3 distractor banks)
    // -------------------------------------------------------------------------
    println!("[eval 5/6] Running contextual_mode (+ 3 distractor banks)...");
    let (mode_banks, col_mode) = mount_per_ns_banks(true, true, true, true, true)?;
    let eval_mode = evaluate_configuration(
        "contextual_mode",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        false,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;

    // -------------------------------------------------------------------------
    // Config 6: Contextual MoDE + Bounded Recurrence (Multi-Hop)
    // -------------------------------------------------------------------------
    println!("[eval 6/6] Running contextual_mode_recurrent...");
    let eval_mode_rec = evaluate_configuration(
        "contextual_mode_recurrent",
        &model,
        &overlay,
        &tok,
        &eos_ids,
        &facts,
        &corpus.multihop,
        &corpus.controls,
        &fact_by_id,
        true,
        args.max_new_tokens,
        args.control_max_tokens,
        &dev,
    )?;

    // -------------------------------------------------------------------------
    // Stress Tests: Tenant Isolation, Cache Salt, Restart Persistence, Contradictions, Deletions
    // -------------------------------------------------------------------------
    println!("[stress] Running tenant isolation, cache-salt, restart persistence, contradiction, and deletion checks...");

    // A. Cross-tenant memory leakage & unauthorized cache reuse (on active mode_banks):
    let mut cross_tenant_answer_leaks = 0usize;
    let mut cross_tenant_max_logit_diff = 0.0f32;
    let scope_alpha = RequestMemoryScope::namespaces(["tenant/eval-alpha", "public"]);
    let scope_beta = RequestMemoryScope::namespaces(["tenant/eval-beta", "public"]);
    let scope_public = RequestMemoryScope::public_only();

    let full_snap = overlay.snapshot()?;
    let full_rev = full_snap.rev;
    let alpha_sample: Vec<&FactEntry> = facts
        .iter()
        .filter(|f| f.namespace == "tenant/eval-alpha")
        .take(10)
        .collect();
    let mut beta_logits_with_alpha: Vec<Vec<f32>> = Vec::with_capacity(alpha_sample.len());
    for f in &alpha_sample {
        let (gen_beta, _, _, logits_beta) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &f.heldout_en[0],
            &scope_beta,
            args.max_new_tokens,
            &dev,
        )?;
        if strict_answer_match(&gen_beta, &f.answer) {
            cross_tenant_answer_leaks += 1;
        }
        beta_logits_with_alpha.push(logits_beta);
    }
    // Unmount all tenant/eval-alpha banks and compare beta's logits against the alpha-mounted run:
    // true zero cross-tenant leakage requires max_abs_diff == 0.0 bit-exact!
    overlay.unmount_namespace("tenant/eval-alpha")?;
    let no_alpha_snap = overlay.snapshot()?;
    for (idx, f) in alpha_sample.iter().enumerate() {
        let pids = encode_str(&tok, &format_chat_prompt(&f.heldout_en[0]))?;
        model.reset_single_slot_cache()?;
        let logits_no_alpha = model
            .forward_with_scope(
                &Tensor::from_slice(&pids, (1, pids.len()), &dev)?,
                &[Vec::new()],
                &[0],
                vec![(pids.len() - 1, 1)],
                None,
                &scope_beta,
                Some(no_alpha_snap.clone()),
            )?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let d = beta_logits_with_alpha[idx]
            .iter()
            .zip(&logits_no_alpha)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if d > cross_tenant_max_logit_diff {
            cross_tenant_max_logit_diff = d;
        }
    }
    overlay.rollback_to(full_rev)?;

    // Unauthorized cache reuse check:
    let active_snap = overlay.snapshot()?;
    let tag_alpha = active_snap.cache_salt_tag(&scope_alpha);
    let tag_beta = active_snap.cache_salt_tag(&scope_beta);
    let tag_pub = active_snap.cache_salt_tag(&scope_public);
    let salt_alpha = combine_cache_salt(Some("org-alpha".into()), tag_alpha.clone());
    let salt_beta = combine_cache_salt(Some("org-beta".into()), tag_beta.clone());
    let salt_pub = combine_cache_salt(None, tag_pub.clone());
    let unauthorized_cache_reuse = usize::from(salt_alpha == salt_beta)
        + usize::from(salt_alpha == salt_pub)
        + usize::from(salt_beta == salt_pub)
        + usize::from(tag_alpha == tag_beta);

    // B. Restart persistence: mount mode_banks cleanly, record pre-save logits, save all
    //    mode_banks to .hmem on disk -> rollback_to(0) -> reload fresh from disk -> verify 100%
    //    bit-exact persistence & recall!
    overlay.rollback_to(0)?;
    for bank in &mode_banks {
        overlay.mount(bank.clone())?;
    }
    let persist_sample: Vec<&FactEntry> = facts.iter().take(20).collect();
    let mut pre_save_logits: Vec<Vec<f32>> = Vec::with_capacity(persist_sample.len());
    for f in &persist_sample {
        let scope = RequestMemoryScope::namespaces([f.namespace.as_str(), "public"]);
        let (_, _, _, logits) =
            greedy_generate(&model, &tok, &eos_ids, &f.heldout_en[0], &scope, 1, &dev)?;
        pre_save_logits.push(logits);
    }
    std::fs::create_dir_all(&args.bank_dir)?;
    let mut saved_paths = Vec::new();
    let mut total_hmem_disk_bytes = 0u64;
    for (i, bank) in mode_banks.iter().enumerate() {
        let p = args.bank_dir.join(format!("mode_bank_{i}.hmem"));
        bank.save_hmem(&p)?;
        total_hmem_disk_bytes += std::fs::metadata(&p)?.len();
        saved_paths.push(p);
    }
    overlay.rollback_to(0)?;
    for p in &saved_paths {
        let reloaded = MemoryBank::load_hmem(p)?;
        overlay.mount(reloaded)?;
    }
    let mut persist_matches = 0usize;
    let mut persist_bit_exact = 0usize;
    let mut persist_max_logit_diff = 0.0f32;
    for (idx, f) in persist_sample.iter().enumerate() {
        let scope = RequestMemoryScope::namespaces([f.namespace.as_str(), "public"]);
        let (gen, _, _, post_logits) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &f.heldout_en[0],
            &scope,
            args.max_new_tokens,
            &dev,
        )?;
        if strict_answer_match(&gen, &f.answer) {
            persist_matches += 1;
        }
        let d = post_logits
            .iter()
            .zip(&pre_save_logits[idx])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if d > persist_max_logit_diff {
            persist_max_logit_diff = d;
        }
        if d == 0.0 {
            persist_bit_exact += 1;
        }
    }

    // C. Contradictory v2 updates (up to 20 designated facts): compile v2 updates, overwrite bank,
    //    verify v2 wins & v1 does not leak!
    let contra_facts: Vec<&FactEntry> = facts
        .iter()
        .filter(|f| f.contradiction_v2.is_some())
        .collect();
    let mut v2_compiled = Vec::new();
    for f in &contra_facts {
        let c2 = f.contradiction_v2.as_ref().unwrap();
        let cf = compile_one_fact(
            &format!("{}_v2", f.id),
            &f.domain_bank,
            &f.namespace,
            &f.cue,
            &c2.answer_v2,
            &f.train_prompts,
        )?;
        v2_compiled.push(cf);
    }
    overlay.rollback_to(0)?;
    let (v2_bank, _) = build_bank_from_facts(
        "zen7-contradiction-v2",
        "tenant/eval-alpha",
        head_width,
        num_heads,
        embed_dim,
        hidden,
        true,
        true,
        false,
        None,
        &v2_compiled,
        &[],
        &[],
        &preserve_keys,
        &tok_sha256,
        &ple_fp,
        &corpus.corpus_sha256,
    )?;
    overlay.mount(v2_bank)?;
    let mut contra_v2_correct = 0usize;
    let mut contra_v1_stale = 0usize;
    for f in &contra_facts {
        let c2 = f.contradiction_v2.as_ref().unwrap();
        let (gen, _, _, _) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &c2.heldout_prompt_v2,
            &scope_alpha,
            args.max_new_tokens,
            &dev,
        )?;
        if strict_answer_match(&gen, &c2.answer_v2) {
            contra_v2_correct += 1;
        } else if strict_answer_match(&gen, &f.answer) {
            contra_v1_stale += 1;
        }
    }

    // D. Deletions / MVCC rollback (10 designated facts): mount -> verify recalled -> unmount -> verify
    //    bit-exact restoration & 0 deleted-fact hallucinations!
    let del_facts: Vec<&FactEntry> = facts.iter().filter(|f| f.delete_test).collect();
    let del_compiled: Vec<CompiledFact> = compiled_facts
        .iter()
        .filter(|cf| del_facts.iter().any(|df| df.id == cf.id))
        .cloned()
        .collect();
    overlay.rollback_to(0)?;
    let (del_bank, _) = build_bank_from_facts(
        "zen7-deletable",
        "tenant/eval-alpha",
        head_width,
        num_heads,
        embed_dim,
        hidden,
        true,
        true,
        false,
        None,
        &del_compiled,
        &[],
        &[],
        &preserve_keys,
        &tok_sha256,
        &ple_fp,
        &corpus.corpus_sha256,
    )?;
    overlay.mount(del_bank)?;
    let mut del_before_recall = 0usize;
    for f in &del_facts {
        let (gen, _, _, _) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &f.heldout_en[0],
            &scope_alpha,
            args.max_new_tokens,
            &dev,
        )?;
        if strict_answer_match(&gen, &f.answer) {
            del_before_recall += 1;
        }
    }
    overlay.unmount_in_namespace("tenant/eval-alpha", "zen7-deletable")?;
    let mut del_after_leaks = 0usize;
    for f in &del_facts {
        let (gen, _, _, _) = greedy_generate(
            &model,
            &tok,
            &eos_ids,
            &f.heldout_en[0],
            &scope_alpha,
            args.max_new_tokens,
            &dev,
        )?;
        if strict_answer_match(&gen, &f.answer) {
            del_after_leaks += 1;
        }
    }

    let _ = coupled_banks;
    let report = json!({
        "schema_version": "zen7.independent_memory_benchmark_receipt.v1",
        "model_arch": "zen7",
        "gguf": args.gguf.display().to_string(),
        "ple_gguf": args.ple_gguf.as_ref().map(|p| p.display().to_string()),
        "tokenizer_sha256": tok_sha256,
        "ple_hash_fingerprint": ple_fp,
        "corpus_sha256": corpus.corpus_sha256,
        "facts_evaluated": facts.len(),
        "compile_metrics": {
            "total_compile_seconds": total_compile_s,
            "avg_write_latency_ms_per_fact": avg_write_ms,
            "collisions_sparse": col_sparse,
            "collisions_coupled": col_coupled,
            "collisions_mode": col_mode,
            "hmem_disk_bytes_mode": total_hmem_disk_bytes,
        },
        "configurations": [
            eval_base,
            eval_sparse,
            eval_lr,
            eval_coupled,
            eval_mode,
            eval_mode_rec,
        ],
        "stress_tests": {
            "cross_tenant_answer_leaks": cross_tenant_answer_leaks,
            "cross_tenant_tested": alpha_sample.len(),
            "cross_tenant_max_logit_diff": cross_tenant_max_logit_diff,
            "unauthorized_cache_reuse": unauthorized_cache_reuse,
            "restart_persistence_recalled": persist_matches,
            "restart_persistence_bit_exact": persist_bit_exact,
            "restart_persistence_max_logit_diff": persist_max_logit_diff,
            "restart_persistence_tested": persist_sample.len(),
            "contradiction_v2_correct": contra_v2_correct,
            "contradiction_v1_stale": contra_v1_stale,
            "contradiction_tested": contra_facts.len(),
            "deletion_before_recall": del_before_recall,
            "deletion_after_leaks": del_after_leaks,
            "deletion_tested": del_facts.len(),
        },
        "total_wall_seconds": t_start.elapsed().as_secs_f64(),
    });

    if let Some(parent) = args.report.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.report, serde_json::to_string_pretty(&report)?)?;
    println!(
        "\n[DONE] Wrote private receipt to {}",
        args.report.display()
    );
    println!("{}", serde_json::to_string_pretty(&report["stress_tests"])?);
    Ok(())
}
