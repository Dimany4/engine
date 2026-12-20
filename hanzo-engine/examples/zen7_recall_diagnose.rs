//! Stage-by-stage diagnostic waterfall for Zen 7 semantic memory recall (P0 #2).
//!
//! Runs on a stratified subset (default 20 facts: 5 per domain) of a private evaluation corpus
//! on the real 40-layer Zen 7 checkpoint and attributes recall loss across every stage:
//!   - Stage 0: Per-stream PLE gate on train, heldout_en[0] (cue-early), heldout_en[1] (cue-late), ML
//!   - Stage 1A / 1B / 1C: Single-fact isolated greedy recall & logit margin BEFORE joint packing,
//!     broken down by single-token vs multi-token answers and cue-early vs cue-late prompts
//!   - Stage 2: Joint AlphaEdit null-space packing at N=5 (per-domain) and N=20 (joint), including
//!     Gram conditioning, ||V||_F, edit reconstruction error, and off-cue leakage on prompt tokens
//!   - Stage 3: Post-PR-#268 BTreeMap bit-exact multi-bank persistence + un-orthogonalized 4-bank
//!     interference vs top_k_banks=1 vs cross-bank null-space orthogonalization

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use hanzo_engine::load_zen6_gguf_for_compile;
use hanzo_engine::memory::{
    LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
};
use hanzo_engine::zen7::Zen7ModelWeights;
use hanzo_ml::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "zen7_recall_diagnose")]
struct Args {
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long)]
    ple_gguf: Option<PathBuf>,
    #[arg(long)]
    tokenizer: PathBuf,
    #[arg(long)]
    corpus: PathBuf,
    /// Number of facts per domain to sample (4 domains * per_domain = total).
    #[arg(long, default_value_t = 5)]
    per_domain: usize,
    /// ZO-Adam refinement steps in Stage 1C (matches benchmark default=6).
    #[arg(long, default_value_t = 6)]
    refine_steps: usize,
    /// Private JSON receipt output path.
    #[arg(long)]
    receipt_out: PathBuf,
}

#[derive(Debug, Deserialize)]
struct Corpus {
    facts: Vec<FactEntry>,
}

#[derive(Debug, Deserialize, Clone)]
struct FactEntry {
    id: String,
    domain_bank: String,
    #[allow(dead_code)]
    namespace: String,
    cue: String,
    attribute: String,
    answer: String,
    train_prompts: Vec<String>,
    heldout_en: Vec<String>,
    heldout_multilingual: Vec<MultilingualEntry>,
}

#[derive(Debug, Deserialize, Clone)]
struct MultilingualEntry {
    #[allow(dead_code)]
    lang: String,
    prompt: String,
}

#[derive(Debug, Serialize)]
struct FactDiag {
    id: String,
    domain: String,
    answer_tokens: usize,
    // Stage 0 gates
    gate_train0_before: f64,
    gate_train0_after: f64,
    gate_en0_after: f64,
    gate_en1_after: f64,
    gate_ml_after: f64,
    // Stage 1 isolated margins & greedy hits
    base_train_min_m: f32,
    s1a_train_min_m: f32,
    s1b_train_min_m: f32,
    s1c_train_min_m: f32,
    s1_iso_train_hits: usize,
    s1_iso_en0_hit: bool,
    s1_iso_en1_hit: bool,
    s1_iso_ml_hit: bool,
    s1_iso_en0_min_m: f32,
    s1_iso_en1_min_m: f32,
    s1_iso_ml_min_m: f32,
    // Stage 2 joint N=20 hits
    s2_joint_train_hits: usize,
    s2_joint_en0_hit: bool,
    s2_joint_en1_hit: bool,
    s2_joint_ml_hit: bool,
    s2_joint_en0_min_m: f32,
    s2_joint_en1_min_m: f32,
    // Stage 2 per-domain N=5 hits (isolated domain bank)
    s2_dom_en0_hit: bool,
    s2_dom_en1_hit: bool,
    s2_dom_ml_hit: bool,
    // Stage 3 multi-bank hits
    s3_4bank_all_en0_hit: bool,
    s3_4bank_all_en1_hit: bool,
    s3_4bank_all_ml_hit: bool,
    s3_4bank_crossnull_en0_hit: bool,
    s3_4bank_crossnull_en1_hit: bool,
    s3_4bank_crossnull_ml_hit: bool,
}

#[derive(Debug, Serialize)]
struct StageSummary {
    n_facts: usize,
    single_tok_facts: usize,
    multi_tok_facts: usize,
    mean_gate_train0_before: f64,
    mean_gate_train0_after: f64,
    mean_gate_en0_after: f64,
    mean_gate_en1_after: f64,
    mean_gate_ml_after: f64,
    // Waterfall recall counts
    s1_iso_train: String,
    s1_iso_en_total: String,
    s1_iso_en0_early: String,
    s1_iso_en1_late: String,
    s1_iso_ml: String,
    s1_iso_en_single_tok: String,
    s1_iso_en_multi_tok: String,
    s2_dom5_en_total: String,
    s2_dom5_ml: String,
    s2_joint20_train: String,
    s2_joint20_en_total: String,
    s2_joint20_en0_early: String,
    s2_joint20_en1_late: String,
    s2_joint20_ml: String,
    s3_4bank_all_en_total: String,
    s3_4bank_all_ml: String,
    s3_4bank_crossnull_en_total: String,
    s3_4bank_crossnull_ml: String,
    // Stage 2 linear-algebra diagnostics
    joint20_gram_diag_min: f64,
    joint20_gram_diag_max: f64,
    joint20_v_frob: f64,
    joint20_edit_rel_err: f64,
    joint20_off_cue_delta_v_max: f64,
    joint20_off_cue_delta_v_mean: f64,
    // Post-PR-#268 BTreeMap determinism check
    multibank_reload_max_logit_diff: f32,
}

#[derive(Debug, Serialize)]
struct DiagnosisReceipt {
    summary: StageSummary,
    per_fact: Vec<FactDiag>,
    elapsed_seconds: f64,
}

fn format_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn encode_str(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    Ok(tok
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?
        .get_ids()
        .to_vec())
}

fn find_subseq(hay: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

struct Cholesky {
    n: usize,
    l: Vec<f64>,
}

impl Cholesky {
    fn factorize(a: &[f64], n: usize) -> Result<Self> {
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if sum <= 0.0 {
                        anyhow::bail!("Cholesky failed at diag {i}: {sum}");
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
            let mut s = b[i];
            for k in 0..i {
                s -= self.l[i * n + k] * y[k];
            }
            y[i] = s / self.l[i * n + i];
        }
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= self.l[k * n + i] * x[k];
            }
            x[i] = s / self.l[i * n + i];
        }
        x
    }
}

fn orthonormalize(vecs: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in vecs {
        let mut w = v.clone();
        for b in &basis {
            let dot: f64 = w.iter().zip(b).map(|(x, y)| x * y).sum();
            for (wi, bi) in w.iter_mut().zip(b) {
                *wi -= dot * bi;
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > tol {
            for wi in &mut w {
                *wi /= norm;
            }
            basis.push(w);
        }
    }
    basis
}

fn ple_gate_per_stream(
    h_streams: &[f64],
    e_vec: &[f64],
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
        let mut s = 0.0f64;
        for c in 0..embed_dim {
            s += row[c] * e_vec[c];
        }
        k[r] = s;
    }
    let scale = 1.0 / (hidden as f64).sqrt();
    let mut sum_g = 0.0f64;
    for s in 0..streams {
        let off = s * hidden;
        let mut sq_q = 0.0f64;
        let mut sq_k = 0.0f64;
        for j in 0..hidden {
            sq_q += h_streams[off + j] * h_streams[off + j];
            sq_k += k[off + j] * k[off + j];
        }
        let inv_q = 1.0 / (sq_q / (hidden as f64) + 1e-6).sqrt();
        let inv_k = 1.0 / (sq_k / (hidden as f64) + 1e-6).sqrt();
        let mut dot = 0.0f64;
        for j in 0..hidden {
            let qn = h_streams[off + j] * inv_q * nq[off + j];
            let kn = k[off + j] * inv_k * nk[off + j];
            dot += qn * kn;
        }
        let sc = dot * scale;
        let ssr = sc.signum() * sc.abs().max(1e-6).sqrt();
        let g = 1.0 / (1.0 + (-ssr).exp());
        sum_g += g;
    }
    sum_g / (streams as f64)
}

fn eval_seq_margin(
    model: &Zen7ModelWeights,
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

fn greedy_first_match(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    answer: &str,
    scope: &RequestMemoryScope,
    dev: &Device,
) -> Result<bool> {
    let snap = model.memory_overlay_snapshot()?;
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_slice(prompt_ids, (1, prompt_ids.len()), dev)?;
    let logits = model.forward_with_scope(
        &ids,
        &[Vec::new()],
        &[0],
        vec![(prompt_ids.len() - 1, 1)],
        None,
        scope,
        snap.clone(),
    )?;
    let argmax = |t: &Tensor| -> Result<u32> {
        let v: Vec<f32> = t
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1()?;
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                bi = i;
            }
        }
        Ok(bi as u32)
    };
    let mut next_tok = argmax(&logits)?;
    let mut history = prompt_ids.to_vec();
    let mut gen = Vec::with_capacity(16);
    let mut off = prompt_ids.len();
    for _ in 0..16 {
        gen.push(next_tok);
        if next_tok == 248044 || next_tok == 248046 || next_tok == 151645 || next_tok == 151643 {
            break;
        }
        let ps = history.len().saturating_sub(2);
        let prior = vec![history[ps..].to_vec()];
        history.push(next_tok);
        let step_ids = Tensor::from_slice(&[next_tok], (1, 1), dev)?;
        let step_l = model.forward_with_scope(
            &step_ids,
            &prior,
            &[off],
            vec![(0, 1)],
            None,
            scope,
            snap.clone(),
        )?;
        off += 1;
        next_tok = argmax(&step_l)?;
    }
    let text = tok
        .decode(&gen, true)
        .map_err(|e| anyhow::anyhow!("decode error: {e}"))?;
    Ok(text.to_lowercase().contains(&answer.to_lowercase()))
}

#[derive(Clone)]
struct CompiledFact {
    entry: FactEntry,
    rows: Vec<u32>,
    delta_e: Vec<f32>,
    e_edited: Vec<f64>,
    #[allow(dead_code)]
    h0_mean: Vec<f32>,
    target_delta_v: Vec<f64>,
    train_ids: Vec<Vec<u32>>,
    en0_ids: Vec<u32>,
    en1_ids: Vec<u32>,
    ml_ids: Vec<u32>,
    tgt_ids: Vec<u32>,
    // Stage 0 & 1 measurements
    gate_train0_before: f64,
    gate_train0_after: f64,
    gate_en0_after: f64,
    gate_en1_after: f64,
    gate_ml_after: f64,
    base_train_min_m: f32,
    s1a_train_min_m: f32,
    s1b_train_min_m: f32,
    s1c_train_min_m: f32,
    s1_iso_train_hits: usize,
    s1_iso_en0_hit: bool,
    s1_iso_en1_hit: bool,
    s1_iso_ml_hit: bool,
    s1_iso_en0_min_m: f32,
    s1_iso_en1_min_m: f32,
    s1_iso_ml_min_m: f32,
}

fn solve_alphaedit(
    facts: &[&CompiledFact],
    preserve_keys: &[Vec<f64>],
    embed_dim: usize,
    hidden: usize,
    dim_start: usize,
) -> Result<(LowRankWeightDelta, f64, f64, f64, f64)> {
    let m = facts.len();
    let active_dim = embed_dim - dim_start;
    let pres_sub: Vec<Vec<f64>> = preserve_keys
        .iter()
        .map(|p| p[dim_start..embed_dim].to_vec())
        .collect();
    let q_pres = orthonormalize(&pres_sub, 1e-9);

    let mut e_null: Vec<Vec<f64>> = Vec::with_capacity(m);
    for sf in facts {
        let mut w = sf.e_edited[dim_start..embed_dim].to_vec();
        for q in &q_pres {
            let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
            for (wi, qi) in w.iter_mut().zip(q) {
                *wi -= dot * qi;
            }
        }
        e_null.push(w);
    }

    let mut gram = vec![0.0f64; m * m];
    let mut diag_min = f64::INFINITY;
    let mut diag_max = 0.0f64;
    for i in 0..m {
        for j in 0..=i {
            let dot: f64 = e_null[i].iter().zip(&e_null[j]).map(|(a, b)| a * b).sum();
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
        diag_min = diag_min.min(gram[i * m + i]);
        diag_max = diag_max.max(gram[i * m + i]);
        gram[i * m + i] += 1e-6;
    }
    let chol = Cholesky::factorize(&gram, m)?;
    let mut gram_inv = vec![0.0f64; m * m];
    for c in 0..m {
        let mut e_c = vec![0.0f64; m];
        e_c[c] = 1.0;
        let col = chol.solve(&e_c);
        for r in 0..m {
            gram_inv[r * m + c] = col[r];
        }
    }

    let mut v_flat = vec![0.0f32; embed_dim * m];
    let mut v_frob_sq = 0.0f64;
    for d_sub in 0..active_dim {
        let d = dim_start + d_sub;
        for k in 0..m {
            let mut acc = 0.0f64;
            for j in 0..m {
                acc += e_null[j][d_sub] * gram_inv[j * m + k];
            }
            v_flat[d * m + k] = acc as f32;
            v_frob_sq += acc * acc;
        }
    }
    let mut u_flat = vec![0.0f32; hidden * m];
    for col in 0..m {
        for r in 0..hidden {
            u_flat[r * m + col] = facts[col].target_delta_v[r] as f32;
        }
    }

    // Measure exact edit rel err on facts[i].e_edited
    let mut num_err_sq = 0.0f64;
    let mut den_sq = 0.0f64;
    for sf in facts {
        let mut z = vec![0.0f64; m];
        for d in dim_start..embed_dim {
            let ed = sf.e_edited[d];
            for k in 0..m {
                z[k] += f64::from(v_flat[d * m + k]) * ed;
            }
        }
        for r in 0..hidden {
            let mut pred = 0.0f64;
            for k in 0..m {
                pred += f64::from(u_flat[r * m + k]) * z[k];
            }
            let diff = pred - sf.target_delta_v[r];
            num_err_sq += diff * diff;
            den_sq += sf.target_delta_v[r] * sf.target_delta_v[r];
        }
    }
    let edit_rel_err = (num_err_sq / den_sq.max(1e-12)).sqrt();
    Ok((
        LowRankWeightDelta {
            d_out: hidden,
            d_in: embed_dim,
            rank: m,
            u: u_flat,
            v: v_flat,
        },
        diag_min,
        diag_max,
        v_frob_sq.sqrt(),
        edit_rel_err,
    ))
}

fn build_bank(
    bank_id: &str,
    facts: &[&CompiledFact],
    preserve_keys: &[Vec<f64>],
    head_width: usize,
    num_heads: usize,
    embed_dim: usize,
    hidden: usize,
) -> Result<(MemoryBank, f64, f64, f64, f64)> {
    let tri_start = num_heads / 2;
    let dim_start = tri_start * head_width;
    let mut bank = MemoryBank::new(
        bank_id,
        "public",
        head_width,
        RowQuant::Int8,
        MoDEGate::Constant { gain: 1.0 },
    );
    let mut owned = HashSet::new();
    for sf in facts {
        for h in tri_start..num_heads {
            let rid = sf.rows[h];
            if owned.insert(rid) {
                bank.insert_row(rid, &sf.delta_e[h * head_width..(h + 1) * head_width])?;
            }
        }
    }
    let (lr, dmin, dmax, vfrob, erel) =
        solve_alphaedit(facts, preserve_keys, embed_dim, hidden, dim_start)?;
    bank.value_proj_delta = Some(lr);
    Ok((bank, dmin, dmax, vfrob, erel))
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args = Args::parse();
    let dev = Device::cuda_if_available(0)?;
    let dtype = if dev.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let tok = Tokenizer::from_file(&args.tokenizer).map_err(|e| anyhow::anyhow!("{e}"))?;
    let corpus: Corpus = serde_json::from_str(
        &std::fs::read_to_string(&args.corpus)
            .with_context(|| format!("read corpus {}", args.corpus.display()))?,
    )?;

    // Stratified sample: `per_domain` facts from each of the 4 domains.
    let mut by_dom: BTreeMap<String, Vec<FactEntry>> = BTreeMap::new();
    for f in corpus.facts {
        by_dom.entry(f.domain_bank.clone()).or_default().push(f);
    }
    let mut selected: Vec<FactEntry> = Vec::new();
    for (_dom, mut list) in by_dom {
        list.truncate(args.per_domain);
        selected.extend(list);
    }
    println!(
        "[diag] Sampled {} stratified facts ({} per domain)",
        selected.len(),
        args.per_domain
    );

    let mut gguf_paths = vec![args.gguf.clone()];
    if let Some(ref p) = args.ple_gguf {
        gguf_paths.push(p.clone());
    }
    let model = load_zen6_gguf_for_compile(&gguf_paths, &dev, dtype)?;
    let overlay = model.memory_overlay().context("no PLE overlay")?;
    let head_width = model.ple_head_width()?;
    let num_heads = model.ple_num_heads()?;
    let embed_dim = head_width * num_heads;
    let streams = model.num_streams();
    let tri_start = num_heads / 2;
    let tri_dim_start = tri_start * head_width;
    let tri_dim = embed_dim - tri_dim_start;

    let (w_key_t, w_val_t, nq_t, nk_t) = model.ple_weights_f32()?;
    let (c_dim, _) = w_key_t.dims2()?;
    let (hidden, _) = w_val_t.dims2()?;
    let wk_tri_dev = w_key_t
        .narrow(1, tri_dim_start, tri_dim)?
        .contiguous()?
        .to_device(&dev)?;
    let wkt_wk = wk_tri_dev
        .t()?
        .matmul(&wk_tri_dev)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut a_key = vec![0.0f64; tri_dim * tri_dim];
    for i in 0..tri_dim {
        for j in 0..tri_dim {
            a_key[i * tri_dim + j] = f64::from(wkt_wk[i * tri_dim + j]);
        }
        a_key[i * tri_dim + i] += 0.005;
    }
    let a_key_chol = Cholesky::factorize(&a_key, tri_dim)?;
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

    // Precompute concept embeddings (matching zen7_memory_benchmark.rs)
    let mut unique_targets: Vec<(String, String)> = Vec::new();
    let mut seen_w = HashSet::new();
    for f in &selected {
        if seen_w.insert(f.answer.clone()) {
            unique_targets.push((f.answer.clone(), f.attribute.clone()));
        }
    }
    let mut h0_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    let mut h0_first_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    let mut vple_by_word: HashMap<String, Vec<f64>> = HashMap::new();
    for (w, _) in &unique_targets {
        let p = format_chat_prompt(&format!("The word is {w}."));
        let pids = encode_str(&tok, &p)?;
        let wtoks = encode_str(&tok, &format!(" {w}"))?;
        let wpos = find_subseq(&pids, &wtoks).unwrap_or(pids.len() - 1);
        let last_pos = (wpos + wtoks.len() - 1).min(pids.len() - 1);
        let x0 = model
            .capture_ple_layer_input(&Tensor::from_slice(&pids, (1, pids.len()), &dev)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let avg_streams = |pos: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; hidden];
            for s in 0..streams {
                let off = (pos * streams + s) * hidden;
                for j in 0..hidden {
                    out[j] += f64::from(x0[off + j]) / (streams as f64);
                }
            }
            out
        };
        h0_first_by_word.insert(w.clone(), avg_streams(wpos));
        h0_by_word.insert(w.clone(), avg_streams(last_pos));
        let (_, v0) = model.ple_base_embed_and_value(&[], &pids)?;
        let v0v = v0.flatten_all()?.to_vec1::<f32>()?;
        vple_by_word.insert(
            w.clone(),
            v0v[last_pos * hidden..(last_pos + 1) * hidden]
                .iter()
                .map(|&z| f64::from(z))
                .collect(),
        );
    }

    let scope_all = RequestMemoryScope::all();
    let capture_h0_at_cue = |pids: &[u32], cue_toks: &[u32]| -> Result<Vec<f64>> {
        let p_pos = find_subseq(pids, cue_toks)
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(pids.len() - 1);
        let x0 = model
            .capture_ple_layer_input(&Tensor::from_slice(pids, (1, pids.len()), &dev)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(x0[p_pos * c_dim..(p_pos + 1) * c_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect())
    };

    let mut compiled: Vec<CompiledFact> = Vec::with_capacity(selected.len());
    for (idx, f) in selected.iter().enumerate() {
        let cue_toks = encode_str(&tok, &format!(" {}", f.cue))?;
        let tgt_ids = encode_str(&tok, &f.answer)?;
        let train_ids: Vec<Vec<u32>> = f
            .train_prompts
            .iter()
            .map(|p| encode_str(&tok, &format_chat_prompt(p)))
            .collect::<Result<_>>()?;
        let en0_ids = encode_str(&tok, &format_chat_prompt(&f.heldout_en[0]))?;
        let en1_ids = encode_str(&tok, &format_chat_prompt(&f.heldout_en[1]))?;
        let ml_ids = encode_str(&tok, &format_chat_prompt(&f.heldout_multilingual[0].prompt))?;

        let pos0 = find_subseq(&train_ids[0], &cue_toks)
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(train_ids[0].len() - 1);
        let all_rows = model.ple_hash_rows(&[], &train_ids[0])?;
        let cue_rows = all_rows[pos0 * num_heads..(pos0 + 1) * num_heads].to_vec();

        // Capture Stage 0 hidden states on 3 training/generic contexts (identical to benchmark)
        let ctx_prompts = [
            train_ids[0].clone(),
            encode_str(
                &tok,
                &format_chat_prompt(&format!("Identify {}'s registered record.", f.cue)),
            )?,
            encode_str(&tok, &format_chat_prompt(&format!("Record: {}.", f.cue)))?,
        ];
        let mut h0_slices = Vec::with_capacity(3);
        for cp in &ctx_prompts {
            h0_slices.push(capture_h0_at_cue(cp, &cue_toks)?);
        }
        // Diagnostic-only capture of Layer-0 hidden state on heldout en0, en1, ml (NEVER used to fit!)
        let h0_en0 = capture_h0_at_cue(&en0_ids, &cue_toks)?;
        let h0_en1 = capture_h0_at_cue(&en1_ids, &cue_toks)?;
        let h0_ml = capture_h0_at_cue(&ml_ids, &cue_toks)?;

        let mut h0_cue = vec![0.0f64; hidden];
        let mut h0_mean = vec![0.0f32; hidden];
        for s in 0..streams {
            for j in 0..hidden {
                let v = h0_slices[0][s * hidden + j] / (streams as f64);
                h0_cue[j] += v;
                h0_mean[j] += v as f32;
            }
        }
        let teacher_ids = encode_str(
            &tok,
            &format_chat_prompt(&format!(
                "Fact: {}'s registered {} is {}. {}",
                f.cue, f.attribute, f.answer, f.train_prompts[0]
            )),
        )?;
        let teacher_pos = teacher_ids
            .windows(cue_toks.len())
            .rposition(|w| w == cue_toks.as_slice())
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(teacher_ids.len() - 1);
        let xt_vec = model
            .capture_ple_layer_input(&Tensor::from_slice(
                &teacher_ids,
                (1, teacher_ids.len()),
                &dev,
            )?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut h0_teacher = vec![0.0f64; hidden];
        for s in 0..streams {
            let off = (teacher_pos * streams + s) * hidden;
            for j in 0..hidden {
                h0_teacher[j] += f64::from(xt_vec[off + j]) / (streams as f64);
            }
        }

        let (e0_t, _) = model.ple_base_embed_and_value(&[], &train_ids[0])?;
        let e0_all = e0_t.flatten_all()?.to_vec1::<f32>()?;
        let e_base: Vec<f64> = e0_all[pos0 * embed_dim..(pos0 + 1) * embed_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();

        // Stage 0 solve (identical to benchmark)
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
        let mut rhs = vec![0.0f64; tri_dim];
        for r in 0..c_dim {
            let row = &w_key_f64[r * embed_dim..(r + 1) * embed_dim];
            let mut k0_r = 0.0f64;
            for c in 0..embed_dim {
                k0_r += row[c] * e_base[c];
            }
            let diff = k_target[r] - k0_r;
            for c_sub in 0..tri_dim {
                rhs[c_sub] += row[tri_dim_start + c_sub] * diff;
            }
        }
        let de0_tri = a_key_chol.solve(&rhs);
        let mut best_mult = 1.0f64;
        let mut best_min_g = -1.0f64;
        for &mult in &[0.5f64, 1.0, 2.0, 4.0, 8.0] {
            let mut e_cand = e_base.clone();
            for c_sub in 0..tri_dim {
                e_cand[tri_dim_start + c_sub] += mult * de0_tri[c_sub];
            }
            let min_g = h0_slices
                .iter()
                .map(|hs| {
                    ple_gate_per_stream(
                        hs, &e_cand, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
                    )
                })
                .fold(f64::INFINITY, f64::min);
            if min_g > best_min_g {
                best_min_g = min_g;
                best_mult = mult;
            }
        }
        let mut delta_e = vec![0.0f32; embed_dim];
        let mut e_edited = e_base.clone();
        for c_sub in 0..tri_dim {
            let d = (best_mult * de0_tri[c_sub]) as f32;
            delta_e[tri_dim_start + c_sub] = d;
            e_edited[tri_dim_start + c_sub] += f64::from(d);
        }
        let gate_train0_before = ple_gate_per_stream(
            &h0_slices[0],
            &e_base,
            &w_key_f64,
            &nq_f64,
            &nk_f64,
            streams,
            hidden,
            embed_dim,
        );
        let gate_train0_after = ple_gate_per_stream(
            &h0_slices[0],
            &e_edited,
            &w_key_f64,
            &nq_f64,
            &nk_f64,
            streams,
            hidden,
            embed_dim,
        );
        let gate_en0_after = ple_gate_per_stream(
            &h0_en0, &e_edited, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
        );
        let gate_en1_after = ple_gate_per_stream(
            &h0_en1, &e_edited, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
        );
        let gate_ml_after = ple_gate_per_stream(
            &h0_ml, &e_edited, &w_key_f64, &nq_f64, &nk_f64, streams, hidden, embed_dim,
        );

        let mut v_edited_base = vec![0.0f64; hidden];
        for r in 0..hidden {
            let row = &w_val_f64[r * embed_dim..(r + 1) * embed_dim];
            let mut s = 0.0f64;
            for c in 0..embed_dim {
                s += row[c] * e_edited[c];
            }
            v_edited_base[r] = s;
        }
        let mut e_tri_sq = 0.0f64;
        for d in tri_dim_start..embed_dim {
            e_tri_sq += e_edited[d] * e_edited[d];
        }
        let mut v_dual = vec![0.0f32; embed_dim];
        for d in tri_dim_start..embed_dim {
            v_dual[d] = (e_edited[d] / e_tri_sq.max(1e-12)) as f32;
        }

        // Base margin + base competitor
        overlay.rollback_to(0)?;
        let (base_m0, _) = eval_seq_margin(&model, &train_ids[0], &tgt_ids, &scope_all, &dev)?;
        let (base_m1, _) = eval_seq_margin(&model, &train_ids[1], &tgt_ids, &scope_all, &dev)?;
        let base_train_min_m = base_m0.min(base_m1);

        // Competitor embedding from base argmax
        let comp_h0 = {
            model.reset_single_slot_cache()?;
            let ids_t = Tensor::from_slice(&train_ids[0], (1, train_ids[0].len()), &dev)?;
            let l_vec = model
                .forward_with_scope(
                    &ids_t,
                    &[Vec::new()],
                    &[0],
                    vec![(train_ids[0].len() - 1, 1)],
                    None,
                    &scope_all,
                    None,
                )?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let best_i = l_vec
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            let comp_w = tok.decode(&[best_i], true).unwrap_or_default();
            let cp = encode_str(&tok, &format_chat_prompt(&format!("The word is {comp_w}.")))?;
            let x0 = model
                .capture_ple_layer_input(&Tensor::from_slice(&cp, (1, cp.len()), &dev)?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let pos = cp.len() - 1;
            let mut out = vec![0.0f64; hidden];
            for s in 0..streams {
                let off = (pos * streams + s) * hidden;
                for j in 0..hidden {
                    out[j] += f64::from(x0[off + j]) / (streams as f64);
                }
            }
            out
        };

        let eval_v_total = |v_total: &[f64], all_prompts: bool| -> Result<(f32, f32)> {
            let mut trial = MemoryBank::new(
                "trial",
                "public",
                head_width,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            for h in tri_start..num_heads {
                trial.insert_row(cue_rows[h], &delta_e[h * head_width..(h + 1) * head_width])?;
            }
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
                worst_min = worst_min.min(min_m);
                sum_obj += 0.85 * min_m + 0.15 * mean_m;
            }
            let l2_pen = 5e-5 * (v_total.iter().map(|z| z * z).sum::<f64>() as f32);
            Ok((sum_obj / (slice.len() as f32) - l2_pen, worst_min))
        };

        // Stage 1A
        let h0_tgt = &h0_by_word[&f.answer];
        let h0_first = &h0_first_by_word[&f.answer];
        let vple_tgt = &vple_by_word[&f.answer];
        let diff_comp_last: Vec<f64> = h0_tgt.iter().zip(&comp_h0).map(|(a, b)| a - b).collect();
        let diff_comp_first: Vec<f64> = h0_first.iter().zip(&comp_h0).map(|(a, b)| a - b).collect();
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
        let (_, s1a_train_min_m) = eval_v_total(&best_v, true)?;

        // Stage 1B
        if best_min_m < 4.5 {
            let mut local_raw = vec![
                h0_first.clone(),
                h0_tgt.clone(),
                comp_h0.clone(),
                h0_cue.clone(),
                h0_teacher.clone(),
                vple_tgt.clone(),
            ];
            let mut peers = 0usize;
            for (pw, pa) in &unique_targets {
                if pa == &f.attribute && pw != &f.answer && peers < 4 {
                    local_raw.push(h0_by_word[pw].clone());
                    peers += 1;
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
        let (_, s1b_train_min_m) = eval_v_total(&best_v, true)?;

        // Stage 1C
        let mut rng_state: u64 = 0x517c_c1b7_2722_0a95 ^ (cue_rows[tri_start] as u64);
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
            let mut cur_v = best_v.clone();
            let mut m_full = vec![0.0f64; hidden];
            let mut v_full = vec![0.0f64; hidden];
            for step in 1..=args.refine_steps {
                if best_min_m >= 3.5 {
                    break;
                }
                let mut g_est = vec![0.0f64; hidden];
                for _ in 0..4 {
                    let z: Vec<f64> = (0..hidden).map(|_| next_sign()).collect();
                    let vp: Vec<f64> = cur_v
                        .iter()
                        .zip(&z)
                        .map(|(&c, &zi)| c + 0.30 * zi)
                        .collect();
                    let vm: Vec<f64> = cur_v
                        .iter()
                        .zip(&z)
                        .map(|(&c, &zi)| c - 0.30 * zi)
                        .collect();
                    let (fp, mp) = eval_v_total(&vp, false)?;
                    let (fm, mm) = eval_v_total(&vm, false)?;
                    if mp > best_min_m || (mp == best_min_m && fp > best_obj) {
                        best_obj = fp;
                        best_min_m = mp;
                        best_v = vp;
                    }
                    if mm > best_min_m || (mm == best_min_m && fm > best_obj) {
                        best_obj = fm;
                        best_min_m = mm;
                        best_v = vm;
                    }
                    let diff = f64::from(fp - fm) / (2.0 * 0.30 * 4.0);
                    for j in 0..hidden {
                        g_est[j] += diff * z[j];
                    }
                }
                let bc1 = 1.0 - 0.85f64.powi(step as i32);
                let bc2 = 1.0 - 0.99f64.powi(step as i32);
                for j in 0..hidden {
                    m_full[j] = 0.85 * m_full[j] + 0.15 * g_est[j];
                    v_full[j] = 0.99 * v_full[j] + 0.01 * g_est[j] * g_est[j];
                    cur_v[j] += 0.18 * (m_full[j] / bc1) / ((v_full[j] / bc2).sqrt() + 1e-8);
                }
                let (fc, mc) = eval_v_total(&cur_v, false)?;
                if mc > best_min_m || (mc == best_min_m && fc > best_obj) {
                    best_obj = fc;
                    best_min_m = mc;
                    best_v = cur_v.clone();
                }
            }
        }
        // Mount single-fact isolated bank and measure EXACT Stage 1 isolated recall!
        let (_, s1c_train_min_m) = eval_v_total(&best_v, true)?;
        let s1_iso_train_hits = usize::from(greedy_first_match(
            &model,
            &tok,
            &train_ids[0],
            &f.answer,
            &scope_all,
            &dev,
        )?) + usize::from(greedy_first_match(
            &model,
            &tok,
            &train_ids[1],
            &f.answer,
            &scope_all,
            &dev,
        )?);
        let s1_iso_en0_hit =
            greedy_first_match(&model, &tok, &en0_ids, &f.answer, &scope_all, &dev)?;
        let s1_iso_en1_hit =
            greedy_first_match(&model, &tok, &en1_ids, &f.answer, &scope_all, &dev)?;
        let s1_iso_ml_hit = greedy_first_match(&model, &tok, &ml_ids, &f.answer, &scope_all, &dev)?;
        let (s1_iso_en0_min_m, _) = eval_seq_margin(&model, &en0_ids, &tgt_ids, &scope_all, &dev)?;
        let (s1_iso_en1_min_m, _) = eval_seq_margin(&model, &en1_ids, &tgt_ids, &scope_all, &dev)?;
        let (s1_iso_ml_min_m, _) = eval_seq_margin(&model, &ml_ids, &tgt_ids, &scope_all, &dev)?;
        overlay.rollback_to(0)?;

        println!(
            "  [{:2}/{}] {} (toks={}) gate[tr={:.2}->{:.2} en0={:.2} en1={:.2} ml={:.2}] m[base={:+.1} s1a={:+.1} s1b={:+.1} s1c={:+.1}] iso_hits[tr={}/2 en0={} en1={} ml={}]",
            idx + 1,
            selected.len(),
            f.id,
            tgt_ids.len(),
            gate_train0_before,
            gate_train0_after,
            gate_en0_after,
            gate_en1_after,
            gate_ml_after,
            base_train_min_m,
            s1a_train_min_m,
            s1b_train_min_m,
            s1c_train_min_m,
            s1_iso_train_hits,
            usize::from(s1_iso_en0_hit),
            usize::from(s1_iso_en1_hit),
            usize::from(s1_iso_ml_hit),
        );

        let target_delta_v: Vec<f64> = best_v
            .iter()
            .zip(&v_edited_base)
            .map(|(&vt, &vb)| vt - vb)
            .collect();
        compiled.push(CompiledFact {
            entry: f.clone(),
            rows: cue_rows,
            delta_e,
            e_edited,
            h0_mean,
            target_delta_v,
            train_ids,
            en0_ids,
            en1_ids,
            ml_ids,
            tgt_ids,
            gate_train0_before,
            gate_train0_after,
            gate_en0_after,
            gate_en1_after,
            gate_ml_after,
            base_train_min_m,
            s1a_train_min_m,
            s1b_train_min_m,
            s1c_train_min_m,
            s1_iso_train_hits,
            s1_iso_en0_hit,
            s1_iso_en1_hit,
            s1_iso_ml_hit,
            s1_iso_en0_min_m,
            s1_iso_en1_min_m,
            s1_iso_ml_min_m,
        });
    }

    // Generic preservation keys (exact match to benchmark)
    let generic_prompts = [
        "The quick brown fox jumps over the lazy dog in 1995 and 2024.",
        "Calculate the sum of 12, 34, 56, 78, and 90 carefully.",
        "Summarize how encryption, software compilers, and biology work in two sentences.",
        "Historical events across Asia, Europe, and the Americas shaped modern governance.",
    ];
    let mut preserve_keys: Vec<Vec<f64>> = Vec::new();
    for gp in &generic_prompts {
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
    }

    // Stage 2A: Single Joint Bank (N=20) + off-cue leakage audit!
    let all_refs: Vec<&CompiledFact> = compiled.iter().collect();
    let (joint_bank, dmin, dmax, vfrob, erel) = build_bank(
        "zen7-joint20",
        &all_refs,
        &preserve_keys,
        head_width,
        num_heads,
        embed_dim,
        hidden,
    )?;

    // Measure off-cue leakage ||U V^T e_base(t)|| on non-cue tokens of heldout_en[0] prompts!
    let lr_joint = joint_bank.value_proj_delta.as_ref().unwrap();
    let mut off_cue_max = 0.0f64;
    let mut off_cue_sum = 0.0f64;
    let mut off_cue_cnt = 0usize;
    for cf in &compiled {
        let cue_toks = encode_str(&tok, &format!(" {}", cf.entry.cue))?;
        let cue_end = find_subseq(&cf.en0_ids, &cue_toks)
            .map(|p| p + cue_toks.len() - 1)
            .unwrap_or(usize::MAX);
        let (e0_t, _) = model.ple_base_embed_and_value(&[], &cf.en0_ids)?;
        let e0_all = e0_t.flatten_all()?.to_vec1::<f32>()?;
        for pos in 0..cf.en0_ids.len() {
            if pos == cue_end {
                continue;
            }
            let e_slice = &e0_all[pos * embed_dim..(pos + 1) * embed_dim];
            let mut z = vec![0.0f64; lr_joint.rank];
            for d in tri_dim_start..embed_dim {
                let ed = f64::from(e_slice[d]);
                for k in 0..lr_joint.rank {
                    z[k] += f64::from(lr_joint.v[d * lr_joint.rank + k]) * ed;
                }
            }
            let mut nrm_sq = 0.0f64;
            for r in 0..hidden {
                let mut acc = 0.0f64;
                for k in 0..lr_joint.rank {
                    acc += f64::from(lr_joint.u[r * lr_joint.rank + k]) * z[k];
                }
                nrm_sq += acc * acc;
            }
            let nrm = nrm_sq.sqrt();
            off_cue_max = off_cue_max.max(nrm);
            off_cue_sum += nrm;
            off_cue_cnt += 1;
        }
    }
    let off_cue_mean = off_cue_sum / (off_cue_cnt.max(1) as f64);

    overlay.rollback_to(0)?;
    overlay.mount(joint_bank)?;
    let mut s2_joint_res = Vec::with_capacity(compiled.len());
    for cf in &compiled {
        let tr = usize::from(greedy_first_match(
            &model,
            &tok,
            &cf.train_ids[0],
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?) + usize::from(greedy_first_match(
            &model,
            &tok,
            &cf.train_ids[1],
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?);
        let en0 = greedy_first_match(
            &model,
            &tok,
            &cf.en0_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let en1 = greedy_first_match(
            &model,
            &tok,
            &cf.en1_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let ml = greedy_first_match(&model, &tok, &cf.ml_ids, &cf.entry.answer, &scope_all, &dev)?;
        let (m0, _) = eval_seq_margin(&model, &cf.en0_ids, &cf.tgt_ids, &scope_all, &dev)?;
        let (m1, _) = eval_seq_margin(&model, &cf.en1_ids, &cf.tgt_ids, &scope_all, &dev)?;
        s2_joint_res.push((tr, en0, en1, ml, m0, m1));
    }

    // Stage 2B: Isolated Per-Domain Bank (N=5)
    let mut dom_indices: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, cf) in compiled.iter().enumerate() {
        dom_indices
            .entry(cf.entry.domain_bank.clone())
            .or_default()
            .push(i);
    }
    let mut s2_dom_res = vec![(false, false, false); compiled.len()];
    let mut dom_banks_plain: Vec<MemoryBank> = Vec::new();
    let mut dom_banks_crossnull: Vec<MemoryBank> = Vec::new();
    for (dom, idxs) in &dom_indices {
        let refs: Vec<&CompiledFact> = idxs.iter().map(|&i| &compiled[i]).collect();
        let (bank_plain, _, _, _, _) = build_bank(
            &format!("dom-plain-{dom}"),
            &refs,
            &preserve_keys,
            head_width,
            num_heads,
            embed_dim,
            hidden,
        )?;
        overlay.rollback_to(0)?;
        overlay.mount(bank_plain.clone())?;
        for &i in idxs {
            let cf = &compiled[i];
            let en0 = greedy_first_match(
                &model,
                &tok,
                &cf.en0_ids,
                &cf.entry.answer,
                &scope_all,
                &dev,
            )?;
            let en1 = greedy_first_match(
                &model,
                &tok,
                &cf.en1_ids,
                &cf.entry.answer,
                &scope_all,
                &dev,
            )?;
            let ml =
                greedy_first_match(&model, &tok, &cf.ml_ids, &cf.entry.answer, &scope_all, &dev)?;
            s2_dom_res[i] = (en0, en1, ml);
        }
        dom_banks_plain.push(bank_plain);

        // Build cross-bank null-space bank: add all OTHER domains' e_edited keys into preserve_keys!
        let mut cross_pres = preserve_keys.clone();
        for (other_dom, other_idxs) in &dom_indices {
            if other_dom != dom {
                for &oi in other_idxs {
                    cross_pres.push(compiled[oi].e_edited.clone());
                }
            }
        }
        let (bank_cn, _, _, _, _) = build_bank(
            &format!("dom-crossnull-{dom}"),
            &refs,
            &cross_pres,
            head_width,
            num_heads,
            embed_dim,
            hidden,
        )?;
        dom_banks_crossnull.push(bank_cn);
    }

    // Stage 3A: 4 Domain Banks mounted simultaneously (un-orthogonalized, replicating benchmark!)
    overlay.rollback_to(0)?;
    for b in &dom_banks_plain {
        overlay.mount(b.clone())?;
    }
    let mut s3_all_res = Vec::with_capacity(compiled.len());
    for cf in &compiled {
        let en0 = greedy_first_match(
            &model,
            &tok,
            &cf.en0_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let en1 = greedy_first_match(
            &model,
            &tok,
            &cf.en1_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let ml = greedy_first_match(&model, &tok, &cf.ml_ids, &cf.entry.answer, &scope_all, &dev)?;
        s3_all_res.push((en0, en1, ml));
    }

    // Post-PR-#268 BTreeMap determinism verification: serialize 4 banks to bytes, reload, compare logits!
    let eval_logits_1 = |pids: &[u32]| -> Result<Vec<f32>> {
        let snap = model.memory_overlay_snapshot()?;
        model.reset_single_slot_cache()?;
        let ids = Tensor::from_slice(pids, (1, pids.len()), &dev)?;
        let l = model
            .forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(pids.len() - 1, 1)],
                None,
                &scope_all,
                snap,
            )?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(l)
    };
    let logits_before_reload = eval_logits_1(&compiled[0].en0_ids)?;
    let tmp_dir = std::env::temp_dir().join(format!("zen7-diag-reload-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;
    let mut paths = Vec::new();
    for (idx, b) in dom_banks_plain.iter().enumerate() {
        let p = tmp_dir.join(format!("bank_{idx}.hmem"));
        b.save_hmem(&p)?;
        paths.push(p);
    }
    overlay.rollback_to(0)?;
    for p in &paths {
        let reloaded = MemoryBank::load_hmem(p)?;
        overlay.mount(reloaded)?;
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let logits_after_reload = eval_logits_1(&compiled[0].en0_ids)?;
    let reload_max_diff = logits_before_reload
        .iter()
        .zip(&logits_after_reload)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // Stage 3B: 4 Domain Banks with cross-bank null-space orthogonalization!
    overlay.rollback_to(0)?;
    for b in &dom_banks_crossnull {
        overlay.mount(b.clone())?;
    }
    let mut s3_cn_res = Vec::with_capacity(compiled.len());
    for cf in &compiled {
        let en0 = greedy_first_match(
            &model,
            &tok,
            &cf.en0_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let en1 = greedy_first_match(
            &model,
            &tok,
            &cf.en1_ids,
            &cf.entry.answer,
            &scope_all,
            &dev,
        )?;
        let ml = greedy_first_match(&model, &tok, &cf.ml_ids, &cf.entry.answer, &scope_all, &dev)?;
        s3_cn_res.push((en0, en1, ml));
    }

    let n = compiled.len();
    let mut per_fact = Vec::with_capacity(n);
    for i in 0..n {
        let cf = &compiled[i];
        let (j_tr, j_en0, j_en1, j_ml, j_m0, j_m1) = s2_joint_res[i];
        let (d_en0, d_en1, d_ml) = s2_dom_res[i];
        let (a_en0, a_en1, a_ml) = s3_all_res[i];
        let (c_en0, c_en1, c_ml) = s3_cn_res[i];
        per_fact.push(FactDiag {
            id: cf.entry.id.clone(),
            domain: cf.entry.domain_bank.clone(),
            answer_tokens: cf.tgt_ids.len(),
            gate_train0_before: cf.gate_train0_before,
            gate_train0_after: cf.gate_train0_after,
            gate_en0_after: cf.gate_en0_after,
            gate_en1_after: cf.gate_en1_after,
            gate_ml_after: cf.gate_ml_after,
            base_train_min_m: cf.base_train_min_m,
            s1a_train_min_m: cf.s1a_train_min_m,
            s1b_train_min_m: cf.s1b_train_min_m,
            s1c_train_min_m: cf.s1c_train_min_m,
            s1_iso_train_hits: cf.s1_iso_train_hits,
            s1_iso_en0_hit: cf.s1_iso_en0_hit,
            s1_iso_en1_hit: cf.s1_iso_en1_hit,
            s1_iso_ml_hit: cf.s1_iso_ml_hit,
            s1_iso_en0_min_m: cf.s1_iso_en0_min_m,
            s1_iso_en1_min_m: cf.s1_iso_en1_min_m,
            s1_iso_ml_min_m: cf.s1_iso_ml_min_m,
            s2_joint_train_hits: j_tr,
            s2_joint_en0_hit: j_en0,
            s2_joint_en1_hit: j_en1,
            s2_joint_ml_hit: j_ml,
            s2_joint_en0_min_m: j_m0,
            s2_joint_en1_min_m: j_m1,
            s2_dom_en0_hit: d_en0,
            s2_dom_en1_hit: d_en1,
            s2_dom_ml_hit: d_ml,
            s3_4bank_all_en0_hit: a_en0,
            s3_4bank_all_en1_hit: a_en1,
            s3_4bank_all_ml_hit: a_ml,
            s3_4bank_crossnull_en0_hit: c_en0,
            s3_4bank_crossnull_en1_hit: c_en1,
            s3_4bank_crossnull_ml_hit: c_ml,
        });
    }

    let single_tok_facts = per_fact.iter().filter(|f| f.answer_tokens == 1).count();
    let multi_tok_facts = n - single_tok_facts;
    let s1_en_single = per_fact
        .iter()
        .filter(|f| f.answer_tokens == 1)
        .map(|f| usize::from(f.s1_iso_en0_hit) + usize::from(f.s1_iso_en1_hit))
        .sum::<usize>();
    let s1_en_multi = per_fact
        .iter()
        .filter(|f| f.answer_tokens > 1)
        .map(|f| usize::from(f.s1_iso_en0_hit) + usize::from(f.s1_iso_en1_hit))
        .sum::<usize>();

    let summary = StageSummary {
        n_facts: n,
        single_tok_facts,
        multi_tok_facts,
        mean_gate_train0_before: per_fact.iter().map(|f| f.gate_train0_before).sum::<f64>()
            / (n as f64),
        mean_gate_train0_after: per_fact.iter().map(|f| f.gate_train0_after).sum::<f64>()
            / (n as f64),
        mean_gate_en0_after: per_fact.iter().map(|f| f.gate_en0_after).sum::<f64>() / (n as f64),
        mean_gate_en1_after: per_fact.iter().map(|f| f.gate_en1_after).sum::<f64>() / (n as f64),
        mean_gate_ml_after: per_fact.iter().map(|f| f.gate_ml_after).sum::<f64>() / (n as f64),
        s1_iso_train: format!(
            "{}/{}",
            per_fact.iter().map(|f| f.s1_iso_train_hits).sum::<usize>(),
            2 * n
        ),
        s1_iso_en_total: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| usize::from(f.s1_iso_en0_hit) + usize::from(f.s1_iso_en1_hit))
                .sum::<usize>(),
            2 * n
        ),
        s1_iso_en0_early: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s1_iso_en0_hit).count(),
            n
        ),
        s1_iso_en1_late: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s1_iso_en1_hit).count(),
            n
        ),
        s1_iso_ml: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s1_iso_ml_hit).count(),
            n
        ),
        s1_iso_en_single_tok: format!("{}/{}", s1_en_single, 2 * single_tok_facts),
        s1_iso_en_multi_tok: format!("{}/{}", s1_en_multi, 2 * multi_tok_facts),
        s2_dom5_en_total: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| usize::from(f.s2_dom_en0_hit) + usize::from(f.s2_dom_en1_hit))
                .sum::<usize>(),
            2 * n
        ),
        s2_dom5_ml: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s2_dom_ml_hit).count(),
            n
        ),
        s2_joint20_train: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| f.s2_joint_train_hits)
                .sum::<usize>(),
            2 * n
        ),
        s2_joint20_en_total: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| usize::from(f.s2_joint_en0_hit) + usize::from(f.s2_joint_en1_hit))
                .sum::<usize>(),
            2 * n
        ),
        s2_joint20_en0_early: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s2_joint_en0_hit).count(),
            n
        ),
        s2_joint20_en1_late: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s2_joint_en1_hit).count(),
            n
        ),
        s2_joint20_ml: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s2_joint_ml_hit).count(),
            n
        ),
        s3_4bank_all_en_total: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| usize::from(f.s3_4bank_all_en0_hit) + usize::from(f.s3_4bank_all_en1_hit))
                .sum::<usize>(),
            2 * n
        ),
        s3_4bank_all_ml: format!(
            "{}/{}",
            per_fact.iter().filter(|f| f.s3_4bank_all_ml_hit).count(),
            n
        ),
        s3_4bank_crossnull_en_total: format!(
            "{}/{}",
            per_fact
                .iter()
                .map(|f| usize::from(f.s3_4bank_crossnull_en0_hit)
                    + usize::from(f.s3_4bank_crossnull_en1_hit))
                .sum::<usize>(),
            2 * n
        ),
        s3_4bank_crossnull_ml: format!(
            "{}/{}",
            per_fact
                .iter()
                .filter(|f| f.s3_4bank_crossnull_ml_hit)
                .count(),
            n
        ),
        joint20_gram_diag_min: dmin,
        joint20_gram_diag_max: dmax,
        joint20_v_frob: vfrob,
        joint20_edit_rel_err: erel,
        joint20_off_cue_delta_v_max: off_cue_max,
        joint20_off_cue_delta_v_mean: off_cue_mean,
        multibank_reload_max_logit_diff: reload_max_diff,
    };

    let receipt = DiagnosisReceipt {
        summary,
        per_fact,
        elapsed_seconds: t_all.elapsed().as_secs_f64(),
    };
    if let Some(parent) = args.receipt_out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.receipt_out, serde_json::to_string_pretty(&receipt)?)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&args.receipt_out, std::fs::Permissions::from_mode(0o600))?;
    }
    println!("\n=== STAGE-BY-STAGE RECALL DIAGNOSIS SUMMARY ===");
    println!("{}", serde_json::to_string_pretty(&receipt.summary)?);
    Ok(())
}
